import shutil
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from ramanv2.common.file_ops import write_json
from ramanv2.data.arc_data import read_arc_data, write_arc_data
from ramanv2.data.dataset_mapping import DatasetMapping
from ramanv2.data.datasets import DatasetSpec
from ramanv2.data.hierarchy_spec import HierarchyLevel, HierarchySpec
from ramanv2.data.naming import BEAD_FOLDER_NAME
from ramanv2.common import file_ops
from ramanv2.pipeline import calibration, cleaning, dataset_sync, db, folder_ingest, init_builder, lineage, reconcile
from ramanv2.pipeline.cleaning import commit_paths
from ramanv2.pipeline.folder_ingest import FolderIngestRequest, run_folder_ingest, scan_raw_batches
from ramanv2.pipeline.lineage import initialize_folder_lineage, record_output_path
from ramanv2.pipeline.state import (
    PipelineState,
    load_pipeline_state,
    pipeline_state_path_for_spec,
    write_pipeline_state,
)


AXIS = np.linspace(400, 1800, 16)
APPROVED = {"status": "manual_approved", "scale": 1.0, "offset": 0.0}


def _build_spec(tmp_path, labels):
    hierarchy = HierarchySpec(
        (HierarchyLevel("level_1", "group", True), HierarchyLevel("level_2", "prefix")),
        {"level_1": dict.fromkeys(labels, "G"), "level_2": {label: label for label in labels}},
        explicit=True,
    )
    return DatasetSpec("SAMPLE", "Sample", tmp_path, tmp_path / "\u5149\u8c31", (), hierarchy)


def _build_mapping(*labels):
    rows = {label: {"genus": "G", "prefix": label} for label in labels}
    return DatasetMapping(("genus", "prefix"), "prefix", "genus", rows)


@contextmanager
def _expect_state_write_failure(module):
    """模拟状态落盘后失败，退出时恢复写入，以便在同一份数据上重试。"""
    def fail_after_write(path, state):
        write_pipeline_state(path, state)
        raise RuntimeError("forced failure")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "write_pipeline_state", fail_after_write)
        with pytest.raises(RuntimeError, match="forced failure"):
            yield


@pytest.fixture
def init_paths(tmp_path, request):
    date = getattr(request, "param", "20240101")
    spec = _build_spec(tmp_path, ("A", "B"))
    for root in (spec.cosmic_dir, spec.shift_dir):
        for group in ("A1", "B1"):
            write_arc_data(root / date / group / "cell1.arc_data", AXIS, AXIS)
    write_json(spec.shift_dir / date / "shift" / "affine.json", APPROVED)
    for root in (spec.init_dir, spec.init_test_dir):
        root.mkdir()
        (root / "previous.txt").write_text(root.name, encoding="utf-8")
    state = PipelineState(affine_completed_dates={date}, dataset_builds={"full_init": {"previous": True}})
    state_path = pipeline_state_path_for_spec(spec)
    write_pipeline_state(state_path, state)
    initialize_folder_lineage(spec.cosmic_dir)
    return spec, state, state_path, [f"{date}/B1"]


def test_cleaning_and_ingest_scope_to_changed_date(init_paths, monkeypatch):
    spec, state, state_path, _ = init_paths
    date, other_date = "20240101", "20240102"
    for root in (spec.cosmic_dir, spec.shift_dir):
        write_arc_data(root / other_date / "A1" / "cell1.arc_data", AXIS, AXIS)
    initialize_folder_lineage(spec.cosmic_dir)
    for current in (date, other_date):
        record_output_path(
            spec.cosmic_dir, current, "A1", shift_path=str(spec.shift_dir / current / "A1"),
        )
    db.refresh_fingerprints(spec.metadata_dir, spec.cosmic_dir)
    for module in (db, lineage):
        scan = module.list_arc_data_paths

        def scan_changed_date(path, *args, scan=scan, **kwargs):
            assert other_date not in path.parts
            return scan(path, *args, **kwargs)

        monkeypatch.setattr(module, "list_arc_data_paths", scan_changed_date)

    relative = f"{date}/B1/cell1.arc_data"
    assert commit_paths(spec.cosmic_dir, state, state_path, [relative]).moved_paths == (relative,)
    assert not (spec.cosmic_dir / relative).exists()
    raw = spec.raw_dir / date / "A2"
    spec = replace(spec, bad_bands=((900.0, 940.0),))
    axis = np.linspace(800, 1040, 121)
    for i in range(spec.cosmic_removal.min_spectra):
        values = np.full_like(axis, 100.0)
        if i == 0:
            values[60] += 3000
        write_arc_data(raw / f"cell{i}.arc_data", axis, values)
    assert scan_raw_batches(spec.raw_dir, spec.cosmic_dir).batches[0].pending
    request = FolderIngestRequest(spec, raw, date, "A2", apply=True)
    report = run_folder_ingest(request)
    assert report["applied"] and report["status"] == "applied"
    x, cleaned = read_arc_data(spec.cosmic_dir / date / "A2/cell0.arc_data")
    np.testing.assert_array_equal(x, axis)
    assert cleaned[60] == 100.0
    assert not scan_raw_batches(spec.raw_dir, spec.cosmic_dir).batches[0].pending
    with pytest.raises(ValueError, match="目标已存在"):
        run_folder_ingest(request)
    with db.connect(db.database_path(spec.metadata_dir)) as connection:
        rows = connection.execute("SELECT source_id, input_fingerprint FROM folders").fetchall()
        assert dict(map(tuple, rows))[f"{date}/A2"]
        assert dict(map(tuple, rows))[f"{other_date}/A1"]
        rows = connection.execute("SELECT output_fingerprint FROM outputs WHERE kind = 'shift'").fetchall()
        assert len(rows) == 2 and all(row[0] for row in rows)


def test_regenerate_keeps_active_names_and_offset_and_rolls_back(init_paths, monkeypatch):
    spec, state, state_path, _ = init_paths
    date, key = "20240101", "20240101/A1"
    raw, target = spec.raw_dir / key, spec.cosmic_dir / key
    for i in range(spec.cosmic_removal.min_spectra):
        write_arc_data(raw / f"cell{i}.arc_data", AXIS, np.full_like(AXIS, 100))
    current = target / "cell1.arc_data"
    original = (raw / "cell1.arc_data").read_bytes()
    write_arc_data(current, AXIS + 2, AXIS)
    archived = spec.cosmic_dir / "delete/manual" / key / "cell0.arc_data"
    write_arc_data(archived, AXIS, AXIS)
    lineage.mark_folders_reviewed(spec.cosmic_dir, [key], reviewed=True)
    lineage.record_affine_approval(spec.cosmic_dir, date, 1, 1, 0)
    state.cleaning.completed_folder_keys.add(key)
    write_pipeline_state(state_path, state)
    before = [p.read_bytes() for p in (current, archived, state_path)]
    request = FolderIngestRequest(spec, raw, date, "A1", regenerate=True)
    assert run_folder_ingest(request)["changed_spectra"] == 1
    assert current.read_bytes() == before[0]
    request = replace(request, apply=True)
    with monkeypatch.context() as patch:
        patch.setattr(folder_ingest, "write_json", Mock(side_effect=OSError("report failed")))
        with pytest.raises(OSError, match="report failed"):
            run_folder_ingest(request)
    assert [p.read_bytes() for p in (current, archived, state_path)] == before
    assert run_folder_ingest(request)["applied"]
    assert list(target.glob("*.arc_data")) == [current] and archived.read_bytes() == before[1]
    np.testing.assert_allclose(read_arc_data(current), [AXIS + 2, np.full_like(AXIS, 100)])
    saved = load_pipeline_state(state_path)
    assert key not in saved.cleaning.completed_folder_keys and date not in saved.affine_completed_dates
    record = lineage.load_folder_lineage(spec.cosmic_dir)["folders"][key]
    assert not record["reviewed"] and record["init_pending"]
    assert run_folder_ingest(request)["status"] == "unchanged"
    assert (raw / "cell1.arc_data").read_bytes() == original


def test_identity_requires_current_folder_reviews(init_paths):
    spec, state, path, _ = init_paths
    root, shift, date = spec.cosmic_dir, spec.shift_dir, "20240101"
    report = shift / date / "shift/affine.json"
    report.unlink()
    note = f"{date}/A1/notes.txt"
    (root / note).write_text("sample", encoding="utf-8")
    folders = cleaning.scan_review_folders(root, [date])
    for folder in folders:
        result, = calibration.run_identity_affine(root, [date], shift)
        assert result["status"] == "error" and "审核" in result["error"]
        assert not report.exists()
        cleaning.complete_folder(state.cleaning, folder)
        lineage.mark_folders_reviewed(root, [folder.key])
        write_pipeline_state(path, state)

    result, = calibration.run_identity_affine(root, [date], shift)
    assert result["mode"] == "identity" and result["status"] == "manual_approved"
    assert result["spectrum_count"] == 2 and (shift / note).read_bytes() == (root / note).read_bytes()
    sample = f"{date}/A1/cell1.arc_data"
    assert (root / sample).read_bytes() == (shift / sample).read_bytes()
    original = report.read_bytes()
    database = path.read_bytes()
    with _expect_state_write_failure(calibration):
        calibration.run_date_rebuild(root, shift, state, path, date)
    assert path.read_bytes() == database and report.read_bytes() == original
    added = root / date / "A2/new.arc_data"
    write_arc_data(added, AXIS, AXIS)
    assert calibration.run_identity_affine(root, [date], shift)[0]["status"] == "error"
    assert not (shift / date / "A2").exists()
    added.unlink()
    cleaning.reopen_date_review(state.cleaning, date, folders, selected_names={"B1"})
    write_pipeline_state(path, state)
    assert calibration.rebuild_shift_data(root, shift, [date])[0]["status"] == "error"
    assert report.read_bytes() == original


def test_no_bead_reuses_approved_calibration_and_isolates_bad_reports(init_paths):
    spec, state, path, _ = init_paths
    root, shift, date = spec.cosmic_dir, spec.shift_dir, "20240101"
    report = shift / date / "shift/affine.json"
    write_json(report, {**APPROVED, "date": date, "scale": 1.002, "offset": -3.5, "approved_at": "2026-12-29"})
    original = report.read_bytes()
    rejected, = calibration.run_identity_affine(root, [date], shift)
    assert rejected["status"] == "error" and "审核" in rejected["error"] and report.read_bytes() == original

    for folder in cleaning.scan_review_folders(root, [date]):
        cleaning.complete_folder(state.cleaning, folder)
        lineage.mark_folders_reviewed(root, [folder.key])
    write_pipeline_state(path, state)
    write_json(shift / "20231231/shift/affine.json", [])
    failed, result = calibration.run_identity_affine(root, ["20231231", date], shift)
    assert failed["status"] == "error"
    assert report.read_bytes() == original
    assert result["status"] == "manual_approved" and result["reused"]
    target = shift / date / "A1/cell1.arc_data"
    axis, _ = read_arc_data(root / date / "A1/cell1.arc_data")
    np.testing.assert_array_equal(read_arc_data(target)[0], axis * 1.002 - 3.5)

    for invalid in ({"scale": 0.0}, {"mode": "identity", "offset": 2.0}):
        write_json(report, {**APPROVED, **invalid})
        before = report.read_bytes(), target.read_bytes()
        result, = calibration.run_identity_affine(root, [date], shift)
        assert result["status"] == "error"
        assert (report.read_bytes(), target.read_bytes()) == before


def test_review_and_lineage_commit_together(init_paths, monkeypatch):
    spec, state, path, _ = init_paths
    root, date = spec.cosmic_dir, "20240101"
    folders = {f.key: f for f in cleaning.scan_review_folders(root, [date])}
    cleaning.sync_folder_catalog(state.cleaning, list(folders.values()))
    for folder in folders.values():
        cleaning.commit_folder_review(root, state, folder, [date], folders)
    before = state.to_payload()
    assert date in state.cleaning.completed_date_names
    with monkeypatch.context() as patch:
        patch.setattr(db, "_write_folder_index", Mock(side_effect=RuntimeError("index failed")))
        with pytest.raises(RuntimeError, match="index failed"):
            cleaning.run_reopen_review(root, spec.shift_dir, state, date, {"A1", "B1"}, {"A1"})
    assert state.to_payload() == load_pipeline_state(path).to_payload() == before
    assert lineage.load_folder_lineage(root)["folders"][f"{date}/A1"]["reviewed"]


def test_reopen_selected_folders():
    state = PipelineState().cleaning
    date = "20250101"
    names = ["A1", "A10", "B1", BEAD_FOLDER_NAME]
    folders = [cleaning.ReviewFolder(f"{date}/{name}", date, name, ()) for name in names]
    for folder in folders:
        cleaning.complete_folder(state, folder, bead_fingerprint="same")
    for folder in folders[:3]:
        state.folder_page_indices[folder.key] = 2
        path = f"{folder.key}/cell.arc_data"
        state.marked_paths.add(path)
        state.mark_reasons[path] = {"test"}

    before = state.to_payload()
    assert not cleaning.reopen_date_review(state, date, folders, selected_names=set())
    with pytest.raises(ValueError):
        cleaning.reopen_date_review(state, date, folders, selected_names={"A1", "missing"})
    assert state.to_payload() == before

    reopened = cleaning.reopen_date_review(
        state, date, folders, selected_names={"A1", "B1"}, bead_fingerprint="same",
    )
    assert reopened == [folders[0], folders[2]]
    assert state.folder_catalog[date] == set(names)
    assert date not in state.completed_date_names
    assert state.completed_folder_keys == {folders[1].key, folders[3].key}
    assert state.folder_page_indices == {folders[1].key: 2}
    assert state.marked_paths == {f"{date}/A10/cell.arc_data"}
    assert state.mark_reasons == {f"{date}/A10/cell.arc_data": {"test"}}
    for folder in reopened:
        cleaning.complete_folder(state, folder)
    assert date in state.completed_date_names
    assert cleaning.reopen_date_review(
        state, date, folders, selected_names={"B1"}, bead_fingerprint="changed",
    ) == folders[2:]


def test_bead_review_isolation_and_regeneration(init_paths):
    spec, state, state_path, _ = init_paths
    date = "20250101"
    bead_key = f"{date}/{BEAD_FOLDER_NAME}"
    sample = FolderIngestRequest(spec, spec.raw_dir / date / "A1", date, "A1", apply=True)
    bead = FolderIngestRequest(spec, spec.raw_dir / bead_key, date, BEAD_FOLDER_NAME, bead=True, apply=True)
    for idx in range(spec.cosmic_removal.min_spectra):
        write_arc_data(sample.source_dir / f"cell{idx}.arc_data", AXIS, np.full_like(AXIS, 100.0))
    bead_path = bead.source_dir / "bead1.arc_data"
    write_arc_data(bead_path, AXIS, AXIS)
    for request in (sample, bead):
        assert run_folder_ingest(request)["applied"]
    state = load_pipeline_state(state_path)
    cleaning.complete_folder(state.cleaning, cleaning.ReviewFolder(f"{date}/A1", date, "A1", ()))
    lineage.mark_folders_reviewed(spec.cosmic_dir, [f"{date}/A1"], reviewed=True)
    assert date not in state.cleaning.completed_date_names

    bead_fp = cleaning.compute_bead_fingerprint(spec.cosmic_dir, date)
    cleaning.complete_folder(
        state.cleaning, cleaning.ReviewFolder(bead_key, date, BEAD_FOLDER_NAME, ()), bead_fingerprint=bead_fp,
    )
    write_json(spec.shift_dir / date / "shift" / "affine.json", APPROVED)
    write_pipeline_state(state_path, state)
    assert date in state.cleaning.completed_date_names

    # 重新审核未变化小球、重生成普通样本或未变化小球时，保留小球审核与校准。
    folders = [
        cleaning.ReviewFolder(f"{date}/{name}", date, name, ())
        for name in sorted(cleaning.scan_review_folder_names(spec.cosmic_dir / date))
    ]
    reopened = cleaning.reopen_date_review(state.cleaning, date, folders, bead_fingerprint=bead_fp)
    assert {folder.key for folder in reopened} == {f"{date}/A1"}
    assert bead_key in state.cleaning.completed_folder_keys
    assert calibration.load_date_affine_parameters(spec.shift_dir, date) == (1.0, 0.0)
    cleaning.complete_folder(state.cleaning, reopened[0])
    write_pipeline_state(state_path, state)

    write_arc_data(spec.cosmic_dir / date / "A1" / "cell0.arc_data", AXIS, np.full_like(AXIS, 50.0))
    assert run_folder_ingest(replace(sample, regenerate=True))["applied"]
    assert not run_folder_ingest(replace(bead, regenerate=True))["applied"]
    state = load_pipeline_state(state_path)
    assert f"{date}/A1" not in state.cleaning.completed_folder_keys
    assert bead_key in state.cleaning.completed_folder_keys
    assert calibration.load_date_affine_parameters(spec.shift_dir, date) == (1.0, 0.0)
    cleaning.complete_folder(state.cleaning, cleaning.ReviewFolder(f"{date}/A1", date, "A1", ()))
    write_pipeline_state(state_path, state)

    # 小球内容变化后重新生成：仅失效小球审核与校准，保留普通样本完成状态。
    write_arc_data(bead_path, AXIS, AXIS + 1.0)
    assert run_folder_ingest(replace(bead, regenerate=True))["applied"]
    updated = load_pipeline_state(state_path)
    assert calibration.load_date_affine_parameters(spec.shift_dir, date) is None
    assert bead_key not in updated.cleaning.completed_folder_keys
    assert date not in updated.cleaning.bead_review_fingerprints
    assert date not in updated.cleaning.completed_date_names
    assert f"{date}/A1" in updated.cleaning.completed_folder_keys


def test_page_self_check_cache(init_paths, monkeypatch):
    from ramanv2.ui import page_state

    spec, state, path, _ = init_paths
    context = SimpleNamespace(data_root=spec.cosmic_dir, state_file=path)
    clock = Mock(return_value=0.0)
    scan = Mock(wraps=cleaning.reconcile_cleaning_records)
    monkeypatch.setattr(page_state.st, "session_state", {})
    monkeypatch.setattr(page_state, "_cache_version_registry", Mock(return_value={}))
    monkeypatch.setattr(page_state, "monotonic", clock)
    monkeypatch.setattr(page_state, "reconcile_cleaning_records", scan)

    _, catalog = page_state.load_checked_page_state(context)
    assert catalog["20240101"] == {"A1", "B1"}
    write_arc_data(spec.cosmic_dir / "20240102/A1/one.arc_data", AXIS, AXIS)
    state.cleaning.current_date_name = "20240101"
    write_pipeline_state(path, state)
    clock.return_value = 59.9
    latest, cached = page_state.load_checked_page_state(context)
    assert latest.cleaning.current_date_name == "20240101"
    assert cached == catalog and scan.call_count == 1

    clock.return_value = 60.0
    assert "20240102" in page_state.load_checked_page_state(context)[1]
    page_state.invalidate_ui_cache(*page_state.INVALIDATE_CLEANING_DATASET)
    page_state.load_checked_page_state(context)
    page_state.invalidate_ui_cache(*page_state.INVALIDATE_ALL)
    page_state.load_checked_page_state(context)
    assert scan.call_count == 4
    other_root = spec.cosmic_dir.parent / "other" / "cosmic_data"
    other_root.mkdir(parents=True)
    other = SimpleNamespace(data_root=other_root, state_file=lineage.lineage_path(other_root))
    assert page_state.load_checked_page_state(other)[1] == {}
    assert page_state.load_checked_page_state(context)[1]["20240101"] == {"A1", "B1"}


def test_reopen_lists_only_pending_spectra(init_paths, monkeypatch):
    import streamlit as st
    from ramanv2.ui.page_views.cleaning import _load_current_date

    spec, state, path, _ = init_paths
    date = "20240101"
    context = SimpleNamespace(data_root=spec.cosmic_dir, state_file=path)
    folders = cleaning.scan_review_folders(spec.cosmic_dir, [date])
    for folder in folders:
        cleaning.complete_folder(state.cleaning, folder)
    cleaning.reopen_date_review(state.cleaning, date, folders, selected_names={"B1"})
    collect = Mock(wraps=cleaning._collect_paths)
    monkeypatch.setattr(cleaning, "_collect_paths", collect)
    monkeypatch.setattr(st, "session_state", {})
    catalog = _load_current_date(context, state, date, {"A1", "B1"})
    assert list(catalog) == [f"{date}/B1"]
    collect.assert_called_once_with(spec.cosmic_dir, spec.cosmic_dir / date / "B1")
    assert state.cleaning.folder_catalog[date] == {"A1", "B1"}


def test_rescan_retired_dates_and_empty_shift_dirs(tmp_path):
    spec = _build_spec(tmp_path, ["A"])
    root, shift = spec.cosmic_dir, spec.shift_dir
    removed, archived, live, built = ("20240101", "20240102", "20240103", "20240104")
    state = PipelineState()
    write_arc_data(root / archived / "A1/one.arc_data", AXIS, AXIS)
    write_arc_data(root / live / "A1/one.arc_data", AXIS, AXIS)
    initialize_folder_lineage(root)
    lineage.remove_source_folder(root, f"{archived}/A1")
    for date in (removed, archived):
        bead = root / date / BEAD_FOLDER_NAME / "b.arc_data"
        write_arc_data(bead, AXIS, AXIS)
        key = f"{date}/{BEAD_FOLDER_NAME}"
        state.cleaning.folder_catalog[date] = {BEAD_FOLDER_NAME}
        state.cleaning.completed_folder_keys.add(key)
        state.cleaning.bead_review_fingerprints[date] = cleaning.compute_bead_fingerprint(root, date)
    shutil.rmtree(root / removed)
    state.cleaning.current_date_name = removed
    state.cleaning.current_folder_key = f"{removed}/{BEAD_FOLDER_NAME}"
    state.cleaning.folder_catalog[live] = {"A1", "gone"}
    state.cleaning.completed_folder_keys.update({f"{live}/A1", f"{live}/gone"})
    state.affine_completed_dates.update({removed, live})
    (root / archived / "empty").mkdir()
    export = "20240105"
    state.dataset_builds["full_init"] = {
        "pending_dates": [archived, built, live, export], "source_dates": [built], "status": "pending",
        "test_exports": [{"source": f"{export}/A1"}],
    }
    for date in (live, removed):
        (shift / date / "shift").mkdir(parents=True)
    (shift / live / "gone").mkdir()
    write_arc_data(shift / live / "A1/one.arc_data", AXIS, AXIS)
    write_json(shift / built / "shift/affine.json", APPROVED)

    assert cleaning.reconcile_cleaning_records(root, state)
    assert not cleaning.reconcile_cleaning_records(root, state)
    assert state.cleaning.current_date_name is state.cleaning.current_folder_key is None
    assert state.cleaning.completed_folder_keys == {f"{live}/A1", f"{archived}/{BEAD_FOLDER_NAME}"}
    assert set(state.cleaning.bead_review_fingerprints) == {archived}
    assert state.cleaning.completed_date_names == {live}
    write_arc_data(root / live / "A2/two.arc_data", AXIS, AXIS)
    assert cleaning.reconcile_cleaning_records(root, state)
    assert live not in state.cleaning.completed_date_names
    assert state.cleaning.folder_catalog[live] == {"A1", "A2"}
    assert f"{live}/A1" in state.cleaning.completed_folder_keys
    assert not cleaning.reconcile_cleaning_records(root, state)
    assert state.affine_completed_dates == {live}
    assert set(state.dataset_builds["full_init"]["pending_dates"]) == {live, built, export}
    assert not (shift / removed).exists() and not (shift / live / "gone").exists()
    assert not (shift / live / "shift").exists()
    assert (shift / live / "A1/one.arc_data").is_file()
    assert bead.is_file() and (shift / built / "shift/affine.json").is_file()
    record = lineage.load_folder_lineage(root)["folders"][f"{archived}/A1"]
    assert record["deleted_file_count"] == 1 and not record["init_pending"]
    assert archived not in lineage.collect_lineage_date_progress(root)[0]
    write_arc_data(root / archived / "A2/two.arc_data", AXIS, AXIS)
    assert [f.key for f in cleaning.scan_review_folders(
        root, [archived], state.cleaning.folder_catalog, state.cleaning.completed_folder_keys,
    )] == [f"{archived}/A2"]


@pytest.mark.parametrize("action", ["rescan", "rebuild", "purge"])
def test_changed_beads_require_fresh_calibration(init_paths, monkeypatch, action):
    spec, state, state_path, _ = init_paths
    date = "20240101"
    root, shift = spec.cosmic_dir, spec.shift_dir
    key = f"{date}/{BEAD_FOLDER_NAME}"
    axis = np.arange(16.0)
    write_arc_data(root / key / "first.arc_data", axis, axis)
    folder = cleaning.ReviewFolder(key, date, BEAD_FOLDER_NAME, ())
    cleaning.complete_folder(state.cleaning, folder, bead_fingerprint=cleaning.compute_bead_fingerprint(root, date))
    lineage.mark_folders_reviewed(root, [f"{date}/A1", f"{date}/B1"])
    lineage.record_affine_approval(root, date, "test", 1.0, 0.0)
    write_arc_data(root / key / "second.arc_data", axis, axis)

    if action == "purge":
        commit_paths(root, state, state_path, [f"{key}/first.arc_data"], shift_root=shift)
    elif action == "rescan":
        assert cleaning.reconcile_cleaning_records(root, state)
        assert date not in state.affine_completed_dates
        assert not cleaning.reconcile_cleaning_records(root, state)
    else:
        write_pipeline_state(state_path, state)
        monkeypatch.setattr(reconcile, "resolve_selection", lambda **kw: SimpleNamespace(
            spec=spec, hierarchy=spec.hierarchy, test_root=spec.init_test_dir,
        ))
        for _ in range(2):
            reconcile.rebuild_pipeline_records(root, shift, state_path=state_path, dataset_id=spec.dataset_id)
            state = load_pipeline_state(state_path)
            assert key not in state.cleaning.completed_folder_keys
            assert date not in state.affine_completed_dates
            assert date in state.dataset_builds["full_init"]["pending_dates"]

    assert key not in state.cleaning.completed_folder_keys
    record = lineage.load_folder_lineage(root)["folders"][f"{date}/A1"]
    assert record["reviewed"] and record["affine"]["status"] == "pending"
    cleaning.complete_folder(state.cleaning, folder, bead_fingerprint=cleaning.compute_bead_fingerprint(root, date))
    assert calibration.load_date_affine_parameters(shift, date) is None
    analyze = Mock(return_value={"status": "needs_review"})
    monkeypatch.setattr(calibration, "analyze_date", analyze)
    calibration.run_affine_calibration(root, [date], shift)
    analyze.assert_called_once_with(root / date, shift)


@pytest.mark.parametrize("whole_folder", [False, True], ids=["spectrum", "folder"])
def test_removal_snapshot_scope_and_rollback(init_paths, monkeypatch, whole_folder):
    spec, state, state_path, _ = init_paths
    root = spec.cosmic_dir
    folder = cleaning.ReviewFolder("20240101/A1", "20240101", "A1", ())
    source = root / folder.key / "cell1.arc_data"
    manual = root / "delete/manual" / folder.key / "cell2.arc_data"
    archive = root / "delete/folder_delete" / folder.key if whole_folder else root / "delete/manual"
    originals = {source: source.read_bytes(), state_path: state_path.read_bytes()}
    if whole_folder:
        write_arc_data(manual, AXIS, AXIS)
        originals[manual] = manual.read_bytes()

    def commit():
        if whole_folder:
            return cleaning.commit_folder_items(root, state, state_path, folder)
        return commit_paths(root, state, state_path, [source.relative_to(root).as_posix()])

    before = state.to_payload()
    copytree = Mock(wraps=shutil.copytree)
    monkeypatch.setattr(shutil, "copytree", copytree)
    with _expect_state_write_failure(cleaning):
        commit()
    assert state.to_payload() == before and not archive.exists()
    assert all(path.read_bytes() == content for path, content in originals.items())
    # 逐谱移除不复制目录，整夹移除各备份一次活动夹和人工移除夹。
    assert copytree.call_count == (2 if whole_folder else 0)

    result = commit()
    assert not source.parent.exists() and (root / "20240101/B1/cell1.arc_data").is_file()
    target = archive if whole_folder else archive / folder.key
    assert (target / source.name).read_bytes() == originals[source]
    if whole_folder:
        assert len(result.moved_paths) == 2 and not manual.parent.exists()
        assert {p.name for p in target.iterdir()} == {source.name, manual.name}
        assert load_pipeline_state(state_path).dataset_builds["full_init"]["pending_dates"] == [folder.date_name]
    else:
        copytree.assert_not_called()


def _save_transfer_plot(_init_root, output_root, _groups):
    target = output_root / "B.png"
    target.write_bytes(b"fixture")
    return [target]


def _approve_init_sources(spec, date):
    payload = lineage.record_affine_approval(spec.cosmic_dir, date, 1, 1, 0, shift_dir=spec.shift_dir / date)
    lineage.mark_folders_reviewed(spec.cosmic_dir, [key for key in payload["folders"] if key.startswith(f"{date}/")])


def test_full_init_rollback_retry_and_test_transfers(init_paths, monkeypatch):
    spec, state, path, selection = init_paths
    source, = selection
    date = source.split("/")[0]
    _approve_init_sources(spec, date)
    write_arc_data(spec.dataset_dir / "unrelated/A1/cell1.arc_data", AXIS, AXIS)
    # 先模拟状态落盘失败，确认回滚后从原状态重试。
    original = path.read_bytes()
    with _expect_state_write_failure(init_builder):
        init_builder.run_full_init(spec, state, path, None, selected_test_folders=selection)
    for directory in (spec.init_dir, spec.init_test_dir):
        assert (directory / "previous.txt").read_text(encoding="utf-8") == directory.name
    assert path.read_bytes() == original and state.dataset_builds["full_init"] == {"previous": True}
    assert not list(spec.dataset_dir.glob(".*.tmp"))

    report = init_builder.run_full_init(spec, state, path, None, selected_test_folders=selection)
    assert report["count"]["file_count"] == report["init_output_files"] == 1
    assert report["test_files"] == 1
    assert load_pipeline_state(path).dataset_builds["full_init"] == report
    write_arc_data(spec.cosmic_dir / source / "cell2.arc_data", AXIS, AXIS)
    mapping = _build_mapping("B")
    result = calibration.run_folder_offset(
        spec.cosmic_dir, spec.shift_dir, spec.init_dir, mapping, state, path, source, 0.5, spec.fig_dir,
    )
    assert result["test_updated"]
    report = state.dataset_builds["full_init"]
    assert report["test_files"] == report["test_source_files"] == report["test_output_files"] == 2
    assert report["date_stats"][date]["output_files"] == 3

    monkeypatch.setattr(dataset_sync, "build_prefix_plots_for_groups", _save_transfer_plot)
    other = "20240102/C1"
    config = {"dataset_id": "SAMPLE", "default_test_folders": [other, source]}
    write_json(spec.config_path, config)
    original_config = spec.config_path.read_bytes()
    original = path.read_bytes()
    test_group = spec.init_test_dir / report["test_exports"][0]["target"]
    with _expect_state_write_failure(dataset_sync):
        dataset_sync.run_test_to_init(spec.cosmic_dir, spec.init_dir, mapping, state, path, source, spec.hierarchy)
    assert path.read_bytes() == original and (test_group / "cell2.arc_data").is_file()
    assert spec.config_path.read_bytes() == original_config
    assert not (spec.init_dir / "G" / test_group.name).exists()
    assert not (spec.fig_dir / "G/B.png").exists()
    dataset_sync.run_test_to_init(spec.cosmic_dir, spec.init_dir, mapping, state, path, source, spec.hierarchy)
    report = state.dataset_builds["full_init"]
    assert report["test_files"] == report["date_stats"][date]["test_files"] == 0
    assert report["selected_test_folders"] == []
    assert file_ops.read_json(spec.config_path) == {**config, "default_test_folders": [other]}
    with db.connect(path) as connection:
        counts = connection.execute(
            "SELECT kind, file_count FROM outputs WHERE source_id = ? AND output_fingerprint IS NOT NULL", (source,),
        ).fetchall()
    assert dict(counts) == {"shift": 2, "init": 2}
    assert report["init_output_files"] == report["count"]["file_count"] == 3
    dataset_sync.run_init_to_test(spec.cosmic_dir, spec.init_dir, mapping, state, path, source, spec.hierarchy)
    report = load_pipeline_state(path).dataset_builds["full_init"]
    assert report["selected_test_folders"] == selection
    assert file_ops.read_json(spec.config_path) == config
    stale = db.check_database(path.parent, spec.cosmic_dir)["stale_outputs"]
    assert f"{source}:test" not in stale and f"{source}:shift" not in stale
    assert report["test_files"] == report["date_stats"][date]["test_files"] == 2
    assert report["init_output_files"] == 1


def test_transfer_persists_empty_defaults_and_rolls_back_config_failure(init_paths, monkeypatch):
    spec, state, path, selection = init_paths
    _approve_init_sources(spec, selection[0].split("/")[0])
    init_builder.run_full_init(spec, state, path, None, selected_test_folders=selection)
    args = spec.cosmic_dir, spec.init_dir, _build_mapping("B"), state, path, selection[0], spec.hierarchy
    monkeypatch.setattr(dataset_sync, "build_prefix_plots_for_groups", _save_transfer_plot)
    original = path.read_bytes()
    target = state.dataset_builds["full_init"]["test_exports"][0]["target"]

    def fail_write(config_path, payload):
        write_json(config_path, payload)
        raise OSError("config write failed")

    with monkeypatch.context() as patch:
        patch.setattr(dataset_sync, "write_json", fail_write)
        with pytest.raises(OSError, match="config write failed"):
            dataset_sync.run_test_to_init(*args)
    assert not spec.config_path.exists() and path.read_bytes() == original
    assert (spec.init_test_dir / target).is_dir() and not (spec.fig_dir / "G/B.png").exists()
    # 首次迁移固定实际分流，最后一夹移回后保留空列表，避免重新触发自动选择。
    dataset_sync.run_test_to_init(*args)
    assert file_ops.read_json(spec.config_path)["default_test_folders"] == []


def test_default_test_sources_only_use_available_folders():
    candidates = [f"2024010{i}/A1" for i in range(1, 6)] + ["20240101/B1"]
    assert init_builder.resolve_default_test_sources(None, candidates) == ["20240103/A1"]
    assert init_builder.resolve_default_test_sources((), candidates) == []
    assert init_builder.resolve_default_test_sources(("20240101/B1", "20240102/B1"), candidates) == ["20240101/B1"]


@pytest.mark.parametrize("init_paths", ["20190101"], indirect=True)
def test_analysis_refresh_and_archive_only_confirmed_peak(init_paths, monkeypatch):
    from ramanv2.data import heterogeneity
    from ramanv2.pipeline.anomaly_removal import build_removal_targets, execute_analysis_removal

    spec, state, state_path, _ = init_paths
    mapping = _build_mapping("A", "B")
    key = "20190101/A1"
    names = [f"cell{i // 2 + 2}_Area01_{i % 2:03}.arc_data" for i in range(20)]
    for root in (spec.cosmic_dir, spec.shift_dir):
        for name in names:
            (root / key / name).write_text("1 2", encoding="utf-8")
    axis = heterogeneity.expected_wavenumbers(heterogeneity.INPUT_CONFIG)
    base = np.sin(axis / 15) + np.cos(axis / 25)
    bump = 3.6 * np.exp(-0.5 * ((axis - 755) / 6) ** 2)
    preprocess = Mock(side_effect=lambda p, cfg: base + bump if p.name == names[0] else base.copy())
    monkeypatch.setattr(heterogeneity, "preprocess_sample", preprocess)

    def scan():
        return heterogeneity.analyze_library(spec.shift_dir, mapping, cosmic_folder_keys={key})

    report = scan()
    assert report.scanned_samples == 21 and report.folders[0].auto_candidate_count == 1
    selected = [f"{key}/{names[0]}"]
    write_arc_data(spec.shift_dir / "20190101/B1/cell2.arc_data", AXIS, AXIS)
    assert len(build_removal_targets(spec.cosmic_dir, spec.shift_dir, report, selected)) == 1
    calls = preprocess.call_count
    (spec.shift_dir / key / names[1]).write_text("1 200", encoding="utf-8")
    args = spec.cosmic_dir, spec.shift_dir, state, state_path
    with pytest.raises(ValueError, match="重新分析"):
        execute_analysis_removal(*args, report, selected)
    refreshed = scan()
    assert preprocess.call_count == calls + 1
    result = execute_analysis_removal(*args, refreshed, selected)
    assert result["shift_removed_count"] == 1
    archive = spec.dataset_dir / "analysis_delete" / selected[0]
    assert archive.is_file() and archive.with_suffix(".png").is_file()
    assert (spec.cosmic_dir / key / names[1]).is_file()
    assert not (spec.shift_dir / selected[0]).exists()
    entry = lineage.load_folder_lineage(spec.cosmic_dir)["folders"][key]["files"][names[0]]
    assert entry["reason"] == "局部异峰"


def test_source_suffix_numbering_stays_stable_after_deleting_01(tmp_path):
    spec = _build_spec(tmp_path, ("A",))
    mapping = _build_mapping("A")
    dates = ("20240101", "20240102")
    for date in dates:
        write_json(spec.shift_dir / date / "shift" / "affine.json", APPROVED)
    sources = ("20240101/A01", "20240101/A02", "20240102/A01")
    for root in (spec.cosmic_dir, spec.shift_dir):
        for source in sources:
            write_arc_data(root / source / "cell1.arc_data", AXIS, AXIS)
    state = PipelineState(affine_completed_dates=set(dates))
    state_path = pipeline_state_path_for_spec(spec)
    write_pipeline_state(state_path, state)
    for date in dates:
        _approve_init_sources(spec, date)

    def rebuild():
        init_builder.run_full_init(spec, state, state_path, mapping, selected_test_folders=[])

    first, second, other = [spec.init_dir / "G" / name for name in ("A20240101_01", "A20240101_02", "A20240102_01")]
    rebuild()
    assert all(folder.is_dir() for folder in (first, second, other))

    # 日期更新和全量重建都不能把剩下的 _02 重新编号为 _01。
    for root in (spec.cosmic_dir, spec.shift_dir):
        shutil.rmtree(root / sources[0])
    dataset_sync.run_date_dataset_update(
        spec.cosmic_dir, spec.shift_dir, spec.init_dir, mapping, state, state_path, ["20240101"], [], hierarchy=spec.hierarchy,
    )
    assert not first.exists() and second.is_dir() and other.is_dir()
    rebuild()
    assert not first.exists() and second.is_dir() and other.is_dir()


def test_train_and_figures_keep_previous_version_on_publication_failure(tmp_path, monkeypatch):
    from ramanv2.core.config import DataBuildConfig, InputConfig
    from ramanv2.data.builders import train_test
    from ramanv2.data.profiles import DatasetProfile

    profile = DatasetProfile("SAMPLE", "Sample")
    train_dir = tmp_path / profile.root_train_clean
    fig_dir = tmp_path / profile.root_train_fig
    for directory in (train_dir, fig_dir):
        directory.mkdir()
        (directory / "previous.txt").write_text(directory.name, encoding="utf-8")
    axis = np.linspace(380.0, 1820.0, 64)
    write_arc_data(
        tmp_path / "init" / "AA" / "AA20240101_01" / "cell1.arc_data",
        axis,
        100.0 + 10.0 * np.sin(axis / 120.0),
    )
    monkeypatch.setattr(train_test, "_resolve_build_worker_count", lambda: 1)
    rename_directory = file_ops.rename_directory

    def fail_publishing(source, target):
        if target == fig_dir and (source / "_summary").is_dir():
            raise OSError("forced publication failure")
        return rename_directory(source, target)

    monkeypatch.setattr(file_ops, "rename_directory", fail_publishing)
    with pytest.raises(OSError, match="forced publication failure"):
        train_test.build_train(
            profile, tmp_path, DataBuildConfig(min_samples_per_class=1),
            InputConfig(target_points=32, bad_bands=()), hierarchy=HierarchySpec.flat(),
        )

    for directory in (train_dir, fig_dir):
        assert (directory / "previous.txt").read_text(encoding="utf-8") == directory.name
        assert [path.name for path in directory.iterdir()] == ["previous.txt"]
    assert not list(tmp_path.glob(".*.tmp"))
