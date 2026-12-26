from dataclasses import replace
from pathlib import Path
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
from ramanv2.pipeline import calibration, cleaning, dataset_sync, db, folder_ingest, lineage, reconcile, supplement
from ramanv2.pipeline.cleaning import commit_paths
from ramanv2.pipeline.folder_ingest import FolderIngestRequest, run_folder_ingest, scan_raw_batches
from ramanv2.pipeline.lineage import initialize_folder_lineage, record_output_path
from ramanv2.pipeline.state import (
    PipelineState,
    load_pipeline_state,
    pipeline_state_path_for_spec,
    write_pipeline_state,
)
from ramanv2.ui import page_state


@pytest.fixture
def init_paths(tmp_path):
    date = "20240101"
    hierarchy = HierarchySpec(
        (HierarchyLevel("level_1", "group", True), HierarchyLevel("level_2", "prefix")),
        {"level_1": {"A": "G", "B": "G"}, "level_2": {"A": "A", "B": "B"}},
        explicit=True,
    )
    spec = DatasetSpec("SAMPLE", "Sample", tmp_path, tmp_path / "\u5149\u8c31", (), hierarchy)
    axis = np.linspace(400, 1800, 16)
    for root in (spec.cosmic_dir, spec.shift_dir):
        for group in ("A1", "B1"):
            write_arc_data(root / date / group / "cell1.arc_data", axis, axis)
    write_json(spec.shift_dir / date / "shift" / "affine.json", {"status": "manual_approved", "scale": 1.0, "offset": 0.0})
    extra = tmp_path / "extra"
    write_arc_data(extra / "cell1.arc_data", axis, axis)
    plan = supplement.SupplementPlan(
        groups=(supplement.SupplementGroup("extra", "A", "G", extra, Path("G/A20230101_01"), 1),),
        errors=(),
        unbacked_init_folders=(),
    )
    for root in (spec.init_dir, spec.init_test_dir):
        root.mkdir()
        (root / "previous.txt").write_text(root.name, encoding="utf-8")
    state = PipelineState(affine_completed_dates={date}, dataset_builds={"full_init": {"previous": True}})
    state_path = pipeline_state_path_for_spec(spec)
    write_pipeline_state(state_path, state)
    initialize_folder_lineage(spec.cosmic_dir)
    return spec, state, state_path, plan, [f"{date}/B1"]


def run_full_init_fixture(args):
    spec, state, state_path, plan, selection = args
    return supplement.run_full_init(spec, state, state_path, None,
                                    selected_test_folders=selection, plan=plan)


def test_review_drafts_keep_downstream_cache_until_commit(init_paths, monkeypatch):
    spec, state, state_path, _, _ = init_paths
    context = SimpleNamespace(data_root=spec.cosmic_dir, state_file=state_path)
    collect = Mock(wraps=page_state.collect_lineage_date_progress)
    monkeypatch.setattr(page_state, "collect_lineage_date_progress", collect)
    revision = page_state.pipeline_lineage_revision(context)
    assert not page_state.load_page_state(context).cleaning.marked_paths

    relative = "20240101/A1/cell1.arc_data"
    cleaning.mark_paths(state.cleaning, [relative], "manual_selection")
    write_pipeline_state(state_path, state)
    assert page_state.load_page_state(context).cleaning.marked_paths == {relative}
    assert page_state.pipeline_lineage_revision(context) == revision
    assert collect.call_count == 1

    commit_paths(spec.cosmic_dir, state, state_path, [relative])
    assert page_state.pipeline_lineage_revision(context) != revision
    assert not page_state.load_page_state(context).cleaning.marked_paths
    assert collect.call_count == 2


def test_cleaning_and_ingest_scope_to_changed_date(init_paths, monkeypatch):
    spec, state, state_path, _, _ = init_paths
    date, other_date = "20240101", "20240102"
    axis = np.linspace(400, 1800, 16)
    for root, current in ((spec.cosmic_dir, other_date), (spec.shift_dir, other_date)):
        write_arc_data(root / current / "A1" / "cell1.arc_data", axis, axis)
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
    spec, state, state_path, _, _ = init_paths
    date, key = "20240101", "20240101/A1"
    raw, target = spec.raw_dir / key, spec.cosmic_dir / key
    axis = np.linspace(400, 1800, 16)
    for i in range(spec.cosmic_removal.min_spectra):
        write_arc_data(raw / f"cell{i}.arc_data", axis, np.full_like(axis, 100))
    current = target / "cell1.arc_data"
    original = (raw / "cell1.arc_data").read_bytes()
    write_arc_data(current, axis + 2, axis)
    archived = spec.cosmic_dir / "delete/manual" / key / "cell0.arc_data"
    write_arc_data(archived, axis, axis)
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
    np.testing.assert_allclose(read_arc_data(current), [axis + 2, np.full_like(axis, 100)])
    saved = load_pipeline_state(state_path)
    assert key not in saved.cleaning.completed_folder_keys and date not in saved.affine_completed_dates
    record = lineage.load_folder_lineage(spec.cosmic_dir)["folders"][key]
    assert not record["reviewed"] and record["init_pending"]
    assert run_folder_ingest(request)["status"] == "unchanged"
    assert (raw / "cell1.arc_data").read_bytes() == original


def test_bead_regeneration_invalidates_existing_fit_only_when_changed(init_paths):
    spec, state, state_path, _, _ = init_paths
    date = "20240101"
    raw = spec.raw_dir / date / BEAD_FOLDER_NAME
    target = spec.cosmic_dir / date / BEAD_FOLDER_NAME
    axis = np.arange(16.0)
    for folder in (raw, target):
        write_arc_data(folder / "bead.arc_data", axis, axis)
    bead_key = f"{date}/{BEAD_FOLDER_NAME}"
    bead_fp = cleaning.compute_bead_fingerprint(spec.cosmic_dir, date)
    for key in (f"{date}/A1", f"{date}/B1"):
        lineage.mark_folders_reviewed(spec.cosmic_dir, [key], reviewed=True)
        state.cleaning.folder_catalog.setdefault(date, set()).add(key.split("/")[1])
        state.cleaning.completed_folder_keys.add(key)
    cleaning.complete_folder(
        state.cleaning,
        cleaning.ReviewFolder(bead_key, date, BEAD_FOLDER_NAME, ()),
        bead_fingerprint=bead_fp,
    )
    write_pipeline_state(state_path, state)

    request = FolderIngestRequest(spec, raw, date, BEAD_FOLDER_NAME, bead=True, regenerate=True, apply=True)
    assert not run_folder_ingest(request)["applied"]
    assert calibration.load_date_affine_parameters(spec.shift_dir, date) == (1, 0)
    unchanged_state = load_pipeline_state(state_path)
    assert bead_key in unchanged_state.cleaning.completed_folder_keys
    assert unchanged_state.cleaning.bead_review_fingerprints[date] == bead_fp

    write_arc_data(raw / "bead.arc_data", axis, axis + 1)
    assert run_folder_ingest(request)["applied"]
    assert calibration.load_date_affine_parameters(spec.shift_dir, date) is None
    np.testing.assert_array_equal(read_arc_data(target / "bead.arc_data")[1], axis + 1)
    updated_state = load_pipeline_state(state_path)
    assert bead_key not in updated_state.cleaning.completed_folder_keys
    assert date not in updated_state.cleaning.bead_review_fingerprints
    assert date not in updated_state.cleaning.completed_date_names
    assert f"{date}/A1" in updated_state.cleaning.completed_folder_keys
    assert f"{date}/B1" in updated_state.cleaning.completed_folder_keys


def test_bead_review_state_isolated_across_import_reopen_regenerate_and_disk_change(init_paths, monkeypatch):
    spec, state, state_path, _, _ = init_paths
    date = "20250101"
    axis = np.linspace(400, 1800, 16)
    bead_key = f"{date}/{BEAD_FOLDER_NAME}"

    # 1) 首次导入新日期（普通样本 + 小球）：两者均需审核；只审完普通样本时日期仍未完成。
    raw_a1 = spec.raw_dir / date / "A1"
    raw_bead = spec.raw_dir / date / BEAD_FOLDER_NAME
    for idx in range(spec.cosmic_removal.min_spectra):
        write_arc_data(raw_a1 / f"cell{idx}.arc_data", axis, np.full_like(axis, 100.0))
    write_arc_data(raw_bead / "bead1.arc_data", axis, axis)
    assert run_folder_ingest(FolderIngestRequest(spec, raw_a1, date, "A1", apply=True))["applied"]
    assert run_folder_ingest(FolderIngestRequest(spec, raw_bead, date, BEAD_FOLDER_NAME, bead=True, apply=True))["applied"]

    state = load_pipeline_state(state_path)
    assert state.cleaning.folder_catalog[date] == {"A1", BEAD_FOLDER_NAME}
    assert f"{date}/A1" not in state.cleaning.completed_folder_keys
    assert bead_key not in state.cleaning.completed_folder_keys
    assert date not in state.cleaning.completed_date_names

    # 先完成普通样本 A1，此时小球尚未审核，lineage + page_state 均不能将该日期视为已完成。
    cleaning.complete_folder(state.cleaning, cleaning.ReviewFolder(f"{date}/A1", date, "A1", ()))
    lineage.mark_folders_reviewed(spec.cosmic_dir, [f"{date}/A1"], reviewed=True)
    write_pipeline_state(state_path, state)
    context = SimpleNamespace(data_root=spec.cosmic_dir, state_file=state_path, shift_root=spec.shift_dir)
    assert date not in page_state.load_page_state(context).cleaning.completed_date_names

    # 完成小球审核并记录指纹后，日期完成；重复 reconcile 无多余变更（不触发写盘）。
    bead_fp = cleaning.compute_bead_fingerprint(spec.cosmic_dir, date)
    assert bead_fp is not None
    cleaning.complete_folder(
        state.cleaning,
        cleaning.ReviewFolder(bead_key, date, BEAD_FOLDER_NAME, ()),
        bead_fingerprint=bead_fp,
    )
    write_pipeline_state(state_path, state)
    assert date in page_state.load_page_state(context).cleaning.completed_date_names
    assert not cleaning.reconcile_cleaning_records(spec.cosmic_dir, state.cleaning)

    # 2) 新增普通样本文件夹 A2：保留小球完成状态，只排队审核 A2。
    raw_a2 = spec.raw_dir / date / "A2"
    for idx in range(spec.cosmic_removal.min_spectra):
        write_arc_data(raw_a2 / f"cell{idx}.arc_data", axis, np.full_like(axis, 120.0))
    assert run_folder_ingest(FolderIngestRequest(spec, raw_a2, date, "A2", apply=True))["applied"]
    state = load_pipeline_state(state_path)
    assert bead_key in state.cleaning.completed_folder_keys
    assert state.cleaning.bead_review_fingerprints[date] == bead_fp
    assert f"{date}/A1" in state.cleaning.completed_folder_keys
    assert f"{date}/A2" not in state.cleaning.completed_folder_keys
    assert date not in state.cleaning.completed_date_names
    pending_after_add = cleaning.scan_review_folders(
        spec.cosmic_dir, [date], state.cleaning.folder_catalog, state.cleaning.completed_folder_keys,
    )
    assert [folder.key for folder in pending_after_add] == [f"{date}/A2"]
    cleaning.complete_folder(state.cleaning, cleaning.ReviewFolder(f"{date}/A2", date, "A2", ()))
    lineage.mark_folders_reviewed(spec.cosmic_dir, [f"{date}/A2"], reviewed=True)
    write_pipeline_state(state_path, state)

    # 3) 重新审核已完成日期：小球未变化时只重置普通样本，保留小球审核与校准记录。
    write_json(spec.shift_dir / date / "shift" / "affine.json", {"status": "manual_approved", "scale": 1.0, "offset": 0.0})
    folders = [
        cleaning.ReviewFolder(f"{date}/{name}", date, name, ())
        for name in sorted(cleaning.scan_review_folder_names(spec.cosmic_dir / date))
    ]
    reopened = cleaning.reopen_date_review(
        state.cleaning,
        date,
        folders,
        bead_fingerprint=cleaning.compute_bead_fingerprint(spec.cosmic_dir, date),
    )
    assert {folder.key for folder in reopened} == {f"{date}/A1", f"{date}/A2"}
    assert bead_key in state.cleaning.completed_folder_keys
    assert state.cleaning.bead_review_fingerprints[date] == bead_fp
    assert date not in state.cleaning.completed_date_names
    assert calibration.load_date_affine_parameters(spec.shift_dir, date) == (1.0, 0.0)
    for folder in reopened:
        cleaning.complete_folder(state.cleaning, folder)
    assert date in state.cleaning.completed_date_names
    write_pipeline_state(state_path, state)

    # 4) 重新生成普通样本 A1：小球保持完成，只重审 A1。
    write_arc_data(spec.cosmic_dir / date / "A1" / "cell0.arc_data", axis, np.full_like(axis, 50.0))
    assert run_folder_ingest(FolderIngestRequest(spec, raw_a1, date, "A1", regenerate=True, apply=True))["applied"]
    state = load_pipeline_state(state_path)
    assert f"{date}/A1" not in state.cleaning.completed_folder_keys
    assert bead_key in state.cleaning.completed_folder_keys
    assert state.cleaning.bead_review_fingerprints[date] == bead_fp
    cleaning.complete_folder(state.cleaning, cleaning.ReviewFolder(f"{date}/A1", date, "A1", ()))
    lineage.mark_folders_reviewed(spec.cosmic_dir, [f"{date}/A1"], reviewed=True)
    write_pipeline_state(state_path, state)

    # 5a) 小球数据变化后再触发重新审核：小球也会重新进入待审核队列。
    write_arc_data(spec.cosmic_dir / date / BEAD_FOLDER_NAME / "bead1.arc_data", axis, axis + 5.0)
    changed_fp = cleaning.compute_bead_fingerprint(spec.cosmic_dir, date)
    assert changed_fp != bead_fp
    reopened_with_bead = cleaning.reopen_date_review(
        state.cleaning,
        date,
        folders,
        bead_fingerprint=changed_fp,
    )
    assert {folder.key for folder in reopened_with_bead} == {f"{date}/A1", f"{date}/A2", bead_key}
    assert bead_key not in state.cleaning.completed_folder_keys
    for folder in reopened_with_bead:
        cleaning.complete_folder(
            state.cleaning,
            folder,
            bead_fingerprint=changed_fp if folder.folder_name == BEAD_FOLDER_NAME else None,
        )
    write_pipeline_state(state_path, state)

    # 5b) 磁盘上小球文件再次变化：reconcile 自动失效小球审核状态（普通样本仍保持完成）。
    write_arc_data(spec.cosmic_dir / date / BEAD_FOLDER_NAME / "bead2.arc_data", axis, axis + 8.0)
    assert cleaning.reconcile_cleaning_records(spec.cosmic_dir, state.cleaning)
    assert bead_key not in state.cleaning.completed_folder_keys
    assert date not in state.cleaning.bead_review_fingerprints
    assert date not in state.cleaning.completed_date_names
    assert f"{date}/A1" in state.cleaning.completed_folder_keys
    assert f"{date}/A2" in state.cleaning.completed_folder_keys

    # 再次完成小球后，验证 rebuild_pipeline_records 保留未变小球的审核状态与指纹，变更后则失效。
    new_bead_fp = cleaning.compute_bead_fingerprint(spec.cosmic_dir, date)
    cleaning.complete_folder(
        state.cleaning,
        cleaning.ReviewFolder(bead_key, date, BEAD_FOLDER_NAME, ()),
        bead_fingerprint=new_bead_fp,
    )
    write_pipeline_state(state_path, state)
    monkeypatch.setattr(
        reconcile,
        "resolve_selection",
        lambda **kwargs: SimpleNamespace(spec=spec, hierarchy=spec.hierarchy, test_root=spec.init_test_dir),
    )
    reconcile.rebuild_pipeline_records(spec.cosmic_dir, spec.shift_dir, None, state_path, dataset_id=spec.dataset_id)
    rebuilt = load_pipeline_state(state_path)
    assert bead_key in rebuilt.cleaning.completed_folder_keys
    assert rebuilt.cleaning.bead_review_fingerprints[date] == new_bead_fp
    assert date in rebuilt.cleaning.completed_date_names

    # 删除一条小球谱会清掉小球完成状态和指纹，并使仿射失效。
    commit_paths(spec.cosmic_dir, rebuilt, state_path, [f"{date}/{BEAD_FOLDER_NAME}/bead2.arc_data"], shift_root=spec.shift_dir)
    after_purge = load_pipeline_state(state_path)
    assert bead_key not in after_purge.cleaning.completed_folder_keys
    assert date not in after_purge.cleaning.bead_review_fingerprints
    assert date not in after_purge.cleaning.completed_date_names


@pytest.mark.parametrize("action", ["rescan", "rebuild", "pending", "purge"])
def test_changed_beads_require_fresh_calibration(init_paths, monkeypatch, action):
    spec, state, state_path, _, _ = init_paths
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
        if action == "pending":
            # 旧版已撤销审核并清除指纹，但曾批准的报告还在。
            state.cleaning.completed_folder_keys.remove(key)
            state.cleaning.bead_review_fingerprints.clear()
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


def test_reopen_preserves_legacy_bead_without_stored_fingerprint(init_paths):
    spec, state, state_path, _, _ = init_paths
    date = "20240101"
    bead_key = f"{date}/{BEAD_FOLDER_NAME}"
    axis = np.linspace(400, 1800, 16)
    write_arc_data(spec.cosmic_dir / date / BEAD_FOLDER_NAME / "bead1.arc_data", axis, axis)

    # 模拟旧版 rebuild-records 状态：completed_folder_keys 不含小球，但 affine.json 已 manual_approved。
    state.cleaning.folder_catalog[date] = {"A1", "B1"}
    state.cleaning.completed_folder_keys = {f"{date}/A1", f"{date}/B1"}
    state.cleaning.completed_date_names = {date}
    state.cleaning.bead_review_fingerprints = {}
    assert cleaning.sync_legacy_approved_bead(spec.cosmic_dir, spec.shift_dir, state.cleaning, date)
    folders = [
        cleaning.ReviewFolder(f"{date}/{name}", date, name, ())
        for name in sorted(cleaning.scan_review_folder_names(spec.cosmic_dir / date))
    ]
    reopened = cleaning.reopen_date_review(
        state.cleaning,
        date,
        folders,
        bead_fingerprint=cleaning.compute_bead_fingerprint(spec.cosmic_dir, date),
    )
    assert {folder.key for folder in reopened} == {f"{date}/A1", f"{date}/B1"}
    assert bead_key in state.cleaning.completed_folder_keys
    assert state.cleaning.bead_review_fingerprints[date] == cleaning.compute_bead_fingerprint(spec.cosmic_dir, date)

    # 模拟旧版 UI 状态：completed_folder_keys 含小球但缺少 bead_review_fingerprints；reopen 保留并补齐指纹。
    state.cleaning.bead_review_fingerprints.clear()
    reopened_again = cleaning.reopen_date_review(
        state.cleaning,
        date,
        folders,
        bead_fingerprint=cleaning.compute_bead_fingerprint(spec.cosmic_dir, date),
    )
    assert {folder.key for folder in reopened_again} == {f"{date}/A1", f"{date}/B1"}
    assert bead_key in state.cleaning.completed_folder_keys
    assert state.cleaning.bead_review_fingerprints[date] == cleaning.compute_bead_fingerprint(spec.cosmic_dir, date)
    write_pipeline_state(state_path, state)


def test_cleaning_snapshots_only_selected_spectra_and_rolls_back(init_paths, monkeypatch):
    spec, state, state_path, _, _ = init_paths
    relative = "20240101/A1/cell1.arc_data"
    source = spec.cosmic_dir / relative
    data = source.read_bytes()
    original_database = state_path.read_bytes()

    def forbid_folder_snapshot(*args, **kwargs):
        pytest.fail("逐谱提交不应复制目录")

    def fail_after_write(path, new_state):
        write_pipeline_state(path, new_state)
        raise RuntimeError("状态写入后失败")

    monkeypatch.setattr(file_ops.shutil, "copytree", forbid_folder_snapshot)
    with monkeypatch.context() as patch:
        patch.setattr(cleaning, "write_pipeline_state", fail_after_write)
        with pytest.raises(RuntimeError, match="状态写入后失败"):
            commit_paths(spec.cosmic_dir, state, state_path, [relative])
    assert source.read_bytes() == data
    assert state_path.read_bytes() == original_database
    archive = spec.cosmic_dir / "delete" / "manual"
    assert not archive.exists()
    assert (spec.cosmic_dir / "20240101/B1/cell1.arc_data").is_file()

    commit_paths(spec.cosmic_dir, state, state_path, [relative])
    assert not source.parent.exists()
    assert (archive / relative).read_bytes() == data


def test_full_init_and_test_transfers_keep_counts_and_state(init_paths, monkeypatch):
    spec, state, path, _, selection = init_paths
    source, = selection
    date = source.split("/")[0]
    report = run_full_init_fixture(init_paths)
    assert report["count"]["file_count"] == 2
    assert report["init_output_files"] == 2
    assert report["supplement"]["file_count"] == report["test_files"] == 1
    assert load_pipeline_state(path).dataset_builds["full_init"] == report
    axis = np.linspace(400, 1800, 16)
    write_arc_data(spec.cosmic_dir / source / "cell2.arc_data", axis, axis)
    mapping = DatasetMapping(("genus", "prefix"), "prefix", "genus", {"B": {"genus": "G", "prefix": "B"}})
    result = calibration.run_folder_offset(
        spec.cosmic_dir, spec.shift_dir, spec.init_dir, mapping, state, path, source, 0.5, spec.fig_dir,
    )
    assert result["test_updated"]
    report = state.dataset_builds["full_init"]
    assert report["test_files"] == report["test_source_files"] == report["test_output_files"] == 2
    assert report["date_stats"][date]["output_files"] == 3

    def save_plot(_init_root, output_root, _groups):
        target = output_root / "B.png"
        target.write_bytes(b"fixture")
        return [target]

    monkeypatch.setattr(dataset_sync, "build_prefix_plots_for_groups", save_plot)
    dataset_sync.run_test_to_init(spec.cosmic_dir, spec.init_dir, mapping, state, path, source, spec.hierarchy)
    report = state.dataset_builds["full_init"]
    assert report["test_files"] == report["date_stats"][date]["test_files"] == 0
    assert report["selected_test_folders"] == []
    assert report["init_output_files"] == report["count"]["file_count"] == 4
    dataset_sync.run_init_to_test(spec.cosmic_dir, spec.init_dir, mapping, state, path, source, spec.hierarchy)
    report = load_pipeline_state(path).dataset_builds["full_init"]
    assert report["selected_test_folders"] == selection
    assert report["test_files"] == report["date_stats"][date]["test_files"] == 2
    assert report["init_output_files"] == 2


def test_full_init_failure_keeps_previous_directories_and_database(init_paths, monkeypatch):
    spec, state, state_path, _, _ = init_paths
    original_database = state_path.read_bytes()

    def fail_state_write(path, new_state):
        write_pipeline_state(path, new_state)
        raise RuntimeError("forced failure")

    monkeypatch.setattr(supplement, "write_pipeline_state", fail_state_write)
    with pytest.raises(RuntimeError, match="forced failure"):
        run_full_init_fixture(init_paths)
    assert (spec.init_dir / "previous.txt").read_text(encoding="utf-8") == "init"
    assert (spec.init_test_dir / "previous.txt").read_text(encoding="utf-8") == "init_test"
    assert state_path.read_bytes() == original_database
    assert state.dataset_builds["full_init"] == {"previous": True}
    assert not list(spec.dataset_dir.glob(".*.tmp"))


def test_optional_supplement_discovery_default_skip_and_custom_dir(init_paths):
    spec, state, state_path, _, selection = init_paths
    mapping = DatasetMapping(("genus", "prefix"), "prefix", "genus", {"A": {"genus": "G", "prefix": "A"}, "B": {"genus": "G", "prefix": "B"}})
    axis = np.linspace(400, 1800, 16)
    custom_root = spec.dataset_dir / "custom_batch"
    write_arc_data(custom_root / "A20230101_02" / "cell1.arc_data", axis, axis)
    (spec.dataset_dir / ".hidden_dir").mkdir()
    (spec.dataset_dir / "fig_train").mkdir()

    # 仅列出非保留且非隐藏的子目录，不写死补充目录名称。
    candidates = supplement.list_supplement_candidate_dirs(spec.dataset_dir)
    assert candidates == (custom_root.resolve(),)

    report_with = supplement.run_full_init(
        spec, state, state_path, mapping, selected_test_folders=selection, supplement_roots=[custom_root],
    )
    published = spec.init_dir / "G" / "A20230101_02"
    assert (published / "cell1.arc_data").is_file()
    assert report_with["supplement"]["folder_count"] == report_with["supplement"]["file_count"] == 1
    assert report_with["count"]["file_count"] == 2

    report_default = supplement.run_full_init(
        spec, state, state_path, mapping, selected_test_folders=selection,
    )
    assert not published.exists()
    assert report_default["supplement"] == {
        "status": "ready",
        "folder_count": 0,
        "file_count": 0,
        "targets": [],
    }
    assert report_default["count"]["file_count"] == 1
    assert report_default["test_files"] == 1


def test_full_init_rejects_supplement_with_test_group_name(init_paths):
    spec, state, state_path, plan, selection = init_paths
    group = "B20240101_01"
    duplicate = spec.dataset_dir / "custom_batch" / group / "cell1.arc_data"
    duplicate.parent.mkdir(parents=True)
    duplicate.write_bytes((spec.shift_dir / selection[0] / duplicate.name).read_bytes())
    conflicting_plan = replace(
        plan, groups=(supplement.SupplementGroup(group, "B", "G", duplicate.parent, Path("G") / group, 1),),
    )
    original_database = state_path.read_bytes()

    with pytest.raises(ValueError, match=f"init_test.*{group}"):
        supplement.run_full_init(spec, state, state_path, None, selected_test_folders=selection, plan=conflicting_plan)

    assert (spec.init_dir / "previous.txt").is_file()
    assert (spec.init_test_dir / "previous.txt").is_file()
    assert state_path.read_bytes() == original_database


def test_anomaly_gate_and_scan_allow_shift_only_without_supplement(init_paths):
    from ramanv2.data.heterogeneity import scan_analysis_folders
    from ramanv2.pipeline.anomaly_removal import check_analysis_gate

    spec, _, _, _, _ = init_paths
    mapping = DatasetMapping(("genus", "prefix"), "prefix", "genus", {"A": {"genus": "G", "prefix": "A"}, "B": {"genus": "G", "prefix": "B"}})
    gate = check_analysis_gate(
        spec.cosmic_dir,
        spec.shift_dir,
        None,
        spec.init_dir,
        mapping,
        {"20240101": {"A1", "B1"}},
        {"20240101/A1", "20240101/B1"},
        hierarchy=spec.hierarchy,
    )
    assert gate.ready_enable is True
    folders = scan_analysis_folders(spec.shift_dir, None, mapping)
    assert {folder.folder_key for folder in folders} == {"20240101/A1", "20240101/B1"}


def test_analysis_refresh_and_archive_only_confirmed_peak(init_paths, monkeypatch):
    from ramanv2.data import heterogeneity
    from ramanv2.pipeline.anomaly_removal import execute_analysis_removal

    spec, state, state_path, _, _ = init_paths
    mapping = DatasetMapping(("genus", "prefix"), "prefix", "genus", {
        label: {"genus": "G", "prefix": label} for label in ("A", "B")
    })
    key = "20240101/A1"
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
        return heterogeneity.analyze_library(spec.shift_dir, None, mapping, cosmic_folder_keys={key})

    report = scan()
    assert report.scanned_samples == 21 and report.folders[0].auto_candidate_count == 1
    (spec.shift_dir / key / names[1]).write_text("1 200", encoding="utf-8")
    selected = [f"{key}/{names[0]}"]
    args = spec.cosmic_dir, spec.shift_dir, None, state, state_path
    with pytest.raises(ValueError, match="重新分析"):
        execute_analysis_removal(*args, report, selected)
    refreshed = scan()
    assert preprocess.call_count == 22
    result = execute_analysis_removal(*args, refreshed, selected)
    assert result["shift_removed_count"] == 1
    archive = spec.dataset_dir / "analysis_delete" / selected[0]
    assert archive.is_file() and archive.with_suffix(".png").is_file()
    assert (spec.cosmic_dir / key / names[1]).is_file()
    assert not (spec.shift_dir / selected[0]).exists()
    entry = lineage.load_folder_lineage(spec.cosmic_dir)["folders"][key]["files"][names[0]]
    assert entry["reason"] == "局部异峰"


def test_source_suffix_numbering_stays_stable_after_deleting_01(tmp_path):
    hierarchy = HierarchySpec(
        (HierarchyLevel("level_1", "group", True), HierarchyLevel("level_2", "prefix")),
        {"level_1": {"A": "G"}, "level_2": {"A": "A"}},
        explicit=True,
    )
    spec = DatasetSpec("SAMPLE", "Sample", tmp_path, tmp_path / "\u5149\u8c31", (), hierarchy)
    mapping = DatasetMapping(("genus", "prefix"), "prefix", "genus", {"A": {"genus": "G", "prefix": "A"}})
    axis = np.linspace(400, 1800, 16)
    dates = ("20240101", "20240102")
    for date in dates:
        write_json(spec.shift_dir / date / "shift" / "affine.json", {"status": "manual_approved", "scale": 1.0, "offset": 0.0})
    for root in (spec.cosmic_dir, spec.shift_dir):
        write_arc_data(root / "20240101" / "A01" / "cell1.arc_data", axis, axis)
        write_arc_data(root / "20240101" / "A02" / "cell1.arc_data", axis, axis)
        write_arc_data(root / "20240102" / "A01" / "cell1.arc_data", axis, axis)
    state = PipelineState(affine_completed_dates=set(dates))
    state_path = pipeline_state_path_for_spec(spec)
    write_pipeline_state(state_path, state)
    initialize_folder_lineage(spec.cosmic_dir)

    supplement.run_full_init(spec, state, state_path, mapping, selected_test_folders=[])
    assert (spec.init_dir / "G" / "A20240101_01").is_dir()
    assert (spec.init_dir / "G" / "A20240101_02").is_dir()
    assert (spec.init_dir / "G" / "A20240102_01").is_dir()

    # 删除 20240101/A01 后，按日期更新与全量重建均保留 A20240101_02，另一日期 A01 独立保持。
    import shutil
    shutil.rmtree(spec.cosmic_dir / "20240101" / "A01")
    shutil.rmtree(spec.shift_dir / "20240101" / "A01")
    dataset_sync.run_date_dataset_update(
        spec.cosmic_dir, spec.shift_dir, spec.init_dir, mapping, state, state_path, ["20240101"], [], hierarchy=hierarchy,
    )
    assert not (spec.init_dir / "G" / "A20240101_01").exists()
    assert (spec.init_dir / "G" / "A20240101_02").is_dir()
    assert (spec.init_dir / "G" / "A20240102_01").is_dir()

    supplement.run_full_init(spec, state, state_path, mapping, selected_test_folders=[])
    assert not (spec.init_dir / "G" / "A20240101_01").exists()
    assert (spec.init_dir / "G" / "A20240101_02").is_dir()
    assert (spec.init_dir / "G" / "A20240102_01").is_dir()


def test_build_train_and_standalone_plot_use_summary_layout(tmp_path, monkeypatch):
    from ramanv2.core.config import DataBuildConfig, InputConfig
    from ramanv2.data.builders import train_test
    from ramanv2.data.plots.train import plot_train
    from ramanv2.data.profiles import DatasetProfile

    axis = np.linspace(380.0, 1820.0, 64)
    profile = DatasetProfile("SAMPLE", "SAMPLE", "SAMPLE", "sample")
    build_cfg = DataBuildConfig(min_samples_per_class=2)
    input_cfg = InputConfig(target_points=32, bad_bands=())
    monkeypatch.setattr(train_test, "_resolve_build_worker_count", lambda: 1)

    # 1) 双层数据集：build_train 自动生成 fig_train 及 _summary/{parent,parent_summary,class_summary}
    hier_root = tmp_path / "hier"
    hierarchy = HierarchySpec(
        (HierarchyLevel("level_1", "属", True), HierarchyLevel("level_2", "种", False)),
        {"level_1": {"AA": "G1", "BB": "G2"}, "level_2": {"AA": "AA", "BB": "BB"}},
        explicit=True,
    )
    for rel in ("G1/AA20240101_01", "G2/BB20240101_01"):
        for index in range(2):
            write_arc_data(
                hier_root / "init" / rel / f"cell{index}.arc_data",
                axis,
                100.0 + 10.0 * np.sin(axis / 120.0 + index),
            )
    train_test.build_train(profile, hier_root, build_cfg, input_cfg, hierarchy=hierarchy)
    fig_dir = hier_root / "fig_train"
    assert {path.relative_to(fig_dir).as_posix() for path in fig_dir.rglob("*.png")} == {
        "G1/AA.png", "G2/BB.png", "_summary/parent/G1.png", "_summary/parent/G2.png",
        "_summary/parent_summary.png", "_summary/class_summary.png",
    }

    # 2) 单层数据集：仅生成类别图和 _summary/class_summary.png，无 parent 目录
    flat_root = tmp_path / "flat"
    for rel in ("AA/AA20240101_01", "BB/BB20240101_01"):
        for index in range(2):
            write_arc_data(
                flat_root / "init" / rel / f"cell{index}.arc_data",
                axis,
                100.0 + 10.0 * np.cos(axis / 120.0 + index),
            )
    flat = HierarchySpec.flat()
    train_test.build_train(profile, flat_root, build_cfg, input_cfg, hierarchy=flat, plot_enable=False)
    assert not (flat_root / profile.root_train_fig).exists()
    flat_fig = plot_train(profile, flat_root, input_cfg, hierarchy=flat)
    assert {path.relative_to(flat_fig).as_posix() for path in flat_fig.rglob("*.png")} == {
        "AA.png", "BB.png", "_summary/class_summary.png",
    }


def test_train_plot_canvas_includes_quantiles_after_reuse(tmp_path):
    from matplotlib import pyplot as plt
    from ramanv2.data.plots import train

    axis = np.linspace(400.0, 1800.0, 32)
    values = np.sin(axis / 120)
    config = train.TrainPlotConfig(norm_method="none", bad_bands=((900.0, 940.0),))
    canvas = train._create_mean_plot_canvas(config)
    try:
        for index, amplitude in enumerate((100.0, 1.0)):
            spectra = amplitude * np.stack((values, -values))
            _, _, _, lower, upper = train._prepare_plot_data(axis, spectra, config)
            train._render_mean_plot_canvas(canvas, tmp_path / f"{index}.png", axis, spectra, "AA", config)
            y_min, y_max = canvas["axis"].get_ylim()
            assert y_min <= np.nanmin(lower) and np.nanmax(upper) <= y_max
            assert y_max - y_min < 3 * amplitude
    finally:
        plt.close(canvas["figure"])


def test_train_and_figures_keep_previous_version_on_publication_failure(tmp_path, monkeypatch):
    from ramanv2.common import file_ops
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
