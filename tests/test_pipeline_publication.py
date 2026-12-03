import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from ramanv2.common import file_ops
from ramanv2.common.file_ops import write_json
from ramanv2.data.arc_data import write_arc_data
from ramanv2.data.dataset_mapping import DatasetMapping
from ramanv2.data.datasets import DatasetSpec
from ramanv2.data.hierarchy_spec import HierarchyLevel, HierarchySpec
from ramanv2.pipeline import calibration, dataset_sync, db, supplement
from ramanv2.pipeline.lineage import initialize_folder_lineage, load_folder_lineage, record_manual_move, write_folder_lineage
from ramanv2.pipeline.state import PipelineState, invalidate_downstream, load_pipeline_state, pipeline_state_path_for_spec, write_pipeline_state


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


def test_date_update_publishes_test_only_date_and_is_repeatable(init_paths, monkeypatch):
    spec, state, path, plan, _ = init_paths
    date = "20240101"
    sources = [f"{date}/A1", f"{date}/B1"]
    supplement.run_full_init(spec, state, path, None, selected_test_folders=sources, plan=plan)
    name = "cell2.arc_data"
    axis = np.linspace(400, 1800, 16)
    for root in (spec.cosmic_dir, spec.shift_dir):
        write_arc_data(root / sources[0] / name, axis, axis)
    lineage = load_folder_lineage(spec.cosmic_dir)
    lineage["folders"][sources[0]]["init_pending"] = True
    write_folder_lineage(spec.cosmic_dir, lineage)
    invalidate_downstream(state, [date])
    renamed = []
    rename = file_ops.rename_directory

    def record_rename(source, target):
        renamed.append(target)
        return rename(source, target)

    monkeypatch.setattr(file_ops, "rename_directory", record_rename)
    for index in range(2):
        renamed.clear()
        result = dataset_sync.run_date_dataset_update(
            spec.cosmic_dir, spec.shift_dir, spec.init_dir, None, state, path, [date],
            hierarchy=spec.hierarchy,
        )
        report = load_pipeline_state(path).dataset_builds["full_init"]
        assert report["status"] == "ready"
        assert not report["pending_dates"]
        assert result["spectrum_count"] == report["test_files"] == 3
        assert report["date_stats"][date]["folder_count"] == 2
        assert set(report["selected_test_folders"]) == set(sources)
        assert [row["status"] for row in dataset_sync.collect_date_update_candidates(
            spec.cosmic_dir, spec.shift_dir, spec.init_dir, report,
        )] == ["ready"]
        assert (spec.init_dir / "G" / "A20230101_01" / "cell1.arc_data").exists()
        assert not load_folder_lineage(spec.cosmic_dir)["folders"][sources[0]]["init_pending"]
        if index == 0:
            assert renamed and all(target.parent == spec.init_test_dir for target in renamed)
        else:
            assert not renamed


def test_date_update_does_not_reintroduce_removed_source_and_rolls_back(init_paths, monkeypatch):
    spec, state, path, _, selection = init_paths
    date = "20240101"
    first = f"{date}/A1"
    removed = f"{first}/cell1.arc_data"
    run_full_init_fixture(init_paths)
    (spec.cosmic_dir / removed).unlink()
    record_manual_move(spec.cosmic_dir, [removed], "folder_remove")
    invalidate_downstream(state, [date])
    write_pipeline_state(path, state)
    old_database = path.read_bytes()
    old_init = spec.init_dir / "G" / "A20240101_01" / "cell1.arc_data"
    assert old_init.is_file()

    def fail_state_write(*args):
        write_pipeline_state(*args)
        raise RuntimeError("forced failure")

    def update():
        return dataset_sync.run_date_dataset_update(
            spec.cosmic_dir, spec.shift_dir, spec.init_dir, None, state, path, [date],
            hierarchy=spec.hierarchy,
        )

    with monkeypatch.context() as patch:
        patch.setattr(dataset_sync, "write_pipeline_state", fail_state_write)
        with pytest.raises(RuntimeError, match="forced failure"):
            update()
    assert old_init.is_file()
    assert path.read_bytes() == old_database

    update()
    assert not old_init.exists()
    report = load_pipeline_state(path).dataset_builds["full_init"]
    assert report["status"] == "ready"
    assert report["selected_test_folders"] == selection
    record = load_folder_lineage(spec.cosmic_dir)["folders"][first]
    assert not record["init_pending"]
    assert record["outputs"]["init"] is None


def test_date_update_keeps_other_source_number_and_supplement_pending(init_paths):
    spec, state, path, plan, _ = init_paths
    date, new_date = "20240101", "20240102"
    old_test = f"{date}/A2"
    new_test = f"{new_date}/B1"
    axis = np.linspace(400, 1800, 16)
    for root in (spec.cosmic_dir, spec.shift_dir):
        write_arc_data(root / old_test / "cell1.arc_data", axis, axis)
    supplement.run_full_init(spec, state, path, None, selected_test_folders=[old_test], plan=plan)
    saved_test = spec.init_test_dir / "A20240101_02" / "cell1.arc_data"
    assert saved_test.is_file()

    removed = f"{date}/A1/cell1.arc_data"
    (spec.cosmic_dir / removed).unlink()
    (spec.shift_dir / removed).unlink()
    for root in (spec.cosmic_dir, spec.shift_dir):
        write_arc_data(root / new_test / "cell1.arc_data", axis, axis)
    write_json(spec.shift_dir / new_date / "shift" / "affine.json", {"status": "manual_approved", "scale": 1, "offset": 0})
    invalidate_downstream(state, [date])
    state.dataset_builds["full_init"]["supplement_pending"] = True
    result = dataset_sync.run_date_dataset_update(
        spec.cosmic_dir, spec.shift_dir, spec.init_dir, None, state, path, [date, new_date], [new_test],
        hierarchy=spec.hierarchy,
    )
    report = load_pipeline_state(path).dataset_builds["full_init"]
    assert result["updated_folder_count"] == 2
    assert saved_test.is_file()
    assert {entry["target"] for entry in report["test_exports"]} == {"A20240101_02", "B20240102_01"}
    assert report["status"] == "pending"
    assert report["supplement_pending"] and not report["pending_dates"]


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


@pytest.fixture
def legacy_db(init_paths):
    spec, _, state_path, _, _ = init_paths
    with db.connect(state_path) as connection:
        connection.execute("CREATE TABLE files (source_id TEXT, file_name TEXT)")
        connection.execute("INSERT INTO files VALUES ('20240101/A1', 'cell1.arc_data')")
        connection.execute("CREATE TABLE test_defaults (source_id TEXT, rank INTEGER, reason TEXT, updated_at TEXT)")
        connection.execute("INSERT INTO test_defaults VALUES ('20240101/B1', 2, 'selected', 'today')")
        connection.execute("UPDATE meta SET value = '1' WHERE key = 'schema_version'")
    return spec, state_path


def test_database_upgrade_removes_obsolete_tables_and_preserves_records(legacy_db):
    spec, path = legacy_db
    with pytest.raises(ValueError, match="upgrade-db"):
        load_pipeline_state(path)
    report = db.upgrade_database(path)
    assert report["status"] == "upgraded"
    assert report["schema_version"] == db.SCHEMA_VERSION
    assert db.upgrade_database(path)["status"] == "already_current"
    assert load_pipeline_state(path).dataset_builds["full_init"] == {"previous": True}
    lineage = load_folder_lineage(spec.cosmic_dir)
    assert "cell1.arc_data" in lineage["folders"]["20240101/A1"]["files"]
    with db.connect(path) as current:
        assert current.execute("SELECT name FROM sqlite_master WHERE name IN ('files', 'test_defaults')").fetchall() == []
    with closing(sqlite3.connect(report["backup"])) as backup:
        assert backup.execute("SELECT count(*) FROM files").fetchone() == (1,)
        assert backup.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone() == ("1",)


def test_cleaning_bead_invalidation_and_restore_rollback(init_paths, monkeypatch):
    from ramanv2.common.file_ops import read_json
    from ramanv2.data.naming import BEAD_FOLDER_NAME, MANUAL_DELETE_RELATIVE
    from ramanv2.pipeline import cleaning, deleted_data
    from ramanv2.pipeline.lineage import remove_source_folder

    spec, state, state_path, _, _ = init_paths
    axis = np.linspace(400, 1800, 16)
    bead_path = spec.cosmic_dir / "20240101" / BEAD_FOLDER_NAME / "bead1.arc_data"
    write_arc_data(bead_path, axis, axis)

    result = cleaning.commit_paths(
        spec.cosmic_dir,
        state,
        state_path,
        [f"20240101\\{BEAD_FOLDER_NAME}\\bead1.arc_data", "20240101\\A1\\cell1.arc_data"],
        shift_root=spec.shift_dir,
    )
    assert len(result.moved_paths) == 2
    assert not bead_path.exists()
    assert not (spec.cosmic_dir / MANUAL_DELETE_RELATIVE / "20240101" / BEAD_FOLDER_NAME).exists()
    assert "20240101" not in state.affine_completed_dates
    assert read_json(spec.shift_dir / "20240101" / "shift" / "affine.json")["status"] == "pending"

    manual_file = spec.cosmic_dir / MANUAL_DELETE_RELATIVE / "20240101" / "A1" / "cell1.arc_data"
    assert manual_file.is_file()
    mapping = DatasetMapping(
        ("genus", "prefix"),
        "prefix",
        "genus",
        {"A": {"genus": "G", "prefix": "A"}, "B": {"genus": "G", "prefix": "B"}},
    )
    before_db = state_path.read_bytes()

    def fail_append(*args, **kwargs):
        raise RuntimeError("log write failed")

    with monkeypatch.context() as patches:
        patches.setattr(deleted_data, "append_json_line", fail_append)
        with pytest.raises(RuntimeError, match="log write failed"):
            deleted_data.restore_deleted_spectra(
                spec.cosmic_dir, spec.shift_dir, state_path, mapping, ["20240101/A1/cell1.arc_data"]
            )
    assert manual_file.is_file()
    assert not (spec.cosmic_dir / "20240101" / "A1" / "cell1.arc_data").exists()
    assert state_path.read_bytes() == before_db
    restored = deleted_data.restore_deleted_spectra(
        spec.cosmic_dir, spec.shift_dir, state_path, mapping, ["20240101/A1/cell1.arc_data"]
    )
    assert restored["status"] == "ready"
    assert (spec.cosmic_dir / "20240101" / "A1" / "cell1.arc_data").is_file()
    assert not manual_file.exists()

    folder_report = remove_source_folder(spec.cosmic_dir, "20240101\\B1")
    assert folder_report["moved_paths"] == ["20240101/B1/cell1.arc_data"]
    result = deleted_data.restore_deleted_folder(spec.cosmic_dir, state_path, "20240101\\B1")
    assert result["source_id"] == "20240101/B1"
    assert (spec.cosmic_dir / "20240101" / "B1" / "cell1.arc_data").is_file()
    assert load_folder_lineage(spec.cosmic_dir)["folders"]["20240101/B1"]["reviewed"] is False


def test_bead_restore_rolls_back_affine_and_state(init_paths, monkeypatch):
    from ramanv2.common.file_ops import read_json
    from ramanv2.data.naming import BEAD_FOLDER_NAME, MANUAL_DELETE_RELATIVE
    from ramanv2.pipeline import deleted_data

    spec, _, state_path, _, _ = init_paths
    date = "20240101"
    relative = f"{date}/{BEAD_FOLDER_NAME}/cell1.arc_data"
    archived = spec.cosmic_dir / MANUAL_DELETE_RELATIVE / relative
    target = spec.cosmic_dir / relative
    affine = spec.shift_dir / date / "shift" / "affine.json"
    axis = np.linspace(600, 1800, 32)
    write_arc_data(archived, axis, axis)
    mapping = DatasetMapping(("prefix",), "prefix", "prefix", {"A": {"prefix": "A"}})
    previous_affine = affine.read_bytes()
    previous_state = state_path.read_bytes()

    def fail_log(*args, **kwargs):
        raise OSError("simulated restore log failure")

    with monkeypatch.context() as patches:
        patches.setattr(deleted_data, "append_json_line", fail_log)
        with pytest.raises(OSError, match="simulated restore log failure"):
            deleted_data.restore_deleted_spectra(spec.cosmic_dir, spec.shift_dir, state_path, mapping, [relative])
    assert archived.is_file() and not target.exists()
    assert affine.read_bytes() == previous_affine
    assert state_path.read_bytes() == previous_state

    report = deleted_data.restore_deleted_spectra(spec.cosmic_dir, spec.shift_dir, state_path, mapping, [relative])
    assert report["status"] == "bead_restored"
    assert target.is_file()
    assert read_json(affine)["status"] == "pending"
    assert date not in load_pipeline_state(state_path).affine_completed_dates


def test_ingest_publishes_folder_and_review_state_together(init_paths, monkeypatch):
    from dataclasses import replace
    from ramanv2.pipeline import folder_ingest

    spec, state, state_path, _, _ = init_paths
    spec = replace(spec, cosmic_removal=replace(spec.cosmic_removal, enable=True, min_spectra=1))
    date = "20240101"
    source = "C1"
    source_id = f"{date}/{source}"
    current_ids = {f"{date}/A1", f"{date}/B1"}
    state.cleaning.folder_catalog[date] = {"A1", "B1"}
    state.cleaning.completed_folder_keys = current_ids.copy()
    state.cleaning.completed_date_names.add(date)
    write_pipeline_state(state_path, state)
    lineage = load_folder_lineage(spec.cosmic_dir)
    for current_id in current_ids:
        lineage["folders"][current_id]["reviewed"] = True
    write_folder_lineage(spec.cosmic_dir, lineage)
    raw = spec.raw_dir / source_id
    axis = np.linspace(600, 1800, 33)
    write_arc_data(raw / "cell1.arc_data", axis, axis)
    request = folder_ingest.build_folder_ingest_request(spec, raw, date, source, apply=True)
    target = spec.cosmic_dir / source_id
    previous_db = state_path.read_bytes()

    def fail_report(*args, **kwargs):
        raise OSError("simulated report write failure")

    with monkeypatch.context() as patches:
        patches.setattr(folder_ingest, "write_json", fail_report)
        with pytest.raises(OSError, match="simulated report write failure"):
            folder_ingest.run_folder_ingest(request)
    assert not target.exists()
    assert state_path.read_bytes() == previous_db
    assert folder_ingest.run_folder_ingest(request)["applied"]
    saved = load_pipeline_state(state_path)
    assert saved.cleaning.folder_catalog[date] == {"A1", "B1", source}
    assert saved.cleaning.completed_folder_keys == current_ids
    assert date not in saved.cleaning.completed_date_names
    assert load_folder_lineage(spec.cosmic_dir)["folders"][source_id]["reviewed"] is False
