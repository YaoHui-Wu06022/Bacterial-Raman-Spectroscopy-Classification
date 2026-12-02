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
from ramanv2.pipeline import calibration, dataset_sync, db, init_builder, supplement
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


def test_supplement_plan_stops_at_hierarchy_group_depth(tmp_path, monkeypatch):
    hierarchy = HierarchySpec(
        (HierarchyLevel("level_1", "group", True), HierarchyLevel("level_2", "species", True),
         HierarchyLevel("level_3", "prefix")),
        {"level_1": {"A": "G"}, "level_2": {"A": "S"}, "level_3": {"A": "A"}},
        explicit=True,
    )
    mapping = DatasetMapping(
        ("genus", "prefix"), "prefix", "genus", {"A": {"genus": "G", "prefix": "A"}},
    )
    extra = tmp_path / "extra"
    source = extra / "A_manual"
    source.mkdir(parents=True)
    (source / "cell1.arc_data").touch()
    init = tmp_path / "init"
    groups = init / "G" / "S"
    for name in ("A_manual", "A20240101_01", "manual10", "manual2"):
        (groups / name / "deeper").mkdir(parents=True)

    scandir = supplement.os.scandir
    visited = []

    def record_scan(path):
        visited.append(Path(path))
        return scandir(path)

    monkeypatch.setattr(supplement.os, "scandir", record_scan)
    plan = supplement.scan_supplement_plan(extra, init, mapping, hierarchy)
    assert [group.target_relative.as_posix() for group in plan.groups] == ["G/S/A_manual"]
    assert plan.unbacked_init_folders == ("G/S/manual2", "G/S/manual10")
    assert any(path == groups for path in visited)
    assert all(groups not in path.parents for path in visited)


def test_full_init_stages_supplements_and_records_results(init_paths):
    spec, state, state_path, _, selection = init_paths
    report = run_full_init_fixture(init_paths)
    assert report["count"]["file_count"] == 2
    assert report["supplement"]["file_count"] == 1
    assert report["test_files"] == 1
    assert len(list(spec.init_dir.rglob("*.arc_data"))) == 2
    assert len(list(spec.init_test_dir.rglob("*.arc_data"))) == 1
    assert load_pipeline_state(state_path).dataset_builds["full_init"] == report
    assert state.dataset_builds["full_init"] == report
    lineage = load_folder_lineage(spec.cosmic_dir)
    assert Path(lineage["folders"][selection[0]]["outputs"]["test"]).is_dir()


def test_offset_and_transfer_keep_the_same_test_counts(init_paths, monkeypatch):
    spec, state, path, _, selection = init_paths
    source, = selection
    date = source.split("/")[0]
    run_full_init_fixture(init_paths)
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


@pytest.mark.parametrize("failure_step", ["supplement", "second_target", "state"])
def test_full_init_failure_keeps_previous_directories_and_database(init_paths, monkeypatch, failure_step):
    spec, state, state_path, _, _ = init_paths
    original_database = state_path.read_bytes()

    if failure_step == "supplement":
        def fail_supplement(*args):
            raise RuntimeError("forced failure")

        monkeypatch.setattr(init_builder, "build_spectrum_folder", fail_supplement)
    elif failure_step == "second_target":
        original_rename = file_ops.rename_directory
        failed = False

        def fail_second_publication(source, target):
            nonlocal failed
            if target == spec.init_test_dir and not failed:
                failed = True
                raise RuntimeError("forced failure")
            original_rename(source, target)

        monkeypatch.setattr(file_ops, "rename_directory", fail_second_publication)
    else:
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
        connection.execute("INSERT INTO test_defaults VALUES ('20240101/B1', 2, 'selected', 'today')")
        connection.execute("UPDATE meta SET value = '1' WHERE key = 'schema_version'")
    return spec, state_path


def test_database_upgrade_preserves_v1_and_records(legacy_db):
    spec, path = legacy_db
    with pytest.raises(ValueError, match="upgrade-db"):
        load_pipeline_state(path)
    report = db.upgrade_database(path)
    assert report["status"] == "upgraded"
    assert db.upgrade_database(path)["status"] == "already_current"
    assert load_pipeline_state(path).dataset_builds["full_init"] == {"previous": True}
    assert db.load_test_defaults(path) == ["20240101/B1"]
    lineage = load_folder_lineage(spec.cosmic_dir)
    assert "cell1.arc_data" in lineage["folders"]["20240101/A1"]["files"]
    with db.connect(path) as current:
        assert current.execute("SELECT name FROM sqlite_master WHERE name = 'files'").fetchone() is None
    with closing(sqlite3.connect(report["backup"])) as backup:
        assert backup.execute("SELECT count(*) FROM files").fetchone() == (1,)
        assert backup.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone() == ("1",)


def test_database_upgrade_publication_failure_retains_source_and_backup(legacy_db, monkeypatch):
    _, path = legacy_db
    original = path.read_bytes()

    def fail_publish(staged, target):
        if target == path:
            raise OSError("forced failure")
        return file_ops.publish_file(staged, target)

    monkeypatch.setattr(db, "publish_file", fail_publish)
    with pytest.raises(OSError, match="forced failure"):
        db.upgrade_database(path)
    assert path.read_bytes() == original
    assert path.with_suffix(".v1.bak").is_file()
    assert not list(path.parent.glob(".*.tmp"))
