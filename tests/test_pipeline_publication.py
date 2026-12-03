from pathlib import Path

import numpy as np
import pytest

from ramanv2.common.file_ops import write_json
from ramanv2.data.arc_data import write_arc_data
from ramanv2.data.dataset_mapping import DatasetMapping
from ramanv2.data.datasets import DatasetSpec
from ramanv2.data.hierarchy_spec import HierarchyLevel, HierarchySpec
from ramanv2.pipeline import calibration, dataset_sync, supplement
from ramanv2.pipeline.lineage import initialize_folder_lineage, load_folder_lineage, record_manual_move
from ramanv2.pipeline.state import (
    PipelineState,
    invalidate_downstream,
    load_pipeline_state,
    pipeline_state_path_for_spec,
    write_pipeline_state,
)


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
