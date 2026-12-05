from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ramanv2.common.file_ops import write_json
from ramanv2.data.arc_data import write_arc_data
from ramanv2.data.dataset_mapping import DatasetMapping
from ramanv2.data.datasets import DatasetSpec
from ramanv2.data.hierarchy_spec import HierarchyLevel, HierarchySpec
from ramanv2.pipeline import calibration, dataset_sync, supplement
from ramanv2.pipeline.lineage import initialize_folder_lineage
from ramanv2.pipeline.state import (
    PipelineState,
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
    spec, state, state_path, plan, selection = init_paths
    mapping = DatasetMapping(("genus", "prefix"), "prefix", "genus", {"A": {"genus": "G", "prefix": "A"}, "B": {"genus": "G", "prefix": "B"}})
    axis = np.linspace(400, 1800, 16)
    custom_root = spec.dataset_dir / "custom_batch"
    write_arc_data(custom_root / "A20230101_02" / "cell1.arc_data", axis, axis)
    (spec.dataset_dir / ".hidden_dir").mkdir()
    (spec.dataset_dir / "fig_train").mkdir()

    # 仅列出非保留且非隐藏的子目录，不写死补充目录名称。
    candidates = supplement.list_supplement_candidate_dirs(spec.dataset_dir)
    assert candidates == (custom_root.resolve(),)

    # 先带计划写入补充目录，再默认不选补充目录重建，验证不报错且旧补充目录被移除。
    report_with = supplement.run_full_init(
        spec, state, state_path, mapping, selected_test_folders=selection, plan=plan,
    )
    old_extra = spec.init_dir / "G" / "A20230101_01"
    assert old_extra.is_dir()
    assert report_with["supplement"]["file_count"] == 1

    report_default = supplement.run_full_init(
        spec, state, state_path, mapping, selected_test_folders=selection,
    )
    assert not old_extra.exists()
    assert report_default["supplement"] == {
        "status": "ready",
        "folder_count": 0,
        "file_count": 0,
        "targets": [],
    }
    assert report_default["count"]["file_count"] == 1
    assert report_default["test_files"] == 1

    # 显式传入任意自定义补充目录时正常并入。
    report_custom = supplement.run_full_init(
        spec, state, state_path, mapping, selected_test_folders=selection, supplement_roots=[custom_root],
    )
    assert (spec.init_dir / "G" / "A20230101_02").is_dir()
    assert report_custom["supplement"]["folder_count"] == 1
    assert report_custom["supplement"]["file_count"] == 1
    assert report_custom["count"]["file_count"] == 2


def test_flat_init_accepts_selected_supplement_and_defaults_to_shift_only(init_paths):
    spec, state, state_path, _, selection = init_paths
    spec = replace(spec, hierarchy=HierarchySpec.flat())
    source = spec.dataset_dir / "custom_batch"
    group = "C20230101_01"
    axis = np.linspace(400, 1800, 16)
    write_arc_data(source / group / "cell1.arc_data", axis, axis)

    report = supplement.run_full_init(
        spec, state, state_path, None, selected_test_folders=selection, supplement_roots=[source],
    )
    assert report["supplement"]["targets"] == [f"C/{group}"]
    assert (spec.init_dir / "C" / group / "cell1.arc_data").is_file()
    assert report["test_files"] == 1

    supplement.run_full_init(spec, state, state_path, None, selected_test_folders=selection)
    assert not (spec.init_dir / "C" / group).exists()
    assert (source / group / "cell1.arc_data").is_file()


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
