from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from ramanv2.common.file_ops import write_json
from ramanv2.data.arc_data import write_arc_data
from ramanv2.data.dataset_mapping import DatasetMapping
from ramanv2.data.datasets import DatasetSpec
from ramanv2.data.hierarchy_spec import HierarchyLevel, HierarchySpec
from ramanv2.common import file_ops
from ramanv2.pipeline import calibration, cleaning, dataset_sync, db, lineage, supplement
from ramanv2.pipeline.cleaning import commit_paths
from ramanv2.pipeline.folder_ingest import FolderIngestRequest, run_folder_ingest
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
    spec = replace(spec, cosmic_removal=replace(spec.cosmic_removal, enable=True, min_spectra=2))
    raw = spec.raw_dir / date / "A2"
    for i in range(2):
        write_arc_data(raw / f"cell{i}.arc_data", axis, axis)
    report = run_folder_ingest(FolderIngestRequest(spec, raw, date, "A2", apply=True))
    assert report["applied"]
    with db.connect(db.database_path(spec.metadata_dir)) as connection:
        rows = connection.execute("SELECT source_id, input_fingerprint FROM folders").fetchall()
        assert dict(map(tuple, rows))[f"{date}/A2"]
        assert dict(map(tuple, rows))[f"{other_date}/A1"]
        rows = connection.execute("SELECT output_fingerprint FROM outputs WHERE kind = 'shift'").fetchall()
        assert len(rows) == 2 and all(row[0] for row in rows)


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
