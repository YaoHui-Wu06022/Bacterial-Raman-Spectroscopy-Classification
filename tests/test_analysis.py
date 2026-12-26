import csv
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from ramanv2.analysis import integrated_gradients, interpret
from ramanv2.analysis.attribution_report import save_task_reports
from ramanv2.core.config import build_config
from ramanv2.core.input_spec import build_input_spec
from ramanv2.data.arc_data import write_arc_data
from ramanv2.data.hierarchy_spec import HierarchySpec
from ramanv2.data.runtime.index import DatasetIndex
from ramanv2.experiments.data_context import (
    _preload_train_archive_intensities,
    load_experiment_data_context,
)
from ramanv2.experiments.run_context import (
    HIERARCHY_META_FILE_NAME,
    TRAIN_ARCHIVE_NAME,
    TRAIN_ARCHIVE_VERSION,
)
from ramanv2.experiments.run_manifest import build_hierarchy_meta, write_hierarchy_meta
from ramanv2.experiments.snapshot import SHARED_CONFIG_NAME, write_shared_config
from ramanv2.experiments.split import save_split_files
from ramanv2.modeling.factory import build_model
from ramanv2.modeling.model_spec import build_model_spec


def test_umap_and_attribution_publish_independently(tmp_path, monkeypatch):
    figure_dir = tmp_path / interpret.ANALYSIS_RESULT_DIR_NAME / "figures"
    figure_dir.mkdir(parents=True)
    umap_path = figure_dir / interpret.UMAP_FIGURE_NAME
    attribution_path = figure_dir / "channel_importance_IG.png"
    attribution_path.write_bytes(b"previous attribution")

    config = build_config({"use_amp": True})
    context = SimpleNamespace(config=config, input_spec=build_input_spec(config.input))
    indices = np.array([0])
    task = interpret.AnalysisTask("level_1", (0,), ("AA",), str(tmp_path), indices, indices)
    load_context = Mock(return_value=context)
    monkeypatch.setattr(interpret, "load_experiment_data_context", load_context)
    monkeypatch.setattr(interpret, "build_slot_task", Mock(return_value=task))
    monkeypatch.setattr(interpret, "load_predictor", Mock())

    def save_umap(_context, _task, _model, _device, output_path):
        assert output_path != umap_path and output_path.suffix == ".png"
        output_path.write_bytes(b"new umap")

    monkeypatch.setattr(interpret, "_save_task_umap", save_umap)
    assert interpret.umap_slot(tmp_path, device="cpu") == umap_path
    assert attribution_path.read_bytes() == b"previous attribution"

    def analyze(_context, _task, _device, output_dir, analysis_config, **options):
        assert not options["collect_embedding"]
        (output_dir / attribution_path.name).write_bytes(b"new attribution")
        return SimpleNamespace(
            channel_importance=np.ones(1),
            sample_counts=np.array([1]),
            sample_count=1,
            amp_dtype=None,
            ig_steps=analysis_config.ig_steps,
        ), {}

    analyze_task = Mock(side_effect=analyze)
    monkeypatch.setattr(interpret, "_analyze_task", analyze_task)
    interpret.interpret_slot(
        tmp_path, device="cpu", umap_enable=False,
        ig_amp_enable=False, ig_steps=16, separate_class_plots_enable=True,
    )
    assert load_context.call_args.kwargs["preload_train_archive_enable"] is True
    overridden = analyze_task.call_args.args[4]
    assert (overridden.ig_amp_use, overridden.ig_steps, overridden.separate_class_plots_use) == (False, 16, True)
    assert umap_path.read_bytes() == b"new umap"
    assert attribution_path.read_bytes() == b"new attribution"


def test_ig_fusion_oom_recovery_and_numerical_guards(monkeypatch):
    # Conv1d + BatchNorm1d 融合在输出与输入梯度上与原模型等价，且不修改原模型。
    torch.manual_seed(0)
    cfg = build_config({
        "dual_view_use": False, "smooth_use": True, "d1_use": False,
        "target_points": 32, "backbone_type": "cnn", "encoder_type": "none",
        "pooling_type": "stat", "head_dropout": 0.0,
    })
    model = build_model(3, build_model_spec(cfg.model, build_input_spec(cfg.input)))
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm1d):
            module.running_mean.uniform_(-0.5, 0.5)
            module.running_var.uniform_(0.5, 2.0)
            module.weight.data.uniform_(0.5, 1.5)
            module.bias.data.uniform_(-0.3, 0.3)
    model.eval()
    bn_count = sum(isinstance(m, torch.nn.BatchNorm1d) for m in model.modules())
    fused = integrated_gradients._build_fused_eval_model(model)
    assert fused is not model
    assert sum(isinstance(m, torch.nn.BatchNorm1d) for m in fused.modules()) == 0
    assert sum(isinstance(m, torch.nn.BatchNorm1d) for m in model.modules()) == bn_count

    sample = torch.randn(4, 2, 32)
    ref_x, fused_x = sample.clone().requires_grad_(True), sample.clone().requires_grad_(True)
    ref_out, fused_out = model(ref_x), fused(fused_x)
    torch.testing.assert_close(fused_out, ref_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        torch.autograd.grad(fused_out[:, 0].sum(), fused_x)[0],
        torch.autograd.grad(ref_out[:, 0].sum(), ref_x)[0],
        atol=1e-5, rtol=1e-5,
    )

    # IG 混精仅接受原生 BF16，非 Ampere 卡（FP16）安全回退 FP32。
    with monkeypatch.context() as patch:
        patch.setattr(integrated_gradients, "resolve_amp_dtype", Mock(side_effect=[torch.float16, torch.bfloat16]))
        assert integrated_gradients._resolve_ig_amp_dtype(torch.device("cuda"), True) is None
        assert integrated_gradients._resolve_ig_amp_dtype(torch.device("cuda"), True) == torch.bfloat16

    # CUDA OOM 时自动缩步块与微批拆分，归因结果与无 OOM 一致。
    class OomAboveTwo(torch.nn.Module):
        def __init__(self, fail_enable: bool) -> None:
            super().__init__()
            self.fail_enable = fail_enable

        def forward(self, values):
            if self.fail_enable and values.size(0) > 2:
                raise torch.OutOfMemoryError("CUDA out of memory")
            score = values.sum(dim=(1, 2))
            return torch.stack((score, -score), dim=1)

    inputs = torch.arange(24.0).reshape(4, 2, 3)
    labels = torch.zeros(4, dtype=torch.long)
    expected = integrated_gradients.compute_integrated_gradients(OomAboveTwo(False), inputs, labels, 4, 4, 10, 2)
    recovered = integrated_gradients.compute_integrated_gradients(OomAboveTwo(True), inputs, labels, 4, 4, 10, 2)
    np.testing.assert_allclose(recovered.channel_importance, expected.channel_importance, atol=1e-6)
    np.testing.assert_allclose(recovered.band_importance, expected.band_importance, atol=1e-6)

    # 非有限梯度必须报错终止。
    class NonfiniteGradient(torch.nn.Module):
        def forward(self, values):
            return values.mean(dim=2) * torch.inf

    with pytest.raises(RuntimeError, match="IG.*NaN"):
        integrated_gradients.compute_integrated_gradients(
            NonfiniteGradient(), torch.arange(8.0).reshape(2, 1, 4), torch.zeros(2, dtype=torch.long), 2, 2, 2, 1,
        )


def test_small_ig_budget_selects_distinct_classes_and_only_reports_sampled_classes(tmp_path):
    class_ids = tuple(range(49))
    labels = np.repeat(class_ids, 2)
    context = SimpleNamespace(dataset_index=SimpleNamespace(head_name_to_idx={"level_2": 0}, level_labels=labels[:, None]))
    task = SimpleNamespace(train_indices=np.arange(len(labels)), level_name="level_2", class_ids=class_ids)
    select = integrated_gradients.select_balanced_task_sample_indices
    selected = select(context, task, "train", 32, 50, 42)
    np.testing.assert_array_equal(selected, select(context, task, "train", 32, 50, 42))
    assert len(selected) == len(set(labels[selected])) == 32

    save_task_reports(
        tmp_path, ("AA", "BB"), np.ones(1), np.array([[0.0, 0.0], [0.3, 0.5]]),
        np.array([0, 1]), np.zeros((2, 2)), {"stem": 1.0}, ("snv",), np.array([400.0, 500.0]), (), "max", True,
    )
    with (tmp_path / "band_importance_per_class.csv").open(encoding="utf-8", newline="") as file:
        assert {row["class"] for row in csv.DictReader(file)} == {"BB"}
    assert not (tmp_path / "band_importance_heatmap__AA.png").exists()


def test_preload_train_archive_respects_flag_and_validates_split(tmp_path, monkeypatch):
    train_root, exp_dir = tmp_path / "train", tmp_path / "exp"
    exp_dir.mkdir()
    wn = np.array([400.0, 500.0, 600.0], dtype=np.float32)
    sp0, sp1 = np.array([1.0, 2.0, 3.0], dtype=np.float32), np.array([4.0, 5.0, 6.0], dtype=np.float32)
    write_arc_data(train_root / "S1" / "a.arc_data", wn, sp0)
    write_arc_data(train_root / "S1" / "b.arc_data", wn, sp1)

    hierarchy = HierarchySpec.flat()
    dataset_index = DatasetIndex(train_root, hierarchy=hierarchy, load_intensity_enable=False)
    write_shared_config(exp_dir / SHARED_CONFIG_NAME, build_config({"label_schema": hierarchy.label_schema, "target_points": 3}))
    write_hierarchy_meta(
        exp_dir / HIERARCHY_META_FILE_NAME,
        build_hierarchy_meta(hierarchy, dataset_index.get_class_names("level_1")),
    )
    save_split_files(dataset_index, [0], [1], exp_dir)
    np.savez_compressed(
        exp_dir / TRAIN_ARCHIVE_NAME,
        version=np.asarray(TRAIN_ARCHIVE_VERSION), sample_count=np.asarray(1),
        samples=np.asarray(["S1/a.arc_data"], dtype=np.str_), wavenumbers=wn, intensities=sp0[None, :],
    )

    assert load_experiment_data_context(exp_dir, train_dir=train_root, load_intensity_enable=False).dataset_index._raw_intensities == {}

    ctx = load_experiment_data_context(
        exp_dir, train_dir=train_root, load_intensity_enable=False, preload_train_archive_enable=True,
    )
    called: list[str] = []
    real_loader = __import__("ramanv2.data.runtime.index", fromlist=["load_arc_intensity"]).load_arc_intensity
    monkeypatch.setattr("ramanv2.data.runtime.index.load_arc_intensity", lambda path: (called.append(path.name), real_loader(path))[1])
    np.testing.assert_allclose(ctx.dataset_index.get_raw_intensity(0), sp0)
    assert called == []
    np.testing.assert_allclose(ctx.dataset_index.get_raw_intensity(1), sp1)
    assert called == ["b.arc_data"]

    mismatch = DatasetIndex(train_root, hierarchy=hierarchy, load_intensity_enable=False)
    assert _preload_train_archive_intensities(exp_dir, mismatch, np.array([1], dtype=np.int64)) == 0
    assert mismatch._raw_intensities == {}
