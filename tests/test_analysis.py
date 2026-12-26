import csv
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from ramanv2.analysis import integrated_gradients, interpret
from ramanv2.analysis.attribution_report import save_task_reports
from ramanv2.core.config import AnalysisConfig, build_config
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
from ramanv2.ui.page_views import result_analysis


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
        result = SimpleNamespace(
            channel_importance=np.ones(1),
            sample_counts=np.array([1]),
            sample_count=1,
            amp_dtype=None,
            ig_steps=analysis_config.ig_steps,
        )
        return result, {}

    analyze_task = Mock(side_effect=analyze)
    monkeypatch.setattr(interpret, "_analyze_task", analyze_task)
    interpret.interpret_slot(tmp_path, device="cpu", umap_enable=False)
    assert load_context.call_args.kwargs["preload_train_archive_enable"] is True
    default_analysis = analyze_task.call_args.args[4]
    assert default_analysis.ig_amp_use is True
    assert default_analysis.ig_steps == 8
    assert default_analysis.separate_class_plots_use is False
    interpret.interpret_slot(
        tmp_path,
        device="cpu",
        umap_enable=False,
        ig_amp_enable=False,
        ig_steps=16,
        separate_class_plots_enable=True,
    )
    overridden_analysis = analyze_task.call_args.args[4]
    assert overridden_analysis.ig_amp_use is False
    assert overridden_analysis.ig_steps == 16
    assert overridden_analysis.separate_class_plots_use is True
    assert umap_path.read_bytes() == b"new umap"
    assert attribution_path.read_bytes() == b"new attribution"
    log_text = (tmp_path / interpret.ANALYSIS_RESULT_DIR_NAME / "logs" / interpret.ANALYSIS_LOG_FILE_NAME).read_text(
        encoding="utf-8",
    )
    assert "deterministic=False" in log_text
    assert "IG quadrature: Gauss-Legendre (16 steps)" in log_text
    assert "=== Timing Summary ===" in log_text


def test_ig_cuda_policy_budgets_and_bf16_only_amp(monkeypatch):
    config = build_config({"dual_view_use": True, "backbone_type": "direct", "encoder_type": "none"})
    model = build_model(2, build_model_spec(config.model, build_input_spec(config.input)))
    resolve = integrated_gradients._resolve_ig_batch_sizes
    assert resolve(model.intensity_branch, 64, 995, 32, "cuda") == (64, 8)
    assert resolve(model.intensity_branch, 64, 995, 32, "cuda", amp_dtype=torch.bfloat16) == (64, 16)
    assert resolve(model, 64, 995, 32, "cuda") == (64, 4)
    assert resolve(model, 64, 995, 8, "cuda", amp_dtype=torch.bfloat16) == (64, 8)
    assert resolve(model, 256, 1000, 32, "cuda") == (256, 1)
    assert resolve(model, 64, 995, 8, "cpu") == (64, 2)

    amp = Mock(side_effect=[torch.float16, torch.bfloat16])
    monkeypatch.setattr(integrated_gradients, "resolve_amp_dtype", amp)
    device = torch.device("cuda")
    assert integrated_gradients._resolve_ig_amp_dtype(device, True) is None
    assert integrated_gradients._resolve_ig_amp_dtype(device, True) == torch.bfloat16


def test_ig_gauss_legendre_exact_for_linear_and_conv_bn_fusion_matches():
    weights = torch.tensor([1.0, 2.0, 4.0], dtype=torch.float32)

    class LinearChannelModel(torch.nn.Module):
        def forward(self, values):
            score = (values * weights.view(1, 3, 1)).sum(dim=(1, 2))
            return torch.stack((score, -score), dim=1)

    inputs = torch.tensor(
        [
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            [[2.0, 2.0], [2.0, 2.0], [2.0, 2.0]],
        ],
        dtype=torch.float32,
    )
    labels = torch.zeros(2, dtype=torch.long)
    result = integrated_gradients.compute_integrated_gradients(
        LinearChannelModel(), inputs, labels, 2, 4, 10, 2,
    )
    np.testing.assert_allclose(result.channel_importance, np.array([1.0, 2.0, 4.0]) / 7.0, atol=1e-5)

    # 验证 Conv1d + BatchNorm1d 融合与原模型数值等价，且不改动原模型结构。
    torch.manual_seed(0)
    cfg = build_config({
        "dual_view_use": False,
        "smooth_use": True,
        "d1_use": False,
        "target_points": 32,
        "backbone_type": "cnn",
        "encoder_type": "none",
        "pooling_type": "stat",
        "head_dropout": 0.0,
    })
    model = build_model(3, build_model_spec(cfg.model, build_input_spec(cfg.input)))
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm1d):
            module.running_mean.uniform_(-0.5, 0.5)
            module.running_var.uniform_(0.5, 2.0)
            module.weight.data.uniform_(0.5, 1.5)
            module.bias.data.uniform_(-0.3, 0.3)
    model.eval()
    bn_count_before = sum(isinstance(m, torch.nn.BatchNorm1d) for m in model.modules())
    fused = integrated_gradients._build_fused_eval_model(model)
    assert fused is not model
    assert sum(isinstance(m, torch.nn.BatchNorm1d) for m in fused.modules()) == 0
    assert sum(isinstance(m, torch.nn.BatchNorm1d) for m in model.modules()) == bn_count_before

    sample = torch.randn(4, 2, 32)
    ref_x = sample.clone().requires_grad_(True)
    fused_x = sample.clone().requires_grad_(True)
    ref_out = model(ref_x)
    fused_out = fused(fused_x)
    torch.testing.assert_close(fused_out, ref_out, atol=1e-5, rtol=1e-5)
    ref_grad = torch.autograd.grad(ref_out[:, 0].sum(), ref_x)[0]
    fused_grad = torch.autograd.grad(fused_out[:, 0].sum(), fused_x)[0]
    torch.testing.assert_close(fused_grad, ref_grad, atol=1e-5, rtol=1e-5)


def test_ui_recompute_analysis_uses_latest_analysis_defaults(tmp_path, monkeypatch):
    interpret_mock = Mock(return_value=tmp_path)
    monkeypatch.setattr(interpret, "interpret_slot", interpret_mock)
    defaults = AnalysisConfig()
    assert result_analysis._compute_analysis(tmp_path, umap_enable=False) == tmp_path
    interpret_mock.assert_called_once_with(
        tmp_path,
        umap_enable=False,
        ig_amp_enable=defaults.ig_amp_use,
        ig_steps=defaults.ig_steps,
        separate_class_plots_enable=defaults.separate_class_plots_use,
    )


def test_ig_oom_reduces_step_chunk_and_splits_microbatch():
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
    expected = integrated_gradients.compute_integrated_gradients(
        OomAboveTwo(False), inputs, labels, 4, 4, 10, 2,
    )
    recovered = integrated_gradients.compute_integrated_gradients(
        OomAboveTwo(True), inputs, labels, 4, 4, 10, 2,
    )
    np.testing.assert_allclose(recovered.channel_importance, expected.channel_importance, atol=1e-6)
    np.testing.assert_allclose(recovered.band_importance, expected.band_importance, atol=1e-6)


def test_ig_rejects_nonfinite_attribution():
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
    index = SimpleNamespace(head_name_to_idx={"level_2": 0}, level_labels=labels[:, None])
    context = SimpleNamespace(dataset_index=index)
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
    train_root = tmp_path / "train"
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir()
    wn = np.array([400.0, 500.0, 600.0], dtype=np.float32)
    sp0 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    sp1 = np.array([4.0, 5.0, 6.0], dtype=np.float32)
    write_arc_data(train_root / "S1" / "a.arc_data", wn, sp0)
    write_arc_data(train_root / "S1" / "b.arc_data", wn, sp1)

    hierarchy = HierarchySpec.flat()
    dataset_index = DatasetIndex(train_root, hierarchy=hierarchy, load_intensity_enable=False)
    config = build_config({"label_schema": hierarchy.label_schema, "target_points": 3})
    write_shared_config(exp_dir / SHARED_CONFIG_NAME, config)
    write_hierarchy_meta(
        exp_dir / HIERARCHY_META_FILE_NAME,
        build_hierarchy_meta(hierarchy, dataset_index.get_class_names("level_1")),
    )
    save_split_files(dataset_index, [0], [1], exp_dir)
    np.savez_compressed(
        exp_dir / TRAIN_ARCHIVE_NAME,
        version=np.asarray(TRAIN_ARCHIVE_VERSION),
        sample_count=np.asarray(1),
        samples=np.asarray(["S1/a.arc_data"], dtype=np.str_),
        wavenumbers=wn,
        intensities=sp0[None, :],
    )

    # load_intensity_enable=False 且未显式请求预加载时，不解压 train_data.npz。
    ctx_lazy = load_experiment_data_context(exp_dir, train_dir=train_root, load_intensity_enable=False)
    assert ctx_lazy.dataset_index._raw_intensities == {}

    # 显式请求预加载时，命中训练切分样本且不读取对应 .arc_data。
    ctx_preloaded = load_experiment_data_context(
        exp_dir,
        train_dir=train_root,
        load_intensity_enable=False,
        preload_train_archive_enable=True,
    )
    called_paths: list[str] = []
    real_loader = __import__("ramanv2.data.runtime.index", fromlist=["load_arc_intensity"]).load_arc_intensity

    def spy_load(path):
        called_paths.append(path.name)
        return real_loader(path)

    monkeypatch.setattr("ramanv2.data.runtime.index.load_arc_intensity", spy_load)
    np.testing.assert_allclose(ctx_preloaded.dataset_index.get_raw_intensity(0), sp0)
    assert called_paths == []
    np.testing.assert_allclose(ctx_preloaded.dataset_index.get_raw_intensity(1), sp1)
    assert called_paths == ["b.arc_data"]

    # 切分不匹配时拒绝使用过期的 train_data.npz。
    mismatch_index = DatasetIndex(train_root, hierarchy=hierarchy, load_intensity_enable=False)
    assert _preload_train_archive_intensities(exp_dir, mismatch_index, np.array([1], dtype=np.int64)) == 0
    assert mismatch_index._raw_intensities == {}
