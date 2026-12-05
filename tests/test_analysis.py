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
    monkeypatch.setattr(interpret, "load_experiment_data_context", Mock(return_value=context))
    monkeypatch.setattr(interpret, "build_slot_task", Mock(return_value=task))
    monkeypatch.setattr(interpret, "load_predictor", Mock())

    def save_umap(_context, _task, _model, _device, output_path):
        assert output_path != umap_path and output_path.suffix == ".png"
        output_path.write_bytes(b"new umap")

    monkeypatch.setattr(interpret, "_save_task_umap", save_umap)
    assert interpret.umap_slot(tmp_path, device="cpu") == umap_path
    assert attribution_path.read_bytes() == b"previous attribution"

    def analyze(_context, _task, _device, output_dir, **options):
        assert not options["collect_embedding"]
        (output_dir / attribution_path.name).write_bytes(b"new attribution")
        result = SimpleNamespace(
            channel_importance=np.ones(1), sample_counts=np.array([1]), sample_count=1, amp_dtype=None,
        )
        return result, {}

    analyze_task = Mock(side_effect=analyze)
    monkeypatch.setattr(interpret, "_analyze_task", analyze_task)
    interpret.interpret_slot(tmp_path, device="cpu", umap_enable=False)
    assert analyze_task.call_args.kwargs["ig_amp_enable"] is False
    interpret.interpret_slot(tmp_path, device="cpu", umap_enable=False, ig_amp_enable=True)
    assert analyze_task.call_args.kwargs["ig_amp_enable"] is True
    assert umap_path.read_bytes() == b"new umap"
    assert attribution_path.read_bytes() == b"new attribution"


def test_ig_cuda_policy_caps_dual_view_batches_and_only_uses_bf16(monkeypatch):
    config = build_config({"dual_view_use": True, "backbone_type": "direct", "encoder_type": "none"})
    model = build_model(2, build_model_spec(config.model, build_input_spec(config.input)))
    resolve = integrated_gradients._resolve_ig_batch_sizes
    assert resolve(model.intensity_branch, 64, 995, 32, "cuda") == (64, 4)
    assert resolve(model, 64, 995, 32, "cuda") == (64, 2)
    assert resolve(model, 256, 1000, 32, "cuda") == (128, 1)
    amp = Mock(side_effect=[torch.float16, torch.bfloat16])
    monkeypatch.setattr(integrated_gradients, "resolve_amp_dtype", amp)
    device = torch.device("cuda")
    assert integrated_gradients._resolve_ig_amp_dtype(device, True) is None
    assert integrated_gradients._resolve_ig_amp_dtype(device, True) == torch.bfloat16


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
