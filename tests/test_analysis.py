import argparse
import csv
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from ramanv2.analysis import integrated_gradients, interpret
from ramanv2.analysis.attribution_report import save_task_reports
from ramanv2.cli.analyze import configure_parser
from ramanv2.core.config import build_config
from ramanv2.core.input_spec import build_input_spec
from ramanv2.modeling.factory import build_model
from ramanv2.modeling.model_spec import build_model_spec


def test_umap_slot_publishes_only_umap(tmp_path, monkeypatch):
    figure_dir = tmp_path / interpret.ANALYSIS_RESULT_DIR_NAME / "figures"
    figure_dir.mkdir(parents=True)
    umap_path = figure_dir / interpret.UMAP_FIGURE_NAME
    umap_path.write_bytes(b"previous umap")
    attribution_path = figure_dir / "channel_importance_IG.png"
    attribution_path.write_bytes(b"existing attribution")
    task = SimpleNamespace(slot_dir=str(tmp_path))
    monkeypatch.setattr(interpret, "load_experiment_data_context", Mock())
    monkeypatch.setattr(interpret, "build_slot_task", Mock(return_value=task))
    monkeypatch.setattr(interpret, "load_predictor", Mock())

    def save_umap(_context, _task, _model, _device, output_path):
        assert output_path != umap_path and output_path.suffix == ".png"
        output_path.write_bytes(b"new umap")

    monkeypatch.setattr(interpret, "_save_task_umap", save_umap)
    assert interpret.umap_slot(tmp_path, device="cpu") == umap_path
    assert umap_path.read_bytes() == b"new umap"
    assert attribution_path.read_bytes() == b"existing attribution"
    assert set(figure_dir.iterdir()) == {umap_path, attribution_path}


@pytest.mark.parametrize(("overrides", "runtime_ig_amp", "expected_ig_amp"), [
    ({"use_amp": True}, None, False),
    ({"use_amp": False, "ig_amp_use": True}, None, True),
    ({"ig_amp_use": False}, True, True),
    ({"ig_amp_use": True}, False, False),
])
def test_attribution_only_keeps_umap_and_uses_own_precision(
    tmp_path, monkeypatch, overrides, runtime_ig_amp, expected_ig_amp,
):
    config = build_config(overrides)
    context = SimpleNamespace(config=config, input_spec=build_input_spec(config.input))
    indices = np.arange(3)
    task = interpret.AnalysisTask("level_1", (0,), ("AA",), str(tmp_path), indices, indices)
    figure_dir = tmp_path / interpret.ANALYSIS_RESULT_DIR_NAME / "figures"
    figure_dir.mkdir(parents=True)
    umap_path = figure_dir / interpret.UMAP_FIGURE_NAME
    umap_path.write_bytes(b"existing umap")
    stale_path = figure_dir / "stale_attribution.png"
    stale_path.touch()
    inputs = torch.ones(3, context.input_spec.in_channels, 32)
    result = SimpleNamespace(
        channel_importance=np.ones(1), band_importance=None, sample_counts=np.array([3]),
        mean_spectra=None, sample_count=3, batch_size=1, amp_dtype=None,
    )
    compute_ig = Mock(return_value=result)
    compute_layers = Mock(return_value={})
    save_umap = Mock()
    monkeypatch.setattr(interpret, "load_experiment_data_context", Mock(return_value=context))
    monkeypatch.setattr(interpret, "build_slot_task", Mock(return_value=task))
    monkeypatch.setattr(interpret, "load_predictor", Mock())
    monkeypatch.setattr(interpret, "select_balanced_task_sample_indices", Mock(return_value=indices))
    monkeypatch.setattr(interpret, "collect_task_inputs", Mock(return_value=(inputs, torch.zeros(3, dtype=torch.long))))
    monkeypatch.setattr(interpret, "compute_integrated_gradients", compute_ig)
    monkeypatch.setattr(interpret, "compute_layer_attribution", compute_layers)
    monkeypatch.setattr(interpret, "_save_task_umap", save_umap)

    def save_reports(output_dir: Path, *args):
        (output_dir / "channel_importance_IG.png").write_bytes(b"new attribution")

    monkeypatch.setattr(interpret, "save_task_reports", save_reports)
    interpret.interpret_slot(tmp_path, device="cpu", umap_enable=False, ig_amp_enable=runtime_ig_amp)
    assert umap_path.read_bytes() == b"existing umap"
    assert (figure_dir / "channel_importance_IG.png").read_bytes() == b"new attribution"
    assert not stale_path.exists()
    assert compute_ig.call_args.kwargs["amp_enable"] is expected_ig_amp
    assert compute_layers.call_args.args[1].size(0) == result.batch_size
    save_umap.assert_not_called()


@pytest.mark.parametrize(("resolved", "expected"), [
    (torch.float16, None), (torch.bfloat16, torch.bfloat16), (None, None),
])
def test_ig_autocast_only_uses_native_bf16(monkeypatch, resolved, expected):
    monkeypatch.setattr(integrated_gradients, "resolve_amp_dtype", Mock(return_value=resolved))
    assert integrated_gradients._resolve_ig_amp_dtype(torch.device("cuda"), True) == expected


def test_ig_cuda_batching_caps_samples_and_steps_for_dual_view():
    config = build_config({"dual_view_use": True, "backbone_type": "direct", "encoder_type": "none"})
    model = build_model(2, build_model_spec(config.model, build_input_spec(config.input)))
    resolve = integrated_gradients._resolve_ig_batch_sizes
    assert resolve(model.intensity_branch, 64, 995, 32, "cuda") == (64, 4)
    assert resolve(model, 64, 995, 32, "cuda") == (64, 2)
    assert resolve(model, 256, 1000, 32, "cuda") == (128, 1)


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


def test_analyze_cli_ig_amp_override_reaches_analysis(monkeypatch):
    run = Mock()
    monkeypatch.setattr(interpret, "interpret_slot", run)
    parser = argparse.ArgumentParser()
    configure_parser(parser)
    for flags, override in (([], None), (["--ig-amp"], True), (["--no-ig-amp"], False)):
        args = parser.parse_args(["--source-dir", "experiment", *flags])
        assert args.run_command(args) == 0
        assert run.call_args.kwargs["ig_amp_enable"] is override
