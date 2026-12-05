import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from ramanv2.analysis.integrated_gradients import compute_integrated_gradients
from ramanv2.analysis.layer_attribution import compute_layer_attribution, merge_layer_attribution_scores
from ramanv2.common.file_ops import write_json
from ramanv2.core.config import build_config
from ramanv2.core.input_spec import build_input_spec
from ramanv2.data.arc_data import write_arc_data
from ramanv2.data.dataset_mapping import DatasetMapping
from ramanv2.data.datasets import write_dataset_config
from ramanv2.data.profiles import resolve_selection
from ramanv2.evaluation.independent_test import evaluate_test_set
from ramanv2.evaluation.model_eval import evaluate_model_run
from ramanv2.experiments.snapshot import (
    SHARED_CONFIG_NAME,
    assert_shared_compatible,
    load_run_snapshot,
    write_yaml_dict,
)
from ramanv2.inference.predictor import load_predictor
from ramanv2.modeling.classifier import DualViewRamanClassifier, RamanClassifier1D
from ramanv2.modeling.factory import build_model, validate_model_input
from ramanv2.modeling.model_spec import build_model_spec
from ramanv2.training.optimizer import (
    HEAD_LEARNING_RATE_SCALE,
    STEM_LEARNING_RATE_SCALE,
    build_optimizer,
)
from ramanv2.training.train_spec import OptimizerSpec
from ramanv2.training.workflow import TrainRequest, run_training


def test_dual_view_config_switch_and_legacy_snapshot_compatibility(tmp_path):
    default_cfg = build_config()
    assert default_cfg.input.dual_view_use is True
    assert default_cfg.input.smooth_use is True
    assert default_cfg.input.d1_use is True

    # 关闭双塔时，即使开启 d1_use 也仍构建原单塔 3 通道模型。
    single_d1 = build_config({"d1_use": True, "dual_view_use": False, "target_points": 32})
    single_spec = build_model_spec(single_d1.model, build_input_spec(single_d1.input))
    assert single_spec.in_channels == 3
    assert single_spec.dual_view_enable is False
    assert isinstance(build_model(4, single_spec), RamanClassifier1D)

    # 开启双塔时自动启用 smooth_use 与 d1_use 并构建 DualViewRamanClassifier。
    dual_cfg = build_config({"dual_view_use": True, "smooth_use": False, "d1_use": False, "target_points": 32})
    assert dual_cfg.input.smooth_use is True
    assert dual_cfg.input.d1_use is True
    dual_input_spec = build_input_spec(dual_cfg.input)
    dual_model_spec = build_model_spec(dual_cfg.model, dual_input_spec)
    validate_model_input(dual_model_spec, dual_input_spec)
    assert isinstance(build_model(4, dual_model_spec), DualViewRamanClassifier)

    # 旧快照缺少 head_dropout 与 dual_view_use 时按历史默认（0.0 / False）恢复并兼容校验。
    legacy_values = build_config({"dual_view_use": False}).to_dict()
    legacy_values.pop("head_dropout")
    legacy_values.pop("dual_view_use")
    legacy_values["source_balanced_sampling_use"] = True
    legacy_values["parent_loss_weight"] = 0.0
    write_yaml_dict(tmp_path / SHARED_CONFIG_NAME, legacy_values)
    restored = load_run_snapshot(tmp_path)
    assert restored.model.head_dropout == 0.0
    assert restored.input.dual_view_use is False
    assert_shared_compatible(restored, legacy_values)


def test_dual_view_probability_fusion_gradient_isolation_and_optimizer_groups():
    cfg = build_config({
        "dual_view_use": True,
        "target_points": 32,
        "backbone_type": "cnn",
        "encoder_type": "none",
        "pooling_type": "stat",
        "head_dropout": 0.0,
    })
    input_spec = build_input_spec(cfg.input)
    model_spec = build_model_spec(cfg.model, input_spec)
    model = build_model(5, model_spec)
    assert isinstance(model, DualViewRamanClassifier)

    # 验证两塔的 stem 与 head 参数均正确进入对应学习率分组。
    opt_spec = OptimizerSpec(1e-3, 1e-4, 5.0, 10, 1e-5)
    optimizer = build_optimizer(model, opt_spec)
    lrs = {round(group["lr"], 7): len(group["params"]) for group in optimizer.param_groups}
    assert round(1e-3 * STEM_LEARNING_RATE_SCALE, 7) in lrs
    assert round(1e-3 * HEAD_LEARNING_RATE_SCALE, 7) in lrs
    assert lrs[round(1e-3 * STEM_LEARNING_RATE_SCALE, 7)] == 2 * len(
        [p for n, p in model.intensity_branch.named_parameters() if n.startswith("stem_branches")]
    )
    assert lrs[round(1e-3 * HEAD_LEARNING_RATE_SCALE, 7)] == 2 * len(
        [p for n, p in model.intensity_branch.named_parameters() if n.startswith("head")]
    )

    model.eval()
    x = torch.randn(4, 3, 32)
    (logits_int, emb_int), (logits_d1, emb_d1) = model.forward_branches(x)
    fused_log_probs, joint_emb = model(x, return_embedding_enable=True)
    expected_probs = 0.5 * logits_int.softmax(dim=1) + 0.5 * logits_d1.softmax(dim=1)
    torch.testing.assert_close(fused_log_probs.softmax(dim=1), expected_probs, atol=1e-6, rtol=1e-5)
    assert joint_emb.shape == (4, emb_int.size(1) + emb_d1.size(1))

    # 验证训练期独立损失反传时，两塔梯度完全隔离。
    model.train()
    model.zero_grad(set_to_none=True)
    (logits_int, _), _ = model.forward_branches(x)
    logits_int.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.intensity_branch.parameters())
    assert all(p.grad is None for p in model.derivative_branch.parameters())


def test_dual_view_end_to_end_training_eval_inference_and_analysis(tmp_path):
    dataset_dir = tmp_path / "dataset" / "PB"
    taxonomy = "taxonomy.json"
    mapping = DatasetMapping(
        ("genus", "species"), "species", "genus",
        {
            "AAA": {"genus": "First", "species": "AAA"},
            "BBB": {"genus": "First", "species": "BBB"},
            "CCC": {"genus": "Second", "species": "CCC"},
        },
    )
    write_json(dataset_dir / taxonomy, mapping.to_payload())
    write_dataset_config(dataset_dir, "PB", [], dataset_id="PB", taxonomy=taxonomy)
    selection = resolve_selection("PB", project_root=tmp_path)
    train_dir = dataset_dir / selection.profile.root_train_clean
    test_dir = dataset_dir / selection.profile.root_test
    axis = np.linspace(400.0, 1800.0, 32, dtype=np.float32)
    for index, (genus, sp) in enumerate((("First", "AAA"), ("First", "BBB"), ("Second", "CCC"))):
        for cell in range(4):
            waveform = np.sin(axis / (25 + index * 12) + cell * 0.1).astype(np.float32)
            write_arc_data(train_dir / genus / sp / f"{sp}2024010{cell % 2 + 1}_01_cell{cell}.arc_data", axis, waveform)
        write_arc_data(test_dir / sp / f"{sp}20240201_01_cell0.arc_data", axis, np.sin(axis / (25 + index * 12)).astype(np.float32))

    config = build_config({
        "dataset_id": "PB",
        "profile_id": "PB",
        "label_schema": selection.hierarchy.label_schema,
        "target_points": len(axis),
        "dual_view_use": True,
        "backbone_type": "cnn",
        "encoder_type": "none",
        "pooling_type": "stat",
        "se_use": True,
        "epochs": 2,
        "batch_size": 4,
        "train_loader_num_workers": 0,
        "val_loader_num_workers": 0,
        "use_gpu": False,
        "use_amp": False,
        "parent_loss_weight": 0.1,
    })
    experiment_dir = tmp_path / "dual_exp"
    meta = run_training(TrainRequest(config, selection=selection, experiment_dir=experiment_dir))
    assert meta["trained"] is True
    assert (experiment_dir / "model.pt").is_file()
    se_stats = torch.load(experiment_dir / "se_stats.pt", weights_only=True)
    assert any(name.startswith("intensity_branch.") for name in se_stats)
    assert any(name.startswith("derivative_branch.") for name in se_stats)

    # 验证集与独立测试集均可直接加载单 .pt 双塔预测。
    val_dir = evaluate_model_run(experiment_dir, device="cpu", train_dir=train_dir)
    assert (val_dir / "mapped_parent" / "metrics.json").is_file()
    test_report = evaluate_test_set(experiment_dir, device="cpu", test_dir=test_dir, train_dir=train_dir)
    assert test_report["support"] == 3
    assert "mapped_parent_result_dir" in test_report

    # 验证 IG 与 Layer Attribution 均可正常分析双塔模型。
    predictor = load_predictor(experiment_dir, "cpu")
    model = predictor.model
    assert isinstance(model, DualViewRamanClassifier)
    dummy_inputs = torch.randn(6, 3, len(axis))
    dummy_labels = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)
    ig_result = compute_integrated_gradients(model, dummy_inputs, dummy_labels, 6, 4, 2, 3)
    assert ig_result.channel_importance.shape == (3,)
    assert np.isfinite(ig_result.channel_importance).all()
    layer_scores = compute_layer_attribution(model, dummy_inputs, dummy_labels)
    merged = merge_layer_attribution_scores(layer_scores)
    assert "intensity.stem" in merged and "derivative.stem" in merged
    assert "intensity.layer1" in merged and "derivative.layer1" in merged

    # 验证快速 IG（参数冻结 + autograd.grad + alpha 打包）与逐 step 基准数值一致且不污染权重梯度。
    baseline = dummy_inputs.mean(dim=0, keepdim=True)
    ref_grad = torch.zeros_like(dummy_inputs)
    for step in range(4):
        alpha = (step + 0.5) / 4.0
        point = (baseline + alpha * (dummy_inputs - baseline)).detach().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        model(point).gather(1, dummy_labels[:, None]).sum().backward()
        ref_grad += point.grad.detach()
    ref_attr = (dummy_inputs - baseline) * ref_grad / 4.0
    ref_channel = ref_attr.abs().mean(dim=2).mean(dim=0).numpy()
    ref_channel /= ref_channel.sum() + 1e-8
    model.zero_grad(set_to_none=True)
    fast_ig = compute_integrated_gradients(model, dummy_inputs, dummy_labels, 6, 4, 2, 3)
    np.testing.assert_allclose(fast_ig.channel_importance, ref_channel, rtol=1e-4, atol=1e-5)
    assert all(parameter.requires_grad for parameter in model.parameters())
    assert all(parameter.grad is None for parameter in model.parameters())
