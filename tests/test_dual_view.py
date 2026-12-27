import pytest
import torch

from ramanv2.core.config import build_config
from ramanv2.core.input_spec import build_input_spec
from ramanv2.experiments.snapshot import (
    SHARED_CONFIG_NAME,
    assert_shared_compatible,
    load_run_snapshot,
    write_yaml_dict,
)
from ramanv2.modeling.classifier import DualViewRamanClassifier, RamanClassifier1D
from ramanv2.modeling.factory import build_model, validate_model_input
from ramanv2.modeling.model_spec import build_model_spec
from ramanv2.training.optimizer import (
    HEAD_LEARNING_RATE_SCALE,
    STEM_LEARNING_RATE_SCALE,
    build_optimizer,
)
from ramanv2.training.train_spec import OptimizerSpec


def test_dual_view_config_switch_and_legacy_snapshot_compatibility(tmp_path):
    default_cfg = build_config()
    assert default_cfg.input.dual_view_use is True
    assert default_cfg.input.smooth_use is True
    assert default_cfg.input.d1_use is True
    assert default_cfg.model.intensity_fusion_weight == 0.7
    assert default_cfg.model.logit_fusion_use is True
    assert default_cfg.training.supcon_cross_source_weight == 2.0

    # 关闭双塔时，即使开启 d1_use 也仍构建原单塔 3 通道模型。
    single_d1 = build_config({"d1_use": True, "dual_view_use": False, "target_points": 32})
    assert single_d1.training.supcon_cross_source_weight == 2.0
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

    # 一份旧快照覆盖训练、模型和归因新增配置的默认值。
    legacy_values = build_config({"dual_view_use": False}).to_dict()
    for key in (
        "supcon_cross_source_weight", "head_dropout", "dual_view_use",
        "cuda_graph_use", "ig_amp_use", "intensity_fusion_weight", "logit_fusion_use",
    ):
        legacy_values.pop(key)
    legacy_values["source_balanced_sampling_use"] = True
    legacy_values["parent_loss_weight"] = 0.0
    write_yaml_dict(tmp_path / SHARED_CONFIG_NAME, legacy_values)
    restored = load_run_snapshot(tmp_path)
    assert restored.training.supcon_cross_source_weight == 1.0
    assert restored.model.head_dropout == 0.0
    assert restored.model.intensity_fusion_weight == 0.5
    assert not restored.model.logit_fusion_use
    assert restored.input.dual_view_use is False
    assert restored.execution.cuda_graph_use is False
    assert restored.analysis.ig_amp_use is False
    assert_shared_compatible(restored, legacy_values)


def test_dual_view_fusion_weights(tmp_path):
    for weight in (-0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="intensity_fusion_weight"):
            build_config({"intensity_fusion_weight": weight})

    a = torch.tensor([[10, -10]], dtype=torch.float16)
    b = -a
    for weight in (0.0, 0.35, 0.5, 0.7, 1.0):
        cfg = build_config({"intensity_fusion_weight": weight, "backbone_type": "direct", "encoder_type": "none"})
        for logit_fusion_use in (False, True):
            snapshot = {**cfg.to_dict(), "logit_fusion_use": logit_fusion_use}
            write_yaml_dict(tmp_path / SHARED_CONFIG_NAME, snapshot)
            restored = load_run_snapshot(tmp_path)
            model = build_model(2, build_model_spec(restored.model, build_input_spec(restored.input)))
            if logit_fusion_use:
                expected = (weight * a.float() + (1 - weight) * b.float()).log_softmax(1)
            else:
                expected = (weight * a.float().softmax(1) + (1 - weight) * b.float().softmax(1)).log()
            torch.testing.assert_close(model.fuse_logits(a, b), expected)


def test_dual_view_default_fusion_gradient_isolation_and_optimizer_groups():
    cfg = build_config({
        "dual_view_use": True,
        "target_points": 32,
        "backbone_type": "cnn",
        "encoder_type": "none",
        "pooling_type": "stat",
        "head_dropout": 0.0,
    })
    model = build_model(5, build_model_spec(cfg.model, build_input_spec(cfg.input)))
    assert isinstance(model, DualViewRamanClassifier)

    # 验证两塔的 stem 与 head 参数均正确进入对应学习率分组。
    opt_spec = OptimizerSpec(1e-3, 1e-4, 5.0, 10, 1e-5)
    optimizer = build_optimizer(model, opt_spec)
    groups = {round(group["lr"], 7): group["params"] for group in optimizer.param_groups}
    for prefix, scale in (("stem_branches", STEM_LEARNING_RATE_SCALE), ("head", HEAD_LEARNING_RATE_SCALE)):
        params = groups[round(opt_spec.learning_rate * scale, 7)]
        expected = [p for branch in (model.intensity_branch, model.derivative_branch)
                    for name, p in branch.named_parameters() if name.startswith(prefix)]
        assert sorted(map(id, params)) == sorted(map(id, expected))

    model.eval()
    x = torch.randn(4, 3, 32)
    (logits_int, emb_int), (logits_d1, emb_d1) = model.forward_branches(x)
    fused_log_probs, joint_emb = model(x, return_embedding_enable=True)
    expected = (0.7 * logits_int + 0.3 * logits_d1).log_softmax(dim=1)
    torch.testing.assert_close(fused_log_probs, expected)
    assert joint_emb.shape == (4, emb_int.size(1) + emb_d1.size(1))

    # 验证训练期独立损失反传时，两塔梯度完全隔离。
    model.train()
    model.zero_grad(set_to_none=True)
    (logits_int, _), _ = model.forward_branches(x)
    logits_int.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.intensity_branch.parameters())
    assert all(p.grad is None for p in model.derivative_branch.parameters())
