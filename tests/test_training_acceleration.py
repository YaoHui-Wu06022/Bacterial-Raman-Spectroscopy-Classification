"""训练加速（TF32、自动 bf16/fp16 AMP、零同步损失与 torch.compile）单元测试。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ramanv2.bid.config import build_bid_config
from ramanv2.common import device as device_module
from ramanv2.common.device import resolve_amp_dtype
from ramanv2.core.config import build_config
from ramanv2.core.input_spec import build_input_spec
from ramanv2.experiments.snapshot import assert_shared_compatible, load_run_snapshot, write_yaml_dict
from ramanv2.modeling.factory import build_model
from ramanv2.modeling.model_spec import build_model_spec
from ramanv2.training.checkpoint import TrainingState
from ramanv2.training.loop import (
    _compute_batch_losses,
    _resolve_compiled_train_forward,
    _update_ema_class_loss,
)
from ramanv2.training.losses import FocalLoss, SupConLoss
from ramanv2.training.split import TrainTask
from ramanv2.training.train_spec import build_execution_spec, build_training_spec
from ramanv2.training.workflow import _set_random_seed


def test_resolve_amp_dtype_and_tf32_toggle(monkeypatch) -> None:
    """Ampere+ 优先 bfloat16，非原生 bf16 CUDA 回退 float16，TF32 与 deterministic 互斥。"""
    assert resolve_amp_dtype(torch.device("cpu"), True) is None
    assert resolve_amp_dtype(torch.device("cuda"), False) is None

    monkeypatch.setattr(device_module, "_is_native_bf16_supported", lambda: True)
    assert resolve_amp_dtype(torch.device("cuda"), True) == torch.bfloat16

    monkeypatch.setattr(device_module, "_is_native_bf16_supported", lambda: False)
    assert resolve_amp_dtype(torch.device("cuda"), True) == torch.float16

    _set_random_seed(42, deterministic_enable=False)
    if hasattr(torch.backends.cuda.matmul, "fp32_precision") and hasattr(torch.backends.cudnn, "conv"):
        assert torch.backends.cuda.matmul.fp32_precision == "tf32"
        assert torch.backends.cudnn.conv.fp32_precision == "tf32"
    else:
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
    _set_random_seed(42, deterministic_enable=True)
    if hasattr(torch.backends.cuda.matmul, "fp32_precision") and hasattr(torch.backends.cudnn, "conv"):
        assert torch.backends.cuda.matmul.fp32_precision == "ieee"
        assert torch.backends.cudnn.conv.fp32_precision == "ieee"
    else:
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False
    _set_random_seed(42, deterministic_enable=False)


def test_zero_sync_losses_and_ema_match_legacy_path() -> None:
    """整批有效零同步路径与掩码路径在损失和 EMA 更新上数值完全等价。"""
    torch.manual_seed(7)
    logits = torch.randn(8, 4, requires_grad=True)
    embeddings = torch.randn(8, 16)
    labels = torch.tensor([[0, 0], [0, 1], [1, 2], [1, 3], [0, 0], [0, 1], [1, 2], [1, 3]])
    weights = torch.tensor([1.0, 1.2, 0.8, 1.5], dtype=torch.float32)
    criterion = FocalLoss(1.2, weights, -1)
    supcon = SupConLoss(0.12)
    train_task = TrainTask(
        level_index=1,
        level_name="level_2",
        num_classes=4,
        train_indices=np.arange(8),
        val_indices=np.arange(4),
        weight_labels=np.array([0, 1, 2, 3]),
    )
    parent_mask = torch.tensor([[True, True, False, False], [False, False, True, True]])
    parent_loss = (parent_mask, FocalLoss(1.2))

    fast = _compute_batch_losses(
        logits,
        embeddings,
        labels,
        criterion,
        supcon,
        train_task,
        0.01,
        0.01,
        parent_loss,
        0.1,
        valid_count=8,
        all_valid_enable=True,
        parent_all_valid_enable=True,
    )
    masked = _compute_batch_losses(
        logits,
        embeddings,
        labels,
        criterion,
        supcon,
        train_task,
        0.01,
        0.01,
        parent_loss,
        0.1,
        valid_count=None,
        all_valid_enable=False,
        parent_all_valid_enable=False,
    )
    for key in ("classification", "align", "supcon", "parent", "total"):
        assert torch.allclose(fast[key], masked[key], atol=1e-6), f"mismatch on {key}"

    # 验证未在 batch 中出现的类别（类别 3）EMA 不被覆盖。
    config = build_config({"use_ema": True, "ema_alpha": 0.9})
    train_spec = build_training_spec(config.training, config.execution)
    state = TrainingState(ema_class_ce=torch.tensor([1.0, 2.0, 3.0, 4.0]))
    partial_targets = torch.tensor([0, 0, 1, 2])
    partial_logits = logits[:4].detach()
    _update_ema_class_loss(
        state,
        {"logits": partial_logits, "targets": partial_targets},
        train_spec,
    )
    assert float(state.ema_class_ce[3]) == 4.0
    assert float(state.ema_class_ce[0]) != 1.0


def test_compile_use_config_snapshot_and_routing(tmp_path: Path, monkeypatch) -> None:
    """compile_use 全局默认关闭、仅 BID ref 开启、旧快照兼容，且双塔编译不污染权重键名。"""
    default_config = build_config({})
    assert default_config.execution.compile_use is False
    assert build_execution_spec(default_config.execution).compile_enable is False

    enabled_config = build_config({"compile_use": True})
    assert enabled_config.execution.compile_use is True
    assert build_execution_spec(enabled_config.execution).compile_enable is True

    bid_ref = build_bid_config("ref")
    bid_finetune = build_bid_config("finetune")
    assert bid_ref.execution.compile_use is True
    assert bid_finetune.execution.compile_use is False
    for bid_config in (bid_ref, bid_finetune):
        assert bid_config.training.epochs == 50
        assert (bid_config.training.align_start, bid_config.training.align_end) == (6, 18)
        assert (bid_config.training.supcon_start, bid_config.training.supcon_end) == (10, 22)

    # 模拟不含训练编译和 IG 精度开关的旧快照。
    legacy_values = default_config.to_dict()
    legacy_values.pop("compile_use")
    legacy_values.pop("ig_amp_use")
    write_yaml_dict(tmp_path / "shared_config.yaml", legacy_values)
    loaded = load_run_snapshot(tmp_path)
    assert loaded.execution.compile_use is False
    assert loaded.analysis.ig_amp_use is False
    assert_shared_compatible(default_config, legacy_values)

    # 双塔与单塔编译路由：CPU 自动跳过，CUDA+Triton 编译目标正确且原始模型无 _orig_mod 污染。
    dual_config = build_config({"dual_view_use": True, "compile_use": True})
    dual_model = build_model(3, build_model_spec(dual_config.model, build_input_spec(dual_config.input)))
    single_config = build_config({"dual_view_use": False, "compile_use": True})
    single_model = build_model(3, build_model_spec(single_config.model, build_input_spec(single_config.input)))

    logs: list[str] = []
    assert _resolve_compiled_train_forward(dual_model, torch.device("cpu"), True, logs.append) is None
    assert any("CPU" in message for message in logs)

    captured: list[tuple[object, dict[str, object]]] = []

    def fake_compile(target, **kwargs):
        captured.append((target, kwargs))
        return target

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "triton" else None)
    monkeypatch.setattr(torch, "compile", fake_compile)

    compiled_dual = _resolve_compiled_train_forward(dual_model, torch.device("cuda"), True, logs.append)
    compiled_single = _resolve_compiled_train_forward(single_model, torch.device("cuda"), True, logs.append)
    assert compiled_dual == dual_model.forward_branches
    assert compiled_single is single_model
    assert captured[0][1] == {"dynamic": None}
    assert captured[1][1] == {"dynamic": None}
    assert all(not key.startswith("_orig_mod.") for key in dual_model.state_dict())
