"""模型中间层的 activation × gradient 归因。"""

from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn as nn

from ramanv2.common.device import is_out_of_memory_error
from ramanv2.modeling.layers import ResidualBottleneck1D


def compute_layer_attribution(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    *,
    batch_size: int | None = None,
) -> dict[str, float]:
    """按样本数累积层归因，显存不足时缩小微批，全部完成后再归一化。"""
    model.eval()
    modules = _collect_attribution_modules(model)
    batch_size = len(inputs) if batch_size is None else max(1, batch_size)
    totals: dict[str, float] = {}
    start = 0
    while start < len(inputs):
        values = inputs[start : start + batch_size]
        try:
            scores = _compute_layer_scores(model, modules, values, labels[start : start + batch_size])
        except RuntimeError as error:
            if not is_out_of_memory_error(error) or len(values) == 1:
                raise
            batch_size = len(values) // 2
            continue
        for name, score in scores.items():
            totals[name] = totals.get(name, 0.0) + score * len(values)
        start += len(values)
    total = sum(totals.values()) + 1e-8 * len(inputs)
    return {name: value / total for name, value in totals.items()}


def _compute_layer_scores(
    model: nn.Module, modules: dict[str, nn.Module], inputs: torch.Tensor, labels: torch.Tensor,
) -> dict[str, float]:
    """单个微批只对输入求导，失败时也要卸载钩子并释放本批激活。"""
    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}
    hooks = []
    for name, module in modules.items():
        hooks.append(module.register_forward_hook(_build_forward_hook(activations, name)))
        hooks.append(module.register_full_backward_hook(_build_backward_hook(gradients, name)))
    has_rnn = any(isinstance(module, nn.RNNBase) for module in model.modules())
    grad_context = torch.backends.cudnn.flags(enabled=False) if has_rnn else nullcontext()
    try:
        with grad_context:
            values = inputs.detach().requires_grad_(True)
            logits = model(values)
            torch.autograd.grad(logits.gather(1, labels[:, None]).sum(), values)
        names = [name for name in activations if name in gradients]
        if not names:
            return {}
        scores = torch.stack([(activations[name] * gradients[name]).abs().mean() for name in names])
        return dict(zip(names, scores.tolist(), strict=True))
    finally:
        for hook in hooks:
            hook.remove()
        activations.clear()
        gradients.clear()


def merge_layer_attribution_scores(layer_scores: dict[str, float]) -> dict[str, float]:
    """将细粒度残差块和编码器层归并为 stage 摘要。"""
    groups: dict[str, float] = {}
    for name, value in layer_scores.items():
        group_name = _resolve_layer_group_name(name)
        groups[group_name] = groups.get(group_name, 0.0) + value
    total = sum(groups.values())
    return {name: value / (total + 1e-8) for name, value in groups.items()}


_DUAL_BRANCH_PREFIXES: tuple[tuple[str, str], ...] = (
    ("intensity_branch.", "intensity"),
    ("derivative_branch.", "derivative"),
)


def _split_branch_prefix(name: str) -> tuple[str | None, str]:
    """拆分双塔模块前缀，返回分支显示名和塔内相对路径。"""
    for prefix, label in _DUAL_BRANCH_PREFIXES:
        if name.startswith(prefix):
            return label, name[len(prefix) :]
    return None, name


def _collect_attribution_modules(model: torch.nn.Module) -> dict[str, torch.nn.Module]:
    """收集残差块、编码器层与输入投影等可解释模块。"""
    modules: dict[str, torch.nn.Module] = {}
    for name, module in model.named_modules():
        _, relative_name = _split_branch_prefix(name)
        if isinstance(module, (ResidualBottleneck1D, nn.TransformerEncoderLayer, nn.LSTM)):
            modules[name] = module
        elif relative_name in ("conv1", "input_proj") or (
            relative_name.startswith("stem_branches.") and relative_name.count(".") == 1
        ):
            modules[name] = module
    if modules:
        return modules
    return {
        name: module
        for name, module in model.named_modules()
        if _split_branch_prefix(name)[1] in ("layer1", "layer2", "layer3", "layer4", "transformer", "lstm")
    }


def _resolve_layer_group_name(name: str) -> str:
    """将模块路径映射为日志使用的 stage 名称；双塔保留分支标识。"""
    branch_label, relative_name = _split_branch_prefix(name)
    if relative_name.startswith("stem_branches"):
        stage = "stem"
    elif relative_name.startswith("transformer"):
        stage = "transformer"
    elif relative_name.startswith("lstm"):
        stage = "lstm"
    else:
        stage = relative_name.split(".", 1)[0]
    return f"{branch_label}.{stage}" if branch_label is not None else stage


def _build_forward_hook(storage: dict[str, torch.Tensor], name: str):
    """构建保存层输出的临时 hook。"""
    def store_output(_module, _inputs, output) -> None:
        storage[name] = (output[0] if isinstance(output, tuple) else output).detach()

    return store_output


def _build_backward_hook(storage: dict[str, torch.Tensor], name: str):
    """构建保存层输出梯度的临时 hook。"""
    def store_gradient(_module, _grad_inputs, grad_outputs) -> None:
        storage[name] = grad_outputs[0]

    return store_gradient
