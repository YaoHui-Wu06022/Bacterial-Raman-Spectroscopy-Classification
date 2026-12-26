"""输入通道和类别波段的 Integrated Gradients 归因。"""

from __future__ import annotations

from contextlib import nullcontext
import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.utils.fusion import fuse_conv_bn_eval

from ramanv2.common.device import resolve_amp_dtype
from ramanv2.data.runtime.input import InputPreprocessor
from ramanv2.modeling.classifier import DualViewRamanClassifier


@dataclass(frozen=True)
class IntegratedGradientsResult:
    """一个模型任务的输入归因及类别平均谱统计。"""

    channel_importance: np.ndarray
    band_importance: np.ndarray
    sample_counts: np.ndarray
    mean_spectra: np.ndarray
    mean_counts: np.ndarray
    sample_count: int
    batch_size: int
    amp_dtype: torch.dtype | None
    ig_steps: int = 8


def collect_task_inputs(
    context,
    task,
    split_name: str,
    device: torch.device,
    sample_indices: np.ndarray | None = None,
    *,
    batch_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """将任务范围内 train 或 val 的原始谱按批转换为模型输入张量。"""
    indices = task.train_indices if split_name == "train" else task.validation_indices
    if sample_indices is not None:
        indices = np.asarray(sample_indices, dtype=np.int64)
    level_index = context.dataset_index.head_name_to_idx[task.level_name]
    local_ids = {class_id: index for index, class_id in enumerate(task.class_ids)}
    selected_indices: list[int] = []
    labels: list[int] = []
    for sample_index in indices:
        class_id = int(context.dataset_index.level_labels[sample_index, level_index])
        local_id = local_ids.get(class_id)
        if local_id is None:
            continue
        selected_indices.append(int(sample_index))
        labels.append(local_id)
    if not selected_indices:
        raise RuntimeError("分析范围没有有效样本")
    preprocessor = InputPreprocessor(context.input_spec, device)
    step = max(int(batch_size), 1)
    batches: list[torch.Tensor] = []
    for start in range(0, len(selected_indices), step):
        chunk = selected_indices[start : start + step]
        raw_batch = np.stack(
            [context.dataset_index.get_raw_intensity(index) for index in chunk],
            axis=0,
        )
        batches.append(preprocessor.preprocess_batch(torch.from_numpy(raw_batch)))
    return torch.cat(batches, dim=0), torch.tensor(labels, dtype=torch.long, device=device)


def select_balanced_task_sample_indices(
    context,
    task,
    split_name: str,
    total_limit: int,
    max_per_class: int,
    seed: int,
) -> np.ndarray:
    """在预处理前按类别均衡随机抽取样本索引；固定 seed 保证可复现。"""
    if total_limit < 1:
        raise ValueError("归因样本总数上限必须至少为 1")
    if max_per_class < 1:
        raise ValueError("每类归因样本上限必须至少为 1")
    source_indices = (
        task.train_indices if split_name == "train" else task.validation_indices
    )
    level_index = context.dataset_index.head_name_to_idx[task.level_name]
    local_ids = {class_id: index for index, class_id in enumerate(task.class_ids)}
    local_labels = np.asarray(
        [
            local_ids.get(int(context.dataset_index.level_labels[index, level_index]), -1)
            for index in source_indices
        ],
        dtype=np.int64,
    )
    valid_positions = np.flatnonzero(local_labels >= 0)
    valid_labels = local_labels[valid_positions]
    class_ids = np.unique(valid_labels)
    if class_ids.size == 0:
        raise RuntimeError("分析范围没有有效样本")
    rng = np.random.default_rng(seed)
    if class_ids.size > total_limit:
        class_ids = rng.choice(class_ids, size=total_limit, replace=False)
    quota = min(max_per_class, total_limit // class_ids.size)
    selected_positions = []
    for class_id in class_ids:
        positions = valid_positions[np.flatnonzero(valid_labels == class_id)]
        selected_positions.append(
            rng.choice(positions, size=min(quota, positions.size), replace=False)
        )
    return np.asarray(
        source_indices[rng.permutation(np.concatenate(selected_positions))],
        dtype=np.int64,
    )


def _resolve_ig_batch_sizes(
    model: torch.nn.Module,
    batch_size: int,
    signal_length: int,
    ig_steps: int,
    device_type: str,
    *,
    amp_dtype: torch.dtype | None = None,
) -> tuple[int, int]:
    """按设备、精度与模型形态分配单次前反向打包预算，避免过多小批次启动。"""
    if batch_size < 1:
        raise ValueError("IG 批大小必须至少为 1")
    if device_type != "cuda":
        point_budget = 128
    elif isinstance(model, DualViewRamanClassifier):
        point_budget = 512 if amp_dtype is not None else 256
    else:
        point_budget = 1024 if amp_dtype is not None else 512
    batch_size = min(batch_size, point_budget)
    has_transformer = any(isinstance(module, torch.nn.TransformerEncoderLayer) for module in model.modules())
    has_cnn = any(isinstance(module, torch.nn.Conv1d) and module.kernel_size[0] > 1 for module in model.modules())
    if has_transformer and not has_cnn and signal_length > 512:
        return batch_size, 1
    return batch_size, min(ig_steps, point_budget // batch_size)


def _resolve_ig_amp_dtype(device: torch.device, amp_enable: bool) -> torch.dtype | None:
    """IG 输入梯度不做动态缩放，仅对原生 BF16 开启混合精度，避免 FP16 静默下溢。"""
    dtype = resolve_amp_dtype(device, amp_enable)
    return dtype if dtype == torch.bfloat16 else None


def _build_fused_eval_model(model: torch.nn.Module) -> torch.nn.Module:
    """若含 BatchNorm1d，则在副本上融合 eval 态 Conv1d+BN 以减少反向读写，不改原模型。"""
    if not any(isinstance(module, torch.nn.BatchNorm1d) for module in model.modules()):
        return model
    fused = copy.deepcopy(model).eval()
    for module in fused.modules():
        if not isinstance(module, torch.nn.Sequential):
            continue
        for index in range(len(module) - 1):
            if isinstance(module[index], torch.nn.Conv1d) and isinstance(module[index + 1], torch.nn.BatchNorm1d):
                module[index] = fuse_conv_bn_eval(module[index], module[index + 1])
                module[index + 1] = torch.nn.Identity()
    for parameter in fused.parameters():
        parameter.requires_grad_(False)
    return fused


def _compute_chunk_gradient(
    model: torch.nn.Module,
    baseline: torch.Tensor,
    delta: torch.Tensor,
    targets: torch.Tensor,
    chunk_alphas: torch.Tensor,
    chunk_weights: torch.Tensor,
    amp_dtype: torch.dtype | None,
) -> torch.Tensor:
    """计算单段积分节点的加权输入梯度。"""
    chunk_steps, current_batch = chunk_alphas.numel(), delta.size(0)
    points = (
        baseline.unsqueeze(0) + chunk_alphas.view(chunk_steps, 1, 1, 1) * delta.unsqueeze(0)
    ).reshape(chunk_steps * current_batch, delta.size(1), delta.size(2)).detach().requires_grad_(True)
    chunk_targets = targets.unsqueeze(0).expand(chunk_steps, current_batch).reshape(-1)
    with torch.autocast(
        device_type=delta.device.type,
        dtype=amp_dtype,
        enabled=amp_dtype is not None,
    ):
        logits = model(points)
    score = logits.float().gather(1, chunk_targets[:, None]).sum()
    grad = torch.autograd.grad(score, points, only_inputs=True)[0]
    grad = grad.view(chunk_steps, current_batch, delta.size(1), delta.size(2))
    return (grad * chunk_weights.view(chunk_steps, 1, 1, 1)).sum(dim=0)


def _compute_batch_gradients(
    model: torch.nn.Module,
    baseline: torch.Tensor,
    delta: torch.Tensor,
    targets: torch.Tensor,
    alphas: torch.Tensor,
    weights: torch.Tensor,
    step_chunk: int,
    amp_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, int]:
    """累计单个 batch 的完整加权梯度；CUDA OOM 时自动缩小步长或拆分微批重试。"""
    gradients = torch.zeros_like(delta)
    alpha_start = 0
    while alpha_start < alphas.numel():
        chunk_alphas = alphas[alpha_start : alpha_start + step_chunk]
        chunk_weights = weights[alpha_start : alpha_start + step_chunk]
        try:
            gradients += _compute_chunk_gradient(
                model, baseline, delta, targets, chunk_alphas, chunk_weights, amp_dtype,
            )
            alpha_start += chunk_alphas.numel()
        except RuntimeError as error:
            if not (isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error).lower()):
                raise
            if delta.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            if step_chunk > 1:
                step_chunk = max(1, step_chunk // 2)
                continue
            if delta.size(0) == 1:
                raise
            mid = delta.size(0) // 2
            left, step_chunk = _compute_batch_gradients(
                model, baseline, delta[:mid], targets[:mid], alphas, weights, 1, amp_dtype,
            )
            right, step_chunk = _compute_batch_gradients(
                model, baseline, delta[mid:], targets[mid:], alphas, weights, 1, amp_dtype,
            )
            return torch.cat((left, right), dim=0), step_chunk
    return gradients, step_chunk


def compute_integrated_gradients(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    ig_steps: int,
    max_per_class: int,
    class_count: int,
    *,
    amp_enable: bool = False,
) -> IntegratedGradientsResult:
    """使用 Gauss-Legendre 求积计算输入通道、每类波段重要性与每类平均主通道光谱。"""
    if inputs.size(0) != labels.size(0):
        raise ValueError("归因输入和标签数量不一致")
    if ig_steps < 1:
        raise ValueError("ig_steps 必须至少为 1")
    if class_count < int(labels.max().item()) + 1:
        raise ValueError("归因类别数小于标签范围")
    model.eval()
    ig_model = _build_fused_eval_model(model)
    baseline = inputs.mean(dim=0, keepdim=True)
    channel_total = torch.zeros(inputs.size(1), device=inputs.device)
    band_total = np.zeros((class_count, inputs.size(2)), dtype=np.float64)
    sample_counts = np.zeros(class_count, dtype=np.int64)
    nodes, raw_weights = np.polynomial.legendre.leggauss(ig_steps)
    alphas = torch.tensor(0.5 * (nodes + 1.0), device=inputs.device, dtype=inputs.dtype)
    weights = torch.tensor(0.5 * raw_weights, device=inputs.device, dtype=inputs.dtype)
    has_rnn = any(isinstance(module, torch.nn.RNNBase) for module in ig_model.modules())
    grad_context = torch.backends.cudnn.flags(enabled=False) if has_rnn else nullcontext()
    amp_dtype = _resolve_ig_amp_dtype(inputs.device, amp_enable)
    batch_size, step_chunk = _resolve_ig_batch_sizes(
        ig_model, batch_size, inputs.size(2), ig_steps, inputs.device.type, amp_dtype=amp_dtype,
    )
    # 归因仅对输入求导，未克隆时临时冻结权重以跳过参数梯度计算。
    saved_requires_grad = (
        [parameter.requires_grad for parameter in ig_model.parameters()] if ig_model is model else []
    )
    if ig_model is model:
        for parameter in ig_model.parameters():
            parameter.requires_grad_(False)
    try:
        with grad_context:
            for start in range(0, len(inputs), batch_size):
                values = inputs[start : start + batch_size]
                targets = labels[start : start + batch_size]
                delta = values - baseline
                gradients, step_chunk = _compute_batch_gradients(
                    ig_model, baseline, delta, targets, alphas, weights, step_chunk, amp_dtype,
                )
                attribution = delta * gradients
                channel_total += attribution.abs().mean(dim=2).sum(dim=0)
                bands = attribution.abs().mean(dim=1).detach().cpu().numpy()
                if not np.isfinite(bands).all():
                    raise RuntimeError("IG 归因出现 NaN 或 Inf，请检查输入、模型权重或归因精度")
                for index, class_id in enumerate(targets.detach().cpu().tolist()):
                    if sample_counts[class_id] >= max_per_class:
                        continue
                    band_total[class_id] += bands[index]
                    sample_counts[class_id] += 1
    finally:
        for parameter, flag in zip(ig_model.parameters(), saved_requires_grad):
            parameter.requires_grad_(flag)
    channel = (channel_total / max(len(inputs), 1)).detach().cpu().numpy()
    channel_sum = channel.sum()
    if not np.isfinite(channel_sum):
        raise RuntimeError("IG 通道归因出现 NaN 或 Inf，请检查输入、模型权重或归因精度")
    channel /= channel_sum + 1e-8
    band = band_total / np.maximum(sample_counts[:, None], 1)
    mean_spectra, mean_counts = _compute_mean_spectra(inputs, labels, class_count, max_per_class)
    return IntegratedGradientsResult(
        channel_importance=channel,
        band_importance=band,
        sample_counts=sample_counts,
        mean_spectra=mean_spectra,
        mean_counts=mean_counts,
        sample_count=len(inputs),
        batch_size=batch_size,
        amp_dtype=amp_dtype,
        ig_steps=ig_steps,
    )


def _compute_mean_spectra(
    inputs: torch.Tensor,
    labels: torch.Tensor,
    class_count: int,
    max_per_class: int,
) -> tuple[np.ndarray, np.ndarray]:
    """按类别聚合模型主输入通道，用于波段图中的平均谱。"""
    mean_total = np.zeros((class_count, inputs.size(2)), dtype=np.float64)
    mean_counts = np.zeros(class_count, dtype=np.int64)
    spectra = inputs[:, 0].detach().cpu().numpy()
    for index, class_id in enumerate(labels.detach().cpu().tolist()):
        if mean_counts[class_id] >= max_per_class:
            continue
        mean_total[class_id] += spectra[index]
        mean_counts[class_id] += 1
    return mean_total / np.maximum(mean_counts[:, None], 1), mean_counts
