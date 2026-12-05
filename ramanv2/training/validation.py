"""训练期验证、指标汇总与 SE 统计编排。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader

from ramanv2.common.device import resolve_amp_dtype
from ramanv2.common.file_ops import publish_file
from ramanv2.common.metrics import compute_classification_metrics
from ramanv2.data.labels import select_level_targets
from ramanv2.data.runtime.input import InputPreprocessor
from ramanv2.training.se_stats import (
    accumulate_se_stats,
    build_se_stats_accumulator,
    finalize_se_stats,
    register_se_scale_hooks,
)


def evaluate_validation_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    preprocessor: InputPreprocessor,
    level_index: int,
    amp_enable: bool = False,
    *,
    amp_dtype: torch.dtype | None = None,
) -> tuple[float, float, dict[str, float]]:
    """在设备上累计损失和分类结果，整轮验证结束后统一回传。"""
    total_loss = torch.zeros((), device=preprocessor.device)
    targets = []
    predictions = []
    num_classes = 0
    resolved_amp_dtype = amp_dtype if amp_dtype is not None else resolve_amp_dtype(preprocessor.device, amp_enable)

    for logits, labels in _iter_validation_batches(
        model, loader, preprocessor, level_index, resolved_amp_dtype,
    ):
        num_classes = logits.size(1)
        labels_for_loss = labels.to(preprocessor.device, non_blocking=True).clamp_min(-1)
        total_loss += torch.nn.functional.cross_entropy(
            logits.float(), labels_for_loss, ignore_index=-1, reduction="sum",
        )
        predictions.append(logits.argmax(dim=1))
        targets.append(labels)

    targets_cpu = torch.cat(targets) if targets else torch.empty(0, dtype=torch.long)
    valid_mask = targets_cpu >= 0
    if not valid_mask.any():
        return 0.0, 0.0, {"accuracy": 0.0, "macro_f1": 0.0, "macro_recall": 0.0}

    metrics = compute_classification_metrics(
        targets_cpu[valid_mask].numpy(),
        torch.cat(predictions).cpu()[valid_mask].numpy(),
        range(num_classes),
    )
    return total_loss.item() / int(valid_mask.sum()), metrics["accuracy"], metrics


def save_best_model_se_stats(
    model: torch.nn.Module,
    loader: DataLoader,
    preprocessor: InputPreprocessor,
    level_index: int,
    model_path: Path,
    result_path: Path,
    *,
    amp_enable: bool,
    amp_dtype: torch.dtype | None = None,
) -> None:
    """训练结束后用最佳权重采集一次 SE 统计并原子发布。"""
    accumulators = build_se_stats_accumulator(model)
    if not accumulators:
        return
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    resolved_amp_dtype = amp_dtype if amp_dtype is not None else resolve_amp_dtype(preprocessor.device, amp_enable)
    batch_scales: dict[str, torch.Tensor] = {}
    hooks = register_se_scale_hooks(model, batch_scales)
    try:
        for _, labels in _iter_validation_batches(
            model, loader, preprocessor, level_index, resolved_amp_dtype,
        ):
            valid_mask = (labels >= 0).to(preprocessor.device, non_blocking=True)
            accumulate_se_stats(accumulators, batch_scales, valid_mask)
            batch_scales.clear()
    finally:
        for hook in hooks:
            hook.remove()
    se_stats = finalize_se_stats(accumulators)
    if se_stats:
        with TemporaryDirectory(dir=result_path.parent) as temporary:
            staged = Path(temporary) / result_path.name
            torch.save(se_stats, staged)
            publish_file(staged, result_path)


def _iter_validation_batches(
    model: torch.nn.Module,
    loader: DataLoader,
    preprocessor: InputPreprocessor,
    level_index: int,
    amp_dtype: torch.dtype | None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """共用验证前向，保留 CPU 标签供指标汇总和 SE 样本筛选。"""
    model.eval()
    with torch.no_grad():
        for intensities, labels, _ in loader:
            inputs = preprocessor.preprocess_batch(intensities)
            with torch.autocast(
                device_type=preprocessor.device.type,
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                logits = model(inputs)
            yield logits, select_level_targets(labels, level_index)
