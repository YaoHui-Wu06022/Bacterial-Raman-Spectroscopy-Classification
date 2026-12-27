"""单模型的 epoch 训练循环与指标记录。"""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ramanv2.common.file_ops import append_json_line, publish_files, write_json, write_text_atomic
from ramanv2.core.input_spec import InputSpec
from ramanv2.data.labels import select_level_targets
from ramanv2.data.naming import parse_training_source
from ramanv2.data.runtime.input import InputPreprocessor
from ramanv2.experiments.run_manifest import ParentLabels
from ramanv2.modeling.classifier import DualViewRamanClassifier
from ramanv2.training.train_spec import ExecutionSpec, MixupSpec, TrainingSpec
from ramanv2.common.device import resolve_amp_dtype, resolve_device
from ramanv2.training.checkpoint import (
    TrainingState,
    restore_training_checkpoint,
    write_training_checkpoint,
)
from ramanv2.training.losses import (
    FocalLoss,
    SupConLoss,
    build_class_weights,
    compute_align_loss,
    compute_difficulty_weights,
    compute_linear_weight,
    compute_parent_logits,
)
from ramanv2.training.optimizer import build_optimizer, build_scheduler
from ramanv2.training.sampler import SourceBalancedBatchSampler
from ramanv2.training.split import TrainTask
from ramanv2.training.validation import evaluate_validation_loader, save_best_model_se_stats


@dataclass(frozen=True)
class TrainArtifacts:
    """由 workflow 创建并交给训练循环消费的单模型产物。"""

    model_path: Path
    se_stats_path: Path
    checkpoint_path: Path
    diagnostic_path: Path
    metrics_path: Path | None = None


@dataclass(frozen=True)
class TrainResult:
    """单个模型训练完成后的可追溯结果。"""

    model_path: Path
    se_stats_path: Path
    checkpoint_path: Path
    best_epoch: int
    best_score: float


def run_train_loop(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    train_task: TrainTask,
    train_spec: TrainingSpec,
    runtime_spec: ExecutionSpec,
    train_artifacts: TrainArtifacts,
    log_message: Callable[[str], None],
    *,
    input_spec: InputSpec,
    parent_labels: ParentLabels | None = None,
) -> TrainResult:
    """执行末层模型的完整 epoch 训练与验证。"""
    device = resolve_device(use_gpu_enable=runtime_spec.use_gpu_enable)
    model = model.to(device)
    preprocessor = InputPreprocessor(input_spec, device)
    optimizer = build_optimizer(model, train_spec.optimizer)
    scheduler = build_scheduler(optimizer, train_spec.optimizer)
    criterion, train_state = _build_training_loss(train_task, train_spec, device)
    parent_loss_weight = train_spec.loss.parent_loss_weight if parent_labels is not None else 0.0
    parent_loss = None
    if parent_labels is not None and parent_loss_weight > 0:
        parent_ids = torch.arange(len(parent_labels.class_names), device=device)
        child_to_parent = torch.tensor(parent_labels.child_to_parent, device=device)
        parent_loss = (parent_ids[:, None] == child_to_parent, FocalLoss(train_spec.loss.focal_gamma))
    if parent_labels is None and train_spec.loss.parent_loss_weight > 0:
        log_message("[ParentLoss] 单层数据集缺少上层标签，parent_loss_weight 生效值为 0")
    elif parent_labels is not None:
        log_message(f"[ParentLoss] parent_loss_weight={parent_loss_weight:g}")
    amp_dtype = resolve_amp_dtype(device, runtime_spec.amp_enable)
    scaler = torch.amp.GradScaler("cuda", enabled=True) if amp_dtype == torch.float16 else None
    if amp_dtype is not None:
        scaler_note = "GradScaler" if scaler is not None else "no GradScaler"
        log_message(f"[AMP] dtype={str(amp_dtype).split('.')[-1]} ({scaler_note})")
    start_epoch = _restore_train_state(
        model,
        optimizer,
        scheduler,
        scaler,
        runtime_spec,
        device,
        train_artifacts,
        train_state,
        log_message,
    )
    compiled_forward = _resolve_compiled_train_forward(
        model,
        device,
        runtime_spec.compile_enable,
        log_message,
    )
    if runtime_spec.resume_enable and train_artifacts.metrics_path is not None:
        _trim_training_metrics(train_artifacts.metrics_path, start_epoch)
    diagnostic_written_enable = False
    for epoch in range(start_epoch, train_spec.epochs + 1):
        if isinstance(train_loader.batch_sampler, SourceBalancedBatchSampler):
            train_loader.batch_sampler.set_epoch(epoch)
        model.train()
        _update_ema_class_weights(criterion, train_state, train_spec, epoch)
        align_weight, supcon_weight = _compute_auxiliary_weights(train_spec, epoch)
        epoch_result, diagnostic_written_enable = _run_train_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            criterion,
            train_state,
            train_task,
            train_spec,
            amp_dtype,
            compiled_forward,
            preprocessor,
            epoch,
            align_weight,
            supcon_weight,
            parent_loss,
            parent_loss_weight,
            train_artifacts.diagnostic_path,
            diagnostic_written_enable,
        )
        _raise_if_model_parameters_are_nonfinite(model, epoch)
        val_loss, val_accuracy, val_metrics = evaluate_validation_loader(
            model,
            val_loader,
            preprocessor,
            train_task.level_index,
            amp_enable=amp_dtype is not None,
            amp_dtype=amp_dtype,
        )
        learning_rate = max(group["lr"] for group in optimizer.param_groups)
        scheduler.step()
        score = (
            train_spec.loss.early_stop_f1_weight
            * val_metrics["macro_f1"]
            + train_spec.loss.early_stop_accuracy_weight
            * val_accuracy
        )
        _log_epoch_result(
            log_message,
            epoch,
            epoch_result,
            val_loss,
            val_accuracy,
            val_metrics,
            learning_rate,
            train_spec,
            score,
        )
        if train_artifacts.metrics_path is not None:
            write_training_metrics(
                train_artifacts.metrics_path,
                epoch,
                epoch_result,
                val_loss,
                val_accuracy,
                val_metrics,
                learning_rate,
                score,
            )
        improved_enable = score > train_state.best_score
        if improved_enable:
            train_state.best_score = score
            train_state.best_epoch = epoch
            train_state.patience_counter = 0
        else:
            train_state.patience_counter += 1
        checkpoint_due = epoch == 1 or epoch % runtime_spec.checkpoint_interval == 0
        if improved_enable or checkpoint_due:
            _save_epoch_artifacts(
                train_artifacts, train_state, epoch, model, optimizer, scheduler, scaler,
                improved_enable=improved_enable, checkpoint_due=checkpoint_due,
            )
        if improved_enable:
            log_message("  --> Best model updated! (EarlyStop score improved)")
        # 验证集已全部预测正确，无需继续消耗后续训练轮次。
        if val_accuracy >= 1.0:
            log_message("EarlyStopping Triggered by 100% validation accuracy!")
            break
        log_message(f"[{train_task.level_name}] ------------------------------------------------")
        if train_state.patience_counter >= train_spec.patience:
            log_message("EarlyStopping Triggered by weighted score!")
            break
    save_best_model_se_stats(
        model, val_loader, preprocessor, train_task.level_index,
        train_artifacts.model_path, train_artifacts.se_stats_path,
        amp_enable=amp_dtype is not None,
        amp_dtype=amp_dtype,
    )
    log_message(f"=== Best model epoch: {train_state.best_epoch} ===")
    return TrainResult(
        train_artifacts.model_path,
        train_artifacts.se_stats_path,
        train_artifacts.checkpoint_path,
        train_state.best_epoch,
        train_state.best_score,
    )


def _build_training_loss(
    train_task: TrainTask,
    train_spec: TrainingSpec,
    device: torch.device,
) -> tuple[FocalLoss, TrainingState]:
    """根据当前层标签建立 Focal 类别权重与 EMA 状态。"""
    weights = torch.tensor(
        build_class_weights(train_task.weight_labels, train_task.num_classes),
        dtype=torch.float32,
        device=device,
    )
    criterion = FocalLoss(train_spec.loss.focal_gamma, weights, -1)
    train_state = TrainingState(
        ema_class_ce=torch.ones(train_task.num_classes, device=device),
        class_weights=weights,
    )
    return criterion, train_state


def _restore_train_state(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler | None,
    runtime_spec: ExecutionSpec,
    device: torch.device,
    train_artifacts: TrainArtifacts,
    train_state: TrainingState,
    log_message: Callable[[str], None],
) -> int:
    """根据 checkpoint 恢复训练状态，并返回下一轮 epoch。"""
    if not runtime_spec.resume_enable:
        return 1
    if not train_artifacts.checkpoint_path.is_file():
        raise FileNotFoundError(f"恢复训练缺少 checkpoint：{train_artifacts.checkpoint_path}")
    (
        start_epoch,
        train_state.best_score,
        train_state.best_epoch,
        train_state.patience_counter,
        ema_class_ce,
    ) = restore_training_checkpoint(
        train_artifacts.checkpoint_path,
        model,
        optimizer,
        scheduler,
        device,
        log_message,
        scaler,
        best_model_path=train_artifacts.model_path,
    )
    if ema_class_ce is not None:
        train_state.ema_class_ce = ema_class_ce
    _raise_if_model_parameters_are_nonfinite(model, start_epoch - 1)
    return start_epoch


def _update_ema_class_weights(
    criterion: FocalLoss,
    train_state: TrainingState,
    train_spec: TrainingSpec,
    epoch: int,
) -> None:
    """在指定 epoch 后按 EMA 分类难度更新 Focal 类别权重。"""
    spec = train_spec.loss
    if not spec.ema_enable or epoch < spec.ema_start_epoch:
        return
    if not torch.isfinite(train_state.ema_class_ce).all().item():
        train_state.ema_class_ce = torch.ones_like(train_state.ema_class_ce)
    criterion.weight = compute_difficulty_weights(
        train_state.class_weights,
        train_state.ema_class_ce,
        spec.ema_difficulty_weight,
    )


def _compute_auxiliary_weights(train_spec: TrainingSpec, epoch: int) -> tuple[float, float]:
    """计算 Align 与 SupCon 启用后在当前 epoch 实际参与的权重。"""
    spec = train_spec.loss
    align_weight = (
        compute_linear_weight(
            epoch,
            spec.align_start_epoch,
            spec.align_end_epoch,
            0.0,
            spec.align_weight,
        )
        if spec.align_enable
        else 0.0
    )
    supcon_weight = (
        compute_linear_weight(
            epoch,
            spec.supcon_start_epoch,
            spec.supcon_end_epoch,
            0.0,
            spec.supcon_weight,
        )
        if spec.supcon_enable
        else 0.0
    )
    epochs = train_spec.epochs
    decay_start = int(spec.auxiliary_decay_start_ratio * epochs)
    if epoch <= decay_start:
        return align_weight, supcon_weight
    decay = max(1.0 - (epoch - decay_start) / max(1, epochs - decay_start), 0.2)
    return align_weight * decay, supcon_weight * decay


def _select_mixup_partners(
    group: torch.Tensor,
    positions: torch.Tensor,
    sample_paths: Sequence[str],
) -> torch.Tensor:
    """优先从同类别不同采集来源中抽取 Mixup 配对；无跨来源候选时回退同类别其他样本。"""
    group_indices = group.tolist()
    sources = [parse_training_source(sample_paths[index])[0] for index in group_indices]
    partner_indices: list[int] = []
    for position in positions.tolist():
        current_source = sources[position]
        cross_candidates = [
            group_indices[offset]
            for offset, source in enumerate(sources)
            if source != current_source
        ]
        candidates = cross_candidates or [
            group_indices[offset]
            for offset in range(len(group_indices))
            if offset != position
        ]
        pick = int(torch.randint(0, len(candidates), (1,), device=group.device).item())
        partner_indices.append(candidates[pick])
    return torch.tensor(partner_indices, dtype=group.dtype, device=group.device)


def _build_supcon_source_ids(
    sample_paths: Sequence[str], mixup_indices: torch.Tensor | None,
) -> torch.Tensor | None:
    """批内编码真实来源，未知和跨来源混合样本均记为 -1。"""
    sources: dict[str, int] = {}
    ids = []
    for path in sample_paths:
        source, _ = parse_training_source(path, fallback_to_parent_enable=False)
        ids.append(sources.setdefault(source, len(sources)) if source else -1)
    if len(sources) < 2:
        return None
    source_ids = torch.tensor(ids, dtype=torch.long)
    if mixup_indices is not None:
        selected, partners = mixup_indices
        mixed = source_ids[selected] != source_ids[partners]
        source_ids[selected[mixed]] = -1
    return source_ids


def _apply_same_class_mixup(
    inputs: torch.Tensor,
    labels_cpu: torch.Tensor,
    train_task: TrainTask,
    mixup: MixupSpec,
    sample_paths: Sequence[str],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """返回混合后的输入和 CPU 配对索引，便于判定混合样本的来源。"""
    if (
        not mixup.enable
        or mixup.probability <= 0
        or mixup.alpha <= 0
        or inputs.size(0) < 2
    ):
        return inputs, None
    level_labels = select_level_targets(labels_cpu, train_task.level_index)
    if level_labels.ndim != 1:
        return inputs, None

    selected_groups = []
    partner_groups = []
    for class_id in level_labels[level_labels >= 0].unique():
        group = torch.nonzero(level_labels == class_id, as_tuple=False).flatten()
        if group.numel() < 2:
            continue
        positions = torch.nonzero(
            torch.rand(group.numel(), device=group.device) < mixup.probability, as_tuple=True,
        )[0]
        if positions.numel() == 0:
            continue
        selected_groups.append(group[positions])
        partner_groups.append(_select_mixup_partners(group, positions, sample_paths))
    if not selected_groups:
        return inputs, None

    indices = torch.stack((torch.cat(selected_groups), torch.cat(partner_groups)))
    selected, partners = indices.to(inputs.device, non_blocking=True)
    alpha = torch.tensor(mixup.alpha, device=labels_cpu.device)
    lam = torch.distributions.Beta(alpha, alpha).sample((selected.numel(),))
    lam = lam.to(inputs.device, non_blocking=True).view(-1, 1, 1)
    mixed = inputs.clone()
    mixed[selected] = lam * inputs[selected] + (1.0 - lam) * inputs[partners]
    return mixed, indices


def _resolve_compiled_train_forward(
    model: torch.nn.Module,
    device: torch.device,
    compile_enable: bool,
    log_message: Callable[[str], None],
) -> Callable[..., Any] | None:
    """按需为训练前向启用 torch.compile，保持原始模块与保存权重结构不变。"""
    if not compile_enable:
        return None
    if device.type != "cuda":
        log_message("[Compile] 当前为 CPU 训练，已自动跳过 torch.compile")
        return None
    if not hasattr(torch, "compile") or importlib.util.find_spec("triton") is None:
        log_message("[Compile] 当前环境缺少 Triton/torch.compile 支持，已自动跳过")
        return None
    target = model.forward_branches if isinstance(model, DualViewRamanClassifier) else model
    compiled = torch.compile(target, dynamic=None)
    log_message("[Compile] 已启用 torch.compile(dynamic=None)")
    return compiled


def _run_train_epoch(
    model: torch.nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    criterion: FocalLoss,
    train_state: TrainingState,
    train_task: TrainTask,
    train_spec: TrainingSpec,
    amp_dtype: torch.dtype | None,
    compiled_forward: Callable[..., Any] | None,
    preprocessor: InputPreprocessor,
    epoch: int,
    align_weight: float,
    supcon_weight: float,
    parent_loss: tuple[torch.Tensor, FocalLoss] | None,
    parent_loss_weight: float,
    diagnostic_path: Path,
    diagnostic_written_enable: bool,
) -> tuple[dict[str, float], bool]:
    """训练一个 epoch；数值异常由梯度检查兜底，指标在 epoch 末统一回传。"""
    device = preprocessor.device
    running_classification = torch.zeros((), device=device)
    running_align = torch.zeros((), device=device)
    running_supcon = torch.zeros((), device=device)
    running_parent = torch.zeros((), device=device)
    correct_count = torch.zeros((), dtype=torch.long, device=device)
    sample_count = 0
    skipped_batches = 0
    supcon_criterion = SupConLoss(train_spec.loss.supcon_tau, train_spec.loss.supcon_cross_source_weight).to(device)
    loader_iter = tqdm(train_loader, desc=f"Epoch {epoch}/{train_spec.epochs}")
    processed_batches = 0
    for batch_index, (intensities, labels_cpu, sample_paths) in enumerate(loader_iter):
        inputs = preprocessor.preprocess_batch(intensities)
        inputs, mixup_indices = _apply_same_class_mixup(
            inputs, labels_cpu, train_task, train_spec.mixup, sample_paths=sample_paths
        )
        source_ids = None
        if supcon_weight > 0 and supcon_criterion.cross_source_weight > 1:
            source_ids = _build_supcon_source_ids(sample_paths, mixup_indices)
            if source_ids is not None:
                source_ids = source_ids.to(device, non_blocking=True)
        level_targets_cpu = select_level_targets(labels_cpu, train_task.level_index)
        valid_count = int((level_targets_cpu >= 0).sum().item())
        all_valid_enable = valid_count == level_targets_cpu.numel()
        parent_all_valid_enable = (
            bool((select_level_targets(labels_cpu, train_task.level_index - 1) >= 0).all().item())
            if parent_loss is not None and all_valid_enable
            else False
        )
        labels = labels_cpu.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss_values, diagnostic_tensors = _forward_and_compute_losses(
            model,
            inputs,
            labels,
            criterion,
            supcon_criterion,
            train_task,
            align_weight,
            supcon_weight,
            parent_loss,
            parent_loss_weight,
            device_type=device.type,
            source_ids=source_ids,
            amp_dtype=amp_dtype,
            compiled_forward=compiled_forward,
            valid_count=valid_count,
            all_valid_enable=all_valid_enable,
            parent_all_valid_enable=parent_all_valid_enable,
        )
        # 输入、前向和损失不再逐 batch 做 isfinite 同步；非有限梯度由
        # ``clip_grad_norm_(error_if_nonfinite=True)`` 拦截并写入诊断。
        if not _apply_gradient_step(
            loss_values["total"],
            model,
            optimizer,
            scaler,
            train_spec.optimizer.grad_clip_norm,
        ):
            skipped_batches += 1
            diagnostic_written_enable = write_nonfinite_diagnostic(
                diagnostic_written_enable,
                diagnostic_path,
                "gradient",
                epoch,
                batch_index,
                inputs,
                labels,
                sample_paths,
                tensors=diagnostic_tensors,
                losses=loss_values,
            )
            continue
        _update_ema_class_loss(train_state, loss_values, train_spec)
        running_classification += loss_values["classification"].detach()
        running_align += loss_values["align"].detach()
        running_supcon += loss_values["supcon"].detach()
        running_parent += loss_values["parent"].detach()
        if valid_count > 0:
            correct_count += (loss_values["logits"].argmax(1) == loss_values["targets"]).sum()
            sample_count += valid_count
        processed_batches += 1
        if processed_batches % 20 == 0:
            loader_iter.set_postfix(
                cls=f"{float(running_classification) / processed_batches:.4f}",
                acc=f"{100 * float(correct_count) / max(float(sample_count), 1.0):.2f}%",
            )

    effective_batches = max(processed_batches, 1)
    mean_parent_loss = float(running_parent) / effective_batches
    return {
        "classification_loss": float(running_classification) / effective_batches,
        "align_loss": align_weight * float(running_align) / effective_batches,
        "supcon_loss": supcon_weight * float(running_supcon) / effective_batches,
        "parent_loss": mean_parent_loss,
        "weighted_parent_loss": parent_loss_weight * mean_parent_loss,
        "parent_loss_weight": parent_loss_weight,
        "accuracy": float(correct_count) / max(float(sample_count), 1.0),
        "skipped_batches": float(skipped_batches),
    }, diagnostic_written_enable


def _forward_and_compute_losses(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    criterion: FocalLoss,
    supcon_criterion: SupConLoss,
    train_task: TrainTask,
    align_weight: float,
    supcon_weight: float,
    parent_loss: tuple[torch.Tensor, FocalLoss] | None,
    parent_loss_weight: float,
    *,
    device_type: str,
    amp_dtype: torch.dtype | None,
    source_ids: torch.Tensor | None = None,
    compiled_forward: Callable[..., Any] | None = None,
    valid_count: int | None = None,
    all_valid_enable: bool = False,
    parent_all_valid_enable: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """执行单塔或双塔前向并计算批次损失，同时返回用于异常诊断的关键张量。"""
    amp_enable = amp_dtype is not None
    if isinstance(model, DualViewRamanClassifier):
        forward_branches = model.forward_branches if compiled_forward is None else compiled_forward
        with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=amp_enable):
            (logits_int, emb_int), (logits_d1, emb_d1) = forward_branches(inputs)
        loss_int = _compute_batch_losses(
            logits_int.float(),
            emb_int.float(),
            labels,
            criterion,
            supcon_criterion,
            train_task,
            align_weight,
            supcon_weight,
            parent_loss,
            parent_loss_weight,
            source_ids=source_ids,
            valid_count=valid_count,
            all_valid_enable=all_valid_enable,
            parent_all_valid_enable=parent_all_valid_enable,
        )
        loss_d1 = _compute_batch_losses(
            logits_d1.float(),
            emb_d1.float(),
            labels,
            criterion,
            supcon_criterion,
            train_task,
            align_weight,
            supcon_weight,
            parent_loss,
            parent_loss_weight,
            valid_count=valid_count,
            all_valid_enable=all_valid_enable,
            parent_all_valid_enable=parent_all_valid_enable,
        )
        fused_logits = model.fuse_logits(logits_int.float(), logits_d1.float()).detach()
        valid_mask = loss_int["valid_mask"]
        if all_valid_enable:
            fused_valid_logits = fused_logits
        elif valid_count is not None:
            fused_valid_logits = fused_logits[valid_mask] if valid_count > 0 else fused_logits[:0]
        else:
            fused_valid_logits = fused_logits[valid_mask] if valid_mask.any() else fused_logits[:0]
        loss_values = {
            key: 0.5 * (loss_int[key] + loss_d1[key])
            for key in ("classification", "align", "supcon", "parent", "total")
        }
        loss_values["valid_mask"] = valid_mask
        loss_values["logits"] = fused_valid_logits
        loss_values["targets"] = loss_int["targets"]
        tensors = {
            "intensity_logits": logits_int,
            "intensity_embedding": emb_int,
            "derivative_logits": logits_d1,
            "derivative_embedding": emb_d1,
        }
        return loss_values, tensors

    forward_model = model if compiled_forward is None else compiled_forward
    with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=amp_enable):
        logits, embeddings = forward_model(inputs, return_embedding_enable=True)
    loss_values = _compute_batch_losses(
        logits.float(),
        embeddings.float(),
        labels,
        criterion,
        supcon_criterion,
        train_task,
        align_weight,
        supcon_weight,
        parent_loss,
        parent_loss_weight,
        source_ids=source_ids,
        valid_count=valid_count,
        all_valid_enable=all_valid_enable,
        parent_all_valid_enable=parent_all_valid_enable,
    )
    return loss_values, {"logits": logits, "embedding": embeddings}


def _compute_batch_losses(
    logits: torch.Tensor,
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    criterion: FocalLoss,
    supcon_criterion: SupConLoss,
    train_task: TrainTask,
    align_weight: float,
    supcon_weight: float,
    parent_loss: tuple[torch.Tensor, FocalLoss] | None,
    parent_loss_weight: float,
    *,
    source_ids: torch.Tensor | None = None,
    valid_count: int | None = None,
    all_valid_enable: bool = False,
    parent_all_valid_enable: bool = False,
) -> dict[str, torch.Tensor]:
    """计算末层分类损失和启用的辅助项；整批有效时跳过设备端掩码同步。"""
    level_targets = select_level_targets(labels, train_task.level_index)
    valid_mask = None if all_valid_enable else level_targets >= 0
    if all_valid_enable:
        effective_valid_count = level_targets.numel()
        has_valid_enable = effective_valid_count > 0
        valid_logits = logits
        valid_targets = level_targets
    elif valid_count is not None:
        effective_valid_count = valid_count
        has_valid_enable = effective_valid_count > 0
        valid_logits = logits[valid_mask] if has_valid_enable else logits[:0]
        valid_targets = level_targets[valid_mask] if has_valid_enable else level_targets[:0]
    else:
        has_valid_enable = bool(valid_mask.any().item())
        effective_valid_count = int(valid_mask.sum().item()) if has_valid_enable else 0
        valid_logits = logits[valid_mask] if has_valid_enable else logits[:0]
        valid_targets = level_targets[valid_mask] if has_valid_enable else level_targets[:0]

    if has_valid_enable:
        classification_loss = criterion(
            valid_logits, valid_targets, all_valid_enable=all_valid_enable,
        ).mean()
    else:
        classification_loss = _zero_loss(embeddings)
    align_loss = (
        compute_align_loss(embeddings, level_targets, train_task.num_classes)
        if align_weight > 0
        else _zero_loss(embeddings)
    )
    if supcon_weight > 0 and effective_valid_count > 1:
        supcon_embeddings = embeddings if all_valid_enable else embeddings[valid_mask]
        if source_ids is not None and not all_valid_enable:
            source_ids = source_ids[valid_mask]
        supcon_loss = supcon_criterion(supcon_embeddings, valid_targets, source_ids)
    else:
        supcon_loss = _zero_loss(embeddings)
    total_loss = classification_loss + align_weight * align_loss + supcon_weight * supcon_loss
    parent_classification_loss = _zero_loss(logits)
    if parent_loss is not None and has_valid_enable:
        parent_child_mask, parent_criterion = parent_loss
        parent_targets = select_level_targets(labels, train_task.level_index - 1)
        if not all_valid_enable:
            parent_targets = parent_targets[valid_mask]
        parent_logits = compute_parent_logits(valid_logits, parent_child_mask)
        parent_classification_loss = parent_criterion(
            parent_logits, parent_targets, all_valid_enable=parent_all_valid_enable,
        ).mean()
        total_loss = total_loss + parent_loss_weight * parent_classification_loss
    return {
        "classification": classification_loss,
        "align": align_loss,
        "supcon": supcon_loss,
        "parent": parent_classification_loss,
        "total": total_loss,
        "valid_mask": valid_mask,
        "logits": valid_logits,
        "targets": valid_targets,
    }


def _apply_gradient_step(
    total_loss: torch.Tensor,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    grad_clip_norm: float,
) -> bool:
    """反向传播、梯度裁剪和优化器更新；异常梯度返回 ``False``。"""
    if scaler is None:
        total_loss.backward()
    else:
        scaler.scale(total_loss).backward()
        scaler.unscale_(optimizer)
    # 关闭裁剪时仍以 inf 阈值调用，借 error_if_nonfinite 拦截 NaN/Inf 梯度。
    max_norm = grad_clip_norm if grad_clip_norm > 0 else float("inf")
    try:
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=max_norm,
            error_if_nonfinite=True,
        )
    except RuntimeError:
        if scaler is not None:
            scaler.update()
        optimizer.zero_grad(set_to_none=True)
        return False
    if scaler is None:
        optimizer.step()
    else:
        scaler.step(optimizer)
        scaler.update()
    return True


def _update_ema_class_loss(
    train_state: TrainingState,
    loss_values: dict[str, torch.Tensor],
    train_spec: TrainingSpec,
) -> None:
    """用未加权交叉熵更新各类别的 EMA 难度；按类别一次性向量化合并。"""
    if not train_spec.loss.ema_enable or loss_values["targets"].numel() == 0:
        return
    with torch.no_grad():
        losses = torch.nn.functional.cross_entropy(
            loss_values["logits"],
            loss_values["targets"],
            reduction="none",
        )
        targets = loss_values["targets"]
        finite_mask = torch.isfinite(losses)
        safe_losses = torch.where(finite_mask, losses, torch.zeros_like(losses))
        counts = torch.zeros_like(train_state.ema_class_ce)
        sums = torch.zeros_like(train_state.ema_class_ce)
        counts.scatter_add_(0, targets, finite_mask.to(counts.dtype))
        sums.scatter_add_(0, targets, safe_losses.to(sums.dtype))
        present_mask = counts > 0
        current_mean = sums / counts.clamp_min(1.0)
        ema = train_state.ema_class_ce
        updated_ema = (
            train_spec.loss.ema_alpha * ema
            + (1.0 - train_spec.loss.ema_alpha) * current_mean
        )
        train_state.ema_class_ce = torch.where(present_mask, updated_ema, ema)


def _save_epoch_artifacts(
    train_artifacts: TrainArtifacts,
    train_state: TrainingState,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler | None,
    *,
    improved_enable: bool,
    checkpoint_due: bool,
) -> None:
    """分开保存最佳权重和周期恢复点，同轮产物一并发布。"""
    with TemporaryDirectory(dir=train_artifacts.checkpoint_path.parent) as temporary:
        staged = Path(temporary)
        files = {}
        if improved_enable:
            weights = staged / train_artifacts.model_path.name
            torch.save(model.state_dict(), weights)
            files[train_artifacts.model_path] = weights
        if checkpoint_due:
            # 最佳模型早于恢复点时保留独立副本，续训可回到一致的最佳权重和指标。
            best_model_state = None
            if not improved_enable and train_artifacts.model_path.is_file():
                best_model_state = torch.load(train_artifacts.model_path, map_location="cpu", weights_only=True)
            checkpoint = staged / train_artifacts.checkpoint_path.name
            write_training_checkpoint(
                checkpoint, epoch, model, optimizer, scheduler, train_state.best_score,
                train_state.best_epoch, train_state.patience_counter, train_state.ema_class_ce, scaler,
                best_model_state=best_model_state,
            )
            files[train_artifacts.checkpoint_path] = checkpoint
        publish_files(files)


def _trim_training_metrics(path: Path, start_epoch: int) -> None:
    """恢复周期 checkpoint 时，移除比它更新的旧指标行。"""
    if not path.is_file():
        return
    contents = path.read_text(encoding="utf-8")
    lines = contents.splitlines()
    kept = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            epoch = json.loads(line)["epoch"]
        except json.JSONDecodeError:
            # 进程中断可能只写出最后一行的一部分。
            if index == len(lines) - 1 and not contents.endswith("\n"):
                break
            raise
        if epoch < start_epoch:
            kept.append(line)
    if len(kept) != len(lines):
        write_text_atomic(path, "".join(line + "\n" for line in kept))


def _log_epoch_result(
    log_message: Callable[[str], None],
    epoch: int,
    epoch_result: dict[str, float],
    val_loss: float,
    val_accuracy: float,
    val_metrics: dict[str, float],
    learning_rate: float,
    train_spec: TrainingSpec,
    score: float,
) -> None:
    """写入当前 epoch 的损失、指标、学习率和早停评分摘要。"""
    log_message(
        f"[Epoch {epoch}] "
        f"TrainLoss(cls)={epoch_result['classification_loss']:.4f}, "
        f"AlignLossW={epoch_result['align_loss']:.4f}, "
        f"SupConLossW={epoch_result['supcon_loss']:.4f}, "
        f"ParentLoss={epoch_result['parent_loss']:.4f}, "
        f"ParentLossW={epoch_result['weighted_parent_loss']:.4f}, "
        f"ValLoss={val_loss:.4f}\n"
        f"TrainAcc={epoch_result['accuracy'] * 100:.2f}%, "
        f"ValAcc={val_accuracy * 100:.2f}%, "
        f"ValMacroF1={val_metrics['macro_f1'] * 100:.2f}%, "
        f"ValMacroRecall={val_metrics['macro_recall'] * 100:.2f}%, "
        f"LR={learning_rate:.2e}, "
    )
    log_message(
        f"EarlyStop score = {score:.4f} "
        f"(w_f1={train_spec.loss.early_stop_f1_weight}, "
        f"w_acc={train_spec.loss.early_stop_accuracy_weight}), "
        f"Skipped={int(epoch_result['skipped_batches'])}"
    )


def write_training_metrics(
    path: Path,
    epoch: int,
    epoch_result: dict[str, float],
    val_loss: float,
    val_accuracy: float,
    val_metrics: dict[str, float],
    learning_rate: float,
    score: float,
) -> None:
    """追加单个 epoch 的机器可读指标，供界面实时绘制曲线。"""
    values = {
        "epoch": epoch,
        "train_classification_loss": epoch_result["classification_loss"],
        "train_alignment_loss": epoch_result["align_loss"],
        "train_supcon_loss": epoch_result["supcon_loss"],
        "train_parent_loss": epoch_result["parent_loss"],
        "train_weighted_parent_loss": epoch_result["weighted_parent_loss"],
        "parent_loss_weight": epoch_result["parent_loss_weight"],
        "train_accuracy": epoch_result["accuracy"],
        "validation_loss": val_loss,
        "validation_accuracy": val_accuracy,
        "validation_macro_f1": val_metrics["macro_f1"],
        "validation_macro_recall": val_metrics["macro_recall"],
        "learning_rate": learning_rate,
        "early_stop_score": score,
        "skipped_batches": epoch_result["skipped_batches"],
    }
    append_json_line(path, values)


def _raise_if_model_parameters_are_nonfinite(model: torch.nn.Module, epoch: int) -> None:
    """在恢复后和每个 epoch 后检查模型参数是否均为有限值。"""
    finite_mask: torch.Tensor | None = None
    for parameter in model.parameters():
        check = torch.isfinite(parameter).all()
        finite_mask = check if finite_mask is None else finite_mask & check
    if finite_mask is not None and not bool(finite_mask.item()):
        raise FloatingPointError(f"model parameters are non-finite after epoch={epoch}")


def _zero_loss(values: torch.Tensor) -> torch.Tensor:
    """创建与当前计算图设备一致的零损失张量。"""
    return torch.zeros((), device=values.device, dtype=values.dtype)


def write_nonfinite_diagnostic(
    diagnostic_written_enable: bool,
    diagnostic_path: Path,
    stage: str,
    epoch: int,
    batch_index: int,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    sample_paths: Sequence[str],
    tensors: dict[str, torch.Tensor] | None = None,
    losses: Mapping[str, torch.Tensor | None] | None = None,
) -> bool:
    """写入首个数值异常 batch 的缩进 JSON 摘要。"""
    if diagnostic_written_enable:
        return True
    record: dict[str, Any] = {
        "stage": stage,
        "epoch": epoch,
        "batch": batch_index,
        "sample_paths": [str(path) for path in sample_paths],
        "labels": labels.detach().cpu().tolist(),
        "input": _summarize_tensor(inputs),
    }
    if tensors:
        record["tensors"] = {
            name: _summarize_tensor(values)
            for name, values in tensors.items()
        }
    if losses:
        record["losses"] = {
            name: _loss_value(values)
            for name, values in losses.items()
            if values is not None and values.ndim == 0
        }
    write_json(diagnostic_path, record)
    return True


def _summarize_tensor(values: torch.Tensor) -> dict[str, Any]:
    """提取张量形状、有限元素数量和有限绝对值最大值。"""
    data = values.detach()
    finite_mask = torch.isfinite(data)
    summary: dict[str, Any] = {
        "shape": list(data.shape),
        "finite_count": int(finite_mask.sum()),
        "total_count": int(data.numel()),
    }
    if finite_mask.any():
        summary["finite_abs_max"] = float(data[finite_mask].abs().max().cpu())
    return summary


def _loss_value(values: torch.Tensor) -> float:
    """将标量损失转换为可写入 JSON 的浮点数。"""
    return float(values.detach().cpu())
