"""单模型的 epoch 训练循环与指标记录。"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ramanv2.common.file_ops import append_json_line, publish_files, write_json, write_text_atomic
from ramanv2.data.labels import select_level_targets
from ramanv2.experiments.run_manifest import ParentLabels
from ramanv2.training.train_spec import ExecutionSpec, MixupSpec, TrainingSpec
from ramanv2.common.device import resolve_device
from ramanv2.training.checkpoint import (
    TrainingState,
    remove_training_checkpoint,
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
from ramanv2.training.validation import evaluate_validation_loader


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
    parent_labels: ParentLabels | None = None,
) -> TrainResult:
    """执行末层模型的完整 epoch 训练与验证。"""
    device = resolve_device(use_gpu_enable=runtime_spec.use_gpu_enable)
    model = model.to(device)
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
    amp_enable = runtime_spec.amp_enable and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=True) if amp_enable else None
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
    if runtime_spec.resume_enable and train_artifacts.metrics_path is not None:
        _trim_training_metrics(train_artifacts.metrics_path, start_epoch)
    if start_epoch > train_spec.epochs:
        remove_training_checkpoint(train_artifacts.checkpoint_path, log_message)
        return TrainResult(
            train_artifacts.model_path,
            train_artifacts.se_stats_path,
            train_artifacts.checkpoint_path,
            train_state.best_epoch,
            train_state.best_score,
        )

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
            runtime_spec,
            device,
            epoch,
            align_weight,
            supcon_weight,
            parent_loss,
            parent_loss_weight,
            train_artifacts.diagnostic_path,
            diagnostic_written_enable,
        )
        _raise_if_model_parameters_are_nonfinite(model, epoch)
        val_loss, val_accuracy, val_metrics, se_stats = evaluate_validation_loader(
            model,
            val_loader,
            device,
            train_task.level_index,
            amp_enable=amp_enable,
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
        if improved_enable or epoch % runtime_spec.checkpoint_interval == 0:
            _save_epoch_artifacts(
                train_artifacts, train_state, epoch, model, optimizer, scheduler, scaler,
                se_stats, improved_enable,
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
    remove_training_checkpoint(train_artifacts.checkpoint_path, log_message)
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


def _apply_same_class_mixup(
    inputs: torch.Tensor,
    labels: torch.Tensor,
    train_task: TrainTask,
    mixup: MixupSpec,
) -> torch.Tensor:
    """在当前 batch 内按当前层标签做同类别 mixup，标签保持不变。"""
    if (
        not mixup.enable
        or mixup.probability <= 0
        or mixup.alpha <= 0
        or inputs.size(0) < 2
    ):
        return inputs
    level_labels = select_level_targets(labels, train_task.level_index)
    if level_labels.ndim != 1:
        return inputs

    mixed = None
    for class_id in level_labels[level_labels >= 0].unique():
        group = torch.nonzero(level_labels == class_id, as_tuple=False).flatten()
        if group.numel() < 2:
            continue
        positions = torch.nonzero(
            torch.rand(group.numel(), device=inputs.device) < mixup.probability, as_tuple=True,
        )[0]
        if positions.numel() == 0:
            continue
        selected = group[positions]
        offsets = torch.randint(1, group.numel(), positions.shape, device=inputs.device)
        partners = group[(positions + offsets) % group.numel()]
        lam = torch.distributions.Beta(mixup.alpha, mixup.alpha).sample(
            (selected.numel(),)
        ).to(inputs.device)
        lam = lam.view((selected.numel(),) + (1,) * (inputs.dim() - 1))
        if mixed is None:
            mixed = inputs.clone()
        mixed[selected] = lam * inputs[selected] + (1.0 - lam) * inputs[partners]
    return inputs if mixed is None else mixed


def _run_train_epoch(
    model: torch.nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    criterion: FocalLoss,
    train_state: TrainingState,
    train_task: TrainTask,
    train_spec: TrainingSpec,
    runtime_spec: ExecutionSpec,
    device: torch.device,
    epoch: int,
    align_weight: float,
    supcon_weight: float,
    parent_loss: tuple[torch.Tensor, FocalLoss] | None,
    parent_loss_weight: float,
    diagnostic_path: Path,
    diagnostic_written_enable: bool,
) -> tuple[dict[str, float], bool]:
    """训练一个 epoch；数值异常由梯度检查兜底，指标在 epoch 末统一回传。"""
    running_classification = torch.zeros((), device=device)
    running_align = torch.zeros((), device=device)
    running_supcon = torch.zeros((), device=device)
    running_parent = torch.zeros((), device=device)
    correct_count = torch.zeros((), dtype=torch.long, device=device)
    sample_count = torch.zeros((), dtype=torch.long, device=device)
    skipped_batches = 0
    amp_enable = runtime_spec.amp_enable and device.type == "cuda"
    supcon_criterion = SupConLoss(train_spec.loss.supcon_tau).to(device)
    loader_iter = tqdm(train_loader, desc=f"Epoch {epoch}/{train_spec.epochs}")
    processed_batches = 0
    for batch_index, (inputs, labels, sample_paths) in enumerate(loader_iter):
        inputs = inputs.to(device, non_blocking=amp_enable)
        labels = labels.to(device)
        inputs = _apply_same_class_mixup(inputs, labels, train_task, train_spec.mixup)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enable):
            logits, embeddings = model(inputs, return_embedding_enable=True)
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
                tensors={"logits": logits, "embedding": embeddings},
                losses=loss_values,
            )
            continue
        _update_ema_class_loss(train_state, loss_values, train_spec)
        running_classification += loss_values["classification"].detach()
        running_align += loss_values["align"].detach()
        running_supcon += loss_values["supcon"].detach()
        running_parent += loss_values["parent"].detach()
        valid_mask = loss_values["valid_mask"]
        correct_count += (loss_values["logits"].argmax(1) == loss_values["targets"]).sum()
        sample_count += valid_mask.sum()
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
) -> dict[str, torch.Tensor]:
    """计算末层分类损失和启用的辅助项。"""
    level_targets = select_level_targets(labels, train_task.level_index)
    valid_mask = level_targets >= 0
    if valid_mask.any():
        valid_logits = logits[valid_mask]
        valid_targets = level_targets[valid_mask]
        classification_loss = criterion(valid_logits, valid_targets).mean()
    else:
        valid_logits = logits[:0]
        valid_targets = level_targets[:0]
        classification_loss = _zero_loss(embeddings)
    align_loss = (
        compute_align_loss(embeddings, level_targets)
        if align_weight > 0
        else _zero_loss(embeddings)
    )
    supcon_labels = level_targets
    supcon_valid_mask = supcon_labels >= 0
    supcon_loss = (
        supcon_criterion(embeddings[supcon_valid_mask], supcon_labels[supcon_valid_mask])
        if supcon_weight > 0 and supcon_valid_mask.sum() > 1
        else _zero_loss(embeddings)
    )
    total_loss = classification_loss + align_weight * align_loss + supcon_weight * supcon_loss
    parent_classification_loss = _zero_loss(logits)
    if parent_loss is not None and valid_targets.numel():
        parent_child_mask, parent_criterion = parent_loss
        parent_targets = select_level_targets(labels, train_task.level_index - 1)[valid_mask]
        parent_logits = compute_parent_logits(valid_logits, parent_child_mask)
        parent_classification_loss = parent_criterion(parent_logits, parent_targets).mean()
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
        if not present_mask.any():
            return
        current_mean = sums[present_mask] / counts[present_mask]
        ema = train_state.ema_class_ce
        ema[present_mask] = (
            train_spec.loss.ema_alpha * ema[present_mask]
            + (1.0 - train_spec.loss.ema_alpha) * current_mean
        )


def _save_epoch_artifacts(
    train_artifacts: TrainArtifacts,
    train_state: TrainingState,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler | None,
    se_stats: dict[str, dict[str, int | torch.Tensor]],
    improved_enable: bool,
) -> None:
    """最佳模型、SE 统计和同轮恢复状态先写齐，再一并发布。"""
    with TemporaryDirectory(dir=train_artifacts.checkpoint_path.parent) as temporary:
        staged = Path(temporary)
        checkpoint = staged / train_artifacts.checkpoint_path.name
        write_training_checkpoint(
            checkpoint, epoch, model, optimizer, scheduler, train_state.best_score,
            train_state.best_epoch, train_state.patience_counter, train_state.ema_class_ce, scaler,
        )
        files = {train_artifacts.checkpoint_path: checkpoint}
        if not improved_enable:
            publish_files(files)
            return
        weights = staged / train_artifacts.model_path.name
        torch.save(model.state_dict(), weights)
        files[train_artifacts.model_path] = weights
        if se_stats:
            stats = staged / train_artifacts.se_stats_path.name
            torch.save(se_stats, stats)
            files[train_artifacts.se_stats_path] = stats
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
    losses: dict[str, torch.Tensor] | None = None,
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
            if values.ndim == 0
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
