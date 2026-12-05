"""末层分类的训练编排与实验元数据写入。"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Subset

from ramanv2.core.config import Config
from ramanv2.experiments.snapshot import SHARED_CONFIG_NAME
from ramanv2.experiments.run_manifest import (
    ParentLabels,
    assert_hierarchy_compatible,
    build_hierarchy_meta,
    load_hierarchy_meta,
    resolve_parent_labels,
    write_hierarchy_meta,
)
from ramanv2.core.input_spec import build_input_spec
from ramanv2.common.device import resolve_device
from ramanv2.common.paths import PROJECT_ROOT, resolve_path
from ramanv2.experiments.run_context import (
    CHECKPOINT_FILE_NAME,
    HIERARCHY_META_FILE_NAME,
    open_experiment_context,
)
from ramanv2.data.runtime.augmentation import build_augmentation_spec
from ramanv2.data.runtime.dataset import RamanDataset
from ramanv2.data.runtime.index import DatasetIndex
from ramanv2.data.profiles import DatasetSelection, resolve_selection
from ramanv2.modeling.factory import build_model, validate_model_input
from ramanv2.modeling.model_spec import ModelSpec, build_model_spec
from ramanv2.training.checkpoint import remove_training_checkpoint
from ramanv2.training.loop import TrainArtifacts, TrainResult, run_train_loop
from ramanv2.training.optimizer import build_loader
from ramanv2.training.run_context import RunContext, open_run_context
from ramanv2.training.sampler import SourceBalancedBatchSampler
from ramanv2.training.snapshot import save_or_validate_train_archive
from ramanv2.training.split import (
    TrainTask,
    build_train_task,
    resolve_train_split,
)
from ramanv2.training.train_spec import (
    ExecutionSpec,
    TrainingSpec,
    build_execution_spec,
    build_training_spec,
)


@dataclass(frozen=True)
class TrainRequest:
    """一次训练入口请求及可选的隔离微调回调。"""

    config: Config
    experiment_dir: Path | str | None = None
    train_dir: Path | str | None = None
    resume_run_dir: Path | str | None = None
    initialize_model: Callable[[torch.nn.Module, TrainTask], None] | None = None
    # 非注册表数据集（如 BID）可直接传入数据集选择，跳过注册表解析。
    selection: DatasetSelection | None = None
    # BID 等大数据集可跳过 train_data.npz 快照，评估只依赖切分文件。
    train_archive_enable: bool = True


def run_training(request: TrainRequest) -> dict[str, Any]:
    """仅训练最后一层的全局分类模型，保存全部标签层级供下游读取。"""
    config = request.config
    input_spec = build_input_spec(config.input)
    train_spec = build_training_spec(config.training, config.execution)
    runtime_spec = build_execution_spec(config.execution)
    model_spec = build_model_spec(config.model, input_spec)
    validate_model_input(model_spec, input_spec)

    selection = request.selection or resolve_selection(
        config.dataset.dataset_id,
        config.dataset.profile_id,
    )
    levels = selection.hierarchy.level_names
    if len(levels) > 2:
        raise ValueError("训练仅支持单层或双层数据集")
    if len(levels) == 2 and selection.spec.taxonomy_path is None:
        raise ValueError("双层数据集必须在 dataset.json 中指定 taxonomy.json")
    level_name = levels[-1]
    experiment_dir = _resolve_experiment_dir(request, selection)
    existing_meta = load_hierarchy_meta(experiment_dir / HIERARCHY_META_FILE_NAME)
    # 优先检查完成状态，避免误重跑清理已有结果。
    if existing_meta is not None and existing_meta["trained"]:
        raise ValueError("实验已完成训练，请使用新实验目录")
    checkpoint_path = experiment_dir / CHECKPOINT_FILE_NAME
    checkpoint_exists = checkpoint_path.is_file()
    if request.resume_run_dir is not None:
        snapshot_path = experiment_dir / SHARED_CONFIG_NAME
        if not snapshot_path.is_file():
            raise FileNotFoundError(f"恢复训练缺少实验配置快照：{snapshot_path}")
        if not checkpoint_exists:
            raise FileNotFoundError(f"恢复训练缺少 checkpoint：{checkpoint_path}")
    resume_enable = checkpoint_exists and (request.resume_run_dir is not None or runtime_spec.resume_enable)
    if resume_enable and existing_meta is None:
        raise FileNotFoundError("恢复训练缺少 hierarchy_meta.json，无法确认 checkpoint 的类别映射")

    _set_random_seed(train_spec.seed, runtime_spec.deterministic_enable)
    dataset_index = DatasetIndex(
        _resolve_train_dir(request, selection),
        hierarchy=selection.hierarchy,
    )
    class_names = dataset_index.get_class_names(level_name)
    current_meta = build_hierarchy_meta(selection.hierarchy, class_names)
    parent_labels = resolve_parent_labels(current_meta, level_name)
    taxonomy = selection.spec.taxonomy_mapping
    if parent_labels is not None and taxonomy is not None:
        taxonomy_classes = {
            selection.hierarchy.expected_label(prefix, level_name) for prefix in taxonomy.rows
        }
        unexpected_classes = sorted(set(class_names) - taxonomy_classes)
        if unexpected_classes:
            raise ValueError(f"训练目录与 taxonomy.json 的类别映射不一致：{unexpected_classes}。请重新构建 train。")
    # 先检查历史标签空间，避免创建槽位、改写快照后才发现分类头不兼容。
    if existing_meta is not None:
        assert_hierarchy_compatible(existing_meta, current_meta)
    experiment_context = open_experiment_context(experiment_dir, config)
    train_indices, validation_indices = resolve_train_split(
        dataset_index,
        train_spec.train_ratio,
        train_spec.seed,
        experiment_context.experiment_dir,
    )
    if request.train_archive_enable:
        save_or_validate_train_archive(experiment_context, dataset_index, train_indices)
    train_task = build_train_task(dataset_index, train_indices, validation_indices)

    train_dataset = RamanDataset(
        dataset_index,
        input_spec,
        build_augmentation_spec(config.training),
    )
    validation_dataset = RamanDataset(dataset_index, input_spec)
    runtime_spec = replace(runtime_spec, resume_enable=resume_enable)
    _validate_task_samples(train_task)
    if not resume_enable:
        write_hierarchy_meta(experiment_context.hierarchy_meta_path, current_meta)
    run_context = open_run_context(experiment_context, resume_enable=resume_enable)
    try:
        run_context.write_log(
            f"[{train_task.level_name}] train={len(train_task.train_indices)} "
            f"validation={len(train_task.val_indices)}"
        )
        result = _run_train_task(
            train_task,
            train_dataset,
            validation_dataset,
            model_spec,
            train_spec,
            runtime_spec,
            run_context,
            request,
            parent_labels,
        )
        current_meta["trained"] = True
        write_hierarchy_meta(experiment_context.hierarchy_meta_path, current_meta)
        remove_training_checkpoint(result.checkpoint_path, run_context.write_log)
    finally:
        run_context.close()

    return current_meta


def build_train_artifacts(run_context: RunContext) -> TrainArtifacts:
    """从单 run 上下文提取训练循环所需的固定产物路径。"""
    return TrainArtifacts(
        model_path=run_context.model_path,
        se_stats_path=run_context.se_stats_path,
        checkpoint_path=run_context.checkpoint_path,
        diagnostic_path=run_context.diagnostic_path,
        metrics_path=run_context.metrics_path,
    )


def _resolve_experiment_dir(request: TrainRequest, selection: DatasetSelection) -> Path:
    """解析当前训练使用的实验根目录，不写回配置。"""
    if request.resume_run_dir is not None:
        resume_dir = Path(request.resume_run_dir).resolve()
        if request.experiment_dir is not None and resolve_path(request.experiment_dir) != resume_dir:
            raise ValueError("指定的实验目录与恢复目录不一致")
        return resume_dir
    if request.experiment_dir is not None:
        return resolve_path(request.experiment_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return (
        PROJECT_ROOT
        / "output"
        / selection.spec.directory.name
        / f"{timestamp}_{int(request.config.execution.seed)}"
    )


def _resolve_train_dir(request: TrainRequest, selection: DatasetSelection) -> Path:
    """解析配置数据根目录下的训练目录，也支持直接指定训练目录。"""
    if request.train_dir is not None:
        train_dir = resolve_path(request.train_dir)
        if not train_dir.is_dir():
            raise FileNotFoundError(f"缺少显式训练目录：{train_dir}")
        return train_dir
    return selection.train_dir


def _set_random_seed(seed: int, deterministic_enable: bool) -> None:
    """设置 Python、NumPy 与 PyTorch 的训练随机状态。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic_enable
    torch.backends.cudnn.benchmark = not deterministic_enable
    allow_tf32_enable = not deterministic_enable
    if hasattr(torch.backends.cuda.matmul, "fp32_precision") and hasattr(torch.backends.cudnn, "conv"):
        precision = "tf32" if allow_tf32_enable else "ieee"
        torch.backends.cuda.matmul.fp32_precision = precision
        torch.backends.cudnn.conv.fp32_precision = precision
    else:
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32_enable
        torch.backends.cudnn.allow_tf32 = allow_tf32_enable


def _validate_task_samples(train_task: TrainTask) -> None:
    """确保每个实际训练任务同时拥有训练和验证样本。"""
    if len(train_task.train_indices) == 0:
        raise ValueError(f"{train_task.level_name} 没有可用训练样本")
    if len(train_task.val_indices) == 0:
        raise ValueError(f"{train_task.level_name} 没有可用验证样本")


def _run_train_task(
    train_task: TrainTask,
    train_dataset: RamanDataset,
    validation_dataset: RamanDataset,
    model_spec: ModelSpec,
    train_spec: TrainingSpec,
    runtime_spec: ExecutionSpec,
    run_context: RunContext,
    request: TrainRequest,
    parent_labels: ParentLabels | None,
) -> TrainResult:
    """构建一个模型及其数据 loader，并执行单任务训练循环。"""
    device = resolve_device(use_gpu_enable=runtime_spec.use_gpu_enable)
    train_indices = train_task.train_indices.tolist()
    batch_sampler = None
    if train_spec.train_loader.source_balanced_sampling_enable:
        dataset_index = train_dataset.dataset_index
        batch_sampler = SourceBalancedBatchSampler(
            dataset_index.samples[train_indices].tolist(),
            dataset_index.level_labels[train_indices, -1].tolist(),
            train_spec.train_loader.batch_size,
            train_spec.seed,
        )
        run_context.write_log("[Sampler] 按菌种、来源和测量编号组织训练 batch")
    train_loader = build_loader(
        Subset(train_dataset, train_indices),
        train_spec.train_loader,
        device,
        batch_sampler=batch_sampler,
    )
    validation_loader = build_loader(
        Subset(validation_dataset, train_task.val_indices.tolist()),
        train_spec.validation_loader,
        device,
    )
    model = build_model(train_task.num_classes, model_spec)
    if request.initialize_model is not None:
        request.initialize_model(model, train_task)
    return run_train_loop(
        model,
        train_loader,
        validation_loader,
        train_task,
        train_spec,
        runtime_spec,
        build_train_artifacts(run_context),
        run_context.write_log,
        input_spec=train_dataset.input_spec,
        parent_labels=parent_labels,
    )
