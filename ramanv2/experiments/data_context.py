"""实验快照、训练数据索引和切分的共用读取入口。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from warnings import warn

import numpy as np

from ramanv2.core.config import Config
from ramanv2.experiments.snapshot import load_run_snapshot
from ramanv2.experiments.run_context import (
    HIERARCHY_META_FILE_NAME,
    TRAIN_ARCHIVE_NAME,
)
from ramanv2.experiments.train_archive import load_train_archive
from ramanv2.experiments.run_manifest import (
    RunEntry,
    assert_hierarchy_compatible,
    build_hierarchy_meta,
    find_run_entry,
    load_hierarchy_meta,
)
from ramanv2.core.input_spec import InputSpec, build_input_spec
from ramanv2.data.runtime.index import DatasetIndex
from ramanv2.data.hierarchy_spec import resolve_hierarchy_from_meta
from ramanv2.data.profiles import resolve_selection
from ramanv2.experiments.split import load_split_files


@dataclass(frozen=True)
class ExperimentDataContext:
    """一次实验读取所使用的实验快照、数据索引与 train/val 切分。"""

    experiment_dir: Path
    config: Config
    input_spec: InputSpec
    dataset_index: DatasetIndex
    meta: dict[str, Any]
    train_indices: np.ndarray
    validation_indices: np.ndarray


def load_experiment_data_context(
    source_dir: Path | str,
    train_dir: Path | str | None = None,
    *,
    load_intensity_enable: bool = True,
    preload_train_archive_enable: bool = False,
) -> ExperimentDataContext:
    """从实验根目录读取评估和分析所需的不可变输入。

    ``train_dir`` 用于非注册表数据集（如 BID）显式指定训练根；
    传入时不再通过注册表解析数据集。
    ``load_intensity_enable`` 为 False 时仅扫描目录，强度数组在首次读取时按需加载；
    ``preload_train_archive_enable`` 为 True（或 ``load_intensity_enable`` 为 True）且存在
    与 ``train_split.json`` 一致的 ``train_data.npz`` 时，优先从归档预加载训练光谱强度。
    """
    experiment_dir = Path(source_dir).resolve()
    config = load_run_snapshot(experiment_dir)
    meta = load_hierarchy_meta(experiment_dir / HIERARCHY_META_FILE_NAME)
    if meta is None:
        raise FileNotFoundError(f"缺少 {HIERARCHY_META_FILE_NAME}：{experiment_dir}")
    if train_dir is None:
        selection = resolve_selection(
            config.dataset.dataset_id,
            config.dataset.profile_id,
        )
        resolved_train_dir = selection.train_dir
    else:
        resolved_train_dir = Path(train_dir).resolve()
    dataset_index = DatasetIndex(
        resolved_train_dir,
        hierarchy=resolve_hierarchy_from_meta(meta),
        load_intensity_enable=False,
    )
    class_names = dataset_index.get_class_names(dataset_index.level_names[-1])
    assert_hierarchy_compatible(meta, build_hierarchy_meta(dataset_index.hierarchy, class_names))
    split = load_split_files(dataset_index, experiment_dir)
    if split is None:
        raise FileNotFoundError(
            f"实验根缺少 train_split.json/val_split.json：{experiment_dir}"
        )
    train_indices, validation_indices = split
    train_indices_array = np.asarray(train_indices, dtype=np.int64)
    archive_path = experiment_dir / TRAIN_ARCHIVE_NAME
    if (load_intensity_enable or preload_train_archive_enable) and archive_path.is_file():
        try:
            paths, values = load_train_archive(archive_path, dataset_index, train_indices_array, config.input)
        except ValueError as error:
            warn(f"{error}，本次改从磁盘读取训练谱", stacklevel=2)
        else:
            dataset_index.preload_raw_intensities(dict(zip(paths, values, strict=True)))
    if load_intensity_enable:
        dataset_index.load_missing_raw_intensities()
    return ExperimentDataContext(
        experiment_dir=experiment_dir,
        config=config,
        input_spec=build_input_spec(config.input),
        dataset_index=dataset_index,
        meta=meta,
        train_indices=train_indices_array,
        validation_indices=np.asarray(validation_indices, dtype=np.int64),
    )


def resolve_run_entry(context: ExperimentDataContext) -> RunEntry:
    """定位实验根目录的末层模型。"""
    return find_run_entry(context.experiment_dir, context.meta)
