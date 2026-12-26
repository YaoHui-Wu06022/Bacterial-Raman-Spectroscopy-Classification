"""实验快照、训练数据索引和切分的共用读取入口。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np

from ramanv2.common.paths import normalize_relpath
from ramanv2.core.config import Config
from ramanv2.experiments.snapshot import load_run_snapshot
from ramanv2.experiments.run_context import (
    HIERARCHY_META_FILE_NAME,
    TRAIN_ARCHIVE_NAME,
    TRAIN_ARCHIVE_VERSION,
)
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
    if load_intensity_enable or preload_train_archive_enable:
        _preload_train_archive_intensities(experiment_dir, dataset_index, train_indices_array)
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


def _preload_train_archive_intensities(
    experiment_dir: Path,
    dataset_index: DatasetIndex,
    train_indices: np.ndarray,
) -> int:
    """校验 train_data.npz 与当前训练切分一致后，预加载训练光谱强度以减少小文件读盘。"""
    archive_path = experiment_dir / TRAIN_ARCHIVE_NAME
    if not archive_path.is_file():
        return 0
    expected_paths = [
        normalize_relpath(Path(dataset_index.samples[int(index)]).relative_to(dataset_index.root_dir))
        for index in train_indices
    ]
    try:
        with np.load(archive_path, allow_pickle=False) as archive:
            if int(archive["version"]) != TRAIN_ARCHIVE_VERSION:
                return 0
            sample_count = int(archive["sample_count"])
            actual_paths = [normalize_relpath(str(item)) for item in archive["samples"]]
            intensities = np.asarray(archive["intensities"], dtype=np.float32)
    except (KeyError, ValueError, OSError, BadZipFile):
        return 0
    if (
        sample_count != len(expected_paths)
        or intensities.ndim != 2
        or intensities.shape[0] != len(expected_paths)
        or sorted(actual_paths) != sorted(expected_paths)
    ):
        return 0
    intensities.setflags(write=False)
    mapping = {path: intensities[index] for index, path in enumerate(actual_paths)}
    return dataset_index.preload_raw_intensities(mapping)
