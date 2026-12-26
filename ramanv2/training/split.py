"""末层分类的训练任务与数据切分。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ramanv2.data.naming import parse_training_source
from ramanv2.experiments.split import load_split_files, save_split_files


@dataclass(frozen=True)
class TrainTask:
    """单个模型训练所需的冻结层级语义与样本索引。"""

    level_name: str
    level_index: int
    train_indices: np.ndarray
    val_indices: np.ndarray
    weight_labels: np.ndarray
    num_classes: int


def build_train_task(
    dataset: Any,
    train_indices: np.ndarray | list[int],
    val_indices: np.ndarray | list[int],
) -> TrainTask:
    """构建末层全部类别的训练任务。"""
    level_name = dataset.level_names[-1]
    level_index = dataset.head_name_to_idx[level_name]
    task_train_indices = _freeze_indices(train_indices)
    task_val_indices = _freeze_indices(val_indices)
    return TrainTask(
        level_name=level_name,
        level_index=level_index,
        train_indices=task_train_indices,
        val_indices=task_val_indices,
        weight_labels=_freeze_indices(
            dataset.level_labels[task_train_indices, level_index]
        ),
        num_classes=dataset.num_classes_by_level[level_name],
    )


def _freeze_indices(indices: np.ndarray | list[int]) -> np.ndarray:
    """复制并冻结任务持有的样本索引数组。"""
    frozen_indices = np.asarray(indices, dtype=np.int64).copy()
    frozen_indices.setflags(write=False)
    return frozen_indices


def build_split_indices(
    dataset: Any,
    train_ratio: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """按最细类别与来源文件夹分层，并在来源内按测量编号（cell）成组随机切分。

    无来源前缀时以所在目录为来源，仍将同一 cell 的重复谱分到同一侧。
    来源内每个测量编号都唯一时，等价于按单谱切分。仅有一个编号时全部进训练集，
    其余按编号数和训练比例取整，两侧至少各保留一个编号。
    """
    lowest_level = dataset.level_names[-1]
    random_state = np.random.RandomState(int(seed))
    train_ratio = float(train_ratio)
    measurements_by_source: dict[tuple[Any, str], dict[str, list[int]]] = {}
    for index in range(len(dataset)):
        class_key = dataset.get_level_key(index, lowest_level)
        if class_key is None:
            raise ValueError(f"样本缺少 {lowest_level} 类别：{dataset.samples[index]}")
        source, measurement = parse_training_source(dataset.samples[index])
        measurements_by_source.setdefault((class_key, source), {}).setdefault(
            measurement, []
        ).append(index)

    train_indices: list[int] = []
    val_indices: list[int] = []
    for measurements in measurements_by_source.values():
        measurement_groups = list(measurements.values())
        if len(measurement_groups) == 1:
            train_indices.extend(measurement_groups[0])
            continue
        order = random_state.permutation(len(measurement_groups))
        train_count = max(1, int(round(len(measurement_groups) * train_ratio)))
        train_count = min(train_count, len(measurement_groups) - 1)
        for group_pos in order[:train_count]:
            train_indices.extend(measurement_groups[group_pos])
        for group_pos in order[train_count:]:
            val_indices.extend(measurement_groups[group_pos])
    return sorted(map(int, train_indices)), sorted(map(int, val_indices))


def resolve_train_split(
    dataset: Any,
    train_ratio: float,
    seed: int,
    split_dir: Path | str,
    reuse_existing_enable: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """生成训练切分，或在续训时复用实验已保存的索引。"""
    existing_split = load_split_files(dataset, split_dir) if reuse_existing_enable else None
    if existing_split is not None:
        train_indices, val_indices = existing_split
        print(
            f"[Split] 复用已有 train_split.json/val_split.json："
            f"train={len(train_indices)}, val={len(val_indices)}"
        )
        return existing_split

    train_indices, val_indices = build_split_indices(dataset, train_ratio, seed)
    save_split_files(dataset, train_indices, val_indices, split_dir)
    print(
        f"[Split] 新建 train_split.json/val_split.json："
        f"train={len(train_indices)}, val={len(val_indices)}"
    )
    return np.asarray(train_indices), np.asarray(val_indices)

