"""实验切分文件的读写与样本路径映射。"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from ramanv2.common.file_ops import publish_files, read_json, write_json
from ramanv2.common.paths import normalize_relpath
from ramanv2.experiments.run_context import (
    CHECKPOINT_FILE_NAME, TRAIN_ARCHIVE_NAME, TRAIN_SPLIT_FILE_NAME, VALIDATION_SPLIT_FILE_NAME,
)


def _relative_sample_path(sample: Path | str, root_dir: Path | str) -> str:
    path = sample if isinstance(sample, Path) else Path(sample)
    return normalize_relpath(path.relative_to(root_dir))


def build_sample_paths(dataset: Any, indices: np.ndarray | list[int]) -> list[str]:
    """切分清单和训练快照使用同一套相对路径，保留传入的行顺序。"""
    return [_relative_sample_path(dataset.samples[int(i)], dataset.root_dir) for i in indices]


def _validate_split_paths(train_files: list[str], val_files: list[str]) -> None:
    """在路径规范化后检查两侧，避免重复计权或验证集泄漏。"""
    train, val = set(train_files), set(val_files)
    if len(train) != len(train_files) or len(val) != len(val_files):
        raise ValueError("训练或验证切分存在重复样本")
    if not train.isdisjoint(val):
        raise ValueError("训练和验证切分存在重叠样本")


def save_split_files(
    dataset: Any,
    train_indices: np.ndarray | list[int],
    val_indices: np.ndarray | list[int],
    split_dir: Path | str,
) -> None:
    """将 train/val 索引写为相对数据根目录的文件清单。"""
    target_dir = Path(split_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    train_files = build_sample_paths(dataset, train_indices)
    val_files = build_sample_paths(dataset, val_indices)
    _validate_split_paths(train_files, val_files)
    # 双方清单完整写入后一起发布，避免重复构建中途失败而留下混合切分。
    with TemporaryDirectory(dir=target_dir) as temporary:
        stage = Path(temporary)
        train_path = write_json(stage / TRAIN_SPLIT_FILE_NAME, train_files)
        val_path = write_json(stage / VALIDATION_SPLIT_FILE_NAME, val_files)
        publish_files({target_dir / train_path.name: train_path, target_dir / val_path.name: val_path})


def load_split_files(
    dataset: Any,
    split_dir: Path | str,
) -> tuple[np.ndarray, np.ndarray] | None:
    """读取已保存的切分文件，并映射回当前数据集索引。"""
    target_dir = Path(split_dir)
    train_path = target_dir / TRAIN_SPLIT_FILE_NAME
    val_path = target_dir / VALIDATION_SPLIT_FILE_NAME
    # 只有新实验允许自动生成切分，不能覆盖残存清单或更换检查点的样本。
    missing = [path.name for path in (train_path, val_path) if not path.exists()]
    if missing:
        if len(missing) == 2 and not any(
            (target_dir / name).exists() for name in (CHECKPOINT_FILE_NAME, TRAIN_ARCHIVE_NAME)
        ):
            return None
        raise FileNotFoundError(f"实验切分不完整，缺少 {', '.join(missing)}：{target_dir}")

    train_files = list(map(normalize_relpath, read_json(train_path)))
    val_files = list(map(normalize_relpath, read_json(val_path)))
    _validate_split_paths(train_files, val_files)
    index_by_path = {
        _relative_sample_path(path, dataset.root_dir): index
        for index, path in enumerate(dataset.samples)
    }
    return (
        _map_split_paths(train_files, index_by_path, "train"),
        _map_split_paths(val_files, index_by_path, "val"),
    )


def _map_split_paths(
    paths: list[str],
    index_by_path: dict[str, int],
    split_name: str,
) -> np.ndarray:
    """将一个切分清单转换为排序后的样本索引。"""
    indices: list[int] = []
    missing_paths: list[str] = []
    for path in paths:
        index = index_by_path.get(path)
        if index is None:
            missing_paths.append(path)
        else:
            indices.append(index)
    if missing_paths:
        raise FileNotFoundError(
            f"切分文件中有 {len(missing_paths)} 个 {split_name} 样本不在当前数据集内。"
            f"首个缺失项：{missing_paths[0]}"
        )
    return np.array(sorted(indices), dtype=np.int64)
