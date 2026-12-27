"""训练、评估与归因共用的训练光谱快照。"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np

from ramanv2.data.arc_data import read_arc_data
from ramanv2.common.file_ops import create_temporary_path, publish_file
from ramanv2.common.paths import normalize_relpath
from ramanv2.core.config import InputConfig
from ramanv2.experiments.run_context import (
    ExperimentContext,
    TRAIN_ARCHIVE_NAME,
    TRAIN_ARCHIVE_VERSION,
)
from ramanv2.experiments.split import build_sample_paths
from ramanv2.spectra.axis import expected_wavenumbers


def save_or_validate_train_archive(
    experiment_context: ExperimentContext,
    dataset: Any,
    train_indices: Any,
    input_config: InputConfig,
) -> Path:
    """原子保存实验级 train split 的 npz 快照；已有快照时校验内容一致。"""
    target_path = Path(experiment_context.experiment_dir) / TRAIN_ARCHIVE_NAME
    if target_path.is_file():
        load_train_archive(target_path, dataset, train_indices, input_config, verify_current_enable=True)
        return target_path

    paths = build_sample_paths(dataset, train_indices)
    wavenumbers, intensities = _collect_train_spectra(dataset, train_indices)
    _validate_spectra(target_path, wavenumbers, intensities, len(paths), input_config)
    temporary = create_temporary_path(target_path)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                version=np.asarray(TRAIN_ARCHIVE_VERSION),
                sample_count=np.asarray(len(paths)),
                samples=np.asarray(paths, dtype=np.str_),
                wavenumbers=wavenumbers,
                intensities=intensities,
                created_at=np.asarray(datetime.now(timezone.utc).isoformat()),
            )
        publish_file(temporary, target_path)
    finally:
        temporary.unlink(missing_ok=True)
    return target_path


def _collect_train_spectra(
    dataset: Any,
    train_indices: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """把 train split 的强度堆叠为矩阵，并保留首条光谱的公共波数轴。"""
    if not len(train_indices):
        raise ValueError("训练切分为空，无法生成 train_data.npz")
    axis, _ = read_arc_data(dataset.samples[train_indices[0]])
    wavenumbers = np.asarray(axis, dtype=np.float32)
    rows: list[np.ndarray] = []
    for index in train_indices:
        values = np.asarray(dataset.get_raw_intensity(index), dtype=np.float32)
        if values.shape != wavenumbers.shape:
            raise ValueError(
                f"训练光谱点数与首个样本不一致：{dataset.samples[index]}"
            )
        rows.append(values)
    return wavenumbers, np.stack(rows)


def _validate_spectra(
    path: Path, axis: np.ndarray, intensities: np.ndarray, count: int, input_config: InputConfig,
) -> None:
    """文本谱轴保留三位小数，按绝对误差核对去除坏段后的实际波数。"""
    expected = expected_wavenumbers(input_config)
    if axis.shape != expected.shape or not np.allclose(axis, expected, rtol=0, atol=1e-3):
        raise ValueError(f"训练数据快照波数轴与输入配置不一致：{path}")
    if intensities.shape != (count, expected.size) or not np.isfinite(intensities).all():
        raise ValueError(f"训练数据快照强度矩阵形状或数值无效：{path}")


def load_train_archive(
    path: Path, dataset: Any, train_indices: Any, input_config: InputConfig,
    *, verify_current_enable: bool = False,
) -> tuple[list[str], np.ndarray]:
    """先核对切分，再解压强度矩阵。返回快照内的实际行顺序。"""
    paths = build_sample_paths(dataset, train_indices)
    try:
        with np.load(path, allow_pickle=False) as archive:
            if archive["version"].item() != TRAIN_ARCHIVE_VERSION:
                raise ValueError("版本不兼容")
            actual_paths = [normalize_relpath(str(item)) for item in archive["samples"].tolist()]
            if archive["sample_count"].item() != len(paths) or (
                actual_paths != paths and sorted(actual_paths) != sorted(paths)
            ):
                raise ValueError("与当前切分不一致")
            axis = np.asarray(archive["wavenumbers"], dtype=np.float64)
            intensities = np.asarray(archive["intensities"], dtype=np.float32)
    except (KeyError, TypeError, ValueError, OSError, BadZipFile, EOFError) as error:
        raise ValueError(f"训练数据快照无效：{path}（{error}）") from error
    _validate_spectra(path, axis, intensities, len(paths), input_config)
    if verify_current_enable:
        # 续训按路径核对已缓存的原谱。评估和归因仍以实验快照为准。
        if actual_paths != paths:
            index_by_path = dict(zip(paths, train_indices, strict=True))
            train_indices = map(index_by_path.__getitem__, actual_paths)
        for sample, row, index in zip(actual_paths, intensities, train_indices, strict=True):
            if not np.array_equal(row, dataset.get_raw_intensity(index)):
                raise ValueError(f"训练光谱强度与快照不一致：{sample}，请恢复原始训练谱或使用新实验目录")
    intensities.setflags(write=False)
    return actual_paths, intensities


__all__ = [
    "load_train_archive",
    "save_or_validate_train_archive",
]
