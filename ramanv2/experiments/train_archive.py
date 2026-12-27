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
        load_train_archive(target_path, dataset, train_indices, input_config)
        return target_path

    paths = _build_sample_paths(dataset, train_indices)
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


def _build_sample_paths(dataset: Any, train_indices: Any) -> list[str]:
    """按 train split 顺序返回相对数据根的样本路径。"""
    return [
        normalize_relpath(Path(dataset.samples[int(index)]).relative_to(dataset.root_dir))
        for index in train_indices
    ]


def _collect_train_spectra(
    dataset: Any,
    train_indices: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """把 train split 的强度堆叠为矩阵，并保留首条光谱的公共波数轴。"""
    indices = [int(index) for index in train_indices]
    if not indices:
        raise ValueError("训练切分为空，无法生成 train_data.npz")
    wavenumbers: np.ndarray | None = None
    rows: list[np.ndarray] = []
    for index in indices:
        values = np.asarray(dataset.get_raw_intensity(index), dtype=np.float32)
        if wavenumbers is None:
            axis, _intensities = read_arc_data(dataset.samples[index])
            wavenumbers = np.asarray(axis, dtype=np.float32)
        if values.ndim != 1 or values.size != wavenumbers.size:
            raise ValueError(
                f"训练光谱点数与首个样本不一致：{dataset.samples[index]}"
            )
        rows.append(values)
    assert wavenumbers is not None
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
) -> tuple[list[str], np.ndarray]:
    """先核对切分，再解压强度矩阵。返回快照内的实际行顺序。"""
    paths = _build_sample_paths(dataset, train_indices)
    try:
        with np.load(path, allow_pickle=False) as archive:
            if archive["version"].item() != TRAIN_ARCHIVE_VERSION:
                raise ValueError("版本不兼容")
            actual_paths = [normalize_relpath(str(item)) for item in archive["samples"]]
            if archive["sample_count"].item() != len(paths) or sorted(actual_paths) != sorted(paths):
                raise ValueError("与当前切分不一致")
            axis = np.asarray(archive["wavenumbers"], dtype=np.float64)
            intensities = np.asarray(archive["intensities"], dtype=np.float32)
    except (KeyError, TypeError, ValueError, OSError, BadZipFile, EOFError) as error:
        raise ValueError(f"训练数据快照无效：{path}（{error}）") from error
    _validate_spectra(path, axis, intensities, len(paths), input_config)
    intensities.setflags(write=False)
    return actual_paths, intensities


__all__ = [
    "load_train_archive",
    "save_or_validate_train_archive",
]
