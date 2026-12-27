"""独立推理的输入目录、光谱枚举与单谱输入构建。"""

from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np
import torch

from ramanv2.data.arc_data import list_arc_data_paths, read_arc_data
from ramanv2.common.paths import build_natural_key
from ramanv2.core.config import DEFAULT_BUILD_CONFIG, InputConfig
from ramanv2.core.input_spec import build_preprocess_kwargs
from ramanv2.data.runtime.input import InputPreprocessor
from ramanv2.spectra.axis import build_wn_ref
from ramanv2.spectra.bad_bands import build_valid_mask
from ramanv2.spectra.preprocess import preprocess_single_spectrum


INFERENCE_SAMPLES_PER_FOLDER = 10
_CELL_NAME_PATTERN = re.compile(r"(?:^|_)cell(\d+)", re.IGNORECASE)


def build_inference_options(config: InputConfig) -> dict[str, object]:
    """独立测试和无标签推理共用实验波数轴与离线处理参数。"""
    axis = build_wn_ref(config.cut_min, config.cut_max, config.target_points)
    return build_preprocess_kwargs(config, DEFAULT_BUILD_CONFIG, axis)


def _cell_key(file_name: str) -> str:
    """按来源和 cell 编号去重；非 cell 文件按文件名独立成组。"""
    stem = Path(file_name).stem
    match = _CELL_NAME_PATTERN.search(stem)
    if match is None:
        return stem.lower()
    cell_prefix = stem[:match.start(1)].lower()
    return f"{cell_prefix}{int(match.group(1))}"


def sample_folder_spectra(
    spectrum_items: list[tuple[str, Path]],
    limit: int | None = INFERENCE_SAMPLES_PER_FOLDER,
    *,
    seed: int | None = None,
    folder_name: str = "",
) -> list[tuple[str, Path]]:
    """每个 cell 至多一条、随机抽取不超过 limit 条；limit 为 None 时返回全部光谱。"""
    ordered = sorted(spectrum_items, key=lambda item: build_natural_key(item[0]))
    if limit is None:
        return ordered
    rng = random if seed is None else random.Random(f"{seed}:{folder_name}")
    groups: dict[str, list[tuple[str, Path]]] = {}
    for item in ordered:
        groups.setdefault(_cell_key(item[0]), []).append(item)
    if not groups:
        return []
    keys = list(groups) if len(groups) <= limit else rng.sample(list(groups), limit)
    keys.sort(key=build_natural_key)
    return [rng.choice(groups[key]) for key in keys]


def resolve_input_dirs(
    input_dir: Path | str,
    one_dir: Path | str | None = None,
) -> list[Path]:
    """列出待预测目录，或解析指定的单个目录。"""
    root_dir = Path(input_dir).resolve()
    if not root_dir.is_dir():
        raise FileNotFoundError(f"推理输入目录不存在：{root_dir}")
    if one_dir is None:
        return sorted(path for path in root_dir.iterdir() if path.is_dir())
    target_dir = Path(one_dir)
    if not target_dir.is_absolute():
        target_dir = root_dir / target_dir
    if not target_dir.is_dir():
        raise FileNotFoundError(f"指定推理目录不存在：{target_dir}")
    return [target_dir]


def list_spectrum_paths(input_dir: Path | str) -> list[Path]:
    """按文件名自然顺序列出一个目录中的 `.arc_data` 文件。"""
    return list_arc_data_paths(input_dir, key=lambda path: build_natural_key(path.name))


def preprocess_spectrum_path(
    spectrum_path: Path | str,
    preprocessor: InputPreprocessor,
    bad_bands: tuple[tuple[float, float], ...],
    preprocess_options: dict[str, object] | None = None,
) -> torch.Tensor:
    """读取单条光谱并转换为 `[1, C, L]` 模型输入。"""
    wavenumbers, intensities = read_arc_data(spectrum_path)
    if not wavenumbers.size or not intensities.size:
        raise ValueError(f"光谱文件没有有效数据：{spectrum_path}")
    values = _resolve_input_intensity(
        wavenumbers,
        intensities,
        preprocessor.input_spec.point_count,
        bad_bands,
        spectrum_path,
        preprocess_options=preprocess_options,
    )
    return preprocessor.preprocess_intensity(values)


def _resolve_input_intensity(
    wavenumbers: np.ndarray,
    intensities: np.ndarray,
    point_count: int,
    bad_bands: tuple[tuple[float, float], ...],
    source_path: Path | str,
    *,
    preprocess_options: dict[str, object] | None = None,
) -> np.ndarray:
    """优先使用已预处理的等长输入；对 init_test 等原始谱执行离线预处理。"""
    axis, values = wavenumbers, intensities
    if values.size != point_count and bad_bands:
        valid_mask = build_valid_mask(wavenumbers, bad_bands)
        axis, values = wavenumbers[valid_mask], intensities[valid_mask]
    if values.size == point_count:
        if preprocess_options is None:
            return np.asarray(values, dtype=np.float32)
        reference = preprocess_options["reference_wavenumbers"]
        reference = reference[build_valid_mask(reference, bad_bands)] if bad_bands else reference
        if axis.shape == reference.shape and np.allclose(axis, reference, rtol=0, atol=1e-3):
            return np.asarray(values, dtype=np.float32)
    if preprocess_options is not None:
        output_axis, spectrum = preprocess_single_spectrum(
            wavenumbers,
            intensities,
            **preprocess_options,
        )
        if output_axis is not None and spectrum is not None and int(spectrum.size) == int(point_count):
            return np.asarray(spectrum, dtype=np.float32)
    raise ValueError(
        f"输入长度不匹配：{source_path}，实际={intensities.size}，期望={point_count}"
    )
