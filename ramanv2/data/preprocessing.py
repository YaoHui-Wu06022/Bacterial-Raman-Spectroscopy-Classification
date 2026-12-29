"""按来源选择单谱校正，光谱算法本身不依赖数据目录结构。"""

from functools import lru_cache
import os
from pathlib import Path

import numpy as np

from ramanv2.data.arc_data import is_arc_data_name, read_arc_data
from ramanv2.data.naming import CANONICAL_FOLDER_PATTERN, SPECIAL_FOLDER_NAMES, is_2019_spectrum, is_date_name
from ramanv2.spectra.bad_bands import normalize_bad_bands
from ramanv2.spectra.normalize import normalize_spectrum
from ramanv2.spectra.preprocess import compute_valley_depth, preprocess_single_spectrum


def collect_2019_day_files(folder: Path) -> tuple:
    """同日分夹共享统计；限当前输入目录，避免混入另一侧的训练或独测谱。"""
    match = CANONICAL_FOLDER_PATTERN.fullmatch(folder.name)
    if match and match[2].startswith("2019"):
        folders = folder.parent.glob(f"*{match[2]}_*")
    elif is_date_name(folder.parent.name) and folder.parent.name.startswith("2019"):
        folders = folder.parent.iterdir()
    elif folder.name == "shift_data" and folder.parent.parent.name.startswith("2019"):
        folders = [folder]
    else:
        return ()
    files = []
    for source in folders:
        if source.name in SPECIAL_FOLDER_NAMES or source.name.startswith(".") or not source.is_dir():
            continue
        if match and not CANONICAL_FOLDER_PATTERN.fullmatch(source.name):
            continue
        with os.scandir(source) as entries:
            for entry in entries:
                if entry.is_file() and is_arc_data_name(entry.name):
                    stat = entry.stat()
                    files.append((entry.path, stat.st_size, stat.st_mtime_ns))
    return tuple(sorted(files))


@lru_cache(maxsize=32)
def _compute_day_depth(files, axis, settings) -> float:
    """只用左端已校正的谱估算日中位数，不回读已补偿的结果。"""
    depths = []
    options = dict(settings, reference_wavenumbers=np.asarray(axis))
    for path, _, _ in files:
        try:
            x, y = preprocess_single_spectrum(*read_arc_data(path), local_background_enable=True, **options)
        except ValueError:
            continue
        if y is not None:
            depth = compute_valley_depth(x, normalize_spectrum(y, "snv"))
            if depth is not None and np.isfinite(depth):
                depths.append(depth)
    return float(np.median(depths)) if len(depths) > 1 else 0.0


def resolve_day_depth(folder: Path, options: dict) -> float:
    return compute_day_depth(collect_2019_day_files(folder), options)


def compute_day_depth(files: tuple, options: dict) -> float:
    """用同一份文件快照计算日补偿，供分析结果在归档前复核。"""
    if len(files) < 2:
        return 0.0
    settings = options.copy()
    axis = settings.pop("reference_wavenumbers")
    settings["bad_bands"] = normalize_bad_bands(settings["bad_bands"])
    return _compute_day_depth(files, tuple(axis), tuple(settings.items()))


def preprocess_source_spectrum(
    path: Path | str, wavenumbers: np.ndarray, intensities: np.ndarray, options: dict, day_depth: float | None = None,
):
    """接收调用方已读取的原始谱，避免对已预处理的模型输入再次校正。"""
    is_2019 = is_2019_spectrum(path)
    if is_2019 and day_depth is None:
        day_depth = resolve_day_depth(Path(path).parent, options)
    return preprocess_single_spectrum(
        wavenumbers, intensities, local_background_enable=is_2019, day_depth=day_depth or 0.0, **options,
    )
