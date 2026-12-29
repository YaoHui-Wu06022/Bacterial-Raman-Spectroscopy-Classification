"""`.arc_data` 两列文本的基础读取与目录扫描。"""

from __future__ import annotations

import os
import re
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np


ARC_DATA_SUFFIX = ".arc_data"
_DROP_NUMERIC_CHARS = str.maketrans("", "", "0123456789+-.eE \t\r\n")
_UNSUPPORTED_ASCII_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def is_arc_data_name(name: str) -> bool:
    """判断文件名是否为光谱后缀，忽略大小写。"""
    return str(name).lower().endswith(ARC_DATA_SUFFIX)


def read_arc_data(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """读取两列文本光谱，忽略格式错误的行。"""
    wavenumbers, intensities, _ = read_raw_arc_data(path)
    return wavenumbers, intensities


def read_raw_arc_data(path: Path | str) -> tuple[np.ndarray, np.ndarray, int]:
    """读取原始两列谱并统计无法解析的非空行。"""
    return parse_raw_arc_data(Path(path).read_text(encoding="utf-8", errors="ignore"))


def _try_parse_clean_arc_data(text: str) -> tuple[np.ndarray, np.ndarray] | None:
    """常规十进制谱按行批量解析，防止缺列和多列互相抵消。"""
    if not text.isascii() or not text.strip():
        return None
    try:
        if not text.translate(_DROP_NUMERIC_CHARS):
            values = np.loadtxt(text.splitlines(), comments=None, ndmin=2)
            return (values[:, 0].copy(), values[:, 1].copy()) if values.shape[1] == 2 else None

        # fromstring 还接受 nan(...) 等特殊数值，沿用旧版行宽和末字段检查。
        normalized = text.replace("\r\n", "\n")
        if _UNSUPPORTED_ASCII_CONTROL.search(normalized) or "x" in normalized or "X" in normalized:
            return None
        stripped = normalized.strip()
        lines = stripped.split("\n")
        if any(len(line.split()) != 2 for line in lines):
            return None
        float(lines[-1].split()[-1])
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            values = np.fromstring(stripped, dtype=np.float64, sep=" ")
        if values.size == 2 * len(lines):
            return values[0::2].copy(), values[1::2].copy()
    except (ValueError, DeprecationWarning):
        pass
    return None


def parse_raw_arc_data(text: str) -> tuple[np.ndarray, np.ndarray, int]:
    """解析两列文本光谱内容并统计无法解析的非空行。"""
    parsed = _try_parse_clean_arc_data(text)
    if parsed is not None:
        return parsed[0], parsed[1], 0

    wavenumbers, intensities = [], []
    malformed_lines = 0
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        try:
            wn_value, intensity_value = map(float, fields)
        except ValueError:
            malformed_lines += 1
            continue
        wavenumbers.append(wn_value)
        intensities.append(intensity_value)
    return np.asarray(wavenumbers), np.asarray(intensities), malformed_lines


def write_arc_data(path: Path | str, wavenumbers, intensities, fmt: str = "%.8f") -> None:
    """以两列文本格式写出一条光谱，并自动创建父目录。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = np.column_stack([wavenumbers, intensities])
    if data.shape[1] == 2 and data.dtype.kind in "fiu" and target.suffix.lower() == ARC_DATA_SUFFIX:
        # 常规单谱约千行，沿用 savetxt 的格式与行尾，一次写入整条谱。
        line = f"{fmt} {fmt}\n"
        target.write_text("".join(line % pair for pair in zip(*data.T)), encoding="utf-8")
    else:
        np.savetxt(target, data, fmt=[fmt, fmt])


def is_hidden_dir_name(name: str) -> bool:
    """判断目录名是否应跳过：隐藏目录（如 .ipynb_checkpoints）或 __pycache__ 一类。"""
    return name.startswith(".") or name.startswith("__")


def iter_arc_data_paths(root: Path | str, *, recursive: bool = False) -> Iterator[Path]:
    """单层按磁盘顺序返回，递归时按目录和文件名排序并跳过隐藏目录。"""
    base = Path(root)
    if not base.is_dir():
        return
    if recursive:
        for folder, names in iter_arc_dirs(base):
            for name in names:
                yield folder / name
        return
    with os.scandir(base) as entries:
        for entry in entries:
            if entry.is_file() and is_arc_data_name(entry.name):
                yield Path(entry.path)


def iter_arc_dirs(root_dir: Path | str):
    """递归返回包含 .arc_data 文件的目录及其排序后的文件名。"""
    for root, directories, filenames in os.walk(os.fspath(root_dir)):
        directories[:] = sorted(
            name for name in directories if not is_hidden_dir_name(name)
        )
        arc_files = sorted(name for name in filenames if is_arc_data_name(name))
        if arc_files:
            yield Path(root), arc_files


def load_arc_intensity(path: Path | str, dtype=np.float32):
    """读取单个 .arc_data 文件的强度列。"""
    _wavenumbers, intensities = read_arc_data(path)
    return np.asarray(intensities, dtype=dtype)


def list_arc_data_paths(
    root: Path | str,
    *,
    recursive: bool = False,
    key: Callable[[Path], object] | None = None,
) -> list[Path]:
    """返回排序后的光谱文件路径列表。"""
    return sorted(iter_arc_data_paths(root, recursive=recursive), key=key)


def count_arc_data(root: Path | str, *, recursive: bool = False) -> int:
    """统计目录下的光谱文件数量。"""
    if recursive:
        return sum(len(names) for _, names in iter_arc_dirs(root))
    return sum(1 for _ in iter_arc_data_paths(root))


def has_arc_data(root: Path | str, *, recursive: bool = False) -> bool:
    """判断目录下是否至少存在一条光谱。"""
    return next(iter_arc_data_paths(root, recursive=recursive), None) is not None


__all__ = [
    "ARC_DATA_SUFFIX",
    "count_arc_data",
    "has_arc_data",
    "is_arc_data_name",
    "iter_arc_data_paths",
    "iter_arc_dirs",
    "list_arc_data_paths",
    "load_arc_intensity",
    "parse_raw_arc_data",
    "read_arc_data",
    "read_raw_arc_data",
    "write_arc_data",
]
