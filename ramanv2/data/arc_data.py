"""`.arc_data` 两列文本的基础读取与目录扫描。"""

from __future__ import annotations

import os
import re
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np


ARC_DATA_SUFFIX = ".arc_data"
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
    """对规整的两列 ASCII 数值文本走 C 层批量解析；遇到异常格式返回 None 回退逐行解析。"""
    if not text.isascii():
        return None
    normalized = text.replace("\r\n", "\n")
    if _UNSUPPORTED_ASCII_CONTROL.search(normalized):
        return None
    stripped = normalized.strip()
    if not stripped:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if "x" in stripped or "X" in stripped:
        return None
    raw = stripped.encode("ascii")
    buf = np.frombuffer(raw, dtype=np.uint8)
    is_token = buf > 32
    token_start = np.empty(buf.size, dtype=bool)
    token_start[0] = is_token[0]
    token_start[1:] = is_token[1:] & ~is_token[:-1]
    is_newline = buf == 10
    events = token_start[token_start | is_newline]
    if (events.size + 1) % 3 != 0:
        return None
    if not (events[0::3].all() and events[1::3].all() and not events[2::3].any()):
        return None
    line_count = (events.size + 1) // 3
    try:
        float(stripped.rsplit(None, 1)[-1])
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            values = np.fromstring(stripped, dtype=np.float64, sep=" ")
    except (DeprecationWarning, ValueError):
        return None
    if values.size != line_count * 2:
        return None
    return values[0::2].copy(), values[1::2].copy()


def parse_raw_arc_data(text: str) -> tuple[np.ndarray, np.ndarray, int]:
    """解析两列文本光谱内容并统计无法解析的非空行。"""
    parsed = _try_parse_clean_arc_data(text)
    if parsed is not None:
        return parsed[0], parsed[1], 0
    wavenumbers, intensities = [], []
    malformed_lines = 0
    for line in text.splitlines():
        fields = line.strip().split()
        if not fields:
            continue
        if len(fields) != 2:
            malformed_lines += 1
            continue
        try:
            wn_value = float(fields[0])
            intensity_value = float(fields[1])
        except ValueError:
            malformed_lines += 1
            continue
        wavenumbers.append(wn_value)
        intensities.append(intensity_value)
    return (
        np.asarray(wavenumbers, dtype=np.float64),
        np.asarray(intensities, dtype=np.float64),
        malformed_lines,
    )


def write_arc_data(path: Path | str, wavenumbers, intensities, fmt: str = "%.8f") -> None:
    """以两列文本格式写出一条光谱，并自动创建父目录。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(target, np.column_stack([wavenumbers, intensities]), fmt=[fmt, fmt])


def is_hidden_dir_name(name: str) -> bool:
    """判断目录名是否应跳过：隐藏目录（如 .ipynb_checkpoints）或 __pycache__ 一类。"""
    return name.startswith(".") or name.startswith("__")


def iter_arc_data_paths(root: Path | str, *, recursive: bool = False) -> Iterator[Path]:
    """按磁盘顺序产出目录下的光谱文件路径；recursive 时遍历整棵子树。"""
    base = Path(root)
    if not base.is_dir():
        return
    if recursive:
        for current, directory_names, file_names in os.walk(os.fspath(base)):
            directory_names[:] = sorted(
                name for name in directory_names if not is_hidden_dir_name(name)
            )
            for name in sorted(file_names):
                if is_arc_data_name(name):
                    yield Path(current) / name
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
    return sum(1 for _ in iter_arc_data_paths(root, recursive=recursive))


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
