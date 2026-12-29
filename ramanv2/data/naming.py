"""文件夹前缀解析与数据目录保留名。"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path


PIPELINE_DIR_NAME = ".raman_pipeline"
# 流水线自身维护、不是光谱来源的目录。
PIPELINE_RESERVED_FOLDER_NAMES = frozenset({"shift", "delete", PIPELINE_DIR_NAME})
# 校准球目录名；参与清洗与归档，但不进入训练集。
BEAD_FOLDER_NAME = "小球"
NON_TRAINING_FOLDER_NAMES = frozenset({BEAD_FOLDER_NAME})
SPECIAL_FOLDER_NAMES = PIPELINE_RESERVED_FOLDER_NAMES | NON_TRAINING_FOLDER_NAMES

MANUAL_DELETE_RELATIVE = Path("delete") / "manual"
FOLDER_DELETE_RELATIVE = Path("delete") / "folder_delete"
ANALYSIS_DELETE_RELATIVE = Path("analysis_delete")

CANONICAL_FOLDER_PATTERN = re.compile(r"^([A-Za-z]+)(\d{8})_(\d+)$")
DATE_PATTERN = re.compile(r"^\d{8}$")
_TRAIN_SOURCE_PATTERN = re.compile(r"^(([a-z]+)\d{8}(?:_\d+)?)_(.+)$", re.IGNORECASE)
_MEASUREMENT_PATTERN = re.compile(r"^([a-z]+)(\d+)(?=[_-]|$)", re.IGNORECASE)


def is_date_name(name: str) -> bool:
    """判断目录名是否为八位日期。"""
    return bool(DATE_PATTERN.fullmatch(str(name)))


def is_2019_spectrum(path: Path | str) -> bool:
    """从 init 来源夹、日期/样本目录或导出谱的来源前缀判断采集年。"""
    sample = Path(path)
    folder = sample.parent
    if folder.name == "shift_data":
        folder = folder.parent
    match = CANONICAL_FOLDER_PATTERN.fullmatch(folder.name)
    if match:
        return match[2].startswith("2019")
    if is_date_name(folder.parent.name):
        return folder.parent.name.startswith("2019")
    source, _ = parse_training_source(sample, fallback_to_parent_enable=False)
    return bool(re.match(r"^[a-z]+2019", source))


def parse_folder_prefix(name: str, uppercase_enable: bool = False) -> str:
    """解析目录开头的字母前缀；无字母前缀时返回完整名称。"""
    text = str(name)
    match = re.match(r"[A-Za-z]+", text)
    prefix = match.group(0) if match else text
    return prefix.upper() if uppercase_enable else prefix


# 每轮 Mixup 和 SupCon 都会重复解析相同路径。结果只取决于名称，不缓存文件内容。
@lru_cache(maxsize=16384)
def parse_training_source(path: Path | str, *, fallback_to_parent_enable: bool = True) -> tuple[str, str]:
    """恢复来源和测量编号。目录回退仅用于分组，关闭后未知来源返回空串。"""
    sample = Path(path)
    match = _TRAIN_SOURCE_PATTERN.fullmatch(sample.stem)
    fallback = str(sample.parent) if fallback_to_parent_enable else ""
    source, class_code, name = match.groups() if match else (fallback, "", sample.stem)
    measurement = _MEASUREMENT_PATTERN.match(name)
    if measurement and measurement[1].casefold() in ("cell", class_code.casefold()):
        name = f"{measurement[1]}{int(measurement[2])}"
    return source.casefold(), name.casefold()
