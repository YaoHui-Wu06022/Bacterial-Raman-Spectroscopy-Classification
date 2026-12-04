"""从显式分类 JSON 或目录前缀读取数据集标签映射。"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ramanv2.common.file_ops import read_json, write_json
from ramanv2.data.naming import SPECIAL_FOLDER_NAMES, parse_folder_prefix


MAPPING_VERSION = 3
MAPPING_FILE_NAME = "dataset_mapping.json"


@dataclass(frozen=True)
class DatasetMapping:
    """前缀到各层级取值的只读映射。"""

    levels: tuple[str, ...]
    prefix_level: str
    grouping_key: str
    rows: Mapping[str, Mapping[str, str]]

    def __post_init__(self) -> None:
        if not self.levels:
            raise ValueError("映射至少需要一个层级")
        if len(self.levels) != len(set(self.levels)):
            raise ValueError(f"映射层级重复：{self.levels}")
        if self.prefix_level not in self.levels:
            raise ValueError(f"前缀层级不在层级列表中：{self.prefix_level}")
        if self.grouping_key not in self.levels:
            raise ValueError(f"分组层级不在层级列表中：{self.grouping_key}")
        if not self.rows:
            raise ValueError("映射没有任何前缀")
        for prefix, values in self.rows.items():
            if not prefix:
                raise ValueError("映射包含空前缀")
            missing = [name for name in self.levels if not str(values.get(name, "")).strip()]
            if missing:
                raise ValueError(f"前缀 {prefix} 缺少层级取值：{missing}")

    @property
    def genera(self) -> dict[str, tuple[str, ...]]:
        """按分组层级聚合前缀。"""
        grouped: dict[str, list[str]] = {}
        for prefix, values in self.rows.items():
            grouped.setdefault(values[self.grouping_key], []).append(prefix)
        return {name: tuple(prefixes) for name, prefixes in grouped.items()}

    def prefix_to_group(self) -> dict[str, str]:
        """返回前缀到分组层级的反查表。"""
        return {
            prefix: values[self.grouping_key]
            for prefix, values in self.rows.items()
        }

    def prefix_values(self, level_name: str) -> dict[str, str]:
        """返回指定层级的前缀到取值表。"""
        if level_name not in self.levels:
            raise ValueError(f"未知层级：{level_name}")
        return {
            prefix: values[level_name]
            for prefix, values in self.rows.items()
        }

    def to_payload(self) -> dict[str, object]:
        return {
            "version": MAPPING_VERSION,
            "levels": list(self.levels),
            "prefix_level": self.prefix_level,
            "grouping_key": self.grouping_key,
            "rows": {prefix: dict(values) for prefix, values in self.rows.items()},
        }

    @classmethod
    def from_payload(cls, payload: object) -> "DatasetMapping":
        if not isinstance(payload, dict):
            raise ValueError("dataset_mapping 必须是 JSON 对象")
        if payload.get("version") != MAPPING_VERSION:
            raise ValueError(f"不支持的映射版本：{payload.get('version')}")
        levels = payload.get("levels")
        if not isinstance(levels, list) or any(not isinstance(name, str) or not name.strip() for name in levels):
            raise ValueError("映射 levels 必须是非空层级名的列表")
        rows_payload = payload.get("rows")
        if not isinstance(rows_payload, dict):
            raise ValueError("dataset_mapping 必须包含 rows")
        rows = {}
        for prefix, values in rows_payload.items():
            normalized = str(prefix).strip().upper()
            if normalized in rows:
                raise ValueError(f"规范前缀重复：{normalized}")
            if not isinstance(values, dict) or any(not isinstance(value, str) for value in values.values()):
                raise ValueError(f"前缀 {prefix} 的层级取值必须是字符串对象")
            rows[normalized] = {name: value.strip() for name, value in values.items()}
        return cls(
            levels=tuple(name.strip() for name in levels),
            prefix_level=str(payload.get("prefix_level", "")),
            grouping_key=str(payload.get("grouping_key", "")),
            rows=rows,
        )

def resolve_taxonomy_path(
    label_source: Mapping[str, object], dataset_dir: Path | str,
) -> Path | None:
    """解析数据集内的显式分类 JSON，供映射加载与打包共用。"""
    if str(label_source.get("kind", "")).strip().lower() != "json":
        return None
    file_name = str(label_source.get("file", "")).strip()
    relative_path = Path(file_name)
    root = Path(dataset_dir).resolve()
    path = (root / relative_path).resolve()
    if relative_path.is_absolute() or relative_path.suffix.lower() != ".json" or root not in path.parents:
        raise ValueError(f"label_source.file 必须是数据集目录内的相对 JSON 路径：{file_name!r}")
    return path


def from_folder_prefix(
    root: Path | str,
    level_name: str,
    *,
    label_root: Path | str | None = None,
) -> DatasetMapping:
    """从目录前缀构建单层映射；用于没有分类表的扁平数据集。"""
    root_path = Path(root).resolve()
    if not root_path.is_dir():
        raise FileNotFoundError(f"前缀来源目录不存在：{root_path}")
    date_dirs = sorted(
        path
        for path in root_path.iterdir()
        if path.is_dir() and path.name.isdigit() and len(path.name) == 8
    )
    source_dirs: list[Path] = []
    if date_dirs:
        for date_dir in date_dirs:
            source_dirs.extend(
                folder
                for folder in sorted(date_dir.iterdir())
                if folder.is_dir()
            )
    else:
        source_dirs = sorted(path for path in root_path.iterdir() if path.is_dir())
    prefixes: list[str] = []
    for folder in source_dirs:
        if folder.name in SPECIAL_FOLDER_NAMES or folder.name.startswith("."):
            continue
        prefix = parse_folder_prefix(folder.name, uppercase_enable=True)
        if prefix and prefix not in prefixes:
            prefixes.append(prefix)
    if not prefixes:
        raise RuntimeError(f"目录中没有可识别的前缀：{root_path}")
    label_by_prefix: dict[str, str] = {}
    if label_root is not None and Path(label_root).is_dir():
        label_by_prefix = {
            path.name.upper(): path.name
            for path in Path(label_root).iterdir()
            if path.is_dir() and not path.name.startswith(".")
        }
    rows = {
        prefix: {level_name: label_by_prefix.get(prefix, prefix)}
        for prefix in prefixes
    }
    return DatasetMapping(
        levels=(level_name,),
        prefix_level=level_name,
        grouping_key=level_name,
        rows=rows,
    )


def ensure_dataset_mapping(
    label_source: Mapping[str, object],
    dataset_dir: Path | str,
    target_path: Path | str,
    *,
    raw_dir_name: str | None = None,
) -> DatasetMapping:
    """读取显式分类映射，或生成目录前缀映射及缓存。"""
    dataset_root = Path(dataset_dir).resolve()
    taxonomy = resolve_taxonomy_path(label_source, dataset_root)
    if taxonomy is not None:
        return DatasetMapping.from_payload(read_json(taxonomy))

    kind = str(label_source.get("kind", "")).strip().lower()
    if kind != "folder_prefix":
        raise ValueError(f"未知 label_source.kind：{kind!r}")

    target = Path(target_path).resolve()
    label_root = dataset_root / "init"
    source_root = dataset_root / str(label_source.get("root", "cosmic_data")).strip()
    if not source_root.is_dir() and raw_dir_name:
        source_root = dataset_root / raw_dir_name
    if not source_root.is_dir():
        source_root = label_root
    if not source_root.is_dir():
        cached = _load_cached_mapping(target, label_source)
        if cached is not None:
            return cached
        raise FileNotFoundError(f"缺少映射来源，且没有可用缓存：{target}")

    tracked_dirs = [source_root, label_root, *source_root.iterdir()]
    source_stamp = {str(path): path.stat().st_mtime_ns for path in tracked_dirs if path.is_dir()}
    cached = _load_cached_mapping(target, label_source, source_stamp)
    if cached is not None:
        return cached

    levels = label_source.get("levels")
    if not isinstance(levels, Mapping):
        raise ValueError("label_source.levels 必须是对象")
    prefix_level = str(label_source.get("prefix_level", "")).strip()
    mapping = from_folder_prefix(source_root, prefix_level, label_root=label_root)
    payload = mapping.to_payload()
    payload["config"] = _mapping_config_payload(label_source)
    payload["source_stamp"] = source_stamp
    write_json(target, payload)
    return mapping


def _mapping_config_payload(
    label_source: Mapping[str, object],
) -> dict[str, object]:
    """生成映射缓存的配置签名，配置变化时强制重建。"""
    return {"label_source": dict(label_source)}


def _load_cached_mapping(
    target: Path,
    label_source: Mapping[str, object],
    source_stamp: dict[str, int] | None = None,
) -> DatasetMapping | None:
    """读取与当前配置一致的映射缓存；缺失或不兼容时返回 None。"""
    if not target.is_file():
        return None
    try:
        cached_payload = read_json(target)
        if cached_payload.get("config") == _mapping_config_payload(label_source) and (
            source_stamp is None or cached_payload.get("source_stamp") == source_stamp
        ):
            return DatasetMapping.from_payload(cached_payload)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return None


__all__ = [
    "DatasetMapping",
    "MAPPING_FILE_NAME",
    "MAPPING_VERSION",
    "ensure_dataset_mapping",
    "from_folder_prefix",
    "resolve_taxonomy_path",
]
