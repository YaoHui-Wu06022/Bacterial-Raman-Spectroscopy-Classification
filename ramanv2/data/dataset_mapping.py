"""从显式分类 JSON 或目录前缀读取数据集标签映射。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from ramanv2.data.naming import SPECIAL_FOLDER_NAMES, parse_folder_prefix


MAPPING_VERSION = 3


@dataclass(frozen=True)
class DatasetMapping:
    """前缀到各层级取值的只读映射。"""

    levels: tuple[str, ...]
    prefix_level: str
    grouping_key: str
    rows: Mapping[str, Mapping[str, str]]
    labels: Mapping[str, str] = field(default_factory=dict)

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
        payload = {
            "version": MAPPING_VERSION,
            "levels": list(self.levels),
            "prefix_level": self.prefix_level,
            "grouping_key": self.grouping_key,
            "rows": {prefix: dict(values) for prefix, values in self.rows.items()},
        }
        if self.labels:
            payload["labels"] = dict(self.labels)
        return payload

    @classmethod
    def from_payload(cls, payload: object) -> "DatasetMapping":
        if not isinstance(payload, dict):
            raise ValueError("dataset_mapping 必须是 JSON 对象")
        if payload.get("version") != MAPPING_VERSION:
            raise ValueError(f"不支持的映射版本：{payload.get('version')}")
        levels = payload.get("levels")
        if not isinstance(levels, list) or any(not isinstance(name, str) or not name.strip() for name in levels):
            raise ValueError("映射 levels 必须是非空层级名的列表")
        labels = payload.get("labels", {})
        if not isinstance(labels, dict) or any(
            name not in levels or not isinstance(label, str) or not label.strip()
            for name, label in labels.items()
        ):
            raise ValueError("映射 labels 必须使用已定义的层级名和非空显示名")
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
            labels={name: label.strip() for name, label in labels.items()},
        )

def resolve_taxonomy_path(taxonomy: object, dataset_dir: Path | str) -> Path | None:
    """解析 dataset.json 指向的分类文件。"""
    if taxonomy is None:
        return None
    if not isinstance(taxonomy, str):
        raise ValueError("dataset.json.taxonomy 必须是 JSON 文件的相对路径")
    relative_path = Path(taxonomy.strip())
    root = Path(dataset_dir).resolve()
    path = (root / relative_path).resolve()
    if relative_path.is_absolute() or relative_path.suffix.lower() != ".json" or root not in path.parents:
        raise ValueError(f"dataset.json.taxonomy 必须是数据集目录内的相对 JSON 路径：{taxonomy!r}")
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


__all__ = [
    "DatasetMapping",
    "MAPPING_VERSION",
    "from_folder_prefix",
    "resolve_taxonomy_path",
]
