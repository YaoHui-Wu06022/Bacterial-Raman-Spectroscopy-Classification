"""数据集业务层级及实验快照中的层级表示。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from ramanv2.core.label_schema import FLAT_LABEL_SCHEMA, HIERARCHY_LABEL_SCHEMA
from ramanv2.data.naming import parse_folder_prefix


HIERARCHY_VERSION = 1
DEFAULT_FLAT_LEVEL_NAMES = ("类别",)
DEFAULT_HIERARCHY_LEVEL_NAMES = ("top", "类别")


def default_level_display_names(level_count: int) -> tuple[str, ...]:
    """返回单层或双层数据集的默认层级显示名。"""
    if level_count == 1:
        return DEFAULT_FLAT_LEVEL_NAMES
    if level_count == 2:
        return DEFAULT_HIERARCHY_LEVEL_NAMES
    return tuple(f"level_{index + 1}" for index in range(level_count))


@dataclass(frozen=True)
class HierarchyLevel:
    """一个业务层级；directory=True 的层级会生成 init 父目录。"""

    name: str
    display_name: str
    directory: bool = False

    @classmethod
    def from_payload(cls, payload: Any) -> "HierarchyLevel":
        if not isinstance(payload, Mapping):
            raise ValueError("层级定义必须是 JSON 对象")
        name = str(payload.get("name", "")).strip()
        if not name.startswith("level_") or not name.removeprefix("level_").isdigit():
            raise ValueError(f"层级名称必须形如 level_1：{name!r}")
        display_name = str(payload.get("display_name", "")).strip() or name
        return cls(name=name, display_name=display_name, directory=bool(payload.get("directory", False)))

    def to_payload(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "directory": self.directory,
        }


@dataclass(frozen=True)
class HierarchySpec:
    """显式层级映射；缺失配置时通过 :meth:`flat` 退化为平展。"""

    levels: tuple[HierarchyLevel, ...]
    mappings: Mapping[str, Mapping[str, str]]
    version: int = HIERARCHY_VERSION
    explicit: bool = False
    source_keys: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.levels:
            raise ValueError("层级配置至少需要一个层级")
        names = [level.name for level in self.levels]
        if len(names) != len(set(names)):
            raise ValueError(f"层级名称重复：{names}")
        expected = [f"level_{index + 1}" for index in range(len(names))]
        if names != expected:
            raise ValueError(f"层级必须从 level_1 连续编号：{names}")
        directory_flags = [level.directory for level in self.levels]
        if any(directory_flags) and directory_flags != sorted(directory_flags, reverse=True):
            raise ValueError("directory 层级必须排在非 directory 层级之前")
        unknown = set(self.mappings) - set(names)
        if unknown:
            raise ValueError(f"映射包含未定义层级：{sorted(unknown)}")
        for level_name, mapping in self.mappings.items():
            if not isinstance(mapping, Mapping):
                raise ValueError(f"{level_name} 的映射必须是对象")
            for prefix in mapping:
                if str(prefix) != str(prefix).upper():
                    raise ValueError(f"映射前缀必须大写：{prefix!r}")

    @classmethod
    def flat(cls, display_name: str = DEFAULT_FLAT_LEVEL_NAMES[0]) -> "HierarchySpec":
        """无 taxonomy 时的默认单层：按来源前缀生成父目录。"""
        label = str(display_name).strip() or DEFAULT_FLAT_LEVEL_NAMES[0]
        return cls(
            levels=(HierarchyLevel("level_1", label, directory=True),),
            mappings={},
        )

    @classmethod
    def from_payload(cls, payload: Any) -> "HierarchySpec":
        if not isinstance(payload, Mapping):
            raise ValueError("hierarchy.json 必须是 JSON 对象")
        version = int(payload.get("version", HIERARCHY_VERSION))
        if version != HIERARCHY_VERSION:
            raise ValueError(f"hierarchy.json 版本必须为 {HIERARCHY_VERSION}")
        raw_levels = payload.get("levels")
        if not isinstance(raw_levels, list) or not raw_levels:
            raise ValueError("hierarchy.json 必须包含非空 levels 列表")
        levels = tuple(HierarchyLevel.from_payload(item) for item in raw_levels)
        raw_mappings = payload.get("mappings", {})
        if not isinstance(raw_mappings, Mapping):
            raise ValueError("hierarchy.json.mappings 必须是对象")
        mappings = {
            str(level_name): {
                str(prefix).upper(): str(value)
                for prefix, value in mapping.items()
            }
            for level_name, mapping in raw_mappings.items()
            if isinstance(mapping, Mapping)
        }
        return cls(levels=levels, mappings=mappings, explicit=True)

    @property
    def is_flat(self) -> bool:
        return not self.explicit

    @property
    def label_schema(self) -> str:
        return FLAT_LABEL_SCHEMA if self.is_flat else HIERARCHY_LABEL_SCHEMA

    @property
    def directory_levels(self) -> tuple[HierarchyLevel, ...]:
        return tuple(level for level in self.levels if level.directory)

    @property
    def level_names(self) -> tuple[str, ...]:
        return tuple(level.name for level in self.levels)

    @property
    def directory_depth(self) -> int:
        return len(self.directory_levels)

    def resolve_values(self, group_name: str, *, strict_directory: bool = True) -> dict[str, str]:
        """按来源文件夹前缀解析各层级取值；显式目录层级缺失映射时默认报错。"""
        raw_prefix = parse_folder_prefix(group_name)
        prefix = raw_prefix.upper()
        values: dict[str, str] = {}
        for level in self.levels:
            value = self._lookup(level.name, prefix)
            if value is None:
                if level.directory and self.mappings and strict_directory:
                    raise ValueError(f"层级 {level.name} 未映射来源前缀：{group_name} ({prefix})")
                value = raw_prefix if level.directory else prefix
            values[level.name] = value
        return values

    def init_relative_dir(self, group_name: str) -> Path:
        """init 中的父目录路径；组文件夹由调用方追加。"""
        values = self.resolve_values(group_name)
        parts = [values[level.name] for level in self.directory_levels]
        return Path(*parts) if parts else Path(".")

    def init_class_relative(self, relative_dir: Path, leaf_name: str) -> Path:
        """从 init 叶子相对目录还原 train 类别路径。"""
        directory_parts = tuple(relative_dir.parts[: self.directory_depth])
        values = self.resolve_values(leaf_name)
        extra = [values[level.name] for level in self.levels if not level.directory]
        parts = [*directory_parts, *extra]
        return Path(*parts) if parts else Path(".")

    def expected_label(self, group_name: str, level_name: str) -> str:
        """返回测试文件夹在指定层级的完整类别键。"""
        if level_name not in self.level_names:
            raise ValueError(f"未知层级：{level_name}")
        values = self.resolve_values(group_name)
        level_index = self.level_names.index(level_name)
        return "/".join(values[self.level_names[index]] for index in range(level_index + 1))

    def to_payload(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "levels": [level.to_payload() for level in self.levels],
            "mappings": {
                level_name: dict(sorted(mapping.items()))
                for level_name, mapping in sorted(self.mappings.items())
            },
        }

    def signature(self) -> str:
        text = json.dumps(self.to_payload(), ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _lookup(self, level_name: str, prefix: str) -> str | None:
        mapping = self.mappings.get(level_name, {})
        if prefix in mapping:
            return mapping[prefix]
        for key in sorted(mapping, key=len, reverse=True):
            if prefix.startswith(key):
                return mapping[key]
        return None


def build_projected_hierarchy(
    mapping: Any,
    level_keys: list[str] | tuple[str, ...],
    directory_keys: list[str] | tuple[str, ...],
    display_names: Mapping[str, str] | None = None,
) -> HierarchySpec:
    """由通用前缀表投影出业务层级；目录层必须位于层级前缀。"""
    keys = tuple(str(key) for key in level_keys)
    if not keys:
        raise ValueError("层级投影不能为空")
    directories = tuple(str(key) for key in directory_keys)
    if directories and keys[: len(directories)] != directories:
        raise ValueError(f"目录层级必须位于层级前缀：{directories} / {keys}")
    labels = dict(display_names or {})
    defaults = default_level_display_names(len(keys))
    levels = tuple(
        HierarchyLevel(
            name=f"level_{index + 1}",
            display_name=str(labels.get(key, "")).strip() or defaults[index],
            directory=index < len(directories),
        )
        for index, key in enumerate(keys)
    )
    mappings = {
        level.name: mapping.prefix_values(key)
        for level, key in zip(levels, keys)
    }
    return HierarchySpec(
        levels=levels,
        mappings=mappings,
        explicit=True,
        source_keys={level.name: key for level, key in zip(levels, keys)},
    )


def build_class_prefix_map(meta: Mapping[str, Any]) -> dict[str, str]:
    """从完整类别名重建唯一前缀，再应用训练时保存的别名。"""
    classes: dict[str, str] = {}
    ambiguous: set[str] = set()
    for name in meta["class_names"]:
        prefix = name.rsplit("/", 1)[-1].upper()
        if prefix in classes:
            ambiguous.add(prefix)
        else:
            classes[prefix] = name
    for prefix in ambiguous:
        del classes[prefix]
    classes.update(meta.get("prefix_aliases", {}))
    return classes


def resolve_hierarchy_from_meta(meta: Mapping[str, Any]) -> HierarchySpec:
    """根据实验保存的层级、完整类别名及别名重建数据索引所需映射。"""
    levels = tuple(HierarchyLevel.from_payload(item) for item in meta["levels"])
    mappings: dict[str, dict[str, str]] = {}
    if meta["label_schema"] == HIERARCHY_LABEL_SCHEMA or meta.get("prefix_aliases"):
        labels = {prefix: name.split("/") for prefix, name in build_class_prefix_map(meta).items()}
        mappings = {
            level.name: {prefix: parts[index] for prefix, parts in labels.items()}
            for index, level in enumerate(levels)
        }
    return HierarchySpec(
        levels=levels,
        mappings=mappings,
        explicit=meta["label_schema"] == HIERARCHY_LABEL_SCHEMA,
    )
