"""单模型实验清单、类别索引和固定产物位置。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ramanv2.common.file_ops import read_json, write_json
from ramanv2.common.paths import build_natural_key
from ramanv2.core.label_schema import FLAT_LABEL_SCHEMA, validate_label_schema
from ramanv2.data.hierarchy_spec import HierarchySpec, resolve_hierarchy_from_meta
from ramanv2.experiments.run_context import (
    ANALYSIS_RESULT_DIR_NAME,
    BASELINE_TEST_RESULT_DIR_NAME,
    BASELINE_VAL_RESULT_DIR_NAME,
    HIERARCHY_META_FILE_NAME,
    INFERENCE_RESULT_DIR_NAME,
    MODEL_FILE_NAME,
    TEST_RESULT_DIR_NAME,
    TRAIN_SPLIT_FILE_NAME,
    VAL_RESULT_DIR_NAME,
    VALIDATION_SPLIT_FILE_NAME,
)
from ramanv2.experiments.snapshot import SHARED_CONFIG_NAME


@dataclass(frozen=True)
class RunEntry:
    """完成训练的末层模型及其固定位置。"""

    level_name: str
    run_dir: Path

    @property
    def model_path(self) -> Path:
        return self.run_dir / MODEL_FILE_NAME


@dataclass(frozen=True)
class ParentLabels:
    """按末层类别顺序记录对应的上层索引。"""

    level_name: str
    class_names: tuple[str, ...]
    child_to_parent: tuple[int, ...]


def build_hierarchy_meta(
    hierarchy: HierarchySpec, class_names: list[str], *, trained: bool = False,
) -> dict[str, Any]:
    """保存有序类别和标签配置，仅写入指向已训练类别的前缀别名。"""
    meta: dict[str, Any] = {
        "label_schema": hierarchy.label_schema,
        "trained": trained,
        "levels": [level.to_payload() for level in hierarchy.levels],
        "class_names": list(class_names),
    }
    aliases = {}
    trained_classes = set(class_names)
    level_names = hierarchy.level_names
    for prefix in hierarchy.mappings.get(level_names[-1], {}):
        values = [hierarchy.mappings.get(name, {}).get(prefix, "") for name in level_names]
        label = "/".join(values)
        if label in trained_classes and prefix != values[-1].upper():
            aliases[prefix] = label
    if aliases:
        meta["prefix_aliases"] = aliases
    return meta


def assert_hierarchy_compatible(existing_meta: Mapping[str, Any], current_meta: Mapping[str, Any]) -> None:
    """校验训练恢复与评估使用同一套标签及模型输出顺序。"""
    for key in ("label_schema", "levels", "class_names", "prefix_aliases"):
        default = {} if key == "prefix_aliases" else None
        if existing_meta.get(key, default) != current_meta.get(key, default):
            raise ValueError(f"实验标签空间不一致：{key}，请使用新实验目录。")


def load_hierarchy_meta(path: Path | str) -> dict[str, Any] | None:
    """读取并校验实验清单，分类输出顺序以 class_names 为准。"""
    target = Path(path)
    if not target.is_file():
        return None
    meta = read_json(target)
    if not isinstance(meta, dict):
        raise ValueError(f"实验清单必须为 JSON 对象：{target}")
    validate_label_schema(meta)
    levels = meta.get("levels")
    names = meta.get("class_names")
    if (
        not isinstance(meta.get("trained"), bool)
        or not isinstance(levels, list)
        or len(levels) not in (1, 2)
        or not isinstance(names, list)
        or not names
    ):
        raise ValueError(f"实验清单格式无效，请使用当前格式：{target}")
    if len(levels) != 1 and meta["label_schema"] == FLAT_LABEL_SCHEMA:
        raise ValueError(f"单层标签清单必须只有一个类别层：{target}")
    class_names = set()
    for name in names:
        parts = name.split("/") if isinstance(name, str) else []
        if len(parts) != len(levels) or not all(part.strip() for part in parts) or name in class_names:
            raise ValueError(f"实验类名必须完整且唯一：{target}")
        class_names.add(name)
    aliases = meta.get("prefix_aliases", {})
    if not isinstance(aliases, dict) or any(
        not prefix or prefix != prefix.upper() or not isinstance(name, str) or name not in class_names
        for prefix, name in aliases.items()
    ):
        raise ValueError(f"实验前缀别名必须指向模型类别：{target}")
    resolve_hierarchy_from_meta(meta)
    return meta


def write_hierarchy_meta(path: Path | str, meta: dict[str, Any]) -> None:
    """原子发布实验清单。"""
    write_json(path, meta)


def resolve_parent_labels(meta: Mapping[str, Any], level_name: str) -> ParentLabels | None:
    """从完整种名按首次出现的顺序派生属索引。"""
    levels = meta["levels"]
    if len(levels) != 2 or level_name != levels[-1]["name"]:
        return None
    parents: dict[str, int] = {}
    child_to_parent = []
    for label in meta["class_names"]:
        parent = label.split("/", 1)[0]
        child_to_parent.append(parents.setdefault(parent, len(parents)))
    return ParentLabels(levels[0]["name"], tuple(parents), tuple(child_to_parent))


def resolve_global_level(meta: Mapping[str, Any]) -> str | None:
    """只返回完成训练的末层模型层名。"""
    return meta["levels"][-1]["name"] if meta.get("trained") is True else None


def find_run_entry(experiment_dir: Path, meta: Mapping[str, Any]) -> RunEntry:
    """定位实验根的模型，训练中途生成的权重不作为完成模型。"""
    level = resolve_global_level(meta)
    if level is None:
        raise ValueError(f"实验尚未完成训练：{experiment_dir}")
    entry = RunEntry(level, experiment_dir)
    if not entry.model_path.is_file():
        raise FileNotFoundError(f"实验缺少模型权重：{entry.model_path}")
    return entry


def resolve_slot_level(source_dir: Path | str) -> str:
    """读取实验根目录的模型层名。"""
    experiment_dir = Path(source_dir).resolve()
    meta_path = experiment_dir / HIERARCHY_META_FILE_NAME
    meta = load_hierarchy_meta(meta_path)
    if meta is None:
        raise FileNotFoundError(f"缺少实验清单：{meta_path}")
    return find_run_entry(experiment_dir, meta).level_name


def collect_experiment_dirs(experiment_parent: Path | str) -> tuple[tuple[Path, bool], ...]:
    """一次扫描返回可查看的实验及其推理可用性，跳过已识别实验的产物目录。"""
    reports = (
        VAL_RESULT_DIR_NAME, TEST_RESULT_DIR_NAME, BASELINE_VAL_RESULT_DIR_NAME,
        BASELINE_TEST_RESULT_DIR_NAME, ANALYSIS_RESULT_DIR_NAME,
    )
    generated_dirs = {*reports, INFERENCE_RESULT_DIR_NAME, "logs"}
    experiments: list[tuple[Path, bool]] = []
    for directory, children, files in os.walk(experiment_parent):
        if HIERARCHY_META_FILE_NAME not in files:
            continue
        children[:] = [name for name in children if name not in generated_dirs]
        path = Path(directory)
        manifest = path / HIERARCHY_META_FILE_NAME
        try:
            meta = load_hierarchy_meta(manifest)
        except (OSError, ValueError, TypeError, KeyError):
            continue
        if not meta or not meta["trained"]:
            continue
        inference_enable = (path / MODEL_FILE_NAME).is_file() and (path / SHARED_CONFIG_NAME).is_file()
        if inference_enable or any((path / name).is_dir() for name in reports):
            experiments.append((path.resolve(), inference_enable))
    return tuple(sorted(experiments, key=lambda item: build_natural_key(item[0].as_posix()), reverse=True))


def find_experiment_dirs(experiment_parent: Path | str, *, for_results: bool = False) -> tuple[Path, ...]:
    """发现已完成实验，结果页也接受仅含根目录报告的实验。"""
    return tuple(path for path, inference_enable in collect_experiment_dirs(experiment_parent)
                 if for_results or inference_enable)


def can_recompute_results(experiment_dir: Path) -> bool:
    """重算时需要权重、配置快照和原始切分。"""
    return all(
        (experiment_dir / name).is_file()
        for name in (MODEL_FILE_NAME, SHARED_CONFIG_NAME, TRAIN_SPLIT_FILE_NAME, VALIDATION_SPLIT_FILE_NAME)
    )
