"""评估与推理共用的模型槽位路径解析。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ramanv2.common.file_ops import read_json, write_json
from ramanv2.core.label_schema import validate_label_schema
from ramanv2.common.paths import build_natural_key
from ramanv2.experiments.snapshot import SHARED_CONFIG_NAME, resolve_experiment_dir
from ramanv2.experiments.run_context import (
    ANALYSIS_RESULT_DIR_NAME,
    BASELINE_TEST_RESULT_DIR_NAME,
    BASELINE_VAL_RESULT_DIR_NAME,
    HIERARCHY_META_FILE_NAME,
    LEVEL_SUMMARY_DIR_NAME,
    TEST_RESULT_DIR_NAME,
    TRAIN_SPLIT_FILE_NAME,
    VAL_RESULT_DIR_NAME,
    VALIDATION_SPLIT_FILE_NAME,
)


LEVEL_DIR_PATTERN = re.compile(r"^level_\d+$")
_PARENT_SLOT_PATTERN = re.compile(r"^level_\d+_\d+$")


def find_level_dirs(experiment_dir: Path | str) -> tuple[Path, ...]:
    """按自然顺序列出实验目录中的业务层级。"""
    root = Path(experiment_dir)
    if not root.is_dir():
        return ()
    return tuple(sorted(
        (path for path in root.iterdir() if path.is_dir() and LEVEL_DIR_PATTERN.fullmatch(path.name)),
        key=lambda path: build_natural_key(path.name),
    ))


def find_experiment_dirs(experiment_parent: Path | str, *, for_results: bool = False) -> tuple[Path, ...]:
    """递归发现实验。查看已有报告时允许缺少权重或切分快照。"""
    root = Path(experiment_parent)
    experiments = []
    for manifest in root.rglob(HIERARCHY_META_FILE_NAME):
        path = manifest.parent
        if for_results and (
            find_result_runs(path)
            or any((item / LEVEL_SUMMARY_DIR_NAME).is_dir() for item in find_level_dirs(path))
        ):
            experiments.append(path.resolve())
            continue
        try:
            meta = load_hierarchy_meta(manifest)
        except (OSError, ValueError, TypeError, KeyError):
            continue
        if not meta or not (path / SHARED_CONFIG_NAME).is_file():
            continue
        models = meta.get("level_models") or {}
        if entry_model_exists(path, models.get(resolve_global_level(meta))):
            experiments.append(path.resolve())
    return tuple(sorted(experiments, key=lambda path: build_natural_key(path.as_posix()), reverse=True))


def find_result_runs(experiment_dir: Path | str) -> tuple[Path, ...]:
    """查找含已有报告的主模型目录或旧归档目录。"""
    reports = (
        VAL_RESULT_DIR_NAME, TEST_RESULT_DIR_NAME, BASELINE_VAL_RESULT_DIR_NAME,
        BASELINE_TEST_RESULT_DIR_NAME, ANALYSIS_RESULT_DIR_NAME,
    )
    runs = [Path(experiment_dir)]
    for level_dir in find_level_dirs(experiment_dir):
        runs.append(level_dir)
        runs.extend(path for path in sorted(level_dir.iterdir()) if _PARENT_SLOT_PATTERN.fullmatch(path.name))
    return tuple(run_dir for run_dir in runs if any((run_dir / name).is_dir() for name in reports))


def can_recompute_results(experiment_dir: Path) -> bool:
    """重算验证和归因时需要实验快照及原始切分。"""
    return all(
        (experiment_dir / name).is_file()
        for name in (SHARED_CONFIG_NAME, TRAIN_SPLIT_FILE_NAME, VALIDATION_SPLIT_FILE_NAME)
    )


def resolve_entry_path(
    experiment_dir: Path,
    entry: Mapping[str, Any],
    key: str,
) -> Path:
    """将模型条目中的相对或绝对路径解析为绝对路径。"""
    value = entry.get(key)
    if not value:
        raise FileNotFoundError(f"模型条目缺少 {key}")
    path = Path(value)
    return path.resolve() if path.is_absolute() else (experiment_dir / path).resolve()


def has_model_path(entry: Any) -> bool:
    """判断模型槽位是否已经训练并记录了模型文件。"""
    return isinstance(entry, Mapping) and bool(entry.get("model_path"))


def resolve_global_level(meta: Mapping[str, Any]) -> str | None:
    """返回已登记的末层模型所在层级。"""
    levels = meta.get("head_names") or []
    models = meta.get("level_models") or {}
    return levels[-1] if levels and has_model_path(models.get(levels[-1])) else None


@dataclass(frozen=True)
class RunEntry:
    """层级元数据中的一个明确模型槽位。"""

    level_name: str
    values: Mapping[str, Any]
    run_dir: Path


@dataclass(frozen=True)
class ParentLabels:
    """双层全局模型的父类名称和按末层类别 ID 排列的父类索引。"""

    level_name: str
    class_names: tuple[str, ...]
    child_to_parent: tuple[int, ...]


def resolve_parent_labels(
    meta: Mapping[str, Any], level_name: str,
) -> ParentLabels | None:
    """从实验标签清单解析末层全局模型的父类关系，并验证类别分区。"""
    levels = meta.get("head_names") or []
    if len(levels) != 2 or level_name != levels[-1]:
        return None
    parent_level = levels[0]
    class_names = meta["class_names_by_level"]
    parents = tuple(class_names[parent_level])
    child_to_parent = [-1] * len(class_names[level_name])
    groups = meta["parent_to_children"][level_name]
    if set(groups) != {str(index) for index in range(len(parents))}:
        raise ValueError("属种映射必须覆盖所有上层类别")
    for parent, children in groups.items():
        if not children:
            raise ValueError("每个上层类别必须有末层类别")
        for child in children:
            if not 0 <= child < len(child_to_parent) or child_to_parent[child] != -1:
                raise ValueError("每个末层类别必须恰好归属一个上层类别")
            child_to_parent[child] = int(parent)
    if not parents or -1 in child_to_parent:
        raise ValueError("每个末层类别必须恰好归属一个上层类别")
    return ParentLabels(parent_level, parents, tuple(child_to_parent))


def find_run_entry(experiment_dir: Path, meta: Mapping[str, Any], run_dir: Path | str) -> RunEntry:
    """从实验根或旧模型目录定位全局模型。"""
    target = Path(run_dir).resolve()
    level = resolve_global_level(meta)
    if level is not None:
        entry = meta["level_models"][level]
        model_dir = resolve_entry_path(experiment_dir, entry, "run_dir")
        if target in (experiment_dir, model_dir):
            return RunEntry(level, entry, model_dir)
    raise FileNotFoundError(f"目录不是已登记的末层全局模型槽位：{target}")


def resolve_slot_level(source_dir: Path | str) -> str:
    """读取实验清单并定位指定槽位的层级与父类索引。"""
    experiment_dir = resolve_experiment_dir(source_dir)
    meta_path = experiment_dir / HIERARCHY_META_FILE_NAME
    meta = load_hierarchy_meta(meta_path)
    if meta is None:
        raise FileNotFoundError(f"缺少实验层级清单：{meta_path}")
    entry = find_run_entry(experiment_dir, meta, source_dir)
    return entry.level_name


def entry_model_exists(experiment_dir: Path, entry: Any) -> bool:
    """校验已登记槽位的权重文件是否存在。"""
    return has_model_path(entry) and resolve_entry_path(experiment_dir, entry, "model_path").is_file()


def assert_hierarchy_compatible(existing_meta: Mapping[str, Any], current_meta: Mapping[str, Any]) -> None:
    """保证补训练、评估和元数据合并不会改变分类头对应的标签顺序。"""
    validate_label_schema(existing_meta)
    for key in ("head_names", "class_names_by_level", "parent_to_children"):
        if existing_meta.get(key) != current_meta.get(key):
            raise ValueError(f"实验标签空间不一致：{key}，请使用新实验目录。")


def load_hierarchy_meta(path: Path | str) -> dict[str, Any] | None:
    """读取已有层级元数据；路径不存在时返回 ``None``。"""
    target = Path(path)
    if not target.is_file():
        return None
    meta = read_json(target)
    if not isinstance(meta, dict):
        raise ValueError(f"实验清单必须为 JSON 对象：{target}")
    validate_label_schema(meta)
    return meta


def build_hierarchy_entry(
    run_dir: Path | str | None,
    model_path: Path | str | None,
    *,
    log_path: Path | str | None = None,
    trained_at: str | None = None,
) -> dict[str, Any]:
    """构建一个全局模型的槽位条目。"""
    entry: dict[str, Any] = {
        "run_dir": None if run_dir is None else str(run_dir),
        "model_path": None if model_path is None else str(model_path),
    }
    if log_path is not None:
        entry["log_path"] = str(log_path)
    if trained_at is not None:
        entry["trained_at"] = trained_at
    return entry


def build_hierarchy_meta(
    head_names: list[str],
    class_names_by_level: dict[str, list[str]],
    parent_to_children: dict[str, dict[str, list[int]]],
    level_models: dict[str, dict[str, Any]],
    *,
    label_schema: str,
    hierarchy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """构建 ``hierarchy_meta.json`` 的完整可读取内容。

    显式层级配置随实验保存，推理与评估无需再依赖运行时数据集目录。
    """
    return {
        "label_schema": label_schema,
        "hierarchy": dict(hierarchy) if hierarchy is not None else None,
        "head_names": list(head_names),
        "class_names_by_level": class_names_by_level,
        "parent_to_children": parent_to_children,
        "level_models": level_models,
    }


def write_hierarchy_meta(path: Path | str, meta: dict[str, Any]) -> None:
    """以缩进 JSON 写入完整层级元数据文件。"""
    write_json(path, meta)
