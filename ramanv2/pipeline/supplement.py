"""把人工补充数据按文件夹发布到全量 init。
"""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ramanv2.data.arc_data import (
    count_arc_data,
    is_arc_data_name,
    list_arc_data_paths,
    read_arc_data,
)
from ramanv2.data.naming import CANONICAL_FOLDER_PATTERN, is_date_name, is_supplement_source_dir, parse_folder_prefix
from ramanv2.common.paths import build_natural_key
from ramanv2.pipeline.init_builder import build_full_init
from ramanv2.data.dataset_mapping import DatasetMapping
from ramanv2.data.hierarchy_spec import HierarchySpec
from ramanv2.data.datasets import DATASET_RESERVED_SUBDIR_NAMES, DatasetSpec, annotate_dataset_build
from ramanv2.pipeline.state import PipelineState, write_pipeline_state


@dataclass(frozen=True)
class SupplementGroup:
    """一个待写入 init 的补充文件夹。"""

    folder_name: str
    prefix: str
    genus: str
    source_dir: Path
    target_relative: Path
    file_count: int


@dataclass(frozen=True)
class SupplementPlan:
    """补充数据预检结果；errors 非空时禁止执行全量重建。"""

    groups: tuple[SupplementGroup, ...]
    errors: tuple[str, ...]
    unbacked_init_folders: tuple[str, ...]

    @property
    def file_count(self) -> int:
        return sum(group.file_count for group in self.groups)


def resolve_default_test_sources(
    configured: tuple[str, ...] | None,
    candidates: Sequence[str],
    supplement_plan: SupplementPlan | None = None,
) -> list[str]:
    """配置缺失时，每种至少 5 个来源才取倒数第 3 个；补充组只参与计数与排序。"""
    available = set(candidates)
    if configured is not None:
        return sorted(available.intersection(configured), key=build_natural_key)

    by_prefix: dict[str, set[str]] = defaultdict(set)
    for source in available:
        prefix = parse_folder_prefix(source.rsplit("/", 1)[-1], uppercase_enable=True)
        by_prefix[prefix].add(source)
    if supplement_plan is not None and not supplement_plan.errors:
        for group in supplement_plan.groups:
            name = group.folder_name
            suffix = name[len(group.prefix):]
            by_prefix[group.prefix].add(f"{suffix}/{name}" if is_date_name(suffix) else name)
    selected = {
        sorted(sources, key=build_natural_key)[-3]
        for sources in by_prefix.values()
        if len(sources) >= 5
    }
    return sorted(selected.intersection(available), key=build_natural_key)


def list_supplement_candidate_dirs(dataset_dir: Path | str) -> tuple[Path, ...]:
    """列出数据集根目录下除系统保留目录外的可选补充目录。"""
    root = Path(dataset_dir).resolve()
    if not root.is_dir():
        return ()
    candidates = [
        path
        for path in root.iterdir()
        if path.is_dir()
        and not path.name.startswith(".")
        and path.name.casefold() not in DATASET_RESERVED_SUBDIR_NAMES
    ]
    candidates.sort(key=lambda path: build_natural_key(path.name))
    return tuple(candidates)


def _normalize_supplement_roots(
    supplement_roots: Path | str | Sequence[Path | str] | None,
) -> tuple[Path, ...]:
    """规范化单目录或目录列表为去重后的有序路径元组。"""
    if supplement_roots is None:
        return ()
    if isinstance(supplement_roots, (Path, str)):
        raw_items: Sequence[Path | str] = (supplement_roots,)
    else:
        raw_items = supplement_roots
    normalized: list[Path] = []
    seen: set[Path] = set()
    for item in raw_items:
        resolved = Path(item).resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        normalized.append(resolved)
    return tuple(normalized)


def scan_supplement_plan(
    supplement_roots: Path | str | Sequence[Path | str] | None,
    init_root: Path | str,
    mapping: DatasetMapping | None,
    hierarchy: HierarchySpec | None = None,
) -> SupplementPlan:
    """扫描选定的补充目录并核对现有 init 中未被覆盖的直放组，不修改任何文件。"""
    roots = _normalize_supplement_roots(supplement_roots)
    init = Path(init_root)
    genera = mapping.genera if mapping is not None else {}
    flat = hierarchy is not None and hierarchy.is_flat
    prefix_to_genus = {
        str(prefix).upper(): str(genus)
        for genus, prefixes in genera.items()
        for prefix in prefixes
    }
    groups: list[SupplementGroup] = []
    errors: list[str] = []
    seen_targets: dict[str, str] = {}
    for root in roots:
        if not root.is_dir():
            errors.append(f"补充目录不存在：{root}")
            continue
        for folder in sorted(
            (path for path in root.iterdir() if is_supplement_source_dir(path)),
            key=lambda path: build_natural_key(path.name),
        ):
            # 预检只需要计数：单次 scandir 同时统计直接光谱与嵌套光谱，避免排序和二次遍历。
            direct_count = 0
            nested_count = 0
            with os.scandir(folder) as entries:
                for entry in entries:
                    if entry.is_dir():
                        nested_count += count_arc_data(Path(entry.path), recursive=True)
                    elif entry.is_file() and is_arc_data_name(entry.name):
                        direct_count += 1
            if nested_count:
                errors.append(f"{root.name}/{folder.name}：补充文件夹只支持单层光谱，发现 {nested_count} 条嵌套文件")
                continue
            if not direct_count:
                errors.append(f"{root.name}/{folder.name}：补充文件夹没有 .arc_data 光谱")
                continue
            prefix = parse_folder_prefix(folder.name, uppercase_enable=True)
            genus = prefix if flat else prefix_to_genus.get(prefix)
            if genus is None:
                errors.append(f"{root.name}/{folder.name}：种前缀 {prefix} 未映射到属")
                continue
            target_relative = (
                hierarchy.init_relative_dir(folder.name) / folder.name
                if hierarchy is not None
                else Path(genus) / folder.name
            )
            target_key = target_relative.as_posix()
            previous = seen_targets.get(target_key)
            if previous is not None:
                errors.append(f"补充目录冲突：{previous} 与 {root.name}/{folder.name} 均写入 {target_key}")
                continue
            seen_targets[target_key] = f"{root.name}/{folder.name}"
            groups.append(
                SupplementGroup(
                    folder_name=folder.name,
                    prefix=prefix,
                    genus=genus,
                    source_dir=folder,
                    target_relative=target_relative,
                    file_count=direct_count,
                )
            )
    planned_targets = set(seen_targets)
    unbacked: list[str] = []
    if init.is_dir():
        parent_depth = hierarchy.directory_depth if hierarchy is not None else 1
        for directory, children, _ in os.walk(init, followlinks=hierarchy is None):
            parent = Path(directory).relative_to(init)
            if len(parent.parts) != parent_depth:
                continue
            # 只核对来源组名称，走到组所在层就停止遍历。
            for name in children:
                if not CANONICAL_FOLDER_PATTERN.fullmatch(name):
                    relative = (parent / name).as_posix()
                    if relative not in planned_targets:
                        unbacked.append(relative)
            children.clear()
    return SupplementPlan(
        groups=tuple(groups),
        errors=tuple(errors),
        unbacked_init_folders=tuple(sorted(unbacked, key=build_natural_key)),
    )


def validate_supplement_plan(plan: SupplementPlan) -> tuple[str, ...]:
    """读取补充光谱并校验两列数据，供重建前预检。"""
    errors = list(plan.errors)
    for group in plan.groups:
        try:
            for path in list_arc_data_paths(
                group.source_dir,
                key=lambda item: build_natural_key(item.name),
            ):
                wavenumbers, intensities = read_arc_data(path)
                if not wavenumbers.size or wavenumbers.size != intensities.size:
                    errors.append(f"{group.folder_name}/{path.name}：无效光谱数据")
        except (OSError, ValueError, RuntimeError) as error:
            errors.append(f"{group.folder_name}：{error}")
    return tuple(errors)


def prepare_supplement_plan(
    supplement_roots: Path | str | Sequence[Path | str] | None,
    init_root: Path | str,
    mapping: DatasetMapping | None,
    hierarchy: HierarchySpec,
) -> SupplementPlan:
    """按层级准备已选补充目录，扁平数据集直接沿用来源前缀。"""
    roots = _normalize_supplement_roots(supplement_roots)
    if not roots:
        return SupplementPlan(groups=(), errors=(), unbacked_init_folders=())
    if mapping is None and not hierarchy.is_flat:
        raise ValueError("缺少数据集前缀映射")
    return scan_supplement_plan(roots, init_root, mapping, hierarchy=hierarchy)


def run_full_init(
    spec: DatasetSpec,
    state: PipelineState,
    state_path: Path,
    mapping: DatasetMapping | None,
    *,
    shift_root: Path | str | None = None,
    init_root: Path | str | None = None,
    selected_test_folders: Sequence[str] | None = None,
    plan: SupplementPlan | None = None,
    supplement_roots: Path | str | Sequence[Path | str] | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> dict[str, object]:
    """按当前门禁构建全量 init；仅在显式提供补充目录或计划时才并入补充数据。"""
    target = Path(init_root) if init_root is not None else spec.init_dir
    active_plan = plan or prepare_supplement_plan(supplement_roots, target, mapping, spec.hierarchy)
    errors = validate_supplement_plan(active_plan)
    if errors:
        raise ValueError("补充数据校验失败：" + "；".join(errors))
    supplement_groups = tuple((group.source_dir, group.target_relative) for group in active_plan.groups)

    working = state.copy()

    def record_report(report: dict[str, object]) -> None:
        working.dataset_builds["full_init"] = annotate_dataset_build(report, spec)
        working.init_generated_dates = set(report["source_dates"])
        write_pipeline_state(state_path, working)

    report = build_full_init(
        shift_root if shift_root is not None else spec.shift_dir,
        target,
        mapping,
        state.affine_completed_dates,
        test_root=spec.init_test_dir,
        selected_test_folders=tuple(selected_test_folders) if selected_test_folders is not None else None,
        hierarchy=spec.hierarchy,
        progress_callback=progress_callback,
        supplement_groups=supplement_groups,
        record_report=record_report,
        state_path=state_path,
    )
    state.dataset_builds = working.dataset_builds
    state.init_generated_dates = working.init_generated_dates
    return report
