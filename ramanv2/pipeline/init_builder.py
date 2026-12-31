"""从已确认仿射校正的 shift 数据直接构建 init 数据集。"""

from __future__ import annotations

import os
import json
import re
import shutil
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal, Mapping

from ramanv2.data.arc_data import (
    is_arc_data_name,
    list_arc_data_paths,
    parse_raw_arc_data,
)
from ramanv2.data.naming import CANONICAL_FOLDER_PATTERN, DATE_PATTERN, SPECIAL_FOLDER_NAMES, parse_folder_prefix
from ramanv2.common.paths import build_natural_key
from ramanv2.common.file_ops import create_temporary_path, preserve_paths, publish_directories, read_json, stage_directory
from ramanv2.data.count import summarize_dataset
from ramanv2.data.datasets import DatasetSpec, annotate_dataset_build
from ramanv2.data.hierarchy_spec import HierarchySpec
from ramanv2.data.profiles import TEST_ROOT_NAME
from ramanv2.data.dataset_mapping import DatasetMapping
from ramanv2.pipeline.lineage import (
    apply_output_path,
    has_active_source_folders,
    initialize_folder_lineage,
    is_folder_reviewed,
    lineage_path,
    load_folder_lineage,
    write_folder_lineage,
)
from ramanv2.pipeline.init_report import update_init_report_counts
from ramanv2.pipeline.state import PipelineState, write_pipeline_state


BuildMode = Literal["full", "replace_dates"]


@dataclass(frozen=True)
class _SourceGroup:
    date_name: str
    source_dir: Path
    level_values: Mapping[str, str]
    target_name: str
    files: tuple[Path, ...]
    is_test: bool = False
    source_name: str = ""

    @property
    def genus(self) -> str:
        return str(self.level_values.get("level_1", ""))

    @property
    def source_id(self) -> str:
        return f"{self.date_name}/{self.source_name}"


class InitBuildConflictError(FileExistsError):
    """构建发现多个来源占用相同目标目录时抛出的冲突错误。"""

    def __init__(self, conflicts: list[str]) -> None:
        self.conflicts = tuple(conflicts)
        super().__init__("增量构建目标已存在：" + "; ".join(conflicts))


def resolve_default_test_sources(
    configured: tuple[str, ...] | None,
    candidates: Sequence[str],
) -> list[str]:
    """优先使用显式名单，未配置时按前缀从至少五个来源中取自然排序倒数第三个。"""
    available = set(candidates)
    if configured is not None:
        return sorted(available.intersection(configured), key=build_natural_key)

    by_prefix: dict[str, list[str]] = defaultdict(list)
    for source in sorted(available, key=build_natural_key):
        prefix = parse_folder_prefix(source.rsplit("/", 1)[-1], uppercase_enable=True)
        by_prefix[prefix].append(source)
    return sorted((sources[-3] for sources in by_prefix.values() if len(sources) >= 5), key=build_natural_key)


def run_full_init(
    spec: DatasetSpec,
    state: PipelineState,
    state_path: Path,
    mapping: DatasetMapping | None,
    *,
    shift_root: Path | str | None = None,
    init_root: Path | str | None = None,
    selected_test_folders: Sequence[str] | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> dict[str, object]:
    """从已批准的 shift_data 全量重建，并在发布事务内登记构建报告。"""
    working = state.copy()

    def record_report(report: dict[str, object]) -> None:
        working.dataset_builds["full_init"] = annotate_dataset_build(report, spec)
        working.init_generated_dates = set(report["source_dates"])
        write_pipeline_state(state_path, working)

    report = build_full_init(
        shift_root if shift_root is not None else spec.shift_dir,
        init_root if init_root is not None else spec.init_dir,
        mapping,
        state.affine_completed_dates,
        test_root=spec.init_test_dir,
        selected_test_folders=tuple(selected_test_folders) if selected_test_folders is not None else None,
        hierarchy=spec.hierarchy,
        progress_callback=progress_callback,
        record_report=record_report,
        state_path=state_path,
    )
    state.dataset_builds = working.dataset_builds
    state.init_generated_dates = working.init_generated_dates
    return report


def collect_init_dates(init_root: Path) -> set[str]:
    """全量门禁和增量更新共用已发布日期，只匹配目录名，不逐谱查询文件属性。"""
    return {
        match.group(2)
        for _, directories, _ in os.walk(init_root)
        for name in directories
        if (match := CANONICAL_FOLDER_PATTERN.fullmatch(name))
    }


def collect_active_cosmic_folders(data_root: Path, date_name: str) -> dict[str, set[str]]:
    """列出日期下活动源文件夹与光谱名，移除的光谱不再要求有对应的 shift。"""
    date_dir = data_root / date_name
    active: dict[str, set[str]] = {}
    if not date_dir.is_dir():
        return active
    with os.scandir(date_dir) as folders:
        for folder in folders:
            if not folder.is_dir() or folder.name in SPECIAL_FOLDER_NAMES or folder.name.startswith("."):
                continue
            with os.scandir(folder.path) as entries:
                names = {entry.name for entry in entries if is_arc_data_name(entry.name) and entry.is_file()}
            if names:
                active[folder.name] = names
    return active


def parse_change_time(value: str) -> datetime:
    """统一操作记录的时区，兼容旧记录中的无时区 UTC 时间。"""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def is_shift_change_pending(record: dict, operation: str, changed_at: datetime) -> bool:
    """普通谱重算后只认 shift 发布记录，重新载入旧参数不代表光谱已重建。"""
    updated_at = record.get("outputs", {}).get("shift_updated_at")
    if updated_at and parse_change_time(updated_at) >= changed_at:
        return False
    approved_at = record.get("affine", {}).get("approved_at")
    return operation == "cosmic_regenerated" or not approved_at or parse_change_time(approved_at) < changed_at


def is_shift_ready(record: dict, active_names: set[str], shift_names: set[str]) -> bool:
    """只校验活动来源，删除多余光谱无需强制重建整日 shift。"""
    if not active_names <= shift_names or not is_folder_reviewed(record):
        return False
    if record.get("folder_status") != "active" or record.get("affine", {}).get("status") != "approved":
        return False
    return not any(
        event.get("operation") == "cosmic_regenerated"
        and is_shift_change_pending(record, event["operation"], parse_change_time(event["recorded_at"]))
        for event in record.get("history", [])
    )


def build_full_init(
    shift_root: Path | str,
    init_root: Path | str,
    mapping: DatasetMapping | None,
    completed_dates: list[str] | set[str] | tuple[str, ...],
    test_root: Path | str | None = None,
    selected_test_folders: list[str] | set[str] | tuple[str, ...] | None = None,
    *,
    hierarchy: HierarchySpec,
    progress_callback: Callable[[str, int, int], None] | None = None,
    record_report: Callable[[dict[str, object]], None] | None = None,
    state_path: Path | None = None,
) -> dict[str, object]:
    """从通过门禁的 shift 日期构建普通 init 与选定的独立 init_test。

    ``hierarchy`` 决定 init 的父目录层级与类别值。
    ``progress_callback(日期, 已复制光谱数, 总光谱数)`` 在每个来源文件夹复制完成后调用，
    供界面显示构建进度。
    """
    cosmic_root = Path(shift_root).resolve().parent / "cosmic_data"
    resolved_test_root = (
        Path(test_root).resolve()
        if test_root is not None
        else Path(init_root).resolve().parent / TEST_ROOT_NAME
    )
    # 仅有独测来源的日期也不能因重建时尚未就绪而静默丢失。
    required_dates = collect_init_dates(Path(init_root)) | collect_init_dates(resolved_test_root)
    allowed_dates = set(completed_dates)
    blocked = [
        date for date in required_dates
        if (date not in allowed_dates or not _is_manual_approved(Path(shift_root) / date / "shift" / "affine.json"))
        and has_active_source_folders(cosmic_root, date)
    ]
    if blocked:
        raise ValueError(f"已有 init 或 init_test 日期的 shift 尚未就绪：{sorted(blocked)}")
    return build_init_datasets(
        shift_root,
        init_root,
        completed_dates,
        test_root=resolved_test_root,
        selected_test_folders=selected_test_folders,
        hierarchy=hierarchy,
        progress_callback=progress_callback,
        mapping=mapping,
        record_report=record_report,
        state_path=state_path,
    )


def build_spectrum_folder(source_folder: Path, target_folder: Path) -> int:
    """原样发布一组 shift 谱，先验证再替换目标组。"""
    source = source_folder.resolve()
    target = target_folder.resolve()
    if target == source or source in target.parents or target in source.parents:
        raise ValueError("测试来源与输出目录不能互相包含")
    files = list_arc_data_paths(source, key=lambda path: build_natural_key(path.name))
    if not files:
        raise ValueError(f"来源没有光谱：{source}")
    with stage_directory(target) as temporary:
        for path in files:
            _copy_source_file(path, temporary / path.name)
    return len(files)


def build_init_datasets(
    shift_root: Path | str,
    init_root: Path | str,
    affine_completed_dates: list[str] | set[str] | tuple[str, ...],
    mode: BuildMode = "full",
    date_names: list[str] | set[str] | tuple[str, ...] | None = None,
    test_root: Path | str | None = None,
    selected_test_folders: list[str] | set[str] | tuple[str, ...] | None = None,
    *,
    hierarchy: HierarchySpec,
    mapping: DatasetMapping | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
    record_report: Callable[[dict[str, object]], None] | None = None,
    state_path: Path | None = None,
    previous_test_targets: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """构建 init；按日期发布只替换有变化的来源组。"""
    if mode not in {"full", "replace_dates"}:
        raise ValueError("mode 必须是 full 或 replace_dates")
    if mode == "replace_dates" and date_names is None:
        raise ValueError("按日期替换必须指定日期")
    source_root = Path(shift_root).resolve()
    full_root = Path(init_root).resolve()
    resolved_test_root = Path(test_root).resolve() if test_root is not None else None
    _validate_output_roots(full_root, resolved_test_root)
    if not source_root.is_dir():
        raise FileNotFoundError(f"shift_data 不存在：{source_root}")

    selected_names = _select_date_names(source_root, date_names)
    affine_dates = {str(name) for name in affine_completed_dates}
    eligible_dates: list[str] = []
    skipped_dates: list[str] = []
    date_status: dict[str, dict[str, str]] = {}
    for date_name in selected_names:
        date_dir = source_root / date_name
        if not date_dir.is_dir():
            skipped_dates.append(date_name)
            date_status[date_name] = {"status": "skipped", "reason": "missing_source_date"}
        elif date_name not in affine_dates:
            skipped_dates.append(date_name)
            date_status[date_name] = {"status": "skipped", "reason": "affine_not_completed"}
        elif not _is_manual_approved(date_dir / "shift" / "affine.json"):
            skipped_dates.append(date_name)
            date_status[date_name] = {"status": "skipped", "reason": "affine_not_approved"}
        else:
            eligible_dates.append(date_name)
            date_status[date_name] = {"status": "eligible"}

    groups: list[_SourceGroup] = []
    selected_keys = set() if selected_test_folders is None else {
        str(item).replace("\\", "/") for item in selected_test_folders
    }
    cosmic_root = source_root.parent / "cosmic_data"
    has_cosmic = cosmic_root.is_dir()
    records = load_folder_lineage(cosmic_root)["folders"] if has_cosmic else {}
    for date_name in eligible_dates:
        groups.extend(_collect_source_groups(
            source_root / date_name, hierarchy, selected_keys, records,
            active=collect_active_cosmic_folders(cosmic_root, date_name) if has_cosmic else None,
        ))
    if not groups and (mode != "replace_dates" or not eligible_dates):
        raise ValueError("没有可发布的来源组：请检查 shift、affine 与测试集选择")

    destination_roots = {"__all__": full_root}
    if resolved_test_root is not None:
        destination_roots["__test__"] = resolved_test_root
    replaced: set[Path] = set()
    if mode == "replace_dates":
        test_targets = previous_test_targets or {}
        training_targets = {
            source_id: Path(path).name
            for source_id, record in records.items()
            if record["date"] in eligible_dates and (path := record.get("outputs", {}).get("init"))
        }
        groups = _keep_target_names(groups, {**training_targets, **test_targets})
        old_test_names = set(test_targets.values())
        init_pattern = "*/" * hierarchy.directory_depth + "*"
        replaced.update(
            path for path in full_root.glob(init_pattern)
            if path.is_dir() and (match := CANONICAL_FOLDER_PATTERN.fullmatch(path.name))
            and match.group(2) in eligible_dates
        )
        if resolved_test_root is not None and resolved_test_root.is_dir():
            replaced.update(
                path for path in resolved_test_root.iterdir()
                if path.is_dir() and (
                    path.name in old_test_names
                    or ((match := CANONICAL_FOLDER_PATTERN.fullmatch(path.name)) is not None
                        and match.group(2) in eligible_dates)
                )
            )
    temporary_roots: dict[str, Path] = {}
    date_stats: dict[str, dict[str, int]] = {
        date_name: {"source_files": 0, "output_files": 0, "folder_count": 0, "test_files": 0}
        for date_name in eligible_dates
    }
    processed_source_files = 0
    try:
        for name, root in destination_roots.items():
            temporary = create_temporary_path(root)
            temporary.mkdir()
            temporary_roots[name] = temporary
        directories = {target: None for target in sorted(replaced)}
        copies = {}
        targets: dict[Path, _SourceGroup] = {}
        for group in groups:
            kind = "__test__" if group.is_test else "__all__"
            if kind not in destination_roots:
                raise ValueError("测试目录需要配置 test_root")
            relative = _target_relative(group, hierarchy)
            target = destination_roots[kind] / relative
            if target in targets:
                previous = targets[target]
                if group.is_test and previous.date_name != group.date_name:
                    raise InitBuildConflictError([f"__test__:{relative.as_posix()} ({previous.date_name}, {group.date_name})"])
                raise InitBuildConflictError([str(target)])
            targets[target] = group
            staged = temporary_roots[kind] / relative
            if mode == "replace_dates":
                if target.exists() and target not in replaced:
                    raise InitBuildConflictError([str(target)])
                if spectrum_file_entries(target) == _file_entries(group.files):
                    directories.pop(target, None)
                else:
                    directories[target] = staged
                    copies[staged] = group
            else:
                copies[staged] = group

        total_to_copy = sum(len(group.files) for group in copies.values())
        with ThreadPoolExecutor(max_workers=_copy_worker_count()) as executor:
            futures = {
                executor.submit(_copy_group_files, group, target): group
                for target, group in copies.items()
            }
            for future in as_completed(futures):
                future.result()
                group = futures[future]
                processed_source_files += len(group.files)
                if progress_callback is not None:
                    progress_callback(group.date_name, processed_source_files, total_to_copy)

        init_files = 0
        for group in groups:
            stats = date_stats[group.date_name]
            stats["folder_count"] += 1
            stats["source_files"] += len(group.files)
            stats["output_files"] += len(group.files)
            if group.is_test:
                stats["test_files"] += len(group.files)
            else:
                init_files += len(group.files)
        test_exports = [
            {
                "source": group.source_id,
                "source_name": group.source_name,
                "target": group.target_name,
                "genus": group.genus,
                "date": group.date_name,
                "file_count": len(group.files),
            }
            for group in groups
            if group.is_test
        ]
        report = {
            "status": "ready",
            "mode": mode,
            "source_dates": eligible_dates,
            "eligible_dates": eligible_dates,
            "skipped_dates": skipped_dates,
            "date_status": date_status,
            "conflict_dates": [],
            "date_stats": date_stats,
            "init_root": str(full_root),
            "test_root": str(resolved_test_root) if resolved_test_root is not None else None,
            "test_exports": test_exports,
        }
        if mode == "replace_dates":
            report["updated_folder_count"] = len(directories)
        if mode == "full":
            report["count"] = summarize_dataset(temporary_roots["__all__"])
        update_init_report_counts(
            report,
            report["count"]["file_count"] if mode == "full" else init_files,
            source_files=sum(stats["source_files"] for stats in date_stats.values()),
        )

        metadata_paths = [lineage_path(cosmic_root)] if has_cosmic else []
        if state_path is not None:
            metadata_paths.append(state_path)
        if mode != "replace_dates":
            directories = {target: temporary_roots[name] for name, target in destination_roots.items()}
        with preserve_paths(metadata_paths), publish_directories(directories):
            if has_cosmic:
                payload = initialize_folder_lineage(
                    cosmic_root, mapping, date_names=set(eligible_dates) if mode != "full" else None,
                )
                records = payload["folders"]
                source_ids = {group.source_id for group in groups}
                for source_id, record in records.items():
                    if record["date"] in eligible_dates and source_id not in source_ids:
                        record["outputs"]["init"] = None
                        record["outputs"]["test"] = None
                        record["init_pending"] = False
                # 发布和登记复用同一张目标表，避免二次解析层级或重新分流。
                for target, group in targets.items():
                    role, other = ("test", "init") if group.is_test else ("init", "test")
                    current = records.get(group.source_id, {})
                    outputs = current.get("outputs", {})
                    if (
                        target in directories or outputs.get(role) != str(target)
                        or outputs.get(other)
                    ):
                        apply_output_path(
                            payload, group.date_name, group.source_name,
                            **{f"{role}_path": str(target)},
                        )
                    record = records[group.source_id]
                    record["outputs"][other] = None
                    record["init_pending"] = False
                write_folder_lineage(cosmic_root, payload)
            if record_report is not None:
                record_report(report)
        return report
    finally:
        for temporary in temporary_roots.values():
            if temporary.exists():
                shutil.rmtree(temporary, ignore_errors=True)



def _select_date_names(source_root: Path, date_names: object) -> list[str]:
    if date_names is None:
        names = [path.name for path in source_root.iterdir() if path.is_dir() and DATE_PATTERN.fullmatch(path.name)]
    else:
        names = [str(name) for name in date_names]
    return sorted(set(names), key=build_natural_key)


def _keep_target_names(groups: list[_SourceGroup], previous: Mapping[str, str]) -> list[_SourceGroup]:
    """日期内已有来源保持编号，新来源避开已占用的编号。"""
    retained = {}
    for group in groups:
        target = previous.get(group.source_id, "")
        prefix, _, number = target.rpartition("_")
        if prefix == group.target_name.rsplit("_", 1)[0] and number.isascii() and number.isdigit():
            retained[group.source_id] = target
    occupied = set(retained.values())
    if len(occupied) != len(retained):
        raise InitBuildConflictError(sorted(occupied))
    result = []
    for group in groups:
        name = retained.get(group.source_id)
        if name is None:
            prefix, number = group.target_name.rsplit("_", 1)
            index = int(number)
            name = group.target_name
            while name in occupied:
                index += 1
                name = f"{prefix}_{index:02d}"
            occupied.add(name)
        result.append(replace(group, target_name=name))
    return result


_SOURCE_SUFFIX_PATTERN = re.compile(r"^[A-Za-z]+(\d+)$")


def _parse_source_suffix_index(folder_name: str) -> int | None:
    """提取源目录末尾的正整数编号（如 EC02 -> 2）；无纯数字后缀时返回 None。"""
    match = _SOURCE_SUFFIX_PATTERN.fullmatch(str(folder_name))
    if match is None:
        return None
    index = int(match.group(1))
    return index if index > 0 else None


def _collect_source_groups(
    date_dir: Path,
    hierarchy: HierarchySpec,
    selected_test_folders: set[str],
    records: dict,
    *,
    active: dict[str, set[str]] | None,
) -> list[_SourceGroup]:
    """收集日期下活动来源组；优先使用源目录数字后缀生成派生编号，无后缀时顺序回退。"""
    entries: list[tuple[Path, tuple[Path, ...], dict[str, str], str, int | None]] = []
    used_indices: dict[str, set[int]] = {}
    folders = active if active is not None else [
        path.name for path in date_dir.iterdir()
        if path.is_dir() and path.name not in SPECIAL_FOLDER_NAMES and not path.name.startswith(".")
    ]
    for folder in sorted(folders, key=build_natural_key):
        source_dir = date_dir / folder
        source_key = f"{date_dir.name}/{folder}"
        files = tuple(list_arc_data_paths(source_dir, key=lambda path: build_natural_key(path.name)))
        if active is not None:
            if not is_shift_ready(records.get(source_key, {}), active[folder], {path.name for path in files}):
                raise ValueError(f"{source_key} 的 shift 尚未就绪，请完成清洗审核后按日期更新 shift")
            files = tuple(path for path in files if path.name in active[folder])
        if not files:
            continue
        try:
            level_values = hierarchy.resolve_values(source_dir.name)
        except ValueError as error:
            raise ValueError(f"{error}（{source_key}）") from error
        if not level_values.get("level_1"):
            raise ValueError(f"层级未解析来源：{source_key}")
        target_prefix = level_values[hierarchy.level_names[-1]]
        suffix_index = _parse_source_suffix_index(source_dir.name)
        if suffix_index is not None:
            occupied = used_indices.setdefault(target_prefix, set())
            if suffix_index in occupied:
                raise ValueError(
                    f"同日同种源目录后缀重复：{source_key}（派生编号 _{suffix_index:02d} 冲突）"
                )
            occupied.add(suffix_index)
        entries.append((source_dir, files, level_values, target_prefix, suffix_index))

    fallback_cursor: dict[str, int] = {}
    groups: list[_SourceGroup] = []
    for source_dir, files, level_values, target_prefix, suffix_index in entries:
        source_key = f"{date_dir.name}/{source_dir.name}"
        if suffix_index is None:
            occupied = used_indices.setdefault(target_prefix, set())
            index = fallback_cursor.get(target_prefix, 0) + 1
            while index in occupied:
                index += 1
            occupied.add(index)
            fallback_cursor[target_prefix] = index
        else:
            index = suffix_index
        target_name = f"{target_prefix}{date_dir.name}_{index:02d}"
        groups.append(_SourceGroup(
            date_name=date_dir.name,
            source_dir=source_dir,
            level_values=level_values,
            target_name=target_name,
            files=files,
            is_test=source_key in selected_test_folders,
            source_name=source_dir.name,
        ))
    return groups


def _validate_output_roots(
    full_root: Path,
    test_root: Path | None = None,
) -> None:
    roots = [full_root]
    if test_root is not None:
        roots.append(test_root)
    if len(set(roots)) != len(roots):
        raise ValueError("init 和 init_test 输出目录不能重复")
    for index, root in enumerate(roots):
        for other in roots[index + 1 :]:
            if root in other.parents or other in root.parents:
                raise ValueError("输出目录不能互相嵌套")
    for root in roots:
        if root.exists() and not root.is_dir():
            raise NotADirectoryError(f"输出目录不是目录：{root}")


def _target_relative(group: _SourceGroup, hierarchy: HierarchySpec) -> Path:
    """返回组在对应输出根下的相对目录。"""
    if group.is_test:
        return Path(group.target_name)
    return hierarchy.init_relative_dir(group.source_name) / group.target_name


def _file_entries(paths) -> tuple[tuple[str, int, int], ...]:
    entries = []
    for path in paths:
        stat = path.stat()
        entries.append((path.name, stat.st_size, stat.st_mtime_ns))
    return tuple(sorted(entries))


def spectrum_file_entries(folder: Path) -> tuple[tuple[str, int, int], ...]:
    """用于比较源谱与复制产物；复制时保留原文件修改时间。"""
    if not folder.is_dir():
        return ()
    with os.scandir(folder) as entries:
        return _file_entries(entry for entry in entries if entry.is_file() and is_arc_data_name(entry.name))


def _copy_source_file(source: Path, target: Path) -> None:
    """校验源谱后按原字节写入临时目录。"""
    data = source.read_bytes()
    wavenumbers, intensities, _ = parse_raw_arc_data(data.decode("utf-8", errors="ignore"))
    if not wavenumbers.size or wavenumbers.size != intensities.size:
        raise ValueError(f"无效光谱：{source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    shutil.copystat(source, target)


def _copy_group_files(group: _SourceGroup, destination: Path) -> None:
    for source in group.files:
        _copy_source_file(source, destination / source.name)


def _copy_worker_count() -> int:
    """按 CPU 数决定并发复制线程数；源谱随机读延迟高，适度并发收益明显。"""
    return max(4, min(16, os.cpu_count() or 4))


def _is_manual_approved(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        payload = read_json(path)
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(payload, dict) and payload.get("status") == "manual_approved"


__all__ = [
    "InitBuildConflictError",
    "build_full_init",
    "collect_active_cosmic_folders",
    "collect_init_dates",
    "is_shift_change_pending",
    "is_shift_ready",
    "parse_change_time",
    "build_spectrum_folder",
    "build_init_datasets",
    "resolve_default_test_sources",
    "run_full_init",
]
