"""从已确认仿射校正的 shift 数据直接构建 init 数据集。"""

from __future__ import annotations

import os
import json
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Literal, Mapping

from ramanv2.data.arc_data import (
    has_arc_data,
    is_arc_data_name,
    list_arc_data_paths,
    parse_raw_arc_data,
)
from ramanv2.data.naming import CANONICAL_FOLDER_PATTERN, DATE_PATTERN, SPECIAL_FOLDER_NAMES, parse_folder_prefix
from ramanv2.common.paths import build_natural_key
from ramanv2.common.file_ops import create_temporary_path, preserve_paths, publish_directories, publish_directory, read_json
from ramanv2.data.count import summarize_dataset
from ramanv2.data.hierarchy_spec import HierarchySpec
from ramanv2.data.profiles import TEST_ROOT_NAME
from ramanv2.data.dataset_mapping import DatasetMapping
from ramanv2.pipeline.lineage import apply_output_path, initialize_folder_lineage, lineage_path, load_folder_lineage, write_folder_lineage


BuildMode = Literal["full", "incremental", "replace_dates"]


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
    """增量构建发现已有日期或目标目录时抛出的冲突错误。"""

    def __init__(self, conflicts: list[str]) -> None:
        self.conflicts = tuple(conflicts)
        super().__init__("增量构建目标已存在：" + "; ".join(conflicts))


def build_full_init(
    shift_root: Path | str,
    init_root: Path | str,
    mapping: DatasetMapping | None,
    completed_dates: list[str] | set[str] | tuple[str, ...],
    test_root: Path | str | None = None,
    selected_test_folders: list[str] | set[str] | tuple[str, ...] | None = None,
    *,
    hierarchy: HierarchySpec,
    rebuild_test_enable: bool = True,
    progress_callback: Callable[[str, int, int], None] | None = None,
    supplement_groups: tuple[tuple[Path, Path], ...] | None = None,
    record_report: Callable[[dict[str, object]], None] | None = None,
    state_path: Path | None = None,
) -> dict[str, object]:
    """从通过门禁的 shift 日期构建普通 init 与选定的独立 init_test。

    ``hierarchy`` 决定 init 的父目录层级与类别值。
    ``progress_callback(日期, 已复制光谱数, 总光谱数)`` 在每个来源文件夹复制完成后调用，
    供界面显示构建进度。
    """
    cosmic_root = Path(shift_root).resolve().parent / "cosmic_data"
    # 既有 init 日期若仍有活动源谱，必须继续通过门禁，不能重建时静默丢失。
    required_dates = {
        match.group(2)
        for folder in Path(init_root).rglob("*")
        if folder.is_dir() and (match := CANONICAL_FOLDER_PATTERN.fullmatch(folder.name))
    }
    allowed_dates = set(completed_dates)
    blocked = [date for date in required_dates if (date not in allowed_dates or not _is_manual_approved(Path(shift_root) / date / "shift" / "affine.json")) and any(
        path.is_dir() and path.name not in SPECIAL_FOLDER_NAMES and has_arc_data(path, recursive=True)
        for path in (cosmic_root / date).glob("*")
    )]
    if blocked:
        raise ValueError(f"已有 init 日期尚未通过重建门禁：{sorted(blocked)}")
    resolved_test_root = (
        Path(test_root).resolve()
        if test_root is not None
        else Path(init_root).resolve().parent / TEST_ROOT_NAME
    )
    report = build_init_datasets(
        shift_root,
        init_root,
        completed_dates,
        test_root=resolved_test_root,
        selected_test_folders=selected_test_folders,
        hierarchy=hierarchy,
        publish_test_enable=rebuild_test_enable,
        progress_callback=progress_callback,
        mapping=mapping,
        supplement_groups=supplement_groups,
        record_report=record_report,
        state_path=state_path,
    )
    return report


def build_test_folder(source_folder: Path, target_folder: Path) -> int:
    """原样发布一组已校正的测试谱；先完整复制校验，失败保留旧组。"""
    return build_spectrum_folder(source_folder, target_folder)


def build_spectrum_folder(source_folder: Path, target_folder: Path, filenames: set[str] | None = None) -> int:
    """原样发布一组 shift 谱；可限定活动文件，先验证再替换目标组。"""
    source = source_folder.resolve()
    target = target_folder.resolve()
    if target == source or source in target.parents or target in source.parents:
        raise ValueError("测试来源与输出目录不能互相包含")
    files = list_arc_data_paths(source, key=lambda path: build_natural_key(path.name))
    if filenames is not None:
        if filenames - {path.name for path in files}:
            raise ValueError("shift 缺少活动光谱，请先更新对应 shift 文件夹")
        files = [path for path in files if path.name in filenames]
    if not files:
        raise ValueError(f"来源没有光谱：{source}")
    temporary = create_temporary_path(target)
    temporary.mkdir()
    try:
        for path in files:
            _copy_source_file(path, temporary / path.name)
        publish_directory(temporary, target)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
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
    publish_test_enable: bool = True,
    mapping: DatasetMapping | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
    supplement_groups: tuple[tuple[Path, Path], ...] | None = None,
    record_report: Callable[[dict[str, object]], None] | None = None,
    state_path: Path | None = None,
    previous_test_targets: Mapping[str, str] | None = None,
    protected_init_folders: tuple[str, ...] = (),
) -> dict[str, object]:
    """构建 init；按日期发布只替换有变化的来源组。"""
    if mode not in {"full", "incremental", "replace_dates"}:
        raise ValueError("mode 必须是 full、incremental 或 replace_dates")
    if mode == "replace_dates" and date_names is None:
        raise ValueError("按日期替换必须指定日期")
    source_root = Path(shift_root).resolve()
    full_root = Path(init_root).resolve()
    resolved_test_root = Path(test_root).resolve() if test_root is not None and publish_test_enable else None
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
    for date_name in eligible_dates:
        groups.extend(_collect_source_groups(
            source_root / date_name, hierarchy, selected_keys,
            cosmic_date=cosmic_root / date_name if has_cosmic else None,
        ))
    if not publish_test_enable:
        groups = [group for group in groups if not group.is_test]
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
            for source_id, record in load_folder_lineage(cosmic_root)["folders"].items()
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
        replaced.difference_update(full_root / path for path in protected_init_folders)
        if resolved_test_root is not None and resolved_test_root.is_dir():
            replaced.update(
                path for path in resolved_test_root.iterdir()
                if path.is_dir() and (
                    path.name in old_test_names
                    or ((match := CANONICAL_FOLDER_PATTERN.fullmatch(path.name)) is not None
                        and match.group(2) in eligible_dates)
                )
            )
    _validate_test_group_targets(groups)
    if mode == "incremental":
        conflicts = _find_incremental_conflicts(eligible_dates, groups, destination_roots, hierarchy)
        if conflicts:
            raise InitBuildConflictError(conflicts)

    temporary_roots = _create_temporary_roots(destination_roots, mode)
    date_stats: dict[str, dict[str, int]] = {
        date_name: {"source_files": 0, "output_files": 0, "folder_count": 0, "test_files": 0}
        for date_name in eligible_dates
    }
    processed_source_files = 0
    try:
        directories = {target: None for target in sorted(replaced)}
        copies = {}
        targets: set[Path] = set()
        for group in groups:
            kind = "__test__" if group.is_test else "__all__"
            if kind not in destination_roots:
                raise ValueError("测试目录需要配置 test_root")
            relative = _target_relative(group, hierarchy)
            target = destination_roots[kind] / relative
            if target in targets:
                raise InitBuildConflictError([str(target)])
            targets.add(target)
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

        for group in groups:
            stats = date_stats[group.date_name]
            stats["folder_count"] += 1
            stats["source_files"] += len(group.files)
            stats["output_files"] += len(group.files)
            if group.is_test:
                stats["test_files"] += len(group.files)
        source_files = output_files = sum(stats["source_files"] for stats in date_stats.values())
        test_files = sum(stats["test_files"] for stats in date_stats.values())
        test_folders = {group.target_name for group in groups if group.is_test}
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
            "source_files": source_files,
            "output_files": output_files,
            "init_source_files": source_files - test_files,
            "init_output_files": output_files - test_files,
            "date_stats": date_stats,
            "init_root": str(full_root),
            "test_root": str(resolved_test_root) if resolved_test_root is not None else None,
            "test_files": test_files,
            "test_folders": sorted(test_folders, key=build_natural_key),
            "test_folder_count": len(test_folders),
            "test_source_files": test_files,
            "test_output_files": test_files,
            "test_exports": test_exports,
            "selected_test_folders": sorted((entry["source"] for entry in test_exports), key=build_natural_key),
        }
        if mode == "replace_dates":
            report["updated_folder_count"] = len(directories)
        if supplement_groups is not None:
            report["supplement"] = _copy_supplement_groups(
                temporary_roots["__all__"], supplement_groups
            )
        if mode == "full":
            report["count"] = summarize_dataset(temporary_roots["__all__"])

        metadata_paths = [lineage_path(cosmic_root)] if cosmic_root.is_dir() else []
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
                        if publish_test_enable:
                            record["outputs"]["test"] = None
                        record["init_pending"] = False
                for group in groups:
                    relative = _target_relative(group, hierarchy)
                    kind = "__test__" if group.is_test else "__all__"
                    role, other = ("test", "init") if group.is_test else ("init", "test")
                    target = destination_roots[kind] / relative
                    current = records.get(group.source_id, {})
                    outputs = current.get("outputs", {})
                    if (
                        target in directories or outputs.get(role) != str(target)
                        or (publish_test_enable and outputs.get(other))
                    ):
                        apply_output_path(
                            payload, group.date_name, group.source_name,
                            **{f"{role}_path": str(target)},
                        )
                    record = records[group.source_id]
                    if publish_test_enable:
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


def _collect_source_groups(
    date_dir: Path,
    hierarchy: HierarchySpec,
    selected_test_folders: set[str],
    *,
    cosmic_date: Path | None = None,
) -> list[_SourceGroup]:
    # 统一计数器：按来源前缀在日期内递增，先编号再分流到 init 或 init_test。
    prefix_counts: dict[str, int] = {}
    groups: list[_SourceGroup] = []
    for source_dir in sorted(date_dir.iterdir(), key=lambda path: build_natural_key(path.name)):
        if not source_dir.is_dir() or source_dir.name in SPECIAL_FOLDER_NAMES or source_dir.name.startswith("."):
            continue
        files = tuple(
            path for path in list_arc_data_paths(source_dir, key=lambda path: build_natural_key(path.name))
            if cosmic_date is None or (cosmic_date / source_dir.name / path.name).is_file()
        )
        if not files:
            continue
        source_key = f"{date_dir.name}/{source_dir.name}"
        prefix = parse_folder_prefix(source_dir.name, uppercase_enable=True)
        try:
            level_values = hierarchy.resolve_values(source_dir.name)
        except ValueError as error:
            raise ValueError(f"{error}（{source_key}）") from error
        if not level_values.get("level_1"):
            raise ValueError(f"层级未解析来源：{source_key}")
        prefix_counts[prefix] = prefix_counts.get(prefix, 0) + 1
        target_prefix = level_values[hierarchy.level_names[-1]]
        target_name = f"{target_prefix}{date_dir.name}_{prefix_counts[prefix]:02d}"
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


def _find_incremental_conflicts(
    eligible_dates: list[str],
    groups: list[_SourceGroup],
    destination_roots: dict[str, Path],
    hierarchy: HierarchySpec,
) -> list[str]:
    conflicts: set[str] = set()
    eligible = set(eligible_dates)
    for name, root in destination_roots.items():
        if name == "__test__":
            continue
        if not root.is_dir():
            continue
        for target_dir in root.rglob("*"):
            if not target_dir.is_dir():
                continue
            match = CANONICAL_FOLDER_PATTERN.fullmatch(target_dir.name)
            if match is not None and match.group(2) in eligible:
                conflicts.add(f"{name}:{target_dir.relative_to(root).as_posix()}")
    for group in groups:
        relative = _target_relative(group, hierarchy)
        for name, root in destination_roots.items():
            if group.is_test != (name == "__test__"):
                continue
            if (root / relative).exists():
                conflicts.add(f"{name}:{relative.as_posix()}")
    return sorted(conflicts)


def _target_relative(group: _SourceGroup, hierarchy: HierarchySpec) -> Path:
    """返回组在对应输出根下的相对目录。"""
    if group.is_test:
        return Path(group.target_name)
    return hierarchy.init_relative_dir(group.source_name) / group.target_name


def _validate_test_group_targets(groups: list[_SourceGroup]) -> None:
    """防止不同日期的同名测试目录在一次全量发布中互相覆盖。"""
    targets: dict[Path, _SourceGroup] = {}
    for group in groups:
        if not group.is_test:
            continue
        target = Path(group.target_name)
        previous = targets.get(target)
        if previous is not None and previous.date_name != group.date_name:
            raise InitBuildConflictError(
                [
                    f"__test__:{target.as_posix()} ({previous.date_name}, {group.date_name})"
                ]
            )
        targets[target] = group


def _create_temporary_roots(destination_roots: dict[str, Path], mode: BuildMode) -> dict[str, Path]:
    temporary_roots: dict[str, Path] = {}
    try:
        for name, root in destination_roots.items():
            temporary = create_temporary_path(root)
            temporary.mkdir(parents=True, exist_ok=False)
            temporary_roots[name] = temporary
            if mode == "incremental" and root.exists():
                if not root.is_dir():
                    raise NotADirectoryError(f"输出目录不是目录：{root}")
                shutil.copytree(root, temporary, dirs_exist_ok=True, copy_function=_link_or_copy_file)
    except Exception:
        for temporary in temporary_roots.values():
            shutil.rmtree(temporary, ignore_errors=True)
        raise
    return temporary_roots


def _link_or_copy_file(source: str, target: str) -> str:
    """同卷优先硬链接克隆已有产物，跨卷或文件系统不支持时回退为完整复制。"""
    try:
        os.link(source, target)
    except OSError:
        return shutil.copy2(source, target)
    return target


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


def _copy_supplement_groups(
    staged_root: Path,
    groups: tuple[tuple[Path, Path], ...],
) -> dict[str, object]:
    """将已规划的补充组写进全量构建的临时目录。"""
    file_count = 0
    targets: list[str] = []
    for source, relative in groups:
        target = (staged_root / relative).resolve()
        if not target.is_relative_to(staged_root) or target.exists():
            raise ValueError(f"补充组输出冲突：{relative}")
        count = build_spectrum_folder(source, target)
        if not count:
            raise ValueError(f"补充组没有有效光谱：{source}")
        file_count += count
        targets.append(relative.as_posix())
    return {"status": "ready", "folder_count": len(targets), "file_count": file_count, "targets": targets}


__all__ = [
    "InitBuildConflictError",
    "build_full_init",
    "build_test_folder",
    "build_spectrum_folder",
    "build_init_datasets",
]
