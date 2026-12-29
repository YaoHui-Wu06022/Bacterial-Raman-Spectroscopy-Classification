"""数据清洗流水线的增量扫描、标记和可恢复移动。"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ramanv2.data.arc_data import has_arc_data, is_arc_data_name, iter_arc_data_paths
from ramanv2.data.calibration.affine import SHIFT_DIR_NAME, invalidate_calibration_report, load_calibration_report
from ramanv2.data.naming import BEAD_FOLDER_NAME, DATE_PATTERN, MANUAL_DELETE_RELATIVE, PIPELINE_RESERVED_FOLDER_NAMES
from ramanv2.common.paths import build_natural_key
from ramanv2.common.file_ops import (
    append_json_line,
    move_files,
    preserve_paths,
    remove_empty_parent_directories,
)
from ramanv2.pipeline.lineage import (
    initialize_folder_lineage,
    lineage_path,
    load_folder_lineage,
    mark_folders_reviewed,
    record_cosmic_regeneration,
    record_manual_move,
    retire_unbuilt_dates,
    stage_folder_removal,
    write_folder_lineage,
)
from ramanv2.pipeline.state import (
    COMMIT_LOG_NAME, CleaningState, PipelineState, invalidate_downstream, set_full_init_pending_dates, write_pipeline_state,
)


# 清洗扫描只跳过流水线目录，保留小球供日期级审核。
SPECIAL_FOLDER_NAMES = PIPELINE_RESERVED_FOLDER_NAMES


@dataclass(frozen=True)
class ReviewFolder:
    key: str
    date_name: str
    folder_name: str
    relative_paths: tuple[str, ...]


@dataclass(frozen=True)
class SpectrumItem:
    relative_path: str
    date_name: str
    folder_name: str
    file_name: str


@dataclass(frozen=True)
class CommitResult:
    moved_paths: tuple[str, ...]
    missing_paths: tuple[str, ...]


def _parse_date_name(name: str) -> datetime | None:
    if not DATE_PATTERN.fullmatch(name):
        return None
    try:
        return datetime.strptime(name, "%Y%m%d")
    except ValueError:
        return None


def scan_date_names(root_dir: Path | str) -> list[str]:
    """只读取日期目录名称，供每次页面刷新进行轻量发现。"""
    root = Path(root_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"光谱根目录不存在：{root}")
    dates = []
    for path in root.iterdir():
        parsed = _parse_date_name(path.name)
        if path.is_dir() and parsed is not None:
            dates.append((parsed, path.name))
    return [name for _, name in sorted(dates)]


def _collect_paths(root: Path, folder_dir: Path) -> tuple[str, ...]:
    if not folder_dir.is_dir():
        return ()
    names = sorted(
        (path.name for path in iter_arc_data_paths(folder_dir)),
        key=build_natural_key,
    )
    prefix = folder_dir.relative_to(root).as_posix()
    return tuple(f"{prefix}/{name}" for name in names)


def compute_bead_fingerprint(root_dir: Path | str, date_name: str) -> str | None:
    """按文件名、大小和修改时间计算当日小球目录指纹；目录不存在时返回 None。"""
    bead_dir = Path(root_dir) / str(date_name) / BEAD_FOLDER_NAME
    try:
        with os.scandir(bead_dir) as entries:
            files = [entry for entry in entries if entry.is_file() and is_arc_data_name(entry.name)]
    except (FileNotFoundError, NotADirectoryError):
        return None
    digest = hashlib.sha256()
    for entry in sorted(files, key=lambda item: item.name):
        stat = entry.stat()
        digest.update(entry.name.encode("utf-8"))
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(str(stat.st_mtime_ns).encode("ascii"))
    return digest.hexdigest()


def is_bead_calibration_approved(shift_root: Path | str, date_name: str) -> bool:
    """判断日期是否已有基于小球通过的人工批准仿射报告（排除 identity 模式）。"""
    report = load_calibration_report(shift_root, date_name)
    return (
        isinstance(report, dict)
        and report.get("status") == "manual_approved"
        and report.get("mode") != "identity"
    )


def sync_legacy_approved_bead(
    root_dir: Path | str,
    shift_root: Path | str,
    state: CleaningState,
    date_name: str,
) -> bool:
    """兼容旧版未登记小球目录的已批准日期：首次发现时回填小球完成状态与指纹。"""
    bead_key = f"{date_name}/{BEAD_FOLDER_NAME}"
    if (
        BEAD_FOLDER_NAME in state.folder_catalog.get(date_name, set())
        or bead_key in state.completed_folder_keys
        or date_name in state.bead_review_fingerprints
    ):
        return False
    if not is_bead_calibration_approved(shift_root, date_name):
        return False
    fingerprint = compute_bead_fingerprint(root_dir, date_name)
    if fingerprint is None:
        return False
    state.folder_catalog.setdefault(date_name, set()).add(BEAD_FOLDER_NAME)
    state.completed_folder_keys.add(bead_key)
    state.bead_review_fingerprints[date_name] = fingerprint
    return True


def scan_review_folder_names(date_dir: Path) -> set[str]:
    """只纳入有光谱的审核目录，找到首条即停止，不读取谱内容。"""
    try:
        with os.scandir(date_dir) as entries:
            return {
                entry.name for entry in entries
                if not entry.name.startswith(".") and entry.name not in SPECIAL_FOLDER_NAMES
                and entry.is_dir() and has_arc_data(entry.path)
            }
    except (FileNotFoundError, NotADirectoryError):
        return set()


def scan_review_catalog(root: Path) -> dict[str, set[str]]:
    """按日期收集实际存在的审核目录，供页面缓存与流水线自检共用。"""
    return {date: scan_review_folder_names(root / date) for date in scan_date_names(root)}


def scan_review_folders(
    root_dir: Path | str,
    date_names: list[str] | set[str] | tuple[str, ...] | None = None,
    folder_catalog: dict[str, set[str]] | None = None,
    completed_folder_keys: set[str] | None = None,
) -> list[ReviewFolder]:
    """只扫描传入日期的直接子目录；目录清单可恢复已被移走的文件夹。"""
    root = Path(root_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"光谱根目录不存在：{root}")
    catalog = folder_catalog or {}
    selected_dates = set(date_names) if date_names is not None else set(scan_date_names(root))
    completed = completed_folder_keys or set()
    folders = []
    for date_name in sorted(selected_dates):
        date_dir = root / date_name
        physical_names = scan_review_folder_names(date_dir)
        names = physical_names | set(catalog.get(date_name, set()))
        for folder_name in sorted(names, key=build_natural_key):
            key = f"{date_name}/{folder_name}"
            # 已完成文件夹不再列举光谱：全库门禁检查会对所有日期调用本函数。
            if key in completed:
                continue
            folders.append(
                ReviewFolder(
                    key=key,
                    date_name=date_name,
                    folder_name=folder_name,
                    relative_paths=_collect_paths(root, date_dir / folder_name),
                )
            )
    return folders


def sync_folder_catalog(state: CleaningState, folders: list[ReviewFolder]) -> None:
    for folder in folders:
        state.folder_catalog.setdefault(folder.date_name, set()).add(folder.folder_name)


def refresh_completed_dates(state: CleaningState) -> None:
    state.completed_date_names = {
        date_name
        for date_name, folder_names in state.folder_catalog.items()
        if folder_names - {BEAD_FOLDER_NAME} and state.is_catalog_complete(date_name)
    }


def _clear_folder_reviews(state: CleaningState, keys: set[str]) -> None:
    """只清除指定文件夹的审核进度与草稿，保留目录清单和已提交的移除记录。"""
    state.completed_folder_keys.difference_update(keys)
    for key in keys:
        state.folder_page_indices.pop(key, None)
    prefixes = tuple(f"{key}/" for key in keys)
    state.marked_paths = {path for path in state.marked_paths if not path.startswith(prefixes)}
    state.mark_reasons = {
        path: reasons for path, reasons in state.mark_reasons.items() if not path.startswith(prefixes)
    }


def discard_removed_folder(state: CleaningState, folder: ReviewFolder) -> None:
    """移除已物理删除文件夹的清洗记录，避免目录清单继续制造待审核项。"""
    folder_names = state.folder_catalog.get(folder.date_name)
    if folder_names is not None:
        folder_names.discard(folder.folder_name)
        if not folder_names:
            state.folder_catalog.pop(folder.date_name, None)
    if state.current_folder_key == folder.key:
        state.current_folder_key = None
    _clear_folder_reviews(state, {folder.key})
    if folder.folder_name == BEAD_FOLDER_NAME:
        state.bead_review_fingerprints.pop(folder.date_name, None)
    refresh_completed_dates(state)


def reopen_date_review(
    state: CleaningState,
    date_name: str,
    folders: list[ReviewFolder],
    *,
    selected_names: set[str] | None = None,
    bead_fingerprint: str | None = None,
) -> list[ReviewFolder]:
    """folders 为当日完整清单。省略选择时复审整日，显式空选不改变任何状态。"""
    if any(folder.date_name != date_name for folder in folders):
        raise ValueError("复审文件夹必须属于所选日期")
    folder_names = {folder.folder_name for folder in folders}
    normal_names = folder_names - {BEAD_FOLDER_NAME}
    if selected_names is None:
        selected_names = normal_names
    elif not selected_names:
        return []
    elif not selected_names <= normal_names:
        raise ValueError("只能选择当日存在的普通样本文件夹")

    bead_key = f"{date_name}/{BEAD_FOLDER_NAME}"
    saved_fingerprint = state.bead_review_fingerprints.get(date_name)
    keep_bead_completed = (
        BEAD_FOLDER_NAME in folder_names
        and bead_key in state.completed_folder_keys
        and (
            saved_fingerprint is None
            or bead_fingerprint is None
            or saved_fingerprint == bead_fingerprint
        )
    )
    # 小球单独按指纹判断，不能随普通样本的全选一起重置。
    reopened = [
        folder for folder in folders
        if folder.folder_name in selected_names
        or (folder.folder_name == BEAD_FOLDER_NAME and not keep_bead_completed)
    ]
    if selected_names == normal_names:
        discard_removed_date(state, date_name)
    else:
        _clear_folder_reviews(state, {folder.key for folder in reopened})
    if keep_bead_completed:
        state.completed_folder_keys.add(bead_key)
        fingerprint = bead_fingerprint if bead_fingerprint is not None else saved_fingerprint
        if fingerprint is not None:
            state.bead_review_fingerprints[date_name] = fingerprint
    else:
        state.bead_review_fingerprints.pop(date_name, None)
    if folder_names:
        state.folder_catalog[date_name] = folder_names
    refresh_completed_dates(state)
    state.current_date_name = date_name if reopened else None
    state.current_folder_key = None
    return reopened


def run_reopen_review(
    root: Path, shift_root: Path, state: PipelineState, date: str,
    expected_names: set[str], selected_names: set[str],
) -> list[ReviewFolder]:
    """确认时重扫目录，名单过期则不写入。复审状态与普通样本来源记录一起提交。"""
    names = scan_review_folder_names(root / date)
    if names != expected_names or not selected_names or not selected_names <= names - {BEAD_FOLDER_NAME}:
        return []
    working = state.copy()
    if BEAD_FOLDER_NAME in names:
        sync_legacy_approved_bead(root, shift_root, working.cleaning, date)
    folders = [ReviewFolder(f"{date}/{name}", date, name, ()) for name in sorted(names, key=build_natural_key)]
    reopened = reopen_date_review(
        working.cleaning, date, folders, selected_names=selected_names,
        bead_fingerprint=compute_bead_fingerprint(root, date) if BEAD_FOLDER_NAME in names else None,
    )
    keys = [f"{date}/{name}" for name in selected_names]
    mark_folders_reviewed(root, keys, reviewed=False, state=working)
    state.__dict__.update(working.__dict__)
    return reopened


def discard_removed_date(state: CleaningState, date_name: str) -> None:
    """移除已物理删除日期的全部清洗记录。"""
    if state.current_date_name == date_name:
        state.current_date_name = None
        state.current_folder_key = None
    state.folder_catalog.pop(date_name, None)
    state.bead_review_fingerprints.pop(date_name, None)
    prefix = f"{date_name}/"
    state.completed_folder_keys = {
        key for key in state.completed_folder_keys if not key.startswith(prefix)
    }
    state.folder_page_indices = {
        key: value
        for key, value in state.folder_page_indices.items()
        if not key.startswith(prefix)
    }
    state.marked_paths = {path for path in state.marked_paths if not path.startswith(prefix)}
    state.mark_reasons = {
        path: reasons
        for path, reasons in state.mark_reasons.items()
        if not path.startswith(prefix)
    }
    state.completed_date_names.discard(date_name)
    refresh_completed_dates(state)


def _invalidate_bead_calibration(root: Path, shift_root: Path, date_name: str, reason: str) -> bool:
    """撤销旧拟合及普通样本的校准状态，保留普通样本的审核结论。"""
    if not invalidate_calibration_report(shift_root, date_name, reason=reason):
        return False
    payload = load_folder_lineage(root)
    if payload["folders"]:
        record_cosmic_regeneration(payload, f"{date_name}/{BEAD_FOLDER_NAME}", bead=True, operation=reason)
        write_folder_lineage(root, payload)
    return True


def reconcile_bead_reviews(root: Path, shift_root: Path, pipeline: PipelineState) -> bool:
    """只核对已登记的小球，旧版未登记的日期仍可根据历史审批补齐。"""
    state = pipeline.cleaning
    changed = False
    dates = {date for date, names in state.folder_catalog.items() if BEAD_FOLDER_NAME in names}
    for date_name in dates | state.bead_review_fingerprints.keys():
        key = f"{date_name}/{BEAD_FOLDER_NAME}"
        saved = state.bead_review_fingerprints.get(date_name)
        if key in state.completed_folder_keys:
            current = compute_bead_fingerprint(root, date_name)
            if current is not None and saved in (None, current):
                if saved is None:
                    state.bead_review_fingerprints[date_name] = current
                    changed = True
                continue
        # 已明确待审的日期也可能残留旧版批准报告，不能再据此恢复完成状态。
        invalidated = _invalidate_bead_calibration(root, shift_root, date_name, "bead_changed")
        if invalidated or key in state.completed_folder_keys or saved is not None:
            state.completed_folder_keys.discard(key)
            state.bead_review_fingerprints.pop(date_name, None)
            pipeline.affine_completed_dates.discard(date_name)
            invalidate_downstream(pipeline, [date_name])
            changed = True
    return changed


def _prune_empty_shift_dirs(shift: Path, catalog: dict[str, set[str]]) -> None:
    """仅移除空的校准目录或失去来源的空目录，不跟随链接，不递归删除。"""
    if not shift.is_dir() or shift.is_symlink() or shift.is_junction():
        return
    for date in scan_date_names(shift):
        directory = shift / date
        if directory.is_symlink() or directory.is_junction():
            continue
        sources = catalog.get(date, set())
        try:
            with os.scandir(directory) as entries:
                children = [
                    Path(e.path) for e in entries
                    if e.name not in sources and not e.name.startswith(".") and e.is_dir(follow_symlinks=False)
                ]
            for child in children:
                if not child.is_junction() and not any(child.iterdir()):
                    child.rmdir()
            if not any(directory.iterdir()):
                directory.rmdir()
        except OSError:
            # 并发发布、占用或权限不足时留待下次扫描。
            continue


def _reconcile_unbuilt_dates(root: Path, pipeline: PipelineState, active: set[str]) -> bool:
    """已有建集记录或仍有校准文件的日期留待显式同步，避免掩盖下游残留。"""
    report = pipeline.dataset_builds.get("full_init")
    if not report:
        return False
    pending = set(report.get("pending_dates", ()))
    candidates = pending - active - pipeline.init_generated_dates - set(report.get("source_dates", ()))
    if not candidates:
        return False
    candidates.difference_update(item["source"].partition("/")[0] for item in report.get("test_exports", ()))
    candidates = {
        date for date in candidates
        if _parse_date_name(date) and not (root.parent / "shift_data" / date).exists()
    }
    if not candidates:
        return False
    retired = retire_unbuilt_dates(root, candidates)
    if not retired:
        return False
    set_full_init_pending_dates(report, pending - retired)
    return True


def reconcile_cleaning_records(
    root_dir: Path | str, pipeline: PipelineState, *, physical_catalog: dict[str, set[str]] | None = None,
) -> bool:
    """核对活动审核状态、小球指纹和无来源待办，清理空校准目录。"""
    root = Path(root_dir).resolve()
    if not root.is_dir():
        return False
    if physical_catalog is None:
        physical_catalog = scan_review_catalog(root)
    shift = root.parent / "shift_data"
    _prune_empty_shift_dirs(shift, physical_catalog)
    changed = reconcile_bead_reviews(root, shift, pipeline)
    state = pipeline.cleaning
    known = state.folder_catalog.keys() | state.bead_review_fingerprints.keys()
    known.update(key.partition("/")[0] for key in state.completed_folder_keys)
    for date_name in known:
        physical_names = physical_catalog.get(date_name)
        if not physical_names:
            discard_removed_date(state, date_name)
            changed = True
            continue
        names = state.folder_catalog.setdefault(date_name, set())
        if physical_names - names:
            if BEAD_FOLDER_NAME in physical_names - names:
                sync_legacy_approved_bead(root, shift, state, date_name)
            names.update(physical_names)
            changed = True
        for folder_name in names - physical_names:
            discard_removed_folder(
                state,
                ReviewFolder(f"{date_name}/{folder_name}", date_name, folder_name, ()),
            )
            changed = True
    before_dates = set(state.completed_date_names)
    refresh_completed_dates(state)
    active = {date for date, names in physical_catalog.items() if names - {BEAD_FOLDER_NAME}}
    if pipeline.affine_completed_dates - active:
        pipeline.affine_completed_dates.intersection_update(active)
        changed = True
    if state.current_date_name and state.current_date_name not in active:
        state.current_date_name = state.current_folder_key = None
        changed = True
    retired = _reconcile_unbuilt_dates(root, pipeline, active)
    return changed or retired or before_dates != state.completed_date_names


def mark_paths(state: CleaningState, paths: set[str] | list[str] | tuple[str, ...], reason: str) -> None:
    for path in paths:
        normalized = str(path).replace("\\", "/")
        state.marked_paths.add(normalized)
        state.mark_reasons.setdefault(normalized, set()).add(reason)


def unmark_paths(state: CleaningState, paths: set[str] | list[str] | tuple[str, ...]) -> None:
    for path in paths:
        normalized = str(path).replace("\\", "/")
        state.marked_paths.discard(normalized)
        state.mark_reasons.pop(normalized, None)


def toggle_mark_path(state: CleaningState, relative_path: str) -> bool:
    """切换单条光谱的待移除状态，返回切换后的状态。"""
    normalized = str(relative_path).replace("\\", "/")
    if normalized in state.marked_paths:
        unmark_paths(state, [normalized])
        return False
    mark_paths(state, [normalized], "manual_selection")
    return True


def folder_has_pending(state: CleaningState, folder: ReviewFolder) -> bool:
    return bool(state.marked_paths.intersection(folder.relative_paths))


def complete_folder(
    state: CleaningState,
    folder: ReviewFolder,
    *,
    bead_fingerprint: str | None = None,
) -> None:
    if folder_has_pending(state, folder):
        raise ValueError("该文件夹还有未提交的待移除光谱")
    state.folder_catalog.setdefault(folder.date_name, set()).add(folder.folder_name)
    state.completed_folder_keys.add(folder.key)
    if folder.folder_name == BEAD_FOLDER_NAME and bead_fingerprint is not None:
        state.bead_review_fingerprints[folder.date_name] = bead_fingerprint
    state.current_folder_key = None
    refresh_completed_dates(state)


def advance_review(state: CleaningState, dates: list[str], folder_keys: Iterable[str] = ()) -> None:
    """沿当前目录的自然排序前进，当天没有待审文件夹时切换日期。"""
    state.current_folder_key = next((key for key in folder_keys if key not in state.completed_folder_keys), None)
    if state.current_folder_key is None:
        state.current_date_name = next((date for date in dates if date not in state.completed_date_names), None)


def commit_folder_review(
    root: Path, state: PipelineState, folder: ReviewFolder, dates: list[str], catalog: dict[str, ReviewFolder],
) -> None:
    """只提交审核结论。待移除光谱必须先显式处理，避免空提交也备份整个数据库。"""
    working = state.copy()
    is_bead = folder.folder_name == BEAD_FOLDER_NAME
    fingerprint = compute_bead_fingerprint(root, folder.date_name) if is_bead else None
    complete_folder(working.cleaning, folder, bead_fingerprint=fingerprint)
    if not (root / folder.key).exists():
        discard_removed_folder(working.cleaning, folder)
    advance_review(working.cleaning, dates, (key for key in catalog if key != folder.key))
    if is_bead:
        write_pipeline_state(lineage_path(root), working)
    else:
        mark_folders_reviewed(root, [folder.key], state=working)
    state.__dict__.update(working.__dict__)


def commit_paths(
    root_dir: Path | str,
    state: PipelineState,
    state_path: Path | str,
    paths: set[str] | list[str] | tuple[str, ...],
    reason: str | None = None,
    shift_root: Path | str | None = None,
) -> CommitResult:
    """把指定光谱移入可恢复目录，并立刻保存状态和提交日志。"""
    root = Path(root_dir).resolve()
    shift_base = Path(shift_root).resolve() if shift_root is not None else root.parent / "shift_data"
    target_root = root / MANUAL_DELETE_RELATIVE
    normalized = sorted({str(path).replace("\\", "/") for path in paths})
    moved, missing, moves = [], [], {}
    purged: list[str] = []
    for relative in normalized:
        source, target = (root / relative).resolve(), (target_root / relative).resolve()
        if not source.is_relative_to(root) or not target.is_relative_to(target_root) or source.is_relative_to(root / "delete"):
            raise ValueError(f"拒绝处理源目录之外的路径：{relative}")
        if source.is_file():
            # 小球谱只服务日期级仿射，删掉即永久删除，不进入人工删除区。
            parts = relative.split("/")
            if len(parts) >= 2 and parts[1] == BEAD_FOLDER_NAME:
                purged.append(relative)
            else:
                moves[source] = target
                moved.append(relative)
        elif not target.is_file():
            missing.append(relative)
    dates = {relative.split("/", 1)[0] for relative in moved + purged}
    purged_dates = {relative.split("/", 1)[0] for relative in purged}
    snapshots = [lineage_path(root), Path(state_path), Path(state_path).parent / COMMIT_LOG_NAME]
    snapshots.extend(shift_base / date / SHIFT_DIR_NAME / "affine.json" for date in purged_dates)
    # 归档目标尚无父目录时，回滚也移除这次新建的目录树。
    archive_paths = set()
    for target in moves.values():
        while not target.parent.exists():
            target = target.parent
        archive_paths.add(target)
    spectrum_paths = [*moves, *archive_paths, *(root / relative for relative in purged)]
    working = state.copy()
    cleaning = working.cleaning
    # 同卷快照放在日期目录之外，让移空的来源目录仍能在事务内清理。
    with preserve_paths(snapshots), preserve_paths(spectrum_paths, backup_dir=root):
        if dates:
            initialize_folder_lineage(root, date_names=dates)
        move_files(moves)
        if moved:
            record_manual_move(root, moved, reason or "manual_selection")
        # 小球谱直接永久删除，不写人工删除记录；失败时恢复谱和校准状态。
        for relative in purged:
            (root / relative).unlink()
            remove_empty_parent_directories((root / relative).parent, root)
        for date_name in purged_dates:
            _invalidate_bead_calibration(root, shift_base, date_name, "bead_purged")
            working.affine_completed_dates.discard(date_name)
            cleaning.completed_folder_keys.discard(f"{date_name}/{BEAD_FOLDER_NAME}")
            cleaning.bead_review_fingerprints.pop(date_name, None)
        reasons = {}
        purged_set = set(purged)
        for relative in normalized:
            if relative in missing:
                continue
            cleaning.marked_paths.discard(relative)
            if relative in purged_set:
                cleaning.committed_paths.discard(relative)
            else:
                cleaning.committed_paths.add(relative)
            path_reasons = set(cleaning.mark_reasons.pop(relative, set()))
            if reason:
                path_reasons.add(reason)
            reasons[relative] = sorted(path_reasons)
        for relative in moved:
            remove_empty_parent_directories((root / relative).parent, root)
        invalidate_downstream(working, dates)
        refresh_completed_dates(cleaning)
        write_pipeline_state(state_path, working)
        if moved or purged:
            timestamp = datetime.now().astimezone().isoformat()
            payload = {"committed_at": timestamp, "paths": moved, "reasons": reasons}
            if purged:
                payload["purged_paths"] = purged
            append_json_line(Path(state_path).parent / COMMIT_LOG_NAME, payload)
    state.__dict__.update(working.__dict__)
    missing_set = set(missing)
    return CommitResult(tuple(relative for relative in normalized if relative not in missing_set), tuple(missing))


def commit_folder_items(
    root_dir: Path | str,
    state: PipelineState,
    state_path: Path | str,
    folder: ReviewFolder,
) -> CommitResult:
    """整夹归档到 cosmic/delete/folder_delete，只标记 init 待重建。"""
    if folder.key != f"{folder.date_name}/{folder.folder_name}":
        raise ValueError("审核文件夹与归档路径不一致")
    working = state.copy()
    with stage_folder_removal(root_dir, folder.key, state_path=state_path) as result:
        paths = tuple(result["moved_paths"])
        working.cleaning.committed_paths.update(paths)
        discard_removed_folder(working.cleaning, folder)
        invalidate_downstream(working, [folder.date_name])
        write_pipeline_state(state_path, working)
    state.__dict__.update(working.__dict__)
    return CommitResult(paths, ())


__all__ = [
    "CommitResult",
    "ReviewFolder",
    "SPECIAL_FOLDER_NAMES",
    "SpectrumItem",
    "advance_review",
    "commit_folder_items",
    "commit_folder_review",
    "commit_paths",
    "complete_folder",
    "compute_bead_fingerprint",
    "discard_removed_date",
    "discard_removed_folder",
    "folder_has_pending",
    "is_bead_calibration_approved",
    "mark_paths",
    "refresh_completed_dates",
    "reconcile_bead_reviews",
    "reconcile_cleaning_records",
    "reopen_date_review",
    "run_reopen_review",
    "scan_date_names",
    "scan_review_catalog",
    "scan_review_folder_names",
    "scan_review_folders",
    "sync_folder_catalog",
    "sync_legacy_approved_bead",
    "toggle_mark_path",
    "unmark_paths",
]
