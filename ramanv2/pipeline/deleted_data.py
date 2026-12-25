"""从人工清洗删除目录恢复普通光谱。"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ramanv2.data.arc_data import (
    count_arc_data,
    list_arc_data_paths,
    read_arc_data,
)
from ramanv2.data.naming import BEAD_FOLDER_NAME, FOLDER_DELETE_RELATIVE, MANUAL_DELETE_RELATIVE, is_date_name, parse_folder_prefix
from ramanv2.common.file_ops import (
    append_json_line,
    move_files,
    preserve_paths,
    remove_empty_parent_directories,
)
from ramanv2.common.paths import build_natural_key
from ramanv2.data.calibration.affine import SHIFT_DIR_NAME, invalidate_calibration_report
from ramanv2.data.dataset_mapping import DatasetMapping
from ramanv2.pipeline.cleaning import compute_bead_fingerprint, discard_removed_date, refresh_completed_dates
from ramanv2.pipeline.lineage import (
    lineage_path,
    mark_folders_reviewed,
    record_purge,
    record_restore,
)
from ramanv2.pipeline.state import invalidate_downstream, load_pipeline_state, write_pipeline_state


RESTORE_LOG_NAME = "restore_log.jsonl"


@dataclass(frozen=True)
class DeletedSpectrum:
    """一条人工删除的普通光谱，relative_path 是原始数据相对路径。"""

    relative_path: str
    source_relative_path: str
    date_name: str
    folder_name: str
    file_name: str
    genus: str
    prefix: str


@dataclass(frozen=True)
class DeletedFolder:
    """一个整夹删除归档目录。"""

    relative_path: str
    source_relative_path: str
    date_name: str
    folder_name: str
    file_count: int


def _sub_directories(path: Path) -> list[os.DirEntry[str]]:
    """列出目录的直接子目录。

    用 ``os.scandir`` 而非 ``Path.iterdir`` + ``is_dir()``：Windows 上 ``DirEntry`` 的类型
    来自目录枚举结果，不产生逐项 ``stat``，整树扫描比 ``pathlib`` 快约 8 倍。
    """
    with os.scandir(path) as iterator:
        return [entry for entry in iterator if entry.is_dir()]


def scan_deleted_spectra(
    data_root: Path | str,
    dataset_mapping: DatasetMapping,
    species_name: str | None = None,
    date_name: str | None = None,
    include_bead: bool = False,
) -> list[DeletedSpectrum]:
    """只扫描 ``cosmic_data/delete/manual``，并忽略小球删除目录。"""
    root = Path(data_root).resolve()
    manual_root = root / MANUAL_DELETE_RELATIVE.as_posix()
    if not manual_root.is_dir():
        return []
    prefix_genus = dataset_mapping.prefix_to_group()
    records: list[DeletedSpectrum] = []
    for date_entry in sorted(_sub_directories(manual_root), key=lambda entry: build_natural_key(entry.name)):
        if date_name is not None and date_entry.name != str(date_name):
            continue
        if not date_entry.name.isdigit():
            continue
        for folder_entry in sorted(
            _sub_directories(Path(date_entry.path)),
            key=lambda entry: build_natural_key(entry.name),
        ):
            folder_name = folder_entry.name
            if folder_name == BEAD_FOLDER_NAME and not include_bead:
                continue
            prefix = parse_folder_prefix(folder_name, uppercase_enable=True)
            genus = prefix_genus.get(prefix, "")
            if species_name is not None and species_name not in {genus, prefix, folder_name}:
                continue
            for source in list_arc_data_paths(
                Path(folder_entry.path),
                key=lambda path: build_natural_key(path.name),
            ):
                relative = "/".join((date_entry.name, folder_name, source.name))
                records.append(
                    DeletedSpectrum(
                        relative_path=relative,
                        source_relative_path=f"{MANUAL_DELETE_RELATIVE.as_posix()}/{relative}",
                        date_name=date_entry.name,
                        folder_name=folder_name,
                        file_name=source.name,
                        genus=genus,
                        prefix=prefix,
                    )
                )
    return records


def scan_deleted_folders(data_root: Path | str) -> list[DeletedFolder]:
    """只扫描 ``cosmic_data/delete/folder_delete`` 中的完整文件夹。"""
    root = Path(data_root).resolve() / FOLDER_DELETE_RELATIVE
    if not root.is_dir():
        return []
    records: list[DeletedFolder] = []
    for date_entry in sorted(
        (entry for entry in _sub_directories(root) if entry.name.isdigit()),
        key=lambda entry: build_natural_key(entry.name),
    ):
        for folder_entry in sorted(
            _sub_directories(Path(date_entry.path)),
            key=lambda entry: build_natural_key(entry.name),
        ):
            file_count = count_arc_data(Path(folder_entry.path), recursive=True)
            if not file_count:
                continue
            relative = f"{date_entry.name}/{folder_entry.name}"
            records.append(
                DeletedFolder(
                    relative_path=relative,
                    source_relative_path=f"{FOLDER_DELETE_RELATIVE.as_posix()}/{relative}",
                    date_name=date_entry.name,
                    folder_name=folder_entry.name,
                    file_count=file_count,
                )
            )
    return records


def _normalize_manual_relative_paths(
    selected_relative_paths: list[str] | tuple[str, ...] | set[str],
) -> list[str]:
    prefix = f"{MANUAL_DELETE_RELATIVE.as_posix()}/"
    normalized = {
        path[len(prefix):] if path.startswith(prefix) else path
        for path in (str(item).replace("\\", "/") for item in selected_relative_paths)
    }
    return sorted(normalized, key=build_natural_key)


def restore_deleted_spectra(
    data_root: Path | str,
    shift_root: Path | str,
    state_path: Path | str,
    dataset_mapping: DatasetMapping,
    selected_relative_paths: list[str] | tuple[str, ...] | set[str],
) -> dict[str, object]:
    """恢复同一类型的单条归档谱。普通谱使 init 待重建，小球谱使仿射待校准。"""
    root = Path(data_root).resolve()
    shift_base = Path(shift_root).resolve()
    selected = _normalize_manual_relative_paths(selected_relative_paths)
    if not selected:
        raise ValueError("至少选择一条需要恢复的光谱")
    records = {
        item.relative_path: item
        for item in scan_deleted_spectra(root, dataset_mapping, include_bead=True)
    }
    missing = [path for path in selected if path not in records]
    if missing:
        raise FileNotFoundError(f"人工删除光谱不存在：{missing}")
    chosen = [records[path] for path in selected]
    bead_count = sum(record.folder_name == BEAD_FOLDER_NAME for record in chosen)
    if 0 < bead_count < len(chosen):
        raise ValueError("小球光谱不能与普通采集光谱混合恢复")
    is_bead = bead_count == len(chosen)
    affected_dates = {record.date_name for record in chosen}
    dates = sorted(affected_dates, key=build_natural_key)
    manual_root = root / MANUAL_DELETE_RELATIVE

    source_raw: dict[str, Path] = {}
    raw_targets: dict[str, Path] = {}
    for record in chosen:
        if not is_bead and not record.genus:
            raise ValueError(f"删除文件夹前缀未映射：{record.folder_name}")
        raw_source = manual_root / record.relative_path
        raw_target = root / record.relative_path
        if not raw_source.is_file():
            raise FileNotFoundError(f"人工删除光谱不存在：{raw_source}")
        if raw_target.exists():
            raise FileExistsError(f"原始目标已存在：{raw_target}")
        raw_x, raw_y = read_arc_data(raw_source)
        if not raw_x.size or raw_x.size != raw_y.size:
            raise ValueError(f"无效光谱：{record.relative_path}")
        source_raw[record.relative_path] = raw_source
        raw_targets[record.relative_path] = raw_target

    log_path = Path(state_path).resolve().parent / RESTORE_LOG_NAME
    snapshots = [lineage_path(root), Path(state_path), log_path]
    snapshots.extend(root / date_name for date_name in affected_dates)
    snapshots.extend(manual_root / date_name for date_name in affected_dates)
    if is_bead:
        snapshots.extend(shift_base / date_name / SHIFT_DIR_NAME / "affine.json" for date_name in dates)
    with preserve_paths(snapshots):
        # 只从 cosmic_data/delete/manual 把原始谱移回原位，不派生任何 shift 输出。
        move_files({source_raw[record.relative_path]: raw_targets[record.relative_path] for record in chosen})
        for parent in {path.parent for path in source_raw.values()}:
            remove_empty_parent_directories(parent, root)
        if not is_bead:
            record_restore(root, selected)
        state = load_pipeline_state(state_path)
        items = []
        for record in chosen:
            state.cleaning.committed_paths.discard(record.relative_path)
            state.cleaning.marked_paths.discard(record.relative_path)
            state.cleaning.mark_reasons.pop(record.relative_path, None)
            state.cleaning.folder_catalog.setdefault(record.date_name, set()).add(record.folder_name)
            item = {
                "source_manual": str(source_raw[record.relative_path]),
                "cosmic": str(raw_targets[record.relative_path]),
                "date": record.date_name,
                "folder": record.folder_name,
            }
            if is_bead:
                state.cleaning.completed_folder_keys.add(f"{record.date_name}/{record.folder_name}")
                item["file"] = record.file_name
            else:
                item.update(genus=record.genus, prefix=record.prefix)
            items.append(item)
        recorded_at = datetime.now(timezone.utc).isoformat()
        if is_bead:
            for date_name in dates:
                bead_fingerprint = compute_bead_fingerprint(root, date_name)
                if bead_fingerprint is not None:
                    state.cleaning.bead_review_fingerprints[date_name] = bead_fingerprint
                invalidate_calibration_report(shift_base, date_name)
                state.affine_completed_dates.discard(date_name)
        else:
            invalidate_downstream(state, affected_dates)
            full_report = state.dataset_builds.get("full_init")
            if isinstance(full_report, dict):
                full_report["last_restore"] = {
                    "file_count": len(chosen), "dates": dates, "paths": selected, "recorded_at": recorded_at,
                }
        write_pipeline_state(state_path, state)
        operation = {"operation": "restore_bead" if is_bead else "restore", "recorded_at": recorded_at, "items": items}
        if is_bead:
            operation["dates"] = dates
        append_json_line(log_path, operation)
    return {
        "status": "bead_restored" if is_bead else "ready",
        "restored_file_count": len(chosen),
        "dates": dates,
        "paths": selected,
        "targets": sorted(
            {f"{record.date_name}/{record.folder_name}" for record in chosen},
            key=build_natural_key,
        ),
    }


def purge_deleted_spectra(
    data_root: Path | str,
    state_path: Path | str,
    selected_relative_paths: list[str] | tuple[str, ...] | set[str],
) -> dict[str, object]:
    """从人工删除区永久删除所选光谱，并清理因此变空的目录。

    这是不可恢复操作：文件直接 unlink，随后把走向记录标记为 purged、从清洗提交记录中
    移除。空文件夹会自下而上删除，直到 data_root 为止；活动区不受影响。
    """
    root = Path(data_root).resolve()
    manual_root = root / MANUAL_DELETE_RELATIVE.as_posix()
    selected = _normalize_manual_relative_paths(selected_relative_paths)
    if not selected:
        raise ValueError("至少选择一条需要彻底删除的光谱")
    paths: dict[str, Path] = {}
    for relative in selected:
        path = (manual_root / relative).resolve()
        if not path.is_relative_to(manual_root):
            raise ValueError(f"拒绝处理删除区之外的路径：{relative}")
        if not path.is_file():
            raise FileNotFoundError(f"人工删除光谱不存在：{path}")
        paths[relative] = path

    dates = sorted({path.split("/", 1)[0] for path in selected}, key=build_natural_key)
    log_path = Path(state_path).resolve().parent / RESTORE_LOG_NAME
    snapshots = [lineage_path(root), Path(state_path), log_path]
    snapshots.extend(manual_root / date_name for date_name in dates)
    with preserve_paths(snapshots):
        for path in paths.values():
            path.unlink()
        for parent in {path.parent for path in paths.values()}:
            remove_empty_parent_directories(parent, root)

        record_purge(root, selected)
        state = load_pipeline_state(state_path)
        for relative in selected:
            state.cleaning.committed_paths.discard(relative)

        # 整日期已无任何数据（活动或可恢复）时，仿射结论与清洗记录一并作废，
        # 否则该日期会以“待增量建 init”的形式残留在页面上。
        emptied = [
            date_name
            for date_name in dates
            if not any(
                (base / date_name).exists()
                for base in (root, root / MANUAL_DELETE_RELATIVE, root / FOLDER_DELETE_RELATIVE)
            )
        ]
        for date_name in emptied:
            discard_removed_date(state.cleaning, date_name)
            state.affine_completed_dates.discard(date_name)
        write_pipeline_state(state_path, state)

        append_json_line(
            log_path,
            {
                "operation": "purge",
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                "items": [
                    {
                        "source_manual": str(paths[relative]),
                        "date": relative.split("/", 1)[0],
                        "folder": relative.split("/")[1],
                        "file": "/".join(relative.split("/")[2:]),
                    }
                    for relative in selected
                ],
            },
        )
    return {
        "status": "purged",
        "purged_file_count": len(selected),
        "dates": dates,
        "paths": selected,
    }


def restore_deleted_folder(
    data_root: Path | str,
    state_path: Path | str,
    source_id: str,
) -> dict[str, object]:
    """把整夹删除归档整体移回 cosmic_data，并让该文件夹重新进入清洗队列。

    只改 cosmic 与清洗状态：不写 shift、不作废审核结论。shift 由仿射校准页的重建入口
    按已确认参数生成（重建时才作废该日期审核结论），init 由数据集获取页重建。
    """
    root = Path(data_root).resolve()
    source_id = str(source_id).replace("\\", "/")
    parts = source_id.split("/")
    if len(parts) != 2 or not is_date_name(parts[0]) or not parts[1] or parts[1] in {".", ".."}:
        raise ValueError("source_id 必须是 日期/文件夹")
    date_name, folder_name = parts
    archive = root / FOLDER_DELETE_RELATIVE / date_name / folder_name
    target = root / date_name / folder_name
    if any(root not in path.resolve().parents for path in (archive, target)):
        raise ValueError("恢复目录超出 cosmic 数据根目录")
    if not archive.is_dir():
        raise FileNotFoundError(f"整夹删除归档不存在：{archive}")
    if target.exists():
        raise FileExistsError(f"源文件夹目标已存在：{target}")
    files = list_arc_data_paths(
        archive,
        recursive=True,
        key=lambda item: build_natural_key(item.relative_to(archive).as_posix()),
    )
    if not files:
        raise ValueError(f"整夹删除归档没有光谱：{archive}")
    relative_paths = [
        f"{date_name}/{folder_name}/{item.relative_to(archive).as_posix()}"
        for item in files
    ]
    with preserve_paths([archive, target, lineage_path(root), Path(state_path)]):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(archive), str(target))
        remove_empty_parent_directories(archive.parent, root)
        record_restore(root, relative_paths)
        mark_folders_reviewed(root, [source_id], reviewed=False)
        state = load_pipeline_state(state_path)
        state.cleaning.folder_catalog.setdefault(date_name, set()).add(folder_name)
        # 整夹恢复后，清洗状态和走向记录都重新进入待审核。
        state.cleaning.completed_folder_keys.discard(f"{date_name}/{folder_name}")
        refresh_completed_dates(state.cleaning)
        invalidate_downstream(state, [date_name])
        write_pipeline_state(state_path, state)
    return {
        "status": "folder_restored",
        "source_id": source_id,
        "restored_file_count": len(files),
        "dates": [date_name],
        "paths": relative_paths,
        "targets": [f"{date_name}/{folder_name}"],
    }


__all__ = [
    "DeletedFolder",
    "DeletedSpectrum",
    "RESTORE_LOG_NAME",
    "purge_deleted_spectra",
    "restore_deleted_folder",
    "restore_deleted_spectra",
    "scan_deleted_folders",
    "scan_deleted_spectra",
]
