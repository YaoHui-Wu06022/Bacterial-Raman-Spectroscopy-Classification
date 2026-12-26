"""按当前磁盘重建流水线记录（走向树 + 页面状态）。

"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from ramanv2.data.arc_data import count_arc_data, iter_arc_data_paths
from ramanv2.data.naming import BEAD_FOLDER_NAME, MANUAL_DELETE_RELATIVE
from ramanv2.common.paths import build_natural_key
from ramanv2.data.calibration.affine import load_calibration_report
from ramanv2.data.datasets import resolve_project_root_for_dataset_dir
from ramanv2.data.hierarchy_spec import HierarchySpec
from ramanv2.data.profiles import resolve_selection
from ramanv2.pipeline.cleaning import compute_bead_fingerprint, reconcile_bead_reviews, scan_date_names
from ramanv2.pipeline.init_report import update_init_report_counts
from ramanv2.pipeline.lineage import (
    is_folder_reviewed,
    initialize_folder_lineage,
    lineage_path,
    write_folder_lineage,
    sync_pipeline_state_from_lineage,
)
from ramanv2.pipeline.state import (
    invalidate_downstream,
    load_pipeline_state,
    pipeline_state_path_for_spec,
    write_pipeline_state,
)


FOLDER_DELETED_STATUS = "folder_deleted"
INIT_DIR_NAME = "init"


def approved_affine_reports(shift_root: Path | str) -> dict[str, dict[str, object]]:
    """读出 ``shift_data`` 下所有状态为 ``manual_approved`` 的日期级仿射报告。"""
    root = Path(shift_root).resolve()
    reports: dict[str, dict[str, object]] = {}
    if not root.is_dir():
        return reports
    for date_dir in sorted(root.iterdir(), key=lambda item: build_natural_key(item.name)):
        if not date_dir.is_dir() or not date_dir.name.isdigit():
            continue
        report = load_calibration_report(root, date_dir.name)
        if report is not None and str(report.get("status", "")) == "manual_approved":
            reports[date_dir.name] = report
    return reports


def _sync_affine_reports(
    payload: dict[str, object],
    reports: dict[str, dict[str, object]],
    recorded_at: str,
) -> int:
    """按磁盘上的日期级审批更新仿射参数，失去审批的记录回到待校准。"""
    folders = payload.get("folders", {})
    if not isinstance(folders, dict):
        return 0
    filled = 0
    for record in folders.values():
        if not isinstance(record, dict):
            continue
        report = reports.get(str(record.get("date", "")), {})
        scale = report.get("scale")
        offset = report.get("offset")
        if scale is None or offset is None:
            affine = record.get("affine")
            if isinstance(affine, dict) and affine.get("status") == "approved":
                record["affine"] = {"status": "pending", "version": None, "scale": None, "offset": None}
                record["updated_at"] = recorded_at
            continue
        approved_at = str(report.get("approved_at") or recorded_at)
        record["affine"] = {
            "status": "approved",
            "version": approved_at,
            "scale": float(scale),
            "offset": float(offset),
            "approved_at": approved_at,
        }
        record["updated_at"] = recorded_at
        filled += 1
    return filled


def _manual_deleted_paths(data_root: Path) -> set[str]:
    """人工删除区当前的全部相对路径，等价于清洗提交记录。"""
    base = data_root / MANUAL_DELETE_RELATIVE
    if not base.is_dir():
        return set()
    return {
        path.relative_to(base).as_posix()
        for path in iter_arc_data_paths(base, recursive=True)
    }


def _folder_catalog(payload: dict[str, object]) -> dict[str, set[str]]:
    """目录清单只收活动区与人工删除区的文件夹；整夹删除的已不在待审核范围。"""
    folders = payload.get("folders", {})
    catalog: dict[str, set[str]] = {}
    if not isinstance(folders, dict):
        return catalog
    for record in folders.values():
        if not isinstance(record, dict):
            continue
        if str(record.get("folder_status", "")) == FOLDER_DELETED_STATUS:
            continue
        date_name = str(record.get("date", ""))
        folder_name = str(record.get("folder", ""))
        if not date_name or not folder_name:
            continue
        catalog.setdefault(date_name, set()).add(folder_name)
    return catalog


def _direct_init_folders(
    init_root: Path,
    referenced: set[Path],
    hierarchy: HierarchySpec,
) -> tuple[list[str], int]:
    """列出直接放进 ``init``、没有 cosmic 来源的组。

    这类组（例如只有处理结果、没有原始采集目录的 ``20261027`` 批次）不参与走向树，
    因此不会出现在任何 ``outputs.init`` 里；单独记一份，让 ``init`` 的账目能对平。
    """
    names: list[str] = []
    files = 0
    if not init_root.is_dir():
        return names, files
    leaf_depth = max(hierarchy.directory_depth, 1) + 1
    for group in sorted(init_root.rglob("*"), key=lambda item: build_natural_key(item.as_posix())):
        if not group.is_dir() or len(group.relative_to(init_root).parts) != leaf_depth:
            continue
        if group.resolve() in referenced:
            continue
        count = count_arc_data(group)
        if not count:
            continue
        names.append(group.relative_to(init_root).as_posix())
        files += count
    return names, files


def _prune_missing_outputs(payload: dict[str, object]) -> dict[str, int]:
    """清空指向已不存在路径的 ``outputs`` 条目。

    重建以磁盘为准：``init`` 被整体迁到 ``init_test``、或来源被整夹删除后，残留的旧路径
    会让下游误以为产物仍在——``collect_init_export_sources`` 会把不存在的目录当成可导出来源，
    ``sync_pipeline_state_from_lineage`` 也会错误地把日期算成已生成。
    """
    folders = payload.get("folders", {})
    counts = {"init": 0, "test": 0, "shift": 0, "profiles": 0}
    if not isinstance(folders, dict):
        return counts
    for record in folders.values():
        if not isinstance(record, dict):
            continue
        outputs = record.get("outputs")
        if not isinstance(outputs, dict):
            continue
        for name in ("init", "test", "shift"):
            value = outputs.get(name)
            if value and not Path(value).is_dir():
                outputs[name] = None
                counts[name] += 1
        profiles = outputs.get("profiles")
        if isinstance(profiles, dict):
            for key in [key for key, value in profiles.items() if not (value and Path(value).is_dir())]:
                profiles.pop(key, None)
                counts["profiles"] += 1
    return counts


def _rebuild_full_init_report(
    payload: dict[str, object],
    init_root: Path,
    test_root: Path | None,
    hierarchy: HierarchySpec,
) -> dict[str, object]:
    """按走向记录里的 ``outputs`` 与磁盘计数重写 ``dataset_builds.full_init``。

    ``test_exports`` 是「来源 → init_test 目标」的唯一权威映射：``init_test`` 的目录名由
    ``{前缀}{日期}_{序号}`` 生成，来源名不会留在磁盘上，因此本函数只做汇总，不重新推导路由。
    """
    folders = payload.get("folders", {})
    test_exports: list[dict[str, object]] = []
    date_stats: dict[str, dict[str, int]] = {}
    referenced: set[Path] = set()
    source_files = 0
    init_files = 0
    if isinstance(folders, dict):
        for source_id, record in folders.items():
            if not isinstance(record, dict):
                continue
            if str(record.get("folder_status", "")) == FOLDER_DELETED_STATUS:
                continue
            date_name = str(record.get("date", ""))
            stats = date_stats.setdefault(
                date_name,
                {"source_files": 0, "output_files": 0, "folder_count": 0, "test_files": 0},
            )
            stats["folder_count"] += 1
            active = int(record.get("active_file_count") or 0)
            stats["source_files"] += active
            source_files += active
            outputs = record.get("outputs")
            if not isinstance(outputs, dict):
                continue
            init_path = outputs.get("init")
            if init_path:
                referenced.add(Path(init_path).resolve())
                count = count_arc_data(Path(init_path))
                init_files += count
                stats["output_files"] += count
            test_path = outputs.get("test")
            if test_path:
                target = Path(test_path)
                count = count_arc_data(target)
                stats["output_files"] += count
                stats["test_files"] += count
                test_exports.append(
                    {
                        "source": str(source_id),
                        "source_name": str(record.get("folder", "")),
                        "target": target.name,
                        "genus": str(record.get("genus", "")),
                        "date": date_name,
                        "file_count": count,
                    }
                )
    dates = sorted(date_stats, key=build_natural_key)
    direct_folders, direct_files = _direct_init_folders(init_root, referenced, hierarchy)
    report = {
        "status": "ready",
        "mode": "full",
        "rebuilt_from_disk": True,
        "source_dates": dates,
        "eligible_dates": dates,
        "skipped_dates": [],
        "date_status": {name: {"status": "eligible"} for name in dates},
        "conflict_dates": [],
        "direct_init_folders": direct_folders,
        "direct_init_files": direct_files,
        "init_disk_files": init_files + direct_files,
        "date_stats": date_stats,
        "init_root": str(init_root),
        "test_root": str(test_root) if test_root is not None else None,
        "test_exports": sorted(test_exports, key=lambda entry: build_natural_key(str(entry["source"]))),
    }
    update_init_report_counts(report, init_files + direct_files, source_files=source_files, include_empty_test_folders=True)
    return report


def rebuild_pipeline_records(
    data_root: Path | str,
    shift_root: Path | str,
    mapping: object | None = None,
    state_path: Path | str | None = None,
    *,
    init_root: Path | str | None = None,
    test_root: Path | str | None = None,
    dataset_id: str = "",
) -> dict[str, object]:
    """按当前磁盘重写 ``folder_lineage.json`` 与 ``state.json``，返回统计摘要。"""
    root = Path(data_root).resolve()
    shift = Path(shift_root).resolve()
    dataset_root = root.parent
    project_root = resolve_project_root_for_dataset_dir(dataset_root)
    selection = resolve_selection(dataset_id=dataset_id, project_root=project_root)
    init_target = Path(init_root).resolve() if init_root is not None else dataset_root / INIT_DIR_NAME
    test_target = Path(test_root).resolve() if test_root is not None else selection.test_root
    target_state = (
        Path(state_path)
        if state_path is not None
        else pipeline_state_path_for_spec(selection.spec)
    )
    recorded_at = datetime.now(timezone.utc).isoformat()

    state = load_pipeline_state(target_state)
    reconcile_bead_reviews(root, shift, state)
    payload = initialize_folder_lineage(root, mapping)
    reports = approved_affine_reports(shift)
    affine_backfilled = _sync_affine_reports(payload, reports, recorded_at)
    pruned = _prune_missing_outputs(payload)
    payload["updated_at"] = recorded_at
    write_folder_lineage(root, payload)

    full_report = _rebuild_full_init_report(
        payload,
        init_target,
        test_target if test_target.is_dir() else None,
        selection.hierarchy,
    )
    catalog = _folder_catalog(payload)
    committed = _manual_deleted_paths(root)
    state.dataset_builds["full_init"] = full_report
    folders = payload.get("folders", {})
    # 只保留走向中有依据的已审核状态，缺失记录的文件夹重新排队。
    completed_keys = {
        f"{date_name}/{folder_name}"
        for date_name, folder_names in catalog.items()
        for folder_name in folder_names
        if is_folder_reviewed(folders[f"{date_name}/{folder_name}"])
    }
    bead_fingerprints: dict[str, str] = {}
    pending_beads = set()
    for date_name in scan_date_names(root):
        bead_fingerprint = state.cleaning.bead_review_fingerprints.get(date_name) or compute_bead_fingerprint(root, date_name)
        if bead_fingerprint is None:
            continue
        catalog.setdefault(date_name, set()).add(BEAD_FOLDER_NAME)
        bead_key = f"{date_name}/{BEAD_FOLDER_NAME}"
        report = reports.get(date_name)
        legacy_approved = (
            BEAD_FOLDER_NAME not in state.cleaning.folder_catalog.get(date_name, set())
            and report is not None and report.get("mode") != "identity"
        )
        if bead_key in state.cleaning.completed_folder_keys or legacy_approved:
            completed_keys.add(bead_key)
            bead_fingerprints[date_name] = bead_fingerprint
        else:
            pending_beads.add(date_name)
    state.cleaning.folder_catalog = catalog
    state.cleaning.committed_paths = committed
    state.cleaning.completed_folder_keys = completed_keys
    state.cleaning.bead_review_fingerprints = bead_fingerprints
    sync_pipeline_state_from_lineage(root, state)
    invalidate_downstream(state, pending_beads)
    state.cleaning.marked_paths = set()
    state.cleaning.mark_reasons = {}
    state.cleaning.folder_page_indices = {}
    state.cleaning.current_date_name = None
    state.cleaning.current_folder_key = None
    write_pipeline_state(target_state, state)

    folder_records = folders.values() if isinstance(folders, dict) else ()
    status_counts: dict[str, int] = {}
    for record in folder_records:
        if isinstance(record, dict):
            key = str(record.get("folder_status", "unknown"))
            status_counts[key] = status_counts.get(key, 0) + 1
    return {
        "lineage_path": str(lineage_path(root)),
        "state_path": str(target_state),
        "folder_count": sum(status_counts.values()),
        "status_counts": status_counts,
        "date_count": len(catalog),
        "approved_affine_dates": len(reports),
        "affine_backfilled_folders": affine_backfilled,
        "pruned_outputs": pruned,
        "committed_paths": len(committed),
        "cleaning_completed_dates": len(state.cleaning.completed_date_names),
        "init_generated_dates": len(state.init_generated_dates),
        "test_folder_count": int(full_report["test_folder_count"]),
        "test_files": int(full_report["test_files"]),
        "init_files": int(full_report["init_output_files"]),
        "direct_init_folders": list(full_report["direct_init_folders"]),
        "direct_init_files": int(full_report["direct_init_files"]),
        "init_disk_files": int(full_report["init_disk_files"]),
        "source_files": int(full_report["source_files"]),
    }


__all__ = ["approved_affine_reports", "rebuild_pipeline_records"]
