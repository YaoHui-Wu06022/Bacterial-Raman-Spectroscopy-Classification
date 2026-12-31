"""缺参数时计算小球仿射，已有参数时复用；所有派生重建共用同一内核。"""

from __future__ import annotations

import math
import shutil
from datetime import datetime, timezone
from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

from ramanv2.common import file_ops
from ramanv2.data.arc_data import count_arc_data, has_arc_data, is_arc_data_name
from ramanv2.data.count import summarize_dataset
from ramanv2.common.file_ops import create_temporary_path, preserve_paths, publish_directories, write_json
from ramanv2.data.naming import BEAD_FOLDER_NAME, CANONICAL_FOLDER_PATTERN, FOLDER_DELETE_RELATIVE, MANUAL_DELETE_RELATIVE, SPECIAL_FOLDER_NAMES
from ramanv2.common.paths import build_natural_key
from ramanv2.data.calibration.affine import (
    BEAD_INVALIDATION_REASONS,
    analyze_date,
    apply_folder_affine_compensation,
    approve_and_apply_date,
    build_corrected_date,
    build_corrected_folder,
    load_calibration_report,
)
from ramanv2.pipeline.lineage import apply_output_path, lineage_path, load_folder_lineage, write_folder_lineage, record_affine_approval, record_output_path
from ramanv2.pipeline.cleaning import scan_review_folder_names
from ramanv2.pipeline.init_builder import build_spectrum_folder
from ramanv2.pipeline.init_report import update_init_report_counts
from ramanv2.data.dataset_mapping import DatasetMapping
from ramanv2.data.plots.prefix import build_prefix_plots_for_groups
from ramanv2.data.profiles import TEST_ROOT_NAME
from ramanv2.pipeline.state import (
    PipelineState, invalidate_downstream, load_pipeline_state, set_full_init_pending_dates, write_pipeline_state,
)


def run_affine_calibration(
    source_root: Path | str,
    date_names: list[str],
    output_root: Path | str,
) -> list[dict[str, object]]:
    """已有合格参数直接重建；缺失才分析小球，失败保留旧日期产物。"""
    source = Path(source_root).resolve()
    output = Path(output_root).resolve()
    reports = []
    for date_name in sorted(set(date_names)):
        try:
            existing = _load_date_report(output, date_name)
            ready = existing is not None and existing.get("status") in {"ready", "limited_replicates"}
            parameters = None if ready else _parse_affine_parameters(existing, date_name)
            if parameters is not None:
                with _publish_shift_date(source, output, date_name, parameters) as (rebuilt, _):
                    result = {**existing, **rebuilt, "status": "manual_approved", "reused": True}
                reports.append(result)
                continue
            date_dir = source / date_name
            if not ready and not has_arc_data(date_dir / BEAD_FOLDER_NAME):
                reports.append({"date": date_name, "status": "skipped", "error": "缺少小球光谱"})
                continue
            with preserve_paths([output / date_name, lineage_path(source)]):
                analysis = existing if ready else analyze_date(date_dir, output)
                status = str(analysis.get("status", "needs_review"))
                if status not in {"ready", "limited_replicates"}:
                    reports.append({**analysis, "date": date_name, "status": status})
                    continue
                applied = approve_and_apply_date(date_dir, output)
                record_affine_approval(
                    source, date_name, applied.get("approved_at"), applied["scale"], applied["offset"],
                    shift_dir=output / date_name,
                )
                reports.append({**analysis, **applied, "date": date_name, "status": "manual_approved"})
        except (OSError, RuntimeError, ValueError, TypeError) as error:
            reports.append({"date": date_name, "status": "error", "error": str(error)})
    return reports


def run_date_rebuild(
    data_root: Path,
    shift_root: Path,
    state: PipelineState,
    state_file: Path,
    date_name: str,
) -> dict[str, object]:
    """仅复用参数重建所选日期的 shift；下游沿用已有待同步标记。"""
    parameters = load_date_affine_parameters(shift_root, date_name)
    if parameters is None:
        raise ValueError("缺少已确认的仿射参数，请先完成该日期校准")
    working = state.copy()
    with _publish_shift_date(
        data_root.resolve(), shift_root.resolve(), date_name, parameters, state_file=state_file,
    ) as (rebuilt, records):
        if any(record.get("date") == date_name and record.get("init_pending") for record in records.values()):
            invalidate_downstream(working, [date_name])
        working.affine_completed_dates.add(date_name)
        working.dataset_builds.pop("latest", None)
        write_pipeline_state(state_file, working)
    state.__dict__.update(working.__dict__)
    return rebuilt


def run_folder_offset(
    data_root: Path,
    shift_root: Path,
    init_root: Path,
    mapping: DatasetMapping,
    state: PipelineState,
    state_file: Path,
    source_id: str,
    delta: float,
    figure_root: Path,
) -> dict[str, object]:
    """平移源谱及归档，按原分流同步 init 或对应 init_test 组；失败整体回滚。"""
    if not math.isfinite(delta):
        raise ValueError("频移量必须是有限数值")
    if delta == 0:
        return {"changed_folders": [], "spectrum_count": 0}
    parts = source_id.split("/")
    if len(parts) != 2:
        raise ValueError("文件夹必须是 日期/文件夹")
    date_name, folder_name = parts
    if len(date_name) != 8 or not date_name.isascii() or not date_name.isdigit() or not folder_name or folder_name in {".", ".."} or "\\" in folder_name:
        raise ValueError("无效的源文件夹")
    root = data_root.resolve()
    folders = [root / date_name / folder_name, root / MANUAL_DELETE_RELATIVE / date_name / folder_name, root / FOLDER_DELETE_RELATIVE / date_name / folder_name]
    if any(not path.resolve().is_relative_to(root) for path in folders):
        raise ValueError("平移目标超出 cosmic 目录")
    completed = state.affine_completed_dates
    if date_name not in completed or not init_root.is_dir():
        raise ValueError("请先完成该日期仿射校正并生成 init，再补充频移")
    parameters = load_date_affine_parameters(shift_root, date_name)
    if parameters is None:
        raise ValueError("缺少已确认的仿射参数")
    working = state.copy()
    previous = working.dataset_builds.get("full_init")
    if not isinstance(previous, dict):
        raise ValueError("缺少 init 来源清单，请先重建全量 init")
    test_export = next((entry for entry in previous.get("test_exports", []) if entry.get("source") == source_id), None)
    plot_groups = set()
    if test_export is not None:
        test_root = Path(previous.get("test_root") or init_root.parent / TEST_ROOT_NAME).resolve()
        target_name = str(test_export["target"])
        target = (test_root / target_name).resolve()
        if not target_name or target_name in {".", ".."} or "/" in target_name or "\\" in target_name or target.parent != test_root:
            raise ValueError("无效的 init_test 输出文件夹")
        if target.is_relative_to(init_root.resolve()) or init_root.resolve().is_relative_to(target):
            raise ValueError("init_test 输出不能覆盖 init")
    else:
        record = load_folder_lineage(root).get("folders", {}).get(source_id, {})
        output = record.get("outputs", {}).get("init")
        if not output:
            raise ValueError("缺少该文件夹的 init 来源记录，请先按日期更新")
        target = Path(output).resolve()
        match = CANONICAL_FOLDER_PATTERN.fullmatch(target.name)
        if init_root.resolve() not in target.parents or not match or match.group(2) != date_name:
            raise ValueError("该文件夹的 init 输出路径无效")
        if not target.is_dir():
            raise ValueError("该文件夹尚未生成 init，请先按日期更新")
        group_key = target.parent.relative_to(init_root.resolve()).as_posix()
        plot_groups = {(group_key, match.group(1).upper())}
    old_count = int(test_export["file_count"]) if test_export is not None else count_arc_data(target)
    init_files = previous.get("init_output_files")
    source_files = previous.get("source_files")
    snapshots = [*folders, shift_root / date_name / folder_name, lineage_path(root), state_file, target]
    snapshots.extend(figure_root / genus / f"{prefix}.png" for genus, prefix in plot_groups)
    with file_ops.preserve_paths(snapshots):
        result = apply_folder_affine_compensation(root, date_name, {folder_name: delta})
        rebuild_shift_folder(root, shift_root, date_name, folder_name)
        count = build_spectrum_folder(shift_root / date_name / folder_name, target)
        change = count - old_count
        payload = load_folder_lineage(root)
        if test_export is not None:
            test_export["file_count"] = count
            apply_output_path(payload, date_name, folder_name, test_path=str(target))
            result["test_updated"] = True
        else:
            if isinstance(previous.get("count"), dict):
                previous["count"]["file_count"] += change
            build_prefix_plots_for_groups(init_root, figure_root, plot_groups)
        stats = previous.get("date_stats", {}).get(date_name, {})
        fields = ("source_files", "output_files", "test_files") if test_export is not None else ("source_files", "output_files")
        for field in stats.keys() & set(fields):
            stats[field] += change
        if init_files is None:
            init_files = summarize_dataset(init_root)["file_count"]
        elif test_export is None:
            init_files += change
        update_init_report_counts(
            previous, init_files, source_files=source_files + change if source_files is not None else None,
        )
        payload["folders"][source_id]["init_pending"] = False
        write_folder_lineage(root, payload)
        pending = set(previous.get("pending_dates", []))
        if not any(record["date"] == date_name and record.get("init_pending") for record in payload["folders"].values()):
            pending.discard(date_name)
            working.init_generated_dates.add(date_name)
        set_full_init_pending_dates(previous, pending)
        working.dataset_builds.pop("affine_compensations", None)
        write_pipeline_state(state_file, working)
    state.__dict__.update(working.__dict__)
    return result


def _load_date_report(shift_root: Path | str, date_name: str) -> dict[str, object] | None:
    if len(date_name) != 8 or not date_name.isascii() or not date_name.isdigit():
        raise ValueError("日期必须是八位数字")
    return load_calibration_report(shift_root, date_name)


def _parse_affine_parameters(report: dict[str, object] | None, date_name: str) -> tuple[float, float] | None:
    """缺参数返回 None，已有报告不合格则报错，不能静默重算或使用坏参数。"""
    if report is None:
        return None
    if report.get("status") == "pending" and report.get("invalidated_reason") in BEAD_INVALIDATION_REASONS:
        return None
    if report.get("status") != "manual_approved":
        raise ValueError(f"日期仿射参数尚未通过校验：{date_name}")
    scale = float(report.get("scale", float("nan")))
    offset = float(report.get("offset", float("nan")))
    if not math.isfinite(scale) or scale <= 0 or not math.isfinite(offset):
        raise ValueError(f"日期仿射参数无效：{date_name}")
    if report.get("mode") == "identity" and (scale, offset) != (1.0, 0.0):
        raise ValueError(f"恒等校准的参数应为 scale=1、offset=0：{date_name}")
    return scale, offset


def load_date_affine_parameters(shift_root: Path | str, date_name: str) -> tuple[float, float] | None:
    """读取日期已批准的仿射系数，缺失或因小球变更失效时返回 None。"""
    return _parse_affine_parameters(_load_date_report(shift_root, date_name), date_name)


def run_identity_affine(
    source_root: Path | str,
    date_names: list[str] | tuple[str, ...] | set[str],
    output_root: Path | str,
) -> list[dict[str, object]]:
    """无小球日期优先复用已批准的仿射，缺少参数时才按原字节发布恒等校准。"""
    return _run_shift_batch(source_root, output_root, date_names, identity_enable=True)


@contextmanager
def _publish_shift_date(
    root: Path, output: Path, date: str, parameters: tuple[float, float] | None, *,
    no_bead_only: bool = False, state_file: Path | None = None,
):
    """无小球入口可用空参数请求原轴复制。走向与状态登记成功后才释放旧目录。"""
    source, target = (root / date).resolve(), (output / date).resolve()
    if source.parent != root or target.parent != output:
        raise ValueError("日期目录超出数据根目录")
    if not source.is_dir():
        raise FileNotFoundError(f"cosmic 日期不存在：{date}")
    # 旧报告只证明参数有效。无小球日期复用参数时也必须重新核对审核记录。
    has_bead = has_arc_data(source / BEAD_FOLDER_NAME, recursive=True)
    if no_bead_only and has_bead:
        raise ValueError(f"{date} 含小球，需按小球校准")
    if not has_bead:
        cleaning = load_pipeline_state(lineage_path(root)).cleaning
        if not cleaning.is_reviewed_date(date, scan_review_folder_names(source)):
            raise ValueError(f"{date} 尚未完成所有来源文件夹的清洗审核")

    temporary = create_temporary_path(target)
    temporary.mkdir()
    try:
        if parameters is None:
            parameters = (1.0, 0.0)
            count = _copy_identity_date(source, temporary)
            approved_at = datetime.now(timezone.utc).isoformat()
            result = dict(date=date, status="manual_approved", mode="identity", scale=1.0, offset=0.0, spectrum_count=count)
            write_json(temporary / "shift/affine.json", {
                **result, "manual_approval_enable": True, "formula": "corrected_wavenumber = raw_wavenumber",
                "note": "该数据集没有小球，使用 identity 校准", "approved_at": approved_at, "errors": [],
            })
        else:
            count = build_corrected_date(source, temporary, *parameters, target / "shift")
            approved_at = load_calibration_report(output, date).get("approved_at")
            result = dict(date=date, status="rebuilt", spectrum_count=count)
        result["folders"] = sorted(p.name for p in temporary.iterdir() if p.is_dir() and p.name != "shift")
        metadata = [lineage_path(root)]
        if state_file is not None:
            metadata.append(state_file)
        with preserve_paths(metadata), publish_directories({target: temporary}):
            payload = record_affine_approval(root, date, approved_at, *parameters, shift_dir=target)
            yield result, payload["folders"]
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _copy_identity_date(source_date: Path, temporary_date: Path) -> int:
    """按原字节复制日期内所有普通文件，跳过校准球与流水线保留目录。"""
    count = 0
    for source in sorted(
        source_date.rglob("*"),
        key=lambda path: build_natural_key(str(path.relative_to(source_date))),
    ):
        relative = source.relative_to(source_date)
        if any(part in SPECIAL_FOLDER_NAMES or part.startswith(".") for part in relative.parts):
            continue
        target = temporary_date / relative
        if source.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        count += is_arc_data_name(source.name)
    return count


def rebuild_shift_data(
    data_root: Path | str,
    shift_root: Path | str,
    date_names: list[str] | tuple[str, ...] | set[str],
) -> list[dict[str, object]]:
    """先完整生成日期临时目录再发布，成功后可直接构建 init。"""
    return _run_shift_batch(data_root, shift_root, date_names, identity_enable=False)


def _run_shift_batch(data_root, shift_root, date_names, *, identity_enable: bool) -> list[dict[str, object]]:
    """逐日独立发布，单日失败保留其原产物，继续处理其它日期。"""
    root, output = Path(data_root).resolve(), Path(shift_root).resolve()
    reports = []
    for date in sorted(set(map(str, date_names)), key=build_natural_key):
        try:
            existing = _load_date_report(output, date)
            parameters = _parse_affine_parameters(existing, date)
            if parameters is None and not identity_enable:
                reports.append({"date": date, "status": "needs_calibration", "spectrum_count": 0, "folders": []})
                continue
            # 无小球日期也可能有人工批准的非恒等系数，只有恒等报告可继续逐字节复制。
            if identity_enable and existing and existing.get("mode") == "identity":
                parameters = None
            with _publish_shift_date(root, output, date, parameters, no_bead_only=identity_enable) as (report, _):
                if identity_enable and parameters is not None:
                    report = {**existing, **report, "status": "manual_approved", "reused": True}
        except (OSError, RuntimeError, ValueError, TypeError) as error:
            report = {"date": date, "status": "error", "error": str(error)}
            if not identity_enable:
                report.update(spectrum_count=0, folders=[])
        reports.append(report)
    return reports


def rebuild_shift_folder(data_root: Path, shift_root: Path, date_name: str, folder_name: str) -> int:
    """只重建一个来源文件夹；保留同日其他组及日期校准报告，失败恢复旧组。"""
    parameters = load_date_affine_parameters(shift_root, date_name)
    if parameters is None:
        raise ValueError("缺少已确认的仿射参数")
    if not folder_name or folder_name in SPECIAL_FOLDER_NAMES or folder_name in {".", ".."} or Path(folder_name).name != folder_name or "/" in folder_name or "\\" in folder_name:
        raise ValueError("无效的源文件夹")
    cosmic = data_root.resolve()
    output = shift_root.resolve()
    source = (cosmic / date_name / folder_name).resolve()
    target = (output / date_name / folder_name).resolve()
    if not source.is_relative_to(cosmic) or not target.is_relative_to(output):
        raise ValueError("文件夹超出数据根目录")
    if not source.is_dir():
        raise FileNotFoundError(f"cosmic 来源不存在：{source}")
    temporary = create_temporary_path(target)
    temporary.mkdir()
    try:
        count = build_corrected_folder(source, temporary, *parameters)
        if count == 0:
            raise ValueError("所选文件夹没有活动光谱")
        with preserve_paths([lineage_path(cosmic)]), publish_directories({target: temporary}):
            record_output_path(cosmic, date_name, folder_name, shift_path=str(target))
        return count
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def record_affine_reports(
    state: PipelineState,
    state_path: Path | str,
    reports: Sequence[Mapping[str, object]],
    *,
    invalidate_extra: Iterable[str] = (),
    pop_latest: bool = False,
) -> list[str]:
    """登记仿射报告并持久化状态，返回实际失效日期。"""
    invalidated = {str(item) for item in invalidate_extra}
    for report in reports:
        date_name = str(report.get("date", "")).strip()
        if not date_name:
            continue
        status = str(report.get("status", ""))
        skipped = bool(report.get("skipped"))
        if status == "manual_approved":
            state.affine_completed_dates.add(date_name)
            if not skipped:
                invalidated.add(date_name)
        elif not skipped:
            state.affine_completed_dates.discard(date_name)
    if invalidated:
        invalidate_downstream(state, invalidated)
    if pop_latest:
        state.dataset_builds.pop("latest", None)
    write_pipeline_state(state_path, state)
    return sorted(invalidated)


__all__ = [
    "record_affine_reports",
    "load_date_affine_parameters",
    "rebuild_shift_data",
    "rebuild_shift_folder",
    "run_affine_calibration",
    "run_date_rebuild",
    "run_folder_offset",
]
