"""按日期利用小球谱计算并应用波数轴仿射校正。"""

from __future__ import annotations

import math
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

from ramanv2.data.arc_data import is_arc_data_name, list_arc_data_paths, read_arc_data, write_arc_data
from ramanv2.common.file_ops import (
    create_temporary_path,
    publish_directory,
    publish_files,
    read_json,
    write_json,
    write_text_atomic,
)
from ramanv2.data.naming import BEAD_FOLDER_NAME, MANUAL_DELETE_RELATIVE, SPECIAL_FOLDER_NAMES
from ramanv2.common.paths import build_natural_key
from ramanv2.common.plotting import load_pyplot

from ramanv2.spectra.affine import (
    AUXILIARY_PEAKS,
    PRIMARY_PEAKS,
    PeakFit,
    compute_coarse_shift,
    compute_intra_date_spread,
    fit_auxiliary_peaks,
    fit_date_affine,
    fit_primary_peaks,
    has_valid_primary,
)


RESIDUAL_LIMIT_CM = 2.0
SPREAD_LIMIT_CM = 1.5
DISPLAY_MIN = 400.0
DISPLAY_MAX = 1800.0
SHIFT_DIR_NAME = "shift"
BEAD_INVALIDATION_REASONS = frozenset({
    "restore_invalidated", "bead_regenerated", "bead_changed", "bead_purged",
})


@dataclass(frozen=True)
class BeadResult:
    """保存一条小球谱的主峰、辅助峰拟合结果及模板匹配度。"""

    path: Path
    primary: dict[float, PeakFit]
    auxiliary: dict[float, PeakFit]
    template_correlation: float | None = None
    coarse_shift_cm: float | None = None


def _build_results(bead_paths: list[Path]) -> list[BeadResult]:
    """读取小球谱，先做互相关粗定位与非小球过滤，再保存主峰拟合结果。"""
    results: list[BeadResult] = []
    for path in bead_paths:
        wavenumbers, intensities = read_arc_data(path)
        coarse = compute_coarse_shift(wavenumbers, intensities)
        primary = fit_primary_peaks(wavenumbers, intensities, coarse=coarse)
        results.append(
            BeadResult(
                path,
                primary,
                {},
                template_correlation=coarse.correlation,
                coarse_shift_cm=coarse.shift_cm,
            )
        )
    return results


def _result_payload(result: BeadResult) -> dict[str, object]:
    payload: dict[str, object] = {
        "file": result.path.name,
        "template_correlation": result.template_correlation,
        "coarse_shift_cm": result.coarse_shift_cm,
        "primary": {},
        "auxiliary": {},
    }
    for group, fits in (("primary", result.primary), ("auxiliary", result.auxiliary)):
        payload[group] = {
            str(target): {
                "center": fit.center,
                "rmse": fit.rmse,
                "snr": fit.snr,
                "status": fit.status,
            }
            for target, fit in fits.items()
        }
    return payload


def _save_calibration_figure(
    result: BeadResult,
    scale: float | None,
    offset: float | None,
    output_path: Path,
) -> None:
    plt = load_pyplot()
    wavenumbers, intensities = read_arc_data(result.path)
    mask = (wavenumbers >= DISPLAY_MIN) & (wavenumbers <= DISPLAY_MAX)
    figure, axes = plt.subplots(2, 1, figsize=(13, 8), dpi=140, sharey=True)
    raw_axis, corrected_axis = axes
    raw_axis.plot(wavenumbers[mask], intensities[mask], color="#4C72B0", linewidth=0.9)
    raw_axis.set_title(f"校准前：{result.path.name}")
    if scale is not None and offset is not None:
        corrected_axis.plot(scale * wavenumbers[mask] + offset, intensities[mask], color="#4C72B0", linewidth=0.9)
        corrected_axis.set_title(f"校准后预览：scale={scale:.8f}，offset={offset:.4f}")
        for target in PRIMARY_PEAKS:
            corrected_axis.axvline(target, color="#C44E52", linestyle="--", linewidth=0.9)
        for target in AUXILIARY_PEAKS:
            corrected_axis.axvline(target, color="#8172B3", linestyle="-.", linewidth=0.8)
    else:
        corrected_axis.text(0.5, 0.5, "日期级参数无法通过验收", ha="center", va="center", transform=corrected_axis.transAxes)
    for axis in axes:
        axis.set_xlim(DISPLAY_MIN, DISPLAY_MAX)
        axis.set_xlabel("Wavenumber (cm$^{-1}$)")
        axis.set_ylabel("Intensity")
        axis.grid(alpha=0.2)
    figure.suptitle("主峰与辅助峰采用 pseudo-Voigt 拟合", fontsize=10)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    payload = {key: value for key, value in payload.items() if key != "changed_folders"}
    write_json(path, payload)


def _failure_payload(date_name: str, error: str) -> dict[str, object]:
    return {
        "status": "needs_review",
        "manual_approval_enable": False,
        "date": date_name,
        "formula": "corrected_wavenumber = scale * raw_wavenumber + offset",
        "scale": None,
        "offset": None,
        "diagnostic_scale": None,
        "diagnostic_offset": None,
        "valid_repeat_count": 0,
        "primary_valid_repeat_count": 0,
        "minimum_valid_repeat_count": 1,
        "fit_method": "pseudo_voigt",
        "primary_peaks_cm-1": list(PRIMARY_PEAKS),
        "auxiliary_peaks_cm-1": list(AUXILIARY_PEAKS),
        "residual_limit_cm-1": RESIDUAL_LIMIT_CM,
        "intra_date_spread_limit_cm-1": SPREAD_LIMIT_CM,
        "intra_date_spread_cm-1": None,
        "primary_residuals_cm-1": {},
        "auxiliary_residuals_cm-1": {},
        "primary_centers_cm-1": {},
        "auxiliary_centers_cm-1": {},
        "errors": [error],
        "bead_results": [],
    }


def _normalize_bead_files(paths: list[Path]) -> None:
    """首次读取小球谱时删除非数值头，只保留 ``波数 强度`` 两列。"""
    for path in paths:
        text = path.read_text(encoding="utf-8", errors="ignore")
        rows = []
        removed = 0
        for line in text.splitlines():
            parts = line.split()
            if len(parts) < 2:
                removed += 1
                continue
            try:
                float(parts[0])
                float(parts[1])
            except ValueError:
                removed += 1
                continue
            rows.append(f"{parts[0]}\t{parts[1]}")
        if removed:
            write_text_atomic(path, "\n".join(rows) + "\n")


def analyze_date(date_dir: Path | str, output_root: Path | str) -> dict[str, object]:
    """分析一个日期并原子发布该日期的 shift 诊断目录。"""
    date_path = Path(date_dir).resolve()
    output_root_path = Path(output_root).resolve()
    if not date_path.is_dir():
        raise FileNotFoundError(f"日期目录不存在：{date_path}")
    output_date = output_root_path / date_path.name
    had_output_date = output_date.exists()
    temporary = output_date / f".shift_building_{uuid4().hex}"
    try:
        temporary.mkdir(parents=True, exist_ok=False)
        bead_dir = date_path / BEAD_FOLDER_NAME
        bead_paths = list_arc_data_paths(bead_dir, key=lambda path: build_natural_key(path.name))
        if bead_paths:
            _normalize_bead_files(bead_paths)
        if not bead_paths:
            payload = _failure_payload(date_path.name, f"未找到小球谱：{bead_dir}")
            _write_json(temporary / "affine.json", payload)
            published = publish_directory(temporary, output_date / SHIFT_DIR_NAME)
            return {**payload, "shift_dir": str(published)}

        results = _build_results(bead_paths)
        primary_valid = [result for result in results if has_valid_primary(result.primary)]
        affine = fit_date_affine([result.primary for result in results])
        if affine is None:
            payload = _failure_payload(date_path.name, "没有可用于日期级仿射拟合的小球谱")
            payload["bead_results"] = [_result_payload(result) for result in results]
            for result in results:
                _save_calibration_figure(result, None, None, temporary / f"{result.path.stem}_calibration.png")
            _write_json(temporary / "affine.json", payload)
            published = publish_directory(temporary, output_date / SHIFT_DIR_NAME)
            return {**payload, "shift_dir": str(published)}

        diagnostic_scale, diagnostic_offset, primary_residuals = affine
        for result in primary_valid:
            wavenumbers, intensities = read_arc_data(result.path)
            result.auxiliary.update(fit_auxiliary_peaks(result.primary, diagnostic_scale, diagnostic_offset, wavenumbers, intensities))
        valid_results = [
            result
            for result in primary_valid
            if all(result.auxiliary.get(target, PeakFit(target, None, None, None, "missing")).status == "ok" for target in AUXILIARY_PEAKS)
        ]
        auxiliary_residuals = {
            # 辅助峰是在 _fit_auxiliary 中的校正后波数轴上拟合，中心已经完成一次仿射变换。
            target: float(np.median([result.auxiliary[target].center - target for result in valid_results]))
            for target in AUXILIARY_PEAKS
        } if valid_results else {}
        primary_centers = {
            str(target): float(np.median([result.primary[target].center for result in primary_valid]))
            for target in PRIMARY_PEAKS
        }
        auxiliary_centers = {
            str(target): float(np.median([result.auxiliary[target].center for result in valid_results]))
            for target in AUXILIARY_PEAKS
        } if valid_results else {}
        intra_date_spread = compute_intra_date_spread([result.primary for result in results])
        residuals_ok = bool(valid_results) and all(
            abs(value) <= RESIDUAL_LIMIT_CM
            for value in (*primary_residuals.values(), *auxiliary_residuals.values())
        )
        spread_ok = intra_date_spread is None or intra_date_spread <= SPREAD_LIMIT_CM
        passes = residuals_ok and spread_ok
        errors: list[str] = []
        if not residuals_ok:
            errors.append("峰拟合或残差未通过日期级验收")
        if not spread_ok:
            errors.append(
                f"同日小球 {PRIMARY_PEAKS[1]} cm-1 峰位极差超限："
                f"{intra_date_spread:.2f} > {SPREAD_LIMIT_CM:.2f} cm-1（疑似日内漂移或混入旧状态小球）"
            )
        valid_count = len(valid_results)
        status = "needs_review"
        if passes:
            status = "ready" if valid_count >= 3 else "limited_replicates"
        payload = {
            "status": status,
            "manual_approval_enable": False,
            "date": date_path.name,
            "formula": "corrected_wavenumber = scale * raw_wavenumber + offset",
            "scale": diagnostic_scale if valid_count else None,
            "offset": diagnostic_offset if valid_count else None,
            "diagnostic_scale": diagnostic_scale,
            "diagnostic_offset": diagnostic_offset,
            "valid_repeat_count": valid_count,
            "primary_valid_repeat_count": len(primary_valid),
            "minimum_valid_repeat_count": 1,
            "fit_method": "pseudo_voigt",
            "primary_peaks_cm-1": list(PRIMARY_PEAKS),
            "auxiliary_peaks_cm-1": list(AUXILIARY_PEAKS),
            "residual_limit_cm-1": RESIDUAL_LIMIT_CM,
            "intra_date_spread_limit_cm-1": SPREAD_LIMIT_CM,
            "intra_date_spread_cm-1": intra_date_spread,
            "primary_residuals_cm-1": {str(target): value for target, value in primary_residuals.items()},
            "auxiliary_residuals_cm-1": {str(target): value for target, value in auxiliary_residuals.items()},
            "primary_centers_cm-1": primary_centers,
            "auxiliary_centers_cm-1": auxiliary_centers,
            "errors": errors,
            "bead_results": [_result_payload(result) for result in results],
        }
        plot_scale = diagnostic_scale if valid_count else None
        plot_offset = diagnostic_offset if valid_count else None
        for result in results:
            _save_calibration_figure(result, plot_scale, plot_offset, temporary / f"{result.path.stem}_calibration.png")
        _write_json(temporary / "affine.json", payload)
        published = publish_directory(temporary, output_date / SHIFT_DIR_NAME)
        return {**payload, "shift_dir": str(published)}
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        if not had_output_date and output_date.exists() and not any(output_date.iterdir()):
            output_date.rmdir()
        raise


def load_calibration_report(output_root: Path | str, date_name: str) -> dict[str, object] | None:
    """读取一个日期的 affine.json；尚未分析时返回 None。"""
    path = Path(output_root).resolve() / date_name / SHIFT_DIR_NAME / "affine.json"
    if not path.is_file():
        return None
    payload = read_json(path)
    if not isinstance(payload, dict):
        raise ValueError(f"校正报告必须是 JSON 对象：{path}")
    payload["shift_dir"] = str(path.parent)
    return payload


def invalidate_calibration_report(
    output_root: Path | str,
    date_name: str,
    *,
    reason: str = "restore_invalidated",
) -> bool:
    """把日期的仿射报告状态改为 pending，使其重新进入校准队列；返回是否发生变更。

    保留原有参数与历史。重新生成小球时，未审批的旧拟合也不能继续使用。
    源谱变化后旧校准不再适用，日期必须重新分析并确认。
    """
    report_path = Path(output_root).resolve() / str(date_name) / SHIFT_DIR_NAME / "affine.json"
    if not report_path.is_file():
        return False
    payload = read_json(report_path)
    if not isinstance(payload, dict):
        raise ValueError(f"校正报告必须是 JSON 对象：{report_path}")
    if payload.get("status") == "pending" and payload.get("invalidated_reason") in BEAD_INVALIDATION_REASONS:
        return False
    if reason not in BEAD_INVALIDATION_REASONS and payload.get("status") != "manual_approved":
        return False
    updated = {
        **payload,
        "status": "pending",
        "invalidated_reason": reason,
        "invalidated_at": datetime.now(timezone.utc).isoformat(),
    }
    updated.pop("shift_dir", None)
    _write_json(report_path, updated)
    return True


def build_corrected_folder(
    source_folder: Path,
    temporary_folder: Path,
    scale: float,
    offset: float,
) -> int:
    """将指定来源目录应用日期仿射，写入临时目录；日期与单夹重建共用此内核。"""
    count = 0
    excluded = SPECIAL_FOLDER_NAMES
    for source in sorted(source_folder.rglob("*"), key=lambda path: build_natural_key(str(path.relative_to(source_folder)))):
        relative = source.relative_to(source_folder)
        if any(part in excluded or part.startswith(".") for part in relative.parts):
            continue
        target = temporary_folder / relative
        if source.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        if is_arc_data_name(source.name):
            wavenumbers, intensities = read_arc_data(source)
            if not wavenumbers.size or wavenumbers.size != intensities.size or not np.isfinite(wavenumbers).all() or not np.isfinite(intensities).all():
                raise ValueError(f"无效光谱：{source}")
            # 文件夹平移已经写入 cosmic，派生时只应用日期级仿射。
            write_arc_data(target, scale * wavenumbers + offset, intensities, fmt="%.17g")
            count += 1
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    return count


def build_corrected_date(
    source_date: Path,
    temporary_date: Path,
    scale: float,
    offset: float,
    shift_source: Path,
) -> int:
    count = build_corrected_folder(source_date, temporary_date, scale, offset)
    shutil.copytree(shift_source, temporary_date / SHIFT_DIR_NAME)
    report_path = temporary_date / SHIFT_DIR_NAME / "affine.json"
    if report_path.is_file():
        _write_json(report_path, read_json(report_path))
    return count


def apply_folder_affine_compensation(
    source_root: Path | str,
    date_name: str,
    folder_offsets: dict[str, float],
) -> dict[str, object]:
    """按本次增量平移 cosmic 原轴及同来源归档谱，不读取或保存累计补偿。"""
    root = Path(source_root).resolve()
    if len(date_name) != 8 or not date_name.isascii() or not date_name.isdigit():
        raise ValueError("日期必须是八位数字")
    temporary_files: dict[Path, Path] = {}
    changed = []
    try:
        for name, requested in folder_offsets.items():
            delta = float(requested)
            if not math.isfinite(delta):
                raise ValueError("频移量必须是有限数值")
            if not name or name in SPECIAL_FOLDER_NAMES or Path(name).name != name or "/" in name or "\\" in name or name in {".", ".."}:
                raise ValueError("无效的补偿文件夹")
            if delta == 0:
                continue
            folders = [
                root / date_name / name,
                root / MANUAL_DELETE_RELATIVE / date_name / name,
                root / "delete" / "folder_delete" / date_name / name,
            ]
            sources = []
            for folder in folders:
                if not folder.resolve().is_relative_to(root):
                    raise ValueError("补偿目标超出 cosmic 目录")
                sources.extend(list_arc_data_paths(folder, recursive=True))
            if not sources:
                raise FileNotFoundError(f"补偿文件夹没有光谱：{date_name}/{name}")
            for source in sources:
                if not source.resolve().is_relative_to(root):
                    raise ValueError("补偿谱超出 cosmic 目录")
                axis, intensity = read_arc_data(source)
                if not axis.size or axis.size != intensity.size or not np.isfinite(axis).all() or not np.isfinite(intensity).all():
                    raise ValueError(f"无效光谱：{source}")
                temporary = create_temporary_path(source)
                temporary_files[source] = temporary
                write_arc_data(temporary, axis + delta, intensity, fmt="%.17g")
            changed.append(name)
        publish_files(temporary_files)
    finally:
        for temporary in temporary_files.values():
            temporary.unlink(missing_ok=True)
    return {"changed_folders": changed, "spectrum_count": len(temporary_files)}


def approve_and_apply_date(
    date_dir: Path | str,
    output_root: Path | str,
) -> dict[str, object]:
    """确认一个日期并原子发布只包含日期级仿射的 shift 光谱。"""
    source_date = Path(date_dir).resolve()
    output_root_path = Path(output_root).resolve()
    report = load_calibration_report(output_root_path, source_date.name)
    if report is None:
        raise FileNotFoundError(f"尚未分析日期：{source_date.name}")
    if report.get("status") not in {"ready", "limited_replicates", "manual_approved"}:
        raise ValueError(f"日期不能确认：{report.get('status')}")
    scale, offset = report.get("scale"), report.get("offset")
    if scale is None or offset is None:
        raise ValueError("仿射参数不完整")
    if not math.isfinite(float(scale)) or float(scale) <= 0 or not math.isfinite(float(offset)):
        raise ValueError("仿射参数必须有限且 scale 为正数")

    output_date = output_root_path / source_date.name
    shift_source = output_date / SHIFT_DIR_NAME
    temporary_date = output_root_path / f".{source_date.name}_building_{uuid4().hex}"
    temporary_date.mkdir(parents=True, exist_ok=False)
    try:
        build_corrected_date(
            source_date,
            temporary_date,
            float(scale),
            float(offset),
            shift_source,
        )
        report["status"] = "manual_approved"
        report["manual_approval_enable"] = True
        report["approved_at"] = datetime.now(timezone.utc).isoformat()
        report["base_scale"] = float(scale)
        report["base_offset"] = float(offset)
        report.pop("shift_dir", None)
        _write_json(temporary_date / SHIFT_DIR_NAME / "affine.json", report)
        publish_directory(temporary_date, output_date)
    except Exception:
        shutil.rmtree(temporary_date, ignore_errors=True)
        raise
    return report


__all__ = [
    "AUXILIARY_PEAKS",
    "PRIMARY_PEAKS",
    "analyze_date",
    "apply_folder_affine_compensation",
    "build_corrected_date",
    "approve_and_apply_date",
    "invalidate_calibration_report",
    "load_calibration_report",
]
