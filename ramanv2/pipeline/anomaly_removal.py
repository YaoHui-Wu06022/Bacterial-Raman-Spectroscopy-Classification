"""init 生成前的全库高异常剔除事务。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Callable

import numpy as np

from ramanv2.data.heterogeneity import (
    EXTRA_SOURCE,
    FolderReport,
    HeterogeneityReport,
    SampleReport,
    VERDICT_MINORITY,
    spectrum_version,
)
from ramanv2.data.arc_data import iter_arc_data_paths
from ramanv2.data.naming import ANALYSIS_DELETE_RELATIVE, BEAD_FOLDER_NAME, NON_TRAINING_FOLDER_NAMES
from ramanv2.common.paths import build_natural_key
from ramanv2.common.plotting import load_pyplot
from ramanv2.common.file_ops import (
    append_json_line,
    move_files,
    preserve_paths,
    remove_empty_parent_directories,
)
from ramanv2.data.dataset_mapping import DatasetMapping
from ramanv2.data.hierarchy_spec import HierarchySpec
from ramanv2.pipeline.cleaning import scan_date_names, scan_review_folders
from ramanv2.pipeline.lineage import (
    lineage_path,
    record_analysis_removal,
)
from ramanv2.pipeline.calibration import load_date_affine_parameters
from ramanv2.pipeline.state import (
    COMMIT_LOG_NAME,
    PipelineState,
    invalidate_downstream,
    write_pipeline_state,
)
from ramanv2.pipeline.supplement import scan_supplement_plan


ANALYSIS_REMOVAL_LOG_NAME = "analysis_removal_log.jsonl"
ProgressCallback = Callable[[str, int, int], None]


@dataclass(frozen=True)
class AnalysisGate:
    """分析入口的门禁结果；issues 非空时禁止分析。"""

    ready_enable: bool
    issues: tuple[str, ...]
    dates: tuple[str, ...]
    cosmic_folder_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class RemovalTarget:
    """一条待归档样本的源路径与归档路径。"""

    sample: SampleReport
    folder: FolderReport
    archive_path: Path
    cosmic_source: Path | None
    shift_source: Path | None
    extra_source: Path | None


def _arc_data_names(folder: Path) -> set[str]:
    """列出文件夹的直接光谱名。"""
    return {path.name for path in iter_arc_data_paths(folder)}


def check_analysis_gate(
    data_root: Path | str,
    shift_root: Path | str,
    supplement_root: Path | str | None,
    init_root: Path | str,
    mapping: DatasetMapping,
    folder_catalog: dict[str, set[str]],
    completed_folder_keys: set[str],
    hierarchy: HierarchySpec | None = None,
) -> AnalysisGate:
    """检查清洗进度与 shift 可用性，不读取光谱内容。"""
    root = Path(data_root).resolve()
    shift = Path(shift_root).resolve()
    issues: list[str] = []
    try:
        dates = scan_date_names(root)
    except FileNotFoundError as error:
        return AnalysisGate(False, (str(error),), ())

    remaining = [
        folder
        for folder in scan_review_folders(root, dates, folder_catalog, completed_folder_keys)
        if folder.folder_name not in NON_TRAINING_FOLDER_NAMES
    ]
    if remaining:
        names = "、".join(folder.key for folder in remaining[:5])
        issues.append(f"仍有 {len(remaining)} 个文件夹未完成审核：{names}")

    dates_with_folders: list[str] = []
    cosmic_folder_keys: list[str] = []
    for date_name in dates:
        date_dir = root / date_name
        active_folders: list[tuple[Path, set[str]]] = []
        for folder in date_dir.iterdir():
            if not folder.is_dir() or folder.name == BEAD_FOLDER_NAME or folder.name.startswith("."):
                continue
            cosmic_names = _arc_data_names(folder)
            if cosmic_names:
                active_folders.append((folder, cosmic_names))
        if not active_folders:
            continue
        dates_with_folders.append(date_name)
        cosmic_folder_keys.extend(
            f"{date_name}/{folder.name}" for folder, _ in active_folders
        )
        try:
            parameters = load_date_affine_parameters(shift, date_name)
        except (OSError, ValueError, TypeError) as error:
            issues.append(f"{date_name}：{error}")
            continue
        if parameters is None:
            issues.append(f"{date_name}：shift_data 尚未生成或仿射参数未批准")
            continue
        for folder, cosmic_names in sorted(
            active_folders, key=lambda item: build_natural_key(item[0].name)
        ):
            shift_names = _arc_data_names(shift / date_name / folder.name)
            if cosmic_names != shift_names:
                issues.append(
                    f"{date_name}/{folder.name}：shift 与 cosmic 文件不一致"
                    f"（cosmic {len(cosmic_names)} / shift {len(shift_names)}）"
                )

    plan = None
    if supplement_root is not None:
        try:
            plan = scan_supplement_plan(supplement_root, init_root, mapping, hierarchy=hierarchy)
        except (OSError, ValueError, TypeError) as error:
            issues.append(f"补充数据扫描失败：{error}")
            plan = None
        if plan is not None:
            issues.extend(plan.errors)

    if not dates_with_folders and not (plan is not None and plan.groups):
        issues.append("没有可分析的光谱来源")
    return AnalysisGate(
        not issues,
        tuple(issues),
        tuple(dates_with_folders),
        tuple(sorted(cosmic_folder_keys)),
    )


def build_removal_targets(
    data_root: Path | str,
    shift_root: Path | str,
    supplement_root: Path | str | None,
    report: HeterogeneityReport,
    sample_ids: list[str] | tuple[str, ...] | set[str],
) -> list[RemovalTarget]:
    """校验选中样本并生成归档路径；任何冲突都在移动前报错。"""
    root = Path(data_root).resolve()
    shift = Path(shift_root).resolve()
    supplement = None if supplement_root is None else Path(supplement_root).resolve()
    dataset_root = root.parent
    archive_root = dataset_root / ANALYSIS_DELETE_RELATIVE
    samples = report.samples_by_id
    folders = report.folders_by_key
    targets: list[RemovalTarget] = []
    seen: set[str] = set()
    for sample_id in sorted(set(sample_ids), key=build_natural_key):
        if sample_id in seen:
            continue
        seen.add(sample_id)
        sample = samples.get(sample_id)
        if sample is None:
            raise ValueError(f"未知样本：{sample_id}")
        folder = folders[sample.folder_key]
        archive_path = (
            archive_root
            / sample.date_name
            / sample.folder_name
            / sample.file_name
        )
        if sample.source_kind == EXTRA_SOURCE:
            if supplement is None:
                raise ValueError(f"缺少补充目录，无法定位样本：{sample_id}")
            source = supplement / sample.folder_name / sample.file_name
            targets.append(
                RemovalTarget(
                    sample=sample,
                    folder=folder,
                    archive_path=archive_path,
                    cosmic_source=None,
                    shift_source=None,
                    extra_source=source,
                )
            )
        else:
            targets.append(
                RemovalTarget(
                    sample=sample,
                    folder=folder,
                    archive_path=archive_path,
                    cosmic_source=root / sample.date_name / sample.folder_name / sample.file_name,
                    shift_source=shift / sample.date_name / sample.folder_name / sample.file_name,
                    extra_source=None,
                )
            )
    if not targets:
        raise ValueError("没有选中任何样本")
    checked_folders = set()
    for target in targets:
        for source in (target.cosmic_source, target.shift_source, target.extra_source):
            if source is not None and not source.is_file():
                raise FileNotFoundError(f"源文件不存在：{source}")
        if target.folder.folder_key not in checked_folders:
            source_dir = (target.shift_source or target.extra_source).parent
            if _arc_data_names(source_dir) != set(target.folder.source_names):
                raise ValueError(f"{target.folder.folder_key} 光谱清单已变化，请重新分析")
            for sample in target.folder.samples:
                if sample.source_version != spectrum_version(source_dir / sample.file_name):
                    raise ValueError(f"{target.folder.folder_key} 数据已变化，请重新分析")
            checked_folders.add(target.folder.folder_key)
        if target.archive_path.exists():
            raise FileExistsError(f"归档目标已存在：{target.archive_path}")
        figure_path = target.archive_path.with_suffix(".png")
        if figure_path.exists():
            raise FileExistsError(f"证据图目标已存在：{figure_path}")
    return targets


def _insert_axis_gap(
    axis: np.ndarray,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    gaps = np.flatnonzero(np.diff(axis) > 5.0) + 1
    if gaps.size == 0:
        return axis, values
    axis_with_gap = np.insert(axis, gaps, np.nan)
    return axis_with_gap, np.insert(values, gaps, np.nan, axis=-1)


def plot_analysis_evidence(
    folder: FolderReport,
    sample: SampleReport,
    output_path: Path | BytesIO,
    feature_axis: np.ndarray,
) -> None:
    """页面预览与归档共用同一份对照图，成对测量同时展示另一条谱。"""
    if folder.majority_mean is None or folder.majority_low is None or folder.majority_high is None:
        raise ValueError(f"{sample.sample_id} 缺少多数样本统计")
    x_axis, majority_curves = _insert_axis_gap(
        feature_axis,
        np.vstack([folder.majority_mean, folder.majority_low, folder.majority_high]),
    )
    _, sample_curve = _insert_axis_gap(feature_axis, sample.features)
    _, difference_curve = _insert_axis_gap(
        feature_axis,
        sample.features - folder.majority_mean,
    )

    plt = load_pyplot()
    figure, (top_axis, bottom_axis) = plt.subplots(
        2,
        1,
        figsize=(13.5, 6.8),
        sharex=True,
        gridspec_kw={"height_ratios": [1.1, 1.0]},
    )
    top_axis.fill_between(
        x_axis,
        majority_curves[1],
        majority_curves[2],
        color="#2b6cb0",
        alpha=0.12,
        linewidth=0,
    )
    top_axis.plot(
        x_axis,
        majority_curves[0],
        color="#2b6cb0",
        linewidth=1.1,
        label="reference mean, IQR shaded",
    )
    if sample.peer_name:
        peer = next(s for s in folder.samples if s.file_name == sample.peer_name)
        _, peer_curve = _insert_axis_gap(feature_axis, peer.features)
        top_axis.plot(x_axis, peer_curve, color="#008580", linewidth=1, label=peer.file_name)
    top_axis.plot(x_axis, sample_curve, color="#c53030", linewidth=1.1, label="sample")
    top_axis.set_ylabel("SNV intensity", fontsize=8)
    top_axis.set_title(
        f"{folder.folder_key} | {sample.file_name} | {sample.reason or '人工选择'}",
        fontsize=10,
    )
    top_axis.legend(fontsize=7, frameon=False, loc="upper right")
    top_axis.tick_params(labelsize=7)

    limit = float(np.max(np.abs(sample.features - folder.majority_mean)))
    limit = max(limit * 1.15, 1e-6)
    if sample.reason == VERDICT_MINORITY:
        for low, high, _ in folder.bands:
            bottom_axis.axvspan(low, high, color="#f6ad55", alpha=0.35, linewidth=0)
    elif sample.peak_wn is not None:
        bottom_axis.axvline(sample.peak_wn, color="#d97706", linestyle="--", linewidth=1)
    bottom_axis.plot(x_axis, difference_curve, color="#2d3748", linewidth=1.0)
    bottom_axis.axhline(0.0, color="#a0aec0", linewidth=0.8, linestyle="--")
    bottom_axis.set_ylim(-limit, limit)
    bottom_axis.set_xlim(float(feature_axis.min()), float(feature_axis.max()))
    bottom_axis.set_xlabel("Raman shift (cm$^{-1}$)", fontsize=8)
    bottom_axis.set_ylabel("sample - reference", fontsize=8)
    bottom_axis.tick_params(labelsize=7)

    try:
        figure.tight_layout()
        figure.savefig(output_path, format="png", dpi=170, bbox_inches="tight")
    finally:
        plt.close(figure)


def execute_analysis_removal(
    data_root: Path | str,
    shift_root: Path | str,
    supplement_root: Path | str | None,
    state: PipelineState,
    state_path: Path | str,
    report: HeterogeneityReport,
    sample_ids: list[str] | tuple[str, ...] | set[str],
    *,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, object]:
    """归档选中样本并更新派生记录；失败时恢复已移动文件。"""
    root = Path(data_root).resolve()
    shift = Path(shift_root).resolve()
    supplement = None if supplement_root is None else Path(supplement_root).resolve()
    state_file = Path(state_path)
    metadata_dir = state_file.parent
    targets = build_removal_targets(root, shift, supplement, report, sample_ids)
    archive_folders = {target.archive_path.parent for target in targets}
    cosmic_folders = {
        target.cosmic_source.parent
        for target in targets
        if target.cosmic_source is not None
    }
    shift_folders = {
        target.shift_source.parent
        for target in targets
        if target.shift_source is not None
    }
    extra_folders = {
        target.extra_source.parent
        for target in targets
        if target.extra_source is not None
    }
    snapshots = [
        lineage_path(root),
        state_file,
        metadata_dir / COMMIT_LOG_NAME,
        metadata_dir / ANALYSIS_REMOVAL_LOG_NAME,
        *sorted(archive_folders),
        *sorted(cosmic_folders),
        *sorted(shift_folders),
        *sorted(extra_folders),
    ]
    working = state.copy()
    total = len(targets)

    if progress_callback is not None:
        progress_callback("校验源文件", total, total)
    with preserve_paths(snapshots):
        move_files(
            {
                target.cosmic_source or target.extra_source: target.archive_path
                for target in targets
            }
        )
        if progress_callback is not None:
            progress_callback("写入证据图", 0, total)
        for index, target in enumerate(targets, start=1):
            figure_path = target.archive_path.with_suffix(".png")
            plot_analysis_evidence(target.folder, target.sample, figure_path, report.feature_axis)
            if progress_callback is not None:
                progress_callback("写入证据图", index, total)

        removed_shifts = 0
        for target in targets:
            if target.shift_source is not None:
                target.shift_source.unlink()
                removed_shifts += 1
        if progress_callback is not None:
            progress_callback("清理 shift 派生谱", removed_shifts, removed_shifts)

        cosmic_removed = {
            f"{target.sample.date_name}/{target.sample.folder_name}/{target.sample.file_name}": (
                target.archive_path.relative_to(root.parent).as_posix()
            )
            for target in targets
            if target.cosmic_source is not None
        }
        reasons = {
            target.sample.sample_id: target.sample.reason or "人工选择"
            for target in targets if target.cosmic_source is not None
        }
        if cosmic_removed:
            record_analysis_removal(root, cosmic_removed, reasons)
        dates = sorted(
            {
                target.sample.date_name
                for target in targets
                if target.cosmic_source is not None
            },
            key=build_natural_key,
        )
        invalidate_downstream(working, dates, supplement_enable=any(target.extra_source is not None for target in targets))
        write_pipeline_state(state_file, working)

        for folder in sorted(cosmic_folders, key=str):
            remove_empty_parent_directories(folder, root)
        for folder in sorted(shift_folders, key=str):
            remove_empty_parent_directories(folder, shift)
        if supplement is not None:
            for folder in sorted(extra_folders, key=str):
                remove_empty_parent_directories(folder, supplement)

        timestamp = datetime.now().astimezone().isoformat()
        commit_paths = sorted(cosmic_removed)
        extra_paths = sorted(
            f"{target.sample.folder_name}/{target.sample.file_name}"
            for target in targets
            if target.extra_source is not None
        )
        commit_payload = {
            "committed_at": timestamp,
            "operation": "analysis_anomaly_removal",
            "paths": commit_paths,
            "extra_paths": extra_paths,
            "reasons": {path: [reasons[path]] for path in commit_paths},
            "derived_removed": {
                "shift_data": removed_shifts,
                "extra_data": len(extra_paths),
            },
        }
        append_json_line(metadata_dir / COMMIT_LOG_NAME, commit_payload)

        removal_payload = {
            "committed_at": timestamp,
            "operation": "analysis_anomaly_removal",
            "reason": "analysis_anomaly_removal",
            "sample_count": total,
            "cosmic_count": len(commit_paths),
            "extra_count": len(extra_paths),
            "shift_removed_count": removed_shifts,
            "samples": [
                {
                    "sample_id": target.sample.sample_id,
                    "source_kind": target.sample.source_kind,
                    "archive_path": target.archive_path.relative_to(root.parent).as_posix(),
                    "verdict": target.sample.reason or "人工选择",
                    "auto_candidate": target.sample.auto_candidate,
                    "robust_z": target.sample.robust_z,
                    "peak_wn": target.sample.peak_wn,
                    "peak_delta": target.sample.peak_delta,
                    "peer_name": target.sample.peer_name,
                    "cluster": target.sample.cluster,
                    "cluster_separation": target.folder.cluster_separation,
                }
                for target in targets
            ],
        }
        append_json_line(metadata_dir / ANALYSIS_REMOVAL_LOG_NAME, removal_payload)

    state.__dict__.update(working.__dict__)
    return {
        "sample_count": total,
        "cosmic_count": len(commit_paths),
        "extra_count": len(extra_paths),
        "shift_removed_count": removed_shifts,
        "dates": dates,
        "archive_paths": [
            target.archive_path.relative_to(root.parent).as_posix()
            for target in targets
        ],
    }


__all__ = [
    "ANALYSIS_REMOVAL_LOG_NAME",
    "AnalysisGate",
    "RemovalTarget",
    "build_removal_targets",
    "check_analysis_gate",
    "execute_analysis_removal",
    "plot_analysis_evidence",
]
