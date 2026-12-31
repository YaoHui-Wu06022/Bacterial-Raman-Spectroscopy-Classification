"""文件夹入库：清洗一个文件夹并发布到 cosmic_data。"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping

import numpy as np

from ramanv2.data.arc_data import iter_arc_dirs, list_arc_data_paths, read_arc_data
from ramanv2.common.file_ops import (
    create_temporary_path, fingerprint_paths, preserve_paths, publish_file, rename_directory, write_json,
)
from ramanv2.data.calibration.affine import SHIFT_DIR_NAME, invalidate_calibration_report
from ramanv2.data.naming import BEAD_FOLDER_NAME, FOLDER_DELETE_RELATIVE, is_date_name
from ramanv2.data.datasets import DATASET_RAW_DIR_NAME, DatasetSpec
from ramanv2.data.folder_cosmic import (
    SpectrumFolder,
    build_bead_folder_report,
    build_folder_cosmic_payload,
    clean_spectrum_folder,
    read_spectrum_folder,
    write_spectrum_folder,
)
from ramanv2.pipeline.db import refresh_fingerprints
from ramanv2.pipeline.state import (
    invalidate_downstream,
    load_pipeline_state,
    pipeline_state_path_for_spec,
    write_pipeline_state,
)
from ramanv2.pipeline.lineage import (
    initialize_folder_lineage, lineage_path, mark_folders_reviewed, record_cosmic_regeneration,
    sync_pipeline_state_from_lineage, write_folder_lineage,
)


_PREFIX_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
_REPORT_NAME = "cosmic_ingest_report.json"
ProgressCallback = Callable[[str, int, int], None]

RAW_BATCH_GENERATED = "generated"
RAW_BATCH_GENERATED_BEAD = "generated_bead"
RAW_BATCH_PENDING = "pending"
RAW_BATCH_PENDING_BEAD = "pending_bead"
RAW_BATCH_BLOCKED_NESTED = "blocked_nested"
RAW_BATCH_BLOCKED_EMPTY = "blocked_empty"
WARNING_INVALID_DATE = "invalid_date"
WARNING_INVALID_PREFIX = "invalid_prefix"
WARNING_ARCHIVED = "archived"


@dataclass(frozen=True)
class RawBatch:
    """一个 raw_data 批次及其入库状态。"""

    key: str
    date: str
    prefix: str
    source_dir: Path
    file_count: int
    nested_count: int
    target_exists: bool
    is_bead: bool
    status: str

    @property
    def pending(self) -> bool:
        return self.status in {RAW_BATCH_PENDING, RAW_BATCH_PENDING_BEAD}

    @property
    def blocked(self) -> bool:
        return self.status in {RAW_BATCH_BLOCKED_NESTED, RAW_BATCH_BLOCKED_EMPTY}


@dataclass(frozen=True)
class RawBatchScan:
    """一次 raw_data 扫描的批次与忽略项。"""

    batches: tuple[RawBatch, ...]
    warnings: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class FolderIngestRequest:
    """描述一次单文件夹入库请求。"""

    spec: DatasetSpec
    source_dir: Path | str
    date_name: str
    prefix: str
    apply: bool = False
    bead: bool = False
    progress_callback: ProgressCallback | None = None
    regenerate: bool = False


def load_folder_ingest_manifest(path: Path | str) -> dict:
    """读取 ASCII 命令行的 JSON 清单，支持非 ASCII 源路径。"""
    manifest_path = Path(path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("入库清单必须是 JSON 对象")
    return dict(payload)


def _notify(callback: ProgressCallback | None, message: str, done: int, total: int) -> None:
    if callback is not None:
        callback(message, done, total)


def is_valid_prefix(name: str) -> bool:
    """判断 raw_data 前缀是否为字母开头的 ASCII 标识。"""
    return bool(_PREFIX_PATTERN.fullmatch(str(name).strip()))


def resolve_batch_names(date_name: str, prefix: str, *, bead: bool = False) -> tuple[str, str]:
    """校验并返回 raw_data 批次对应的日期与前缀；小球批次固定为 小球。"""
    date_text = str(date_name).strip()
    if not is_date_name(date_text):
        raise ValueError("日期必须是八位数字，例如 20240101")
    if bead:
        return date_text, BEAD_FOLDER_NAME
    prefix_text = str(prefix).strip()
    if not is_valid_prefix(prefix_text):
        raise ValueError("前缀只能包含字母、数字、下划线或短横线，且以字母开头")
    return date_text, prefix_text


def scan_raw_batches(
    raw_root: Path | str,
    cosmic_root: Path | str,
) -> RawBatchScan:
    """扫描 raw_data/<日期>/<前缀> 并返回批次状态；不写任何文件。"""
    batches: list[RawBatch] = []
    warnings: list[tuple[str, str]] = []
    raw = Path(raw_root)
    cosmic = Path(cosmic_root)
    if not raw.is_dir():
        return RawBatchScan((), ())
    for date_dir in sorted(raw.iterdir(), key=lambda path: path.name):
        if not date_dir.is_dir() or date_dir.name.startswith("."):
            continue
        if not is_date_name(date_dir.name):
            warnings.append((WARNING_INVALID_DATE, date_dir.name))
            continue
        for folder in sorted(date_dir.iterdir(), key=lambda path: path.name):
            if not folder.is_dir() or folder.name.startswith("."):
                continue
            is_bead = folder.name == BEAD_FOLDER_NAME
            if not is_bead and not is_valid_prefix(folder.name):
                warnings.append((WARNING_INVALID_PREFIX, f"{date_dir.name}/{folder.name}"))
                continue
            if (cosmic / FOLDER_DELETE_RELATIVE / date_dir.name / folder.name).is_dir():
                warnings.append((WARNING_ARCHIVED, f"{date_dir.name}/{folder.name}"))
                continue
            direct_count = nested_count = 0
            for directory, filenames in iter_arc_dirs(folder):
                nested_count += len(filenames)
                if directory == folder:
                    direct_count = len(filenames)
            target_exists = (cosmic / date_dir.name / folder.name).is_dir()
            if target_exists:
                status = RAW_BATCH_GENERATED_BEAD if is_bead else RAW_BATCH_GENERATED
            elif nested_count != direct_count:
                status = RAW_BATCH_BLOCKED_NESTED
            elif direct_count == 0:
                status = RAW_BATCH_BLOCKED_EMPTY
            elif is_bead:
                status = RAW_BATCH_PENDING_BEAD
            else:
                status = RAW_BATCH_PENDING
            batches.append(
                RawBatch(
                    key=f"{date_dir.name}/{folder.name}",
                    date=date_dir.name,
                    prefix=folder.name,
                    source_dir=folder,
                    file_count=int(direct_count),
                    nested_count=int(nested_count),
                    target_exists=bool(target_exists),
                    is_bead=bool(is_bead),
                    status=status,
                )
            )
    return RawBatchScan(tuple(batches), tuple(warnings))


def build_folder_ingest_request(
    spec: DatasetSpec,
    source_dir: Path | str,
    date_name: str,
    prefix: str | None,
    *,
    apply: bool = False,
    bead: bool = False,
    regenerate: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> FolderIngestRequest:
    """构造单文件夹入库请求；bead 时前缀固定为小球。"""
    date_text, prefix_text = resolve_batch_names(date_name, prefix or "", bead=bead)
    return FolderIngestRequest(
        spec=spec,
        source_dir=source_dir,
        date_name=date_text,
        prefix=prefix_text,
        apply=apply,
        bead=bead,
        regenerate=regenerate,
        progress_callback=progress_callback,
    )


def _resolve_source(
    spec: DatasetSpec,
    source_dir: Path | str,
    date_text: str,
    prefix_text: str,
) -> Path:
    """校验来源；数据集内只允许 raw_data/<date>/<prefix>，外部路径保持开放。"""
    source = Path(source_dir).resolve()
    if not source.is_dir():
        raise ValueError(f"源文件夹不存在：{source}")
    dataset_dir = spec.dataset_dir
    if source == dataset_dir:
        raise ValueError("源文件夹不能是数据集根目录")
    if source.is_relative_to(dataset_dir):
        expected = (spec.raw_dir / date_text / prefix_text).resolve()
        if source != expected:
            raise ValueError(
                f"数据集内来源必须是 {DATASET_RAW_DIR_NAME}/{date_text}/{prefix_text}，当前为 {source}"
            )
    return source


def _validate_written_folder(target_dir: Path, folder) -> None:
    """校验临时目录中每个文件的行数、波数轴和有限值。"""
    for index, name in enumerate(folder.names):
        path = target_dir / name
        wavenumbers, intensities = read_arc_data(path)
        if wavenumbers.size != folder.wavenumbers[index].size or intensities.size != wavenumbers.size:
            raise ValueError(f"写出校验失败：{path}")
        if not np.allclose(wavenumbers, folder.wavenumbers[index], rtol=0.0, atol=1e-9):
            raise ValueError(f"写出波数轴变化：{path}")
        if not np.isfinite(intensities).all():
            raise ValueError(f"写出包含非有限值：{path}")


def _blocked_reason(report: dict) -> str | None:
    if report["status"] == "skipped_small":
        return f"有效谱数不足 min_spectra：{report['spectrum_count']}"
    return None


def _match_active_spectra(raw: SpectrumFolder, active: SpectrumFolder, cleaned: np.ndarray) -> np.ndarray:
    """只刷新在库同名谱的强度，保留补偿后的原轴，绝不恢复已移除的谱。"""
    indices = {name: i for i, name in enumerate(raw.names)}
    missing = [name for name in active.names if name not in indices]
    if missing:
        raise ValueError(f"raw_data 缺少在库光谱 {missing[0]} 等 {len(missing)} 条，未覆盖")
    rows = [indices[name] for name in active.names]
    if raw.wavenumbers.shape[1] != active.wavenumbers.shape[1]:
        raise ValueError("原始谱与在库谱点数不一致，未覆盖")
    offsets = active.wavenumbers - raw.wavenumbers[rows]
    if not np.allclose(offsets, offsets[0, 0], rtol=0, atol=1e-8):
        raise ValueError("原始谱与在库谱波数轴不匹配，未覆盖")
    return cleaned[rows]


def run_folder_ingest(request: FolderIngestRequest) -> dict:
    """默认只新增文件夹，显式重算时只更新现有活动谱。"""
    spec = request.spec
    date_text, prefix_text = resolve_batch_names(
        request.date_name, request.prefix, bead=request.bead,
    )
    source = _resolve_source(spec, request.source_dir, date_text, prefix_text)
    target = spec.cosmic_dir / date_text / prefix_text
    archive = spec.cosmic_dir / FOLDER_DELETE_RELATIVE / date_text / prefix_text
    if archive.is_dir():
        raise ValueError(f"{date_text}/{prefix_text} 已整夹归档，请到数据清洗页恢复")
    target_exists = target.exists()
    if request.regenerate:
        if not target.is_dir() or source != (spec.raw_dir / date_text / prefix_text).resolve():
            raise ValueError("重新生成需要对应的 raw_data 和 cosmic_data 文件夹")
        if target.resolve() != target or not source.is_relative_to(spec.raw_dir) or source == target:
            raise ValueError("重新生成的目标路径无效")
    elif not request.apply and target_exists:
        return {
            "dataset_id": spec.dataset_id,
            "folder_key": f"{date_text}/{prefix_text}",
            "source_dir": str(source),
            "target_dir": str(target),
            "target_exists": True,
            "bead": request.bead,
            "status": "already_generated",
            "applied": False,
            "blocked_reason": "目标已存在，不覆盖",
        }
    elif target_exists:
        raise ValueError(f"目标已存在，不覆盖：{target}")

    _notify(request.progress_callback, "读取源文件夹", 0, 3)
    folder = read_spectrum_folder(source, folder_key=f"{date_text}/{prefix_text}")
    if request.bead:
        _notify(request.progress_callback, "去文件头", 1, 3)
        cleaned = folder.intensities.copy()
        report = build_bead_folder_report(folder)
        options_payload = None
        options_hash = None
    else:
        options = spec.cosmic_removal
        _notify(request.progress_callback, "检测与替换尖峰", 1, 3)
        cleaned, report = clean_spectrum_folder(folder, options)
        options_payload = build_folder_cosmic_payload(options)
        options_hash = hashlib.sha256(
            json.dumps(options_payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
        ).hexdigest()
    report = dict(report)
    report.update({
        "dataset_id": spec.dataset_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "bead": request.bead,
        "source_fingerprint": fingerprint_paths(folder.paths, folder.source_dir),
        "target_dir": str(target),
        "target_exists": target_exists,
        "options": options_payload,
        "options_hash": options_hash,
    })
    blocked = _blocked_reason(report)
    if request.regenerate:
        active = read_spectrum_folder(target, folder_key=folder.folder_key)
        if any(path.resolve() != path for path in active.paths):
            raise ValueError("在库光谱含链接，未覆盖")
        cleaned = _match_active_spectra(folder, active, cleaned)
        folder = active
        changed = np.any(cleaned != active.intensities, axis=1)
        report.update(active_spectra=len(active.names), changed_spectra=int(changed.sum()))
        if not changed.any() and blocked is None:
            return {**report, "status": "unchanged", "applied": False}
        target_fingerprint = fingerprint_paths(active.paths, target)
    if blocked is not None:
        report["blocked_reason"] = blocked
    if not request.apply:
        report["applied"] = False
        return report
    if blocked is not None:
        raise ValueError(blocked)

    temporary = create_temporary_path(target)
    temporary.mkdir(parents=True, exist_ok=False)
    state_path = pipeline_state_path_for_spec(spec)
    report_path = spec.metadata_dir / _REPORT_NAME
    snapshots = [target, state_path, lineage_path(spec.cosmic_dir), report_path]
    if request.regenerate and request.bead:
        snapshots.append(spec.shift_dir / date_text / SHIFT_DIR_NAME / "affine.json")
    try:
        _notify(request.progress_callback, "写出无文件头光谱", 2, 3)
        write_spectrum_folder(folder, cleaned, temporary)
        _validate_written_folder(temporary, folder)
        if request.regenerate:
            if target_fingerprint != fingerprint_paths(list_arc_data_paths(target), target):
                raise ValueError("在库光谱已变化，请刷新后重试")
        elif archive.is_dir():
            raise ValueError(f"{folder.folder_key} 已整夹归档，取消入库")
        elif target.exists():
            raise ValueError(f"目标已存在，不覆盖：{target}")
        _notify(request.progress_callback, "生成 cosmic_data", 3, 3)
        with preserve_paths(snapshots):
            if request.regenerate:
                for path, update in zip(folder.paths, changed):
                    if update:
                        publish_file(temporary / path.name, path)
            else:
                rename_directory(temporary, target)
            _notify(request.progress_callback, "刷新入库记录", 3, 3)
            payload = initialize_folder_lineage(spec.cosmic_dir, date_names={date_text})
            state = load_pipeline_state(state_path)
            if request.regenerate:
                record_cosmic_regeneration(payload, folder.folder_key, bead=request.bead)
                write_folder_lineage(spec.cosmic_dir, payload)
                if request.bead:
                    invalidate_calibration_report(spec.shift_dir, date_text, reason="bead_regenerated")
            state.cleaning.folder_catalog.setdefault(date_text, set()).add(prefix_text)
            state.cleaning.completed_folder_keys.discard(folder.folder_key)
            if request.bead:
                state.cleaning.bead_review_fingerprints.pop(date_text, None)
            elif not request.regenerate:
                mark_folders_reviewed(spec.cosmic_dir, [folder.folder_key], reviewed=False)
            refresh_fingerprints(spec.metadata_dir, spec.cosmic_dir, date_names={date_text})
            sync_pipeline_state_from_lineage(spec.cosmic_dir, state)
            invalidate_downstream(state, [date_text])
            write_pipeline_state(state_path, state)
            report["applied"] = True
            report["report_path"] = str(report_path)
            write_json(report_path, report)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)

    return report


def format_ingest_summary(report: dict) -> str:
    """把入库报告压缩成命令行可读摘要。"""
    lines = [
        f"status={report.get('status')} applied={report.get('applied')}",
        f"source={report.get('source_dir')}",
        f"target={report.get('target_dir')}",
    ]
    if "spectrum_count" in report:
        lines.append(
            f"files={report.get('spectrum_count')} removed_points={report.get('removed_points')} "
            f"removed_spectra={report.get('removed_spectra')}"
        )
    if report.get("blocked_reason"):
        lines.append("blocked=" + str(report["blocked_reason"]))
    return "\n".join(lines)
