"""前置流水线的持久化状态（SQLite 元数据）。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from ramanv2.pipeline.db import (
    DATABASE_FILE_NAME,
    load_state_payload,
    save_state_payload,
)

if TYPE_CHECKING:
    from ramanv2.data.datasets import DatasetSpec


PIPELINE_STATE_VERSION = 1
COMMIT_LOG_NAME = "commit_log.jsonl"


@dataclass
class CleaningState:
    """保存单日期增量审核的可恢复状态。"""

    current_date_name: str | None = None
    current_folder_key: str | None = None
    folder_catalog: dict[str, set[str]] = field(default_factory=dict)
    marked_paths: set[str] = field(default_factory=set)
    mark_reasons: dict[str, set[str]] = field(default_factory=dict)
    completed_folder_keys: set[str] = field(default_factory=set)
    completed_date_names: set[str] = field(default_factory=set)
    folder_page_indices: dict[str, int] = field(default_factory=dict)
    committed_paths: set[str] = field(default_factory=set)
    bead_review_fingerprints: dict[str, str] = field(default_factory=dict)

    def pending_catalog_dates(self) -> set[str]:
        """返回目录清单中仍有未审核文件夹（含小球）的日期。"""
        return {date for date in self.folder_catalog if not self.is_catalog_complete(date)}

    def is_catalog_complete(self, date_name: str) -> bool:
        """这里只核对清单内的审核进度，日期是否有普通样本由调用方判断。"""
        return all(f"{date_name}/{name}" in self.completed_folder_keys for name in self.folder_catalog[date_name])

    def is_reviewed_date(self, date_name: str, physical_names: set[str]) -> bool:
        """日期完成后可能新增文件夹，发布时还要核对当前在库目录。"""
        return date_name in self.completed_date_names and bool(physical_names) and all(
            f"{date_name}/{name}" in self.completed_folder_keys for name in physical_names
        )

    def to_payload(self) -> dict[str, object]:
        return {
            "current_date_name": self.current_date_name,
            "current_folder_key": self.current_folder_key,
            "folder_catalog": {
                date_name: sorted(folder_names)
                for date_name, folder_names in sorted(self.folder_catalog.items())
            },
            "marked_paths": sorted(self.marked_paths),
            "mark_reasons": {
                path: sorted(reasons)
                for path, reasons in sorted(self.mark_reasons.items())
                if reasons
            },
            "completed_folder_keys": sorted(self.completed_folder_keys),
            "completed_date_names": sorted(self.completed_date_names),
            "folder_page_indices": dict(sorted(self.folder_page_indices.items())),
            "committed_paths": sorted(self.committed_paths),
            "bead_review_fingerprints": dict(sorted(self.bead_review_fingerprints.items())),
        }

    @classmethod
    def from_payload(cls, payload: object) -> "CleaningState":
        if not isinstance(payload, dict):
            raise ValueError("cleaning 状态必须是 JSON 对象")

        def read_paths(name: str) -> set[str]:
            value = payload.get(name, [])
            if not isinstance(value, list):
                raise ValueError(f"cleaning.{name} 必须是列表")
            return {str(item).replace("\\", "/") for item in value}

        raw_catalog = payload.get("folder_catalog", {})
        if not isinstance(raw_catalog, dict):
            raise ValueError("cleaning.folder_catalog 必须是对象")
        folder_catalog = {}
        for date_name, names in raw_catalog.items():
            if not isinstance(names, list):
                raise ValueError("cleaning.folder_catalog 的值必须是列表")
            folder_catalog[str(date_name)] = {str(name) for name in names}

        raw_reasons = payload.get("mark_reasons", {})
        if not isinstance(raw_reasons, dict):
            raise ValueError("cleaning.mark_reasons 必须是对象")
        mark_reasons = {}
        for path, reasons in raw_reasons.items():
            if not isinstance(reasons, list):
                raise ValueError("cleaning.mark_reasons 的值必须是列表")
            mark_reasons[str(path).replace("\\", "/")] = {str(reason) for reason in reasons}

        raw_pages = payload.get("folder_page_indices", {})
        if not isinstance(raw_pages, dict):
            raise ValueError("cleaning.folder_page_indices 必须是对象")
        folder_page_indices = {}
        for key, value in raw_pages.items():
            if not isinstance(value, int) or value < 0:
                raise ValueError("cleaning.folder_page_indices 必须是非负整数")
            folder_page_indices[str(key)] = value

        raw_bead_fingerprints = payload.get("bead_review_fingerprints", {})
        if not isinstance(raw_bead_fingerprints, dict):
            raise ValueError("cleaning.bead_review_fingerprints 必须是对象")
        bead_review_fingerprints = {
            str(date_name): str(fingerprint)
            for date_name, fingerprint in raw_bead_fingerprints.items()
            if fingerprint is not None
        }

        return cls(
            current_date_name=_optional_string(payload.get("current_date_name")),
            current_folder_key=_optional_string(payload.get("current_folder_key")),
            folder_catalog=folder_catalog,
            marked_paths=read_paths("marked_paths"),
            mark_reasons=mark_reasons,
            completed_folder_keys=read_paths("completed_folder_keys"),
            completed_date_names=read_paths("completed_date_names"),
            folder_page_indices=folder_page_indices,
            committed_paths=read_paths("committed_paths"),
            bead_review_fingerprints=bead_review_fingerprints,
        )


@dataclass
class PipelineState:
    """保存六个页面共享的流程门禁。"""

    active_page: str = "数据清洗"
    cleaning: CleaningState = field(default_factory=CleaningState)
    affine_completed_dates: set[str] = field(default_factory=set)
    init_generated_dates: set[str] = field(default_factory=set)
    dataset_builds: dict[str, dict[str, object]] = field(default_factory=dict)
    updated_at: str | None = None

    def apply_lineage_progress(self, cleaning_dates: set[str], affine_dates: set[str], init_dates: set[str]) -> None:
        """合并来源进度时，清单里仍待审的小球或普通样本优先。"""
        self.cleaning.completed_date_names = cleaning_dates - self.cleaning.pending_catalog_dates()
        self.affine_completed_dates = affine_dates
        self.init_generated_dates = init_dates

    def copy(self) -> "PipelineState":
        """为发布事务隔离工作状态，包括嵌套的构建报告与清洗记录。"""
        return self.from_payload(deepcopy(self.to_payload()))

    def to_payload(self) -> dict[str, object]:
        return {
            "version": PIPELINE_STATE_VERSION,
            "active_page": self.active_page,
            "cleaning": self.cleaning.to_payload(),
            "affine_completed_dates": sorted(self.affine_completed_dates),
            "init_generated_dates": sorted(self.init_generated_dates),
            "dataset_builds": self.dataset_builds,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_payload(cls, payload: object) -> "PipelineState":
        if not isinstance(payload, dict):
            raise ValueError("流水线状态必须是 JSON 对象")
        if payload.get("version") != PIPELINE_STATE_VERSION:
            raise ValueError(f"流水线状态版本必须为 {PIPELINE_STATE_VERSION}")
        cleaning = CleaningState.from_payload(payload.get("cleaning", {}))
        return cls(
            active_page=str(payload.get("active_page", "数据清洗")),
            cleaning=cleaning,
            affine_completed_dates=_read_string_set(payload.get("affine_completed_dates", []), "affine_completed_dates"),
            init_generated_dates=_read_string_set(payload.get("init_generated_dates", []), "init_generated_dates"),
            dataset_builds=_read_dict(payload.get("dataset_builds", {}), "dataset_builds"),
            updated_at=_optional_string(payload.get("updated_at")),
        )


def pipeline_state_path_for_spec(spec: "DatasetSpec") -> Path:
    """按已解析的数据集规格返回流水线数据库路径，避免重复扫描注册表。"""
    return Path(spec.metadata_dir) / DATABASE_FILE_NAME


def load_pipeline_state(path: Path | str) -> PipelineState:
    target = Path(path)
    payload = load_state_payload(target) if target.is_file() else None
    if payload is None:
        return PipelineState()
    return PipelineState.from_payload(payload)


def write_pipeline_state(path: Path | str, state: PipelineState) -> None:
    state.updated_at = datetime.now(timezone.utc).isoformat()
    save_state_payload(path, state.to_payload())


def _optional_string(value: object) -> str | None:
    return None if value is None else str(value)


def _read_string_set(value: object, name: str) -> set[str]:
    if not isinstance(value, list):
        raise ValueError(f"{name} 必须是列表")
    return {str(item) for item in value}


def _read_dict(value: object, name: str) -> dict[str, dict[str, object]]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} 必须是对象")
    result = {}
    for key, item in value.items():
        if not isinstance(item, dict):
            raise ValueError(f"{name}.{key} 必须是对象")
        result[str(key)] = dict(item)
    return result


def set_full_init_pending_dates(report: dict, dates: set[str]) -> None:
    """按尚未同步的日期更新全量构建状态。"""
    report["pending_dates"] = sorted(dates)
    report["status"] = "pending" if dates else "ready"


def invalidate_downstream(
    state: PipelineState,
    date_names: list[str] | tuple[str, ...] | set[str],
) -> dict[str, object]:
    """源谱变化只标记 init 待重建；保留审核结论及已有 Profile 产物、记录。"""
    dates = {str(name) for name in date_names}
    if dates:
        state.init_generated_dates.difference_update(dates)
        report = state.dataset_builds.get("full_init")
        if isinstance(report, dict):
            set_full_init_pending_dates(report, set(report.get("pending_dates", [])) | dates)
        state.dataset_builds.pop("latest", None)
    return {"invalidated_dates": sorted(dates)}


__all__ = [
    "COMMIT_LOG_NAME",
    "CleaningState",
    "PIPELINE_STATE_VERSION",
    "PipelineState",
    "invalidate_downstream",
    "load_pipeline_state",
    "set_full_init_pending_dates",
    "write_pipeline_state",
]
