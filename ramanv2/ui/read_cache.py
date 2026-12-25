"""Streamlit 页面中可安全复用的只读扫描缓存。"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from ramanv2.common.file_ops import read_json
from ramanv2.data.count import collect_taxon_counts, summarize_dataset, summarize_dataset_hierarchy
from ramanv2.data.dataset_mapping import resolve_taxonomy_path
from ramanv2.data.datasets import DATASET_CONFIG_FILE_NAME, DatasetRegistry, load_dataset_registry
from ramanv2.data.hierarchy_spec import HierarchySpec
from ramanv2.data.runtime.index import DatasetIndex
from ramanv2.experiments.run_manifest import collect_experiment_dirs


@st.cache_data(show_spinner=False, max_entries=32)
def cached_dataset_summary(root_dir: str, version: tuple[int, str, str]) -> dict[str, int | bool]:
    """缓存数据集统计；版本由页面写入操作主动递增。"""
    del version
    return summarize_dataset(Path(root_dir))


@st.cache_data(show_spinner=False, max_entries=16)
def cached_dataset_hierarchy_summary(
    root_dir: str,
    hierarchy_payload: str,
    version: tuple[int, str, str],
) -> dict[str, object]:
    """按分类配置缓存类别数量。"""
    del version
    return summarize_dataset_hierarchy(
        Path(root_dir),
        HierarchySpec.from_payload(json.loads(hierarchy_payload)),
    )


@st.cache_data(show_spinner=False, max_entries=16)
def cached_dataset_taxon_counts(
    root_dir: str,
    hierarchy_payload: str,
    version: tuple[int, str, str],
) -> dict[str, object]:
    """缓存类别明细，分类配置或数据变化时失效。"""
    del version
    return collect_taxon_counts(
        Path(root_dir),
        HierarchySpec.from_payload(json.loads(hierarchy_payload)),
    )


@st.cache_resource(show_spinner=False)
def cached_dataset_index(train_dir: str, version: int, hierarchy_json: str) -> DatasetIndex | None:
    """缓存统一种标签的只读目录索引，不加载全部强度数组。"""
    del version
    path = Path(train_dir)
    if not path.is_dir():
        return None
    try:
        return DatasetIndex(
            path,
            hierarchy=HierarchySpec.from_payload(json.loads(hierarchy_json)),
            load_intensity_enable=False,
        )
    except (OSError, RuntimeError, ValueError):
        return None


@st.cache_data(show_spinner=False, max_entries=128)
def cached_json_file(path_string: str, modified_ns: int, size: int) -> dict[str, object] | None:
    """缓存页面只读 JSON；修改时间或大小变化会自动失效。"""
    del modified_ns, size
    path = Path(path_string)
    try:
        payload = read_json(path)
    except (OSError, ValueError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def _path_stamp(path: Path) -> tuple[int, int]:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return 0, 0
    return stat.st_mtime_ns, stat.st_size


def render_cached_image(path: Path, caption: str | None = None) -> None:
    """复用 Streamlit 的图片消息与媒体数据，避免重跑时重复缩放和编码。"""
    _render_image(str(path.absolute()), _path_stamp(path), caption)


@st.cache_data(show_spinner=False, max_entries=32)
def _render_image(path: str, stamp: tuple[int, int], caption: str | None) -> None:
    del stamp
    st.image(path, caption=caption, width="stretch")


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_dataset_registry(root: str, fingerprints: tuple[tuple[str, int, int], ...]) -> DatasetRegistry:
    del fingerprints
    return load_dataset_registry(root)


def load_page_dataset_registry(root: Path) -> DatasetRegistry:
    """切页时仅检查数据集配置和分类文件的指纹，沿用注册表的完整校验。"""
    fingerprints = []
    if root.is_dir():
        for directory in sorted(root.iterdir()):
            if not directory.is_dir():
                continue
            config_path = directory / DATASET_CONFIG_FILE_NAME
            stamp = _path_stamp(config_path)
            if stamp == (0, 0):
                fingerprints.append((str(directory), *_path_stamp(directory)))
                continue
            fingerprints.append((str(config_path), *stamp))
            config = cached_json_file(str(config_path), *stamp) or {}
            taxonomy = resolve_taxonomy_path(config.get("taxonomy"), directory)
            if taxonomy is not None:
                fingerprints.append((str(taxonomy), *_path_stamp(taxonomy)))
    return _cached_dataset_registry(str(root), tuple(fingerprints))


@st.cache_data(show_spinner=False, ttl=5, max_entries=12)
def _cached_experiment_dirs(
    root: str, root_stamp: tuple[int, int], training_version: int,
) -> tuple[tuple[Path, bool], ...]:
    del root_stamp, training_version
    return collect_experiment_dirs(root)


def list_page_experiment_dirs(root: Path, training_version: int, *, for_results: bool = False) -> tuple[Path, ...]:
    """结果和推理页共享扫描；同一日期下的外部新实验会在短缓存过期后发现。"""
    scans = _cached_experiment_dirs(str(root), _path_stamp(root), training_version)
    return tuple(path for path, inference_enable in scans if for_results or inference_enable)


@st.cache_data(show_spinner=False)
def cached_file_bytes(path_string: str, modified_ns: int, size: int) -> bytes:
    """缓存下载文件内容，避免页面重跑时重复读取大压缩包。"""
    del modified_ns, size
    return Path(path_string).read_bytes()


@st.cache_data(show_spinner=False)
def cached_text_file(path_string: str, modified_ns: int, size: int) -> str:
    """缓存日志/摘要等只读文本；修改时间或大小变化会自动失效。"""
    del modified_ns, size
    try:
        return Path(path_string).read_text(encoding="utf-8")
    except OSError:
        return ""


@st.cache_data(show_spinner=False)
def cached_calibration_reports(
    shift_root: str,
    report_fingerprint: tuple[tuple[str, int, int], ...],
) -> dict[str, dict[str, object] | None]:
    """缓存日期级仿射报告；报告文件的 mtime/size 指纹变化时自动失效。"""
    from ramanv2.data.calibration.affine import load_calibration_report

    root = Path(shift_root)
    return {
        date_name: load_calibration_report(root, date_name)
        for date_name, _, _ in report_fingerprint
    }
