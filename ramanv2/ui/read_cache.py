"""Streamlit 页面中可安全复用的只读扫描缓存。"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from ramanv2.common.file_ops import read_json
from ramanv2.data.calibration.affine import load_calibration_report
from ramanv2.data.count import collect_taxon_counts, summarize_dataset, summarize_dataset_hierarchy
from ramanv2.data.hierarchy_spec import HierarchySpec
from ramanv2.data.runtime.index import DatasetIndex
from ramanv2.pipeline.cleaning import scan_date_names


@st.cache_data(show_spinner=False)
def cached_dataset_summary(root_dir: str, version: int | tuple[int, int]) -> dict[str, int | bool]:
    """缓存数据集统计；版本由页面写入操作主动递增。"""
    del version
    return summarize_dataset(Path(root_dir))


@st.cache_data(show_spinner=False)
def cached_dataset_hierarchy_summary(
    root_dir: str,
    hierarchy_payload: str,
    version: int | tuple[int, int],
) -> dict[str, object]:
    """按分类配置缓存类别数量。"""
    del version
    return summarize_dataset_hierarchy(
        Path(root_dir),
        HierarchySpec.from_payload(json.loads(hierarchy_payload)),
    )


@st.cache_data(show_spinner=False)
def cached_dataset_taxon_counts(
    root_dir: str,
    hierarchy_payload: str,
    version: int,
) -> dict[str, object]:
    """缓存类别明细，分类配置或数据变化时失效。"""
    del version
    return collect_taxon_counts(
        Path(root_dir),
        HierarchySpec.from_payload(json.loads(hierarchy_payload)),
    )


@st.cache_data(show_spinner=False)
def cached_directory_names(root_dir: str, version: int) -> tuple[str, ...]:
    """缓存日期目录名称，外部变更由重新扫描按钮刷新。"""
    del version
    root = Path(root_dir)
    if not root.is_dir():
        return ()
    return tuple(scan_date_names(root))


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


@st.cache_data(show_spinner=False)
def cached_json_file(path_string: str, modified_ns: int, size: int) -> dict[str, object] | None:
    """缓存页面只读 JSON；修改时间或大小变化会自动失效。"""
    del modified_ns, size
    path = Path(path_string)
    try:
        payload = read_json(path)
    except (OSError, ValueError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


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
    root = Path(shift_root)
    return {
        date_name: load_calibration_report(root, date_name)
        for date_name, _, _ in report_fingerprint
    }
