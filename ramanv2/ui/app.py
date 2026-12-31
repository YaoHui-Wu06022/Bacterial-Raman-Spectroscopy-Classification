"""Raman Web 侧栏流程导航。"""

from __future__ import annotations

import importlib
from pathlib import Path

import streamlit as st

from ramanv2.common.paths import DATASET_ROOT
from ramanv2.data.datasets import DatasetRegistry
from ramanv2.pipeline.state import load_pipeline_state
from ramanv2.ui.page_context import build_page_context
from ramanv2.ui.read_cache import load_page_dataset_registry


PAGE_TARGETS = {
    "数据集配置": ("dataset_config", "render_dataset_config_page", "database"),
    "宇宙射线去除": ("cosmic_removal", "render_cosmic_removal_page", "electric_bolt"),
    "数据清洗": ("cleaning", "render_cleaning_page", "cleaning_services"),
    "仿射校准": ("affine_calibration", "render_affine_calibration_page", "query_stats"),
    "数据集获取": ("dataset_acquisition", "render_dataset_acquisition_page", "folder_open"),
    "训练配置": ("model_training", "render_training_page", "tune"),
    "结果分析": ("result_analysis", "render_result_analysis_page", "bar_chart"),
    "样本推理": ("sample_inference", "render_sample_inference_page", "science"),
}
PAGE_NAMES = tuple(PAGE_TARGETS)
PAGE_GROUPS = {"数据准备": PAGE_NAMES[:5], "训练与应用": PAGE_NAMES[5:]}
_DATASET_SESSION_KEYS = {"dataset_id", "active_page"}


def _select_dataset_id(registry: DatasetRegistry) -> str:
    """只列出已配置的数据集，切换时保留当前页面。"""
    labels = {
        spec.dataset_id: f"{spec.display_name} · {spec.dataset_id}" if spec.display_name != spec.dataset_id else spec.display_name
        for spec in registry.list_datasets() if spec.config_path.is_file()
    }
    if not labels:
        return registry.default_dataset_id
    previous = st.session_state.get("dataset_id")
    current = previous if previous in labels else registry.default_dataset_id
    dataset_ids = list(labels)
    selected = st.selectbox(
        "数据集",
        dataset_ids,
        index=dataset_ids.index(current) if current in labels else 0,
        format_func=labels.get,
        label_visibility="collapsed",
    )
    if selected != previous:
        for key in list(st.session_state.keys()):
            if key not in _DATASET_SESSION_KEYS:
                del st.session_state[key]
    st.session_state["dataset_id"] = selected
    return selected


def main() -> None:
    st.set_page_config(page_title="Raman 光谱工作台", page_icon=":material/show_chart:", layout="wide")
    st.html(Path(__file__).with_name("workbench.css"))
    try:
        registry = load_page_dataset_registry(DATASET_ROOT)
    except FileNotFoundError as error:
        st.info(str(error))
        return
    except (ValueError, OSError, KeyError) as error:
        st.error(f"无法读取数据集配置。{error}")
        return
    with st.sidebar:
        st.html('<div class="raman-brand"><div>Raman<small>WORKSPACE</small></div></div>')
        dataset_id = _select_dataset_id(registry)
    context = build_page_context(dataset_id, registry)
    current = st.session_state.get("active_page")
    if current is None and context.has_dataset_config:
        current = load_pipeline_state(context.state_file).active_page
    if not context.has_dataset_config or current not in PAGE_TARGETS:
        current = PAGE_NAMES[0]
    st.session_state["active_page"] = current
    with st.sidebar.container(key="flow_nav", gap=None):
        for group, names in PAGE_GROUPS.items():
            st.caption(group)
            for name in names:
                module, _, icon = PAGE_TARGETS[name]
                st.button(
                    name, key=f"nav_{module}", icon=f":material/{icon}:", width="stretch",
                    type="primary" if name == current else "tertiary",
                    disabled=not context.has_dataset_config and name != current,
                    on_click=st.session_state.__setitem__, args=("active_page", name),
                )
    current_group = next(group for group, names in PAGE_GROUPS.items() if current in names)
    module, renderer, _ = PAGE_TARGETS[current]
    page = importlib.import_module(f"ramanv2.ui.page_views.{module}")
    with st.container(key="breadcrumb", horizontal=True, vertical_alignment="center"):
        st.markdown(f":material/grid_view:　{current_group}　:material/chevron_right:　**{current}**")
        if current == "数据清洗" and st.button(
            "重新审核", icon=":material/history:", type="tertiary", disabled=not context.data_root.is_dir(),
        ):
            page.render_reopen_dialog(context)
    getattr(page, renderer)(context)
