"""数据集配置页：选择数据集文件夹并维护 dataset.json。"""

from __future__ import annotations

import re
from dataclasses import replace

import streamlit as st

from ramanv2.data.datasets import write_dataset_config
from ramanv2.data.folder_cosmic import build_folder_cosmic_payload
from ramanv2.data.hierarchy_spec import default_level_display_names
from ramanv2.ui.page_context import PageContext
from ramanv2.ui.page_state import (
    INVALIDATE_ALL,
    UI_ACTION_ERRORS,
    invalidate_ui_cache,
    render_action_error,
)


_BAD_BAND_PATTERN = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*[-~]\s*(\d+(?:\.\d+)?)\s*$")


def _parse_bad_bands(text: str) -> tuple[tuple[float, float], ...]:
    """解析“900-940, 1000-1010”形式的坏区。"""
    items = [item for item in re.split(r"[,，;；\n]", text or "") if item.strip()]
    bands = []
    for item in items:
        match = _BAD_BAND_PATTERN.fullmatch(item)
        if match is None:
            raise ValueError(f"坏区格式无效：{item}（示例：900-940）")
        bands.append((float(match.group(1)), float(match.group(2))))
    return tuple(bands)


def _format_bad_bands(bands: tuple[tuple[float, float], ...]) -> str:
    return ", ".join(f"{start:g}-{end:g}" for start, end in bands)


def render_dataset_config_page(context: PageContext) -> None:
    """选择数据集目录并保存显示名、数据集 ID 与坏区。"""
    st.title("数据集配置")
    st.caption(
        "数据放在 cosmic_data，或放 raw_data 后到「宇宙射线去除」生成；"
        "显示名默认用文件夹名"
    )
    if st.button("刷新数据集列表", key="dataset_config_refresh"):
        st.rerun()

    registry = context.registry
    specs = registry.list_datasets()
    if not specs:
        st.warning("dataset 下没有可识别的数据集目录")
        return

    dataset_ids = [spec.dataset_id for spec in specs]
    current_id = context.dataset_spec.dataset_id
    if current_id not in dataset_ids:
        current_id = dataset_ids[0]
    selected_id = st.selectbox(
        "数据集文件夹",
        dataset_ids,
        index=dataset_ids.index(current_id),
        format_func=lambda value: next(
            (
                f"{spec.directory.name}（{spec.dataset_id}）"
                + ("" if spec.config_path.is_file() else " · 未配置")
                for spec in specs
                if spec.dataset_id == value
            ),
            value,
        ),
        key="dataset_config_folder",
    )
    spec = registry.resolve(selected_id)
    st.caption(f"文件夹路径：{spec.dataset_dir}")

    configured = spec.config_path.is_file()
    default_display_name = spec.display_name if configured else spec.directory.name
    default_dataset_id = spec.dataset_id if configured else spec.directory.name
    default_bands = _format_bad_bands(spec.bad_bands)
    current_levels = spec.hierarchy.levels
    fallback_names = default_level_display_names(len(current_levels))
    with st.form("dataset_config_form"):
        display_name = st.text_input("显示名", value=default_display_name)
        dataset_id = st.text_input(
            "数据集 ID（ASCII，用于命令与配置）",
            value=default_dataset_id,
        )
        if len(current_levels) == 2:
            level_columns = st.columns(2)
            top_level_name = level_columns[0].text_input(
                f"上层名称（留空默认「{fallback_names[0]}」）",
                value=current_levels[0].display_name,
            )
            leaf_level_name = level_columns[1].text_input(
                f"类别层名称（留空默认「{fallback_names[1]}」）",
                value=current_levels[1].display_name,
            )
            level_name_inputs = (top_level_name, leaf_level_name)
        else:
            leaf_level_name = st.text_input(
                f"类别层名称（留空默认「{fallback_names[0]}」）",
                value=current_levels[0].display_name,
            )
            level_name_inputs = (leaf_level_name,)
        cosmic_enable = st.checkbox(
            "启用文件夹级去宇宙射线",
            value=spec.cosmic_removal.enable,
            help="启用后可在「宇宙射线去除」从 raw_data 生成 cosmic_data",
        )
        bad_bands_text = st.text_input(
            "坏区（多个用逗号分隔，留空表示无）",
            value=default_bands,
        )
        submitted = st.form_submit_button("保存数据集配置", width="stretch")

    if submitted:
        try:
            dataset_id = dataset_id.strip()
            if not re.fullmatch(r"[A-Za-z0-9_-]+", dataset_id):
                raise ValueError("数据集 ID 只能包含字母、数字、下划线或短横线")
            bands = _parse_bad_bands(bad_bands_text)
            stripped_level_names = [value.strip() for value in level_name_inputs]
            resolved_level_names = (
                []
                if not any(stripped_level_names)
                else [
                    value or fallback
                    for value, fallback in zip(stripped_level_names, fallback_names)
                ]
            )
            write_dataset_config(
                spec.dataset_dir,
                display_name,
                bands,
                dataset_id=dataset_id,
                level_names=resolved_level_names,
                cosmic_removal=build_folder_cosmic_payload(
                    replace(spec.cosmic_removal, enable=bool(cosmic_enable))
                ),
                is_default=spec.is_default,
            )
        except UI_ACTION_ERRORS as error:
            render_action_error("保存", error)
            return
        if dataset_id != st.session_state.get("dataset_id"):
            for key in list(st.session_state.keys()):
                if key not in {"dataset_id", "active_page"}:
                    del st.session_state[key]
        st.session_state["dataset_id"] = dataset_id
        invalidate_ui_cache(*INVALIDATE_ALL)
        st.rerun()
