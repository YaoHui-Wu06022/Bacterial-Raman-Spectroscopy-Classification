"""数据集配置页：维护基础配置与分类表。"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import PureWindowsPath

import pandas as pd
import streamlit as st

from ramanv2.common.file_ops import read_json
from ramanv2.data.dataset_mapping import DatasetMapping
from ramanv2.data.datasets import write_dataset_config
from ramanv2.data.folder_cosmic import build_folder_cosmic_payload
from ramanv2.data.hierarchy_spec import default_level_display_names
from ramanv2.data.naming import parse_folder_prefix
from ramanv2.ui.page_context import PageContext
from ramanv2.ui.page_state import (
    INVALIDATE_ALL,
    UI_ACTION_ERRORS,
    invalidate_ui_cache,
    render_action_error,
    render_flash,
    set_flash,
)


_BAD_BAND_PATTERN = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*[-~]\s*(\d+(?:\.\d+)?)\s*$")
_TAXONOMY_COLUMNS = ("上层类别", "末层类别")
_INVALID_LABEL_PATTERN = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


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


def _parse_taxonomy_table(table: pd.DataFrame, mapping: DatasetMapping | None) -> DatasetMapping:
    """以末层类别的大写形式作为来源前缀，生成双层映射。"""
    levels = mapping.levels if mapping is not None else ("parent", "class")
    rows = {}
    for index, row in enumerate(table.itertuples(index=False, name=None), start=1):
        values = tuple("" if pd.isna(value) else str(value).strip() for value in row)
        if not any(values):
            continue
        if not all(values):
            raise ValueError(f"分类表第 {index} 行需要填写上层和末层类别")
        if any(
            _INVALID_LABEL_PATTERN.search(value)
            or value.startswith(".") or value.endswith(".")
            or PureWindowsPath(value).is_reserved()
            for value in values
        ):
            raise ValueError(f"分类表第 {index} 行包含不可用的目录名")
        leaf = values[-1]
        prefix = leaf.upper()
        if parse_folder_prefix(leaf, uppercase_enable=True) != prefix:
            raise ValueError(f"分类表第 {index} 行的末层类别应为文件夹前缀，如 ECL01 填 ECL")
        if prefix in rows:
            raise ValueError(f"分类表末层类别重复：{prefix}")
        rows[prefix] = dict(zip(levels, values))
    if not rows:
        raise ValueError("双层分类至少需要一行映射")
    if mapping is not None:
        return replace(mapping, rows=rows)
    return DatasetMapping(levels, prefix_level=levels[-1], grouping_key=levels[0], rows=rows)


def render_dataset_config_page(context: PageContext) -> None:
    """选择数据集目录并维护配置。"""
    with st.container(horizontal=True, vertical_alignment="center", key="config_title"):
        st.title("数据集配置", anchor=False, width="content")
        if st.button("刷新数据集列表", icon=":material/refresh:", key="dataset_config_refresh"):
            st.rerun()
    render_flash("dataset_config")
    st.caption("数据可放在 cosmic_data，或放入 raw_data 后到「宇宙射线去除」生成。显示名默认为文件夹名。")

    registry = context.registry
    specs = registry.list_datasets()
    if not specs:
        st.warning("dataset 下没有可识别的数据集目录")
        return

    dataset_ids = [spec.dataset_id for spec in specs]
    current_id = context.dataset_spec.dataset_id
    if current_id not in dataset_ids:
        current_id = dataset_ids[0]
    folder, levels = st.columns([2, 1])
    selected_id = folder.selectbox(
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
    folder.caption(f"文件夹路径：{spec.dataset_dir}")

    configured = spec.config_path.is_file()
    default_display_name = spec.display_name if configured else spec.directory.name
    default_dataset_id = spec.dataset_id if configured else spec.directory.name
    default_bands = _format_bad_bands(spec.bad_bands)
    current_levels = spec.hierarchy.levels
    level_count = levels.radio(
        "分类层级",
        (1, 2),
        index=len(current_levels) - 1,
        format_func={1: "单层", 2: "双层"}.get,
        horizontal=True,
        key=f"dataset_config_levels_{selected_id}",
    )
    fallback_names = default_level_display_names(level_count)
    mapping = None
    taxonomy_path = spec.taxonomy_path
    if level_count == 2:
        taxonomy_path = taxonomy_path or spec.dataset_dir / "taxonomy.json"
        if len(current_levels) == 2:
            mapping = spec.taxonomy_mapping
        elif spec.taxonomy_path is None and taxonomy_path.is_file():
            try:
                mapping = DatasetMapping.from_payload(read_json(taxonomy_path))
                if len(mapping.levels) != 2:
                    raise ValueError("双层分类表需要两个层级")
            except UI_ACTION_ERRORS as error:
                render_action_error("读取分类表", error)
                return
    level_defaults = fallback_names
    if len(current_levels) == level_count:
        level_defaults = tuple(level.display_name for level in current_levels)
    elif mapping is not None:
        level_defaults = tuple(mapping.labels.get(level, default) for level, default in zip(mapping.levels, fallback_names))
    form_key = f"dataset_config_form_{selected_id}_{level_count}"
    with st.form(form_key):
        st.subheader("基本信息", anchor=False)
        name, identifier = st.columns(2)
        display_name = name.text_input("显示名", value=default_display_name)
        dataset_id = identifier.text_input(
            "数据集 ID（ASCII，用于命令与配置）",
            value=default_dataset_id,
        )
        bad_bands_text = st.text_input(
            "坏区（多个用逗号分隔，留空表示无）",
            value=default_bands,
        )
        st.subheader("分类设置", anchor=False)
        if level_count == 2:
            level_columns = st.columns(2)
            top_level_name = level_columns[0].text_input(
                f"上层名称（留空默认「{fallback_names[0]}」）",
                value=level_defaults[0],
            )
            leaf_level_name = level_columns[1].text_input(
                f"类别层名称（留空默认「{fallback_names[1]}」）",
                value=level_defaults[1],
            )
            level_name_inputs = (top_level_name, leaf_level_name)
            st.caption("末层类别填文件夹前缀，例如 ECL01 对应 Enterobacter / ECL。")
            rows = [] if mapping is None else [
                tuple(values[level] for level in mapping.levels)
                for values in mapping.rows.values()
            ]
            edited_table = st.data_editor(
                pd.DataFrame(rows, columns=_TAXONOMY_COLUMNS, dtype="string"),
                num_rows="dynamic",
                hide_index=True,
                width="stretch",
                key=f"{form_key}_taxonomy",
            )
        else:
            leaf_level_name = st.text_input(
                f"类别层名称（留空默认「{fallback_names[0]}」）",
                value=level_defaults[0],
            )
            level_name_inputs = (leaf_level_name,)
        submitted = st.form_submit_button("保存数据集配置", type="primary", icon=":material/save:")

    if submitted:
        try:
            dataset_id = dataset_id.strip()
            if not re.fullmatch(r"[A-Za-z0-9_-]+", dataset_id):
                raise ValueError("数据集 ID 只能包含字母、数字、下划线或短横线")
            bands = _parse_bad_bands(bad_bands_text)
            taxonomy = "" if len(current_levels) == 2 else None
            taxonomy_mapping = None
            if level_count == 2:
                taxonomy = taxonomy_path.relative_to(spec.dataset_dir).as_posix()
                taxonomy_mapping = _parse_taxonomy_table(edited_table, mapping)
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
                taxonomy=taxonomy,
                taxonomy_mapping=taxonomy_mapping,
                level_names=resolved_level_names,
                cosmic_removal=build_folder_cosmic_payload(spec.cosmic_removal),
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
        message = f"已保存数据集配置和分类表（{taxonomy}）" if level_count == 2 else "已保存数据集配置"
        set_flash("dataset_config", message)
        invalidate_ui_cache(*INVALIDATE_ALL)
        st.rerun()
