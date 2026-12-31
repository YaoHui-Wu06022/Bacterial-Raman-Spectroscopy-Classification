"""光谱选择组件，负责点击选择事件回传。"""

from __future__ import annotations

import base64
from collections.abc import Callable
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from ramanv2.data.arc_data import read_arc_data


PAGE_SIZE = 6


_COMPONENT = components.declare_component(
    "spectrum_selection_grid",
    path=str(Path(__file__).with_name("spectrum_selection_grid")),
)


def render_spectrum_grid(
    cards: list[dict[str, object]],
    selected_paths: set[str],
    key: str,
    on_change: Callable[[], None] | None = None,
) -> dict[str, object] | None:
    """渲染光谱网格并返回最近一次点击事件。"""
    event = st.session_state.get(key)
    return _COMPONENT(
        cards=cards,
        selected_paths=sorted(selected_paths),
        selection_event_id=event.get("event_id") if isinstance(event, dict) else None,
        key=key,
        on_change=on_change,
        default={"event": "none", "event_id": "initial"},
    )


def resolve_page_bounds(total: int, index: int) -> tuple[int, int]:
    """返回总页数与钳制后的页码。"""
    page_count = max((total + PAGE_SIZE - 1) // PAGE_SIZE, 1)
    return page_count, min(max(index, 0), page_count - 1)


def render_page_controls(page_index: int, page_count: int, *, key_prefix: str, page_key: str) -> None:
    """渲染统一的上一页/下一页/页码控件。"""
    with st.container(key=f"{key_prefix}_pager", horizontal=True, vertical_alignment="center", width="content"):
        st.button(":material/chevron_left:", help="上一页", disabled=page_index == 0,
                  key=f"{key_prefix}_previous", on_click=st.session_state.__setitem__, args=(page_key, page_index - 1))
        st.caption(f"{page_index + 1} / {page_count}", width="content")
        st.button(":material/chevron_right:", help="下一页", disabled=page_index >= page_count - 1,
                  key=f"{key_prefix}_next", on_click=st.session_state.__setitem__, args=(page_key, page_index + 1))


@st.cache_data(show_spinner=False, max_entries=256)
def _build_spectrum_plot(path_string: str, version: str) -> dict[str, object]:
    """发送全部测量点，由浏览器绘图，保留清洗需要观察的窄尖峰。"""
    wavenumbers, intensities = read_arc_data(Path(path_string))
    valid = np.isfinite(wavenumbers) & np.isfinite(intensities)
    if not valid.any():
        raise ValueError("文件没有可读取的两列光谱数据")
    points = np.empty((wavenumbers.size, 2), dtype="<f4")
    points[:, 0], points[:, 1] = wavenumbers, intensities
    if valid.all():
        x, y = points.T
    else:
        points[~valid] = np.nan
        x, y = points[valid].T
    steps = np.abs(np.diff(x))
    steps = steps[steps > 0]
    # 实际缺测的宽间隔断开，已测到的坏段仍保留供人工审谱。
    gap = float(5.0 * np.median(steps)) if steps.size >= 3 else None
    return {
        "points": base64.b64encode(points).decode("ascii"),
        "extent": [float(x.min()), float(x.max()), float(y.min()), float(y.max())],
        "gap": gap,
        "plot_version": version,
    }


def build_spectrum_card(
    read_path: Path,
    relative_path: str,
    label: str,
    status_text: str | None = None,
) -> dict[str, object]:
    """生成选择网格卡片；读取失败时保留错误占位，不中断整页渲染。"""
    card: dict[str, object] = {"relative_path": relative_path, "label": label}
    if status_text is not None:
        card["status_text"] = status_text
    try:
        stat = read_path.stat()
        version = f"{stat.st_mtime_ns}:{stat.st_size}"
        card.update(_build_spectrum_plot(str(read_path), version))
    except (OSError, ValueError) as error:
        card["error"] = f"读取失败：{error}"
    return card
