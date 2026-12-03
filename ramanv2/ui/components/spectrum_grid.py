"""3×3 光谱选择组件，负责点击选择事件回传。"""

from __future__ import annotations

import base64
from collections.abc import Callable
from io import BytesIO
from pathlib import Path

import matplotlib
import streamlit as st
import streamlit.components.v1 as components

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from ramanv2.common.plotting import configure_matplotlib_fonts
from ramanv2.data.arc_data import read_arc_data


configure_matplotlib_fonts()


PAGE_SIZE = 9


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
    return _COMPONENT(
        cards=cards,
        selected_paths=sorted(selected_paths),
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
    previous, following, page = st.columns(3)
    previous.button(
        "上一页", disabled=page_index == 0, key=f"{key_prefix}_previous", width="stretch",
        on_click=_store_session_page, args=(page_key, page_index - 1),
    )
    following.button(
        "下一页", disabled=page_index >= page_count - 1, key=f"{key_prefix}_next", width="stretch",
        on_click=_store_session_page, args=(page_key, page_index + 1),
    )
    page.metric("当前页", f"{page_index + 1} / {page_count}")


def _store_session_page(key: str, index: int) -> None:
    """在局部重跑前保存会话页码。"""
    st.session_state[key] = index


@st.cache_data(show_spinner=False)
def _build_spectrum_image(path_string: str, modified_ns: int) -> str:
    del modified_ns
    wavenumbers, intensities = read_arc_data(Path(path_string))
    if not wavenumbers.size or not intensities.size:
        raise ValueError("文件没有可读取的两列光谱数据")
    figure, axis = plt.subplots(figsize=(5.1, 1.8), dpi=120)
    try:
        axis.plot(wavenumbers, intensities, color="#2563eb", linewidth=0.9)
        axis.set_xlabel("Wavenumber (cm$^{-1}$)", fontsize=7)
        axis.set_ylabel("Intensity", fontsize=7)
        axis.tick_params(axis="both", labelsize=6)
        axis.grid(alpha=0.18, linewidth=0.4)
        figure.tight_layout(pad=0.5)
        output = BytesIO()
        figure.savefig(output, format="png")
    finally:
        plt.close(figure)
    return f"data:image/png;base64,{base64.b64encode(output.getvalue()).decode('ascii')}"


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
        card["image_data"] = _build_spectrum_image(str(read_path), read_path.stat().st_mtime_ns)
    except (OSError, ValueError) as error:
        card["error"] = f"读取失败：{error}"
    return card
