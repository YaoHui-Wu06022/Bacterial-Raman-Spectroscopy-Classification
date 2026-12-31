"""工作台各页共享的展示组件。"""

from html import escape

import streamlit as st


def render_stats(*cards: tuple[str, str, object, str], progress: tuple[int, int] | None = None) -> None:
    """按标题、图标、数值、单位展示指标。审核页在末卡追加日期进度。"""
    items = []
    for title, icon, value, unit in cards:
        items.append(
            f'<div><div>{escape(title)}<i aria-hidden="true">{escape(icon)}</i></div>'
            f'<strong>{escape(str(value))}</strong> <small>{escape(unit)}</small></div>'
        )
    if progress is not None:
        done, total = progress
        items.append(
            '<div><div>日期进度<i aria-hidden="true">pie_chart</i></div>'
            f'<strong>{done}</strong> <small>/ {total}</small>'
            f'<progress aria-label="日期进度" value="{done}" max="{max(1, total)}"></progress></div>'
        )
    style = "workbench-stats review-stats" if progress is not None else "workbench-stats"
    st.html(f'<div class="{style}">{"".join(items)}</div>')
