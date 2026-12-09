"""生成符合 IEEE Transactions / Bioinformatics / Medical Image Analysis 期刊规范的
1D CNN Encoder 二维矢量学术结构图（12.6 × 5.35 in，兼顾 16:9 PPT 中部区域与 SCI 双栏排版）。

视觉与工程原则：
- 贴近 Adobe Illustrator / Visio 手绘二维矢量插图风格：极小圆角（0.15–0.20）、统一两级线宽、
  严格水平/垂直对齐基线与灰度友好配色；
- 以北大红（#8B0012）为语义主色，配合中性灰蓝与暖沙金，仅用于功能分区而非装饰；
- 全图统一 Times New Roman + STIX 数学字体，SVG 保留可编辑文本，PDF 嵌入 TrueType 字体；
- (a) 上方横向主干，(b) 下方左 ResNeXt-SE Block，(c) 下方右 1D SE Block，宽幅按内容量分配，
  (b)(c) 底部预留公式区。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

matplotlib.use("Agg")

import numpy as np
from scipy.signal import savgol_filter

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[3]
sys.path.insert(0, str(REPO_ROOT))

from ramanv2.common.file_ops import publish_files
from ramanv2.common.paths import build_natural_key
from ramanv2.core.config import resolve_build_config
from ramanv2.data.arc_data import read_arc_data
from ramanv2.spectra.preprocess import fit_baseline_spectrum


# 期刊级克制色板（高对比度、灰度打印友好、北大红语义锚定）
PALETTE = {
    "bg": "#FFFFFF",
    "panel_edge": "#B8B8B8",
    "group_bg": "#FAF7F7",
    "group_edge": "#B99196",
    "text": "#1A1A1A",
    "text_muted": "#4A4A4A",
    "line": "#1F1F1F",
    # 语义主色：北大红（关键特征/分组卷积/投影/模块引出）
    "pku": "#8B0012",
    "pku_edge": "#8B1E2B",
    "pku_fill": "#F8ECEE",
    # 语义辅色 1：中性灰蓝（基础卷积/全连接/特征图）
    "slate_edge": "#4A6075",
    "slate_fill": "#EDF2F7",
    "slate_sheet": "#E2EAF2",
    # 语义辅色 2：暖沙金（池化/SE 注意力）
    "gold_deep": "#7D521E",
    "gold_edge": "#A37236",
    "gold_fill": "#FBF3E6",
    # 中性灰（激活函数/拼接）
    "neutral_fill": "#F3F3F3",
    "neutral_edge": "#595959",
    "white": "#FFFFFF",
}

FONT_SERIF = ["Times New Roman", "STIXGeneral", "DejaVu Serif", "serif"]


def configure_matplotlib() -> None:
    """配置 Times New Roman + STIX 字体与出版级矢量导出参数。"""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": FONT_SERIF,
            "mathtext.fontset": "stix",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )


def draw_box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    facecolor: str,
    edgecolor: str,
    linewidth: float = 0.85,
    rounding: float = 0.18,
    linestyle: str = "-",
    zorder: float = 2.0,
) -> FancyBboxPatch:
    """绘制 Illustrator / Visio 风格锐利微圆角矩形。"""
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = PALETTE["line"],
    linewidth: float = 0.95,
    mutation_scale: float = 9.0,
    linestyle: str = "-",
    zorder: float = 4.0,
) -> None:
    """绘制统一规格的矢量单向箭头。"""
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=linewidth,
        linestyle=linestyle,
        color=color,
        shrinkA=0.0,
        shrinkB=0.0,
        joinstyle="miter",
        capstyle="butt",
        zorder=zorder,
    )
    ax.add_patch(arrow)


def draw_op_circle(
    ax: Axes,
    cx: float,
    cy: float,
    symbol: str,
    *,
    radius: float = 1.22,
    facecolor: str = PALETTE["white"],
    edgecolor: str = PALETTE["line"],
    fontsize: float = 11.0,
    zorder: float = 5.0,
) -> None:
    """绘制标准圆形算子节点（C / + / ×）。"""
    circle = Circle(
        (cx, cy),
        radius,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=0.95,
        zorder=zorder,
    )
    ax.add_patch(circle)
    ax.text(
        cx,
        cy - 0.04,
        symbol,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=PALETTE["text"],
        zorder=zorder + 0.5,
    )


def draw_feature_bar(
    ax: Axes,
    cx: float,
    y_bottom: float,
    height: float,
    *,
    width: float = 1.32,
    n_cells: int = 5,
    colors: list[str],
    edgecolor: str = "#595959",
    zorder: float = 4.0,
) -> None:
    """绘制竖向分段 1D 特征张量条。"""
    cell_h = height / n_cells
    x0 = cx - width / 2.0
    for idx in range(n_cells):
        ax.add_patch(
            Rectangle(
                (x0, y_bottom + idx * cell_h),
                width,
                cell_h,
                facecolor=colors[idx % len(colors)],
                edgecolor=edgecolor,
                linewidth=0.6,
                zorder=zorder,
            )
        )


def draw_1d_kernel_strip(
    ax: Axes,
    x: float,
    cy: float,
    *,
    width: float = 5.7,
    height: float = 1.32,
    n_cells: int = 15,
    active_count: int = 3,
    active_color: str,
    edge_color: str,
    zorder: float = 4.0,
) -> None:
    """绘制 1D 多尺度卷积核感受野条带（格数严格对应 k=3, 7, 15）。"""
    cell_w = width / n_cells
    y0 = cy - height / 2.0
    start_idx = (n_cells - active_count) // 2
    end_idx = start_idx + active_count
    for idx in range(n_cells):
        is_active = start_idx <= idx < end_idx
        ax.add_patch(
            Rectangle(
                (x + idx * cell_w, y0),
                cell_w,
                height,
                facecolor=active_color if is_active else "#FAFAFA",
                edgecolor=edge_color if is_active else "#D0D0D0",
                linewidth=0.5 if is_active else 0.35,
                zorder=zorder + (0.2 if is_active else 0.0),
            )
        )


def draw_stacked_feature_maps(
    ax: Axes,
    center_x: float,
    center_y: float,
    *,
    sheet_w: float,
    sheet_h: float,
    n_sheets: int,
    dx: float = 0.36,
    dy: float = 0.25,
    facecolor: str,
    edgecolor: str,
    front_facecolor: str | None = None,
    zorder_base: float = 3.0,
) -> tuple[float, float]:
    """绘制等距阶梯堆叠的 1D 特征图组。"""
    total_w = sheet_w + (n_sheets - 1) * dx
    total_h = sheet_h + (n_sheets - 1) * dy
    x_front = center_x - total_w / 2.0
    y_front = center_y - total_h / 2.0

    for idx in range(n_sheets - 1, -1, -1):
        fill = (front_facecolor or facecolor) if idx == 0 else facecolor
        ax.add_patch(
            Rectangle(
                (x_front + idx * dx, y_front + idx * dy),
                sheet_w,
                sheet_h,
                facecolor=fill,
                edgecolor=edgecolor,
                linewidth=0.85 if idx == 0 else 0.6,
                zorder=zorder_base + (n_sheets - idx) * 0.05,
            )
        )
    return x_front, x_front + total_w


def draw_panel_a(ax: Axes, fig: plt.Figure, spectra_image_path: Path) -> None:
    """绘制子图 (a)：1D CNN Encoder 横向主干，所有标题与底部标注严格基线对齐。"""
    draw_box(
        ax,
        1.0,
        22.8,
        124.0,
        29.7,
        facecolor=PALETTE["white"],
        edgecolor=PALETTE["panel_edge"],
        linewidth=0.75,
        rounding=0.18,
        zorder=1.0,
    )
    ax.text(
        2.3,
        50.85,
        "(a) 1D CNN Encoder",
        ha="left",
        va="center",
        fontsize=13.0,
        fontweight="bold",
        color=PALETTE["text"],
        zorder=3.0,
    )

    y_flow = 35.8
    y_subhead = 47.0
    y_dim_label = 29.1
    y_bottom_label = 26.2

    # ---------------- 1. Input Spectra ----------------
    ax.text(
        11.2,
        y_subhead,
        "Input Spectra",
        ha="center",
        va="center",
        fontsize=11.4,
        fontweight="bold",
        color=PALETTE["pku"],
        zorder=3.0,
    )
    spectra_img = mpimg.imread(spectra_image_path)
    img_w = 18.0
    img_h = img_w * (spectra_img.shape[0] / spectra_img.shape[1])
    img_x = 11.3 - img_w / 2.0
    img_y = 36.6 - img_h / 2.0
    y_min, y_max = ax.get_ylim()
    y_span = y_max - y_min
    img_ax = fig.add_axes([img_x / 126.0, (img_y - y_min) / y_span, img_w / 126.0, img_h / y_span], facecolor="#FFFFFF")
    img_ax.imshow(spectra_img, interpolation="lanczos")
    img_ax.axis("off")

    ax.text(
        11.3,
        25.6,
        "$[B, C_{\\mathrm{in}}, L]$",
        ha="center",
        va="center",
        fontsize=10.5,
        color=PALETTE["text_muted"],
        zorder=4.0,
    )

    draw_arrow(ax, (20.5, y_flow), (23.0, y_flow))

    # ---------------- 2. Multi-scale 1D Stem ----------------
    draw_box(
        ax,
        23.0,
        24.6,
        20.2,
        24.0,
        facecolor=PALETTE["white"],
        edgecolor=PALETTE["pku_edge"],
        linewidth=0.8,
        rounding=0.18,
        zorder=2.0,
    )
    ax.text(
        33.1,
        y_subhead,
        "Multi-scale 1D Stem",
        ha="center",
        va="center",
        fontsize=11.2,
        fontweight="bold",
        color=PALETTE["pku"],
        zorder=3.0,
    )
    ax.text(
        33.1,
        44.8,
        "Conv1d + BN + LeakyReLU",
        ha="center",
        va="center",
        fontsize=9.3,
        color=PALETTE["text_muted"],
        zorder=3.0,
    )

    # 三条分支严格围绕 y_flow=35.8 居中排布，上下留白对称；15 格条带精确对应 k=3, 7, 15
    branches = [
        (41.2, "$k_1 = 3$", 3, PALETTE["slate_fill"], PALETTE["slate_edge"], "#748CA3"),
        (35.8, "$k_2 = 7$", 7, PALETTE["gold_fill"], PALETTE["gold_edge"], "#C59457"),
        (30.4, "$k_3 = 15$", 15, PALETTE["pku_fill"], PALETTE["pku_edge"], "#B45560"),
    ]
    merge_x = 38.2
    concat_x = 40.6
    for by, label, active_n, fill_c, edge_c, strip_c in branches:
        draw_box(
            ax,
            23.9,
            by - 1.7,
            6.0,
            3.4,
            facecolor=fill_c,
            edgecolor=edge_c,
            linewidth=0.8,
            rounding=0.16,
            zorder=3.0,
        )
        ax.text(
            26.9,
            by,
            label,
            ha="center",
            va="center",
            fontsize=10.4,
            fontweight="bold",
            color=PALETTE["text"],
            zorder=4.0,
        )
        draw_arrow(ax, (29.9, by), (31.1, by), linewidth=0.85, mutation_scale=7.5)
        draw_1d_kernel_strip(
            ax,
            31.3,
            by,
            width=5.7,
            height=1.36,
            n_cells=15,
            active_count=active_n,
            active_color=strip_c,
            edge_color=edge_c,
            zorder=3.5,
        )
        ax.plot([37.0, merge_x], [by, by], color=PALETTE["line"], linewidth=0.85, zorder=3.5)

    ax.plot([merge_x, merge_x], [30.4, 41.2], color=PALETTE["line"], linewidth=0.85, zorder=3.5)
    draw_arrow(ax, (merge_x, y_flow), (concat_x - 1.25, y_flow), linewidth=0.85, mutation_scale=8.0)
    draw_op_circle(ax, concat_x, y_flow, "C", radius=1.25, facecolor=PALETTE["neutral_fill"], fontsize=10.4)
    ax.text(
        concat_x,
        y_flow - 2.15,
        "Concat",
        ha="center",
        va="top",
        fontsize=9.2,
        color=PALETTE["text_muted"],
        zorder=4.0,
    )
    ax.text(
        33.1,
        y_bottom_label,
        "$64 \\times L$",
        ha="center",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color=PALETTE["text_muted"],
        zorder=4.0,
    )

    # ---------------- 3. 1D ResNeXt-SE Backbone ----------------
    draw_box(
        ax,
        45.6,
        24.6,
        62.4,
        24.0,
        facecolor=PALETTE["group_bg"],
        edgecolor=PALETTE["group_edge"],
        linewidth=0.8,
        linestyle="--",
        rounding=0.18,
        zorder=1.5,
    )
    ax.text(
        76.8,
        y_subhead,
        "1D ResNeXt-SE Backbone",
        ha="center",
        va="center",
        fontsize=11.4,
        fontweight="bold",
        color=PALETTE["pku"],
        zorder=3.0,
    )

    stage_specs = [
        ("Stage 1", "$64 \\times L$", 51.2, 9.4, 3, False),
        ("Stage 2", "$128 \\times L/2$", 68.7, 7.4, 5, True),
        ("Stage 3", "$256 \\times L/4$", 87.0, 5.4, 7, False),
        ("Stage 4", "$512 \\times L/4$", 101.1, 5.4, 9, False),
    ]
    stage_bounds: list[tuple[float, float]] = []
    for title, dim_text, cx, sh, n_sheets, is_zoom in stage_specs:
        ax.text(
            cx,
            43.3,
            title,
            ha="center",
            va="center",
            fontsize=10.8,
            fontweight="bold",
            color=PALETTE["text"],
            zorder=3.5,
        )
        left_x, right_x = draw_stacked_feature_maps(
            ax,
            cx,
            y_flow,
            sheet_w=3.8,
            sheet_h=sh,
            n_sheets=n_sheets,
            facecolor=PALETTE["slate_sheet"],
            front_facecolor=PALETTE["slate_fill"],
            edgecolor=PALETTE["slate_edge"],
        )
        stage_bounds.append((left_x, right_x))

        # 特征图正下方标注通道数 × 序列长度（四个 Stage 统一深蓝灰色）
        ax.text(
            cx,
            y_dim_label,
            dim_text,
            ha="center",
            va="center",
            fontsize=9.8,
            fontweight="bold",
            color=PALETTE["slate_edge"],
            zorder=4.0,
        )

        # 最底行标注 ResNeXt-SE × 2，Stage 2 仅用红色虚线框表示展开位置，文字与其余阶段保持统一克制
        if is_zoom:
            draw_box(
                ax,
                cx - 5.9,
                y_bottom_label - 1.3,
                11.8,
                2.6,
                facecolor=PALETTE["white"],
                edgecolor=PALETTE["pku"],
                linewidth=0.85,
                linestyle="--",
                rounding=0.14,
                zorder=3.0,
            )
            ax.text(
                cx,
                y_bottom_label,
                "ResNeXt-SE × 2",
                ha="center",
                va="center",
                fontsize=9.8,
                color=PALETTE["text"],
                zorder=4.0,
            )
        else:
            ax.text(
                cx,
                y_bottom_label,
                "ResNeXt-SE × 2",
                ha="center",
                va="center",
                fontsize=9.8,
                color=PALETTE["text_muted"],
                zorder=4.0,
            )

    draw_arrow(ax, (concat_x + 1.25, y_flow), (stage_bounds[0][0] - 0.5, y_flow))

    # 两个竖条 AvgPool1d (↓2) 与右侧竖条 Projection 严格等高对齐
    bar_h = 13.4
    pool_w = 3.4
    for idx in (0, 1):
        mid_x = (stage_bounds[idx][1] + stage_bounds[idx + 1][0]) / 2.0
        px = mid_x - pool_w / 2.0
        draw_arrow(ax, (stage_bounds[idx][1] + 0.4, y_flow), (px, y_flow), linewidth=0.9, mutation_scale=8.5)
        draw_box(
            ax,
            px,
            y_flow - bar_h / 2.0,
            pool_w,
            bar_h,
            facecolor=PALETTE["gold_fill"],
            edgecolor=PALETTE["gold_edge"],
            linewidth=0.85,
            rounding=0.16,
            zorder=3.0,
        )
        ax.text(
            mid_x,
            y_flow,
            "AvgPool1d ($\\downarrow\\!2$)",
            ha="center",
            va="center",
            rotation=90,
            fontsize=9.8,
            fontweight="bold",
            color=PALETTE["gold_deep"],
            zorder=4.0,
        )
        draw_arrow(ax, (px + pool_w, y_flow), (stage_bounds[idx + 1][0] - 0.4, y_flow), linewidth=0.9, mutation_scale=8.5)

    draw_arrow(ax, (stage_bounds[2][1] + 0.5, y_flow), (stage_bounds[3][0] - 0.5, y_flow), linewidth=0.95, mutation_scale=8.5)

    # ---------------- 4. 竖条 Projection ----------------
    proj_x = 110.3
    proj_w = 3.7
    draw_arrow(ax, (stage_bounds[3][1] + 0.5, y_flow), (proj_x, y_flow))
    draw_box(
        ax,
        proj_x,
        y_flow - bar_h / 2.0,
        proj_w,
        bar_h,
        facecolor=PALETTE["pku_fill"],
        edgecolor=PALETTE["pku"],
        linewidth=0.9,
        rounding=0.16,
        zorder=3.0,
    )
    ax.text(
        proj_x + proj_w / 2.0,
        y_flow,
        "Projection",
        ha="center",
        va="center",
        rotation=90,
        fontsize=10.8,
        fontweight="bold",
        color=PALETTE["pku"],
        zorder=4.0,
    )

    draw_arrow(ax, (proj_x + proj_w, y_flow), (123.9, y_flow), linewidth=1.0, mutation_scale=9.5)
    ax.text(
        118.95,
        y_flow + 2.45,
        "$[B, L/4, 256]$",
        ha="center",
        va="center",
        fontsize=10.6,
        fontweight="bold",
        color=PALETTE["pku"],
        zorder=4.0,
    )
    ax.text(
        118.95,
        y_flow - 2.45,
        "To Seq. Encoder",
        ha="center",
        va="center",
        fontsize=9.9,
        style="italic",
        color=PALETTE["text_muted"],
        zorder=4.0,
    )


def draw_panel_b(ax: Axes) -> None:
    """绘制子图 (b)：ResNeXt-SE Block（按内容长度配宽，统一线宽与几何对齐）。"""
    draw_box(
        ax,
        1.0,
        3.2,
        73.4,
        17.3,
        facecolor=PALETTE["white"],
        edgecolor=PALETTE["panel_edge"],
        linewidth=0.75,
        rounding=0.18,
        zorder=1.0,
    )
    ax.text(
        2.3,
        18.9,
        "(b) ResNeXt-SE Block",
        ha="left",
        va="center",
        fontsize=12.6,
        fontweight="bold",
        color=PALETTE["text"],
        zorder=3.0,
    )

    y_main = 11.6
    y_skip = 16.4
    box_h = 4.8
    neutral_shades = ["#EAEAEA", "#D6D6D6", "#EAEAEA", "#D6D6D6", "#EAEAEA", "#D6D6D6", "#EAEAEA"]
    pku_shades = ["#F6DCE0", "#E7B7BF", "#F6DCE0", "#E7B7BF", "#F6DCE0", "#E7B7BF", "#F6DCE0"]

    # 输入特征条（加长至 7 格，高度 7.0）
    draw_feature_bar(ax, 3.6, 8.1, 7.0, width=1.32, n_cells=7, colors=neutral_shades, edgecolor="#595959")
    ax.text(3.6, 16.25, "$x$", ha="center", va="center", fontsize=11.4, color=PALETTE["text"])

    split_x = 5.7
    ax.plot([4.26, split_x], [y_main, y_main], color=PALETTE["line"], linewidth=0.95, zorder=4.0)
    draw_arrow(ax, (split_x, y_main), (7.4, y_main), linewidth=0.95, mutation_scale=8.5)

    blocks = [
        (7.4, 10.2, "Conv1d ($k=1$)", None, PALETTE["slate_fill"], PALETTE["slate_edge"]),
        (19.3, 14.3, "GroupConv1d ($k=3$)", "Cardinality $G = 4$", PALETTE["pku_fill"], PALETTE["pku_edge"]),
        (35.3, 10.2, "Conv1d ($k=1$)", None, PALETTE["slate_fill"], PALETTE["slate_edge"]),
        (47.2, 7.2, "SE Block", None, PALETTE["gold_fill"], PALETTE["gold_edge"]),
    ]

    for idx, (bx, bw, l1, l2, fill_c, edge_c) in enumerate(blocks):
        is_se = idx == 3
        draw_box(
            ax,
            bx,
            y_main - box_h / 2.0,
            bw,
            box_h,
            facecolor=fill_c,
            edgecolor=edge_c,
            linewidth=0.95 if is_se else 0.85,
            linestyle="--" if is_se else "-",
            rounding=0.16,
            zorder=3.0,
        )
        if l2 is not None:
            ax.text(bx + bw / 2.0, y_main + 0.95, l1, ha="center", va="center", fontsize=10.1, fontweight="bold", color=PALETTE["text"], zorder=4.0)
            ax.text(bx + bw / 2.0, y_main - 1.0, l2, ha="center", va="center", fontsize=9.3, style="italic", color=PALETTE["text_muted"], zorder=4.0)
        else:
            ax.text(
                bx + bw / 2.0,
                y_main,
                l1,
                ha="center",
                va="center",
                fontsize=10.2,
                fontweight="bold",
                color=PALETTE["gold_deep"] if is_se else PALETTE["text"],
                zorder=4.0,
            )

        if idx < len(blocks) - 1:
            draw_arrow(ax, (bx + bw, y_main), (blocks[idx + 1][0], y_main), linewidth=0.9, mutation_scale=8.5)

    add_x = 57.6
    draw_arrow(ax, (54.4, y_main), (add_x - 1.25, y_main), linewidth=0.9, mutation_scale=8.5)
    draw_op_circle(ax, add_x, y_main, "+", radius=1.25, fontsize=12.2)

    # 纯净残差路径
    ax.plot([split_x, split_x, add_x], [y_main, y_skip, y_skip], color=PALETTE["line"], linewidth=0.95, zorder=3.5)
    draw_arrow(ax, (add_x, y_skip), (add_x, y_main + 1.25), linewidth=0.95, mutation_scale=8.5)

    draw_arrow(ax, (add_x + 1.25, y_main), (60.4, y_main), linewidth=0.9, mutation_scale=8.5)
    draw_box(
        ax,
        60.4,
        y_main - box_h / 2.0,
        8.0,
        box_h,
        facecolor=PALETTE["neutral_fill"],
        edgecolor=PALETTE["neutral_edge"],
        linewidth=0.85,
        rounding=0.16,
        zorder=3.0,
    )
    ax.text(64.4, y_main, "LeakyReLU", ha="center", va="center", fontsize=10.1, fontweight="bold", color=PALETTE["text"], zorder=4.0)

    draw_arrow(ax, (68.4, y_main), (70.2, y_main), linewidth=0.9, mutation_scale=8.5)
    draw_feature_bar(ax, 71.8, 8.1, 7.0, width=1.32, n_cells=7, colors=pku_shades, edgecolor=PALETTE["pku_edge"])
    ax.text(71.8, 16.25, "$x_{\\mathrm{out}}$", ha="center", va="center", fontsize=11.4, color=PALETTE["text"])


def draw_panel_c(ax: Axes) -> None:
    """绘制子图 (c)：1D SE Block（与子图 (b) 外框、基线与模块高度严格对齐）。"""
    draw_box(
        ax,
        76.6,
        3.2,
        48.4,
        17.3,
        facecolor=PALETTE["white"],
        edgecolor=PALETTE["panel_edge"],
        linewidth=0.75,
        rounding=0.18,
        zorder=1.0,
    )
    ax.text(
        77.9,
        18.9,
        "(c) 1D SE Block",
        ha="left",
        va="center",
        fontsize=12.6,
        fontweight="bold",
        color=PALETTE["text"],
        zorder=3.0,
    )

    y_main = 11.6
    y_skip = 16.4
    box_h = 4.8
    neutral_shades = ["#EAEAEA", "#D6D6D6", "#EAEAEA", "#D6D6D6", "#EAEAEA", "#D6D6D6", "#EAEAEA"]
    gold_shades = ["#FBE8CC", "#EFC995", "#FBE8CC", "#EFC995", "#FBE8CC", "#EFC995", "#FBE8CC"]

    draw_feature_bar(ax, 78.9, 8.1, 7.0, width=1.32, n_cells=7, colors=neutral_shades, edgecolor="#595959")
    ax.text(78.9, 16.25, "$x$", ha="center", va="center", fontsize=11.4, color=PALETTE["text"])

    split_x = 80.7
    ax.plot([79.56, split_x], [y_main, y_main], color=PALETTE["line"], linewidth=0.95, zorder=4.0)
    draw_arrow(ax, (split_x, y_main), (82.0, y_main), linewidth=0.95, mutation_scale=8.5)

    se_blocks = [
        (82.0, 8.2, "Global\nAvgPool1d", None, PALETTE["gold_fill"], PALETTE["gold_edge"]),
        (91.5, 7.7, "FC down", "($C\\!\\rightarrow\\!C/r$)", PALETTE["slate_fill"], PALETTE["slate_edge"]),
        (100.5, 7.7, "FC up", "($C/r\\!\\rightarrow\\!C$)", PALETTE["slate_fill"], PALETTE["slate_edge"]),
        (109.5, 6.2, "Sigmoid", None, PALETTE["neutral_fill"], PALETTE["neutral_edge"]),
    ]

    for idx, (bx, bw, l1, l2, fill_c, edge_c) in enumerate(se_blocks):
        draw_box(
            ax,
            bx,
            y_main - box_h / 2.0,
            bw,
            box_h,
            facecolor=fill_c,
            edgecolor=edge_c,
            linewidth=0.85,
            rounding=0.16,
            zorder=3.0,
        )
        if l2 is None:
            ax.text(
                bx + bw / 2.0,
                y_main,
                l1,
                ha="center",
                va="center",
                fontsize=9.9,
                fontweight="bold",
                color=PALETTE["gold_deep"] if idx == 0 else PALETTE["text"],
                linespacing=1.12,
                zorder=4.0,
            )
        else:
            ax.text(bx + bw / 2.0, y_main + 0.95, l1, ha="center", va="center", fontsize=9.9, fontweight="bold", color=PALETTE["text"], zorder=4.0)
            ax.text(bx + bw / 2.0, y_main - 1.0, l2, ha="center", va="center", fontsize=9.2, color=PALETTE["text_muted"], zorder=4.0)

        if idx < len(se_blocks) - 1:
            draw_arrow(ax, (bx + bw, y_main), (se_blocks[idx + 1][0], y_main), linewidth=0.9, mutation_scale=8.0)

    mul_x = 118.6
    draw_arrow(ax, (115.7, y_main), (mul_x - 1.25, y_main), linewidth=0.9, mutation_scale=8.5)
    draw_op_circle(ax, mul_x, y_main, "×", radius=1.25, fontsize=12.2)

    ax.plot([split_x, split_x, mul_x], [y_main, y_skip, y_skip], color=PALETTE["line"], linewidth=0.95, zorder=3.5)
    draw_arrow(ax, (mul_x, y_skip), (mul_x, y_main + 1.25), linewidth=0.95, mutation_scale=8.5)
    ax.text(
        99.65,
        y_skip + 1.0,
        "Channel-wise Scaling",
        ha="center",
        va="center",
        fontsize=9.6,
        color=PALETTE["text_muted"],
        zorder=4.0,
    )

    draw_arrow(ax, (mul_x + 1.25, y_main), (121.3, y_main), linewidth=0.9, mutation_scale=8.5)
    draw_feature_bar(ax, 122.7, 8.1, 7.0, width=1.32, n_cells=7, colors=gold_shades, edgecolor=PALETTE["gold_edge"])
    ax.text(122.7, 16.25, "$\\tilde{x}$", ha="center", va="center", fontsize=11.4, color=PALETTE["text"])


def draw_zoom_callouts(ax: Axes) -> None:
    """绘制正交虚线模块引出线，下方保持净空便于放置公式。"""
    # (a) Stage 2 -> (b) 顶边中心
    src_x, src_y = 68.7, 24.95
    dst_x, dst_y = 37.7, 20.5
    mid_y = 21.75
    ax.plot(
        [src_x, src_x, dst_x, dst_x],
        [src_y, mid_y, mid_y, dst_y + 0.7],
        color=PALETTE["pku"],
        linewidth=0.9,
        linestyle=(0, (3.5, 2.5)),
        zorder=4.5,
    )
    draw_arrow(
        ax,
        (dst_x, dst_y + 0.95),
        (dst_x, dst_y),
        color=PALETTE["pku"],
        linewidth=0.9,
        mutation_scale=8.5,
        zorder=4.6,
    )

    # (b) SE Block -> (c) 左边（与加长后的 7 格特征条底部留出充足净空）
    se_x, se_y = 50.8, 9.3
    lane_y = 7.1
    c_left_x = 76.6
    ax.plot(
        [se_x, se_x, c_left_x - 0.8],
        [se_y, lane_y, lane_y],
        color=PALETTE["gold_deep"],
        linewidth=0.9,
        linestyle=(0, (3.5, 2.5)),
        zorder=4.5,
    )
    draw_arrow(
        ax,
        (c_left_x - 1.0, lane_y),
        (c_left_x, lane_y),
        color=PALETTE["gold_deep"],
        linewidth=0.9,
        mutation_scale=8.5,
        zorder=4.6,
    )


def build_cnn_encoder_figure(output_dir: Path, spectra_image_path: Path) -> list[Path]:
    """构建并导出 12.6 × 5.10 in 的无冗余图例学术矢量图（SVG / PDF / 600 DPI PNG）。"""
    configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(12.6, 5.10), facecolor=PALETTE["bg"])
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=PALETTE["bg"])
    ax.set_xlim(0.0, 126.0)
    ax.set_ylim(2.4, 53.4)
    ax.axis("off")

    draw_panel_a(ax, fig, spectra_image_path)
    draw_panel_b(ax)
    draw_panel_c(ax)
    draw_zoom_callouts(ax)

    stem = output_dir / "cnn_encoder_academic"
    outputs = [
        stem.with_suffix(".svg"),
        stem.with_suffix(".pdf"),
        stem.with_suffix(".png"),
    ]
    fig.savefig(outputs[0], format="svg", bbox_inches="tight", pad_inches=0.05, facecolor=PALETTE["bg"])
    fig.savefig(outputs[1], format="pdf", bbox_inches="tight", pad_inches=0.05, facecolor=PALETTE["bg"])
    fig.savefig(outputs[2], format="png", dpi=900, bbox_inches="tight", pad_inches=0.05, facecolor=PALETTE["bg"])
    plt.close(fig)
    return outputs


DEFAULT_DATA_DIR = REPO_ROOT / "dataset" / "病原菌" / "init" / "Klebsiella"
FOLDER_PREFIX = "KOX"
DISPLAY_MIN, DISPLAY_MAX = 300.0, 2000.0
CURVE_COLORS = ("#D62728", "#E08214", "#2E9E8F", "#1C60CD")
STACK_STEP = 1.35
EXTRA_GAP = 0.7
CURVE_WIDTH = 1.6
SMOOTH_WINDOW = 11
ARROW_WIDTH = 2.6
ARROW_SCALE = 30
LABEL_SIZE = 21
LABEL_FONT = "Times New Roman"
ELLIPSIS_SIZE = 30

FIGURE_SIZE = (7.8, 8.6)
FIGURE_DPI = 220


def _load_stacked_curves(data_dir: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """每个 KOX 批次取第一条谱，返回文件名、波数与去基线后的强度。"""
    config = resolve_build_config(None)
    curves = []
    for folder in sorted(data_dir.glob(f"{FOLDER_PREFIX}*")):
        if not folder.is_dir():
            continue
        files = sorted(
            (path for path in folder.glob("*.arc_data") if path.is_file()),
            key=lambda path: build_natural_key(path.name),
        )
        if not files:
            continue
        wavenumbers, raw = read_arc_data(files[0])
        fitted, corrected, _ = fit_baseline_spectrum(
            wavenumbers,
            raw,
            baseline_fit_min=config.baseline_fit_min,
            baseline_fit_max=config.baseline_fit_max,
            bad_bands=(),
            baseline_lam=config.baseline_lam,
            baseline_asls_p=config.baseline_asls_p,
            baseline_max_iter=config.baseline_max_iter,
            baseline_method=config.baseline_method,
        )
        mask = (fitted >= DISPLAY_MIN) & (fitted <= DISPLAY_MAX)
        values = corrected[mask].astype(np.float64)
        values = savgol_filter(values, SMOOTH_WINDOW, 3, mode="interp")
        span = float(np.percentile(values, 95) - np.percentile(values, 5))
        curves.append((files[0].stem, fitted[mask], values / max(span, 1e-9)))
        if len(curves) == len(CURVE_COLORS):
            break
    if len(curves) < len(CURVE_COLORS):
        raise FileNotFoundError(f"{data_dir} 下可用于堆叠的 {FOLDER_PREFIX} 批次不足四条")
    return curves


@plt.rc_context()
def build_stacked_spectrum_figure(data_dir: Path, out_dir: Path) -> Path:
    """四条同属光谱按固定步长堆叠，配粗箭头坐标轴与粗体标签。"""
    plt.rcParams["font.family"] = LABEL_FONT
    plt.rcParams["mathtext.fontset"] = "stix"
    curves = _load_stacked_curves(data_dir)
    figure, panel = plt.subplots(figsize=FIGURE_SIZE)
    figure.patch.set_facecolor("white")
    panel.set_facecolor("white")
    plotted = []
    offsets = []
    for index, (_name, wavenumbers, values) in enumerate(curves):
        offset = (len(curves) - index - 1) * STACK_STEP
        if index <= len(curves) - 2:
            offset += EXTRA_GAP
        offsets.append(offset)
        stacked = values + offset
        plotted.append(stacked)
        panel.plot(
            wavenumbers,
            stacked,
            color=CURVE_COLORS[index],
            linewidth=CURVE_WIDTH,
            solid_capstyle="round",
        )
    panel.set_xlim(DISPLAY_MIN, DISPLAY_MAX)
    panel.set_ylim(min(np.min(item) for item in plotted) - 0.3, float(np.max(plotted[0])) + 0.02)
    gap_index = len(curves) - 2
    gap_x = (DISPLAY_MIN + DISPLAY_MAX) / 2.0
    gap_column = int(np.argmin(np.abs(curves[gap_index][1] - gap_x)))
    ellipsis_y = (
        float(plotted[gap_index][gap_column]) + float(plotted[gap_index + 1][gap_column])
    ) / 2.0
    panel.text(
        gap_x,
        ellipsis_y,
        r"$\vdots$",
        ha="center",
        va="center",
        fontsize=ELLIPSIS_SIZE,
        fontweight="bold",
        color="black",
    )
    panel.axis("off")
    panel.annotate(
        "",
        xy=(1.04, -0.045),
        xytext=(-0.06, -0.045),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", color="black", linewidth=ARROW_WIDTH, mutation_scale=ARROW_SCALE),
    )
    panel.annotate(
        "",
        xy=(-0.06, 1.0),
        xytext=(-0.06, -0.045),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", color="black", linewidth=ARROW_WIDTH, mutation_scale=ARROW_SCALE),
    )
    panel.text(
        -0.135,
        0.5,
        "Intensity",
        rotation=90,
        transform=panel.transAxes,
        ha="center",
        va="center",
        fontsize=LABEL_SIZE,
        fontweight="bold",
    )
    panel.text(
        0.5,
        -0.115,
        "Raman Shift (cm$^{-1}$)",
        transform=panel.transAxes,
        ha="center",
        va="center",
        fontsize=LABEL_SIZE,
        fontweight="bold",
    )
    figure.subplots_adjust(left=0.17, right=0.97, top=0.97, bottom=0.12)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / "stacked_spectra.png"
    figure.savefig(output_path, dpi=FIGURE_DPI, facecolor="white")
    plt.close(figure)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="生成堆叠光谱和 CNN Encoder 结构图")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="包含同属批次文件夹的目录")
    parser.add_argument("--out-dir", type=Path, default=SCRIPT_DIR, help="输出目录")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out_dir) as directory:
        staged_dir = Path(directory)
        stacked_path = build_stacked_spectrum_figure(args.data_dir, staged_dir)
        outputs = [stacked_path, *build_cnn_encoder_figure(staged_dir, stacked_path)]
        files = {args.out_dir / path.name: path for path in outputs}
        publish_files(files)
    for path in files:
        print(path)


if __name__ == "__main__":
    main()
