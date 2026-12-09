"""生成与 cnn_encoder_academic 严格同风格、同尺寸（12.6 × 5.10 in）的
Transformer 序列编码器与双塔架构学术矢量图（IEEE / Bioinformatics / MIA 风格）。

结构设计（方案 A：无教科书 Q/K/V 展开，突出 Pre-LN Transformer 规格、注意力池化与双塔概率融合）：
- (a) Transformer Sequence Encoder & Classification Head：
  [B, L/4, 256] -> Positional Encoding（嵌入 positional_encoding_slide.png）
  -> Transformer Encoder (×2, Pre-LN：LN -> Multi-Head Self-Attention (8 Heads) -> + -> LN -> FFN (256->1024->256, GELU) -> +)
  -> Attention Pooling（MLP + Softmax -> 谱段权重分布 -> Weighted Sum -> [B, 256]）
  -> Classification Head（纵向 Dropout ↓ Linear (256->K) ↓ Softmax -> Class Probabilities）
- (b) Dual-View Architecture & Probability Fusion：
  三通道 [SNV, Smooth, D1] 拆分为 Intensity View [SNV, Smooth] 与 Derivative View [SNV, D1]，
  两座独立参数同构塔（1D CNN Encoder -> Transformer + Attn. Pool (2 Layers · 8 Heads) -> Classifier (Dropout · Linear · Softmax)），
  横跨双塔标明 Independent Parameters (No Weight Sharing)，
  最终经数值稳定的对数空间等权概率平均 log(0.5 p_int + 0.5 p_D1) = logaddexp(log p_int, log p_D1) - log 2 得到预测。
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
import torch

matplotlib.use("Agg")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[3]
sys.path.insert(0, str(REPO_ROOT))

from ramanv2.common.file_ops import publish_files
from ramanv2.core.config import InputConfig, ModelConfig
from ramanv2.core.input_spec import InputSpec, build_input_spec
from ramanv2.modeling.classifier import RamanClassifier1D
from ramanv2.modeling.layers import PositionalEncoding1D
from ramanv2.modeling.model_spec import build_model_spec

# 与 cnn_encoder_figure.py 完全一致的北大红期刊级色板
PALETTE = {
    "bg": "#FFFFFF",
    "panel_edge": "#B8B8B8",
    "group_bg": "#FAF7F7",
    "group_edge": "#B99196",
    "text": "#1A1A1A",
    "text_muted": "#4A4A4A",
    "line": "#1F1F1F",
    # 语义主色：北大红
    "pku": "#8B0012",
    "pku_edge": "#8B1E2B",
    "pku_fill": "#F8ECEE",
    # 语义辅色 1：中性灰蓝
    "slate_edge": "#4A6075",
    "slate_fill": "#EDF2F7",
    # 语义辅色 2：暖沙金（注意力 / 池化 / 融合）
    "gold_deep": "#7D521E",
    "gold_edge": "#A37236",
    "gold_fill": "#FBF3E6",
    # 中性灰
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
    linewidth: float = 0.92,
    mutation_scale: float = 8.5,
    linestyle: str = "-",
    arrowstyle: str = "-|>",
    zorder: float = 4.0,
) -> None:
    """绘制统一规格的矢量箭头。"""
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle=arrowstyle,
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
    radius: float = 0.92,
    facecolor: str = PALETTE["white"],
    edgecolor: str = PALETTE["line"],
    fontsize: float = 9.8,
    zorder: float = 5.0,
) -> None:
    """绘制标准圆形算子节点。"""
    circle = Circle(
        (cx, cy),
        radius,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=0.88,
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


def draw_panel_a(ax: Axes, fig: plt.Figure, pe_image_path: Path) -> None:
    """绘制子图 (a)：Transformer 序列编码器、注意力池化与分类头。"""
    draw_box(
        ax,
        1.0,
        26.8,
        124.0,
        25.7,
        facecolor=PALETTE["white"],
        edgecolor=PALETTE["panel_edge"],
        linewidth=0.75,
        rounding=0.18,
        zorder=1.0,
    )
    ax.text(
        2.3,
        50.85,
        "(a) Transformer Sequence Encoder & Classification Head",
        ha="left",
        va="center",
        fontsize=12.8,
        fontweight="bold",
        color=PALETTE["text"],
        zorder=3.0,
    )

    y_flow = 37.8
    y_subhead = 47.6
    y_dim = 29.6
    card_y, card_h = 28.1, 21.1

    # ---------------- 1. 承接前一页 CNN Encoder 输出 ----------------
    draw_arrow(ax, (2.0, y_flow), (10.6, y_flow), linewidth=0.98, mutation_scale=9.0)
    ax.text(
        6.15,
        y_flow + 2.4,
        "$[B, L/4, 256]$",
        ha="center",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color=PALETTE["pku"],
        zorder=4.0,
    )
    ax.text(
        6.15,
        y_flow - 2.4,
        "From CNN Encoder",
        ha="center",
        va="center",
        fontsize=8.9,
        style="italic",
        color=PALETTE["text_muted"],
        zorder=4.0,
    )

    # ---------------- 2. Positional Encoding ----------------
    pe_x, pe_w = 10.6, 16.4
    draw_box(
        ax,
        pe_x,
        card_y,
        pe_w,
        card_h,
        facecolor=PALETTE["white"],
        edgecolor=PALETTE["slate_edge"],
        linewidth=0.8,
        rounding=0.18,
        zorder=2.0,
    )
    ax.text(
        pe_x + pe_w / 2.0,
        y_subhead,
        "Positional Encoding",
        ha="center",
        va="center",
        fontsize=10.8,
        fontweight="bold",
        color=PALETTE["pku"],
        zorder=3.0,
    )

    pe_img = mpimg.imread(pe_image_path)
    img_side = 13.2
    img_x = pe_x + (pe_w - img_side) / 2.0 + 0.15
    img_y = 38.6 - img_side / 2.0
    y_min, y_max = ax.get_ylim()
    y_span = y_max - y_min
    pe_ax = fig.add_axes([img_x / 126.0, (img_y - y_min) / y_span, img_side / 126.0, img_side / y_span], facecolor="#FFFFFF")
    pe_ax.imshow(pe_img, interpolation="lanczos")
    pe_ax.axis("off")

    ax.text(
        pe_x + pe_w / 2.0,
        y_dim,
        "Sinusoidal ($x + \\mathrm{PE}$)",
        ha="center",
        va="center",
        fontsize=9.4,
        color=PALETTE["text_muted"],
        zorder=4.0,
    )

    draw_arrow(ax, (pe_x + pe_w, y_flow), (28.8, y_flow))

    # ---------------- 3. Transformer Encoder (×2, 放宽内部箭头间距，消除拥挤感) ----------------
    tr_x, tr_w = 28.8, 40.6
    draw_box(
        ax,
        tr_x,
        card_y,
        tr_w,
        card_h,
        facecolor=PALETTE["group_bg"],
        edgecolor=PALETTE["group_edge"],
        linewidth=0.8,
        linestyle="--",
        rounding=0.18,
        zorder=1.5,
    )
    ax.text(
        tr_x + tr_w / 2.0,
        y_subhead,
        "Transformer Encoder (×2)",
        ha="center",
        va="center",
        fontsize=10.8,
        fontweight="bold",
        color=PALETTE["pku"],
        zorder=3.0,
    )

    draw_box(
        ax,
        tr_x + 0.9,
        32.0,
        tr_w - 1.8,
        13.7,
        facecolor=PALETTE["white"],
        edgecolor="#E0E0E0",
        linewidth=0.55,
        rounding=0.14,
        zorder=2.0,
    )
    ax.text(
        tr_x + 1.8,
        44.7,
        "Pre-LN Encoder Layer",
        ha="left",
        va="center",
        fontsize=8.5,
        style="italic",
        color="#737373",
        zorder=3.0,
    )

    y_tr = y_flow
    y_tr_skip = 43.2
    tr_bh = 6.5

    s1_x = 30.7
    ax.plot([tr_x, s1_x], [y_tr, y_tr], color=PALETTE["line"], linewidth=0.9, zorder=3.5)
    draw_arrow(ax, (s1_x, y_tr), (32.0, y_tr), linewidth=0.85, mutation_scale=7.2)

    # Sub-layer 1: LN -> Multi-Head Self-Attention (8 Heads) -> (+)
    draw_box(ax, 32.0, y_tr - tr_bh / 2.0, 2.8, tr_bh, facecolor=PALETTE["neutral_fill"], edgecolor=PALETTE["neutral_edge"], linewidth=0.8, rounding=0.14, zorder=3.0)
    ax.text(33.4, y_tr, "LN", ha="center", va="center", fontsize=9.1, fontweight="bold", color=PALETTE["text"], zorder=4.0)
    draw_arrow(ax, (34.8, y_tr), (36.1, y_tr), linewidth=0.85, mutation_scale=7.2)

    mhsa_x, mhsa_w = 36.1, 9.4
    draw_box(ax, mhsa_x, y_tr - tr_bh / 2.0, mhsa_w, tr_bh, facecolor=PALETTE["gold_fill"], edgecolor=PALETTE["gold_edge"], linewidth=0.82, rounding=0.14, zorder=3.0)
    ax.text(mhsa_x + mhsa_w / 2.0, y_tr + 0.95, "Multi-Head\nSelf-Attention", ha="center", va="center", fontsize=8.8, fontweight="bold", color=PALETTE["gold_deep"], linespacing=1.1, zorder=4.0)
    ax.text(mhsa_x + mhsa_w / 2.0, y_tr - 1.7, "8 Heads", ha="center", va="center", fontsize=8.4, style="italic", color=PALETTE["text_muted"], zorder=4.0)

    add1_x = 47.85
    draw_arrow(ax, (mhsa_x + mhsa_w, y_tr), (add1_x - 0.95, y_tr), linewidth=0.85, mutation_scale=7.2)
    draw_op_circle(ax, add1_x, y_tr, "+", radius=0.95, fontsize=10.2)
    ax.plot([s1_x, s1_x, add1_x], [y_tr, y_tr_skip, y_tr_skip], color=PALETTE["line"], linewidth=0.85, zorder=3.5)
    draw_arrow(ax, (add1_x, y_tr_skip), (add1_x, y_tr + 0.95), linewidth=0.85, mutation_scale=7.2)

    s2_x = 50.0
    ax.plot([add1_x + 0.95, s2_x], [y_tr, y_tr], color=PALETTE["line"], linewidth=0.88, zorder=3.5)
    draw_arrow(ax, (s2_x, y_tr), (51.3, y_tr), linewidth=0.85, mutation_scale=7.2)

    # Sub-layer 2: LN -> FFN (256 -> 1024 -> 256, GELU) -> (+)
    draw_box(ax, 51.3, y_tr - tr_bh / 2.0, 2.8, tr_bh, facecolor=PALETTE["neutral_fill"], edgecolor=PALETTE["neutral_edge"], linewidth=0.8, rounding=0.14, zorder=3.0)
    ax.text(52.7, y_tr, "LN", ha="center", va="center", fontsize=9.1, fontweight="bold", color=PALETTE["text"], zorder=4.0)
    draw_arrow(ax, (54.1, y_tr), (55.4, y_tr), linewidth=0.85, mutation_scale=7.2)

    ffn_x, ffn_w = 55.4, 9.4
    draw_box(ax, ffn_x, y_tr - tr_bh / 2.0, ffn_w, tr_bh, facecolor=PALETTE["slate_fill"], edgecolor=PALETTE["slate_edge"], linewidth=0.82, rounding=0.14, zorder=3.0)
    ax.text(ffn_x + ffn_w / 2.0, y_tr + 1.9, "FFN", ha="center", va="center", fontsize=9.2, fontweight="bold", color=PALETTE["text"], zorder=4.0)
    ax.text(ffn_x + ffn_w / 2.0, y_tr - 0.05, "$256\\!\\rightarrow\\!1024\\!\\rightarrow\\!256$", ha="center", va="center", fontsize=7.8, color=PALETTE["text"], zorder=4.0)
    ax.text(ffn_x + ffn_w / 2.0, y_tr - 1.95, "GELU", ha="center", va="center", fontsize=8.4, style="italic", color=PALETTE["text_muted"], zorder=4.0)

    add2_x = 67.15
    draw_arrow(ax, (ffn_x + ffn_w, y_tr), (add2_x - 0.95, y_tr), linewidth=0.85, mutation_scale=7.2)
    draw_op_circle(ax, add2_x, y_tr, "+", radius=0.95, fontsize=10.2)
    ax.plot([s2_x, s2_x, add2_x], [y_tr, y_tr_skip, y_tr_skip], color=PALETTE["line"], linewidth=0.85, zorder=3.5)
    draw_arrow(ax, (add2_x, y_tr_skip), (add2_x, y_tr + 0.95), linewidth=0.85, mutation_scale=7.2)

    ax.plot([add2_x + 0.95, tr_x + tr_w], [y_tr, y_tr], color=PALETTE["line"], linewidth=0.9, zorder=3.5)

    ax.text(
        tr_x + tr_w / 2.0,
        y_dim,
        "$[B, L/4, 256]$",
        ha="center",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=PALETTE["slate_edge"],
        zorder=4.0,
    )

    draw_arrow(ax, (tr_x + tr_w, y_flow), (71.2, y_flow))

    # ---------------- 4. Attention Pooling ----------------
    ap_x, ap_w = 71.2, 24.6
    draw_box(
        ax,
        ap_x,
        card_y,
        ap_w,
        card_h,
        facecolor=PALETTE["white"],
        edgecolor=PALETTE["gold_edge"],
        linewidth=0.8,
        rounding=0.18,
        zorder=2.0,
    )
    ax.text(
        ap_x + ap_w / 2.0,
        y_subhead,
        "Attention Pooling",
        ha="center",
        va="center",
        fontsize=10.8,
        fontweight="bold",
        color=PALETTE["pku"],
        zorder=3.0,
    )

    ap_split = 72.3
    ax.plot([ap_x, ap_split], [y_flow, y_flow], color=PALETTE["line"], linewidth=0.9, zorder=3.5)

    # 上分支：MLP + Softmax -> 注意力权重分布
    y_ap_top = 42.5
    ax.plot([ap_split, ap_split], [y_flow, y_ap_top], color=PALETTE["line"], linewidth=0.9, zorder=3.5)
    draw_arrow(ax, (ap_split, y_ap_top), (73.4, y_ap_top), linewidth=0.82, mutation_scale=7.2)

    draw_box(
        ax,
        73.4,
        y_ap_top - 2.0,
        10.0,
        4.0,
        facecolor=PALETTE["gold_fill"],
        edgecolor=PALETTE["gold_edge"],
        linewidth=0.8,
        rounding=0.14,
        zorder=3.0,
    )
    ax.text(78.4, y_ap_top + 0.75, "MLP + Softmax", ha="center", va="center", fontsize=8.8, fontweight="bold", color=PALETTE["gold_deep"], zorder=4.0)
    ax.text(78.4, y_ap_top - 0.9, "$256\\!\\rightarrow\\!128\\!\\rightarrow\\!1$", ha="center", va="center", fontsize=8.2, color=PALETTE["text_muted"], zorder=4.0)

    draw_arrow(ax, (83.4, y_ap_top), (84.8, y_ap_top), linewidth=0.82, mutation_scale=7.2)

    bar_x0, bar_y0 = 85.1, 40.5
    bar_w_total = 9.0
    ax.plot([bar_x0, bar_x0 + bar_w_total], [bar_y0, bar_y0], color=PALETTE["line"], linewidth=0.75, zorder=3.5)
    weights = [0.24, 0.74, 0.18, 0.56, 0.30]
    bar_colors = [PALETTE["slate_edge"], PALETTE["pku"], PALETTE["slate_edge"], PALETTE["gold_edge"], PALETTE["slate_edge"]]
    for idx, (val, bc) in enumerate(zip(weights, bar_colors)):
        bx = bar_x0 + 0.55 + idx * 1.7
        bh = val * 3.3
        ax.add_patch(Rectangle((bx, bar_y0), 1.0, bh, facecolor=bc, edgecolor="none", alpha=0.84, zorder=3.5))
    ax.text(bar_x0 + bar_w_total / 2.0, bar_y0 + 3.95, "$\\alpha_1, \\dots, \\alpha_{L/4}$", ha="center", va="center", fontsize=9.0, color=PALETTE["text_muted"], zorder=4.0)

    # 下分支：Weighted Sum
    y_ap_bot = 34.4
    ax.plot([ap_split, ap_split], [y_flow, y_ap_bot], color=PALETTE["line"], linewidth=0.9, zorder=3.5)
    draw_arrow(ax, (ap_split, y_ap_bot), (83.2, y_ap_bot), linewidth=0.82, mutation_scale=7.2)

    draw_box(
        ax,
        83.2,
        y_ap_bot - 2.15,
        11.0,
        4.3,
        facecolor=PALETTE["slate_fill"],
        edgecolor=PALETTE["slate_edge"],
        linewidth=0.8,
        rounding=0.14,
        zorder=3.0,
    )
    ax.text(88.7, y_ap_bot + 0.85, "Weighted Sum", ha="center", va="center", fontsize=9.0, fontweight="bold", color=PALETTE["text"], zorder=4.0)
    ax.text(88.7, y_ap_bot - 0.95, "$\\Sigma_i\\,\\alpha_i h_i$", ha="center", va="center", fontsize=9.0, color=PALETTE["text_muted"], zorder=4.0)

    draw_arrow(ax, (88.7, bar_y0), (88.7, y_ap_bot + 2.15), linewidth=0.82, mutation_scale=7.2)
    ax.plot([94.2, 95.0, 95.0, ap_x + ap_w], [y_ap_bot, y_ap_bot, y_flow, y_flow], color=PALETTE["line"], linewidth=0.9, zorder=3.5)

    ax.text(
        ap_x + ap_w / 2.0,
        y_dim,
        "$[B, 256]$",
        ha="center",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=PALETTE["slate_edge"],
        zorder=4.0,
    )

    draw_arrow(ax, (ap_x + ap_w, y_flow), (97.6, y_flow))

    # ---------------- 5. Classification Head ----------------
    ch_x, ch_w = 97.6, 26.2
    draw_box(
        ax,
        ch_x,
        card_y,
        ch_w,
        card_h,
        facecolor=PALETTE["white"],
        edgecolor=PALETTE["slate_edge"],
        linewidth=0.8,
        rounding=0.18,
        zorder=2.0,
    )
    ax.text(
        ch_x + ch_w / 2.0,
        y_subhead,
        "Classification Head",
        ha="center",
        va="center",
        fontsize=10.8,
        fontweight="bold",
        color=PALETTE["pku"],
        zorder=3.0,
    )

    col_x, col_w = 99.2, 11.2
    col_cx = col_x + col_w / 2.0

    ax.plot([ch_x, 98.4, 98.4], [y_flow, y_flow, 43.7], color=PALETTE["line"], linewidth=0.88, zorder=3.5)
    draw_arrow(ax, (98.4, 43.7), (col_x, 43.7), linewidth=0.85, mutation_scale=7.2)

    # 1) Dropout
    draw_box(ax, col_x, 42.25, col_w, 2.9, facecolor=PALETTE["neutral_fill"], edgecolor=PALETTE["neutral_edge"], linewidth=0.8, rounding=0.14, zorder=3.0)
    ax.text(col_cx, 43.7, "Dropout", ha="center", va="center", fontsize=9.2, fontweight="bold", color=PALETTE["text"], zorder=4.0)
    draw_arrow(ax, (col_cx, 42.25), (col_cx, 40.55), linewidth=0.85, mutation_scale=7.2)

    # 2) Linear (256 -> K)
    draw_box(ax, col_x, 37.25, col_w, 3.3, facecolor=PALETTE["slate_fill"], edgecolor=PALETTE["slate_edge"], linewidth=0.8, rounding=0.14, zorder=3.0)
    ax.text(col_cx, 38.9, "Linear ($256\\!\\rightarrow\\!K$)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=PALETTE["text"], zorder=4.0)
    draw_arrow(ax, (col_cx, 37.25), (col_cx, 35.55), linewidth=0.85, mutation_scale=7.2)

    # 3) Softmax
    draw_box(ax, col_x, 32.65, col_w, 2.9, facecolor=PALETTE["pku_fill"], edgecolor=PALETTE["pku"], linewidth=0.85, rounding=0.14, zorder=3.0)
    ax.text(col_cx, 34.1, "Softmax", ha="center", va="center", fontsize=9.2, fontweight="bold", color=PALETTE["pku"], zorder=4.0)

    ax.plot([col_x + col_w, 111.5, 111.5], [34.1, 34.1, y_flow], color=PALETTE["line"], linewidth=0.88, zorder=3.5)
    draw_arrow(ax, (111.5, y_flow), (112.9, y_flow), linewidth=0.85, mutation_scale=7.2)

    prob_x0 = 117.7
    prob_rows = [
        (42.3, "Class 1", 4.9, PALETTE["pku"]),
        (39.7, "Class 2", 2.2, PALETTE["slate_edge"]),
        (37.1, "Class 3", 1.1, "#8C9AA8"),
        (34.5, "Class $K$", 0.7, "#B4BDC6"),
    ]
    ax.plot([prob_x0, prob_x0], [33.5, 43.5], color=PALETTE["line"], linewidth=0.75, zorder=3.5)
    for ry, cname, bw, bcolor in prob_rows:
        ax.text(prob_x0 - 0.38, ry, cname, ha="right", va="center", fontsize=8.4, color=PALETTE["text_muted"], zorder=4.0)
        ax.add_patch(Rectangle((prob_x0, ry - 0.62), bw, 1.24, facecolor=bcolor, edgecolor="none", alpha=0.85, zorder=3.5))

    ax.text(
        ch_x + ch_w / 2.0,
        y_dim,
        "Class Probabilities ($p \\in [0, 1]^{B \\times K}$)",
        ha="center",
        va="center",
        fontsize=9.1,
        fontweight="bold",
        color=PALETTE["pku"],
        zorder=4.0,
    )


def draw_panel_b(ax: Axes) -> None:
    """绘制子图 (b)：双塔架构（独立参数无共享 + 数值稳定对数空间等权概率平均）。"""
    draw_box(
        ax,
        1.0,
        3.2,
        124.0,
        21.2,
        facecolor=PALETTE["white"],
        edgecolor=PALETTE["panel_edge"],
        linewidth=0.75,
        rounding=0.18,
        zorder=1.0,
    )
    ax.text(
        2.3,
        22.8,
        "(b) Dual-View Architecture & Probability Fusion",
        ha="left",
        va="center",
        fontsize=12.8,
        fontweight="bold",
        color=PALETTE["text"],
        zorder=3.0,
    )

    y_top = 16.8
    y_bot = 8.2
    y_mid = (y_top + y_bot) / 2.0  # 12.5
    bh = 4.7

    # ---------------- 1. 3-Channel Preprocessed Input ----------------
    in_x, in_w = 2.3, 13.8
    draw_box(
        ax,
        in_x,
        y_mid - 6.1,
        in_w,
        12.2,
        facecolor=PALETTE["white"],
        edgecolor=PALETTE["slate_edge"],
        linewidth=0.8,
        rounding=0.16,
        zorder=2.0,
    )
    ax.text(in_x + in_w / 2.0, y_mid + 4.5, "Preprocessed Input", ha="center", va="center", fontsize=9.4, fontweight="bold", color=PALETTE["text"], zorder=3.5)

    ch_specs = [
        (y_mid + 1.8, "SNV", PALETTE["neutral_fill"], PALETTE["neutral_edge"]),
        (y_mid - 0.55, "Smooth", PALETTE["slate_fill"], PALETTE["slate_edge"]),
        (y_mid - 2.9, "1st Deriv. (D1)", PALETTE["pku_fill"], PALETTE["pku_edge"]),
    ]
    for cy, clabel, cfill, cedge in ch_specs:
        draw_box(ax, in_x + 1.0, cy - 0.88, in_w - 2.0, 1.76, facecolor=cfill, edgecolor=cedge, linewidth=0.65, rounding=0.12, zorder=3.0)
        ax.text(in_x + in_w / 2.0, cy, clabel, ha="center", va="center", fontsize=8.6, color=PALETTE["text"], zorder=4.0)
    ax.text(in_x + in_w / 2.0, y_mid - 5.05, "$[B, 3, L]$", ha="center", va="center", fontsize=9.0, color=PALETTE["text_muted"], zorder=3.5)

    # 分叉至双视角
    split_x = 18.4
    ax.plot([in_x + in_w, split_x], [y_mid, y_mid], color=PALETTE["line"], linewidth=0.92, zorder=3.5)
    ax.plot([split_x, split_x], [y_bot, y_top], color=PALETTE["line"], linewidth=0.92, zorder=3.5)
    draw_arrow(ax, (split_x, y_top), (20.7, y_top), linewidth=0.92, mutation_scale=8.4)
    draw_arrow(ax, (split_x, y_bot), (20.7, y_bot), linewidth=0.92, mutation_scale=8.4)

    # ---------------- 2. Dual-View 分支输入 ----------------
    views = [
        (y_top, "Intensity View", "[SNV, Smooth] · $[B, 2, L]$", PALETTE["slate_fill"], PALETTE["slate_edge"], PALETTE["text"]),
        (y_bot, "Derivative View", "[SNV, D1] · $[B, 2, L]$", PALETTE["pku_fill"], PALETTE["pku_edge"], PALETTE["pku"]),
    ]
    for vy, vtitle, vsub, vfill, vedge, vtc in views:
        draw_box(ax, 20.7, vy - bh / 2.0, 15.2, bh, facecolor=vfill, edgecolor=vedge, linewidth=0.82, rounding=0.16, zorder=3.0)
        ax.text(28.3, vy + 0.92, vtitle, ha="center", va="center", fontsize=9.6, fontweight="bold", color=vtc, zorder=4.0)
        ax.text(28.3, vy - 0.98, vsub, ha="center", va="center", fontsize=8.4, color=PALETTE["text_muted"], zorder=4.0)
        draw_arrow(ax, (35.9, vy), (38.2, vy), linewidth=0.92, mutation_scale=8.4)

    # ---------------- 3. 两座独立权重的同构编码塔 ----------------
    for idx, vy in enumerate((y_top, y_bot)):
        draw_box(ax, 38.2, vy - bh / 2.0, 16.2, bh, facecolor=PALETTE["slate_fill"], edgecolor=PALETTE["slate_edge"], linewidth=0.82, rounding=0.16, zorder=3.0)
        ax.text(46.3, vy + 0.92, "1D CNN Encoder", ha="center", va="center", fontsize=9.6, fontweight="bold", color=PALETTE["text"], zorder=4.0)
        ax.text(46.3, vy - 0.98, "Multi-scale ResNeXt-SE", ha="center", va="center", fontsize=8.4, color=PALETTE["text_muted"], zorder=4.0)
        draw_arrow(ax, (54.4, vy), (56.6, vy), linewidth=0.92, mutation_scale=8.4)

        draw_box(ax, 56.6, vy - bh / 2.0, 18.4, bh, facecolor=PALETTE["white"], edgecolor=PALETTE["slate_edge"], linewidth=0.82, rounding=0.16, zorder=3.0)
        ax.text(65.8, vy + 0.92, "Transformer + Attn. Pool", ha="center", va="center", fontsize=9.5, fontweight="bold", color=PALETTE["text"], zorder=4.0)
        ax.text(65.8, vy - 0.98, "2 Layers · 8 Heads", ha="center", va="center", fontsize=8.5, color=PALETTE["text_muted"], zorder=4.0)
        draw_arrow(ax, (75.0, vy), (77.1, vy), linewidth=0.92, mutation_scale=8.4)

        draw_box(ax, 77.1, vy - bh / 2.0, 13.5, bh, facecolor=PALETTE["neutral_fill"], edgecolor=PALETTE["neutral_edge"], linewidth=0.82, rounding=0.16, zorder=3.0)
        ax.text(83.85, vy + 0.92, "Classifier", ha="center", va="center", fontsize=9.6, fontweight="bold", color=PALETTE["text"], zorder=4.0)
        ax.text(83.85, vy - 0.98, "Linear + Softmax", ha="center", va="center", fontsize=8.5, color=PALETTE["text_muted"], zorder=4.0)

        # 上塔后半段虚线框，直指上方 (a)
        if idx == 0:
            draw_box(
                ax,
                55.8,
                vy - bh / 2.0 - 0.55,
                35.6,
                bh + 1.1,
                facecolor="none",
                edgecolor=PALETTE["pku"],
                linewidth=0.85,
                linestyle="--",
                rounding=0.16,
                zorder=4.2,
            )

    # 双塔中间标注（略小于模块名，居中于双塔区域）
    ax.text(
        64.4,
        y_mid,
        "Independent Weights (Dual-Tower Parallel Encoding)",
        ha="center",
        va="center",
        fontsize=8.5,
        style="italic",
        color=PALETTE["text_muted"],
        zorder=3.5,
    )

    # ---------------- 4. 概率融合与最终输出 ----------------
    fuse_x, fuse_w, fuse_h = 96.8, 15.6, 8.0
    merge_x = 94.4
    ax.plot([90.6, merge_x], [y_top, y_top], color=PALETTE["line"], linewidth=0.92, zorder=3.5)
    ax.plot([90.6, merge_x], [y_bot, y_bot], color=PALETTE["line"], linewidth=0.92, zorder=3.5)
    ax.plot([merge_x, merge_x], [y_bot, y_top], color=PALETTE["line"], linewidth=0.92, zorder=3.5)
    draw_arrow(ax, (merge_x, y_mid), (fuse_x, y_mid), linewidth=0.92, mutation_scale=8.6)

    ax.text(92.5, y_top + 1.35, "$p_{\\mathrm{int}}$", ha="center", va="center", fontsize=10.2, color=PALETTE["text"], zorder=4.0)
    ax.text(92.5, y_bot - 1.4, "$p_{\\mathrm{D1}}$", ha="center", va="center", fontsize=10.2, color=PALETTE["text"], zorder=4.0)

    draw_box(
        ax,
        fuse_x,
        y_mid - fuse_h / 2.0,
        fuse_w,
        fuse_h,
        facecolor=PALETTE["gold_fill"],
        edgecolor=PALETTE["gold_edge"],
        linewidth=0.88,
        rounding=0.16,
        zorder=3.0,
    )
    fuse_cx = fuse_x + fuse_w / 2.0
    ax.text(fuse_cx, y_mid + 1.3, "Probability Fusion", ha="center", va="center", fontsize=9.7, fontweight="bold", color=PALETTE["gold_deep"], zorder=4.0)
    ax.text(fuse_cx, y_mid - 1.35, "$\\log\\,(0.5\\,p_{\\mathrm{int}} + 0.5\\,p_{\\mathrm{D1}})$", ha="center", va="center", fontsize=8.8, color=PALETTE["text"], zorder=4.0)

    draw_arrow(ax, (fuse_x + fuse_w, y_mid), (114.8, y_mid), linewidth=0.92, mutation_scale=8.6)

    pred_x, pred_w = 114.8, 8.8
    draw_box(
        ax,
        pred_x,
        y_mid - fuse_h / 2.0,
        pred_w,
        fuse_h,
        facecolor=PALETTE["pku_fill"],
        edgecolor=PALETTE["pku"],
        linewidth=0.88,
        rounding=0.16,
        zorder=3.0,
    )
    ax.text(pred_x + pred_w / 2.0, y_mid + 1.3, "Prediction", ha="center", va="center", fontsize=9.7, fontweight="bold", color=PALETTE["pku"], zorder=4.0)
    ax.text(pred_x + pred_w / 2.0, y_mid - 1.45, "$\\hat{y}$", ha="center", va="center", fontsize=12.0, color=PALETTE["text"], zorder=4.0)


def draw_panel_callout(ax: Axes) -> None:
    """绘制从 (b) 上塔虚线框笔直向上指向 (a) 底边的展开虚线箭头。"""
    cx = 73.6
    y_start = 19.7
    y_end = 26.8
    ax.plot(
        [cx, cx],
        [y_start, y_end - 0.8],
        color=PALETTE["pku"],
        linewidth=0.95,
        linestyle=(0, (3.5, 2.5)),
        zorder=4.5,
    )
    draw_arrow(
        ax,
        (cx, y_end - 1.05),
        (cx, y_end),
        color=PALETTE["pku"],
        linewidth=0.95,
        mutation_scale=8.8,
        zorder=4.6,
    )


def build_transformer_dual_view_figure(output_dir: Path, pe_image_path: Path) -> list[Path]:
    """构建并导出 12.6 × 5.10 in 的 SVG / PDF / 600 DPI PNG 学术矢量图。"""
    configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(12.6, 5.10), facecolor=PALETTE["bg"])
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=PALETTE["bg"])
    ax.set_xlim(0.0, 126.0)
    ax.set_ylim(2.4, 53.4)
    ax.axis("off")

    draw_panel_a(ax, fig, pe_image_path)
    draw_panel_b(ax)
    draw_panel_callout(ax)

    stem = output_dir / "transformer_dual_view_academic"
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


def _resolve_sequence_length(input_spec: InputSpec, model_config: ModelConfig) -> int:
    """从模型前向取得 Transformer 实际处理的位置数。"""
    model = RamanClassifier1D(2, build_model_spec(model_config, input_spec))
    with torch.no_grad():
        features = model.forward_features(torch.zeros(1, input_spec.in_channels, input_spec.point_count))
    return int(features.size(-1))


def build_positional_encoding_figure(out_dir: Path) -> Path:
    """按模型维度与序列长度绘制位置编码热图，最多展示 64 个位置。"""
    model_config = ModelConfig()
    input_spec = build_input_spec(InputConfig())
    rows = min(_resolve_sequence_length(input_spec, model_config), 64)
    encoding = PositionalEncoding1D(model_config.transformer_dim).pe[0].numpy()[:rows]
    figure, panel = plt.subplots(figsize=(7.6, 7.4))
    image = panel.imshow(encoding, aspect="auto", cmap="RdBu_r", vmin=-1.0, vmax=1.0, origin="upper")
    colorbar = figure.colorbar(image, ax=panel, fraction=0.04, pad=0.02)
    colorbar.ax.tick_params(labelsize=9)
    figure.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / "positional_encoding_slide.png"
    figure.savefig(output_path, dpi=130, facecolor="white")
    plt.close(figure)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="生成位置编码图与 Transformer 双塔结构图")
    parser.add_argument("--out-dir", type=Path, default=SCRIPT_DIR, help="输出目录")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out_dir) as directory:
        staged_dir = Path(directory)
        pe_image_path = build_positional_encoding_figure(staged_dir)
        outputs = [pe_image_path, *build_transformer_dual_view_figure(staged_dir, pe_image_path)]
        files = {args.out_dir / path.name: path for path in outputs}
        publish_files(files)
    for path in files:
        print(path)


if __name__ == "__main__":
    main()
