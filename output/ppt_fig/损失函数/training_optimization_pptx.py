"""生成可编辑的「多目标联合损失与训练优化」单页 PPTX（全页字体 >=10pt，预留 MathType 公式区）。"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from lxml import etree
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

LOSS_FIG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LOSS_FIG_DIR.parents[2]))
sys.path.insert(0, str(LOSS_FIG_DIR.parent))

from ppt_template import FONT_CN, FONT_EN, open_template_slide, save_pptx_atomic, set_run_typefaces
from ramanv2.common.file_ops import publish_files

DEFAULT_FOCAL_IMAGE = LOSS_FIG_DIR / "focal_loss_slide.png"
DEFAULT_OUTPUT_PPTX = LOSS_FIG_DIR / "训练优化.pptx"

# 与项目模型图保持一致的北大红学术色板
COLOR = {
    "white": RGBColor(0xFF, 0xFF, 0xFF),
    "ink": RGBColor(0x1A, 0x1A, 0x1A),
    "body": RGBColor(0x33, 0x33, 0x33),
    "muted": RGBColor(0x4E, 0x56, 0x5E),
    "border": RGBColor(0xD8, 0xDE, 0xE6),
    "card_bg": RGBColor(0xFF, 0xFF, 0xFF),
    "formula_bg": RGBColor(0xF8, 0xF9, 0xFB),
    # 北大红（主色 / Focal Loss / 联合目标）
    "pku": RGBColor(0x8B, 0x00, 0x12),
    "pku_soft": RGBColor(0xFD, 0xF5, 0xF6),
    "pku_border": RGBColor(0xE3, 0xBE, 0xC4),
    "pku_pill": RGBColor(0xF6, 0xE2, 0xE5),
    # 暖沙金（属级层次辅助损失）
    "gold": RGBColor(0x9A, 0x63, 0x24),
    "gold_soft": RGBColor(0xFB, 0xF6, 0xEE),
    "gold_border": RGBColor(0xE2, 0xCC, 0xA9),
    "gold_pill": RGBColor(0xF5, 0xE9, 0xD6),
    # 学术灰蓝（Align Loss / 训练策略）
    "blue": RGBColor(0x2B, 0x5B, 0x84),
    "blue_soft": RGBColor(0xF2, 0xF6, 0xFA),
    "blue_border": RGBColor(0xC5, 0xD6, 0xE6),
    "blue_node": RGBColor(0xDA, 0xE8, 0xF5),
    # 学术墨绿（SupCon Loss）
    "green": RGBColor(0x2E, 0x7D, 0x5B),
    "green_soft": RGBColor(0xF1, 0xF8, 0xF5),
    "green_border": RGBColor(0xBD, 0xDE, 0xC9),
    "green_node": RGBColor(0xD3, 0xEE, 0xE0),
    # 负样本红（SupCon 示意）
    "neg": RGBColor(0xC0, 0x39, 0x2B),
    "neg_soft": RGBColor(0xFD, 0xEE, 0xEC),
    # 中性深灰
    "slate": RGBColor(0x33, 0x4E, 0x68),
    "slate_soft": RGBColor(0xF7, 0xF9, 0xFC),
    "slate_border": RGBColor(0xD0, 0xDB, 0xE6),
}

# 字体遵循模板正文方案（中文微软雅黑 / 英文 Times New Roman）


# ---------------------------------------------------------------------------
# 基础图形与文本排版辅助函数（扁平无阴影，全局字号 >= 10pt）
# ---------------------------------------------------------------------------


def disable_shape_shadow(shape) -> None:
    """清除 PowerPoint 默认主题阴影，确保扁平矢量外观整洁锐利。"""
    shape.shadow.inherit = False
    sp_pr = shape._element.spPr
    existing = sp_pr.find(qn("a:effectLst"))
    if existing is not None:
        sp_pr.remove(existing)
    etree.SubElement(sp_pr, qn("a:effectLst"))


def set_shape_font(
    run,
    *,
    size_pt: float,
    color: RGBColor,
    bold: bool = False,
    italic: bool = False,
    font_name: str = FONT_CN,
    baseline: int | None = None,
) -> None:
    """统一设置文本 run 的中英文字体（中文微软雅黑 / 英文 Times New Roman）、字号与颜色，强制不低于 10pt。"""
    if size_pt < 10.0:
        raise ValueError(f"字号不得低于 10pt，收到 {size_pt}pt")
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    set_run_typefaces(run, latin_font=FONT_EN, ea_font=FONT_CN)
    if baseline is not None:
        rpr = run._r.get_or_add_rPr()
        rpr.set("baseline", str(baseline))


def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: RGBColor | None = None,
    line: RGBColor | None = None,
    line_pt: float = 1.0,
    rounded: bool = False,
    radius: float = 0.06,
    dashed: bool = False,
):
    """添加扁平矩形或微圆角矩形。"""
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    disable_shape_shadow(shape)
    if rounded and shape.adjustments:
        shape.adjustments[0] = radius
    if fill is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(line_pt)
        if dashed:
            shape.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    return shape


def add_oval(
    slide,
    cx: float,
    cy: float,
    rx: float,
    ry: float | None = None,
    *,
    fill: RGBColor | None = None,
    line: RGBColor | None = None,
    line_pt: float = 1.0,
    dashed: bool = False,
):
    """按中心坐标与半径添加扁平圆形或椭圆。"""
    ry = rx if ry is None else ry
    shape = slide.shapes.add_shape(
        MSO_SHAPE.OVAL,
        Inches(cx - rx),
        Inches(cy - ry),
        Inches(2 * rx),
        Inches(2 * ry),
    )
    disable_shape_shadow(shape)
    if fill is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(line_pt)
        if dashed:
            shape.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    return shape


def add_arrow_line(
    slide,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: RGBColor,
    width_pt: float = 1.3,
    dashed: bool = False,
) -> None:
    """添加带标准三角箭头的原生可编辑直线连接符。"""
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    disable_shape_shadow(conn)
    conn.line.color.rgb = color
    conn.line.width = Pt(width_pt)
    if dashed:
        conn.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    ln = conn.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")


def add_rich_text_box(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    segments: list[tuple[str, dict]],
    *,
    default_size_pt: float,
    default_color: RGBColor,
    default_bold: bool = False,
    default_font: str = FONT_CN,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.MIDDLE,
    line_spacing: float | None = None,
):
    """添加支持局部样式与上下标的富文本框。"""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    p = tf.paragraphs[0]
    p.alignment = align
    if line_spacing is not None:
        p.line_spacing = line_spacing
    for text, opts in segments:
        run = p.add_run()
        run.text = text
        set_shape_font(
            run,
            size_pt=opts.get("size_pt", default_size_pt),
            color=opts.get("color", default_color),
            bold=opts.get("bold", default_bold),
            italic=opts.get("italic", False),
            font_name=opts.get("font_name", default_font),
            baseline=opts.get("baseline"),
        )
    return box


def add_text_box(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    size_pt: float,
    color: RGBColor,
    bold: bool = False,
    font_name: str = FONT_CN,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.MIDDLE,
    line_spacing: float | None = None,
):
    """添加单段可编辑文本框。"""
    return add_rich_text_box(
        slide,
        x,
        y,
        w,
        h,
        [(text, {})],
        default_size_pt=size_pt,
        default_color=color,
        default_bold=bold,
        default_font=font_name,
        align=align,
        valign=valign,
        line_spacing=line_spacing,
    )


def add_labeled_pill(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    segments: str | list[tuple[str, dict]],
    *,
    fill: RGBColor,
    line: RGBColor,
    text_color: RGBColor,
    size_pt: float = 10.0,
    bold: bool = False,
    radius: float = 0.22,
    font_name: str = FONT_CN,
) -> None:
    """添加带居中富文本的扁平圆角标签（强制 >=10pt）。"""
    shape = add_rect(
        slide, x, y, w, h, fill=fill, line=line, line_pt=0.95, rounded=True, radius=radius
    )
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.0)
    tf.margin_bottom = Inches(0.0)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    seg_list = [(segments, {})] if isinstance(segments, str) else segments
    for text, opts in seg_list:
        run = p.add_run()
        run.text = text
        set_shape_font(
            run,
            size_pt=opts.get("size_pt", size_pt),
            color=opts.get("color", text_color),
            bold=opts.get("bold", bold),
            italic=opts.get("italic", False),
            font_name=opts.get("font_name", font_name),
            baseline=opts.get("baseline"),
        )


def sub_opt() -> dict:
    """返回真下标样式配置。"""
    return {"baseline": -25000}


# ---------------------------------------------------------------------------
# 页面各区域绘制（基于学术报告模板安全版心 y=1.48..7.06 in）
# ---------------------------------------------------------------------------


def draw_problem_strip(slide) -> None:
    """绘制顶部 3 栏核心挑战条：标题 14pt、正文 11pt。"""
    items = [
        (
            "类别不均衡与难样本",
            "长尾分布与难样本易被淹没 → Focal + EMA 动态调权",
            COLOR["pku"],
            COLOR["pku_soft"],
            COLOR["pku_border"],
        ),
        (
            "跨属误判代价高",
            "仅监督末层种标签缺乏层次先验 → 属级标签辅助 loss",
            COLOR["gold"],
            COLOR["gold_soft"],
            COLOR["gold_border"],
        ),
        (
            "近缘种混淆与域偏移",
            "峰形相似、跨批次离散 → Align 聚拢 + SupCon 推远",
            COLOR["blue"],
            COLOR["blue_soft"],
            COLOR["blue_border"],
        ),
    ]
    start_x = 0.44
    y = 1.48
    h = 0.68
    w = 3.96
    gap = 0.17

    for idx, (title, desc, accent, bg, border) in enumerate(items):
        x = start_x + idx * (w + gap)
        add_rect(slide, x, y, w, h, fill=bg, line=border, line_pt=0.9, rounded=True, radius=0.10)
        add_rect(slide, x, y + 0.04, 0.075, h - 0.08, fill=accent, line=None)
        add_text_box(
            slide,
            x + 0.14,
            y + 0.05,
            w - 0.20,
            0.28,
            title,
            size_pt=14,
            color=accent,
            bold=True,
        )
        add_text_box(
            slide,
            x + 0.14,
            y + 0.35,
            w - 0.18,
            0.28,
            desc,
            size_pt=11,
            color=COLOR["body"],
        )


def draw_loss_card_shell(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    accent: RGBColor,
    en_title: str,
    cn_subtitle: str,
    formula_box_enable: bool = True,
) -> None:
    """绘制单张损失卡片外壳：图题 14pt，辅助图题 12pt，按需预留空白 MathType 公式框。"""
    add_rect(slide, x, y, w, h, fill=COLOR["card_bg"], line=COLOR["border"], line_pt=1.0)
    add_rect(slide, x, y, w, 0.08, fill=accent, line=None)
    add_text_box(
        slide,
        x + 0.06,
        y + 0.09,
        w - 0.12,
        0.28,
        en_title,
        size_pt=14,
        color=accent,
        bold=True,
        font_name=FONT_EN,
        align=PP_ALIGN.CENTER,
    )
    add_text_box(
        slide,
        x + 0.06,
        y + 0.35,
        w - 0.12,
        0.26,
        cn_subtitle,
        size_pt=12,
        color=COLOR["ink"],
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    if formula_box_enable:
        # 空白公式底托区，留给用户直接粘贴 MathType 公式
        add_rect(
            slide,
            x + 0.10,
            y + 2.28,
            w - 0.20,
            0.66,
            fill=COLOR["formula_bg"],
            line=COLOR["border"],
            line_pt=0.75,
            rounded=True,
            radius=0.10,
        )


def draw_parent_aux_diagram(slide, x: float, y: float, w: float, h: float) -> None:
    """重绘占满整张卡片剩余空间的层次辅助损失流程图（纵向层次流，全标签 >=10pt）。"""
    pad_x = 0.12
    inner_x = x + pad_x
    inner_w = w - 2 * pad_x

    # 第 1 层：末层种分类头 logits 按属分组（左右并排两个虚线属框）
    grp_gap = 0.12
    grp_w = (inner_w - grp_gap) / 2.0
    grp_y = y + 0.03
    grp_h = 0.72

    # 属 A（暖沙金）
    ax = inner_x
    add_rect(
        slide,
        ax,
        grp_y,
        grp_w,
        grp_h,
        fill=COLOR["gold_soft"],
        line=COLOR["gold"],
        line_pt=1.0,
        rounded=True,
        radius=0.12,
        dashed=True,
    )
    add_text_box(
        slide,
        ax + 0.04,
        grp_y + 0.03,
        grp_w - 0.08,
        0.22,
        "属 A（同属多种）",
        size_pt=10,
        color=COLOR["gold"],
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    pill_w = (grp_w - 0.18) / 2.0
    pill_y = grp_y + 0.30
    pill_h = 0.35
    add_labeled_pill(
        slide,
        ax + 0.06,
        pill_y,
        pill_w,
        pill_h,
        [("z", {"font_name": FONT_EN, "italic": True}), ("1", {"font_name": FONT_EN, **sub_opt()})],
        fill=COLOR["white"],
        line=COLOR["gold_border"],
        text_color=COLOR["gold"],
        size_pt=11,
        bold=True,
        radius=0.20,
    )
    add_labeled_pill(
        slide,
        ax + 0.12 + pill_w,
        pill_y,
        pill_w,
        pill_h,
        [("z", {"font_name": FONT_EN, "italic": True}), ("2", {"font_name": FONT_EN, **sub_opt()})],
        fill=COLOR["white"],
        line=COLOR["gold_border"],
        text_color=COLOR["gold"],
        size_pt=11,
        bold=True,
        radius=0.20,
    )

    # 属 B（学术灰蓝）
    bx = inner_x + grp_w + grp_gap
    add_rect(
        slide,
        bx,
        grp_y,
        grp_w,
        grp_h,
        fill=COLOR["blue_soft"],
        line=COLOR["blue"],
        line_pt=1.0,
        rounded=True,
        radius=0.12,
        dashed=True,
    )
    add_text_box(
        slide,
        bx + 0.04,
        grp_y + 0.03,
        grp_w - 0.08,
        0.22,
        "属 B（同属多种）",
        size_pt=10,
        color=COLOR["blue"],
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    add_labeled_pill(
        slide,
        bx + 0.06,
        pill_y,
        pill_w,
        pill_h,
        [("z", {"font_name": FONT_EN, "italic": True}), ("3", {"font_name": FONT_EN, **sub_opt()})],
        fill=COLOR["white"],
        line=COLOR["blue_border"],
        text_color=COLOR["blue"],
        size_pt=11,
        bold=True,
        radius=0.20,
    )
    add_labeled_pill(
        slide,
        bx + 0.12 + pill_w,
        pill_y,
        pill_w,
        pill_h,
        [("z", {"font_name": FONT_EN, "italic": True}), ("4", {"font_name": FONT_EN, **sub_opt()})],
        fill=COLOR["white"],
        line=COLOR["blue_border"],
        text_color=COLOR["blue"],
        size_pt=11,
        bold=True,
        radius=0.20,
    )

    # 第 2 层：LogSumExp 归并节点
    lse_y = grp_y + grp_h + 0.16
    lse_h = 0.38
    add_arrow_line(slide, ax + grp_w / 2.0, grp_y + grp_h + 0.02, ax + grp_w / 2.0, lse_y - 0.02, color=COLOR["gold"], width_pt=1.4)
    add_arrow_line(slide, bx + grp_w / 2.0, grp_y + grp_h + 0.02, bx + grp_w / 2.0, lse_y - 0.02, color=COLOR["blue"], width_pt=1.4)

    add_labeled_pill(
        slide,
        ax,
        lse_y,
        grp_w,
        lse_h,
        [("LogSumExp → ", {"font_name": FONT_EN}), ("z", {"font_name": FONT_EN, "italic": True}), ("A", {"font_name": FONT_EN, **sub_opt()})],
        fill=COLOR["gold_pill"],
        line=COLOR["gold"],
        text_color=COLOR["gold"],
        size_pt=10,
        bold=True,
        radius=0.18,
    )
    add_labeled_pill(
        slide,
        bx,
        lse_y,
        grp_w,
        lse_h,
        [("LogSumExp → ", {"font_name": FONT_EN}), ("z", {"font_name": FONT_EN, "italic": True}), ("B", {"font_name": FONT_EN, **sub_opt()})],
        fill=COLOR["blue_node"],
        line=COLOR["blue"],
        text_color=COLOR["blue"],
        size_pt=10,
        bold=True,
        radius=0.18,
    )

    # 第 3 层：属级 Focal Loss 联合监督块
    loss_y = lse_y + lse_h + 0.16
    loss_h = 0.38
    add_arrow_line(
        slide,
        ax + grp_w / 2.0,
        lse_y + lse_h + 0.02,
        x + w / 2.0 - 0.22,
        loss_y - 0.02,
        color=COLOR["gold"],
        width_pt=1.4,
    )
    add_arrow_line(
        slide,
        bx + grp_w / 2.0,
        lse_y + lse_h + 0.02,
        x + w / 2.0 + 0.22,
        loss_y - 0.02,
        color=COLOR["blue"],
        width_pt=1.4,
    )
    add_labeled_pill(
        slide,
        inner_x + 0.08,
        loss_y,
        inner_w - 0.16,
        loss_h,
        "属级 Focal Loss 监督",
        fill=COLOR["gold_soft"],
        line=COLOR["gold"],
        text_color=COLOR["gold"],
        size_pt=11.5,
        bold=True,
        radius=0.18,
    )

    # 第 4 层：底部简洁红字结论（无外框，居中对齐）
    add_text_box(
        slide,
        inner_x,
        loss_y + loss_h + 0.10,
        inner_w,
        0.32,
        "抑制跨属误判",
        size_pt=14,
        color=COLOR["pku"],
        bold=True,
        align=PP_ALIGN.CENTER,
    )


def draw_align_diagram(slide, x: float, y: float, w: float, h: float) -> None:
    """用原生矢量图形绘制「批内同类嵌入向类中心聚拢」示意图。"""
    cx = x + w / 2.0
    cy = y + h / 2.0
    outer_r = 0.63

    add_oval(
        slide,
        cx,
        cy,
        outer_r,
        outer_r,
        fill=COLOR["blue_soft"],
        line=COLOR["blue"],
        line_pt=1.2,
        dashed=True,
    )
    star_r = 0.12
    star = slide.shapes.add_shape(
        MSO_SHAPE.STAR_5_POINT,
        Inches(cx - star_r),
        Inches(cy - star_r),
        Inches(2 * star_r),
        Inches(2 * star_r),
    )
    disable_shape_shadow(star)
    star.fill.solid()
    star.fill.fore_color.rgb = COLOR["blue"]
    star.line.color.rgb = COLOR["blue"]
    star.line.width = Pt(0.6)

    node_r = 0.074
    ring_r = 0.46
    for idx in range(7):
        angle = math.radians(idx * (360.0 / 7.0) - 90.0)
        nx = cx + ring_r * math.cos(angle)
        ny = cy + ring_r * math.sin(angle)
        add_oval(
            slide,
            nx,
            ny,
            node_r,
            node_r,
            fill=COLOR["blue_node"],
            line=COLOR["blue"],
            line_pt=1.2,
        )
        sx = cx + (ring_r - node_r - 0.03) * math.cos(angle)
        sy = cy + (ring_r - node_r - 0.03) * math.sin(angle)
        ex = cx + (star_r + 0.05) * math.cos(angle)
        ey = cy + (star_r + 0.05) * math.sin(angle)
        add_arrow_line(slide, sx, sy, ex, ey, color=COLOR["blue"], width_pt=1.2)


def draw_supcon_diagram(slide, x: float, y: float, w: float, h: float) -> None:
    """用原生矢量图形绘制「Anchor 拉近同种正样本、推远异种负样本」示意图（标签均 >=10pt）。"""
    cx = x + w / 2.0
    anchor_y = y + 1.09

    # 左侧同种正样本簇（绿）
    pos_cx, pos_cy = x + 0.69, y + 0.62
    add_oval(
        slide,
        pos_cx,
        pos_cy,
        0.48,
        0.33,
        fill=COLOR["green_soft"],
        line=COLOR["green"],
        line_pt=1.15,
        dashed=True,
    )
    for dx, dy in ((-0.20, -0.07), (0.04, -0.12), (0.15, 0.09), (-0.09, 0.11)):
        add_oval(
            slide,
            pos_cx + dx,
            pos_cy + dy,
            0.062,
            0.062,
            fill=COLOR["green_node"],
            line=COLOR["green"],
            line_pt=1.15,
        )
    add_text_box(
        slide,
        pos_cx - 0.62,
        y + 0.02,
        1.24,
        0.24,
        "+ 同种正样本",
        size_pt=10,
        color=COLOR["green"],
        bold=True,
        align=PP_ALIGN.CENTER,
    )

    # 右侧异种负样本簇（红）
    neg_cx, neg_cy = x + w - 0.69, y + 0.62
    add_oval(
        slide,
        neg_cx,
        neg_cy,
        0.48,
        0.33,
        fill=COLOR["neg_soft"],
        line=COLOR["neg"],
        line_pt=1.15,
        dashed=True,
    )
    for dx, dy in ((-0.16, -0.08), (0.12, -0.09), (0.18, 0.09), (-0.06, 0.11)):
        add_oval(
            slide,
            neg_cx + dx,
            neg_cy + dy,
            0.062,
            0.062,
            fill=COLOR["pku_pill"],
            line=COLOR["neg"],
            line_pt=1.15,
        )
    add_text_box(
        slide,
        neg_cx - 0.62,
        y + 0.02,
        1.24,
        0.24,
        "− 异种负样本",
        size_pt=10,
        color=COLOR["neg"],
        bold=True,
        align=PP_ALIGN.CENTER,
    )

    # 底部 Anchor 节点与标签
    add_oval(
        slide,
        cx,
        anchor_y,
        0.095,
        0.095,
        fill=COLOR["slate"],
        line=COLOR["ink"],
        line_pt=1.15,
    )
    add_rich_text_box(
        slide,
        cx - 0.56,
        anchor_y + 0.11,
        1.12,
        0.24,
        [("Anchor ", {"bold": True}), ("i", {"bold": True, "italic": True})],
        default_size_pt=10.5,
        default_color=COLOR["ink"],
        default_font=FONT_EN,
        align=PP_ALIGN.CENTER,
    )

    # 拉近（绿实线箭头）与推远（红虚线箭头）
    add_arrow_line(slide, pos_cx + 0.33, pos_cy + 0.23, cx - 0.12, anchor_y - 0.05, color=COLOR["green"], width_pt=1.45)
    add_arrow_line(
        slide,
        cx + 0.12,
        anchor_y - 0.05,
        neg_cx - 0.33,
        neg_cy + 0.23,
        color=COLOR["neg"],
        width_pt=1.45,
        dashed=True,
    )
    add_text_box(
        slide,
        x + 0.60,
        y + 1.00,
        0.58,
        0.24,
        "拉近",
        size_pt=10,
        color=COLOR["green"],
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    add_text_box(
        slide,
        x + w - 1.18,
        y + 1.00,
        0.58,
        0.24,
        "推远",
        size_pt=10,
        color=COLOR["neg"],
        bold=True,
        align=PP_ALIGN.CENTER,
    )


def draw_four_loss_cards(slide, focal_image_path: Path) -> None:
    """绘制中部 4 张核心损失函数卡片：图题 14pt、辅助图题 12pt，公式区留空。"""
    start_x = 0.44
    y = 2.26
    w = 2.935
    h = 3.04
    gap = 0.16

    # 卡片 1：Focal Loss + EMA（嵌入 Focal 曲线图 + 底部空白 MathType 公式框）
    x1 = start_x
    draw_loss_card_shell(
        slide,
        x1,
        y,
        w,
        h,
        accent=COLOR["pku"],
        en_title="Focal Loss + EMA",
        cn_subtitle="难样本聚焦 · 动态调权",
        formula_box_enable=True,
    )
    if focal_image_path.is_file():
        img_h = 1.58
        img_w = img_h * (8.0 / 5.6)
        slide.shapes.add_picture(
            str(focal_image_path),
            Inches(x1 + (w - img_w) / 2.0),
            Inches(y + 0.65),
            width=Inches(img_w),
            height=Inches(img_h),
        )

    # 卡片 2：Parent Aux Loss（无公式框，流程图占满整个中部与底部）
    x2 = start_x + (w + gap)
    draw_loss_card_shell(
        slide,
        x2,
        y,
        w,
        h,
        accent=COLOR["gold"],
        en_title="Parent Aux Loss",
        cn_subtitle="属级层次先验辅助约束",
        formula_box_enable=False,
    )
    draw_parent_aux_diagram(slide, x2, y + 0.64, w, h - 0.68)

    # 卡片 3：Align Loss（类中心聚拢示意图 + 底部空白 MathType 公式框）
    x3 = start_x + 2 * (w + gap)
    draw_loss_card_shell(
        slide,
        x3,
        y,
        w,
        h,
        accent=COLOR["blue"],
        en_title="Align Loss",
        cn_subtitle="类内特征中心对齐",
        formula_box_enable=True,
    )
    draw_align_diagram(slide, x3, y + 0.64, w, 1.60)

    # 卡片 4：SupCon Loss（拉近/推远示意图 + 底部空白 MathType 公式框）
    x4 = start_x + 3 * (w + gap)
    draw_loss_card_shell(
        slide,
        x4,
        y,
        w,
        h,
        accent=COLOR["green"],
        en_title="SupCon Loss",
        cn_subtitle="类间监督对比判别",
        formula_box_enable=True,
    )
    draw_supcon_diagram(slide, x4, y + 0.64, w, 1.60)


def draw_bottom_panels(slide) -> None:
    """绘制底部双栏：左栏单行公式留白 + 10pt 三阶段调度条；右栏保留 2 项精炼策略。"""
    y = 5.40
    h = 1.66

    # --- 左栏：双塔联合优化目标（中部留空供用户写 MathType 公式） ---
    lx = 0.44
    lw = 7.34
    add_rect(
        slide,
        lx,
        y,
        lw,
        h,
        fill=COLOR["pku_soft"],
        line=COLOR["pku_border"],
        line_pt=1.0,
        rounded=True,
        radius=0.06,
    )
    add_rect(slide, lx, y + 0.06, 0.085, h - 0.12, fill=COLOR["pku"], line=None)
    add_text_box(
        slide,
        lx + 0.18,
        y + 0.07,
        3.20,
        0.28,
        "双塔联合优化目标",
        size_pt=14,
        color=COLOR["pku"],
        bold=True,
    )

    # 底部三阶段权重调度胶囊条（全部 >=10pt）
    stages = [
        ("E1–19 分类筑基", "种/属 Focal 主导", COLOR["pku"], COLOR["white"], COLOR["pku_border"]),
        ("E20–45 表征塑形", "Align/SupCon 升温", COLOR["blue"], COLOR["white"], COLOR["blue_border"]),
        ("E48–80 边界精调", "辅助项衰减至 0.2×", COLOR["green"], COLOR["white"], COLOR["green_border"]),
    ]
    stage_y = y + 1.04
    stage_h = 0.52
    stage_w = 2.21
    stage_gap = 0.19
    stage_start_x = lx + 0.16
    for idx, (st_title, st_desc, st_color, st_bg, st_border) in enumerate(stages):
        sx = stage_start_x + idx * (stage_w + stage_gap)
        add_rect(slide, sx, stage_y, stage_w, stage_h, fill=st_bg, line=st_border, line_pt=0.9, rounded=True, radius=0.16)
        add_text_box(
            slide,
            sx + 0.04,
            stage_y + 0.03,
            stage_w - 0.08,
            0.22,
            st_title,
            size_pt=10.5,
            color=st_color,
            bold=True,
            align=PP_ALIGN.CENTER,
        )
        add_text_box(
            slide,
            sx + 0.04,
            stage_y + 0.26,
            stage_w - 0.08,
            0.22,
            st_desc,
            size_pt=10,
            color=COLOR["muted"],
            align=PP_ALIGN.CENTER,
        )
        if idx < 2:
            add_arrow_line(
                slide,
                sx + stage_w + 0.03,
                stage_y + stage_h / 2.0,
                sx + stage_w + stage_gap - 0.03,
                stage_y + stage_h / 2.0,
                color=COLOR["pku"],
                width_pt=1.3,
            )

    # --- 右栏：配套训练稳定与优化策略（2 项精炼单行正文，纵向均衡排布） ---
    rx = 7.96
    rw = 4.70
    add_rect(
        slide,
        rx,
        y,
        rw,
        h,
        fill=COLOR["slate_soft"],
        line=COLOR["slate_border"],
        line_pt=1.0,
        rounded=True,
        radius=0.06,
    )
    add_rect(slide, rx, y + 0.06, 0.085, h - 0.12, fill=COLOR["slate"], line=None)
    add_text_box(
        slide,
        rx + 0.18,
        y + 0.07,
        rw - 0.26,
        0.28,
        "配套训练稳定与优化策略",
        size_pt=14,
        color=COLOR["slate"],
        bold=True,
    )

    strategies = [
        (
            "来源均衡采样",
            "按种/来源轮换组批，保障跨来源同类样本支撑对比与 Mixup",
            COLOR["blue"],
        ),
        (
            "分组差异化学习率",
            "Stem 0.6× / Backbone 1.0× / Head 1.1×",
            COLOR["pku"],
        ),
    ]
    row_w = rw - 0.34
    row_h = 0.54
    row_gap = 0.09
    row_x = rx + 0.18
    row_start_y = y + 0.40
    for idx, (title, desc, accent) in enumerate(strategies):
        cy = row_start_y + idx * (row_h + row_gap)
        add_rect(
            slide,
            row_x,
            cy,
            row_w,
            row_h,
            fill=COLOR["white"],
            line=COLOR["border"],
            line_pt=0.8,
            rounded=True,
            radius=0.10,
        )
        add_rect(slide, row_x + 0.08, cy + 0.08, 0.06, 0.17, fill=accent, line=None)
        add_text_box(
            slide,
            row_x + 0.18,
            cy + 0.04,
            row_w - 0.24,
            0.23,
            title,
            size_pt=11.5,
            color=COLOR["ink"],
            bold=True,
        )
        add_text_box(
            slide,
            row_x + 0.10,
            cy + 0.27,
            row_w - 0.18,
            0.24,
            desc,
            size_pt=10,
            color=COLOR["muted"],
            valign=MSO_ANCHOR.MIDDLE,
        )


def build_training_optimization_pptx(
    output_path: Path,
    *,
    focal_image_path: Path = DEFAULT_FOCAL_IMAGE,
    page_number: int = 24,
) -> Path:
    """基于学术报告模板构建单页可编辑训练优化 PPTX，先写入临时目录再原子替换目标文件。"""
    prs, slide = open_template_slide(
        title="多目标联合损失与训练优化",
        page_number=page_number,
    )
    draw_problem_strip(slide)
    draw_four_loss_cards(slide, focal_image_path=focal_image_path)
    draw_bottom_panels(slide)

    return save_pptx_atomic(prs, output_path)


FOCAL_FIGURE_SIZE = (8.0, 5.6)
FOCAL_FIGURE_DPI = 130
FOCAL_GAMMAS = (0.5, 1.0, 1.2, 2.0)
FOCAL_COLORS = ("#7B8794", "#4E9A51", "#1C60CD", "#B84A62")
FOCAL_CE_COLOR = "#5F6368"
FOCAL_GRID_COLOR = "#EDEDED"
FOCAL_SPINE_COLOR = "#5F6368"
FOCAL_TICK_SIZE = 14
FOCAL_LABEL_SIZE = 15
FOCAL_LINE_WIDTH = 2.4

FOCAL_PROBABILITIES = np.linspace(0.001, 1.0, 600)


def _style_focal_plot(panel) -> None:
    panel.grid(True, color=FOCAL_GRID_COLOR, linewidth=1.0)
    for spine in panel.spines.values():
        spine.set_color(FOCAL_SPINE_COLOR)
        spine.set_linewidth(1.6)
    panel.tick_params(labelsize=FOCAL_TICK_SIZE, width=1.4, length=5)


def build_focal_loss_figure(out_dir: Path) -> Path:
    """绘制各 γ 的 focal loss 曲线与普通交叉熵的对比。"""
    figure, panel = plt.subplots(figsize=FOCAL_FIGURE_SIZE)
    cross_entropy = -np.log(FOCAL_PROBABILITIES)
    panel.plot(
        FOCAL_PROBABILITIES,
        cross_entropy,
        color=FOCAL_CE_COLOR,
        linewidth=FOCAL_LINE_WIDTH,
        linestyle="--",
        label="Cross entropy",
    )
    for gamma, color in zip(FOCAL_GAMMAS, FOCAL_COLORS):
        factor = np.power(1.0 - FOCAL_PROBABILITIES, gamma)
        panel.plot(
            FOCAL_PROBABILITIES,
            factor * cross_entropy,
            color=color,
            linewidth=FOCAL_LINE_WIDTH,
            label=f"Focal loss  γ={gamma:g}",
        )
    panel.set_xlabel("probability of true class  $p_t$", fontsize=FOCAL_LABEL_SIZE)
    panel.set_ylabel("loss", fontsize=FOCAL_LABEL_SIZE)
    panel.set_xlim(0.0, 1.0)
    panel.set_ylim(0.0, 4.0)
    panel.legend(fontsize=12, frameon=False)
    _style_focal_plot(panel)
    figure.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / DEFAULT_FOCAL_IMAGE.name
    figure.savefig(output_path, dpi=FOCAL_FIGURE_DPI, facecolor="white")
    plt.close(figure)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="生成训练优化单页可编辑 PPTX")
    parser.add_argument("--page-number", type=int, default=24, help="右下角页码")
    parser.add_argument("--suffix", default="", help="可选 ASCII 文件名后缀，如 v2")
    args = parser.parse_args()
    target = (
        DEFAULT_OUTPUT_PPTX.with_stem(f"{DEFAULT_OUTPUT_PPTX.stem}_{args.suffix}")
        if args.suffix
        else DEFAULT_OUTPUT_PPTX
    )
    with TemporaryDirectory(dir=LOSS_FIG_DIR) as directory:
        staged_dir = Path(directory)
        focal_image = build_focal_loss_figure(staged_dir)
        staged_pptx = build_training_optimization_pptx(
            staged_dir / target.name,
            focal_image_path=focal_image,
            page_number=args.page_number,
        )
        publish_files({DEFAULT_FOCAL_IMAGE: focal_image, target: staged_pptx})
    print("saved", DEFAULT_FOCAL_IMAGE)
    print("saved", target)


if __name__ == "__main__":
    main()
