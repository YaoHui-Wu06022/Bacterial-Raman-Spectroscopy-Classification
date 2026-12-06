"""BID 论文风格混淆矩阵、8 类经验用药映射与评估入口。"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.patches import Rectangle

from ramanv2.common.file_ops import read_json, write_text_atomic
from ramanv2.common.plotting import configure_matplotlib_fonts
from ramanv2.evaluation.independent_test import evaluate_test_set
from ramanv2.evaluation.metrics_report import (
    MAPPED_PARENT_DIR_NAME,
    write_mapped_parent_report,
)
from ramanv2.evaluation.model_eval import evaluate_model_run
from ramanv2.evaluation.result_text import build_result_summary
from ramanv2.experiments.run_context import (
    CONFUSION_MATRIX_FILE_NAME,
    METRICS_FILE_NAME,
    TEST_SAMPLE_CSV_NAME,
)
from ramanv2.experiments.run_manifest import ParentLabels


BID_TREATMENT_LEVEL_NAME = "treatment"
VAL_SAMPLE_CSV_NAME = "val_eval_results.csv"


@dataclass(frozen=True)
class BidClassBand:
    """一组连续菌株类别、对应经验用药组及论文配色。"""

    name: str
    treatment: str
    color: str
    classes: tuple[str, ...]


@dataclass(frozen=True)
class BidConfusionStyle:
    """BID 论文风格混淆矩阵的布局、配色与标注规格。"""

    bands: tuple[BidClassBand, ...]
    cell_background: str = "#FAF6E6"
    grid_color: str = "#404040"
    colormap: str = "YlGnBu"
    figure_size: tuple[float, float] = (10.2, 10.2)
    parent_figure_size: tuple[float, float] = (6.2, 6.2)
    main_strip_ratio: float = 0.142
    inset_strip_ratio: float = 0.118
    inset_grid_ratio: float = 0.242
    parent_strip_ratio: float = 0.225
    normalization: str = "row"
    percent_display_enable: bool = True
    show_zero_enable: bool = False
    include_treatment_inset_enable: bool = True
    count_font_size: float = 8.4
    band_font_size: float = 9.2
    inset_count_font_size: float = 9.0
    inset_band_font_size: float = 9.4
    group_box_linewidth: float = 4.2
    font_weight: str = "bold"


BID_CONFUSION_STYLE = BidConfusionStyle(
    bands=(
        BidClassBand(
            "Staphylococcus",
            "Vancomycin",
            "#D8F0F8",
            (
                "MRSA 1",
                "MRSA 2",
                "MSSA 1",
                "MSSA 2",
                "MSSA 3",
                "S. epidermidis",
                "S. lugdunensis",
            ),
        ),
        BidClassBand(
            "S. pneumoniae",
            "Ceftriaxone",
            "#C8D0F0",
            ("S. pneumoniae 1", "S. pneumoniae 2"),
        ),
        BidClassBand(
            "Streptococcus / E. faecalis",
            "Penicillin",
            "#D8A8E8",
            (
                "Group A Strep",
                "Group B Strep",
                "Group C Strep",
                "Group G Strep",
                "S. sanguinis",
                "E. faecalis 1",
                "E. faecalis 2",
            ),
        ),
        BidClassBand("E. faecium", "Daptomycin", "#D078A8", ("E. faecium",)),
        BidClassBand(
            "Enterobacterales",
            "Meropenem",
            "#B07058",
            (
                "E. coli 1",
                "E. coli 2",
                "K. pneumoniae 1",
                "K. pneumoniae 2",
                "K. aerogenes",
                "E. cloacae",
                "P. mirabilis",
                "S. marcescens",
            ),
        ),
        BidClassBand("S. enterica", "Ciprofloxacin", "#787020", ("S. enterica",)),
        BidClassBand(
            "Pseudomonas",
            "TZP",
            "#387020",
            ("P. aeruginosa 1", "P. aeruginosa 2"),
        ),
        BidClassBand(
            "Candida",
            "Caspofungin",
            "#102830",
            ("C. albicans", "C. glabrata"),
        ),
    ),
)


def build_bid_parent_labels(
    class_names: Sequence[str],
    style: BidConfusionStyle = BID_CONFUSION_STYLE,
) -> ParentLabels:
    """按 30 类模型输出顺序构造 8 类经验用药组 ``ParentLabels``。"""
    treatment_names = tuple(band.treatment for band in style.bands)
    class_to_treatment = {
        name: band_index
        for band_index, band in enumerate(style.bands)
        for name in band.classes
    }
    missing = [name for name in class_to_treatment if name not in class_names]
    extra = [name for name in class_names if name not in class_to_treatment]
    if missing or extra:
        raise ValueError(
            f"BID 样式类别与评估类别不一致：缺少 {missing}，多出 {extra}"
        )
    child_to_parent = tuple(class_to_treatment[str(name)] for name in class_names)
    return ParentLabels(
        level_name=BID_TREATMENT_LEVEL_NAME,
        class_names=treatment_names,
        child_to_parent=child_to_parent,
    )


def evaluate_bid_model_run(
    source_dir: Path | str,
    device: str | None = None,
    train_dir: Path | str | None = None,
    style: BidConfusionStyle = BID_CONFUSION_STYLE,
) -> Path:
    """评估 BID 验证集，生成 8 类用药 ``mapped_parent`` 报告并重绘论文风格混淆矩阵。"""
    result_dir = evaluate_model_run(
        source_dir,
        device,
        train_dir=train_dir,
    )
    write_bid_mapped_parent_report(result_dir, style, is_test_enable=False)
    write_bid_confusion_matrix(result_dir, style)
    return result_dir


def evaluate_bid_test_set(
    source_dir: Path | str,
    device: str | None = None,
    test_dir: Path | str | None = None,
    sample_limit: int | None = None,
    train_dir: Path | str | None = None,
    style: BidConfusionStyle = BID_CONFUSION_STYLE,
) -> dict[str, Any]:
    """评估 BID 独立测试集，生成 8 类用药 ``mapped_parent`` 报告并重绘论文风格混淆矩阵。"""
    report = evaluate_test_set(
        source_dir,
        device,
        test_dir,
        sample_limit,
        train_dir=train_dir,
    )
    parent_dir = write_bid_mapped_parent_report(
        report["result_dir"], style, is_test_enable=True
    )
    write_bid_confusion_matrix(report["result_dir"], style)
    report["mapped_parent_result_dir"] = str(parent_dir)
    return report


def write_bid_mapped_parent_report(
    result_dir: Path | str,
    style: BidConfusionStyle = BID_CONFUSION_STYLE,
    *,
    is_test_enable: bool | None = None,
) -> Path:
    """基于结果目录已有逐谱预测生成 8 类经验用药组 ``mapped_parent`` 评估报告与独立混淆矩阵。"""
    target_dir = Path(result_dir)
    metrics = read_json(target_dir / METRICS_FILE_NAME)
    class_names = [str(item["name"]) for item in metrics["classes"]]
    parent = build_bid_parent_labels(class_names, style)

    sample_name = _resolve_sample_csv_name(target_dir, is_test_enable=is_test_enable)
    test_mode_enable = (
        sample_name == TEST_SAMPLE_CSV_NAME
        if is_test_enable is None
        else is_test_enable
    )
    paths, labels, predictions = _read_sample_predictions(target_dir / sample_name)
    folders = (
        [_extract_folder_name(item) for item in paths] if test_mode_enable else None
    )

    parent_dir = write_mapped_parent_report(
        target_dir,
        parent,
        paths,
        labels,
        predictions,
        folders=folders,
        sample_name=sample_name,
    )
    parent_metrics = read_json(parent_dir / METRICS_FILE_NAME)
    write_text_atomic(
        parent_dir / "summary.txt",
        build_result_summary(
            parent_metrics,
            parent.level_name,
            "mapped_parent",
            title="上层用药组映射独立测试" if test_mode_enable else "上层用药组映射验证集",
        ),
    )
    parent_matrix = np.asarray(parent_metrics["matrix"], dtype=np.int64)
    _write_treatment_matrix_figure(
        parent_dir / CONFUSION_MATRIX_FILE_NAME,
        parent_matrix,
        style,
    )
    return parent_dir


def write_bid_confusion_matrix(
    result_dir: Path | str,
    style: BidConfusionStyle = BID_CONFUSION_STYLE,
) -> Path:
    """按 Ho et al. 2019 论文风格重绘 30 类混淆矩阵，并在右上角嵌入 8 类用药组插图。"""
    target_dir = Path(result_dir)
    metrics = read_json(target_dir / METRICS_FILE_NAME)
    class_names = [str(item["name"]) for item in metrics["classes"]]
    matrix = np.asarray(metrics["matrix"], dtype=np.int64)
    order = [name for band in style.bands for name in band.classes]
    missing = [name for name in order if name not in class_names]
    extra = [name for name in class_names if name not in order]
    if missing or extra:
        raise ValueError(
            f"BID 样式类别与评估类别不一致：缺少 {missing}，多出 {extra}"
        )
    indices = [class_names.index(name) for name in order]
    ordered = matrix[np.ix_(indices, indices)]
    treatment_matrix = _aggregate_treatment_matrix(ordered, style)
    path = target_dir / CONFUSION_MATRIX_FILE_NAME
    _write_matrix_figure(path, ordered, order, treatment_matrix, style)
    return path


def _resolve_sample_csv_name(
    result_dir: Path,
    *,
    is_test_enable: bool | None,
) -> str:
    """定位结果目录中的逐谱预测 CSV 文件名。"""
    candidates = (
        (TEST_SAMPLE_CSV_NAME, VAL_SAMPLE_CSV_NAME)
        if is_test_enable is not False
        else (VAL_SAMPLE_CSV_NAME, TEST_SAMPLE_CSV_NAME)
    )
    for name in candidates:
        if (result_dir / name).is_file():
            return name
    raise FileNotFoundError(
        f"结果目录缺少逐谱预测文件（{TEST_SAMPLE_CSV_NAME} / {VAL_SAMPLE_CSV_NAME}）：{result_dir}"
    )


def _read_sample_predictions(
    csv_path: Path,
) -> tuple[list[str], list[int], list[int]]:
    """读取逐谱评估 CSV 中的路径、真值与预测索引。"""
    paths: list[str] = []
    labels: list[int] = []
    predictions: list[int] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            paths.append(str(row["path"]))
            labels.append(int(row["label_true"]))
            predictions.append(int(row["label_pred"]))
    return paths, labels, predictions


def _extract_folder_name(path_text: str) -> str:
    """兼容 Windows 与 POSIX 路径，提取光谱所属目录名。"""
    return PurePosixPath(path_text.replace("\\", "/")).parent.name


def _aggregate_treatment_matrix(
    ordered_matrix: np.ndarray,
    style: BidConfusionStyle,
) -> np.ndarray:
    """将按论文顺序重排后的 30×30 计数矩阵聚合为 8×8 经验用药组计数矩阵。"""
    _, band_ranges = _band_layout(style)
    group_count = len(band_ranges)
    aggregated = np.zeros((group_count, group_count), dtype=np.int64)
    for row_group, (r0, r1) in enumerate(band_ranges):
        for col_group, (c0, c1) in enumerate(band_ranges):
            aggregated[row_group, col_group] = int(ordered_matrix[r0:r1, c0:c1].sum())
    return aggregated


def _write_matrix_figure(
    path: Path,
    matrix: np.ndarray,
    class_names: list[str],
    treatment_matrix: np.ndarray,
    style: BidConfusionStyle,
) -> None:
    """绘制 Ho et al. 2019 风格 30×30 主图（a）及可选右上角 8×8 用药组插图（b）。"""
    configure_matplotlib_fonts()
    with mpl.rc_context({"mathtext.fontset": "dejavusans"}):
        ratios = _normalized_matrix(matrix, style.normalization)
        band_ids, band_ranges = _band_layout(style)
        band_colors = [style.bands[band_id].color for band_id in band_ids]
        labels = [_format_species_label(name) for name in class_names]

        # 紧凑正方形画布：缩短类标签条并加大加粗字体，贴近 Ho et al. 2019 论文比例。
        strip = style.main_strip_ratio
        margin = 0.015
        size = 1.0 - 2 * margin - strip
        left = margin + strip
        bottom = margin

        figure = plt.figure(figsize=style.figure_size, facecolor="white")
        axis = figure.add_axes([left, bottom, size, size])
        top_axis = figure.add_axes([left, bottom + size, size, strip])
        left_axis = figure.add_axes([left - strip, bottom, strip, size])
        corner_axis = figure.add_axes([left - strip, bottom + size, strip, strip])

        _draw_matrix_grid(
            axis,
            matrix,
            ratios,
            style,
            font_size=style.count_font_size,
            grid_linewidth=0.5,
            outer_linewidth=1.2,
        )
        # 8 个经验用药组对角线彩色粗方框。
        for band_index, (start, stop) in enumerate(band_ranges):
            span = stop - start
            axis.add_patch(
                Rectangle(
                    (start, start),
                    span,
                    span,
                    fill=False,
                    edgecolor=style.bands[band_index].color,
                    linewidth=style.group_box_linewidth,
                    joinstyle="miter",
                    zorder=6,
                    clip_on=False,
                )
            )

        _draw_top_bands(
            top_axis,
            labels,
            band_colors,
            font_size=style.band_font_size,
            font_weight=style.font_weight,
            border_color=style.grid_color,
        )
        _draw_left_bands(
            left_axis,
            labels,
            band_colors,
            font_size=style.band_font_size,
            font_weight=style.font_weight,
            border_color=style.grid_color,
        )
        _draw_corner_labels(
            corner_axis,
            panel_label="a" if style.include_treatment_inset_enable else None,
            font_size=style.band_font_size + 0.6,
            panel_font_size=style.band_font_size + 5.2,
            font_weight=style.font_weight,
        )

        if style.include_treatment_inset_enable:
            _draw_treatment_inset(figure, treatment_matrix, style, left=left, bottom=bottom, size=size)

        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        plt.close(figure)


def _draw_treatment_inset(
    figure: plt.Figure,
    treatment_matrix: np.ndarray,
    style: BidConfusionStyle,
    *,
    left: float,
    bottom: float,
    size: float,
) -> None:
    """在 30×30 矩阵右上角稀疏区叠加带投影的 8×8 用药组混淆矩阵（b）。"""
    grid_size = style.inset_grid_ratio
    strip = style.inset_strip_ratio
    box_size = grid_size + strip
    inset_left = left + size - box_size - 0.008
    inset_bottom = bottom + size - box_size - 0.014

    # 柔和投影与不透明白底，遮盖下方 30×30 网格线。
    shadow_pad = 0.022
    shadow_axis = figure.add_axes(
        [
            inset_left - shadow_pad * 0.35,
            inset_bottom - shadow_pad,
            box_size + shadow_pad * 1.15,
            box_size + shadow_pad * 1.15,
        ],
        zorder=10,
    )
    shadow_axis.set_xlim(0, 1)
    shadow_axis.set_ylim(0, 1)
    shadow_axis.axis("off")
    shadow_x = (shadow_pad * 0.35) / (box_size + shadow_pad * 1.15)
    shadow_y = shadow_pad / (box_size + shadow_pad * 1.15)
    shadow_w = box_size / (box_size + shadow_pad * 1.15)
    shadow_h = box_size / (box_size + shadow_pad * 1.15)
    for step in range(8, 0, -1):
        delta = 0.0055 * step
        shadow_axis.add_patch(
            Rectangle(
                (shadow_x + delta * 0.85, shadow_y - delta),
                shadow_w + delta * 0.25,
                shadow_h + delta * 0.25,
                facecolor="black",
                edgecolor="none",
                alpha=0.045,
            )
        )
    shadow_axis.add_patch(
        Rectangle(
            (shadow_x, shadow_y),
            shadow_w,
            shadow_h,
            facecolor="white",
            edgecolor="#1A1A1A",
            linewidth=1.1,
        )
    )

    ratios = _normalized_matrix(treatment_matrix, style.normalization)
    treatment_labels = [band.treatment for band in style.bands]
    treatment_colors = [band.color for band in style.bands]

    b_grid = figure.add_axes([inset_left + strip, inset_bottom, grid_size, grid_size], zorder=12)
    b_top = figure.add_axes([inset_left + strip, inset_bottom + grid_size, grid_size, strip], zorder=12)
    b_left = figure.add_axes([inset_left, inset_bottom, strip, grid_size], zorder=12)
    b_corner = figure.add_axes([inset_left, inset_bottom + grid_size, strip, strip], zorder=12)

    _draw_matrix_grid(
        b_grid,
        treatment_matrix,
        ratios,
        style,
        font_size=style.inset_count_font_size,
        grid_linewidth=0.55,
        outer_linewidth=1.1,
    )
    _draw_top_bands(
        b_top,
        treatment_labels,
        treatment_colors,
        font_size=style.inset_band_font_size,
        font_weight=style.font_weight,
        border_color=style.grid_color,
    )
    _draw_left_bands(
        b_left,
        treatment_labels,
        treatment_colors,
        font_size=style.inset_band_font_size,
        font_weight=style.font_weight,
        border_color=style.grid_color,
    )
    _draw_corner_labels(
        b_corner,
        panel_label="b",
        font_size=style.inset_band_font_size + 0.4,
        panel_font_size=style.inset_band_font_size + 4.2,
        font_weight=style.font_weight,
    )


def _write_treatment_matrix_figure(
    path: Path,
    treatment_matrix: np.ndarray,
    style: BidConfusionStyle,
) -> None:
    """绘制 ``mapped_parent`` 目录下的独立 8×8 经验用药组混淆矩阵。"""
    configure_matplotlib_fonts()
    with mpl.rc_context({"mathtext.fontset": "dejavusans"}):
        ratios = _normalized_matrix(treatment_matrix, style.normalization)
        treatment_labels = [band.treatment for band in style.bands]
        treatment_colors = [band.color for band in style.bands]

        strip = style.parent_strip_ratio
        margin = 0.02
        size = 1.0 - 2 * margin - strip
        left = margin + strip
        bottom = margin

        figure = plt.figure(figsize=style.parent_figure_size, facecolor="white")
        axis = figure.add_axes([left, bottom, size, size])
        top_axis = figure.add_axes([left, bottom + size, size, strip])
        left_axis = figure.add_axes([left - strip, bottom, strip, size])
        corner_axis = figure.add_axes([left - strip, bottom + size, strip, strip])

        _draw_matrix_grid(
            axis,
            treatment_matrix,
            ratios,
            style,
            font_size=11.0,
            grid_linewidth=0.6,
            outer_linewidth=1.2,
        )
        _draw_top_bands(
            top_axis,
            treatment_labels,
            treatment_colors,
            font_size=11.0,
            font_weight=style.font_weight,
            border_color=style.grid_color,
        )
        _draw_left_bands(
            left_axis,
            treatment_labels,
            treatment_colors,
            font_size=11.0,
            font_weight=style.font_weight,
            border_color=style.grid_color,
        )
        _draw_corner_labels(
            corner_axis,
            panel_label=None,
            font_size=11.5,
            panel_font_size=14.0,
            font_weight=style.font_weight,
        )

        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        plt.close(figure)


def _draw_matrix_grid(
    axis,
    matrix: np.ndarray,
    ratios: np.ndarray,
    style: BidConfusionStyle,
    *,
    font_size: float,
    grid_linewidth: float,
    outer_linewidth: float,
) -> None:
    """在给定坐标系内绘制暖米色底 + YlGnBu 渐变的网格与标注数值。"""
    count = int(matrix.shape[0])
    for row in range(count):
        for col in range(count):
            value = int(matrix[row, col])
            ratio = float(ratios[row, col])
            facecolor = _cell_facecolor(value, ratio, style)
            axis.add_patch(
                Rectangle(
                    (col, row),
                    1,
                    1,
                    facecolor=facecolor,
                    edgecolor=style.grid_color,
                    linewidth=grid_linewidth,
                )
            )
            _write_cell_text(
                axis,
                row,
                col,
                value,
                ratio,
                facecolor,
                style,
                font_size=font_size,
            )

    axis.add_patch(
        Rectangle(
            (0, 0),
            count,
            count,
            fill=False,
            edgecolor="#1A1A1A",
            linewidth=outer_linewidth,
            zorder=5,
        )
    )
    axis.set_xlim(0, count)
    axis.set_ylim(count, 0)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def _normalized_matrix(matrix: np.ndarray, normalization: str) -> np.ndarray:
    """按行、列或总数归一化；零分母按 1 处理。"""
    if normalization == "row":
        divisor = matrix.sum(axis=1, keepdims=True)
    elif normalization == "col":
        divisor = matrix.sum(axis=0, keepdims=True)
    elif normalization == "total":
        divisor = np.asarray([[matrix.sum()]])
    else:
        raise ValueError(f"未知归一化方式：{normalization}")
    divisor = np.where(divisor == 0, 1, divisor)
    return matrix.astype(np.float64) / divisor


def _band_layout(
    style: BidConfusionStyle,
) -> tuple[list[int], list[tuple[int, int]]]:
    """返回每个类别的组索引与各组连续区间。"""
    band_ids: list[int] = []
    band_starts: list[tuple[int, int]] = []
    cursor = 0
    for band_id, band in enumerate(style.bands):
        band_ids.extend([band_id] * len(band.classes))
        band_starts.append((cursor, cursor + len(band.classes)))
        cursor += len(band.classes)
    return band_ids, band_starts


def _cell_facecolor(
    value: int,
    ratio: float,
    style: BidConfusionStyle,
) -> str:
    """零格及四舍五入为 0 的极小百分比格使用暖米色底，其余按比例走论文 YlGnBu 渐变。"""
    display_value = int(round(ratio * 100.0)) if style.percent_display_enable else value
    if value <= 0 or ratio <= 0.0 or (display_value == 0 and not style.show_zero_enable):
        return style.cell_background
    clamped = min(max(ratio, 0.0), 1.0)
    red, green, blue, _alpha = colormaps[style.colormap](clamped)
    return "#{:02X}{:02X}{:02X}".format(
        round(red * 255), round(green * 255), round(blue * 255)
    )


def _write_cell_text(
    axis,
    row: int,
    col: int,
    count: int,
    ratio: float,
    facecolor: str,
    style: BidConfusionStyle,
    *,
    font_size: float,
) -> None:
    """在格内写入百分比整数或计数；零值（及四舍五入为 0 的极小百分比）默认留空。"""
    display_value = int(round(ratio * 100.0)) if style.percent_display_enable else count
    if display_value == 0 and not style.show_zero_enable:
        return
    axis.text(
        col + 0.5,
        row + 0.5,
        str(display_value),
        ha="center",
        va="center",
        fontsize=font_size,
        fontweight=style.font_weight,
        color=_text_color(facecolor),
        zorder=4,
    )


def _draw_top_bands(
    axis,
    labels: Sequence[str],
    colors: Sequence[str],
    *,
    font_size: float,
    font_weight: str,
    border_color: str,
) -> None:
    """绘制顶部彩色类别条与加粗竖排标签（顶边开放，贴近论文样式）。"""
    axis.set_xlim(0, len(labels))
    axis.set_ylim(0, 1)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    for index, (label, color) in enumerate(zip(labels, colors)):
        axis.add_patch(
            Rectangle(
                (index, 0),
                1,
                1,
                facecolor=color,
                edgecolor="none",
            )
        )
        if index > 0:
            axis.axvline(index, color=border_color, linewidth=0.5, zorder=3)
        axis.text(
            index + 0.5,
            0.05,
            label,
            rotation=90,
            ha="center",
            va="bottom",
            fontsize=font_size,
            fontweight=font_weight,
            color=_text_color(color),
        )
    axis.axvline(0, color="#1A1A1A", linewidth=0.9, zorder=5)
    axis.axvline(len(labels), color="#1A1A1A", linewidth=0.9, zorder=5)
    axis.axhline(0, color="#1A1A1A", linewidth=0.9, zorder=5)


def _draw_left_bands(
    axis,
    labels: Sequence[str],
    colors: Sequence[str],
    *,
    font_size: float,
    font_weight: str,
    border_color: str,
) -> None:
    """绘制左侧彩色类别条与加粗横排标签（左边开放，贴近论文样式）。"""
    axis.set_xlim(0, 1)
    axis.set_ylim(len(labels), 0)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    for index, (label, color) in enumerate(zip(labels, colors)):
        axis.add_patch(
            Rectangle(
                (0, index),
                1,
                1,
                facecolor=color,
                edgecolor="none",
            )
        )
        if index > 0:
            axis.axhline(index, color=border_color, linewidth=0.5, zorder=3)
        axis.text(
            0.94,
            index + 0.5,
            label,
            ha="right",
            va="center",
            fontsize=font_size,
            fontweight=font_weight,
            color=_text_color(color),
        )
    axis.axhline(0, color="#1A1A1A", linewidth=0.9, zorder=5)
    axis.axhline(len(labels), color="#1A1A1A", linewidth=0.9, zorder=5)
    axis.axvline(1, color="#1A1A1A", linewidth=0.9, zorder=5)


def _draw_corner_labels(
    axis,
    *,
    panel_label: str | None,
    font_size: float,
    panel_font_size: float,
    font_weight: str,
) -> None:
    """绘制左上角加粗 True / Predicted 轴标与可选 a / b 面板角标。"""
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_facecolor("white")
    for spine in axis.spines.values():
        spine.set_visible(False)
    if panel_label:
        axis.text(
            0.05,
            0.95,
            panel_label,
            ha="left",
            va="top",
            fontsize=panel_font_size,
            fontweight="bold",
            color="#111111",
        )
    axis.text(
        0.74,
        0.04,
        "True",
        ha="right",
        va="bottom",
        fontsize=font_size,
        fontweight=font_weight,
        color="#111111",
    )
    axis.text(
        0.95,
        0.16,
        "Predicted",
        rotation=90,
        ha="right",
        va="bottom",
        fontsize=font_size,
        fontweight=font_weight,
        color="#111111",
    )


def _format_species_label(name: str) -> str:
    """按生物学排版规范将拉丁学名转为粗斜体，缩写与菌株编号保持粗正体。"""
    if name.startswith("Group ") and name.endswith(" Strep"):
        prefix = name[: -len("Strep")]
        return rf"{prefix}$\mathbfit{{Strep.}}$"
    if "." not in name:
        return name
    parts = name.split()
    if parts[-1].isdigit():
        scientific = r"\ ".join(parts[:-1])
        return rf"$\mathbfit{{{scientific}}}$ {parts[-1]}"
    scientific = r"\ ".join(parts)
    return rf"$\mathbfit{{{scientific}}}$"


def _text_color(color: str) -> str:
    """按底色亮度选择黑字或白字。"""
    red, green, blue = _hex_to_rgb(color)
    luminance = 0.299 * red + 0.587 * green + 0.114 * blue
    return "white" if luminance < 135 else "black"


def _hex_to_rgb(color: str) -> tuple[int, int, int]:
    """把 #RRGGBB 转为 RGB 三元组。"""
    text = color.lstrip("#")
    return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)


__all__ = [
    "BID_CONFUSION_STYLE",
    "BID_TREATMENT_LEVEL_NAME",
    "BidClassBand",
    "BidConfusionStyle",
    "build_bid_parent_labels",
    "evaluate_bid_model_run",
    "evaluate_bid_test_set",
    "write_bid_confusion_matrix",
    "write_bid_mapped_parent_report",
]
