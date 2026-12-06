"""analysis 图、CSV、日志与多任务聚合产物写入。"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

from ramanv2.analysis.mean_band_importance import compute_mean_band_importance, write_mean_band_importance_plot
from ramanv2.common.plotting import add_bad_band_spans, configure_matplotlib_fonts, shorten_class_names
from ramanv2.spectra.normalize import normalize_spectrum
from ramanv2.spectra.axis import estimate_gap_indices
from ramanv2.spectra.bad_bands import normalize_bad_bands


configure_matplotlib_fonts()


def save_task_reports(
    figure_dir: Path,
    class_names: tuple[str, ...],
    channel: np.ndarray,
    band: np.ndarray,
    sample_counts: np.ndarray,
    mean_spectra: np.ndarray,
    layer_scores: dict[str, float],
    channel_names: tuple[str, ...],
    wavenumbers: np.ndarray,
    bad_bands,
    row_norm: str,
    separate_class_plots_enable: bool,
) -> None:
    """写入一个模型任务的通道、层和类别波段产物。"""
    sampled = sample_counts > 0
    class_names = tuple(name for name, has_samples in zip(class_names, sampled) if has_samples)
    band = normalize_band_importance(band[sampled], row_norm)
    x_label = "Wavenumber (cm$^{-1}$)"
    if len(wavenumbers) != band.shape[1]:
        wavenumbers = np.arange(band.shape[1])
        bad_bands = ()
        x_label = "Band index"
    write_channel_importance_plot(
        figure_dir / "channel_importance_IG.png",
        channel_names,
        channel,
    )
    write_layer_attribution_plot(
        figure_dir / "layer_importance.png",
        tuple(layer_scores),
        tuple(layer_scores.values()),
    )
    write_band_csv(
        figure_dir / "band_importance_per_class.csv",
        class_names,
        band,
        wavenumbers,
    )
    write_band_heatmap(
        figure_dir / "band_importance_heatmap.png",
        class_names,
        band,
        wavenumbers,
    )
    summary = compute_mean_band_importance(wavenumbers, band)
    write_mean_band_importance_plot(
        figure_dir / "mean_band_importance.png",
        wavenumbers,
        summary,
        x_label=x_label,
    )
    if separate_class_plots_enable:
        save_class_band_heatmaps(
            figure_dir,
            "band_importance_heatmap",
            class_names,
            band,
            mean_spectra[sampled],
            wavenumbers,
            bad_bands,
        )


def write_channel_importance_plot(
    output_path: Path,
    channel_names: tuple[str, ...],
    values: np.ndarray,
) -> None:
    """保存输入通道相对归因柱状图。"""
    figure, axis = plt.subplots(figsize=(4.5, 4))
    names = channel_names[: len(values)]
    colors = plt.cm.tab10(np.linspace(0, 1, len(names)))
    positions = np.arange(len(names)) * 0.55
    axis.bar(positions, values, color=colors, width=0.24)
    axis.set_xticks(positions, names)
    axis.set_xlim(positions[0] - 0.24, positions[-1] + 0.24)
    axis.set_title("Input Channel Contribution (IG)")
    axis.set_ylabel("Relative Importance")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def write_layer_attribution_plot(
    output_path: Path,
    names: tuple[str, ...],
    values: tuple[float, ...],
) -> None:
    """保存 activation × gradient 的层归因柱状图。"""
    width = max(10.0, len(names) * 0.45)
    figure, axis = plt.subplots(figsize=(width, 5.5 if len(names) > 16 else 5.0))
    axis.bar(names, values)
    axis.set_ylabel("Layer Importance (Normalized |A × G|)")
    axis.tick_params(axis="x", rotation=60)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def write_band_csv(
    output_path: Path,
    class_names,
    values: np.ndarray,
    wavenumbers: np.ndarray,
) -> None:
    """以类别、波段索引、波数和归因值保存已归一化的逐点 IG 结果。"""
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "band_index", "wavenumber", "importance"])
        for name, row in zip(class_names, values):
            writer.writerows(
                (name, index, float(wavenumbers[index]), float(value))
                for index, value in enumerate(row)
            )


def normalize_band_importance(values: np.ndarray, row_norm: str) -> np.ndarray:
    """按每个类别行归一化波段归因，用于图和 CSV 的一致输出。"""
    normalized = values.copy()
    if row_norm == "max":
        normalized /= np.maximum(normalized.max(axis=1, keepdims=True), 1e-8)
    elif row_norm == "sum":
        normalized /= np.maximum(normalized.sum(axis=1, keepdims=True), 1e-8)
    elif row_norm != "none":
        raise ValueError(f"未知的 row_norm：{row_norm}")
    return normalized


def write_band_heatmap(
    output_path: Path,
    class_names,
    values: np.ndarray,
    wavenumbers: np.ndarray,
) -> None:
    """以类别为行、波数为列的归因热图，便于横向比较各类关注的波段。"""
    figure, axis = plt.subplots(figsize=(8, max(2.4, 0.24 * (len(class_names) + 1))))
    image = axis.imshow(
        values,
        aspect="auto",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    axis.set_yticks(
        np.arange(len(class_names)),
        shorten_class_names(tuple(class_names)),
        fontsize=8,
    )
    tick_indices = np.linspace(0, len(wavenumbers) - 1, 6, dtype=int)
    axis.set_xticks(tick_indices, [f"{wavenumbers[index]:.0f}" for index in tick_indices])
    axis.set_xlabel("Wavenumber")
    colorbar = figure.colorbar(image, ax=axis, fraction=0.02, pad=0.02)
    colorbar.set_label("Importance (normalized)")
    colorbar.ax.tick_params(labelsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=450)
    plt.close(figure)


def save_class_band_heatmaps(
    figure_dir: Path,
    file_prefix: str,
    class_names,
    values: np.ndarray,
    mean_spectra: np.ndarray,
    wavenumbers: np.ndarray,
    bad_bands,
) -> None:
    """按类别保存带波数轴、坏区和颜色归因填充的单谱图，复用画布避免重复布局开销。"""
    entries = list(zip(class_names, values, mean_spectra))
    if not entries:
        return
    canvas = _create_class_band_canvas(wavenumbers, bad_bands)
    try:
        for class_name, row, spectrum in entries:
            output_path = figure_dir / f"{file_prefix}__{_build_class_plot_name(class_name)}.png"
            _render_class_band_canvas(canvas, output_path, class_name, row, spectrum)
    finally:
        plt.close(canvas["figure"])


def write_class_band_heatmap(
    output_path: Path,
    class_name: str,
    importance: np.ndarray,
    mean_spectrum: np.ndarray,
    wavenumbers: np.ndarray,
    bad_bands,
) -> None:
    """保存单类别的平均光谱和 Integrated Gradients 波段填充图。"""
    canvas = _create_class_band_canvas(wavenumbers, bad_bands)
    try:
        _render_class_band_canvas(canvas, output_path, class_name, importance, mean_spectrum)
    finally:
        plt.close(canvas["figure"])


def _create_class_band_canvas(wavenumbers: np.ndarray, bad_bands) -> dict:
    """初始化单类波段归因图的公共画布、色条与分段曲线句柄。"""
    wn = np.asarray(wavenumbers, dtype=np.float64)
    gap_indices = estimate_gap_indices(wn)
    segments = _build_valid_segments(len(wn), gap_indices)
    valid_mask = np.ones(max(len(wn) - 1, 0), dtype=bool)
    for gap_index in gap_indices:
        if 0 <= gap_index < valid_mask.size:
            valid_mask[gap_index] = False
    valid_indices = np.flatnonzero(valid_mask)

    figure, axis = plt.subplots(figsize=(12, 4.5))
    add_bad_band_spans(axis, normalize_bad_bands(bad_bands), alpha=0.15, zorder=0)
    collection = PolyCollection([], facecolors=[], edgecolors="none", alpha=0.9)
    axis.add_collection(collection)
    lines = [
        axis.plot(wn[start:end], np.zeros(end - start, dtype=np.float64), color="#1f1f1f", linewidth=1.0)[0]
        for start, end in segments
    ]
    axis.set_xlim(wn[0], wn[-1])
    axis.set_ylim(-0.05, 0.85)
    tick_indices = np.linspace(0, len(wn) - 1, 6, dtype=int)
    axis.set_xticks(wn[tick_indices])
    axis.set_xticklabels([f"{wn[index]:.0f}" for index in tick_indices])
    axis.set_xlabel("Wavenumber")
    color_map = plt.get_cmap("Blues")
    scalar_map = plt.cm.ScalarMappable(
        cmap=color_map,
        norm=plt.Normalize(vmin=0.0, vmax=1.0),
    )
    scalar_map.set_array([])
    colorbar = figure.colorbar(
        scalar_map,
        ax=axis,
        fraction=0.018,
        pad=0.025,
        aspect=35,
        label="Importance (normalized)",
    )
    colorbar.ax.tick_params(labelsize=8)
    figure.subplots_adjust(left=0.075, right=0.94, top=0.90, bottom=0.16)
    return {
        "figure": figure,
        "axis": axis,
        "wavenumbers": wn,
        "valid_indices": valid_indices,
        "segments": segments,
        "collection": collection,
        "lines": lines,
        "color_map": color_map,
    }


def _render_class_band_canvas(
    canvas: dict,
    output_path: Path,
    class_name: str,
    importance: np.ndarray,
    mean_spectrum: np.ndarray,
) -> None:
    """原地更新单类光谱与归因多边形并输出 PNG。"""
    wn = canvas["wavenumbers"]
    if len(importance) != len(mean_spectrum) or len(importance) != len(wn):
        raise ValueError("波段归因、平均光谱与波数轴长度必须一致")
    display_name = shorten_class_names((class_name,))[0]
    normalized_spectrum = (
        np.zeros_like(mean_spectrum, dtype=np.float64)
        if np.ptp(mean_spectrum) < 1e-8
        else np.asarray(normalize_spectrum(mean_spectrum, "minmax", eps=1e-8), dtype=np.float64)
    )
    scaled_spectrum = normalized_spectrum * 0.8
    valid_indices = canvas["valid_indices"]
    if valid_indices.size > 0:
        x0 = wn[valid_indices]
        x1 = wn[valid_indices + 1]
        y0 = scaled_spectrum[valid_indices]
        y1 = scaled_spectrum[valid_indices + 1]
        zeros = np.zeros_like(x0)
        polygons = np.stack(
            (
                np.column_stack((x0, zeros)),
                np.column_stack((x0, y0)),
                np.column_stack((x1, y1)),
                np.column_stack((x1, zeros)),
            ),
            axis=1,
        )
        mid_importance = np.clip((importance[valid_indices] + importance[valid_indices + 1]) * 0.5, 0.0, 1.0)
        canvas["collection"].set_verts(polygons)
        canvas["collection"].set_facecolor(canvas["color_map"](mid_importance))
    for line, (start, end) in zip(canvas["lines"], canvas["segments"]):
        line.set_ydata(scaled_spectrum[start:end])
    canvas["axis"].set_title(f"Band Importance - {display_name}")
    canvas["figure"].savefig(output_path, dpi=300)


def _build_class_plot_name(class_name: str) -> str:
    """将层级类别名转为稳定的单图文件名片段。"""
    parts = str(class_name).replace("\\", "/").split("/")
    return "__".join(part for part in parts if part)


def _build_valid_segments(length: int, gap_indices: list[int]) -> list[tuple[int, int]]:
    """返回跳过坏区后的有效波段切片区间。"""
    segments: list[tuple[int, int]] = []
    start = 0
    for gap_index in gap_indices:
        end = gap_index + 1
        if end - start > 1:
            segments.append((start, end))
        start = end
    if length - start > 1:
        segments.append((start, length))
    return segments
