"""汇总并绘制逐类波段归因。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

from ramanv2.common.plotting import add_bad_band_spans
from ramanv2.spectra.axis import estimate_gap_indices


@dataclass(frozen=True)
class MeanBandImportance:
    """等权类别均值、四分位区间与连续波段内的峰。"""

    mean: np.ndarray
    q25: np.ndarray
    q75: np.ndarray
    segments: tuple[slice, ...]
    peaks: np.ndarray
    prominences: np.ndarray


def compute_mean_band_importance(
    wavenumbers: np.ndarray,
    values: np.ndarray,
) -> MeanBandImportance:
    """汇总已归一化的类别行，独立检测每个连续波段内的峰。"""
    mean = values.mean(axis=0)
    q25, q75 = np.percentile(values, [25, 75], axis=0)
    boundaries = [0, *(index + 1 for index in estimate_gap_indices(wavenumbers)), len(wavenumbers)]
    segments = tuple(slice(start, stop) for start, stop in zip(boundaries, boundaries[1:]))
    peaks, prominences = [], []
    for segment in segments:
        indices, properties = find_peaks(mean[segment], prominence=0.02, distance=12)
        peaks.append(indices + segment.start)
        prominences.append(properties["prominences"])
    return MeanBandImportance(mean, q25, q75, segments, np.concatenate(peaks), np.concatenate(prominences))


def write_mean_band_importance_plot(
    output_path: Path,
    wavenumbers: np.ndarray,
    summary: MeanBandImportance,
    *,
    x_label: str = "Wavenumber (cm$^{-1}$)",
) -> None:
    """输出跨类均值和 IQR，断开坏区并标注主要归因峰。"""
    figure, axis = plt.subplots(figsize=(12, 4.6))
    gaps = [(wavenumbers[segment.stop - 1], wavenumbers[segment.stop]) for segment in summary.segments[:-1]]
    add_bad_band_spans(axis, gaps, alpha=0.15, zorder=0)
    for segment in summary.segments:
        x = wavenumbers[segment]
        axis.fill_between(
            x, summary.q25[segment], summary.q75[segment],
            color="#4C72B0", alpha=0.18, linewidth=0,
            label="IQR" if segment.start == 0 else None,
        )
        axis.plot(
            x, summary.mean[segment], color="#4C72B0", lw=1.6,
            label="Mean" if segment.start == 0 else None,
        )
    for index, prominence in zip(summary.peaks, summary.prominences):
        if summary.mean[index] < 0.20 or prominence < 0.10:
            continue
        x, y = wavenumbers[index], summary.mean[index]
        axis.scatter(x, y, s=18, color="#C44E52", zorder=4)
        axis.annotate(
            f"{x:.0f}", (x, y), textcoords="offset points", xytext=(0, 7),
            ha="center", fontsize=7, color="#333333",
        )
    if len(wavenumbers) > 1:
        axis.set_xlim(wavenumbers[0], wavenumbers[-1])
    ticks = np.arange(np.ceil(wavenumbers[0] / 200) * 200, wavenumbers[-1] + 1, 200)
    if len(ticks) > 1:
        axis.set_xticks(ticks)
    axis.set_ylim(0, max(0.80, float(summary.q75.max()) * 1.08, float(summary.mean.max()) * 1.12))
    axis.set_xlabel(x_label)
    axis.set_ylabel("Mean band importance")
    axis.grid(axis="y", alpha=0.2, linewidth=0.6)
    axis.legend(frameon=False, fontsize=8, loc="upper right")
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
