"""生成 PPT 用的多方法基线对比图和多谱基线拟合图。"""

from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import grey_dilation, grey_erosion

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ramanv2.common.file_ops import publish_files  # noqa: E402
from ramanv2.common.plotting import save_figure  # noqa: E402
from ramanv2.core.config import resolve_build_config  # noqa: E402
from ramanv2.data.arc_data import read_arc_data  # noqa: E402
from ramanv2.spectra.bad_bands import build_valid_mask  # noqa: E402
from ramanv2.spectra.preprocess import estimate_baseline, fit_baseline_spectrum  # noqa: E402

DATASET_DIR = REPO_ROOT / "dataset" / "病原菌" / "init"
# 这条谱同时呈现低波数段的宽背景与中高波数的峰群，适合比较拟合差异。
SAMPLE_PATH = DATASET_DIR / "Escherichia" / "EC20240511_01" / "cell19_Area01_000.arc_data"
OUTPUT_PATH = REPO_ROOT / "output" / "ppt_fig" / "基线对比" / "baseline_comparison.png"
FIT_SAMPLE_PATHS = (
    SAMPLE_PATH,
    DATASET_DIR / "Klebsiella" / "KP20240511_01" / "cell8_Area01_000.arc_data",
    DATASET_DIR / "Staphylococcus" / "SCA20240108_01" / "cell13_Area01_000.arc_data",
)

BAD_BANDS = ((900.0, 940.0),)
BASELINE_LAMBDA = 1e5
BASELINE_P = 0.01
BASELINE_ITERATIONS = 15
SNIP_HALF_WIDTH = 40
BALL_RADIUS = 160
BALL_VERTICAL_FRACTION = 0.5

X_LIMITS = (200.0, 2000.0)
FIGURE_SIZE = (11.0, 6.0)
FIGURE_DPI = 140
FIT_FIGURE_SIZE = (13.5, 4.2)
FIT_FIGURE_DPI = 130
FIT_TEXT_SIZE = 10
RAW_COLOR = "#4C72B0"
RAW_WIDTH = 1.0
METHODS = (
    ("Polynomial", "poly", "#B84A62"),
    ("SNIP", "snip", "#7B52AB"),
    ("Rolling ball", "ball", "#2F8F9D"),
    ("AsLS", "asls", "#4E9A51"),
    ("airPLS", "airpls", "#E08214"),
)
METHOD_WIDTH = 2.0
GRID_COLOR = "#EDEDED"
BAD_BAND_COLOR = "#D9D9D9"
TICK_SIZE = 12
LABEL_SIZE = 13


def lls_forward(values):
    """SNIP 使用的 LLS 变换，压缩动态范围并稳定方差。"""
    return np.log(np.log(np.sqrt(np.abs(values) + 1.0) + 1.0) + 1.0)


def lls_inverse(values):
    return (np.exp(np.exp(values) - 1.0) - 1.0) ** 2 - 1.0


def snip_baseline(spectrum, half_width):
    """SNIP：窗口 p 从 half_width 递减到 1，反复用半邻域均值削顶。"""
    working = lls_forward(np.asarray(spectrum, dtype=np.float64))
    for p in range(int(half_width), 0, -1):
        left = np.empty_like(working)
        right = np.empty_like(working)
        left[:p] = working[0]
        left[p:] = working[:-p]
        right[-p:] = working[-1]
        right[:-p] = working[p:]
        working = np.minimum(working, 0.5 * (left + right))
    return lls_inverse(working)


def rolling_ball_baseline(spectrum, radius, vertical_fraction):
    """滚动球：椭圆结构元灰度开运算（先腐蚀后膨胀），横向半径按点数、纵向按强度跨度比例。"""
    values = np.asarray(spectrum, dtype=np.float64)
    span = max(float(values.max()) - values.min(), 1e-12)
    vertical = float(vertical_fraction) * span
    offsets = np.arange(-int(radius), int(radius) + 1, dtype=np.float64)
    heights = vertical * np.sqrt(np.maximum(1.0 - (offsets / radius) ** 2, 0.0))
    eroded = grey_erosion(values, structure=heights, mode="constant", cval=np.inf)
    return grey_dilation(eroded, structure=heights, mode="constant", cval=-np.inf)


def bridge_bad_bands(values, valid_mask):
    """坏段用两端线性桥接，避免尖峰把几何类基线拉偏；AsLS/多项式仍按掩码降权。"""
    fitted = values.copy()
    if (~valid_mask).any():
        index = np.arange(values.size)
        fitted[~valid_mask] = np.interp(index[~valid_mask], index[valid_mask], fitted[valid_mask])
    return fitted


def compute_baseline(method, fit_input, valid_mask):
    """使用多方法对比图的参数拟合一条基线。"""
    if method in {"poly", "asls", "airpls"}:
        return estimate_baseline(
            fit_input,
            method=method,
            lam=BASELINE_LAMBDA,
            p=BASELINE_P,
            niter=BASELINE_ITERATIONS,
            valid_mask=valid_mask,
        )
    if method == "snip":
        return snip_baseline(fit_input, SNIP_HALF_WIDTH)
    if method == "ball":
        return rolling_ball_baseline(fit_input, BALL_RADIUS, BALL_VERTICAL_FRACTION)
    raise ValueError(f"Unknown baseline method: {method}")


def build_figure(sample_path, output_path):
    """在同一坐标轴叠绘原谱与各方法的拟合基线。"""
    wavenumbers, intensity = read_arc_data(sample_path)
    values = intensity.astype(np.float64)
    valid_mask = build_valid_mask(wavenumbers, BAD_BANDS)
    fit_input = bridge_bad_bands(values, valid_mask)

    figure, panel = plt.subplots(figsize=FIGURE_SIZE)
    spectrum_display = np.where(valid_mask, values, np.nan)
    panel.plot(wavenumbers, spectrum_display, color=RAW_COLOR, linewidth=RAW_WIDTH, label="Raw spectrum")
    for label, method, color in METHODS:
        baseline = compute_baseline(method, fit_input, valid_mask)
        display = np.where(valid_mask, baseline, np.nan)
        panel.plot(wavenumbers, display, color=color, linewidth=METHOD_WIDTH, label=label)
    for band_min, band_max in BAD_BANDS:
        panel.axvspan(band_min, band_max, color=BAD_BAND_COLOR, zorder=0)
    panel.set_xlim(
        max(X_LIMITS[0], float(wavenumbers.min())),
        min(X_LIMITS[1], float(wavenumbers.max())),
    )
    panel.set_xlabel("Raman shift (cm$^{-1}$)", fontsize=LABEL_SIZE)
    panel.set_ylabel("Intensity", fontsize=LABEL_SIZE)
    panel.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=6,
        columnspacing=1.1, fontsize=TICK_SIZE, frameon=False,
    )
    panel.grid(True, color=GRID_COLOR, linewidth=0.8)
    panel.tick_params(labelsize=TICK_SIZE)
    for spine in panel.spines.values():
        spine.set_color("#5F6368")
        spine.set_linewidth(1.2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(figure, output_path, dpi=FIGURE_DPI)
    return output_path


def build_fit_examples_figure(output_path, config):
    """并排展示不同实测谱及用当前配置拟合的基线。"""
    fit_min, fit_max = config.baseline_fit_min, config.baseline_fit_max
    figure, panels = plt.subplots(1, len(FIT_SAMPLE_PATHS), sharex=True, figsize=FIT_FIGURE_SIZE)
    for panel, sample_path in zip(panels, FIT_SAMPLE_PATHS):
        wavenumbers, intensity = read_arc_data(sample_path)
        axis, _, baseline = fit_baseline_spectrum(
            wavenumbers,
            intensity,
            bad_bands=(),
            baseline_fit_min=fit_min,
            baseline_fit_max=fit_max,
            baseline_lam=config.baseline_lam,
            baseline_asls_p=config.baseline_asls_p,
            baseline_max_iter=config.baseline_max_iter,
            baseline_method=config.baseline_method,
        )
        fit_mask = (wavenumbers >= fit_min) & (wavenumbers <= fit_max)
        panel.plot(axis, intensity[fit_mask], color=RAW_COLOR, linewidth=RAW_WIDTH)
        panel.plot(axis, baseline, color="#E08214", linewidth=METHOD_WIDTH)
        panel.set_xlabel("Raman shift (cm$^{-1}$)", fontsize=FIT_TEXT_SIZE)
        panel.set_xlim(fit_min, fit_max)
        panel.grid(True, color=GRID_COLOR, linewidth=0.8)
        panel.tick_params(labelsize=FIT_TEXT_SIZE)
    panels[0].set_ylabel("Intensity", fontsize=FIT_TEXT_SIZE)
    save_figure(figure, output_path, dpi=FIT_FIGURE_DPI)
    return output_path


def main():
    config = resolve_build_config()
    fit_output_path = OUTPUT_PATH.with_name(f"{config.baseline_method.lower()}_baseline_examples.png")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT_PATH.parent) as temporary:
        staging = Path(temporary)
        outputs = {
            OUTPUT_PATH: build_figure(SAMPLE_PATH, staging / OUTPUT_PATH.name),
            fit_output_path: build_fit_examples_figure(staging / fit_output_path.name, config),
        }
        publish_files(outputs)
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
