"""从病原菌 init 数据随机抽 10 条光谱，分别用多项式、AsLS、SNIP、滚动球估计基线。"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ramanv2.data.arc_data import read_arc_data  # noqa: E402
from ramanv2.spectra.bad_bands import build_valid_mask  # noqa: E402
from ramanv2.spectra.preprocess import estimate_baseline  # noqa: E402

DATASET_DIR = REPO_ROOT / "dataset" / "病原菌" / "init"
OUTPUT_DIR = REPO_ROOT / "output" / "baseline_inspection" / "random10"
SAMPLE_COUNT = 10
SAMPLE_SEED = 42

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
    length = values.size
    span = max(float(values.max()) - values.min(), 1e-12)
    vertical = float(vertical_fraction) * span
    offsets = range(-int(radius), int(radius) + 1)
    heights = [
        vertical * np.sqrt(max(1.0 - (offset / float(radius)) ** 2, 0.0)) for offset in offsets
    ]
    eroded = np.full(length, np.inf)
    for offset, height in zip(offsets, heights):
        shifted = np.full(length, np.inf)
        if offset >= 0:
            shifted[: length - offset] = values[offset:] - height
        else:
            shifted[-offset:] = values[: length + offset] - height
        eroded = np.minimum(eroded, shifted)
    opened = np.full(length, -np.inf)
    for offset, height in zip(offsets, heights):
        shifted = np.full(length, -np.inf)
        if offset >= 0:
            shifted[: length - offset] = eroded[offset:] + height
        else:
            shifted[-offset:] = eroded[: length + offset] + height
        opened = np.maximum(opened, shifted)
    return opened


def bridge_bad_bands(values, valid_mask):
    """坏段用两端线性桥接，避免尖峰把几何类基线拉偏；AsLS/多项式仍按掩码降权。"""
    fitted = values.copy()
    if (~valid_mask).any():
        index = np.arange(values.size)
        fitted[~valid_mask] = np.interp(index[~valid_mask], index[valid_mask], fitted[valid_mask])
    return fitted


def sample_spectra(count, seed):
    """在所有 init 光谱中按固定种子均匀抽样，返回排序后的路径列表。"""
    paths = sorted(DATASET_DIR.rglob("*.arc_data"))
    if len(paths) < count:
        raise ValueError(f"init 光谱数 {len(paths)} 少于抽样数 {count}")
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(paths), size=count, replace=False)
    return [paths[index] for index in sorted(picked)]


def compute_baseline(method, fit_input, valid_mask):
    """按方法名计算基线：前三种走包内 estimate_baseline，几何类走本脚本实现。"""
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
    """绘制单条光谱与各方法的拟合基线；图例只保留方法名。"""
    wavenumbers, intensity = read_arc_data(sample_path)
    values = intensity.astype(np.float64)
    valid_mask = build_valid_mask(wavenumbers, BAD_BANDS)
    fit_input = bridge_bad_bands(values, valid_mask)

    figure, panel = plt.subplots(figsize=FIGURE_SIZE)
    spectrum_display = np.where(valid_mask, values, np.nan)
    panel.plot(wavenumbers, spectrum_display, color=RAW_COLOR, linewidth=RAW_WIDTH)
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
    panel.set_ylabel("intensity", fontsize=LABEL_SIZE)
    panel.legend(fontsize=TICK_SIZE, frameon=False)
    panel.grid(True, color=GRID_COLOR, linewidth=0.8)
    panel.tick_params(labelsize=TICK_SIZE)
    for spine in panel.spines.values():
        spine.set_color("#5F6368")
        spine.set_linewidth(1.2)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=FIGURE_DPI, facecolor="white")
    plt.close(figure)
    return output_path


def main():
    samples = sample_spectra(SAMPLE_COUNT, SAMPLE_SEED)
    print(f"seed={SAMPLE_SEED} count={SAMPLE_COUNT} dataset={DATASET_DIR}")
    for index, sample_path in enumerate(samples, start=1):
        genus, folder = sample_path.relative_to(DATASET_DIR).parts[:2]
        name = f"{index:02d}_{genus}_{folder}_{sample_path.stem}.png"
        target = build_figure(sample_path, OUTPUT_DIR / name)
        print(f"{index:02d} {sample_path.relative_to(DATASET_DIR)} -> {target}")


if __name__ == "__main__":
    main()