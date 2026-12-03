"""跨菌属平均波段归因图。

修改 ANALYSIS_DIR 后直接运行：
    python tools/cross_genus_band_importance.py

输出写到 ANALYSIS_DIR/figures：
- cross_genus_mean_band_importance.png
- cross_genus_mean_band_importance.csv
- cross_genus_top_peaks.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ramanv2.common.plotting import configure_matplotlib_fonts  # noqa: E402
from ramanv2.analysis.mean_band_importance import (  # noqa: E402
    compute_mean_band_importance,
    write_mean_band_importance_plot,
)


ANALYSIS_DIR = (
    REPO_ROOT
    / "output"
    / "病原菌"
    / "400-1800区间"
    / "20261117_213047_genus_42"
    / "level_1"
    / "analysis_result"
)

FIGURE_NAME = "cross_genus_mean_band_importance.png"
STATS_NAME = "cross_genus_mean_band_importance.csv"
PEAKS_NAME = "cross_genus_top_peaks.csv"


def main() -> None:
    figure_dir = ANALYSIS_DIR / "figures"
    frame = pd.read_csv(figure_dir / "band_importance_per_class.csv", encoding="utf-8")
    matrix = frame.pivot(index="class", columns="band_index", values="importance").sort_index()
    wavenumbers = frame.drop_duplicates("band_index").set_index("band_index").loc[
        matrix.columns, "wavenumber"
    ].to_numpy(dtype=float)
    values = matrix.to_numpy(dtype=float)
    summary = compute_mean_band_importance(wavenumbers, values)
    consensus_counts = (values >= 0.5).sum(axis=0)
    stats = pd.DataFrame(
        {
            "wavenumber": wavenumbers,
            "mean": summary.mean,
            "median": np.median(values, axis=0),
            "q25": summary.q25,
            "q75": summary.q75,
            "std": values.std(axis=0),
            "n_ge_0_5": consensus_counts,
        }
    )
    stats.to_csv(figure_dir / STATS_NAME, index=False, encoding="utf-8")

    rows = []
    for index, prominence in zip(summary.peaks, summary.prominences):
        top = sorted(zip(matrix.index, values[:, index]), key=lambda item: -item[1])[:4]
        rows.append(
            (
                wavenumbers[index],
                summary.mean[index],
                prominence,
                consensus_counts[index],
                "; ".join(f"{name}:{value:.3f}" for name, value in top),
            )
        )
    peak_table = pd.DataFrame(
        rows, columns=["wavenumber", "mean", "prominence", "n_ge_0_5", "top_genera"]
    ).sort_values("mean", ascending=False)
    peak_table.to_csv(figure_dir / PEAKS_NAME, index=False, encoding="utf-8")

    configure_matplotlib_fonts()
    write_mean_band_importance_plot(figure_dir / FIGURE_NAME, wavenumbers, summary)
    print(f"figure={figure_dir / FIGURE_NAME}")
    print(f"stats={figure_dir / STATS_NAME}")
    print(f"peaks={figure_dir / PEAKS_NAME}")


if __name__ == "__main__":
    main()
