"""小球仿射校准测试：互相关粗定位、非小球过滤与同日小球极差告警。"""

from __future__ import annotations

import numpy as np
import pytest

from ramanv2.data.arc_data import write_arc_data
from ramanv2.data.calibration.affine import SPREAD_LIMIT_CM, analyze_date
from ramanv2.data.naming import BEAD_FOLDER_NAME
from ramanv2.spectra.affine import (
    AUXILIARY_PEAKS,
    PRIMARY_PEAKS,
    compute_coarse_shift,
    compute_intra_date_spread,
    evaluate_pseudo_voigt,
    fit_date_affine,
    fit_primary_peaks,
    has_valid_primary,
)


def _synthesize_bead_spectrum(
    axis: np.ndarray,
    *,
    scale: float = 0.997,
    offset: float = 18.0,
    noise_std: float = 0.4,
    seed: int = 0,
    spike_at: float | None = None,
) -> np.ndarray:
    """生成满足 ``corrected = scale * raw + offset`` 的合成聚苯乙烯小球谱。"""
    rng = np.random.default_rng(seed)
    true_axis = scale * axis + offset
    peaks = (
        (620.9, 250.0, 9.5),
        (1001.4, 1000.0, 9.5),
        (1031.8, 280.0, 9.5),
        (1583.1, 160.0, 9.5),
        (1602.3, 360.0, 10.5),
    )
    spectrum = np.full_like(axis, 200.0, dtype=np.float64)
    for center, amplitude, fwhm in peaks:
        spectrum += evaluate_pseudo_voigt(true_axis, 0.0, 0.0, amplitude, center, fwhm, 0.5)
    if noise_std > 0:
        spectrum += rng.normal(0.0, noise_std, size=axis.size)
    if spike_at is not None:
        index = int(np.argmin(np.abs(axis - spike_at)))
        spectrum[index] += 4500.0
    return spectrum


@pytest.mark.parametrize("true_offset", [-95.0, 95.0])
def test_coarse_xcorr_recovers_large_shift_beyond_legacy_radius(true_offset):
    axis = np.linspace(300.0, 1900.0, 1340)
    true_scale = 0.9965
    spectrum = _synthesize_bead_spectrum(axis, scale=true_scale, offset=true_offset, seed=1, spike_at=1350.0)

    coarse = compute_coarse_shift(axis, spectrum)
    assert coarse.is_bead and coarse.shift_cm is not None

    primary = fit_primary_peaks(axis, spectrum, coarse=coarse)
    assert has_valid_primary(primary)
    affine = fit_date_affine([primary])
    assert affine is not None
    scale, offset, residuals = affine
    assert abs(scale - true_scale) < 1e-4
    assert abs(offset - true_offset) < 0.1
    assert max(abs(value) for value in residuals.values()) < 0.05


def test_non_bead_spectra_rejected_without_contaminating_valid_beads(tmp_path):
    axis = np.linspace(300.0, 1900.0, 1340)
    rng = np.random.default_rng(7)

    background = 220.0 + 3.0 * rng.normal(size=axis.size)
    single_spike = background.copy()
    single_spike[500:503] += 5000.0
    bacteria_like = (
        220.0
        + evaluate_pseudo_voigt(axis, 0.0, 0.0, 400.0, 782.0, 18.0, 0.5)
        + evaluate_pseudo_voigt(axis, 0.0, 0.0, 300.0, 1003.0, 12.0, 0.5)
        + evaluate_pseudo_voigt(axis, 0.0, 0.0, 500.0, 1450.0, 22.0, 0.5)
        + evaluate_pseudo_voigt(axis, 0.0, 0.0, 600.0, 1658.0, 28.0, 0.5)
    )
    for non_bead in (background, single_spike, bacteria_like):
        estimate = compute_coarse_shift(axis, non_bead)
        assert not estimate.is_bead
        assert estimate.shift_cm is None
        fits = fit_primary_peaks(axis, non_bead, coarse=estimate)
        assert all(fits[target].status == "non_bead" for target in PRIMARY_PEAKS)

    date_dir = tmp_path / "cosmic_data" / "20261226"
    bead_dir = date_dir / BEAD_FOLDER_NAME
    for index in range(3):
        spectrum = _synthesize_bead_spectrum(axis, scale=0.996, offset=80.0, seed=index + 10)
        write_arc_data(bead_dir / f"bead{index + 1}.arc_data", axis, spectrum)
    write_arc_data(bead_dir / "bg1.arc_data", axis, background)

    report = analyze_date(date_dir, tmp_path / "shift_data")
    assert report["status"] == "ready"
    assert report["valid_repeat_count"] == 3
    assert report["intra_date_spread_cm-1"] <= SPREAD_LIMIT_CM
    by_name = {entry["file"]: entry for entry in report["bead_results"]}
    assert by_name["bg1.arc_data"]["coarse_shift_cm"] is None
    assert all(
        by_name["bg1.arc_data"]["primary"][str(target)]["status"] == "non_bead"
        for target in PRIMARY_PEAKS
    )
    assert all(abs(float(val)) < 0.1 for val in report["auxiliary_residuals_cm-1"].values())
    assert set(report["auxiliary_residuals_cm-1"]) == {str(target) for target in AUXILIARY_PEAKS}


def test_intra_date_spread_exceeding_limit_triggers_needs_review(tmp_path):
    axis = np.linspace(300.0, 1900.0, 1340)
    date_dir = tmp_path / "cosmic_data" / "20261227"
    bead_dir = date_dir / BEAD_FOLDER_NAME

    # 模拟同日混入旧状态小球（两组相差 2.2 cm^-1，超过 1.5 cm^-1 上限）。
    for index, offset in enumerate((16.0, 16.05, 18.2, 18.25), start=1):
        spectrum = _synthesize_bead_spectrum(axis, scale=0.998, offset=offset, seed=index + 20)
        write_arc_data(bead_dir / f"bead{index}.arc_data", axis, spectrum)

    report = analyze_date(date_dir, tmp_path / "shift_data")
    assert report["status"] == "needs_review"
    assert report["intra_date_spread_limit_cm-1"] == SPREAD_LIMIT_CM
    assert report["intra_date_spread_cm-1"] > 2.0
    assert any("峰位极差超限" in str(msg) for msg in report["errors"])
    assert compute_intra_date_spread([]) is None
