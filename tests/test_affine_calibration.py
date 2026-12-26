"""小球仿射校准测试：互相关粗定位、非小球过滤与同日小球极差告警。"""

from __future__ import annotations

import numpy as np

from ramanv2.data.arc_data import write_arc_data
from ramanv2.data.calibration import affine
from ramanv2.data.naming import BEAD_FOLDER_NAME
from ramanv2.spectra.affine import (
    PRIMARY_PEAKS,
    compute_coarse_shift,
    evaluate_pseudo_voigt,
    fit_date_affine,
    fit_primary_peaks,
    has_valid_primary,
)


def _bead(axis: np.ndarray, *, scale: float = 0.997, offset: float = 18.0, seed: int = 0, spike_at: float | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    true_axis = scale * axis + offset
    spectrum = np.full_like(axis, 200.0, dtype=np.float64) + rng.normal(0.0, 0.4, size=axis.size)
    for center, amp, fwhm in ((620.9, 250.0, 9.5), (1001.4, 1000.0, 9.5), (1031.8, 280.0, 9.5), (1583.1, 160.0, 9.5), (1602.3, 360.0, 10.5)):
        spectrum += evaluate_pseudo_voigt(true_axis, 0.0, 0.0, amp, center, fwhm, 0.5)
    if spike_at is not None:
        spectrum[int(np.argmin(np.abs(axis - spike_at)))] += 4500.0
    return spectrum


def test_coarse_xcorr_recovers_large_shifts_with_spikes_and_rejects_non_beads():
    axis = np.linspace(300.0, 1900.0, 1340)
    for true_offset in (-95.0, 95.0):
        spectrum = _bead(axis, scale=0.9965, offset=true_offset, seed=1, spike_at=1350.0)
        coarse = compute_coarse_shift(axis, spectrum)
        assert coarse.is_bead and coarse.shift_cm is not None
        primary = fit_primary_peaks(axis, spectrum, coarse=coarse)
        assert has_valid_primary(primary)
        scale, offset, residuals = fit_date_affine([primary])
        assert abs(scale - 0.9965) < 1e-4 and abs(offset - true_offset) < 0.1
        assert max(abs(value) for value in residuals.values()) < 0.05

    background = 220.0 + 3.0 * np.random.default_rng(7).normal(size=axis.size)
    bacteria = 220.0 + sum(
        evaluate_pseudo_voigt(axis, 0.0, 0.0, amp, center, fwhm, 0.5)
        for center, amp, fwhm in ((782.0, 400.0, 18.0), (1003.0, 300.0, 12.0), (1450.0, 500.0, 22.0), (1658.0, 600.0, 28.0))
    )
    for non_bead in (background, bacteria):
        coarse = compute_coarse_shift(axis, non_bead)
        assert not coarse.is_bead and coarse.shift_cm is None
        assert all(fit.status == "non_bead" for fit in fit_primary_peaks(axis, non_bead, coarse=coarse).values())


def test_analyze_date_isolates_non_beads_and_flags_excessive_spread(tmp_path, monkeypatch):
    monkeypatch.setattr(affine, "_save_calibration_figure", lambda *args, **kwargs: None)
    axis = np.linspace(300.0, 1900.0, 1340)

    clean_date = tmp_path / "cosmic_data" / "20261226"
    for index in range(3):
        write_arc_data(clean_date / BEAD_FOLDER_NAME / f"bead{index + 1}.arc_data", axis, _bead(axis, scale=0.996, offset=80.0, seed=index + 10))
    write_arc_data(clean_date / BEAD_FOLDER_NAME / "bg1.arc_data", axis, 220.0 + 3.0 * np.random.default_rng(7).normal(size=axis.size))

    clean_report = affine.analyze_date(clean_date, tmp_path / "shift_data")
    assert clean_report["status"] == "ready" and clean_report["valid_repeat_count"] == 3
    assert clean_report["intra_date_spread_cm-1"] <= affine.SPREAD_LIMIT_CM
    by_name = {entry["file"]: entry for entry in clean_report["bead_results"]}
    assert all(by_name["bg1.arc_data"]["primary"][str(t)]["status"] == "non_bead" for t in PRIMARY_PEAKS)

    drifted_date = tmp_path / "cosmic_data" / "20261227"
    for index, offset in enumerate((16.0, 16.05, 18.2, 18.25), start=1):
        write_arc_data(drifted_date / BEAD_FOLDER_NAME / f"bead{index}.arc_data", axis, _bead(axis, scale=0.998, offset=offset, seed=index + 20))

    drifted_report = affine.analyze_date(drifted_date, tmp_path / "shift_data")
    assert drifted_report["status"] == "needs_review"
    assert drifted_report["intra_date_spread_cm-1"] > affine.SPREAD_LIMIT_CM
    assert any("峰位极差超限" in str(msg) for msg in drifted_report["errors"])
