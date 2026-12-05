import numpy as np

from ramanv2.core.config import DEFAULT_BUILD_CONFIG
from ramanv2.spectra.cosmic import collect_candidate_runs
from ramanv2.spectra.preprocess import airpls_baseline, asls_baseline, smooth_valid_bands


def test_bad_band_breaks_smoothing_and_cosmic_candidate_runs():
    values = np.r_[np.ones(11), np.nan, np.repeat(50.0, 11)]
    valid = np.isfinite(values)
    smoothed = smooth_valid_bands(values, 7, valid)
    np.testing.assert_allclose(smoothed[valid], values[valid])
    candidates = np.zeros(values.size, dtype=bool)
    candidates[[10, 12]] = True
    assert collect_candidate_runs(candidates, gap=2, blocked_mask=~valid) == [(10, 10), (12, 12)]


def test_asls_default_config_and_dc_invariance():
    assert DEFAULT_BUILD_CONFIG.baseline_method == "AsLS"
    assert DEFAULT_BUILD_CONFIG.baseline_lam == 1e5
    assert DEFAULT_BUILD_CONFIG.baseline_asls_p == 0.005
    assert DEFAULT_BUILD_CONFIG.baseline_max_iter == 15

    x = np.linspace(0.0, 1.0, 200)
    spectrum = 500.0 + 120.0 * np.sin(np.pi * x) + 80.0 * np.exp(-((x - 0.5) / 0.03) ** 2)
    mask = np.ones(200, dtype=bool)
    mask[80:90] = False
    base = asls_baseline(spectrum, valid_mask=mask)
    shifted = asls_baseline(spectrum + 2000.0, valid_mask=mask)
    np.testing.assert_allclose(shifted - 2000.0, base, rtol=1e-6, atol=1e-5)
    assert airpls_baseline(spectrum, valid_mask=mask).dtype == np.float32
