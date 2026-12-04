import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from ramanv2.core.config import DEFAULT_BUILD_CONFIG, DataBuildConfig
from ramanv2.data.arc_data import parse_raw_arc_data
from ramanv2.data.plots.prefix import PrefixPlotConfig, build_prefix_plots
from ramanv2.spectra.cosmic import collect_candidate_runs
from ramanv2.spectra.preprocess import (
    _build_baseline_penalty_band,
    _solve_whittaker_system,
    airpls_baseline,
    asls_baseline,
    smooth_valid_bands,
)


def test_bad_band_breaks_smoothing_and_cosmic_candidate_runs():
    values = np.r_[np.ones(11), np.nan, np.repeat(50.0, 11)]
    valid = np.isfinite(values)
    smoothed = smooth_valid_bands(values, 7, valid)
    np.testing.assert_allclose(smoothed[valid], values[valid])
    candidates = np.zeros(values.size, dtype=bool)
    candidates[[10, 12]] = True
    assert collect_candidate_runs(candidates, gap=2, blocked_mask=~valid) == [(10, 10), (12, 12)]


def test_banded_whittaker_solver_matches_sparse_reference():
    rng = np.random.default_rng(7)
    for length in (3, 4, 5, 128):
        values = rng.normal(1000.0, 50.0, size=length)
        weights = rng.uniform(0.005, 1.0, size=length)
        if length >= 10:
            weights[length // 3 : length // 3 + 3] = 0.0
        lam = 1e5
        diff = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(length - 2, length), dtype=np.float64)
        expected = spsolve((sparse.diags(weights, 0) + lam * (diff.T @ diff)).tocsc(), weights * values)
        actual = _solve_whittaker_system(_build_baseline_penalty_band(length, lam), weights, values)
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-7)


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


def test_prefix_plot_redraws_when_baseline_config_changes(tmp_path):
    init_dir = tmp_path / "init"
    folder = init_dir / "GenusA" / "A20240101_01"
    folder.mkdir(parents=True)
    wn = np.linspace(200.0, 2000.0, 120)
    intensity = 500.0 + 50.0 * np.sin(wn / 300.0) + 80.0 * np.exp(-((wn - 1003.0) / 25.0) ** 2)
    lines = "\n".join(f"{x:.2f} {y:.3f}" for x, y in zip(wn, intensity))
    (folder / "cell1.arc_data").write_text(lines + "\n", encoding="utf-8")

    out_dir = tmp_path / "figures"
    airpls_cfg = PrefixPlotConfig(cleaning=DataBuildConfig(baseline_method="airPLS", baseline_asls_p=0.01))
    asls_cfg = PrefixPlotConfig(cleaning=DataBuildConfig(baseline_method="AsLS", baseline_asls_p=0.005))

    assert len(build_prefix_plots(init_dir, out_dir, force_enable=False, config=airpls_cfg)) == 1
    assert build_prefix_plots(init_dir, out_dir, force_enable=False, config=airpls_cfg) == []
    assert len(build_prefix_plots(init_dir, out_dir, force_enable=False, config=asls_cfg)) == 1
    assert build_prefix_plots(init_dir, out_dir, force_enable=False, config=asls_cfg) == []


def test_parse_raw_arc_data_fast_path_and_malformed_fallback():
    wn, y, bad = parse_raw_arc_data("  400.5\t  10.0 \t\r\n 401.5   20.5\r\n")
    assert bad == 0
    np.testing.assert_allclose(wn, [400.5, 401.5])
    np.testing.assert_allclose(y, [10.0, 20.5])

    # Malformed cases that must never slip past fast path
    for text, exp_bad, exp_len in (
        ("1 2 3\n4\n", 2, 0),
        ("1 2\n3 4abc\n", 1, 1),
        ("0x10 2\n3 4\n", 1, 1),
        ("1 2\n\nbad line\n3 4\n", 1, 2),
    ):
        wn_m, y_m, bad_m = parse_raw_arc_data(text)
        assert bad_m == exp_bad
        assert wn_m.size == y_m.size == exp_len

    for separator in ("\v", "\f", "\x1c", "\r"):
        wn_m, y_m, bad_m = parse_raw_arc_data(f"1{separator}2\n3 4\n")
        assert bad_m == 2
        np.testing.assert_array_equal(wn_m, [3])
        np.testing.assert_array_equal(y_m, [4])

    wn, y, bad = parse_raw_arc_data("1 2_3\n")
    assert bad == 0
    np.testing.assert_array_equal(wn, [1])
    np.testing.assert_array_equal(y, [23])
