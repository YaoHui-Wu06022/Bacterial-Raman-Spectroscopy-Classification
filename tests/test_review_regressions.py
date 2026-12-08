from dataclasses import replace
from unittest.mock import Mock

import numpy as np

from ramanv2.core.config import DEFAULT_BUILD_CONFIG
from ramanv2.core.input_spec import InputSpec
from ramanv2.data.runtime.input import InputPreprocessor
from ramanv2.evaluation import pca_svm
from ramanv2.spectra import preprocess
from ramanv2.spectra.cosmic import collect_candidate_runs
from ramanv2.spectra.preprocess import airpls_baseline, asls_baseline, smooth_valid_bands


def test_pca_main_channel_matches_model_input_without_building_extra_channels(monkeypatch):
    spec = InputSpec(3, 995, smooth_enable=True, d1_enable=True, segment_bounds=((0, 350), (350, 995)))
    values = np.random.default_rng(42).normal(size=(8, spec.point_count)).astype(np.float32)
    values[0] = 7
    expected = {}
    for method in ("none", "snv", "minmax", "l2"):
        processor = InputPreprocessor(replace(spec, norm_method=method), "cpu")
        expected[method] = np.stack([processor.preprocess_intensity(row)[0, 0].numpy() for row in values])
    processor = InputPreprocessor(spec, "cpu")
    np.testing.assert_array_equal(
        pca_svm._collect_spectrum_features(values, spec, True),
        np.stack([processor.preprocess_intensity(row).flatten().numpy() for row in values]),
    )
    monkeypatch.setattr(pca_svm, "InputPreprocessor", Mock(side_effect=AssertionError("不需要额外通道")))
    for method, features in expected.items():
        np.testing.assert_array_equal(
            pca_svm._collect_spectrum_features(values, replace(spec, norm_method=method), False), features,
        )


def test_bad_band_breaks_smoothing_and_cosmic_candidate_runs():
    values = np.r_[np.ones(11), np.nan, np.repeat(50.0, 11)]
    valid = np.isfinite(values)
    smoothed = smooth_valid_bands(values, 7, valid)
    np.testing.assert_allclose(smoothed[valid], values[valid])
    candidates = np.zeros(values.size, dtype=bool)
    candidates[[10, 12]] = True
    assert collect_candidate_runs(candidates, gap=2, blocked_mask=~valid) == [(10, 10), (12, 12)]


def test_asls_default_config_and_dc_invariance(monkeypatch):
    assert DEFAULT_BUILD_CONFIG.baseline_method == "AsLS"
    assert DEFAULT_BUILD_CONFIG.baseline_lam == 1e5
    assert DEFAULT_BUILD_CONFIG.baseline_asls_p == 0.005
    assert DEFAULT_BUILD_CONFIG.baseline_max_iter == 15

    x = np.linspace(0.0, 1.0, 200)
    spectrum = 500.0 + 120.0 * np.sin(np.pi * x) + 80.0 * np.exp(-((x - 0.5) / 0.03) ** 2)
    mask = np.ones(200, dtype=bool)
    mask[80:90] = False
    solver = Mock(wraps=preprocess._solve_whittaker_system)
    monkeypatch.setattr(preprocess, "_solve_whittaker_system", solver)
    for valid in (np.ones_like(mask), mask):
        penalty = preprocess._build_baseline_penalty_band(len(spectrum), 1e5)
        values = np.where(valid, spectrum, 0.0)
        weights = valid.astype(np.float64)
        for _ in range(15):
            reference = solver(penalty, weights, values)
            weights = np.where(valid, np.where(values > reference, 0.005, 0.995), 0.0)
        solver.reset_mock()
        np.testing.assert_array_equal(
            asls_baseline(spectrum, valid_mask=None if valid.all() else valid), reference,
        )
        assert solver.call_count < 15
        solver.reset_mock()
    base = asls_baseline(spectrum, valid_mask=mask)
    shifted = asls_baseline(spectrum + 2000.0, valid_mask=mask)
    np.testing.assert_allclose(shifted - 2000.0, base, rtol=1e-6, atol=1e-5)
    assert airpls_baseline(spectrum, valid_mask=mask).dtype == np.float32
