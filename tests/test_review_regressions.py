from dataclasses import replace
from unittest.mock import Mock

import numpy as np

from ramanv2.core.config import DEFAULT_BUILD_CONFIG
from ramanv2.core.input_spec import InputSpec
from ramanv2.data.runtime.input import InputPreprocessor
from ramanv2.evaluation import pca_svm
from ramanv2.spectra import preprocess
from ramanv2.spectra.cosmic import FolderCosmicOptions, collect_candidate_runs, remove_folder_cosmic_rays
from ramanv2.spectra.preprocess import airpls_baseline, asls_baseline, smooth_valid_bands


def test_report_image_cache_tracks_file_and_caption(tmp_path, monkeypatch):
    from ramanv2.ui import read_cache

    image = tmp_path / "plot.png"
    image.write_bytes(b"first")
    render = Mock()
    monkeypatch.setattr(read_cache.st, "image", render)
    read_cache.render_cached_image(image, "A")
    read_cache.render_cached_image(image, "A")
    render.assert_called_once_with(str(image), caption="A", width="stretch")
    image.write_bytes(b"second")
    read_cache.render_cached_image(image, "A")
    read_cache.render_cached_image(image, "B")
    assert render.call_count == 3


def test_init_date_scan_uses_folder_names_only(tmp_path):
    from ramanv2.pipeline.dataset_sync import _init_dates

    (tmp_path / "AA20240101_1").mkdir()
    (tmp_path / "上层" / "BB20240202_02").mkdir(parents=True)
    (tmp_path / "CC20240303_1").touch()
    assert _init_dates(tmp_path) == {"20240101", "20240202"}
    assert not _init_dates(tmp_path / "missing")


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


def test_bad_band_breaks_smoothing_and_guard_breaks_cosmic_runs():
    values = np.r_[np.ones(11), np.nan, np.repeat(50.0, 11)]
    valid = np.isfinite(values)
    smoothed = smooth_valid_bands(values, 7, valid)
    np.testing.assert_allclose(smoothed[valid], values[valid])
    candidates = np.zeros(values.size, dtype=bool)
    candidates[[10, 12]] = True
    assert collect_candidate_runs(candidates, gap=2, blocked_mask=~valid) == [(10, 10), (12, 12)]


def test_cosmic_guard_repairs_isolated_outliers_and_preserves_peak_shape():
    background = np.full((10, 101), 100.0)
    background[:, 49:52] = [130, 160, 130]
    background[0] *= 1.5
    background[1, 50] = 210
    background[3, 48:52] = 600  # 四点宽的整段抬高不能截成三点补检
    spectra = background.copy()
    spectra[0, 50] += 2000
    spectra[2, 49:52] += 900
    result = remove_folder_cosmic_rays(spectra, FolderCosmicOptions())
    assert result.reference.guard_mask[50]
    np.testing.assert_allclose(result.cleaned, background)
    assert result.stats[0].removed_points == 1
    assert result.stats[2].removed_points == 3
    assert sum(stat.guard_repaired_points for stat in result.stats) == 4
    assert spectra[0, 50] == 2240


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
