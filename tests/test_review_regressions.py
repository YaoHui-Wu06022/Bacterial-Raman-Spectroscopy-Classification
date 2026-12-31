from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from ramanv2.analysis.spectrum_viewer import prepare_single_spectrum
from ramanv2.core.config import DEFAULT_BUILD_CONFIG, InputConfig
from ramanv2.core.input_spec import InputSpec, build_preprocess_kwargs
from ramanv2.data.runtime.input import InputPreprocessor
from ramanv2.evaluation import pca_svm
from ramanv2.spectra import preprocess
from ramanv2.spectra.cosmic import FolderCosmicOptions, collect_candidate_runs, remove_folder_cosmic_rays
from ramanv2.spectra.preprocess import airpls_baseline, asls_baseline, smooth_valid_bands


def test_training_controls_keep_configured_values(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from ramanv2.ui.page_views import model_training

    def render():
        from types import SimpleNamespace
        import streamlit as st
        from ramanv2.data.hierarchy_spec import HierarchySpec
        from ramanv2.ui.page_views.model_training import _render_config_controls

        context = SimpleNamespace(dataset_id="DEMO", bad_bands=())
        st.session_state["values"] = _render_config_controls("DEMO", context, HierarchySpec.flat())

    defaults = model_training.build_config({"dataset_id": "DEMO"})
    overrides = dict(batch_size=40, learning_rate=3e-4, weight_decay=2e-4, loader_prefetch_factor=3, gamma=1.1)
    config = replace(defaults, training=replace(defaults.training, **overrides),
                     input=replace(defaults.input, target_points=960), execution=replace(defaults.execution, use_gpu=False))
    monkeypatch.setattr(model_training, "build_config", lambda _: config)
    app = AppTest.from_function(render, default_timeout=20).run()
    assert not app.exception
    assert dict(overrides, target_points=960).items() <= app.session_state["values"].items()


def test_transferring_a_source_invalidates_both_processed_sets(tmp_path, monkeypatch):
    from ramanv2.data.arc_data import write_arc_data
    from ramanv2.data.builders import train_test
    from ramanv2.data.hierarchy_spec import HierarchySpec
    from ramanv2.data.profiles import DatasetProfile
    from ramanv2.data.runtime.index import DatasetIndex
    from ramanv2.evaluation.independent_test import _scan_test_set

    profile = DatasetProfile("DEMO", "Demo")
    hierarchy = HierarchySpec.flat()
    axis = np.linspace(380, 1820, 64)
    init, holdout = tmp_path / "init", tmp_path / "init_test"
    name = "A20240101_02"
    for folder in (init / "A" / "A20240101_01", init / "A" / name, holdout / "A20240101_03"):
        write_arc_data(folder / "cell1.arc_data", axis, np.sin(axis / 120))
    monkeypatch.setattr(train_test, "_resolve_build_worker_count", lambda: 1)
    settings = dict(hierarchy=hierarchy, input_config=InputConfig(target_points=32, bad_bands=()),
                    config=replace(DEFAULT_BUILD_CONFIG, min_samples_per_class=1))
    train, test = tmp_path / "train", tmp_path / "test"
    train_test.build_train(profile, tmp_path, plot_enable=False, **settings)
    train_test.build_test(profile, tmp_path, **settings)
    for src, dst in ((init / "A", holdout), (holdout, init / "A")):
        (src / name).rename(dst / name)
        with pytest.raises(ValueError, match="test"):
            _scan_test_set(test, None, seed=42)
        train_test.build_test(profile, tmp_path, **settings)
        with pytest.raises(ValueError, match="train"):
            DatasetIndex(train, hierarchy)
        train_test.build_train(profile, tmp_path, plot_enable=False, **settings)
        seen = {path.name for path in DatasetIndex(train, hierarchy).samples}
        unseen = {path.name for path in _scan_test_set(test, None, seed=42)[1]}
        assert len(seen | unseen) == 3 and seen.isdisjoint(unseen)
    # 只复制同一来源的另一条谱，文件名不重合，仍不能作为独测。
    write_arc_data(holdout / name / "cell2.arc_data", axis, np.cos(axis / 100))
    with pytest.raises(ValueError, match=name):
        train_test.build_test(profile, tmp_path, **settings)
    assert {p.name for p in test.rglob("*.arc_data")} == unseen
    # 升级前生成的 train 没有来源指纹，仍须拦截已被移出的来源。
    (train / ".source.json").unlink()
    assert len(DatasetIndex(train, hierarchy)) == 2
    (init / "A" / name).rename(tmp_path / name)
    with pytest.raises(ValueError, match="train"):
        DatasetIndex(train, hierarchy)


def test_pca_main_channel_matches_model_input_without_building_extra_channels(monkeypatch):
    spec = InputSpec(3, 995, smooth_enable=True, d1_enable=True, segment_bounds=((0, 350), (350, 995)))
    values = np.random.default_rng(42).normal(size=(65, spec.point_count)).astype(np.float32)
    values[0] = 7
    expected = {}
    for method in ("none", "snv", "minmax", "l2"):
        current = replace(spec, norm_method=method)
        processor = InputPreprocessor(current, "cpu")
        channels = np.vstack([processor.preprocess_intensity(row).numpy() for row in values])
        expected[method] = channels[:, 0]
        np.testing.assert_array_equal(
            pca_svm._collect_spectrum_features(iter(values), current, True), channels.reshape(len(values), -1),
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
    background[3, 36:65] = 600  # 超宽异常不能沿保护峰切成两段分别修复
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
    assert result.stats[3].residual_ranges == ((36, 64),)


def test_cosmic_adjacent_spikes_use_clean_neighbors_on_a_sloped_spectrum():
    background = np.tile(np.arange(100.0, 601.0), (10, 1))
    background[0] *= 1.5
    spectra = background.copy()
    spectra[0, [50, 51, 54, 55]] += 1000  # 两段异常互相落在对方的邻域内
    result = remove_folder_cosmic_rays(spectra, FolderCosmicOptions())
    np.testing.assert_allclose(result.cleaned, background)
    assert result.stats[0].removed_points == 4


def test_cosmic_wide_runs_preserve_real_peaks_and_reject_dirty_anchors():
    background = np.full((12, 150), 100.0)
    background[:, 73:78] = [115, 140, 175, 140, 115]
    background[1] *= 1.3
    spectra = background.copy()
    spectra[0, 20:40] += 180
    spectra[1, 68:84] += 300
    spectra[2, 20:24] += 35
    spectra[2, 24:32] += 250
    spectra[2, 32:36] += 35
    spectra[3, :12] += 300  # 无左侧锚点，仅标记
    spectra[4, 67:83] += 45  # 正常幅度差异不应被模板覆盖
    spectra[5, -6:] += 300  # 短段仍可利用干净的单侧邻点
    result = remove_folder_cosmic_rays(spectra, FolderCosmicOptions())
    np.testing.assert_allclose(result.cleaned[:3], background[:3])
    np.testing.assert_allclose(result.cleaned[3:5], spectra[3:5])
    np.testing.assert_allclose(result.cleaned[5:], background[5:])
    assert result.stats[1].guard_repaired_points == 16
    assert result.stats[3].residual_ranges == ((0, 11),)
    assert not result.stats[4].residual_ranges


def test_baseline_fit_follows_both_cut_limits_and_respects_explicit_bounds():
    for lo, hi in [(600, 1800), (510, 1630)]:
        config = InputConfig(cut_min=lo, cut_max=hi)
        axis = np.linspace(lo, hi, 100)
        options = build_preprocess_kwargs(config, DEFAULT_BUILD_CONFIG, axis)
        assert (options["baseline_fit_min"], options["baseline_fit_max"]) == (lo - 200, hi + 200)
        manual = replace(DEFAULT_BUILD_CONFIG, baseline_fit_min=250, baseline_fit_max=1950)
        options = build_preprocess_kwargs(config, manual, axis)
        assert (options["baseline_fit_min"], options["baseline_fit_max"]) == (250, 1950)


def test_baseline_window_uses_available_points_without_changing_output_axis(tmp_path):
    config = InputConfig(cut_min=600, cut_max=1800, bad_bands=((900, 940),))
    x = np.arange(450., 2110.)
    y = 300 + np.sin(x / 45) + np.maximum(x - 1930, 0)
    path = tmp_path / "sample.arc_data"
    np.savetxt(path, np.column_stack((x, y)))
    preview = prepare_single_spectrum(path, config)
    np.testing.assert_array_equal(preview.baseline_wavenumbers, np.arange(450, 2001))
    axis = np.arange(600., 1801.)
    options = build_preprocess_kwargs(config, DEFAULT_BUILD_CONFIG, axis)
    del options["baseline_fit_min"], options["baseline_fit_max"]
    actual_axis, values = preprocess.preprocess_single_spectrum(x, y, **options)
    valid = (axis < 900) | (axis > 940)
    np.testing.assert_array_equal(actual_axis, axis[valid])
    np.testing.assert_allclose(values, preview.corrected_intensity[valid], atol=1e-4)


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
