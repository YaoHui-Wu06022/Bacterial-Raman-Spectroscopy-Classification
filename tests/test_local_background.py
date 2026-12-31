from pathlib import Path

import numpy as np
import pytest

from ramanv2.core.config import InputConfig
from ramanv2.core.input_spec import build_preprocess_kwargs
from ramanv2.data.arc_data import read_arc_data, write_arc_data
from ramanv2.data.builders.train_test import _physical_clean_group
from ramanv2.data.naming import parse_source_date
from ramanv2.data.plots.prefix import PrefixPlotConfig, build_folder_median_curves, build_plot_axis, build_plot_state
from ramanv2.data.preprocessing import preprocess_source_spectrum
from ramanv2.inference.spectrum_input import _resolve_input_intensity
from ramanv2.spectra.axis import build_wn_ref
from ramanv2.spectra.background_2019 import correct_background_2019
from ramanv2.spectra.bad_bands import build_valid_mask
from ramanv2.spectra.normalize import normalize_spectrum
from ramanv2.spectra.preprocess import preprocess_single_spectrum


@pytest.mark.parametrize("name,expected", [
    ("init_test/EFM20191205_01/B1.arc_data", "20191205"),
    ("shift_data/20191206/EFA01/B1.arc_data", "20191206"),
    ("20191207/sample/shift_data/B1.arc_data", "20191207"),
    ("PMI20191207_01_B1.arc_data", "20191207"),
    ("test/PMI/pmi20191207_B1.arc_data", "20191207"),
    ("20191204/KOX20241204_01/B2019.arc_data", "20241204"),
    ("shift_data/20231204/KOX01/B2019.arc_data", "20231204"),
    ("sample/B2019.arc_data", ""),
])
def test_source_date(name, expected):
    assert parse_source_date(Path(name)) == expected


def test_local_background_skips_flat_or_low_left_edge():
    axis = build_wn_ref(600, 1800, 896)
    for values in (np.ones_like(axis), axis):
        np.testing.assert_array_equal(correct_background_2019(axis, values, None), values)


def test_2019_background_independent_of_siblings(tmp_path):
    options = build_preprocess_kwargs(InputConfig(bad_bands=((900, 940),)))
    folder = tmp_path / "ABC20191204_01"
    path = folder / "B1.arc_data"
    wn = np.arange(400., 2001.)
    signal = 100 + 40 * np.exp(-0.5 * ((wn - 1003) / 8)**2)
    write_arc_data(path, wn, signal)
    before = build_plot_state([folder])
    _, _, expected = _physical_clean_group(folder, [path.name], options)[0]
    deep = signal - 10 * np.exp(-0.5 * ((wn - 710) / 5)**2)
    for name in ("B2", "B3"):
        write_arc_data(tmp_path / "ABC20191204_02" / f"{name}.arc_data", wn, deep)
    _, _, actual = _physical_clean_group(folder, [path.name], options)[0]
    np.testing.assert_array_equal(actual, expected)
    assert build_plot_state([folder]) == before


def test_fixed_background_2019_on_default_grid():
    config = InputConfig(bad_bands=((900, 940),))
    options = build_preprocess_kwargs(config)
    assert (config.cut_min, config.cut_max, config.target_points) == (400, 1800, 1024)
    assert (options["baseline_fit_min"], options["baseline_fit_max"]) == (200, 2000)
    wn = np.arange(395., 2001.)
    signal = 100 + 80 * np.exp(-((wn - 610) / 55)**2) + np.sin(wn / 10)
    x, before = preprocess_single_spectrum(wn, signal, **options)
    assert x.size == 995
    # float32 保存的同一网格也应匹配模板，且校正不得改写传入强度。
    original = before.copy()
    corrected = correct_background_2019(x.astype(np.float32), before, 0.0)
    np.testing.assert_array_equal(before, original)
    np.testing.assert_allclose(corrected, correct_background_2019(x, before, 0.0), rtol=0, atol=1e-4)
    # 固定参数试算的合成谱增量。两个零增益日期仍需校正左端。
    for day, at_710 in [
        ("04", -4.534402), ("05", -4.883541), ("06", -4.939579),
        ("07", -4.004813), ("11", -4.939579), ("13", -4.485758),
    ]:
        _, after = preprocess_source_spectrum(f"KOX201912{day}_01/B1.arc_data", wn, signal, options)
        delta = after - before
        assert delta[np.argmin(abs(x - 710))] == pytest.approx(at_710, abs=1e-5)
        assert np.ptp(delta[x < 590]) > 1
        assert np.ptp(delta[(x >= 464) & (x <= 508)]) < 1e-10
        np.testing.assert_array_equal(after[x >= 740], before[x >= 740])
        if day == "04":
            np.testing.assert_allclose(
                delta[[0, 8, 60, 110, 142]], [-65.470188, -75.166883, -44.328125, -49.071737, -56.422134],
                atol=1e-5,
            )


@pytest.mark.parametrize("offset,expected", [
    (-0.60, [-0.46209874, -0.32457635, -1.29938508, -1.29506070]),
    (-0.25, [-0.30507004, -0.29565247, -1.27681934, -1.27185014]),
    (0.00, [-0.38625858, -0.20146061, -1.26038702, -1.25538054]),
])
def test_2019_left_edge_residual(offset, expected):
    # 覆盖未触发、按超出量修正和限幅三种情况，核对起点、凹陷和 442 cm⁻¹ 两侧。
    axis = build_wn_ref(400, 1800, 1024)
    x = axis[build_valid_mask(axis, ((900, 940),))]
    values = np.sin(x / 25) + offset * np.exp(-((x - 400) / 8) ** 2)
    original = values.copy()
    corrected = correct_background_2019(x, values, 0.0)
    np.testing.assert_array_equal(values, original)
    np.testing.assert_allclose(corrected[[0, 15, 30, 31]], expected, atol=1e-7)


def test_other_grid_or_unlisted_2019_date_only_corrects_local_background():
    wn = np.arange(395., 2001.)
    signal = 100 + 80 * np.exp(-((wn - 610) / 55)**2) + np.sin(wn / 10)
    for day, band in [("04", (1000, 1040)), ("03", (900, 940))]:
        options = build_preprocess_kwargs(InputConfig(bad_bands=(band,)))
        x, before = preprocess_single_spectrum(wn, signal, **options)
        _, after = preprocess_source_spectrum(f"KOX201912{day}_01/B1.arc_data", wn, signal, options)
        assert x.size == 995
        assert after[0] < before[0]
        assert np.ptp((after - before)[x < 590]) < 1e-10
        _, other = preprocess_source_spectrum("KOX20191202_01/B1.arc_data", wn, signal, options)
        np.testing.assert_array_equal(after, other)


@pytest.mark.parametrize("year", ["2019", "2026"])
@pytest.mark.parametrize("start,points", [(400, 1024), (600, 896)])
def test_local_background_shared_by_build_plot_and_inference(tmp_path, year, start, points):
    config = PrefixPlotConfig(input=InputConfig(cut_min=start, target_points=points, bad_bands=((900, 940),)))
    axis = build_wn_ref(start, 1800, points)
    options = build_preprocess_kwargs(config.input, config.cleaning, axis)
    path = tmp_path / f"KOX{year}1204_01" / "B1.arc_data"
    wn = np.arange(400., 2001.)
    write_arc_data(path, wn, 100 + 80 * np.exp(-((wn - 610) / 55)**2) + np.sin(wn / 10))
    raw = read_arc_data(path)
    x, original = preprocess_single_spectrum(*raw, **options)
    _, built_x, built = _physical_clean_group(path.parent, [path.name], options)[0]
    np.testing.assert_array_equal(built_x, x)
    if year == "2019":
        assert built[np.searchsorted(x, 600)] < original[np.searchsorted(x, 600)]
        np.testing.assert_array_equal(built[x >= 740], original[x >= 740])
    else:
        np.testing.assert_array_equal(built, original)

    plot_axis = build_plot_axis(config)
    _, snv, _ = build_folder_median_curves(path.parent, plot_axis, config)
    valid = build_valid_mask(axis, config.input.bad_bands)
    np.testing.assert_allclose(snv[valid], normalize_spectrum(built, "snv"), atol=1e-6)
    for source in (raw, (x, built)):
        values = _resolve_input_intensity(
            *source, x.size, config.input.bad_bands, path, preprocess_options=options,
        )
        np.testing.assert_array_equal(values, built.astype(np.float32))
