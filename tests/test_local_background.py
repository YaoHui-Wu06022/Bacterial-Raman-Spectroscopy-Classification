from pathlib import Path

import numpy as np
import pytest

from ramanv2.core.config import InputConfig
from ramanv2.core.input_spec import build_preprocess_kwargs
from ramanv2.data.arc_data import read_arc_data, write_arc_data
from ramanv2.data.builders.train_test import _physical_clean_group
from ramanv2.data.naming import is_2019_spectrum
from ramanv2.data.plots.prefix import PrefixPlotConfig, build_folder_median_curves, build_plot_axis, build_plot_state
from ramanv2.inference.spectrum_input import _resolve_input_intensity
from ramanv2.spectra.axis import build_wn_ref
from ramanv2.spectra.bad_bands import build_valid_mask
from ramanv2.spectra.normalize import normalize_spectrum
from ramanv2.spectra.preprocess import _subtract_local_background_2019, preprocess_single_spectrum


@pytest.mark.parametrize("name,expected", [
    ("init/genus/KOX20191204_01/B1.arc_data", True),
    ("init_test/EFM20191205_01/B1.arc_data", True),
    ("shift_data/20191206/EFA01/B1.arc_data", True),
    ("20191207/sample/shift_data/B1.arc_data", True),
    ("PMI20191207_01_B1.arc_data", True),
    ("20191204/KOX20241204_01/B2019.arc_data", False),
    ("shift_data/20231204/KOX01/B2019.arc_data", False),
    ("sample/B2019.arc_data", False),
])
def test_2019_source(name, expected):
    assert is_2019_spectrum(Path(name)) is expected


def test_local_background_skips_flat_or_low_left_edge():
    axis = build_wn_ref(600, 1800, 896)
    for values in (np.ones_like(axis), axis):
        np.testing.assert_array_equal(_subtract_local_background_2019(axis, values), values)


def test_2019_half_correction_shares_date_and_invalidates_sibling_cache(tmp_path):
    config = PrefixPlotConfig(input=InputConfig(bad_bands=((900, 940),)))
    options = build_preprocess_kwargs(config.input, config.cleaning)
    folders = [tmp_path / f"ABC20191203_0{i}" for i in (1, 2)]
    wn = np.arange(400., 2001.)
    signal = 100 + 40 * np.exp(-0.5 * ((wn - 1003) / 8)**2)
    paths = [folders[i] / f"B{n}.arc_data" for n, i in enumerate([0, 1, 1])]
    write_arc_data(paths[0], wn, signal)
    before = build_plot_state(folders[:1])
    for p in paths[1:]:
        write_arc_data(p, wn, signal - 10 * np.exp(-0.5 * ((wn - 710) / 5)**2))
    assert build_plot_state(folders)[0]["file_signature"] != before[0]["file_signature"]

    x, single = preprocess_single_spectrum(wn, signal, local_background_enable=True, **options)
    _, deep = preprocess_single_spectrum(*read_arc_data(paths[1]), local_background_enable=True, **options)

    def depth(y):
        left, center, right = [y[abs(x - c) <= 3].mean() for c in (698, 710, 722)]
        return (left + right) / 2 - center

    profile = np.exp(-0.5 * ((x - 710) / 5)**2)
    excess = depth(normalize_spectrum(deep, "snv")) - 0.12907947301864625
    assert excess > 0
    _, _, actual = _physical_clean_group(folders[0], [paths[0].name], options)[0]
    expected = single + single.std() * 0.5 * excess * profile / -depth(profile)
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    np.testing.assert_array_equal(actual[x >= 740], single[x >= 740])
    inference = _resolve_input_intensity(
        *read_arc_data(paths[0]), x.size, config.input.bad_bands, paths[0], preprocess_options=options,
    )
    np.testing.assert_array_equal(inference, actual.astype(np.float32))
    _, snv, _ = build_folder_median_curves(folders[0], build_plot_axis(config), config)
    np.testing.assert_allclose(snv[np.isfinite(snv)], normalize_spectrum(expected, "snv"), atol=1e-6)
    for p in paths[1:]:
        write_arc_data(p, wn, signal)
    _, _, updated = _physical_clean_group(folders[0], [paths[0].name], options)[0]
    np.testing.assert_array_equal(updated, single)


@pytest.mark.parametrize("year", ["2019", "2023", "2024", "2026"])
def test_local_background_shared_by_build_plot_and_inference(tmp_path, year):
    config = PrefixPlotConfig(input=InputConfig(bad_bands=((900, 940),)))
    axis = build_wn_ref(600, 1800, 896)
    options = build_preprocess_kwargs(config.input, config.cleaning, axis)
    path = tmp_path / f"KOX{year}1204_01" / "B1.arc_data"
    wn = np.arange(400., 2001.)
    write_arc_data(path, wn, 100 + 80 * np.exp(-((wn - 610) / 55)**2) + np.sin(wn / 10))
    raw = read_arc_data(path)
    x, original = preprocess_single_spectrum(*raw, **options)
    _, built_x, built = _physical_clean_group(path.parent, [path.name], options)[0]
    np.testing.assert_array_equal(built_x, x)
    if year == "2019":
        assert built[0] < original[0]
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
