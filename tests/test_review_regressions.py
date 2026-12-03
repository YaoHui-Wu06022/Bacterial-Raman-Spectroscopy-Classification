from pathlib import Path

import numpy as np
import pytest

from ramanv2.data.dataset_mapping import ensure_dataset_mapping
from ramanv2.inference.spectrum_input import sample_folder_spectra
from ramanv2.packaging.platform_bundle import ARCHIVE_VERSION, restore_data_archive
from ramanv2.spectra.cosmic import collect_candidate_runs
from ramanv2.spectra.preprocess import smooth_valid_bands


def test_bad_band_breaks_smoothing_and_cosmic_candidate_runs():
    values = np.r_[np.ones(11), np.nan, np.repeat(50.0, 11)]
    valid = np.isfinite(values)
    smoothed = smooth_valid_bands(values, 7, valid)
    np.testing.assert_allclose(smoothed[valid], values[valid])
    candidates = np.zeros(values.size, dtype=bool)
    candidates[[10, 12]] = True
    assert collect_candidate_runs(candidates, gap=2, blocked_mask=~valid) == [(10, 10), (12, 12)]


def test_folder_seed_is_independent_of_order_and_other_folders():
    names = [f"cell{cell}_{rep}.arc_data" for cell in range(6) for rep in range(2)]
    items = [(name, Path(name)) for name in names]
    first = sample_folder_spectra(items, 3, seed=17, folder_name="A")
    sample_folder_spectra(items, 3, seed=17, folder_name="B")
    assert sample_folder_spectra(items[::-1], 3, seed=17, folder_name="A") == first
    assert len({name.split("_")[0] for name, _ in first}) == 3


def test_prefix_cache_changes_only_after_folder_change(tmp_path):
    source = {"kind": "folder_prefix", "levels": {"level_1": "prefix"}, "prefix_level": "level_1"}
    date = tmp_path / "cosmic_data" / "20240101"
    (date / "A1").mkdir(parents=True)
    cache = tmp_path / "metadata" / "mapping.json"
    assert set(ensure_dataset_mapping(source, tmp_path, cache).rows) == {"A"}
    mtime = cache.stat().st_mtime_ns
    assert set(ensure_dataset_mapping(source, tmp_path, cache).rows) == {"A"}
    assert cache.stat().st_mtime_ns == mtime
    (date / "B1").mkdir()
    assert set(ensure_dataset_mapping(source, tmp_path, cache).rows) == {"A", "B"}


def test_archive_rejects_invalid_offsets_without_publishing(tmp_path):
    archive = tmp_path / "data.npz"
    np.savez(
        archive, version=ARCHIVE_VERSION, stage_names=["init"], stage_roots=["init"],
        sample_stages=[0, 0], offsets=[0, 0, 4], paths=["a.arc_data", "b.arc_data"],
        wavenumbers=np.arange(4), intensities=np.arange(4), config_paths=[], config_contents=[],
    )
    existing = tmp_path / "init" / "previous.txt"
    existing.parent.mkdir()
    existing.write_text("previous", encoding="utf-8")
    with pytest.raises(ValueError, match="偏移量"):
        restore_data_archive(archive, tmp_path)
    assert list(existing.parent.iterdir()) == [existing]
