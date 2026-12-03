from pathlib import Path

import numpy as np
import pytest

from ramanv2.data.dataset_mapping import ensure_dataset_mapping
from ramanv2.common.file_ops import write_json
from ramanv2.evaluation.result_text import merge_level_test_inference_summary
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


def test_test_summary_merges_only_matching_sample_paths(tmp_path):
    inference_dir = tmp_path / "inference_result"
    root = tmp_path / "test"
    sample_path = root / "A" / "cell1.arc_data"
    write_json(tmp_path / "metrics.json", {"summary": {"support": 1, "accuracy": 1.0}})
    (tmp_path / "test_eval_results.csv").write_text(f"path\n{sample_path.as_posix()}\n", encoding="utf-8")
    file_report = {"file": "cell2.arc_data"}
    payload = {
        "input_dir": str(root), "evaluation_enable": True, "spectrum_total_count": 1,
        "rows": [{
            "folder": "A", "expected_label": "A", "expected_in_model": True, "predicted_label": "A",
            "majority_count": 1, "total_count": 1, "correct_count": 1, "correct_ratio": 1,
            "folder_correct": True, "file_predictions": [file_report],
        }],
    }
    summary = tmp_path / "summary.txt"
    summary.write_text("previous\n", encoding="utf-8")
    write_json(inference_dir / "summary.json", payload)
    merge_level_test_inference_summary(inference_dir, "level_1")
    assert summary.read_text(encoding="utf-8") == "previous\n"

    file_report["file"] = sample_path.name
    write_json(inference_dir / "summary.json", payload)
    merge_level_test_inference_summary(inference_dir, "level_1")
    assert "A\tA\tTrue" in summary.read_text(encoding="utf-8")
