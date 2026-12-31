import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from ramanv2.common.file_ops import write_json
from ramanv2.core.config import InputConfig
from ramanv2.core.input_spec import build_input_spec
from ramanv2.data.arc_data import read_arc_data, write_arc_data
from ramanv2.experiments.run_context import HIERARCHY_META_FILE_NAME, MODEL_FILE_NAME, SHARED_CONFIG_NAME
from ramanv2.inference import unlabeled_inference
from ramanv2.inference.predictor import Prediction
from ramanv2.ui.page_views import sample_inference


def _sample_predictor():
    config = InputConfig(target_points=32, bad_bands=((900.0, 940.0),))
    return SimpleNamespace(
        device="cpu", parent_labels=None, input_config=config, input_spec=build_input_spec(config),
        predict_level="level_1", resolve_target_class_names=lambda: ("AA",),
        predict_tensor=lambda *_: [Prediction("AA", 1.0, 0)],
    )


def test_sample_inference_accepts_cosmic_and_raw_folders(tmp_path, monkeypatch):
    date_dir = tmp_path / "inference_data" / "20261113"
    cosmic_sample = date_dir / "CS01"
    raw_sample = date_dir / "CS02"
    axis = np.linspace(200, 2000, 160)
    spectrum = 100 + np.sin(axis / 80)
    original = cosmic_sample / "cosmic_data/cell1.arc_data"
    write_arc_data(original, axis, spectrum)
    original_bytes = original.read_bytes()
    for cell in range(8):
        values = spectrum.copy()
        if cell == 0:
            values[64] += 3000
        write_arc_data(raw_sample / "raw_data" / f"cell{cell}.arc_data", axis, values)
    write_arc_data(raw_sample / "cosmic_data/previous.arc_data", axis, spectrum)
    monkeypatch.setattr(unlabeled_inference, "analyze_date", lambda *_: {"status": "ready", "scale": 1, "offset": 0.5})
    summary = unlabeled_inference.run_unlabeled_inference(tmp_path, date_dir, predictor=_sample_predictor())

    assert summary["succeeded_folder_count"] == 2
    assert [(row["folder"], row["total_count"]) for row in summary["folders"]] == [("CS01", 1), ("CS02", 8)]
    assert original.read_bytes() == original_bytes
    np.testing.assert_allclose(read_arc_data(cosmic_sample / "shift_data/cell1.arc_data")[0], axis + 0.5)
    assert not (raw_sample / "cosmic_data/previous.arc_data").exists()
    assert read_arc_data(raw_sample / "cosmic_data/cell0.arc_data")[1][64] < 110
    assert (Path(summary["result_dir"]) / "CS01/predictions.csv").is_file()


@pytest.mark.parametrize("status", ["ready", "failed"])
def test_failed_inference_keeps_previous_outputs(tmp_path, monkeypatch, status):
    date = tmp_path / "inference_data/20261113"
    axis = np.linspace(200, 2000, 160)
    write_arc_data(date / "CS01/cosmic_data/cell.arc_data", axis, 100 + np.sin(axis / 80))
    result = date.parent / "result" / date.name
    failed = result.parent / ".failed" / date.name
    previous = [result / "summary.json", result / "shift/affine.json", date / "CS01/shift_data/cell.arc_data"]
    for path in previous:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"previous")

    def analyze(source, root):
        path = root / source.name / "shift/affine.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"new")
        return {"status": status, "scale": 1, "offset": 0.5}

    monkeypatch.setattr(unlabeled_inference, "analyze_date", analyze)
    predictor = _sample_predictor()
    predictor.predict_tensor = Mock(side_effect=RuntimeError("injected failure"))
    if status == "failed":
        with pytest.raises(RuntimeError, match=r"\.failed"):
            unlabeled_inference.run_unlabeled_inference(tmp_path, date, predictor=predictor)
    else:
        summary = unlabeled_inference.run_unlabeled_inference(tmp_path, date, predictor=predictor)
        assert Path(summary["result_dir"]) == failed
        assert summary["succeeded_folder_count"] == 0
        assert "injected failure" in (failed / "CS01/predictions.csv").read_text(encoding="utf-8")
    assert all(path.read_bytes() == b"previous" for path in previous)
    assert (failed / "shift/affine.json").read_bytes() == b"new"


def test_predictor_cache_tracks_model_snapshot_and_manifest(tmp_path, monkeypatch):
    paths = [tmp_path / name for name in (MODEL_FILE_NAME, SHARED_CONFIG_NAME, HIERARCHY_META_FILE_NAME)]
    for path in paths:
        path.write_bytes(b"old")
    monkeypatch.setattr("ramanv2.inference.predictor.load_predictor", lambda *_: object())
    current = sample_inference._get_cached_predictor(tmp_path)
    for path in paths:
        assert sample_inference._get_cached_predictor(tmp_path) is current
        modified = path.stat().st_mtime_ns
        path.write_bytes(b"updated")
        os.utime(path, ns=(modified, modified))
        new = sample_inference._get_cached_predictor(tmp_path)
        assert new is not current
        os.utime(path, ns=(modified, modified + 2_000_000_000))
        current = sample_inference._get_cached_predictor(tmp_path)
        assert current is not new


@pytest.mark.parametrize(("succeeded", "failed", "message"), [(0, 1, "error"), (1, 1, "warning"), (1, 0, "warning")])
def test_inference_page_reports_failures(tmp_path, monkeypatch, succeeded, failed, message):
    date = tmp_path / "inference_data/20261113"
    date.mkdir(parents=True)
    context = MagicMock(project_root=tmp_path, dataset_id="sample")
    context.dataset_spec.dataset_dir = tmp_path
    ui = MagicMock()
    ui.columns.return_value = (ui, ui)
    ui.selectbox.side_effect = lambda _, labels, **kwargs: labels[0]
    monkeypatch.setattr(sample_inference, "st", ui)
    monkeypatch.setattr(sample_inference, "render_stats", Mock())
    monkeypatch.setattr(sample_inference, "list_page_experiment_dirs", lambda *_: [tmp_path / "exp"])
    meta = {"trained": True, "levels": [{"name": "level_1", "display_name": "类别"}], "class_names": ["AA"]}
    monkeypatch.setattr(sample_inference, "load_hierarchy_meta", lambda _: meta)
    monkeypatch.setattr(sample_inference, "_get_cached_predictor", Mock())
    report = {
        "folder_count": succeeded + failed, "succeeded_folder_count": succeeded, "failed_folder_count": failed,
        "folders": [{"failed_count": 1}], "result_dir": str(tmp_path),
    }
    monkeypatch.setattr(sample_inference, "run_unlabeled_inference", Mock(return_value=report))
    if not succeeded:
        write_json(date.parent / "result" / date.name / "summary.json", {"experiment_dir": str(tmp_path / "old")})

    sample_inference.render_sample_inference_page(context)

    ui.success.assert_not_called()
    getattr(ui, message).assert_called_once()
    if not succeeded:
        assert "上次" in ui.subheader.call_args.args[0]
        assert "其他实验" in ui.warning.call_args.args[0]
