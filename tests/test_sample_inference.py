from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ramanv2.core.config import InputConfig
from ramanv2.core.input_spec import build_input_spec
from ramanv2.data.arc_data import read_arc_data, write_arc_data
from ramanv2.inference import unlabeled_inference
from ramanv2.inference.predictor import Prediction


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
    config = InputConfig(target_points=32, bad_bands=((900.0, 940.0),))
    predictor = SimpleNamespace(
        device="cpu", parent_labels=None, input_config=config, input_spec=build_input_spec(config),
        predict_level="level_1", resolve_target_class_names=lambda: ("AA",),
        predict_tensor=lambda *_: [Prediction("AA", 1.0, 0)],
    )

    summary = unlabeled_inference.run_unlabeled_inference(tmp_path, date_dir, predictor=predictor)

    assert summary["succeeded_folder_count"] == 2
    assert [(row["folder"], row["total_count"]) for row in summary["folders"]] == [("CS01", 1), ("CS02", 8)]
    assert original.read_bytes() == original_bytes
    np.testing.assert_allclose(read_arc_data(cosmic_sample / "shift_data/cell1.arc_data")[0], axis + 0.5)
    assert not (raw_sample / "cosmic_data/previous.arc_data").exists()
    assert read_arc_data(raw_sample / "cosmic_data/cell0.arc_data")[1][64] < 110
    assert (Path(summary["result_dir"]) / "CS01/predictions.csv").is_file()
