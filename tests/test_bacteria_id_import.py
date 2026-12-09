import numpy as np
import pytest


def test_bacteria_id_import_sorts_axis_and_intensity_together(tmp_path, monkeypatch):
    import_bacteria_id = pytest.importorskip("dataset.bacteriaID.import_bacteria_id")
    source = tmp_path / "source"
    source.mkdir()
    axis = np.arange(1000, 2000, dtype=np.float64)[::-1]
    strength = axis / 2000
    np.save(source / "wavenumbers.npy", axis)
    np.save(source / "X_reference.npy", [strength])
    np.save(source / "y_reference.npy", [0])
    monkeypatch.setattr(import_bacteria_id, "SOURCE_DIR", source)

    ordered_axis, order = import_bacteria_id.load_axis_and_order(source)
    out = tmp_path / "train_ref"
    import_bacteria_id.write_stage(
        "X_reference.npy", out, import_bacteria_id.axis_column(ordered_axis), order,
    )

    stored_axis, stored_strength = np.loadtxt(out / "C. albicans" / "s00000.arc_data").T
    np.testing.assert_array_equal(stored_axis, axis[::-1])
    np.testing.assert_allclose(stored_strength, stored_axis / 2000, rtol=0, atol=1e-6)
