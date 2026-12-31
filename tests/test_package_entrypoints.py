import json
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
import pytest

from ramanv2.cli.main import main
from ramanv2.data import profiles
from ramanv2.data.arc_data import read_arc_data, write_arc_data
from ramanv2.data.datasets import load_dataset_registry, write_dataset_config
from ramanv2.packaging.platform_bundle import build_platform_bundle, restore_data_archive


def test_cli_and_incremental_archive_with_unicode_data_root(tmp_path, monkeypatch, capsys):
    from ramanv2.packaging import platform_bundle

    bundle_root = tmp_path / "bundle_source"
    source_package = bundle_root / "ramanv2"
    source_package.mkdir(parents=True)
    (source_package / "__init__.py").write_text('"""fixture"""\n', encoding="utf-8")
    dataset = bundle_root / "dataset" / "\u5149\u8c31"
    write_dataset_config(dataset, "Fixture", [], dataset_id="PB", is_default=True)
    axis = np.arange(4, dtype=np.float32)
    for stage in ("init", "init_test"):
        write_arc_data(dataset / stage / "A" / "cell1.arc_data", axis, axis + 1)
    write_arc_data(dataset / "init" / "A" / ".cache" / "ignored.arc_data", axis, axis)

    bundle_base = tmp_path / "archives"
    bundle = build_platform_bundle("PB", bundle_base / "20261204_01", bundle_root)
    with ZipFile(bundle["package_archive"]["output_path"]) as archive:
        assert archive.namelist() == ["ramanv2/__init__.py"]
    read = Mock(wraps=platform_bundle.read_arc_data)
    monkeypatch.setattr(platform_bundle, "read_arc_data", read)
    build_platform_bundle("PB", bundle_base / "20261204_02", bundle_root)
    read.assert_not_called()

    write_arc_data(dataset / "init" / "A" / "cell2.arc_data", axis, axis + 5)
    updated = build_platform_bundle("PB", bundle_base / "20261204_03", bundle_root)
    read.assert_called_once()
    assert read.call_args.args[0].name == "cell2.arc_data"
    restore_root = tmp_path / "restored"
    report = restore_data_archive(updated["data_archive"]["output_path"], restore_root)
    assert report["sample_counts"] == {"init": 2, "init_test": 1}
    restored = restore_root / dataset.relative_to(bundle_root)
    assert (restored / "dataset.json").read_bytes() == (dataset / "dataset.json").read_bytes()
    for stage, cell, offset in (("init", 1, 1), ("init", 2, 5), ("init_test", 1, 1)):
        data = read_arc_data(restored / stage / "A" / f"cell{cell}.arc_data")
        np.testing.assert_array_equal(data, np.stack([axis, axis + offset]))

    for stage in ("init", "init_test"):
        write_arc_data(dataset / stage / "A20250101_01" / f"{stage}.arc_data", axis, axis)
    with pytest.raises(ValueError, match="A20250101_01"):
        build_platform_bundle("PB", bundle_base / "overlap", bundle_root)
    assert not (bundle_base / "overlap/data.npz").exists()

    monkeypatch.setattr(profiles, "_load_registry", lambda root: load_dataset_registry(restored.parent))
    assert main(["pipeline", "clean-status", "--dataset", "PB"]) == 0
    assert json.loads(capsys.readouterr().out)["affine_completed_dates"] == []
