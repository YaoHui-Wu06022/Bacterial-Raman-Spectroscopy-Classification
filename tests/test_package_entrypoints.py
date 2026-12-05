import json
from zipfile import ZipFile

import numpy as np

from ramanv2.cli.main import main
from ramanv2.data.arc_data import read_arc_data, write_arc_data
from ramanv2.data.datasets import write_dataset_config
from ramanv2.packaging.platform_bundle import build_platform_bundle, restore_data_archive


def test_archive_round_trip_with_unicode_data_root(tmp_path, monkeypatch):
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

    bundle_base = tmp_path / "archives"
    bundle = build_platform_bundle("PB", bundle_base / "20261204_01", bundle_root)
    with ZipFile(bundle["package_archive"]["output_path"]) as archive:
        assert archive.namelist() == ["ramanv2/__init__.py"]
    restore_root = tmp_path / "restored"
    report = restore_data_archive(bundle["data_archive"]["output_path"], restore_root)
    assert report["sample_counts"] == {"init": 1, "init_test": 1}
    restored = restore_root / dataset.relative_to(bundle_root)
    assert (restored / "dataset.json").read_bytes() == (dataset / "dataset.json").read_bytes()
    for stage in ("init", "init_test"):
        data = read_arc_data(restored / stage / "A" / "cell1.arc_data")
        np.testing.assert_array_equal(data, np.stack([axis, axis + 1]))

    read_calls = []
    real_read = platform_bundle.read_arc_data

    def tracked_read(path):
        read_calls.append(path)
        return real_read(path)

    monkeypatch.setattr(platform_bundle, "read_arc_data", tracked_read)
    build_platform_bundle("PB", bundle_base / "20261204_02", bundle_root)
    assert read_calls == []

    write_arc_data(dataset / "init" / "A" / "cell2.arc_data", axis, axis + 5)
    updated = build_platform_bundle("PB", bundle_base / "20261204_03", bundle_root)
    assert [path.name for path in read_calls] == ["cell2.arc_data"]
    restore_updated = tmp_path / "restored_updated"
    restore_data_archive(updated["data_archive"]["output_path"], restore_updated)
    restored2 = restore_updated / dataset.relative_to(bundle_root)
    np.testing.assert_array_equal(read_arc_data(restored2 / "init" / "A" / "cell2.arc_data"), np.stack([axis, axis + 5]))


def test_cli_resolves_unicode_dataset_by_id(tmp_path, monkeypatch, capsys):
    from ramanv2.data import profiles
    from ramanv2.data.datasets import load_dataset_registry

    dataset_root = tmp_path / "dataset"
    dataset = dataset_root / "\u5149\u8c31"
    write_dataset_config(dataset, "Fixture", [], dataset_id="PB", is_default=True)
    monkeypatch.setattr(profiles, "_load_registry", lambda root: load_dataset_registry(dataset_root))
    assert main(["pipeline", "clean-status", "--dataset", "PB"]) == 0
    assert json.loads(capsys.readouterr().out)["affine_completed_dates"] == []
