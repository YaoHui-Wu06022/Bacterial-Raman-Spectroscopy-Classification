import ast
import importlib
import json
import os
from graphlib import TopologicalSorter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from ramanv2.cli.main import main
from ramanv2.common.file_ops import read_json, write_json
from ramanv2.data.arc_data import read_arc_data, write_arc_data
from ramanv2.data.datasets import write_dataset_config
from ramanv2.data.profiles import resolve_selection
from ramanv2.packaging.platform_bundle import build_platform_bundle, restore_data_archive
from ramanv2.spectra.affine import evaluate_pseudo_voigt
from ramanv2.spectra.cosmic import FolderCosmicOptions, remove_folder_cosmic_rays


ROOT = Path(__file__).resolve().parents[1]


def test_package_dependencies_and_notebook_imports():
    dependencies = {}
    package = ROOT / "ramanv2"
    for source in package.rglob("*.py"):
        owner = source.relative_to(package).parts[0]
        if not owner.endswith(".py"):
            neighbors = dependencies.setdefault(owner, set())
            for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
                modules = (
                    (node.module,) if isinstance(node, ast.ImportFrom)
                    else tuple(item.name for item in node.names) if isinstance(node, ast.Import)
                    else ()
                )
                for module in modules:
                    if module and module.startswith("ramanv2."):
                        imported = module.split(".")[1]
                        if imported != owner:
                            neighbors.add(imported)
    assert "training" not in dependencies["data"] | dependencies["evaluation"]
    assert "evaluation" not in dependencies["analysis"]
    assert "inference" not in dependencies["modeling"]
    assert not ({"training", "inference", "evaluation", "analysis"} & dependencies["experiments"])
    assert set(TopologicalSorter(dependencies).static_order()) == set(dependencies) | {"common", "spectra"}

    for notebook in sorted((ROOT / "notebooks").glob("*.ipynb")):
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        for cell in cells:
            if cell["cell_type"] != "code":
                continue
            source = "".join(line for line in cell["source"] if not line.lstrip().startswith(("%", "!")))
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("ramanv2."):
                    module = importlib.import_module(node.module)
                    assert all(hasattr(module, item.name) for item in node.names), (notebook, node.module)
                elif isinstance(node, ast.Import):
                    for item in node.names:
                        if item.name.startswith("ramanv2."):
                            importlib.import_module(item.name)


def test_spectrum_kernels_match_reference():
    rng = np.random.default_rng(42)
    values = np.tile(np.linspace(1, 4, 64), (10, 1)) + rng.normal(0, 0.01, (10, 64))
    values[0, 30] += 15
    result = remove_folder_cosmic_rays(values, FolderCosmicOptions(enable=True))
    assert result.status == "applied"
    assert result.stats[0].removed_points == 1
    assert result.cleaned[0, 30] == pytest.approx(2.42720183161803)
    assert result.cleaned.sum() == pytest.approx(1599.7820010153791)
    peaks = evaluate_pseudo_voigt(np.array([600., 610., 620.]), 1., 0., 10., 610., 5., 0.5)
    np.testing.assert_allclose(peaks, [1.29419394, 11., 1.29419394])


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

    # Unchanged rebuild should reuse previous data.npz without reading any .arc_data file
    read_calls: list[Path] = []
    real_read = platform_bundle.read_arc_data

    def tracked_read(path):
        read_calls.append(Path(path))
        return real_read(path)

    monkeypatch.setattr(platform_bundle, "read_arc_data", tracked_read)
    build_platform_bundle("PB", bundle_base / "20261204_02", bundle_root)
    assert read_calls == []

    # Modifying one file should only re-read that single file and still restore accurately
    write_arc_data(dataset / "init" / "A" / "cell2.arc_data", axis, axis + 5)
    updated = build_platform_bundle("PB", bundle_base / "20261204_03", bundle_root)
    assert [path.name for path in read_calls] == ["cell2.arc_data"]
    restore_updated = tmp_path / "restored_updated"
    restore_data_archive(updated["data_archive"]["output_path"], restore_updated)
    restored2 = restore_updated / dataset.relative_to(bundle_root)
    np.testing.assert_array_equal(read_arc_data(restored2 / "init" / "A" / "cell2.arc_data"), np.stack([axis, axis + 5]))


def test_taxonomy_archive_loads_without_mapping_cache(tmp_path):
    root = tmp_path / "project"
    package = root / "ramanv2"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    dataset = root / "dataset" / "fixture"
    write_dataset_config(
        dataset, "Fixture", [], dataset_id="PB",
        taxonomy="taxonomy.json",
    )
    config_path = dataset / "dataset.json"
    config = read_json(config_path)
    config["default_test_folders"] = ["20261204/ABC01"]
    write_json(config_path, config)
    write_dataset_config(dataset, "Renamed", [(900, 940)], dataset_id="PB", cosmic_removal={"enable": False})
    assert read_json(config_path) == {
        "dataset_id": "PB", "display_name": "Renamed", "bad_bands": [[900, 940]],
        "taxonomy": "taxonomy.json", "default_test_folders": ["20261204/ABC01"],
    }
    taxonomy = write_json(dataset / "taxonomy.json", {
        "version": 3,
        "levels": ["genus", "species"],
        "prefix_level": "species",
        "grouping_key": "genus",
        "rows": {"ABC": {"genus": "Example", "species": "ABC"}},
        "labels": {"genus": "Genus", "species": "Species"},
    })
    axis = np.arange(4, dtype=np.float32)
    write_arc_data(dataset / "init" / "Example" / "ABC20261204_01" / "cell1.arc_data", axis, axis + 1)
    stale = write_json(dataset / ".raman_pipeline" / "dataset_mapping.json", {"rows": {}})

    bundle = build_platform_bundle("PB", tmp_path / "bundle", root)
    restore_root = tmp_path / "restored"
    restore_data_archive(bundle["data_archive"]["output_path"], restore_root)

    restored = restore_root / dataset.relative_to(root)
    assert (restored / "taxonomy.json").read_bytes() == taxonomy.read_bytes()
    assert not (restored / stale.relative_to(dataset)).exists()
    before = resolve_selection("PB", project_root=root).hierarchy
    after = resolve_selection("PB", project_root=restore_root).hierarchy
    assert before.signature() == after.signature()
    assert after.init_relative_dir("ABC20261204_01") == Path("Example")
    assert after.levels[1].display_name == "Species"
    (restored / "taxonomy.json").unlink()
    with pytest.raises(FileNotFoundError, match="taxonomy.json"):
        resolve_selection("PB", project_root=restore_root)


def test_flat_dataset_maps_prefixes_from_init_without_taxonomy(tmp_path):
    dataset = tmp_path / "dataset" / "food"
    write_dataset_config(dataset, "Fixture", [], dataset_id="FBB")
    (dataset / "init" / "Ecoli").mkdir(parents=True)
    spec = resolve_selection("FBB", project_root=tmp_path).spec

    assert spec.hierarchy.is_flat
    assert spec.hierarchy.init_relative_dir("Ecoli20261204_01") == Path("Ecoli")
    assert spec.load_mapping().prefix_to_group() == {"ECOLI": "Ecoli"}
    assert not spec.metadata_dir.exists()


def test_archive_reuse_is_scoped_to_source_root(tmp_path):
    axis = np.arange(4, dtype=np.float32)
    bundle_base = tmp_path / "archives"
    for index in (1, 2):
        root = tmp_path / f"project{index}"
        package = root / "ramanv2"
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
        dataset = root / "dataset" / "sample"
        write_dataset_config(dataset, "Fixture", [], dataset_id="PB", is_default=True)
        spectrum = dataset / "init" / "A" / "cell1.arc_data"
        write_arc_data(spectrum, axis, axis + index)
        os.utime(spectrum, ns=(1_700_000_000_000_000_000,) * 2)
        stats = spectrum.stat()
        if index == 1:
            first_stamp = (stats.st_size, stats.st_mtime_ns)
        else:
            assert (stats.st_size, stats.st_mtime_ns) == first_stamp
        bundle = build_platform_bundle("PB", bundle_base / str(index), root)
        with np.load(bundle["data_archive"]["output_path"], allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["intensities"], axis + index)


@pytest.mark.parametrize("add_spectrum", [False, True])
def test_archive_rebuilds_if_cached_payload_is_invalid(tmp_path, add_spectrum):
    root = tmp_path / "project"
    package = root / "ramanv2"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    dataset = root / "dataset" / "sample"
    write_dataset_config(dataset, "Fixture", [], dataset_id="PB", is_default=True)
    axis = np.arange(4, dtype=np.float32)
    write_arc_data(dataset / "init" / "A" / "cell1.arc_data", axis, axis + 1)

    bundle_base = tmp_path / "archives"
    previous = build_platform_bundle("PB", bundle_base / "01", root)
    damaged_path = previous["data_archive"]["output_path"]
    with np.load(damaged_path, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays["intensities"] = arrays["intensities"][:-1]
    np.savez(damaged_path, **arrays)

    if add_spectrum:
        write_arc_data(dataset / "init" / "A" / "cell2.arc_data", axis, axis + 2)
    bundle = build_platform_bundle("PB", bundle_base / "02", root)
    restore_root = tmp_path / "restored"
    report = restore_data_archive(bundle["data_archive"]["output_path"], restore_root)
    assert report["sample_counts"] == {"init": 1 + add_spectrum}
    restored = restore_root / dataset.relative_to(root) / "init" / "A"
    np.testing.assert_array_equal(read_arc_data(restored / "cell1.arc_data"), np.stack([axis, axis + 1]))
    if add_spectrum:
        np.testing.assert_array_equal(read_arc_data(restored / "cell2.arc_data"), np.stack([axis, axis + 2]))


def test_cli_resolves_unicode_dataset_by_id(tmp_path, monkeypatch, capsys):
    from ramanv2.data import profiles
    from ramanv2.data.datasets import load_dataset_registry

    dataset_root = tmp_path / "dataset"
    dataset = dataset_root / "\u5149\u8c31"
    write_dataset_config(dataset, "Fixture", [], dataset_id="PB", is_default=True)
    monkeypatch.setattr(profiles, "_load_registry", lambda root: load_dataset_registry(dataset_root))
    assert main(["pipeline", "clean-status", "--dataset", "PB"]) == 0
    assert json.loads(capsys.readouterr().out)["affine_completed_dates"] == []
