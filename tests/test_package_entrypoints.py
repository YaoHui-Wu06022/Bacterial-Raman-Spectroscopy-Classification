import ast
import importlib
import json
from graphlib import TopologicalSorter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from ramanv2.cli.main import main
from ramanv2.data.arc_data import read_arc_data, write_arc_data
from ramanv2.data.datasets import write_dataset_config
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


def test_archive_round_trip_with_unicode_data_root(tmp_path):
    bundle_root = tmp_path / "bundle_source"
    source_package = bundle_root / "ramanv2"
    source_package.mkdir(parents=True)
    (source_package / "__init__.py").write_text('"""fixture"""\n', encoding="utf-8")
    dataset = bundle_root / "dataset" / "\u5149\u8c31"
    write_dataset_config(dataset, "Fixture", [], dataset_id="PB", is_default=True)
    axis = np.arange(4, dtype=np.float32)
    for stage in ("init", "init_test"):
        write_arc_data(dataset / stage / "A" / "cell1.arc_data", axis, axis + 1)

    bundle = build_platform_bundle("PB", tmp_path / "archives", bundle_root)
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


def test_cli_resolves_unicode_dataset_by_id(tmp_path, monkeypatch, capsys):
    from ramanv2.data import profiles
    from ramanv2.data.datasets import load_dataset_registry

    dataset_root = tmp_path / "dataset"
    dataset = dataset_root / "\u5149\u8c31"
    write_dataset_config(dataset, "Fixture", [], dataset_id="PB", is_default=True)
    monkeypatch.setattr(profiles, "_load_registry", lambda root: load_dataset_registry(dataset_root))
    assert main(["pipeline", "clean-status", "--dataset", "PB"]) == 0
    assert json.loads(capsys.readouterr().out)["affine_completed_dates"] == []
