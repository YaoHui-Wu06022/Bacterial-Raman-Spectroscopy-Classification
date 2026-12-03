import ast
import importlib
import json
from graphlib import TopologicalSorter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from ramanv2.cli.main import main
from ramanv2.common.file_ops import write_json
from ramanv2.data.arc_data import read_arc_data, write_arc_data
from ramanv2.data.datasets import load_dataset_config, write_dataset_config
from ramanv2.packaging.platform_bundle import build_platform_bundle, restore_data_archive
from ramanv2.spectra.affine import evaluate_pseudo_voigt
from ramanv2.spectra.cosmic import FolderCosmicOptions, remove_folder_cosmic_rays
from ramanv2.ui import page_context


ROOT = Path(__file__).resolve().parents[1]


def test_cleaning_and_supplement_review_entrypoints(tmp_path):
    from ramanv2.pipeline.state import PipelineState, load_pipeline_state, write_pipeline_state
    from ramanv2.ui.page_views.cleaning import render_cleaning_page
    from tools.review_extra_data import archive_spectra

    assert callable(render_cleaning_page)
    supplemental = tmp_path / "extra_data"
    source = supplemental / "A1"
    axis = np.linspace(600, 1800, 32)
    write_arc_data(source / "cell1.arc_data", axis, axis)
    state_path = tmp_path / "pipeline.db"
    state = PipelineState(dataset_builds={"full_init": {"status": "ready"}})
    write_pipeline_state(state_path, state)

    page = AppTest.from_string(
        "import streamlit as st\n"
        "from tools.review_extra_data import render_review\n"
        "render_review(st.session_state.root, st.session_state.state_path)\n"
    )
    page.session_state.root = tmp_path
    page.session_state.state_path = state_path
    page.run()
    assert not page.exception
    assert page.selectbox[0].value == "A1"

    assert archive_spectra(supplemental, source, {"A1/cell1.arc_data"}, state_path) == 1
    report = load_pipeline_state(state_path).dataset_builds["full_init"]
    assert report["status"] == "pending"
    assert report["supplement_pending"] is True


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


def test_independent_test_defaults_reload_from_dataset_config(tmp_path):
    from ramanv2.pipeline.supplement import SupplementGroup, SupplementPlan

    dataset = tmp_path / "dataset" / "fixture"
    config_path = write_dataset_config(dataset, "Fixture", [], dataset_id="PB")

    page = AppTest.from_string(
        "import streamlit as st\n"
        "from ramanv2.ui.page_context import build_page_context\n"
        "from ramanv2.ui.page_views.dataset_acquisition import _render_test_selection\n"
        "context = build_page_context('PB', project_root=st.session_state.root)\n"
        "candidates = [f'20240525/SHO{i:02d}' for i in (6, 1, 4, 2, 3)]\n"
        "candidates += [f'20240525/STHA{i:02d}' for i in (4, 1, 2, 3)]\n"
        "_render_test_selection(context, candidates, 'test_selection', "
        "'Test selection', st.session_state.supplement_plan)\n",
        default_timeout=20,
    )
    page.session_state["root"] = tmp_path
    page.session_state["supplement_plan"] = None
    page.run()
    assert not page.exception
    assert page.multiselect[0].value == ["20240525/SHO03"]

    group = SupplementGroup("STHA20241104", "STHA", "G", tmp_path, Path("G/STHA20241104"), 1)
    page.session_state["supplement_plan"] = SupplementPlan((group,), (), ())
    page.run()
    assert page.multiselect[0].value == ["20240525/SHO03", "20240525/STHA03"]

    config = load_dataset_config(dataset)
    config["default_test_folders"] = ["20240525/SHO06", "20240525/STHA05"]
    write_json(config_path, config)
    write_dataset_config(dataset, "Renamed", [], dataset_id="PB")
    assert load_dataset_config(dataset)["default_test_folders"] == config["default_test_folders"]
    page.run()
    assert not page.exception
    assert page.multiselect[0].value == ["20240525/SHO06"]

    config["default_test_folders"] = []
    write_json(config_path, config)
    page.run()
    assert not page.exception
    assert page.multiselect[0].value == []


def test_acquisition_builds_train_and_test_on_demand(tmp_path, monkeypatch):
    from ramanv2.data.builders import train_test
    from ramanv2.data.datasets import DatasetRegistry, DatasetSpec
    from ramanv2.data.hierarchy_spec import HierarchySpec

    spec = DatasetSpec(
        "PB", "Fixture", tmp_path, tmp_path / "fixture", ((900.0, 940.0),), HierarchySpec.flat(),
        label_source={"kind": "folder_prefix", "levels": {"prefix": "prefix"}, "prefix_level": "prefix"},
    )
    context = page_context.build_page_context(spec.dataset_id, DatasetRegistry((spec,), spec.dataset_id), tmp_path)
    profile = context.profile()
    train_dir = context.profile_dir(profile) / profile.root_train_clean
    test_dir = context.profile_dir(profile) / profile.root_test
    axis = np.linspace(200, 2000, 240)
    values = 200 + axis / 10 + 30 * np.exp(-((axis - 1000) / 20) ** 2)
    for index in range(8):
        write_arc_data(context.init_root / "A" / "A20240101_01" / f"cell{index}.arc_data", axis, values)
    write_arc_data(context.init_test_root / "B20240102_01" / "cell1.arc_data", axis, values)
    monkeypatch.setattr(train_test, "_resolve_build_worker_count", lambda: 1)

    page = AppTest.from_string(
        "import streamlit as st\n"
        "from ramanv2.ui.page_views.dataset_acquisition import render_dataset_acquisition_page\n"
        "render_dataset_acquisition_page(st.session_state.context)\n"
    )
    page.session_state["context"] = context
    page.run()
    assert not page.exception
    assert not train_dir.exists() and not test_dir.exists()

    page.button(key="build_processed_train").click().run()
    assert not page.exception and not page.error
    assert context.training_dir(profile) == train_dir
    assert len(list((train_dir / "A").glob("*.arc_data"))) == 8
    assert not test_dir.exists()

    page.button(key="build_processed_test").click().run()
    assert not page.exception and not page.error
    test_path, = (test_dir / "B").glob("*.arc_data")
    wavenumbers, _ = read_arc_data(test_path)
    assert wavenumbers.size == 995
    assert wavenumbers[0] == 400 and wavenumbers[-1] == 1800
    assert not ((900 <= wavenumbers) & (wavenumbers <= 940)).any()


def test_dataset_bad_bands_parsing_and_inference_dates(tmp_path):
    from ramanv2.inference.unlabeled_inference import INFERENCE_DATA_DIR_NAME, list_inference_dates
    from ramanv2.ui.page_views.dataset_config import _format_bad_bands, _parse_bad_bands

    bands = ((900.0, 940.0), (1000.0, 1010.5))
    assert _parse_bad_bands(_format_bad_bands(bands)) == bands
    assert _parse_bad_bands("900-940，1000~1010.5; 1200-1210") == bands + ((1200.0, 1210.0),)

    dataset_dir = tmp_path / "dataset" / "PB"
    date_dir = dataset_dir / INFERENCE_DATA_DIR_NAME / "20240525"
    date_dir.mkdir(parents=True)
    assert list_inference_dates(dataset_dir) == [date_dir.resolve()]
