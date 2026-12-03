from pathlib import Path

import numpy as np
import pytest
import torch

from ramanv2.data.arc_data import write_arc_data
from ramanv2.experiments.run_manifest import build_hierarchy_entry, build_hierarchy_meta, write_hierarchy_meta
from ramanv2.core.config import build_config
from ramanv2.core.input_spec import build_input_spec
from ramanv2.experiments.run_context import open_experiment_context
from ramanv2.data.hierarchy_spec import HierarchyLevel, HierarchySpec
from ramanv2.data.runtime.index import DatasetIndex
from ramanv2.data.runtime.input import InputPreprocessor
from ramanv2.experiments.data_context import load_experiment_data_context
from ramanv2.experiments.run_manifest import resolve_slot_target
from ramanv2.modeling.factory import build_model
from ramanv2.modeling.model_spec import build_model_spec
from ramanv2.inference.predictor import load_predictor
from ramanv2.experiments.split import save_split_files
from ramanv2.training.split import build_split_indices


def build_experiment_fixture(tmp_path, hierarchical):
    train_dir = tmp_path / "\u5149\u8c31"
    experiment_dir = tmp_path / "experiment"
    hierarchy = HierarchySpec.flat()
    groups = ("A", "B", "C")
    if hierarchical:
        hierarchy = HierarchySpec(
            (HierarchyLevel("level_1", "group", True), HierarchyLevel("level_2", "prefix")),
            {},
            explicit=True,
        )
        groups = ("A/AA", "A/AB", "B/BA")
    axis = np.linspace(400, 1800, 32)
    intensity = np.arange(32, dtype=np.float32)
    for group in groups:
        for number in range(1, 5):
            write_arc_data(train_dir / group / f"cell{number}.arc_data", axis, intensity + number)

    index = DatasetIndex(train_dir, hierarchy=hierarchy)
    config = build_config(
        dict(label_schema=hierarchy.label_schema, target_points=32, bad_bands=[],
             smooth_use=False, backbone_type="direct", encoder_type="none", transformer_dim=8)
    )
    spec = build_model_spec(config.model, build_input_spec(config.input))
    open_experiment_context(experiment_dir, config)
    train, validation = build_split_indices(index, 0.5, 42)
    save_split_files(index, train, validation, experiment_dir)

    def write_slot(relative_dir):
        run_dir = experiment_dir / relative_dir
        run_dir.mkdir(parents=True)
        model = build_model(2 if hierarchical else 3, spec)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.head.bias[-1] = 1
        torch.save(model.state_dict(), run_dir / "model.pt")
        return build_hierarchy_entry(relative_dir, f"{relative_dir}/model.pt",
                                     child_ids=[0, 1] if "/" in relative_dir else None)

    first_entry = write_slot("level_1")
    parent_entries = {"level_2": {"0": write_slot("level_2/level_2_0")}} if hierarchical else {}
    meta = build_hierarchy_meta(
        **index.hierarchy_metadata,
        level_models={"level_1": first_entry},
        parent_models=parent_entries,
        label_schema=hierarchy.label_schema,
        hierarchy=index.hierarchy.to_payload(),
    )
    write_hierarchy_meta(experiment_dir / "hierarchy_meta.json", meta)
    return experiment_dir, train_dir, intensity, train, validation


def test_saved_hierarchical_experiment_and_predictor(tmp_path):
    from ramanv2.analysis.interpret import build_slot_task

    experiment, train_dir, intensity, train, validation = build_experiment_fixture(tmp_path, True)
    context = load_experiment_data_context(experiment, train_dir)
    assert context.dataset_index.get_class_names("level_1") == ["A", "B"]
    np.testing.assert_array_equal(context.train_indices, train)
    np.testing.assert_array_equal(context.validation_indices, validation)
    inputs = InputPreprocessor(context.input_spec, torch.device("cpu")).preprocess_intensity(intensity)
    assert inputs.shape == (1, 1, 32)
    assert inputs.mean().item() == pytest.approx(0, abs=1e-6)
    predictor = load_predictor(experiment, "cpu", "level_2")
    assert predictor.predict_tensor(inputs, top_k=1)[0].class_id == 2
    run_dir = experiment / "level_2" / "level_2_0"
    assert resolve_slot_target(run_dir) == ("level_2", 0)
    parent_predictor = load_predictor(run_dir, "cpu", "level_2")
    assert parent_predictor.predict_batch_class_ids(inputs) == [1]
    slot_context = load_experiment_data_context(run_dir, train_dir)
    task = build_slot_task(slot_context, "level_2")
    assert task.class_ids == (0, 1)
    assert len(task.train_indices) == len(task.validation_indices) == 4


def test_independent_test_samples_ten_distinct_cells(tmp_path, monkeypatch):
    from random import Random

    from ramanv2.evaluation.independent_test import _scan_test_set
    from ramanv2.inference import spectrum_input

    monkeypatch.setattr(spectrum_input, "random", Random(42))
    cell_by_path = {}
    for name, prefix in (("AB", ""), ("KP", "KP20231221_01_")):
        folder = tmp_path / name
        folder.mkdir()
        for cell in range(1, 13):
            for suffix in (f"cell{cell:02d}_000", f"CELL{cell}_001"):
                path = folder / f"{prefix}{suffix}.arc_data"
                path.touch()
                cell_by_path[path] = cell

    folders, paths, _ = _scan_test_set(tmp_path)
    assert folders == ["AB", "KP"]
    assert len(paths) == 20
    for name in folders:
        assert len({cell_by_path[path] for path in paths if path.parent.name == name}) == 10


@pytest.mark.parametrize(
    ("hierarchical", "slot", "folders"),
    [
        (False, "level_1", ("A", "C", "Z")),
        (True, "level_2/level_2_0", ("AA", "AB", "BA")),
    ],
)
def test_independent_baseline_reuses_validation_fit_and_samples(
    tmp_path, monkeypatch, hierarchical, slot, folders
):
    from csv import DictReader

    from ramanv2.common.file_ops import read_json
    from ramanv2.evaluation import pca_svm
    from ramanv2.evaluation.independent_test import evaluate_test_set
    from ramanv2.evaluation import slot_flow

    experiment, train_dir, intensity, _, _ = build_experiment_fixture(tmp_path, hierarchical)
    run_dir = experiment / slot
    test_dir = tmp_path / "test"
    axis = np.linspace(400, 1800, 32)
    for index, path in enumerate(sorted(train_dir.rglob("*.arc_data")), start=1):
        write_arc_data(path, axis, intensity + index * np.sin(intensity / (index + 2)))
    for folder in folders:
        for cell in (1, 2):
            write_arc_data(test_dir / folder / f"cell{cell}.arc_data", axis, intensity + cell)

    spec = pca_svm.BaselineSpec()
    bundle = slot_flow.evaluate_slot_bundle(run_dir, device="cpu", baseline_spec=spec, train_dir=train_dir)
    assert bundle.model_metrics["summary"]["support"] == bundle.baseline_metrics["summary"]["support"]
    assert (run_dir / "pca_svm.joblib").is_file()

    def fail_if_fitted(*args, **kwargs):
        pytest.fail("Independent test should reuse the validation baseline")

    monkeypatch.setattr(pca_svm, "_fit_baseline", fail_if_fitted)
    report = evaluate_test_set(run_dir, "cpu", test_dir, 1, train_dir, baseline_spec=spec)
    assert report["sample_count"] == report["covered_class_count"] == 2
    assert report["class_count"] == (2 if hierarchical else 3)
    assert report["macro_f1"] == pytest.approx(1 / 3)
    model_dir = Path(report["result_dir"])
    baseline_dir = Path(report["baseline_result_dir"])
    sample_lists = []
    for result_dir in (model_dir, baseline_dir):
        with (result_dir / "test_eval_results.csv").open(encoding="utf-8", newline="") as stream:
            sample_lists.append([(row["path"], row["label_true"]) for row in DictReader(stream)])
        metrics = read_json(result_dir / "metrics.json")
        assert metrics["summary"]["support"] == 2
        assert metrics["folder"]["folder_count"] == 2
        assert (result_dir / "confusion_matrix.png").is_file()
    assert sample_lists[0] == sample_lists[1]
    assert "PCA-SVM" in slot_flow.format_test_report(report, baseline_enable=True)


def test_level_summary_writes_parent_known_and_cascade_reports(tmp_path, monkeypatch):
    from ramanv2.common.file_ops import read_json
    from ramanv2.data import profiles
    from ramanv2.data.datasets import DatasetRegistry, DatasetSpec
    from ramanv2.evaluation.level_summary import summarize_level_results
    from ramanv2.experiments.run_manifest import load_hierarchy_meta

    experiment, train_dir, intensity, _, _ = build_experiment_fixture(tmp_path, True)
    dataset_dir = tmp_path / "dataset_root"
    dataset_dir.mkdir()
    train_dir.rename(dataset_dir / "train")
    meta = load_hierarchy_meta(experiment / "hierarchy_meta.json")
    hierarchy = HierarchySpec.from_payload(meta["hierarchy"])
    spec = DatasetSpec("PB", "fixture", tmp_path, dataset_dir, (), hierarchy)
    registry = DatasetRegistry((spec,), spec.dataset_id)
    monkeypatch.setattr(profiles, "_load_registry", lambda root: registry)
    for prefix in ("AA", "AB", "BA"):
        name = f"{prefix}20240101_01"
        write_arc_data(
            spec.dataset_dir / "test" / name / f"{name}_cell1.arc_data", np.linspace(400, 1800, 32), intensity
        )

    report = summarize_level_results(experiment, "level_2", "cpu")
    summary_path = experiment / "level_2" / "level_summary"
    assert Path(report["level_summary_dir"]) == summary_path
    for mode, expected_accuracy in (("parent_known", 2 / 3), ("cascade", 1 / 3)):
        test_result = summary_path / mode / "test_result"
        metrics = read_json(test_result / "metrics.json")
        assert metrics["summary"]["support"] == 3
        assert metrics["summary"]["accuracy"] == pytest.approx(expected_accuracy)
        assert metrics["folder"]["folder_count"] == 3
        assert (test_result / "summary.txt").is_file()
    inference_dir = summary_path / "cascade" / "test_result" / "inference_result"
    assert (inference_dir / "summary.json").is_file()
    assert not (inference_dir / "summary.txt").exists()

    from ramanv2.inference import cascade

    previous = {path.relative_to(summary_path): path.read_bytes() for path in summary_path.rglob("*") if path.is_file()}

    def fail_cascade(*args, **kwargs):
        raise RuntimeError("simulated inference failure")

    monkeypatch.setattr(cascade, "run_experiment_inference", fail_cascade)
    with pytest.raises(RuntimeError, match="simulated inference failure"):
        summarize_level_results(experiment, "level_2", "cpu")
    assert previous == {path.relative_to(summary_path): path.read_bytes() for path in summary_path.rglob("*") if path.is_file()}


def test_experiment_group_snapshot_matches_requested_split(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ramanv2.experiments.snapshot import load_run_snapshot
    from ramanv2.training import experiment_group

    _, train_dir, _, _, _ = build_experiment_fixture(tmp_path, False)
    selection = SimpleNamespace(
        dataset_dir=train_dir.parent, hierarchy=HierarchySpec.flat(),
        profile=SimpleNamespace(root_train_clean=train_dir.name, profile_id="SAMPLE"),
        spec=SimpleNamespace(dataset_id="SAMPLE", bad_bands=(), directory=train_dir.parent),
    )
    monkeypatch.setattr(experiment_group, "resolve_selection", lambda **kwargs: selection)
    report = experiment_group.build_experiment_group("SAMPLE", "review", seed=123, train_ratio=0.75,
                                                     project_root=tmp_path)
    config = load_run_snapshot(report["experiments"]["main"]["experiment_dir"]).config
    assert config.execution.seed == 123
    assert config.training.train_split == 0.75
    assert report["train_count"] == 9


def test_resume_without_checkpoint_preserves_existing_experiment(tmp_path):
    from types import SimpleNamespace

    from ramanv2.experiments.snapshot import load_run_snapshot
    from ramanv2.training.workflow import TrainRequest, run_training

    experiment, train_dir, _, _, _ = build_experiment_fixture(tmp_path, False)
    slot = experiment / "level_1"
    config = load_run_snapshot(slot).config
    selection = SimpleNamespace(hierarchy=HierarchySpec.flat())
    previous = (slot / "model.pt").read_bytes()
    with pytest.raises(FileNotFoundError, match="checkpoint.pt"):
        run_training(TrainRequest(config, "level_1", train_dir=train_dir, resume_run_dir=slot, selection=selection))
    assert (slot / "model.pt").read_bytes() == previous
    assert not (slot / "logs").exists()


def test_training_checkpoint_round_trip(tmp_path):
    from ramanv2.training.checkpoint import restore_training_checkpoint, write_training_checkpoint

    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    scheduler.step()
    checkpoint = tmp_path / "checkpoint.pt"
    write_training_checkpoint(checkpoint, 3, model, optimizer, scheduler, 0.75, 2, 1, torch.ones(2))
    restored = torch.nn.Linear(2, 2)
    restored_optimizer = torch.optim.AdamW(restored.parameters())
    restored_scheduler = torch.optim.lr_scheduler.StepLR(restored_optimizer, 1)
    result = restore_training_checkpoint(
        checkpoint, restored, restored_optimizer, restored_scheduler, torch.device("cpu"), lambda _: None
    )
    assert result[:4] == (4, 0.75, 2, 1)
    torch.testing.assert_close(result[4], torch.ones(2))
    torch.testing.assert_close(restored.weight, model.weight)
    assert restored_scheduler.state_dict() == scheduler.state_dict()
    assert restored_optimizer.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
