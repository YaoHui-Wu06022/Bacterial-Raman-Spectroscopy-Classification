from pathlib import Path

import numpy as np
import pytest
import torch

from ramanv2.data.arc_data import write_arc_data
from ramanv2.experiments.run_manifest import build_hierarchy_entry, build_hierarchy_meta, write_hierarchy_meta
from ramanv2.core.config import build_config
from ramanv2.core.input_spec import build_input_spec
from ramanv2.experiments.run_context import CHECKPOINT_FILE_NAME, open_experiment_context, resolve_run_dir
from ramanv2.data.hierarchy_spec import HierarchyLevel, HierarchySpec
from ramanv2.data.runtime.index import DatasetIndex
from ramanv2.data.runtime.input import InputPreprocessor
from ramanv2.experiments.data_context import load_experiment_data_context
from ramanv2.experiments.run_manifest import find_experiment_dirs, resolve_slot_level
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

    level = index.level_names[-1]
    run_dir = experiment_dir / level
    run_dir.mkdir(parents=True)
    model = build_model(3, spec)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.head.bias[-1] = 1
    torch.save(model.state_dict(), run_dir / "model.pt")
    meta = build_hierarchy_meta(
        **index.hierarchy_metadata,
        level_models={level: build_hierarchy_entry(level, f"{level}/model.pt")},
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
    predictor = load_predictor(experiment, "cpu")
    assert predictor.predict_tensor(inputs, top_k=1)[0].class_id == 2
    assert predictor.parent_labels.child_to_parent == (0, 0, 1)
    run_dir = experiment / "level_2"
    assert resolve_slot_level(run_dir) == "level_2"
    assert resolve_slot_level(experiment) == "level_2"
    assert predictor.predict_batch_class_ids(inputs) == [2]
    slot_context = load_experiment_data_context(run_dir, train_dir)
    task = build_slot_task(slot_context, "level_2")
    assert task.class_ids == (0, 1, 2)
    assert len(task.train_indices) == len(task.validation_indices) == 6
    with pytest.raises(ValueError, match="末层模型位于 level_2"):
        load_predictor(experiment, "cpu", "level_1")


def test_independent_baseline_reuses_validation_fit_and_samples(tmp_path, monkeypatch):
    from csv import DictReader

    from ramanv2.common.file_ops import read_json
    from ramanv2.evaluation import pca_svm
    from ramanv2.evaluation.independent_test import evaluate_test_set
    from ramanv2.evaluation import slot_flow

    experiment, train_dir, intensity, _, _ = build_experiment_fixture(tmp_path, True)
    run_dir = experiment / "level_2"
    test_dir = tmp_path / "test"
    axis = np.linspace(400, 1800, 32)
    for index, path in enumerate(sorted(train_dir.rglob("*.arc_data")), start=1):
        write_arc_data(path, axis, intensity + index * np.sin(intensity / (index + 2)))
    for folder in ("AA", "AB", "BA"):
        for cell in (1, 2):
            write_arc_data(test_dir / folder / f"cell{cell}.arc_data", axis, intensity + cell)

    spec = pca_svm.BaselineSpec()
    bundle = slot_flow.evaluate_slot_bundle(run_dir, device="cpu", baseline_spec=spec, train_dir=train_dir)
    assert bundle.model_metrics["summary"]["support"] == bundle.baseline_metrics["summary"]["support"]
    baseline_model = run_dir / "pca_svm.joblib"
    baseline_metadata = bundle.baseline_metrics["baseline"]
    assert baseline_metadata["spec"]["pca_components"] == 10
    assert baseline_metadata["pca_components"] == 6
    assert bundle.baseline_mapped_parent_result_dir == bundle.baseline_result_dir / "mapped_parent"
    assert (bundle.baseline_mapped_parent_result_dir / "val_eval_results.csv").is_file()
    assert bundle.baseline_mapped_parent_metrics["baseline"] == baseline_metadata
    assert bundle.baseline_mapped_parent_metrics["summary"]["support"] == 6

    def fail_if_fitted(*args, **kwargs):
        pytest.fail("Independent test should reuse the validation baseline")

    monkeypatch.setattr(pca_svm, "_fit_baseline", fail_if_fitted)
    report = evaluate_test_set(run_dir, "cpu", test_dir, 1, train_dir, baseline_spec=spec)
    assert report["sample_count"] == report["covered_class_count"] == 3
    assert report["class_count"] == 3
    assert report["macro_f1"] == pytest.approx(1 / 6)
    model_dir = Path(report["result_dir"])
    baseline_dir = Path(report["baseline_result_dir"])
    sample_lists = []
    for result_dir in (model_dir, baseline_dir):
        with (result_dir / "test_eval_results.csv").open(encoding="utf-8", newline="") as stream:
            sample_lists.append([(row["path"], row["label_true"]) for row in DictReader(stream)])
        metrics = read_json(result_dir / "metrics.json")
        assert metrics["summary"]["support"] == 3
        assert metrics["folder"]["folder_count"] == 3
        assert (result_dir / "confusion_matrix.png").is_file()
    assert sample_lists[0] == sample_lists[1]
    assert "PCA-SVM" in slot_flow.format_test_report(report, baseline_enable=True)
    assert "PCA-SVM 属级独立测试" in slot_flow.format_test_report(report, baseline_enable=True)
    with (baseline_dir / "test_eval_results.csv").open(encoding="utf-8", newline="") as stream:
        leaf_rows = list(DictReader(stream))
    mapped_dir = baseline_dir / "mapped_parent"
    with (mapped_dir / "test_eval_results.csv").open(encoding="utf-8", newline="") as stream:
        mapped_rows = list(DictReader(stream))
    assert mapped_rows == [
        {
            "path": row["path"],
            "label_true": str(int(row["label_true"] == "2")),
            "label_pred": str(int(row["label_pred"] == "2")),
        }
        for row in leaf_rows
    ]
    assert read_json(mapped_dir / "metrics.json")["folder"]["folder_count"] == 3
    assert metrics["baseline"] == baseline_metadata
    assert baseline_metadata["fit_key"][:12] in (baseline_dir / "summary.txt").read_text(encoding="utf-8")

    published_files = [baseline_model, baseline_dir / "metrics.json"]
    previous_bytes = [path.read_bytes() for path in published_files]
    with pytest.raises(ValueError, match="PCA-SVM"):
        evaluate_test_set(run_dir, "cpu", test_dir, 1, train_dir, baseline_spec=pca_svm.BaselineSpec(pca_components=20))
    assert [path.read_bytes() for path in published_files] == previous_bytes


def test_independent_inference_maps_parent_from_global_model(tmp_path):
    from ramanv2.common.file_ops import read_json
    from ramanv2.inference.independent import run_independent_inference

    experiment, _, intensity, _, _ = build_experiment_fixture(tmp_path, True)
    test_dir = tmp_path / "test"
    for prefix in ("AA", "AB", "BA"):
        write_arc_data(test_dir / prefix / "cell1.arc_data", np.linspace(400, 1800, 32), intensity)
    result = run_independent_inference(experiment, device="cpu", input_dir=test_dir)
    assert result == experiment / "level_2/test_result/inference_result"
    summary = read_json(result / "summary.json")
    assert summary["folder_correct_count"] == summary["mapped_parent"]["folder_correct_count"] == 1
    for folder in summary["rows"]:
        assert folder["predicted_label"] == "B/BA"
        assert folder["parent_vote"]["predicted_label"] == "B"
        assert folder["file_predictions"][0]["parent_label"] == "B"


@pytest.mark.parametrize("legacy", [False, True])
def test_find_nested_result_only_archive(tmp_path, legacy):
    experiment = tmp_path / "20261204" / "experiment"
    run_dir = experiment / "level_2" if legacy else experiment
    report = run_dir / "test_result"
    report.mkdir(parents=True)
    (report / "metrics.json").write_text("{}", encoding="utf-8")
    write_hierarchy_meta(experiment / "hierarchy_meta.json", {"label_schema": "hierarchy_v1"})
    assert find_experiment_dirs(tmp_path, for_results=True) == (experiment,)
    assert not find_experiment_dirs(tmp_path)


def test_legacy_checkpoint_keeps_model_directory(tmp_path):
    legacy_dir = tmp_path / "level_2"
    legacy_dir.mkdir()
    (legacy_dir / CHECKPOINT_FILE_NAME).touch()
    assert resolve_run_dir(tmp_path, "level_2") == tmp_path
    assert resolve_run_dir(tmp_path, "level_2", resume_enable=True) == legacy_dir
    assert resolve_run_dir(tmp_path, "level_2", resume_run_dir=legacy_dir) == legacy_dir
    assert resolve_run_dir(tmp_path, "level_2", registered_run_dir=legacy_dir) == legacy_dir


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
