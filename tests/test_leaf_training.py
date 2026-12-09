import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from ramanv2.analysis.integrated_gradients import compute_integrated_gradients
from ramanv2.analysis.layer_attribution import compute_layer_attribution, merge_layer_attribution_scores
from ramanv2.common.file_ops import read_json, write_json
from ramanv2.core.config import build_config
from ramanv2.data.arc_data import write_arc_data
from ramanv2.data.dataset_mapping import DatasetMapping
from ramanv2.data.datasets import write_dataset_config
from ramanv2.data.profiles import resolve_selection
from ramanv2.data.runtime import index
from ramanv2.data.runtime.input import InputPreprocessor
from ramanv2.evaluation.independent_test import evaluate_test_set
from ramanv2.evaluation.model_eval import evaluate_model_run
from ramanv2.evaluation.slot_flow import format_test_report
from ramanv2.experiments.data_context import load_experiment_data_context
from ramanv2.experiments.run_context import METRICS_LOG_FILE_NAME
from ramanv2.experiments.run_manifest import find_experiment_dirs, resolve_parent_labels
from ramanv2.inference.independent import run_independent_inference
from ramanv2.inference.predictor import Predictor, load_predictor
from ramanv2.training import loop, workflow
from ramanv2.training.workflow import TrainRequest, run_training


def test_gradient_diagnostic_omits_unused_valid_mask(tmp_path):
    path = tmp_path / "numerical_diagnostic.json"
    targets = torch.tensor([0, 1])
    logits = torch.zeros(2, 2)
    losses = {"total": torch.tensor(0.5), "valid_mask": None, "targets": targets, "logits": logits}

    assert loop.write_nonfinite_diagnostic(
        False, path, "gradient", 1, 0, torch.zeros(2, 1, 4), targets, ["a", "b"], losses=losses,
    )
    record = read_json(path)
    assert record["stage"] == "gradient"
    assert record["losses"] == {"total": 0.5}


def test_dual_view_leaf_training_resumes_and_publishes_results(tmp_path, monkeypatch):
    dataset_id = "PB"
    dataset_dir = tmp_path / "dataset" / dataset_id
    taxonomy = "taxonomy.json"
    mapping = DatasetMapping(
        ("genus", "species"), "species", "genus",
        {
            "AAA": {"genus": "First", "species": "AAA"},
            "BBB": {"genus": "First", "species": "BBB"},
            "CCC": {"genus": "Second", "species": "CCC"},
        },
    )
    write_json(dataset_dir / taxonomy, mapping.to_payload())
    folders = ("First/AAA", "First/BBB", "Second/CCC")
    write_dataset_config(dataset_dir, dataset_id, [], dataset_id=dataset_id, taxonomy=taxonomy)
    selection = resolve_selection(dataset_id, project_root=tmp_path)
    train_dir = dataset_dir / selection.profile.root_train_clean
    axis = np.linspace(400, 1800, 32, dtype=np.float32)
    for class_index, folder in enumerate(folders):
        for cell in range(4):
            waveform = np.sin(axis / (20 + class_index * 10) + cell * 0.1)
            write_arc_data(train_dir / folder / f"cell{cell}.arc_data", axis, waveform)
    config = build_config({
        "dataset_id": dataset_id,
        "profile_id": dataset_id,
        "label_schema": selection.hierarchy.label_schema,
        "target_points": len(axis),
        "dual_view_use": True,
        "backbone_type": "cnn",
        "encoder_type": "none",
        "se_use": True,
        "pooling_type": "stat",
        "epochs": 2,
        "batch_size": 4,
        "train_loader_num_workers": 0,
        "val_loader_num_workers": 0,
        "use_gpu": False,
        "use_amp": False,
        "parent_loss_weight": 0.2,
    })
    experiment_dir = tmp_path / "experiment"
    request = TrainRequest(config, selection=selection, experiment_dir=experiment_dir)
    leaf = "level_2"
    slot = experiment_dir
    save_epoch_artifacts = loop._save_epoch_artifacts

    def stop_after_checkpoint(*args, **kwargs):
        save_epoch_artifacts(*args, **kwargs)
        raise RuntimeError("interrupted after checkpoint")

    with monkeypatch.context() as patch:
        patch.setattr(loop, "_save_epoch_artifacts", stop_after_checkpoint)
        with pytest.raises(RuntimeError, match="interrupted after checkpoint"):
            run_training(request)
    request = replace(request, resume_run_dir=slot)
    saved_meta = experiment_dir / "hierarchy_meta.json"
    original_meta = read_json(saved_meta)
    assert original_meta["trained"] is False
    assert original_meta["class_names"] == list(folders)
    assert (slot / "model.pt").is_file()
    assert not find_experiment_dirs(tmp_path, for_results=True)
    incompatible = build_config({**config.to_dict(), "parent_loss_weight": 0.0})
    with pytest.raises(ValueError, match="parent_loss_weight"):
        run_training(replace(request, config=incompatible))
    write_json(saved_meta, {**original_meta, "class_names": list(reversed(folders))})
    with pytest.raises(ValueError, match="class_names"):
        run_training(request)
    write_json(saved_meta, original_meta)
    changed_rows = {**mapping.rows, "BBB": {"genus": "Second", "species": "BBB"}}
    write_json(dataset_dir / taxonomy, replace(mapping, rows=changed_rows).to_payload())
    changed_selection = resolve_selection(dataset_id, project_root=tmp_path)
    with pytest.raises(ValueError, match="taxonomy.json"):
        run_training(replace(request, selection=changed_selection))
    write_json(dataset_dir / taxonomy, mapping.to_payload())

    write_manifest = workflow.write_hierarchy_meta

    def publish_completed_manifest(path, meta):
        assert (slot / "checkpoint.pt").is_file()
        write_manifest(path, meta)

    with monkeypatch.context() as patch:
        patch.setattr(workflow, "write_hierarchy_meta", publish_completed_manifest)
        meta = run_training(request)

    assert read_json(saved_meta) == meta
    assert meta["trained"] is True
    assert (slot / "model.pt").is_file()
    assert not (slot / "checkpoint.pt").exists()
    assert not list(experiment_dir.glob("level_*"))
    assert set(meta) == {"label_schema", "trained", "levels", "class_names"}
    assert meta["class_names"] == list(folders)
    assert find_experiment_dirs(tmp_path, for_results=True) == (experiment_dir,)
    se_stats = torch.load(slot / "se_stats.pt", weights_only=True)
    assert {name.split(".")[0] for name in se_stats} == {"intensity_branch", "derivative_branch"}
    metrics_path = slot / "logs" / METRICS_LOG_FILE_NAME
    metrics = json.loads(metrics_path.read_text(encoding="utf-8").splitlines()[-1])
    parent_labels = resolve_parent_labels(meta, leaf)
    assert parent_labels.class_names == ("First", "Second")
    assert parent_labels.child_to_parent == (0, 0, 1)
    assert "Epoch 2" in (slot / "logs" / "run.log").read_text(encoding="utf-8")
    assert metrics["parent_loss_weight"] == 0.2
    assert metrics["train_parent_loss"] > 0
    assert metrics["train_weighted_parent_loss"] == pytest.approx(0.2 * metrics["train_parent_loss"])

    context = load_experiment_data_context(slot, train_dir)
    assert len(context.train_indices) + len(context.validation_indices) == len(folders) * 4
    assert not set(context.train_indices).intersection(context.validation_indices)
    read_paths = []
    original_read = index.load_arc_intensity

    def count_reads(path):
        read_paths.append(Path(path))
        return original_read(path)

    with monkeypatch.context() as patch:
        patch.setattr(index, "load_arc_intensity", count_reads)
        validation = evaluate_model_run(slot, device="cpu", train_dir=train_dir)
    assert read_paths == [Path(context.dataset_index.samples[i]) for i in context.validation_indices]
    assert validation == experiment_dir / "val_result"
    assert (validation / "mapped_parent" / "metrics.json").is_file()
    test_dir = dataset_dir / "test"
    for folder in ("AAA", "BBB"):
        for cell in range(11):
            write_arc_data(test_dir / folder / f"cell{cell}.arc_data", axis, np.sin(axis / 20 + cell))
        write_arc_data(test_dir / folder / "cell0_001.arc_data", axis, np.sin(axis / 20))
    batch_sizes = []
    original_predict = Predictor.predict_batch_class_ids

    def count_prediction(self, values, **kwargs):
        batch_sizes.append(len(values))
        return original_predict(self, values, **kwargs)

    read_paths.clear()
    with monkeypatch.context() as patch:
        patch.setattr(index, "load_arc_intensity", count_reads)
        patch.setattr(Predictor, "predict_batch_class_ids", count_prediction)
        report = evaluate_test_set(slot, "cpu", test_dir, train_dir=train_dir)
    assert Path(report["result_dir"]) == experiment_dir / "test_result"
    assert batch_sizes == [20] and report["sample_count"] == 20
    assert not read_paths

    def read_rows(directory):
        with (Path(directory) / "test_eval_results.csv").open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    species_rows = read_rows(report["result_dir"])
    predictor = load_predictor(slot, "cpu")
    preprocessor = InputPreprocessor(predictor.input_spec, "cpu")
    expected_predictions = []
    for row in species_rows:
        inputs = preprocessor.preprocess_intensity(original_read(Path(row["path"])))
        expected_predictions.append(predictor.predict_tensor(inputs, top_k=1)[0].class_id)
    assert [int(row["label_pred"]) for row in species_rows] == expected_predictions
    parent_rows = read_rows(report["mapped_parent_result_dir"])
    assert [row["path"] for row in species_rows] == [row["path"] for row in parent_rows]
    assert all(
        int(parent_row["label_pred"]) == int(species_row["label_pred"] == 2)
        for parent_row, species_row in zip(parent_rows, species_rows)
    )
    assert "上层映射独立测试" in format_test_report(report)

    inference_dir = run_independent_inference(slot, device="cpu", input_dir=test_dir)
    assert inference_dir == slot / "test_result/inference_result"
    summary = read_json(inference_dir / "summary.json")
    assert len(summary["rows"]) == 2
    leaf_to_parent = dict(zip(folders, ("First", "First", "Second")))
    for folder in summary["rows"]:
        for prediction in folder["file_predictions"]:
            assert prediction["parent_label"] == leaf_to_parent[prediction["top1_label"]]

    model = load_predictor(slot, "cpu").model
    inputs = torch.randn(3, 3, len(axis))
    labels = torch.arange(3)
    ig = compute_integrated_gradients(model, inputs, labels, 3, 2, 2, 3)
    assert all(parameter.requires_grad and parameter.grad is None for parameter in model.parameters())
    baseline = inputs.mean(dim=0, keepdim=True)
    delta = inputs - baseline
    gradients = []
    for alpha in (0.25, 0.75):
        point = (baseline + alpha * delta).requires_grad_()
        score = model(point).gather(1, labels[:, None]).sum()
        gradients.append(torch.autograd.grad(score, point)[0])
    expected = (delta * torch.stack(gradients).mean(dim=0)).abs().mean(dim=(0, 2)).numpy()
    np.testing.assert_allclose(ig.channel_importance, expected / (expected.sum() + 1e-8), rtol=1e-4, atol=1e-5)
    layers = merge_layer_attribution_scores(compute_layer_attribution(model, inputs, labels))
    assert {"intensity.stem", "derivative.stem", "intensity.layer1", "derivative.layer1"} <= layers.keys()

    artifacts = {path: path.read_bytes() for path in slot.rglob("*") if path.is_file()}

    def reject_dataset_scan(*args, **kwargs):
        pytest.fail("已完成实验应在读取训练数据前拒绝重跑")

    monkeypatch.setattr(workflow, "DatasetIndex", reject_dataset_scan)
    for resume_dir in (None, slot):
        with pytest.raises(ValueError, match="实验已完成训练，请使用新实验目录"):
            run_training(replace(request, resume_run_dir=resume_dir))
    assert {path: path.read_bytes() for path in slot.rglob("*") if path.is_file()} == artifacts

    write_json(saved_meta, {**meta, "trained": False})
    with pytest.raises(FileNotFoundError, match="恢复训练缺少 checkpoint"):
        run_training(request)
