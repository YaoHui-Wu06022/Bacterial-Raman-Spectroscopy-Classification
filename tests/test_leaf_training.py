import csv
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from ramanv2.analysis.integrated_gradients import compute_integrated_gradients
from ramanv2.analysis.layer_attribution import compute_layer_attribution, merge_layer_attribution_scores
from ramanv2.common.file_ops import read_json, write_json
from ramanv2.core.config import build_config
from ramanv2.data import arc_data
from ramanv2.data.arc_data import write_arc_data
from ramanv2.data.dataset_mapping import DatasetMapping
from ramanv2.data.datasets import write_dataset_config
from ramanv2.data.profiles import resolve_selection
from ramanv2.data.runtime import index
from ramanv2.data.runtime.input import InputPreprocessor
from ramanv2.evaluation.independent_test import evaluate_test_set
from ramanv2.evaluation.model_eval import evaluate_model_run
from ramanv2.evaluation.pca_svm import BaselineSpec, evaluate_baseline_slot
from ramanv2.evaluation.slot_flow import format_test_report
from ramanv2.experiments.data_context import load_experiment_data_context, resolve_run_entry
from ramanv2.experiments.run_context import METRICS_LOG_FILE_NAME
from ramanv2.experiments.run_manifest import find_experiment_dirs, resolve_parent_labels
from ramanv2.inference.independent import run_independent_inference
from ramanv2.inference.predictor import Predictor, load_predictor
from ramanv2.training import loop, workflow
from ramanv2.training.workflow import TrainRequest, run_training


def test_dual_view_leaf_training_resumes_and_publishes_results(tmp_path, monkeypatch):
    dataset_id = "PB"
    dataset_dir = tmp_path / "dataset" / dataset_id
    taxonomy = "taxonomy.json"
    folders = ("First/AAA", "First/BBB", "Second/CCC")
    mapping = DatasetMapping(
        ("genus", "species"), "species", "genus",
        {label: {"genus": genus, "species": label} for genus, label in (f.split("/") for f in folders)},
    )
    write_json(dataset_dir / taxonomy, mapping.to_payload())
    write_dataset_config(dataset_dir, dataset_id, [], dataset_id=dataset_id, taxonomy=taxonomy)
    selection = resolve_selection(dataset_id, project_root=tmp_path)
    train_dir = dataset_dir / selection.profile.root_train_clean
    axis = np.linspace(400, 1800, 32, dtype=np.float32)
    for class_index, folder in enumerate(folders):
        for cell in range(4):
            waveform = np.sin(axis / (20 + class_index * 10) + cell * 0.1)
            write_arc_data(train_dir / folder / f"cell{cell}.arc_data", axis, waveform)
    config = build_config({
        "dataset_id": dataset_id, "profile_id": dataset_id, "label_schema": selection.hierarchy.label_schema,
        "cut_min": float(axis[0]), "cut_max": float(axis[-1]), "target_points": len(axis),
        "dual_view_use": True, "se_use": True,
        "backbone_type": "cnn", "encoder_type": "none", "pooling_type": "stat",
        "epochs": 2, "batch_size": 4, "parent_loss_weight": 0.2,
        "train_loader_num_workers": 0, "val_loader_num_workers": 0,
        "use_gpu": False, "use_amp": False,
    })
    slot = tmp_path / "experiment"
    request = TrainRequest(config, selection=selection, experiment_dir=slot)
    save_epoch_artifacts = loop._save_epoch_artifacts

    def stop_after_checkpoint(*args, **kwargs):
        save_epoch_artifacts(*args, **kwargs)
        raise RuntimeError("interrupted after checkpoint")

    with patch.object(loop, "_save_epoch_artifacts", stop_after_checkpoint):
        with pytest.raises(RuntimeError, match="interrupted after checkpoint"):
            run_training(request)
    request = replace(request, resume_run_dir=slot)
    saved_meta = slot / "hierarchy_meta.json"
    original_meta = read_json(saved_meta)
    assert original_meta["trained"] is False
    assert original_meta["class_names"] == list(folders)
    assert (slot / "model.pt").is_file()
    assert not find_experiment_dirs(tmp_path, for_results=True)
    # 同名训练谱被重建时，不允许用新强度续训、再用旧快照归因。
    sample = train_dir / read_json(slot / "train_split.json")[0]
    original = sample.read_bytes()
    write_arc_data(sample, axis, np.cos(axis))
    with pytest.raises(ValueError, match="强度.*不一致"):
        run_training(request)
    sample.write_bytes(original)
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

    with patch.object(workflow, "write_hierarchy_meta", publish_completed_manifest):
        meta = run_training(request)

    assert read_json(saved_meta) == meta
    assert meta["trained"] is True
    assert (slot / "model.pt").is_file()
    assert not (slot / "checkpoint.pt").exists()
    assert not list(slot.glob("level_*"))
    assert set(meta) == {"label_schema", "trained", "levels", "class_names"}
    assert meta["class_names"] == list(folders)
    assert find_experiment_dirs(tmp_path, for_results=True) == (slot,)
    se_stats = torch.load(slot / "se_stats.pt", weights_only=True)
    assert {name.split(".")[0] for name in se_stats} == {"intensity_branch", "derivative_branch"}
    metrics_path = slot / "logs" / METRICS_LOG_FILE_NAME
    metrics = json.loads(metrics_path.read_text(encoding="utf-8").splitlines()[-1])
    parent_labels = resolve_parent_labels(meta, "level_2")
    assert parent_labels.class_names == ("First", "Second")
    assert parent_labels.child_to_parent == (0, 0, 1)
    assert "Epoch 2" in (slot / "logs" / "run.log").read_text(encoding="utf-8")
    assert metrics["parent_loss_weight"] == 0.2
    assert metrics["train_parent_loss"] > 0
    assert metrics["train_weighted_parent_loss"] == pytest.approx(0.2 * metrics["train_parent_loss"])

    context = load_experiment_data_context(slot, train_dir)
    assert len(context.train_indices) + len(context.validation_indices) == len(folders) * 4
    assert not set(context.train_indices).intersection(context.validation_indices)
    with patch.object(index, "load_arc_intensity", wraps=index.load_arc_intensity) as read:
        validation = evaluate_model_run(slot, device="cpu", train_dir=train_dir)
    assert [Path(call.args[0]) for call in read.call_args_list] == [
        Path(context.dataset_index.samples[i]) for i in context.validation_indices
    ]
    assert validation == slot / "val_result"
    assert (validation / "mapped_parent" / "metrics.json").is_file()
    test_dir = dataset_dir / "test"
    for folder in ("AAA", "BBB"):
        for cell in range(11):
            write_arc_data(test_dir / folder / f"cell{cell}.arc_data", axis, np.sin(axis / 20 + cell))
        write_arc_data(test_dir / folder / "cell0_001.arc_data", axis, np.sin(axis / 20))
    # 独测只读测试谱，全部样本应在一次预测中完成。
    with (
        patch.object(index, "load_arc_intensity", wraps=index.load_arc_intensity) as read,
        patch.object(Predictor, "predict_batch_class_ids", autospec=True, side_effect=Predictor.predict_batch_class_ids) as predict,
    ):
        report = evaluate_test_set(slot, "cpu", test_dir, train_dir=train_dir)
    assert Path(report["result_dir"]) == slot / "test_result"
    predict.assert_called_once()
    assert len(predict.call_args.args[1]) == report["sample_count"] == 20
    read.assert_not_called()

    def read_rows(directory):
        with (Path(directory) / "test_eval_results.csv").open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    species_rows = read_rows(report["result_dir"])
    predictor = load_predictor(slot, "cpu")
    preprocessor = InputPreprocessor(predictor.input_spec, "cpu")
    parent_rows = read_rows(report["mapped_parent_result_dir"])
    # CSV 中的类别编号是字符串，转成整数再按快照映射。
    for row, parent_row in zip(species_rows, parent_rows, strict=True):
        assert row["path"] == parent_row["path"]
        inputs = preprocessor.preprocess_intensity(index.load_arc_intensity(Path(row["path"])))
        predicted = predictor.predict_tensor(inputs, top_k=1)[0].class_id
        assert int(row["label_pred"]) == predicted
        assert int(parent_row["label_pred"]) == parent_labels.child_to_parent[predicted]
    assert "上层映射独立测试" in format_test_report(report)

    # 同名训练谱被重建后，独测仍需复用验证基线拟合时的实验快照。
    spec = BaselineSpec(pca_components=2)
    val_dir = evaluate_baseline_slot(context, resolve_run_entry(context), spec)
    train_sample = Path(context.dataset_index.samples[context.train_indices[0]])
    write_arc_data(train_sample, axis, np.cos(axis))
    with patch.object(arc_data, "read_arc_data", wraps=arc_data.read_arc_data) as read:
        baseline = evaluate_test_set(slot, "cpu", test_dir, train_dir=train_dir, baseline_spec=spec)
    assert read.call_count == baseline["sample_count"]  # 模型与 PCA-SVM 共用同一批光谱。
    val_key = read_json(val_dir / "metrics.json")["baseline"]["fit_key"]
    assert read_json(Path(baseline["baseline_result_dir"]) / "metrics.json")["baseline"]["fit_key"] == val_key

    inference_dir = run_independent_inference(slot, device="cpu", input_dir=test_dir)
    assert inference_dir == slot / "test_result/inference_result"
    summary = read_json(inference_dir / "summary.json")
    assert len(summary["rows"]) == 2
    leaf_to_parent = dict(zip(folders, ("First", "First", "Second")))
    for folder in summary["rows"]:
        for prediction in folder["file_predictions"]:
            assert prediction["parent_label"] == leaf_to_parent[prediction["top1_label"]]

    model = predictor.model
    inputs = torch.randn(3, 3, len(axis))
    labels = torch.arange(3)
    ig = compute_integrated_gradients(model, inputs, labels, 3, 2, 2, 3)
    assert all(parameter.requires_grad and parameter.grad is None for parameter in model.parameters())
    baseline = inputs.mean(dim=0, keepdim=True)
    delta = inputs - baseline
    nodes, weights = np.polynomial.legendre.leggauss(2)
    gradients = []
    for node, weight in zip(nodes, weights):
        alpha = 0.5 * (float(node) + 1.0)
        point = (baseline + alpha * delta).requires_grad_()
        score = model(point).gather(1, labels[:, None]).sum()
        gradients.append(0.5 * float(weight) * torch.autograd.grad(score, point)[0])
    expected = (delta * torch.stack(gradients).sum(dim=0)).abs().mean(dim=(0, 2)).numpy()
    np.testing.assert_allclose(ig.channel_importance, expected / (expected.sum() + 1e-8), rtol=1e-4, atol=1e-5)
    layers = merge_layer_attribution_scores(compute_layer_attribution(model, inputs, labels))
    assert {"intensity.stem", "derivative.stem", "intensity.layer1", "derivative.layer1"} <= layers.keys()

    def read_artifacts():
        return {path: path.read_bytes() for path in slot.rglob("*") if path.is_file()}

    artifacts = read_artifacts()
    monkeypatch.setattr(workflow, "DatasetIndex", Mock(side_effect=AssertionError("已完成实验不应扫描训练集")))
    for resume_dir in (None, slot):
        with pytest.raises(ValueError, match="实验已完成训练，请使用新实验目录"):
            run_training(replace(request, resume_run_dir=resume_dir))
    assert read_artifacts() == artifacts

    write_json(saved_meta, {**meta, "trained": False})
    with pytest.raises(FileNotFoundError, match="恢复训练缺少 checkpoint"):
        run_training(request)
