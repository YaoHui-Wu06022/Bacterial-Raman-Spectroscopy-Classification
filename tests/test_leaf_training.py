import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from ramanv2.common.file_ops import read_json, write_json
from ramanv2.core.config import build_config
from ramanv2.data.arc_data import write_arc_data
from ramanv2.data.dataset_mapping import DatasetMapping
from ramanv2.data.datasets import write_dataset_config
from ramanv2.data.profiles import resolve_selection
from ramanv2.evaluation.independent_test import evaluate_test_set
from ramanv2.evaluation.model_eval import evaluate_model_run
from ramanv2.evaluation.slot_flow import format_test_report
from ramanv2.experiments.run_context import METRICS_LOG_FILE_NAME
from ramanv2.experiments.run_manifest import find_experiment_dirs, resolve_parent_labels
from ramanv2.inference.predictor import Predictor
from ramanv2.training import loop
from ramanv2.training.losses import FocalLoss, compute_parent_logits
from ramanv2.training.workflow import TrainRequest, run_training


@pytest.mark.parametrize("dataset_id", ["FBB", "PB"])
def test_training_saves_only_the_leaf_model(tmp_path, monkeypatch, dataset_id):
    dataset_dir = tmp_path / "dataset" / dataset_id
    taxonomy = None
    folders = ("AAA", "BBB")
    if dataset_id == "PB":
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
    for index, folder in enumerate(folders):
        for cell in range(4):
            waveform = np.sin(axis / (20 + index * 10) + cell * 0.1)
            write_arc_data(train_dir / folder / f"cell{cell}.arc_data", axis, waveform)
    config = build_config({
        "dataset_id": dataset_id,
        "profile_id": dataset_id,
        "label_schema": selection.hierarchy.label_schema,
        "target_points": len(axis),
        "smooth_use": False,
        "backbone_type": "direct",
        "encoder_type": "none",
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
    leaf = "level_2" if dataset_id == "PB" else "level_1"
    slot = experiment_dir
    if dataset_id == "PB":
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
        assert original_meta["parent_to_children"]["level_2"] == {"0": [0, 1], "1": [2]}
        assert not find_experiment_dirs(tmp_path, for_results=True)
        incompatible = build_config({**config.to_dict(), "parent_loss_weight": 0.0})
        with pytest.raises(ValueError, match="parent_loss_weight"):
            run_training(replace(request, config=incompatible))
        write_json(saved_meta, {
            **original_meta, "parent_to_children": {"level_1": {}, "level_2": {"0": [0], "1": [1, 2]}},
        })
        with pytest.raises(ValueError, match="parent_to_children"):
            run_training(request)
        write_json(saved_meta, original_meta)
        changed_rows = {**mapping.rows, "BBB": {"genus": "Second", "species": "BBB"}}
        write_json(dataset_dir / taxonomy, replace(mapping, rows=changed_rows).to_payload())
        changed_selection = resolve_selection(dataset_id, project_root=tmp_path)
        with pytest.raises(ValueError, match="taxonomy.json"):
            run_training(replace(request, selection=changed_selection))
        write_json(dataset_dir / taxonomy, mapping.to_payload())

    meta = run_training(request)

    assert list(meta["level_models"]) == [leaf]
    entry = meta["level_models"][leaf]
    assert experiment_dir / Path(entry["model_path"]) == slot / "model.pt"
    assert (slot / "model.pt").is_file()
    assert "parent_models" not in meta
    assert entry["run_dir"] == "."
    assert not list(experiment_dir.glob("level_*"))
    assert len(meta["class_names_by_level"][leaf]) == len(folders)
    assert find_experiment_dirs(tmp_path, for_results=True) == (experiment_dir,)
    metrics_path = slot / "logs" / METRICS_LOG_FILE_NAME
    metrics = json.loads(metrics_path.read_text(encoding="utf-8").splitlines()[-1])
    if dataset_id == "PB":
        assert meta["class_names_by_level"]["level_1"] == ["First", "Second"]
        assert meta["parent_to_children"]["level_2"] == {"0": [0, 1], "1": [2]}
        assert "Epoch 2" in (slot / "logs" / "run.log").read_text(encoding="utf-8")
        assert metrics["parent_loss_weight"] == 0.2
        assert metrics["train_parent_loss"] > 0
        assert metrics["train_weighted_parent_loss"] == pytest.approx(0.2 * metrics["train_parent_loss"])
    else:
        assert metrics["parent_loss_weight"] == 0.0
        assert metrics["train_parent_loss"] == 0.0
        assert (slot / "logs" / "run.log").read_text(encoding="utf-8").count("单层数据集缺少上层标签") == 1

    if dataset_id == "PB":
        validation = evaluate_model_run(slot, leaf, "cpu", train_dir)
        assert validation == experiment_dir / "val_result"
        assert (validation / "mapped_parent" / "metrics.json").is_file()
        test_dir = dataset_dir / "test"
        for folder in ("AAA", "BBB"):
            for cell in range(11):
                write_arc_data(test_dir / folder / f"cell{cell}.arc_data", axis, np.sin(axis / 20 + cell))
            write_arc_data(test_dir / folder / "cell0_001.arc_data", axis, np.sin(axis / 20))
        prediction_paths = []
        original_predict = Predictor.predict_tensor

        def count_prediction(self, values, top_k):
            prediction_paths.append(len(values))
            return original_predict(self, values, top_k)

        monkeypatch.setattr(Predictor, "predict_tensor", count_prediction)
        report = evaluate_test_set(slot, "cpu", test_dir, train_dir=train_dir)
        assert Path(report["result_dir"]) == experiment_dir / "test_result"
        assert sum(prediction_paths) == report["sample_count"] == 20

        def read_rows(directory):
            with (Path(directory) / "test_eval_results.csv").open(encoding="utf-8", newline="") as file:
                return list(csv.DictReader(file))

        species_rows = read_rows(report["result_dir"])
        parent_rows = read_rows(report["mapped_parent_result_dir"])
        assert [row["path"] for row in species_rows] == [row["path"] for row in parent_rows]
        assert all(
            int(parent_row["label_pred"]) == int(species_row["label_pred"] == 2)
            for parent_row, species_row in zip(parent_rows, species_rows)
        )
        assert "上层映射独立测试" in format_test_report(report)


def test_dataset_refuses_taxonomy_with_more_than_two_levels(tmp_path):
    dataset_dir = tmp_path / "dataset" / "sample"
    taxonomy = DatasetMapping(
        ("family", "genus", "species"), "species", "genus",
        {"AAA": {"family": "F", "genus": "G", "species": "AAA"}},
    )
    write_dataset_config(dataset_dir, "sample", [], taxonomy="taxonomy.json")
    write_json(dataset_dir / "taxonomy.json", taxonomy.to_payload())
    with pytest.raises(ValueError, match="最多支持两层"):
        resolve_selection("sample", project_root=tmp_path)


def test_parent_logits_and_focal_gradients():
    logits = torch.tensor([[2.0, 1.0, -0.5], [0.5, -1.0, 3.0]], dtype=torch.float16, requires_grad=True)
    mask = torch.tensor([[True, True, False], [False, False, True]])
    parent_logits = compute_parent_logits(logits, mask)
    probabilities = logits.float().softmax(dim=-1)
    expected = torch.stack([probabilities[:, :2].sum(dim=-1), probabilities[:, 2]], dim=-1)
    torch.testing.assert_close(parent_logits.softmax(dim=-1), expected)
    assert parent_logits.dtype == torch.float32
    target = torch.tensor([0, 1])
    parent_loss = FocalLoss(1.2)(parent_logits, target)
    true_prob = expected.gather(1, target[:, None]).squeeze(1)
    torch.testing.assert_close(parent_loss, -true_prob.log() * (1 - true_prob).pow(1.2))
    parent_loss.mean().backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0

    saturated = torch.tensor([[50.0, -50.0], [2.0, 1.0]], requires_grad=True)
    FocalLoss(0.5)(saturated, torch.tensor([0, 0])).sum().backward()
    assert torch.isfinite(saturated.grad).all()
    torch.testing.assert_close(saturated.grad[0], torch.zeros(2))


def test_parent_loss_configuration_and_invalid_taxonomy():
    for value in (-0.2, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="parent_loss_weight"):
            build_config({"parent_loss_weight": value})
    assert build_config({"parent_loss_weight": 0.0}).training.parent_loss_weight == 0.0
    meta = {
        "head_names": ["level_1", "level_2"],
        "class_names_by_level": {"level_1": ["A", "B"], "level_2": ["AA", "BA"]},
        "parent_to_children": {"level_2": {"0": [0], "1": [0, 1]}},
    }
    with pytest.raises(ValueError, match="恰好归属一个"):
        resolve_parent_labels(meta, "level_2")
