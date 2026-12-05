import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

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
from ramanv2.training import loop, workflow
from ramanv2.training.workflow import TrainRequest, run_training


def test_training_saves_only_the_leaf_model(tmp_path, monkeypatch):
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
        "dual_view_use": False,
        "backbone_type": "direct",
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
    metrics_path = slot / "logs" / METRICS_LOG_FILE_NAME
    metrics = json.loads(metrics_path.read_text(encoding="utf-8").splitlines()[-1])
    parent_labels = resolve_parent_labels(meta, leaf)
    assert parent_labels.class_names == ("First", "Second")
    assert parent_labels.child_to_parent == (0, 0, 1)
    assert "Epoch 2" in (slot / "logs" / "run.log").read_text(encoding="utf-8")
    assert metrics["parent_loss_weight"] == 0.2
    assert metrics["train_parent_loss"] > 0
    assert metrics["train_weighted_parent_loss"] == pytest.approx(0.2 * metrics["train_parent_loss"])

    validation = evaluate_model_run(slot, device="cpu", train_dir=train_dir)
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


def test_parent_loss_configuration():
    for value in (-0.2, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="parent_loss_weight"):
            build_config({"parent_loss_weight": value})
    assert build_config({"parent_loss_weight": 0.0}).training.parent_loss_weight == 0.0


def test_dataset_level_display_names_defaults_and_overrides(tmp_path):
    flat_dir = tmp_path / "dataset" / "FBB"
    write_dataset_config(flat_dir, "FBB", [], dataset_id="FBB")
    assert tuple(level.display_name for level in resolve_selection("FBB", project_root=tmp_path).hierarchy.levels) == ("类别",)
    write_dataset_config(flat_dir, "FBB", [], dataset_id="FBB", level_names=["菌株"])
    assert tuple(level.display_name for level in resolve_selection("FBB", project_root=tmp_path).hierarchy.levels) == ("菌株",)
    write_dataset_config(flat_dir, "FBB", [], dataset_id="FBB", level_names=[])
    assert tuple(level.display_name for level in resolve_selection("FBB", project_root=tmp_path).hierarchy.levels) == ("类别",)

    hier_dir = tmp_path / "dataset" / "MAT"
    mapping = DatasetMapping(
        ("group", "item"),
        "item",
        "group",
        {"AA": {"group": "Metal", "item": "AA"}},
    )
    write_json(hier_dir / "taxonomy.json", mapping.to_payload())
    write_dataset_config(hier_dir, "MAT", [], dataset_id="MAT", taxonomy="taxonomy.json")
    assert tuple(level.display_name for level in resolve_selection("MAT", project_root=tmp_path).hierarchy.levels) == ("top", "类别")

    labeled = replace(mapping, labels={"group": "大类", "item": "型号"})
    write_json(hier_dir / "taxonomy.json", labeled.to_payload())
    assert tuple(level.display_name for level in resolve_selection("MAT", project_root=tmp_path).hierarchy.levels) == ("大类", "型号")

    write_dataset_config(hier_dir, "MAT", [], dataset_id="MAT", taxonomy="taxonomy.json", level_names=["材料组", "牌号"])
    assert tuple(level.display_name for level in resolve_selection("MAT", project_root=tmp_path).hierarchy.levels) == ("材料组", "牌号")

    write_dataset_config(hier_dir, "MAT", [], dataset_id="MAT", taxonomy="taxonomy.json", level_names=[])
    assert tuple(level.display_name for level in resolve_selection("MAT", project_root=tmp_path).hierarchy.levels) == ("大类", "型号")

    write_dataset_config(hier_dir, "MAT", [], dataset_id="MAT", taxonomy="taxonomy.json", level_names=["仅一层"])
    with pytest.raises(ValueError, match="level_names"):
        resolve_selection("MAT", project_root=tmp_path)
