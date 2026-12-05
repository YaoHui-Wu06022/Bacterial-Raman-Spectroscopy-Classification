import numpy as np
import pytest
import torch

from ramanv2.data.arc_data import write_arc_data
from ramanv2.core.config import build_config
from ramanv2.core.input_spec import build_input_spec
from ramanv2.experiments.run_context import open_experiment_context
from ramanv2.data.hierarchy_spec import HierarchyLevel, HierarchySpec
from ramanv2.data.runtime.index import DatasetIndex
from ramanv2.data.runtime.input import InputPreprocessor
from ramanv2.experiments.data_context import load_experiment_data_context
from ramanv2.experiments.run_manifest import build_hierarchy_meta, resolve_slot_level, write_hierarchy_meta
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
             smooth_use=False, d1_use=False,
             backbone_type="direct", encoder_type="none", transformer_dim=8)
    )
    spec = build_model_spec(config.model, build_input_spec(config.input))
    open_experiment_context(experiment_dir, config)
    train, validation = build_split_indices(index, 0.5, 42)
    save_split_files(index, train, validation, experiment_dir)

    level = index.level_names[-1]
    model = build_model(3, spec)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.head.bias[-1] = 1
    torch.save(model.state_dict(), experiment_dir / "model.pt")
    meta = build_hierarchy_meta(hierarchy, index.get_class_names(level), trained=True)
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
    with pytest.raises(FileNotFoundError, match="缺少实验清单"):
        resolve_slot_level(run_dir)
    assert resolve_slot_level(experiment) == "level_2"
    assert predictor.predict_batch_class_ids(inputs) == [2]
    task = build_slot_task(context, "level_2")
    assert task.class_ids == (0, 1, 2)
    assert len(task.train_indices) == len(task.validation_indices) == 6
    with pytest.raises(ValueError, match="末层模型位于 level_2"):
        load_predictor(experiment, "cpu", "level_1")


def test_independent_inference_maps_parent_from_global_model(tmp_path):
    from ramanv2.common.file_ops import read_json
    from ramanv2.inference.independent import run_independent_inference

    experiment, _, intensity, _, _ = build_experiment_fixture(tmp_path, True)
    test_dir = tmp_path / "test"
    for prefix in ("AA", "AB", "BA"):
        write_arc_data(test_dir / prefix / "cell1.arc_data", np.linspace(400, 1800, 32), intensity)
    result = run_independent_inference(experiment, device="cpu", input_dir=test_dir)
    assert result == experiment / "test_result/inference_result"
    summary = read_json(result / "summary.json")
    assert summary["folder_correct_count"] == summary["mapped_parent"]["folder_correct_count"] == 1
    for folder in summary["rows"]:
        assert folder["predicted_label"] == "B/BA"
        assert folder["parent_vote"]["predicted_label"] == "B"
        assert folder["file_predictions"][0]["parent_label"] == "B"


@pytest.mark.parametrize(("hierarchical", "relative_dir"), [(False, "AA/batch"), (True, "A"), (True, "A/AA/batch")])
def test_dataset_index_rejects_non_class_directories(tmp_path, hierarchical, relative_dir):
    hierarchy = HierarchySpec.flat()
    if hierarchical:
        hierarchy = HierarchySpec(
            (HierarchyLevel("level_1", "group", True), HierarchyLevel("level_2", "prefix")),
            {},
            explicit=True,
        )
    invalid_dir = tmp_path / relative_dir
    write_arc_data(invalid_dir / "cell1.arc_data", np.arange(4), np.arange(4))
    with pytest.raises(ValueError, match="训练目录层级不符") as error:
        DatasetIndex(tmp_path, hierarchy, load_intensity_enable=False)
    assert str(invalid_dir) in str(error.value)


def test_compact_manifest_resolves_only_exact_prefixes(tmp_path):
    from ramanv2.experiments.run_manifest import load_hierarchy_meta
    from ramanv2.inference.folder_labels import build_test_folder_labels

    hierarchy = HierarchySpec(
        (HierarchyLevel("level_1", "group", True), HierarchyLevel("level_2", "prefix")),
        {"level_1": {"COLI": "Escherichia", "ECL": "Enterobacter"},
         "level_2": {"COLI": "EC", "ECL": "ECL"}},
        explicit=True,
    )
    class_names = ["Escherichia/EC"]
    meta = build_hierarchy_meta(hierarchy, class_names, trained=True)
    assert meta["prefix_aliases"] == {"COLI": "Escherichia/EC"}
    labels, rows = build_test_folder_labels(
        ["EC20240511_01", "COLI01", "ECL01"], meta, "level_2", class_names,
    )
    assert labels == {"EC20240511_01": 0, "COLI01": 0, "ECL01": -1}
    assert rows[-1]["reason"] == "unknown_label"
    path = tmp_path / "hierarchy_meta.json"
    write_hierarchy_meta(path, {**meta, "prefix_aliases": {"ECL": "Enterobacter/ECL"}})
    with pytest.raises(ValueError, match="前缀别名"):
        load_hierarchy_meta(path)


def test_training_checkpoint_round_trip(tmp_path):
    from ramanv2.training.checkpoint import TrainingState, restore_training_checkpoint
    from ramanv2.training.loop import TrainArtifacts, _save_epoch_artifacts

    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    scheduler.step()
    checkpoint = tmp_path / "checkpoint.pt"
    best_path = tmp_path / "model.pt"
    paths = TrainArtifacts(best_path, tmp_path / "se_stats.pt", checkpoint, tmp_path / "diagnostic.json")
    state = TrainingState(best_score=0.5, best_epoch=1, ema_class_ce=torch.ones(2))
    _save_epoch_artifacts(
        paths, state, 1, model, optimizer, scheduler, None, improved_enable=True, checkpoint_due=True,
    )
    first_checkpoint = checkpoint.read_bytes()
    with torch.no_grad():
        model.weight.add_(1.0)
    best_weight = model.weight.detach().clone()
    state.best_score, state.best_epoch = 0.75, 2
    _save_epoch_artifacts(
        paths, state, 2, model, optimizer, scheduler, None, improved_enable=True, checkpoint_due=False,
    )
    assert checkpoint.read_bytes() == first_checkpoint
    torch.testing.assert_close(torch.load(best_path, weights_only=True)["weight"], best_weight)
    with torch.no_grad():
        model.weight.add_(1.0)
    checkpoint_weight = model.weight.detach().clone()
    state.patience_counter = 1
    _save_epoch_artifacts(
        paths, state, 3, model, optimizer, scheduler, None, improved_enable=False, checkpoint_due=True,
    )
    periodic_checkpoint = checkpoint.read_bytes()
    assert periodic_checkpoint != first_checkpoint
    with torch.no_grad():
        model.weight.add_(1.0)
    state.best_score, state.best_epoch, state.patience_counter = 0.8, 4, 0
    _save_epoch_artifacts(
        paths, state, 4, model, optimizer, scheduler, None, improved_enable=True, checkpoint_due=False,
    )
    assert checkpoint.read_bytes() == periodic_checkpoint
    torch.testing.assert_close(torch.load(best_path, weights_only=True)["weight"], model.weight)

    restored = torch.nn.Linear(2, 2)
    restored_optimizer = torch.optim.AdamW(restored.parameters())
    restored_scheduler = torch.optim.lr_scheduler.StepLR(restored_optimizer, 1)
    result = restore_training_checkpoint(
        checkpoint, restored, restored_optimizer, restored_scheduler, torch.device("cpu"), lambda _: None,
        best_model_path=best_path,
    )
    assert result[:4] == (4, 0.75, 2, 1)
    torch.testing.assert_close(result[4], torch.ones(2))
    torch.testing.assert_close(restored.weight, checkpoint_weight)
    torch.testing.assert_close(torch.load(best_path, weights_only=True)["weight"], best_weight)
    assert restored_scheduler.state_dict() == scheduler.state_dict()
    assert restored_optimizer.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
