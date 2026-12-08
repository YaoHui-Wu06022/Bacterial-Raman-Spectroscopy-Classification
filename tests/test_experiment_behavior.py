from unittest.mock import Mock

import numpy as np
import pytest
import torch

from ramanv2.data.arc_data import write_arc_data
from ramanv2.data.hierarchy_spec import HierarchyLevel, HierarchySpec
from ramanv2.data.runtime.index import DatasetIndex
from ramanv2.experiments.run_manifest import build_hierarchy_meta, write_hierarchy_meta
from ramanv2.ui import read_cache


def test_result_and_inference_pages_reuse_experiment_listing(tmp_path, monkeypatch):
    parent = tmp_path / "20261208"
    model = parent / "model_42"
    archived = parent / "archived_42"
    run_meta = build_hierarchy_meta(HierarchySpec.flat(), ["AAA"], trained=True)
    for run in (model, archived):
        write_hierarchy_meta(run / "hierarchy_meta.json", run_meta)
    (model / "model.pt").touch()
    (model / "shared_config.yaml").touch()
    (archived / "val_result").mkdir()
    (archived / "val_result" / "artifact").mkdir()
    write_hierarchy_meta(archived / "val_result" / "artifact" / "hierarchy_meta.json", run_meta)
    (archived / "val_result" / "artifact" / "val_result").mkdir()
    scan = Mock(wraps=read_cache.collect_experiment_dirs)
    monkeypatch.setattr(read_cache, "collect_experiment_dirs", scan)
    assert read_cache.list_page_experiment_dirs(tmp_path, 0, for_results=True) == (model, archived)
    assert read_cache.list_page_experiment_dirs(tmp_path, 0) == (model,)
    assert scan.call_count == 1
    write_hierarchy_meta(model / "hierarchy_meta.json", {**run_meta, "trained": False})
    assert not read_cache.list_page_experiment_dirs(tmp_path, 1)
    assert scan.call_count == 2


@pytest.mark.parametrize(("hierarchical", "relative_dir"), [(False, "AA/batch"), (True, "A")])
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
