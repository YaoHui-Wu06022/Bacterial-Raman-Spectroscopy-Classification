from collections import Counter, defaultdict
from pathlib import Path

import pytest
import torch
from torch.utils.data import SequentialSampler, Subset

from ramanv2.core.config import build_config
from ramanv2.experiments.snapshot import assert_shared_compatible, load_run_snapshot, write_yaml_dict
from ramanv2.training.optimizer import build_loader
from ramanv2.training.sampler import SourceBalancedBatchSampler, parse_training_source
from ramanv2.training.train_spec import build_training_spec


@pytest.mark.parametrize("batch_size", [32, 64])
def test_source_balanced_batches_use_distinct_cells_and_rotate_repeats(batch_size):
    paths = []
    labels = []
    for label in range(17):
        code = "AB" if label % 2 == 0 else "PAE"
        for source in (f"{code}202408{label + 1:02d}_01", f"{code}202409{label + 1:02d}"):
            for cell in range(3):
                for repeat in range(2):
                    paths.append(Path(f"{source}_cell0{cell}_{repeat:03d}.arc_data"))
                    labels.append(label)

    sampler = SourceBalancedBatchSampler(paths, labels, batch_size, seed=42)
    sampler.set_epoch(3)
    batches = list(sampler)
    assert list(sampler) == batches
    assert len(batches) == len(sampler)
    assert sum(map(len, batches)) == len(paths)
    assert set(i for batch in batches for i in batch) == set(range(len(paths)))
    sampler.set_epoch(4)
    assert list(sampler) != batches

    for batch in batches:
        by_label = defaultdict(Counter)
        distinct = set()
        for index in batch:
            source, cell = parse_training_source(paths[index])
            assert (source, cell) not in distinct
            distinct.add((source, cell))
            by_label[labels[index]][source] += 1
        if len(batch) == batch_size:
            assert len(by_label) == batch_size // 4
            assert all(sorted(sources.values()) == [2, 2] for sources in by_label.values())


def test_source_parser_handles_flattened_and_legacy_paths():
    assert parse_training_source("Acinetobacter/AB/AB20231221_01_CELL010_Area01_001.arc_data") == (
        "ab20231221_01", "cell10"
    )
    assert parse_training_source("Pseudomonas/PAE/PAE20261104_cell58_002.arc_data") == (
        "pae20261104", "cell58"
    )
    assert parse_training_source("cell8.arc_data") == (".", "cell8")


def test_training_loader_uses_subset_indices_and_validation_keeps_order():
    config = build_config(
        {"batch_size": 4, "source_balanced_sampling_use": True,
         "train_loader_num_workers": 0, "val_loader_num_workers": 0}
    )
    spec = build_training_spec(config.training, config.execution)
    assert spec.train_loader.source_balanced_sampling_enable
    assert not spec.validation_loader.source_balanced_sampling_enable
    subset = Subset(list(range(9)), [2, 4, 8])
    sampler = SourceBalancedBatchSampler(
        ["AB20231221_01_cell1_000.arc_data", "AB20231221_01_cell1_001.arc_data",
         "AB20231221_02_cell1.arc_data"],
        [0, 0, 0], batch_size=4, seed=42,
    )
    train_loader = build_loader(subset, spec.train_loader, torch.device("cpu"), batch_sampler=sampler)
    assert train_loader.batch_sampler is sampler
    batches = [batch.tolist() for batch in train_loader]
    assert [len(batch) for batch in batches] == [2, 1]
    assert all(not {2, 4}.issubset(batch) for batch in batches)

    loader = build_loader(subset, spec.validation_loader, torch.device("cpu"))
    assert isinstance(loader.sampler, SequentialSampler)
    assert list(loader)[0].tolist() == [2, 4, 8]


def test_old_experiment_snapshots_keep_random_sampling(tmp_path):
    config = build_config({"source_balanced_sampling_use": False})
    snapshot = config.to_dict()
    snapshot.pop("source_balanced_sampling_use")
    assert_shared_compatible(config, snapshot)
    write_yaml_dict(tmp_path / "shared_config.yaml", snapshot)
    loaded = load_run_snapshot(tmp_path, experiment_dir=tmp_path).config
    assert not loaded.training.source_balanced_sampling_use
    with pytest.raises(ValueError, match="source_balanced_sampling_use"):
        assert_shared_compatible(build_config({"source_balanced_sampling_use": True}), snapshot)
