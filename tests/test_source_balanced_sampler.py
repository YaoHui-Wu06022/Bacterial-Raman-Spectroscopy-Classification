from collections import Counter, defaultdict
from pathlib import Path

from ramanv2.training.sampler import SourceBalancedBatchSampler, parse_training_source


def test_source_balanced_batches_use_distinct_cells_and_rotate_repeats():
    batch_size = 64
    paths = []
    labels = []
    for label in range(17):
        code = "AB" if label % 2 == 0 else "PAE"
        for source in (f"{code}202408{label + 1:02d}_01", f"{code}202409{label + 1:02d}"):
            for cell in range(3):
                for repeat in range(2):
                    paths.append(Path(code) / f"{source}_cell0{cell}_{repeat:03d}.arc_data")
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
