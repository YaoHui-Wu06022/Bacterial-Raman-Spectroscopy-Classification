from collections import Counter, defaultdict
from pathlib import Path

import torch

from ramanv2.training.loop import _build_mixup_indices, _build_supcon_source_ids
from ramanv2.training.losses import SupConLoss, build_supcon_anchor_indices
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


def test_supcon_sources_support_single_measurements_unknown_and_mixup():
    paths = [
        "AB20240801_01_cell1_000.arc_data", "ab20240801_01_cell1_001.arc_data",
        "BC20240801_01_BC1.arc_data", "BC20240801_02_BC2.arc_data",
        "a/s00000.arc_data", "b/s00001.arc_data",
    ]
    assert _build_supcon_source_ids(paths[4:], None) is None
    assert _build_supcon_source_ids(paths[:2], None) is None
    assert _build_supcon_source_ids(paths, None).tolist() == [0, 0, 1, 2, -1, -1]
    # 同源回退、跨来源优先、单例及未知标签跳过，按类别升序抽取。
    pairs = _build_mixup_indices(torch.tensor([1, 1, 0, 0, 2, -1]), paths, probability=1.0)
    assert pairs.tolist() == [[2, 3, 0, 1], [3, 2, 1, 0]]
    assert _build_supcon_source_ids(paths, pairs).tolist() == [0, 0, -1, -1, -1, -1]


def test_supcon_weights_normalize_per_anchor_and_leave_negatives_unchanged():
    features = torch.tensor([[1., 0.], [1., 1.], [0., 1.], [-1., 0.]], requires_grad=True)
    labels = torch.tensor([0, 0, 0, 1])
    sources = torch.tensor([0, 0, 1, 2])
    plain = SupConLoss(tau=1)
    weighted = SupConLoss(tau=1, cross_source_weight=2)
    baseline = plain(features, labels)
    for ids in (None, torch.tensor([0, 0, 0, 2]), torch.tensor([0, 0, -1, 2])):
        torch.testing.assert_close(weighted(features, labels, ids), baseline)
    unit = torch.nn.functional.normalize(features)
    scores = unit @ unit.T
    cost = -scores.masked_fill(torch.eye(4, dtype=torch.bool), -torch.inf).log_softmax(1)
    expected = ((cost[0, 1] + 2 * cost[0, 2]) / 3 + (cost[1, 0] + 2 * cost[1, 2]) / 3
                + (cost[2, 0] + cost[2, 1]) / 2) / 3
    loss = weighted(features, labels, sources)
    torch.testing.assert_close(loss, expected)
    anchors = build_supcon_anchor_indices(torch.tensor([0, -1, 0, 0, 1]), labels.device)
    assert anchors.tolist() == [0, 1, 2]
    fast_loss = weighted(features, labels, sources, anchor_indices=anchors)
    assert torch.equal(fast_loss, loss)
    fast_grad, = torch.autograd.grad(fast_loss, features)
    assert not torch.isclose(loss, baseline)
    loss.backward()
    assert torch.equal(fast_grad, features.grad)
    assert torch.isfinite(features.grad).all()
    unique = torch.arange(4)
    empty = build_supcon_anchor_indices(unique, unique.device)
    assert weighted(features, unique, anchor_indices=empty).item() == 0
