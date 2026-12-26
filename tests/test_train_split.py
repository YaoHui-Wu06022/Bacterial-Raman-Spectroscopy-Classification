from pathlib import Path

import numpy as np
import pytest

from ramanv2.training.split import build_split_indices


class _FakeDataset:
    def __init__(self, samples: list[Path], keys: list[str | None]) -> None:
        self.level_names = ["level_1"]
        self.samples = np.asarray(samples, dtype=object)
        self._keys = keys

    def __len__(self) -> int:
        return len(self.samples)

    def get_level_key(self, index: int, level_name: str) -> str | None:
        assert level_name == "level_1"
        return self._keys[index]


def test_build_split_indices_groups_measurements_within_each_class_and_source():
    samples: list[Path] = []
    keys: list[str | None] = []
    # 由样本定义直接给出每个 cell 的重复数和预期训练 cell 数，独立于文件名解析。
    specs = [
        ("Acinetobacter/AB", "AB20240101_01_", [2] * 18, 14),
        ("Acinetobacter/AB", "AB20240102_01_", [1, 2, 2] * 4 + [1], 10),
        ("Acinetobacter/AB", "AB20240102_02_", [8] + [2] * 8, 7),
        ("Proteus/PVU", "PVU20240104_01_", [2] * 20, 16),
        ("Proteus/PVU", "PVU20240112_01_", [2, 2], 1),
        ("Proteus/PVU", "PVU20240113_01_", [2], 1),
        ("Proteus/PVU", "PVU20240114_01_", [1], 1),
        ("Proteus/PVU", "", [2, 2], 1),  # 无来源前缀仍按 cell 分组
    ]
    cell_keys = []
    for class_key, prefix, repeats, _ in specs:
        for cell_id, repeat_count in enumerate(repeats):
            for rep in range(repeat_count):
                samples.append(
                    Path("train") / class_key / f"{prefix}cell{cell_id}_Area01_{rep:03d}.arc_data"
                )
                keys.append(class_key)
                cell_keys.append((class_key, prefix, cell_id))

    dataset = _FakeDataset(samples, keys)
    train_idx, val_idx = build_split_indices(dataset, train_ratio=0.8, seed=42)

    assert sorted(train_idx + val_idx) == list(range(len(samples)))
    assert train_idx == sorted(train_idx)
    assert val_idx == sorted(val_idx)
    assert build_split_indices(dataset, train_ratio=0.8, seed=42) == (train_idx, val_idx)
    assert build_split_indices(dataset, train_ratio=0.8, seed=43) != (train_idx, val_idx)

    train_cells = {cell_keys[i] for i in train_idx}
    val_cells = {cell_keys[i] for i in val_idx}
    assert train_cells.isdisjoint(val_cells)
    for class_key, prefix, repeats, expected_train in specs:
        cells = {(class_key, prefix, i) for i in range(len(repeats))}
        assert len(cells & train_cells) == expected_train
        assert len(cells & val_cells) == len(repeats) - expected_train


def test_build_split_indices_falls_back_to_class_when_no_source_prefix():
    samples = [
        Path("train_ref") / cls / f"spec_{i:03d}.arc_data"
        for cls in ("C. albicans", "E. coli 1")
        for i in range(20)
    ]
    keys = [cls for cls in ("C. albicans", "E. coli 1") for _ in range(20)]
    dataset = _FakeDataset(samples, keys)

    train_idx, val_idx = build_split_indices(dataset, train_ratio=0.9, seed=42)
    assert len(train_idx) == 36
    assert len(val_idx) == 4
    assert sum(1 for i in val_idx if keys[i] == "C. albicans") == 2
    assert sum(1 for i in val_idx if keys[i] == "E. coli 1") == 2


def test_build_split_indices_rejects_missing_level_key():
    dataset = _FakeDataset([Path("train/A/A20240101_01_cell0_000.arc_data")], [None])
    with pytest.raises(ValueError, match="缺少 level_1 类别"):
        build_split_indices(dataset, train_ratio=0.8, seed=42)
