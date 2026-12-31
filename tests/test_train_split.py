from pathlib import Path

import numpy as np
import pytest

from ramanv2.common.file_ops import write_json
from ramanv2.core.config import build_config
from ramanv2.data.arc_data import write_arc_data
from ramanv2.data.count import collect_dataset_counts
from ramanv2.data.hierarchy_spec import HierarchySpec
from ramanv2.data.runtime.index import DatasetIndex, summarize_training_dir
from ramanv2.experiments.run_context import open_experiment_context
from ramanv2.experiments.split import load_split_files, save_split_files
from ramanv2.experiments.train_archive import save_or_validate_train_archive
from ramanv2.training.split import build_split_indices, resolve_train_split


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


def test_saved_split_rejects_duplicate_and_shared_samples(tmp_path):
    dataset = _FakeDataset([tmp_path / "A" / name for name in ("a", "b", "c")], ["A"] * 3)
    dataset.root_dir = tmp_path
    save_split_files(dataset, [0, 1], [2], tmp_path)
    dataset.samples = dataset.samples.astype(str)
    train, val = load_split_files(dataset, tmp_path)
    assert train.tolist() == [0, 1] and val.tolist() == [2]
    for paths, reason in [(["A/a", "A/./a"], "重复"), (["A/b", "A/c"], "重叠")]:
        write_json(tmp_path / "train_split.json", paths)
        with pytest.raises(ValueError, match=reason):
            load_split_files(dataset, tmp_path)
    with pytest.raises(ValueError, match="重复"):
        save_split_files(dataset, [0], [1, 1], tmp_path)


def test_incomplete_split_is_never_regenerated(tmp_path):
    dataset = _FakeDataset([tmp_path / "cell1", tmp_path / "cell2"], ["A", "A"])
    dataset.root_dir = tmp_path
    assert load_split_files(dataset, tmp_path) is None
    train = tmp_path / "train_split.json"
    write_json(train, ["cell2"])
    with pytest.raises(FileNotFoundError, match="val_split"):
        resolve_train_split(dataset, 0.5, 42, tmp_path)
    assert not (tmp_path / "val_split.json").exists()
    train.unlink()
    for artifact in (tmp_path / "checkpoint.pt", tmp_path / "train_data.npz"):
        artifact.touch()
        with pytest.raises(FileNotFoundError, match="train_split"):
            resolve_train_split(dataset, 0.5, 42, tmp_path)
        artifact.unlink()


def test_training_summary_counts_classes_by_full_path(tmp_path):
    for name in ["A/X/1", "A/X/2", "A/Y/1", "B/X/1"]:
        path = tmp_path / f"{name}.arc_data"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert summarize_training_dir(tmp_path, 2) == (4, (2, 3))
    assert summarize_training_dir(tmp_path / "A", 1) == (3, (2,))
    overview, details = collect_dataset_counts(tmp_path, HierarchySpec.flat())
    assert overview["folder_count"] == 3 and overview["file_count"] == 4
    assert [(r["values"], r["file_count"]) for r in details["rows"]] == [(("A",), 3), (("B",), 1)]
    with pytest.raises(ValueError, match="训练目录层级不符"):
        summarize_training_dir(tmp_path, 1)


def test_archive_checks_cached_spectra_by_path_not_row_number(tmp_path):
    root = tmp_path / "train"
    for i in range(2):
        write_arc_data(root / "A" / f"cell{i}.arc_data", [400, 1100, 1800], [i, 2, 3])
    dataset = DatasetIndex(root, HierarchySpec.flat())
    config = build_config({"cut_min": 400, "cut_max": 1800, "target_points": 3})
    context = open_experiment_context(tmp_path / "run", config)
    save_or_validate_train_archive(context, dataset, [1, 0], config.input)
    save_or_validate_train_archive(context, dataset, [0, 1], config.input)
