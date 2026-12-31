"""训练数据目录的结构化索引。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ramanv2.common.paths import normalize_relpath
from ramanv2.data.builders.freshness import validate_processed_dir
from ramanv2.data.labels import parts_to_key
from ramanv2.data.arc_data import iter_arc_dirs, load_arc_intensity
from ramanv2.data.hierarchy_spec import HierarchySpec


def _iter_training_folders(root: Path, depth: int):
    """训练和页面预检共用目录校验，类别键包含父级路径。"""
    for folder, filenames in iter_arc_dirs(root):
        parts = folder.relative_to(root).parts
        if len(parts) != depth:
            raise ValueError(f"训练目录层级不符：{folder}，预期 {depth} 层，实际 {len(parts)} 层")
        yield folder, filenames, tuple(parts_to_key(parts[:i]) for i in range(1, depth + 1))


def summarize_training_dir(root: Path, depth: int) -> tuple[int, tuple[int, ...]]:
    """只统计光谱数和各层类别数，不构造逐谱路径及标签矩阵。"""
    classes = [set() for _ in range(depth)]
    total = 0
    for _, filenames, keys in _iter_training_folders(root.resolve(), depth):
        total += len(filenames)
        for group, key in zip(classes, keys):
            group.add(key)
    return total, tuple(map(len, classes))


class DatasetIndex:
    """一次扫描训练目录，保存层级标签和只读原始强度缓存。"""

    def __init__(
        self,
        train_dir: Path | str,
        hierarchy: HierarchySpec,
        load_intensity_enable: bool = True,
    ) -> None:
        self.root_dir = Path(train_dir).resolve()
        self.hierarchy = hierarchy
        if not self.root_dir.is_dir():
            raise FileNotFoundError(f"训练目录不存在：{self.root_dir}")

        validate_processed_dir(self.root_dir)
        self._scan_samples()
        self._raw_intensities: dict[Path, np.ndarray] = {}
        if load_intensity_enable:
            self.load_missing_raw_intensities()

    @property
    def level_names(self) -> list[str]:
        """返回业务层级名称。"""
        return list(self.head_names)

    def __len__(self) -> int:
        """返回索引内的光谱样本数。"""
        return len(self.samples)

    @property
    def class_names_by_level(self) -> list[list[str]]:
        """返回每个层级按标签索引排序的类别名称。"""
        return [list(label_map) for label_map in self.label_maps_by_level]

    @property
    def num_classes_by_level(self) -> dict[str, int]:
        """返回各层级类别数量。"""
        return {
            level_name: len(self.label_maps_by_level[level_index])
            for level_index, level_name in enumerate(self.head_names)
        }

    def preload_raw_intensities(self, intensities_by_relpath: Mapping[str, np.ndarray]) -> int:
        """按相对路径批量预填充只读强度缓存，返回命中的样本数。"""
        matched = 0
        for path in self.samples:
            if path in self._raw_intensities:
                continue
            values = intensities_by_relpath.get(normalize_relpath(path.relative_to(self.root_dir)))
            if values is None:
                continue
            array = np.asarray(values, dtype=np.float32)
            if array.flags.writeable:
                array = array.copy()
                array.setflags(write=False)
            self._raw_intensities[path] = array
            matched += 1
        return matched

    def load_missing_raw_intensities(self) -> None:
        """补读尚未缓存的光谱强度文件，并冻结数组避免增强原地修改。"""
        for index in range(len(self)):
            self.get_raw_intensity(index)

    def get_raw_intensity(self, index: int) -> np.ndarray:
        """返回指定样本的只读原始强度数组；未预加载时按需读取并缓存。"""
        path = self.samples[index]
        values = self._raw_intensities.get(path)
        if values is None:
            values = load_arc_intensity(path)
            values.setflags(write=False)
            self._raw_intensities[path] = values
        return values

    def get_class_names(self, level_name: str) -> list[str]:
        """返回指定业务层级的类别名称。"""
        level_index = self.head_name_to_idx[self.resolve_level_name(level_name)]
        return list(self.label_maps_by_level[level_index])

    def get_level_key(self, index: int, level_name: str) -> str | None:
        """返回样本在指定业务层级的稳定类别键。"""
        return self.hier_names[index].get(self.resolve_level_name(level_name))

    def resolve_level_name(self, level_name: str) -> str:
        """校验业务层级名称位于当前数据集结构内。"""
        if not isinstance(level_name, str) or not level_name.startswith("level_"):
            raise ValueError(f"level_name 必须是业务层级名称，当前为：{level_name}")
        if level_name not in self.head_name_to_idx:
            raise ValueError(
                f"未知业务层级：{level_name}；可选值：{self.level_names}"
            )
        return level_name

    def _scan_samples(self) -> None:
        """从预处理训练目录读取完整类别，光谱目录的深度必须等于标签层数。"""
        self.head_names = list(self.hierarchy.level_names)
        self.head_name_to_idx = {
            name: index for index, name in enumerate(self.head_names)
        }
        self.label_maps_by_level = [{} for _ in self.head_names]
        depth = len(self.head_names)
        samples: list[Path] = []
        labels: list[list[int]] = []
        hierarchies: list[dict[str, str]] = []
        for leaf_dir, filenames, keys in _iter_training_folders(self.root_dir, depth):
            row = [m.setdefault(key, len(m)) for m, key in zip(self.label_maps_by_level, keys)]
            hierarchy = dict(zip(self.head_names, keys))
            for filename in filenames:
                samples.append(leaf_dir / filename)
                labels.append(row)
                hierarchies.append(hierarchy.copy())
        if not samples:
            raise RuntimeError(f"训练目录中没有 .arc_data 光谱：{self.root_dir}")
        self.samples = np.fromiter(samples, dtype=object, count=len(samples))
        self.level_labels = np.asarray(labels, dtype=np.int64)
        self.hier_names = np.fromiter(hierarchies, dtype=object, count=len(samples))
