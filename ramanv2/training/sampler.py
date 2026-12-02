"""按菌种、来源和测量编号平衡训练批次。"""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Iterator, Sequence
from pathlib import Path

from torch.utils.data import Sampler
from ramanv2.data.naming import parse_training_source


class SourceBalancedBatchSampler(Sampler[list[int]]):
    """轮换菌种和来源，每轮优先取两个来源、每个来源最多两个不同测量。"""

    def __init__(
        self,
        paths: Sequence[Path | str],
        species_labels: Sequence[int],
        batch_size: int,
        seed: int,
    ) -> None:
        self._groups: dict[int, dict[str, dict[str, list[int]]]] = {}
        for index, (path, label) in enumerate(zip(paths, species_labels, strict=True)):
            source, measurement = parse_training_source(path)
            measurements = self._groups.setdefault(int(label), {}).setdefault(source, {})
            measurements.setdefault(measurement, []).append(index)

        measurement_count = sum(
            len(measurements) for sources in self._groups.values() for measurements in sources.values()
        )
        self._sample_count = len(paths)
        self._batch_size = min(batch_size, measurement_count)
        if self._batch_size <= 0:
            raise ValueError("来源均衡采样需要非空训练集和正数 batch_size")
        self._seed = seed
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """用训练 epoch 决定洗牌顺序，使断点续训可以复现采样顺序。"""
        self._epoch = epoch

    def __len__(self) -> int:
        return (self._sample_count + self._batch_size - 1) // self._batch_size

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self._seed + self._epoch)
        species_order = deque(rng.sample(list(self._groups), len(self._groups)))
        source_order = {
            label: deque(rng.sample(list(sources), len(sources)))
            for label, sources in self._groups.items()
        }
        # 队列轮换让同一来源内的不同测量和同一测量的重复谱在批次之间轮流参与。
        cell_order = {}
        for label, sources in self._groups.items():
            for source, measurements in sources.items():
                cells = [
                    (indices[0], deque(rng.sample(indices, len(indices))))
                    for indices in measurements.values()
                ]
                cell_order[label, source] = deque(rng.sample(cells, len(cells)))

        for start in range(0, self._sample_count, self._batch_size):
            size = min(self._batch_size, self._sample_count - start)
            batch: list[int] = []
            used_cells: set[int] = set()
            while len(batch) < size:
                label = species_order[0]
                species_order.rotate(-1)
                sources = source_order[label]
                for _ in range(min(2, len(sources))):
                    if len(batch) == size:
                        break
                    source = sources[0]
                    sources.rotate(-1)
                    cells = cell_order[label, source]
                    quota = min(2, size - len(batch))
                    for _ in range(len(cells)):
                        cell_key, spectra = cells[0]
                        cells.rotate(-1)
                        if cell_key in used_cells:
                            continue
                        batch.append(spectra[0])
                        spectra.rotate(-1)
                        used_cells.add(cell_key)
                        quota -= 1
                        if quota == 0:
                            break
            rng.shuffle(batch)
            yield batch
