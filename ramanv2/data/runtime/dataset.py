"""基于数据索引构建 PyTorch 训练数据视图。"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from ramanv2.core.input_spec import InputSpec
from ramanv2.data.runtime.augmentation import AugmentationSpec, augment_raw_spectrum
from ramanv2.data.runtime.index import DatasetIndex


class RamanDataset(Dataset):
    """返回原始或增强后的单通道强度，由训练设备统一构建模型通道。"""

    def __init__(
        self,
        dataset_index: DatasetIndex,
        input_spec: InputSpec,
        augmentation_spec: AugmentationSpec | None = None,
    ) -> None:
        self.dataset_index = dataset_index
        self.input_spec = input_spec
        self.augmentation_spec = augmentation_spec

    def __len__(self) -> int:
        """返回索引中的样本数量。"""
        return len(self.dataset_index.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, np.ndarray, str]:
        """返回单通道强度、多层数值标签和样本路径。"""
        values = self.dataset_index.get_raw_intensity(index)
        if self.augmentation_spec is not None:
            values = augment_raw_spectrum(
                values,
                self.augmentation_spec,
                step_cm=self.input_spec.step_cm,
                segment_bounds=self.input_spec.segment_bounds or ((0, values.size),),
            )
        return (
            torch.tensor(values, dtype=torch.float32),
            self.dataset_index.level_labels[index],
            str(self.dataset_index.samples[index]),
        )
