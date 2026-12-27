"""批量构建模型输入通道。"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import islice

import numpy as np
import torch
import torch.nn.functional

from ramanv2.core.input_spec import InputSpec
from ramanv2.spectra.filters import sg_coeff
from ramanv2.spectra.normalize import normalize_spectrum


def build_sg_kernels(
    input_spec: InputSpec,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按输入规格建立平滑与一阶导数所需的 SG 卷积核。"""
    smooth_kernel = _build_sg_kernel(input_spec.smooth_window, 0, device)
    d1_kernel = _build_sg_kernel(input_spec.d1_window, 1, device)
    return smooth_kernel, d1_kernel


def _build_sg_kernel(
    window_length: int,
    derivative: int,
    device: torch.device | str,
) -> torch.Tensor:
    """将 Savitzky-Golay 系数包装为单通道一维卷积核。"""
    coefficients = sg_coeff(window_length, 3, derivative)
    return torch.tensor(coefficients, dtype=torch.float32, device=device)


def _segment_conv1d(
    signal: torch.Tensor,
    kernel: torch.Tensor,
    segment_bounds: tuple[tuple[int, int], ...],
) -> torch.Tensor:
    """按有效段做 FP32 滑窗加权，避免低精度卷积影响导数。"""
    window_size = kernel.numel()
    padding = window_size // 2
    outputs = []
    for start, stop in segment_bounds:
        segment = signal[..., start:stop]
        padded = torch.nn.functional.pad(segment.unsqueeze(1), (padding, padding), mode="replicate")
        windows = padded.squeeze(1).unfold(-1, window_size, 1)
        outputs.append((windows * kernel).sum(dim=-1))
    return torch.cat(outputs, dim=-1)


def build_model_input(
    values: torch.Tensor,
    input_spec: InputSpec,
    smooth_kernel: torch.Tensor,
    d1_kernel: torch.Tensor,
) -> torch.Tensor:
    """将设备上的 ``[B, L]`` 强度批次转换为 ``[B, C, L]``。"""
    segment_bounds = input_spec.segment_bounds or ((0, values.size(-1)),)
    channels = [normalize_spectrum(values, input_spec.norm_method)]
    if input_spec.smooth_enable:
        smoothed = _segment_conv1d(values, smooth_kernel, segment_bounds)
        channels.append(normalize_spectrum(smoothed, input_spec.norm_method))
    if input_spec.d1_enable:
        # SG 一阶导核本身已包含局部多项式平滑，直接作用于原谱避免二次平滑。
        d1_values = _segment_conv1d(values, d1_kernel, segment_bounds)
        channels.append(normalize_spectrum(d1_values / input_spec.step_cm, input_spec.norm_method))
    if len(channels) != input_spec.in_channels:
        raise ValueError("输入规格通道数与构建结果不一致")
    return torch.stack(channels, dim=1)


class InputPreprocessor:
    """训练、评估与推理共用同一套设备端通道构建。"""

    def __init__(self, input_spec: InputSpec, device: torch.device | str) -> None:
        self.input_spec = input_spec
        self.device = torch.device(device)
        self.smooth_kernel, self.d1_kernel = build_sg_kernels(input_spec, device)

    def preprocess_batch(self, values: torch.Tensor) -> torch.Tensor:
        """将单通道批次搬到目标设备并构建 FP32 模型输入。"""
        values = values.to(self.device, dtype=torch.float32, non_blocking=True)
        return build_model_input(values, self.input_spec, self.smooth_kernel, self.d1_kernel)

    def iter_input_batches(
        self, intensities: Iterable[np.ndarray], batch_size: int = 64,
    ) -> Iterator[torch.Tensor]:
        """按原顺序分批构建通道，限制平滑和导数计算的临时内存。"""
        spectra = iter(intensities)
        while batch := list(islice(spectra, batch_size)):
            yield self.preprocess_batch(torch.from_numpy(np.stack(batch)))

    def preprocess_intensity(self, values: np.ndarray) -> torch.Tensor:
        """处理一条强度数组并返回批量形状 ``[1, C, L]``。"""
        return self.preprocess_batch(torch.tensor(values, dtype=torch.float32).unsqueeze(0))
