"""训练、评估和推理共用的运行时解析。"""

from __future__ import annotations

import torch


def resolve_device(
    value: torch.device | str | None = None,
    *,
    use_gpu_enable: bool = True,
) -> torch.device:
    """按显式设备、GPU 开关和 CUDA 可用性解析运行设备。"""
    if value is not None:
        return torch.device(value)
    return torch.device("cuda" if use_gpu_enable and torch.cuda.is_available() else "cpu")


def _is_native_bf16_supported() -> bool:
    """判断当前 CUDA 设备是否具备原生 bfloat16 算力（Ampere SM 8.0+）。"""
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return torch.cuda.get_device_capability()[0] >= 8 and bool(torch.cuda.is_bf16_supported())


def resolve_amp_dtype(device: torch.device, amp_enable: bool) -> torch.dtype | None:
    """解析 CUDA 自动混合精度数据类型；Ampere+ 优先 bfloat16，其余回退 float16。"""
    if not amp_enable or device.type != "cuda":
        return None
    return torch.bfloat16 if _is_native_bf16_supported() else torch.float16


def is_out_of_memory_error(error: RuntimeError) -> bool:
    """兼容 PyTorch 的专用异常和 CUDA 后端返回的普通运行时错误。"""
    return isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error).lower()


def configure_cuda_backend(deterministic_enable: bool) -> None:
    """统一配置 cuDNN benchmark 与 TF32，供训练与归因分析共用。"""
    torch.backends.cudnn.deterministic = deterministic_enable
    torch.backends.cudnn.benchmark = not deterministic_enable
    allow_tf32_enable = not deterministic_enable
    if hasattr(torch.backends.cuda.matmul, "fp32_precision") and hasattr(torch.backends.cudnn, "conv"):
        precision = "tf32" if allow_tf32_enable else "ieee"
        torch.backends.cuda.matmul.fp32_precision = precision
        torch.backends.cudnn.conv.fp32_precision = precision
    else:
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32_enable
        torch.backends.cudnn.allow_tf32 = allow_tf32_enable


__all__ = ["configure_cuda_backend", "is_out_of_memory_error", "resolve_amp_dtype", "resolve_device"]
