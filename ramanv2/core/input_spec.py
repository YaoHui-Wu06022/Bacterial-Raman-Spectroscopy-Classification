"""模型输入张量的稳定规格。"""

from __future__ import annotations

from dataclasses import dataclass

from ramanv2.core.config import DEFAULT_BUILD_CONFIG, DataBuildConfig, InputConfig
from ramanv2.spectra.axis import build_wn_ref, resolve_baseline_fit_range
from ramanv2.spectra.bad_bands import build_valid_mask, contiguous_valid_slices


@dataclass(frozen=True)
class InputSpec:
    """描述确定性光谱输入处理与模型张量形状。

    ``segment_bounds`` 是剔除坏段后各有效段在紧凑数组中的半开区间，
    供平移、平滑和求导按段处理，避免混合坏段两侧采样点。
    """

    in_channels: int
    point_count: int
    norm_method: str = "snv"
    smooth_enable: bool = False
    d1_enable: bool = False
    dual_view_enable: bool = False
    smooth_window: int = 11
    d1_window: int = 15
    step_cm: float = 1.0
    segment_bounds: tuple[tuple[int, int], ...] = ()


def build_input_spec(input_config: InputConfig) -> InputSpec:
    """从输入配置构建模型和数据层共用的张量规格。"""
    raw_point_count = int(input_config.target_points)
    if raw_point_count < 2:
        raise ValueError("target_points 必须至少为 2")
    axis = build_wn_ref(input_config.cut_min, input_config.cut_max, raw_point_count)
    mask = build_valid_mask(axis, input_config.bad_bands)
    segment_bounds = ((0, raw_point_count),)
    if mask is not None:
        offset = 0
        bounds = []
        for band in contiguous_valid_slices(mask):
            stop = offset + band.stop - band.start
            bounds.append((offset, stop))
            offset = stop
        if not bounds:
            raise ValueError("坏段移除了全部输入点")
        segment_bounds = tuple(bounds)
    in_channels = 1 + int(input_config.smooth_use) + int(input_config.d1_use)
    return InputSpec(
        in_channels=in_channels,
        point_count=segment_bounds[-1][1],
        norm_method=str(input_config.norm_method),
        smooth_enable=bool(input_config.smooth_use),
        d1_enable=bool(input_config.d1_use),
        dual_view_enable=bool(input_config.dual_view_use),
        smooth_window=int(input_config.win_smooth),
        d1_window=int(input_config.win1),
        step_cm=(float(input_config.cut_max) - float(input_config.cut_min))
        / (raw_point_count - 1),
        segment_bounds=segment_bounds,
    )


def build_baseline_kwargs(input_config: InputConfig, build_config: DataBuildConfig) -> dict:
    """训练、推理和单谱预览使用相同的拟合窗及坏段。"""
    fit_min, fit_max = resolve_baseline_fit_range(
        input_config.cut_min, input_config.cut_max, build_config.baseline_fit_min, build_config.baseline_fit_max,
    )
    return {
        "bad_bands": input_config.bad_bands,
        "baseline_lam": build_config.baseline_lam,
        "baseline_asls_p": build_config.baseline_asls_p,
        "baseline_max_iter": build_config.baseline_max_iter,
        "baseline_fit_min": fit_min,
        "baseline_fit_max": fit_max,
        "baseline_method": build_config.baseline_method,
    }


def build_preprocess_kwargs(
    input_config: InputConfig,
    build_config: DataBuildConfig = DEFAULT_BUILD_CONFIG,
    reference_axis=None,
) -> dict:
    """默认按输入规格生成完整参考轴，独测构建可复用训练时的参考轴。"""
    if reference_axis is None:
        reference_axis = build_wn_ref(input_config.cut_min, input_config.cut_max, int(input_config.target_points))
    return {
        "cut_min": input_config.cut_min,
        "cut_max": input_config.cut_max,
        "reference_wavenumbers": reference_axis,
        **build_baseline_kwargs(input_config, build_config),
    }
