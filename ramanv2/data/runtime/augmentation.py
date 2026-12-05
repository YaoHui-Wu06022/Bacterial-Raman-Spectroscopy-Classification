"""训练集专用的随机光谱增强。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

from ramanv2.core.config import TrainingConfig


# 平滑增益：节点乘性系数以 1 为中心的标准差。
SMOOTH_GAIN_STD = 0.12

# 高斯噪声：基础噪声相对谱振幅的范围，以及随局部强度增长的斜率范围。
NOISE_BASE_REL_MIN = 0.005
NOISE_BASE_REL_MAX = 0.02
NOISE_SLOPE_REL_MIN = 0.0
NOISE_SLOPE_REL_MAX = 0.015

# 全谱平移的最大幅度，单位为 cm⁻¹。
AXIS_SHIFT_MAX_CM = 2.0

# 弱基线：线性项、正弦项相对振幅范围及正弦频率范围。
# 原 0–2% / 0–1% 在 SNV 后接近空操作，抬到 2–5% / 0.5–2% 才形成真实的中等扰动。
BASELINE_LIN_MIN = 0.02
BASELINE_LIN_MAX = 0.05
BASELINE_SIN_MIN = 0.005
BASELINE_SIN_MAX = 0.02
BASELINE_FREQ_MIN = 0.5
BASELINE_FREQ_MAX = 2.0

# 强基线：插值节点振幅相对范围和随机节点数量范围。
BASELINE_STRONG_AMP_MIN = 0.05
BASELINE_STRONG_AMP_MAX = 0.15
BASELINE_STRONG_KNOTS_MIN = 5
BASELINE_STRONG_KNOTS_MAX = 9


@dataclass(frozen=True)
class AugmentationSpec:
    """控制训练样本随机增强的概率与每条谱最大叠加次数。"""

    p_piecewise_gain: float
    p_noise: float
    p_axis: float
    p_baseline_weak: float
    p_baseline_strong: float
    max_pre_augs: int


def build_augmentation_spec(training_config: TrainingConfig) -> AugmentationSpec:
    """从训练配置提取随机增强规格。"""
    return AugmentationSpec(
        p_piecewise_gain=float(training_config.p_piecewise_gain),
        p_noise=float(training_config.p_noise),
        p_axis=float(training_config.p_axis),
        p_baseline_weak=float(training_config.p_baseline_weak),
        p_baseline_strong=float(training_config.p_baseline_strong),
        max_pre_augs=int(training_config.max_pre_augs),
    )


def augment_raw_spectrum(
    values: np.ndarray,
    augmentation_spec: AugmentationSpec,
    *,
    step_cm: float,
    segment_bounds: tuple[tuple[int, int], ...],
) -> np.ndarray:
    """随机选取增强，依次施加平移、增益、背景和噪声。"""
    augmented = np.asarray(values, dtype=np.float32)
    operations = []
    if np.random.rand() < augmentation_spec.p_axis:
        operations.append(lambda items: augment_axis_shift(items, step_cm, segment_bounds))
    if np.random.rand() < augmentation_spec.p_piecewise_gain:
        operations.append(augment_smooth_gain)
    baseline_random = np.random.rand()
    if baseline_random < augmentation_spec.p_baseline_weak:
        operations.append(augment_weak_baseline)
    elif baseline_random < augmentation_spec.p_baseline_weak + augmentation_spec.p_baseline_strong:
        operations.append(augment_strong_baseline)
    if np.random.rand() < augmentation_spec.p_noise:
        operations.append(augment_gaussian_noise)

    max_operations = max(augmentation_spec.max_pre_augs, 0)
    if len(operations) > max_operations:
        selected = np.random.choice(len(operations), size=max_operations, replace=False)
        operations = [operations[index] for index in sorted(selected)]
    for operation in operations:
        augmented = operation(augmented)
    return augmented.astype(np.float32, copy=False)


def _robust_amplitude(values: np.ndarray) -> float:
    """使用 1% 与 99% 分位差估计对异常峰稳定的振幅。"""
    lower, upper = np.percentile(np.asarray(values, dtype=np.float32), [1, 99])
    return max(float(upper - lower), 1e-6)


def augment_smooth_gain(values: np.ndarray, gain_std: float = SMOOTH_GAIN_STD) -> np.ndarray:
    """用 5–8 个随机节点构造连续乘性增益，调节各波段的相对峰强。"""
    values = np.asarray(values, dtype=np.float32)
    if values.size < 2:
        return values.copy()
    count = np.random.randint(5, 9)
    knots = np.linspace(0, values.size - 1, count)
    gains = np.random.normal(1.0, gain_std, size=count)
    envelope = PchipInterpolator(knots, gains)(np.arange(values.size))
    return (values * envelope).astype(np.float32)


def augment_gaussian_noise(values: np.ndarray) -> np.ndarray:
    """加入与谱振幅和当前位置强度相关的高斯噪声。"""
    values = np.asarray(values, dtype=np.float32)
    amplitude = _robust_amplitude(values)
    base = np.random.uniform(NOISE_BASE_REL_MIN, NOISE_BASE_REL_MAX) * amplitude
    slope = np.random.uniform(NOISE_SLOPE_REL_MIN, NOISE_SLOPE_REL_MAX)
    sigma = base + slope * np.abs(values)
    return values + np.random.randn(*values.shape).astype(np.float32) * sigma.astype(np.float32)


def augment_weak_baseline(values: np.ndarray) -> np.ndarray:
    """加入线性和正弦构成的弱低频背景扰动。"""
    values = np.asarray(values, dtype=np.float32)
    amplitude = _robust_amplitude(values)
    positions = np.linspace(-0.5, 0.5, len(values), dtype=np.float32)
    linear = np.random.uniform(BASELINE_LIN_MIN, BASELINE_LIN_MAX) * amplitude
    linear *= np.random.choice((-1, 1))
    sinusoid = np.random.uniform(BASELINE_SIN_MIN, BASELINE_SIN_MAX) * amplitude
    frequency = np.random.uniform(BASELINE_FREQ_MIN, BASELINE_FREQ_MAX)
    phase = np.random.uniform(0, 2 * np.pi)
    baseline = linear * positions + sinusoid * np.sin(2 * np.pi * frequency * positions + phase)
    return values + baseline.astype(np.float32)


def augment_strong_baseline(values: np.ndarray) -> np.ndarray:
    """使用单调分段三次插值生成更明显的平滑低频背景。"""
    values = np.asarray(values, dtype=np.float32)
    if len(values) < 2:
        return values.copy()
    knot_minimum = max(2, min(BASELINE_STRONG_KNOTS_MIN, len(values)))
    knot_maximum = max(knot_minimum, min(BASELINE_STRONG_KNOTS_MAX, len(values)))
    knot_count = np.random.randint(knot_minimum, knot_maximum + 1)
    knots = np.linspace(0, len(values) - 1, knot_count, dtype=np.float32)
    knot_values = np.random.uniform(-1.0, 1.0, knot_count).astype(np.float32)
    knot_values *= (
        np.random.uniform(BASELINE_STRONG_AMP_MIN, BASELINE_STRONG_AMP_MAX)
        * _robust_amplitude(values)
    )
    positions = np.arange(len(values), dtype=np.float32)
    baseline = PchipInterpolator(knots, knot_values)(positions).astype(np.float32)
    return values + baseline


def shift_raw_spectrum(
    values: np.ndarray,
    shift_cm: float,
    step_cm: float,
    segment_bounds: tuple[tuple[int, int], ...],
) -> np.ndarray:
    """对有效段施加确定的波数平移（单位 cm⁻¹），段内线性插值并沿用端点值。"""
    values = np.asarray(values, dtype=np.float32)
    if values.size < 2 or float(shift_cm) == 0.0:
        return values.copy()
    shift_points = float(shift_cm) / float(step_cm)
    shifted = np.empty_like(values)
    for start, stop in segment_bounds:
        points = np.arange(stop - start, dtype=np.float32)
        shifted[start:stop] = np.interp(points - shift_points, points, values[start:stop])
    return shifted


def augment_axis_shift(
    values: np.ndarray,
    step_cm: float,
    segment_bounds: tuple[tuple[int, int], ...],
    *,
    max_shift_cm: float = AXIS_SHIFT_MAX_CM,
) -> np.ndarray:
    """各有效段共享同一随机波数位移，段内插值并沿用本段端点值。"""
    values = np.asarray(values, dtype=np.float32)
    if values.size < 2:
        return values.copy()
    shift_cm = float(np.random.uniform(-max_shift_cm, max_shift_cm))
    return shift_raw_spectrum(values, shift_cm, step_cm, segment_bounds)
