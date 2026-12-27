"""小球谱参考峰拟合与日期级仿射参数计算。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


PRIMARY_PEAKS = (620.9, 1001.4, 1602.3)
AUXILIARY_PEAKS = (1031.8, 1583.1)
PRIMARY_STD = (0.69, 0.54, 0.73)
MIN_SNR = 8.0
# 1583.1 与相邻主峰重叠，单独放宽该辅助峰的信噪比门槛。
OVERLAP_MIN_SNR = 6.5
COARSE_SEARCH_MAX_CM = 150.0
COARSE_GRID_STEP_CM = 1.0
MIN_TEMPLATE_CORRELATION = 0.55
MIN_REGION_CORRELATION = 0.35
REFINED_RADIUS = 18.0
ISOLATED_PRIMARY_RADIUS = 12.0
AUXILIARY_RADIUS = 10.0
OVERLAP_RADIUS = 17.0
# 三个主峰区合成聚苯乙烯模板：(波数起止, ((峰位, 相对幅值, FWHM), ...))
_PS_TEMPLATE_REGIONS = (
    (600.0, 642.0, ((620.9, 1.0, 10.0),)),
    (980.0, 1050.0, ((1001.4, 1.0, 10.0), (1031.8, 0.28, 10.0))),
    (1565.0, 1622.0, ((1583.1, 0.45, 10.0), (1602.3, 1.0, 11.0))),
)


@dataclass(frozen=True)
class PeakFit:
    """保存一个参考峰的拟合中心和质量状态。"""

    target: float
    center: float | None
    rmse: float | None
    snr: float | None
    status: str


@dataclass(frozen=True)
class CoarseShiftEstimate:
    """保存互相关粗定位频移及聚苯乙烯模板匹配度。"""

    shift_cm: float | None
    correlation: float
    region_correlations: tuple[float, float, float]
    is_bead: bool


def evaluate_pseudo_voigt(
    x: np.ndarray,
    baseline: float,
    slope: float,
    amplitude: float,
    center: float,
    fwhm: float,
    lorentz_fraction: float,
) -> np.ndarray:
    """计算带一次线性基线的 pseudo-Voigt 峰形。"""
    distance = np.square((x - center) / fwhm)
    gaussian = np.exp(-4.0 * np.log(2.0) * distance)
    lorentz = 1.0 / (1.0 + 4.0 * distance)
    profile = (1.0 - lorentz_fraction) * gaussian + lorentz_fraction * lorentz
    return baseline + slope * (x - center) + amplitude * profile


def evaluate_double_pseudo_voigt(
    x: np.ndarray,
    baseline: float,
    slope: float,
    first_amplitude: float,
    first_center: float,
    first_fwhm: float,
    first_lorentz_fraction: float,
    second_amplitude: float,
    second_center: float,
    second_fwhm: float,
    second_lorentz_fraction: float,
) -> np.ndarray:
    """计算共享线性基线的双 pseudo-Voigt 峰形。"""
    first = evaluate_pseudo_voigt(
        x, baseline, slope, first_amplitude, first_center, first_fwhm, first_lorentz_fraction,
    )
    second = evaluate_pseudo_voigt(
        x, 0.0, 0.0, second_amplitude, second_center, second_fwhm, second_lorentz_fraction,
    )
    return first + second


def _finite_sorted_arrays(wavenumbers: np.ndarray, intensities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = np.isfinite(wavenumbers) & np.isfinite(intensities)
    x = np.asarray(wavenumbers[mask], dtype=np.float64)
    y = np.asarray(intensities[mask], dtype=np.float64)
    order = np.argsort(x)
    return x[order], y[order]


def _is_saturated_peak(intensities: np.ndarray) -> bool:
    if intensities.size < 3:
        return False
    maximum = float(np.max(intensities))
    at_peak = np.isclose(intensities, maximum, rtol=0.0, atol=max(abs(maximum) * 1e-10, 1e-12))
    return bool(np.any(at_peak[:-2] & at_peak[1:-1] & at_peak[2:]))


def _fit_pseudo_voigt_peak(
    wavenumbers: np.ndarray,
    intensities: np.ndarray,
    target: float,
    center_hint: float,
    radius: float,
    *,
    neighbor_hint: float | None = None,
) -> PeakFit:
    """输入已过滤并排序。1583.1 与相邻主峰共用线性基线，只报告第一个峰。"""
    from scipy.optimize import curve_fit

    overlap = neighbor_hint is not None
    if overlap:
        left, right = center_hint - radius, neighbor_hint + radius
        mask = (wavenumbers >= left) & (wavenumbers <= right)
    else:
        mask = np.abs(wavenumbers - center_hint) <= radius
    x, y = wavenumbers[mask], intensities[mask]
    if x.size < (12 if overlap else 9):
        return PeakFit(target, None, None, None, "window_too_small")
    if _is_saturated_peak(y):
        return PeakFit(target, None, None, None, "saturated")

    edge_count = max(2, x.size // 6)
    edge_x = np.concatenate((x[:edge_count], x[-edge_count:]))
    edge_y = np.concatenate((y[:edge_count], y[-edge_count:]))
    slope, baseline = np.polyfit(edge_x - center_hint, edge_y, 1)
    residual = y - (baseline + slope * (x - center_hint))
    amplitude = max(float(np.max(residual)), np.finfo(float).eps)
    value_range = max(float(np.ptp(y)), amplitude, 1.0)
    step = max(float(np.median(np.diff(x))), np.finfo(float).eps)
    span = max(right - left, step) if overlap else radius
    slope_limit = max(value_range / span * 5.0, 1.0)
    lower = [float(y.min() - 2.0 * value_range), -slope_limit]
    upper = [float(y.max() + 2.0 * value_range), slope_limit]
    initial = [baseline, slope]
    width = max(6.0, step * 2.0)
    if overlap:
        # 分别约束两个峰的中心，避免弱辅助峰和强主峰互换。
        for hint, height in ((center_hint, amplitude * 0.25), (neighbor_hint, amplitude)):
            initial.extend([height, hint, width, 0.5])
            lower.extend([0.0, hint - AUXILIARY_RADIUS, step, 0.0])
            upper.extend([10.0 * value_range, hint + AUXILIARY_RADIUS, 2.0 * radius, 1.0])
    else:
        initial.extend([amplitude, float(x[np.argmax(residual)]), min(width, radius), 0.5])
        lower.extend([0.0, float(x.min()), step, 0.0])
        upper.extend([10.0 * value_range, float(x.max()), 2.0 * radius, 1.0])

    profile = evaluate_double_pseudo_voigt if overlap else evaluate_pseudo_voigt
    try:
        parameters, _ = curve_fit(
            profile, x, y, p0=np.clip(initial, lower, upper), bounds=(lower, upper),
            maxfev=50000 if overlap else 30000,
        )
    except (RuntimeError, ValueError):
        return PeakFit(target, None, None, None, "fit_failed")

    fit_residual = y - profile(x, *parameters)
    noise = float(np.std(fit_residual, ddof=1))
    snr = float(parameters[2] / max(noise, np.finfo(float).eps))
    status = "ok" if snr >= (OVERLAP_MIN_SNR if overlap else MIN_SNR) else "low_snr"
    rmse = float(np.sqrt(np.mean(np.square(fit_residual))))
    return PeakFit(target, float(parameters[3]), rmse, snr, status)


def has_valid_primary(fits: dict[float, PeakFit]) -> bool:
    return all(fits[target].status == "ok" for target in PRIMARY_PEAKS)


def fit_date_affine(primary_fits: list[dict[float, PeakFit]]) -> tuple[float, float, dict[float, float]] | None:
    valid = [fits for fits in primary_fits if has_valid_primary(fits)]
    if not valid:
        return None
    raw_centers = np.asarray(
        [np.median([fits[target].center for fits in valid]) for target in PRIMARY_PEAKS],
        dtype=np.float64,
    )
    weights = 1.0 / np.asarray(PRIMARY_STD, dtype=np.float64)
    scale, offset = np.polyfit(raw_centers, PRIMARY_PEAKS, 1, w=weights)
    residuals = {
        target: float(scale * center + offset - target)
        for target, center in zip(PRIMARY_PEAKS, raw_centers)
    }
    return float(scale), float(offset), residuals


def fit_auxiliary_peaks(
    primary: dict[float, PeakFit],
    scale: float,
    offset: float,
    wavenumbers: np.ndarray,
    intensities: np.ndarray,
) -> dict[float, PeakFit]:
    """在已校正轴上拟合辅助峰，沿用相邻主峰的剩余偏移。"""
    x, y = _finite_sorted_arrays(scale * wavenumbers + offset, intensities)
    first, second = AUXILIARY_PEAKS
    middle, last = PRIMARY_PEAKS[1:]
    middle_center = primary[middle].center
    last_center = primary[last].center
    first_hint = first if middle_center is None else first + (scale * middle_center + offset - middle)
    primary_hint = last if last_center is None else scale * last_center + offset
    return {
        first: _fit_pseudo_voigt_peak(x, y, first, first_hint, AUXILIARY_RADIUS),
        second: _fit_pseudo_voigt_peak(
            x, y, second, second + (primary_hint - last), OVERLAP_RADIUS, neighbor_hint=primary_hint,
        ),
    }


@lru_cache(maxsize=1)
def _build_ps_template_regions() -> tuple[tuple[float, int, np.ndarray], ...]:
    """构建三峰区归一化一阶导聚苯乙烯模板，复用于每条小球谱的粗定位。"""
    regions = []
    for lower, upper, peaks in _PS_TEMPLATE_REGIONS:
        grid = np.arange(lower, upper + 0.5 * COARSE_GRID_STEP_CM, COARSE_GRID_STEP_CM)
        profile = np.zeros_like(grid, dtype=np.float64)
        for center, amplitude, fwhm in peaks:
            profile += evaluate_pseudo_voigt(grid, 0.0, 0.0, amplitude, center, fwhm, 0.5)
        deriv = np.gradient(profile, COARSE_GRID_STEP_CM)
        deriv = deriv - float(np.mean(deriv))
        norm = float(np.linalg.norm(deriv))
        regions.append((lower, int(grid.size), deriv / norm))
    return tuple(regions)


def compute_coarse_shift(
    wavenumbers: np.ndarray,
    intensities: np.ndarray,
    *,
    search_max_cm: float = COARSE_SEARCH_MAX_CM,
) -> CoarseShiftEstimate:
    """用三峰区一阶导归一化互相关估计粗频移，并拦截非小球光谱。

    返回的 ``shift_cm`` 满足 ``raw_peak + shift_cm ≈ target_peak``；
    当平均或单区模板相关系数不达标，或光谱波数覆盖不足时，返回 ``is_bead=False``。
    """
    from scipy.ndimage import median_filter

    x, y = _finite_sorted_arrays(wavenumbers, intensities)
    if x.size < 50:
        return CoarseShiftEstimate(None, 0.0, (0.0, 0.0, 0.0), False)
    step = COARSE_GRID_STEP_CM
    # 仅在粗定位副本上做 3 点中值抑制孤立宇宙射线尖峰，不影响后续主峰拟合原谱。
    cleaned = median_filter(y, size=3, mode="nearest")
    grid_low = float(np.ceil(x[0] / step) * step)
    grid_high = float(np.floor(x[-1] / step) * step)
    if grid_high - grid_low < 800.0:
        return CoarseShiftEstimate(None, 0.0, (0.0, 0.0, 0.0), False)
    grid_x = np.arange(grid_low, grid_high + 0.5 * step, step)
    grid_y = np.interp(grid_x, x, cleaned)
    grid_d1 = np.gradient(grid_y, step)

    lags = np.arange(-search_max_cm, search_max_cm + 0.5 * step, step)
    region_scores: list[np.ndarray] = []
    region_valid = np.ones(lags.size, dtype=bool)
    for region_low, count, template_d1 in _build_ps_template_regions():
        starts = np.rint((region_low - lags - grid_low) / step).astype(np.intp)
        valid = (starts >= 0) & (starts + count <= grid_x.size)
        region_valid &= valid
        scores = np.full(lags.size, -1.0, dtype=np.float64)
        if np.any(valid):
            valid_starts = starts[valid]
            indices = valid_starts[:, None] + np.arange(count, dtype=np.intp)[None, :]
            segments = grid_d1[indices]
            segments = segments - np.mean(segments, axis=1, keepdims=True)
            norms = np.linalg.norm(segments, axis=1)
            nonzero = norms > 0.0
            corr = np.zeros(valid_starts.size, dtype=np.float64)
            corr[nonzero] = (segments[nonzero] @ template_d1) / norms[nonzero]
            scores[valid] = corr
        region_scores.append(scores)

    if not np.any(region_valid):
        return CoarseShiftEstimate(None, 0.0, (0.0, 0.0, 0.0), False)
    combined = np.where(region_valid, sum(region_scores) / len(region_scores), -2.0)
    best_index = int(np.argmax(combined))
    best_regions = tuple(float(scores[best_index]) for scores in region_scores)
    best_corr = float(combined[best_index])
    is_bead = (
        best_corr >= MIN_TEMPLATE_CORRELATION
        and min(best_regions) >= MIN_REGION_CORRELATION
    )
    best_shift = float(lags[best_index]) if is_bead else None
    return CoarseShiftEstimate(best_shift, best_corr, best_regions, is_bead)


def compute_intra_date_spread(primary_fits: list[dict[float, PeakFit]]) -> float | None:
    """计算同日有效小球 1001.4 cm^-1 主峰峰位极差（max - min）；无有效小球时返回 None。"""
    centers = [
        float(fits[PRIMARY_PEAKS[1]].center)
        for fits in primary_fits
        if has_valid_primary(fits) and fits[PRIMARY_PEAKS[1]].center is not None
    ]
    return max(centers) - min(centers) if centers else None


def fit_primary_peaks(
    wavenumbers: np.ndarray,
    intensities: np.ndarray,
    *,
    coarse: CoarseShiftEstimate | None = None,
) -> dict[float, PeakFit]:
    """先用互相关粗定位并过滤非小球谱，再按粗拟合结果缩小窗口精修主峰。"""
    estimate = coarse if coarse is not None else compute_coarse_shift(wavenumbers, intensities)
    if not estimate.is_bead or estimate.shift_cm is None:
        return {target: PeakFit(target, None, None, None, "non_bead") for target in PRIMARY_PEAKS}
    # 粗拟合和精修共享同一份有序原谱，避免为每个峰反复排序。
    wavenumbers, intensities = _finite_sorted_arrays(wavenumbers, intensities)
    initial = {
        target: _fit_pseudo_voigt_peak(wavenumbers, intensities, target, target - estimate.shift_cm, REFINED_RADIUS)
        for target in PRIMARY_PEAKS
    }
    anchors = [target for target in PRIMARY_PEAKS if initial[target].status == "ok"]
    if len(anchors) < 2:
        return initial
    raw = np.asarray([initial[target].center for target in anchors], dtype=np.float64)
    scale, offset = np.polyfit(raw, anchors, 1)
    return {
        target: _fit_pseudo_voigt_peak(
            wavenumbers, intensities, target, (target - offset) / scale,
            ISOLATED_PRIMARY_RADIUS if target == PRIMARY_PEAKS[-1] else REFINED_RADIUS,
        )
        for target in PRIMARY_PEAKS
    }
