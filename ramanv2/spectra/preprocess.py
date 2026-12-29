"""离线单谱清洗的基础算子。

此模块只处理数值数组，不负责数据集目录遍历、日志写入或绘图。"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.linalg import solveh_banded
from scipy.signal import savgol_filter

from .axis import resolve_baseline_fit_range
from .bad_bands import build_valid_mask, contiguous_valid_slices, normalize_bad_bands


# 基线拟合前只压制单点噪声，避免 airPLS 重加权在相近谱之间跳到不同不动点。
BASELINE_INPUT_SMOOTH_WINDOW = 5
# 多项式基线的固定阶数，配合非对称迭代加权抑制峰位被拉高。
BASELINE_POLY_DEGREE = 5


@lru_cache(maxsize=32)
def _build_baseline_penalty_band(length: int, lam: float) -> np.ndarray:
    """缓存二阶差分惩罚矩阵 lam * (D^T D) 的上带状存储（供 solveh_banded 使用）。"""
    if length < 3:
        raise ValueError(f"基线拟合谱长至少需要 3 个点，当前为 {length}")
    band = np.zeros((3, length), dtype=np.float64)
    band[0, 2:] = 1.0
    band[1, 2:-1] = -4.0
    band[1, 1] = band[1, -1] = -2.0
    band[2, 0] = band[2, -1] = 1.0
    # 仅有一个二阶差分时，主对角线为 (1, 4, 1)。
    band[2, 1] = band[2, -2] = 4.0 if length == 3 else 5.0
    band[2, 2:-2] = 6.0
    band *= float(lam)
    band.setflags(write=False)
    return band


def _solve_whittaker_system(
    penalty_band: np.ndarray,
    weights: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    """用对称正定五对角求解器解 (diag(w) + lam * D^T D) z = w * y。"""
    upper_band = penalty_band.copy()
    upper_band[2, :] += weights
    return solveh_banded(
        upper_band,
        weights * values,
        lower=False,
        overwrite_ab=True,
        overwrite_b=True,
        check_finite=False,
    )


def _build_baseline_system(spectrum, lam: float, valid_mask):
    """AsLS 和 airPLS 共用初始方程，掩码外的值也要清零，避免 0 × NaN。"""
    values = np.asarray(spectrum, dtype=np.float64)
    length = len(values)
    penalty_band = _build_baseline_penalty_band(length, float(lam))
    weights = np.ones(length, dtype=np.float64)
    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        weights[~valid_mask] = 0.0
        values = np.where(valid_mask, values, 0.0)
    return values, weights, penalty_band, valid_mask


def asls_baseline(spectrum, lam: float = 1e5, p: float = 0.005, niter: int = 15, valid_mask=None):
    """使用 AsLS 估计基线；坏波段可通过掩码完全排除。"""
    values, weights, penalty_band, valid_mask = _build_baseline_system(spectrum, lam, valid_mask)

    baseline = np.zeros(len(values), dtype=np.float64)
    for _ in range(int(niter)):
        baseline = _solve_whittaker_system(penalty_band, weights, values)
        next_weights = np.where(values > baseline, p, 1 - p)
        if valid_mask is not None:
            next_weights[~valid_mask] = 0.0
        # 权重固定时，后续迭代会求解同一个线性系统。
        if np.array_equal(next_weights, weights):
            break
        weights = next_weights
    return baseline


def airpls_baseline(spectrum, lam: float = 1e5, niter: int = 15, valid_mask=None):
    """使用 airPLS 估计基线，迭代提高负残差位置的拟合权重。"""
    values, weights, penalty_band, valid_mask = _build_baseline_system(spectrum, lam, valid_mask)
    valid_values = values if valid_mask is None else values[valid_mask]
    stop_scale = max(float(np.sum(np.abs(valid_values))), 1e-12)

    baseline = np.zeros(len(values), dtype=np.float64)
    for iteration in range(1, int(niter) + 1):
        baseline = _solve_whittaker_system(penalty_band, weights, values)
        residual = values - baseline
        negative_mask = residual < 0
        if valid_mask is not None:
            negative_mask &= valid_mask
        negative = np.abs(residual[negative_mask])
        negative_sum = float(np.sum(negative))
        if negative_sum <= 1e-3 * stop_scale:
            break

        # 复用负残差权重设置两端，随后仍要排除坏波段。
        negative_weights = np.exp(np.clip(iteration * negative / max(negative_sum, 1e-12), -60.0, 60.0))
        weights.fill(0.0)
        weights[negative_mask] = negative_weights
        if negative_weights.size:
            weights[0] = weights[-1] = negative_weights.max()
        if valid_mask is not None:
            weights[~valid_mask] = 0.0
    return baseline.astype(np.float32, copy=False)


def estimate_baseline(
    spectrum,
    method: str = "asls",
    lam: float = 1e5,
    p: float = 0.005,
    niter: int = 15,
    valid_mask=None,
):
    """按方法名选择基线估计算法。"""
    method = str(method).lower()
    if method == "asls":
        return asls_baseline(spectrum, lam=lam, p=p, niter=niter, valid_mask=valid_mask)
    if method == "airpls":
        return airpls_baseline(spectrum, lam=lam, niter=niter, valid_mask=valid_mask)
    if method in {"poly", "polynomial"}:
        return polynomial_baseline(spectrum, p=p, niter=niter, valid_mask=valid_mask)
    raise ValueError(f"Unknown baseline method: {method}")


def polynomial_baseline(
    spectrum,
    degree: int = BASELINE_POLY_DEGREE,
    p: float = 0.01,
    niter: int = 15,
    valid_mask=None,
):
    """使用非对称迭代加权的多项式拟合估计基线。

    每轮只给高于当前曲线的点降权（权重 p），低于曲线的点保持 1-p，
    使多项式贴合下包络而不是被峰位拉起；坏段通过 valid_mask 完全排除。
    """
    values = np.asarray(spectrum, dtype=np.float64)
    length = len(values)
    if length <= degree:
        raise ValueError(f"谱长 {length} 不足多项式阶数 {degree} + 1")
    positions = np.linspace(-1.0, 1.0, length)
    # 拟合只需有效点，输出仍覆盖整个波数轴。
    fit_mask = slice(None) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    fit_x, fit_y = positions[fit_mask], values[fit_mask]
    weights = np.ones(len(fit_x), dtype=np.float64)
    baseline = np.zeros(length, dtype=np.float64)
    for _ in range(int(niter)):
        coefficients = np.polyfit(fit_x, fit_y, int(degree), w=np.sqrt(weights))
        baseline = np.polyval(coefficients, positions)
        next_weights = np.where(fit_y > baseline[fit_mask], float(p), 1.0 - float(p))
        if np.array_equal(weights, next_weights):
            break
        weights = next_weights
    return baseline.astype(np.float32, copy=False)


def smooth_valid_bands(spectrum, window: int, valid_mask=None):
    """在各有效波段内单独平滑，过短的波段保留原值。"""
    values = np.asarray(spectrum, dtype=np.float64)
    bands = (slice(None),) if valid_mask is None else contiguous_valid_slices(valid_mask)
    result = values.copy()
    for band in bands:
        if values[band].size >= window:
            result[band] = savgol_filter(values[band], window, 3, mode="interp")
    return result


def smooth_baseline_input(spectrum, valid_mask=None):
    """给基线估计提供轻度平滑输入；后续相减仍使用原始拟合段。"""
    return smooth_valid_bands(spectrum, BASELINE_INPUT_SMOOTH_WINDOW, valid_mask)


def interpolate_valid_bands(wavenumbers, spectrum, target_axis, bad_bands):
    """分有效波段插值，边界取本段端点值，禁止跨坏段借用另一侧采样点。"""
    bands = normalize_bad_bands(bad_bands)
    if not bands:
        return np.interp(target_axis, wavenumbers, spectrum)
    wavenumbers = np.asarray(wavenumbers)
    spectrum = np.asarray(spectrum)
    target_axis = np.asarray(target_axis)
    source_mask = build_valid_mask(wavenumbers, bands)
    if not build_valid_mask(target_axis, bands).all():
        raise ValueError("插值目标轴不能包含坏波段")
    return _interpolate_segments(wavenumbers[source_mask], spectrum[source_mask], target_axis, bands)


def _interpolate_segments(wavenumbers, spectrum, target_axis, bands):
    """源轴与目标轴已剔除坏段，按坏段上界分区，避免重复构造掩码。"""
    if not bands:
        return np.interp(target_axis, wavenumbers, spectrum)
    upper_edges = sorted(upper for _, upper in bands)
    source_groups = np.searchsorted(upper_edges, wavenumbers)
    target_groups = np.searchsorted(upper_edges, target_axis)
    result = np.empty(len(target_axis), dtype=np.float64)
    for group in np.unique(target_groups):
        source = source_groups == group
        target = target_groups == group
        if not source.any():
            raise ValueError("插值目标波段没有有效源采样点")
        result[target] = np.interp(target_axis[target], wavenumbers[source], spectrum[source])
    return result


def fit_baseline_spectrum(
    wavenumbers,
    spectrum,
    *,
    baseline_fit_min: float,
    baseline_fit_max: float,
    bad_bands,
    baseline_lam: float,
    baseline_asls_p: float,
    baseline_max_iter: int,
    baseline_method: str = "asls",
):
    """完成校验与基线估计，返回拟合区间上的校正谱与基线。"""
    wavenumbers = np.asarray(wavenumbers, dtype=np.float64)
    spectrum = np.asarray(spectrum, dtype=np.float32)
    if wavenumbers.ndim != 1 or spectrum.ndim != 1:
        raise ValueError(
            f"光谱输入必须是一维数组：wavenumbers.ndim={wavenumbers.ndim}, "
            f"spectrum.ndim={spectrum.ndim}"
        )
    if wavenumbers.size != spectrum.size:
        raise ValueError(
            f"波数与强度长度不一致：wavenumbers={wavenumbers.size}, "
            f"spectrum={spectrum.size}"
        )
    fit_mask = (wavenumbers >= baseline_fit_min) & (wavenumbers <= baseline_fit_max)
    fitted_wavenumbers = wavenumbers[fit_mask]
    fitted_spectrum = spectrum[fit_mask]
    valid_fit_mask = build_valid_mask(fitted_wavenumbers, bad_bands)
    valid_count = fitted_wavenumbers.size if valid_fit_mask is None else np.count_nonzero(valid_fit_mask)
    if valid_count < 10:
        return (
            fitted_wavenumbers,
            np.asarray([], dtype=np.float64),
            np.asarray([], dtype=np.float64),
        )
    baseline = estimate_baseline(
        smooth_baseline_input(fitted_spectrum, valid_fit_mask),
        method=baseline_method,
        lam=baseline_lam,
        p=baseline_asls_p,
        niter=baseline_max_iter,
        valid_mask=valid_fit_mask,
    )
    return fitted_wavenumbers, fitted_spectrum - baseline, baseline


def compute_valley_depth(axis: np.ndarray, values: np.ndarray) -> float | None:
    """710 cm⁻¹ 相对两侧的谷深。缺少完整窗口时不估计。"""
    windows = [values[np.abs(axis - center) <= 3] for center in (698, 710, 722)]
    if any(not window.size for window in windows):
        return None
    left, center, right = (window.mean() for window in windows)
    return float((left + right) / 2 - center)


VALLEY_DEPTH_LIMIT = 0.12907947301864625


def _subtract_local_background_2019(
    axis: np.ndarray, values: np.ndarray, day_depth: float = 0.0,
) -> np.ndarray:
    """先逐谱扣左端残差，再按当天 SNV 谷深超出参考上限的部分补一半。"""
    left = (axis >= 600) & (axis <= 616)
    shoulder = (axis >= 640) & (axis <= 675)
    scale = values.std()
    if scale == 0 or not left.any() or not shoulder.any():
        return values
    z = (values - values.mean()) / scale
    excess = max(0.0, np.median(z[left]) + 0.6105943184933016)
    broad = np.clip(np.median(z[shoulder]) + 0.6067106112974977, 0.0, excess)

    def cosine_weight(start, end):
        return 0.5 * (1 + np.cos(np.pi * np.clip((axis - start) / (end - start), 0, 1)))

    corrected = values - scale * ((excess - broad) * cosine_weight(590, 660) + broad * cosine_weight(645, 740))
    if day_depth > VALLEY_DEPTH_LIMIT:
        profile = np.exp(-0.5 * ((axis - 710) / 5) ** 2)
        profile[np.abs(axis - 710) >= 30] = 0
        response = compute_valley_depth(axis, profile)
        if response is not None and response < 0:
            # 以扣除左端后的标准差换回强度单位，保留后续 SNV / minmax 的统一入口。
            corrected += profile * corrected.std() * (day_depth - VALLEY_DEPTH_LIMIT) / (-2 * response)
    return corrected


def preprocess_single_spectrum(
    wavenumbers,
    spectrum,
    cut_min,
    cut_max,
    reference_wavenumbers,
    bad_bands,
    baseline_lam,
    baseline_asls_p,
    baseline_max_iter,
    baseline_fit_min=None,
    baseline_fit_max=None,
    baseline_method: str = "asls",
    local_background_enable: bool = False,
    day_depth: float = 0.0,
):
    """完成单谱基线校正、裁剪、坏段删除和插值。"""
    normalized_bands = normalize_bad_bands(bad_bands)
    fit_min, fit_max = resolve_baseline_fit_range(cut_min, cut_max, baseline_fit_min, baseline_fit_max)
    fitted_wavenumbers, corrected, _baseline = fit_baseline_spectrum(
        wavenumbers,
        spectrum,
        baseline_fit_min=fit_min,
        baseline_fit_max=fit_max,
        bad_bands=normalized_bands,
        baseline_lam=baseline_lam,
        baseline_asls_p=baseline_asls_p,
        baseline_max_iter=baseline_max_iter,
        baseline_method=baseline_method,
    )
    if not corrected.size:
        return None, None
    crop_mask = (fitted_wavenumbers >= cut_min) & (fitted_wavenumbers <= cut_max)
    target_axis = reference_wavenumbers
    if normalized_bands:
        crop_mask &= build_valid_mask(fitted_wavenumbers, normalized_bands)
        target_axis = target_axis[build_valid_mask(target_axis, normalized_bands)]
    if np.count_nonzero(crop_mask) < 10 or target_axis.size == 0:
        return None, None
    interpolated = _interpolate_segments(
        fitted_wavenumbers[crop_mask], corrected[crop_mask], target_axis, normalized_bands,
    )
    if local_background_enable:
        interpolated = _subtract_local_background_2019(target_axis, interpolated, day_depth)
    return target_axis, interpolated
