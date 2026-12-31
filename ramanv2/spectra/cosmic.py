"""文件夹级宇宙射线去除的数值算法。"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ramanv2.spectra.filters import median_filter_1d


_EPS = 1e-9
_GUARD_REPAIR_WINDOW = 6
_GUARD_REPAIR_RATIO = 1.6
_GUARD_REPAIR_Z = 12.0


@dataclass(frozen=True)
class FolderCosmicOptions:
    """描述一次文件夹级去尖峰的固定参数。"""

    reference_smooth_window: int = 9
    local_window: int = 7
    z_threshold: float = 7.0
    guard_mad_factor: float = 3.0
    guard_ptp_fraction: float = 0.03
    plateau_z_threshold: float = 6.0
    plateau_run_max: int = 24
    plateau_inside_ratio: float = 1.5
    plateau_outside_ratio: float = 1.25
    run_gap: int = 1
    neighbor_points: int = 4
    max_iterations: int = 4
    min_spectra: int = 8
    small_folder_warning: int = 30


@dataclass(frozen=True)
class FolderCosmicReference:
    """保存文件夹中值谱、真实峰保护和跨谱归一化基准。"""

    median: np.ndarray
    smoothed: np.ndarray
    guard_mask: np.ndarray
    guard_threshold: float
    normalized_median: np.ndarray
    normalized_mad: np.ndarray


@dataclass(frozen=True)
class SpectrumCosmicStats:
    """记录单条谱的替换与诊断统计。"""

    removed_points: int = 0
    removed_runs: int = 0
    plateau_runs: int = 0
    guarded_points: int = 0
    guard_repaired_points: int = 0
    max_z: float = 0.0
    iterations: int = 0
    edge_skipped_runs: int = 0
    residual_ranges: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class FolderCosmicResult:
    """保存一个文件夹的清洗结果与状态。"""

    status: str
    cleaned: np.ndarray
    stats: tuple[SpectrumCosmicStats, ...]
    reference: FolderCosmicReference | None
    spectrum_count: int


def compute_robust_z(residual):
    """使用中位数/MAD 估计稳健 z 分数；无法估计尺度时返回 None。"""
    values = np.asarray(residual, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    center = float(np.median(values))
    centered_abs = np.abs(values - center)
    scale = 1.4826 * float(np.median(centered_abs))
    if scale <= 1e-8:
        scale = float(np.std(values))
    if scale <= 1e-8:
        nonzero = centered_abs[centered_abs > 1e-8]
        if nonzero.size:
            scale = 1.4826 * float(np.median(nonzero))
    if scale <= 1e-8:
        return None
    original = np.asarray(residual, dtype=np.float64)
    return (original - center) / scale


def collect_candidate_runs(candidate_mask, gap: int = 1, blocked_mask=None) -> list[tuple[int, int]]:
    """把候选点按允许间隔合并为连续段，返回闭区间列表。"""
    indices = np.flatnonzero(np.asarray(candidate_mask, dtype=bool))
    if indices.size == 0:
        return []
    separate = np.diff(indices) > int(gap) + 1
    if blocked_mask is not None:
        separate |= np.diff(np.cumsum(blocked_mask)[indices]) > 0
    cuts = np.flatnonzero(separate)
    if not cuts.size:
        return [(int(indices[0]), int(indices[-1]))]
    starts = [int(indices[0]), *indices[cuts + 1].tolist()]
    stops = [*indices[cuts].tolist(), int(indices[-1])]
    return list(zip(starts, stops))


def _per_row_median(intensities):
    """返回每条谱的稳健中值，零/负值用 1 兜底以支持归一化。"""
    medians = np.median(np.asarray(intensities, dtype=np.float64), axis=1)
    return np.where(medians > _EPS, medians, 1.0)


def build_folder_cosmic_reference(
    intensities,
    options: FolderCosmicOptions,
) -> FolderCosmicReference | None:
    """从文件夹内谱构建中值参考、真实峰 guard 和跨谱归一化基准。"""
    rows = np.asarray(intensities, dtype=np.float64)
    if rows.ndim != 2 or rows.size == 0:
        return None
    median = np.median(rows, axis=0)
    smoothed = median_filter_1d(median, options.reference_smooth_window, dtype=np.float64)
    elevation = median - smoothed
    mad = 1.4826 * float(np.median(np.abs(elevation - np.median(elevation))))
    span = float(np.ptp(median))
    threshold = max(options.guard_mad_factor * mad, options.guard_ptp_fraction * span)
    threshold = max(threshold, _EPS)
    guard_mask = elevation > threshold

    row_base = _per_row_median(rows)[:, None]
    normalized_rows = rows / row_base
    normalized_median = np.median(normalized_rows, axis=0)
    normalized_mad = 1.4826 * np.median(np.abs(normalized_rows - normalized_median), axis=0)
    normalized_mad = np.maximum(normalized_mad, 1e-4)
    return FolderCosmicReference(
        median=median,
        smoothed=smoothed,
        guard_mask=guard_mask,
        guard_threshold=float(threshold),
        normalized_median=normalized_median,
        normalized_mad=normalized_mad,
    )


def _run_neighbors(values, start: int, stop: int, width: int):
    return values[max(start - width, 0):start], values[stop + 1:stop + 1 + width]


def _compute_plateau_signal(values, reference, options):
    """返回跨谱相对强度、稳健 z 分数以及同时满足两项阈值的核心点。"""
    base = float(np.median(values))
    if base <= _EPS:
        return None
    normalized = values / base
    ratio = normalized / np.maximum(reference.normalized_median, _EPS)
    z = (normalized - reference.normalized_median) / reference.normalized_mad
    core = (z > options.plateau_z_threshold) & (ratio >= options.plateau_inside_ratio)
    return ratio, z, core


def _fill_run(values, start, stop, anchors, width, template=None, *, edge_enable=False) -> bool:
    """仅短段允许单侧补边，跨保护峰时用两侧干净邻点估计参考谱缩放系数。"""
    left, right = _run_neighbors(anchors, start, stop, width)
    left = left[np.isfinite(left)]
    right = right[np.isfinite(right)]
    if edge_enable and (start == 0 or stop == values.size - 1):
        side = left if left.size else right
        if not side.size:
            return False
        values[start:stop + 1] = np.median(side)
        return True
    if min(left.size, right.size) < (3 if template is not None else 1):
        return False
    band = slice(start, stop + 1)
    if template is None:
        fill = np.linspace(np.median(left), np.median(right), stop - start + 3)[1:-1]
    else:
        fill = np.median(np.concatenate((left, right))) * template[band]
        if np.any(fill <= 0) or not np.any(values[band] > _GUARD_REPAIR_RATIO * fill):
            return False
    values[band] = fill
    return True


def remove_spectrum_spikes(
    values,
    reference: FolderCosmicReference,
    options: FolderCosmicOptions,
) -> tuple[np.ndarray, SpectrumCosmicStats]:
    """逐谱检测局部中值离群点，并按连续段插值替换。"""
    cleaned = np.asarray(values, dtype=np.float64).copy()
    return cleaned, _remove_candidate_runs(cleaned, reference, options, plateau_enable=False)


def remove_spectrum_plateau_leaks(
    values,
    reference: FolderCosmicReference,
    options: FolderCosmicOptions,
) -> tuple[np.ndarray, SpectrumCosmicStats]:
    """按跨谱归一化中值补充清理平台型/多像素射线。"""
    cleaned = np.asarray(values, dtype=np.float64).copy()
    return cleaned, _remove_candidate_runs(cleaned, reference, options, plateau_enable=True)


def _remove_candidate_runs(
    cleaned: np.ndarray,
    reference: FolderCosmicReference,
    options: FolderCosmicOptions,
    *,
    plateau_enable: bool,
) -> SpectrumCosmicStats:
    """原位修复异常段。两种检测共用保护区、插值和停止条件。"""
    guard = reference.guard_mask
    profile = reference.normalized_median
    margin = options.plateau_run_max
    guarded_hit = np.zeros_like(guard)
    removed_points = removed_runs = edge_skipped = iterations = repaired = 0
    max_z = 0.0

    signal = _compute_plateau_signal(cleaned, reference, options) if plateau_enable else None
    for _ in range(int(options.max_iterations)):
        if plateau_enable:
            if signal is None:
                break
            ratio, z, core = signal
            # 跨谱高值作核心，沿两侧延伸至回落。先确定全宽，再判断是否跨越保护峰。
            if not core.any():
                break
            above = z > options.plateau_z_threshold
            candidates = (above & (ratio > 1.0)) | (ratio > options.plateau_outside_ratio)
            runs = collect_candidate_runs(candidates, gap=options.run_gap, blocked_mask=guard & ~candidates)
            anchors = np.where(candidates, np.nan, cleaned)
        else:
            local = median_filter_1d(cleaned, options.local_window, dtype=np.float64)
            z = compute_robust_z(cleaned - local)
            if z is None:
                break
            above = z > options.z_threshold
            candidates = above & ~guard
            runs = collect_candidate_runs(candidates, gap=options.run_gap, blocked_mask=guard)
            anchors = cleaned

        guarded_hit |= above & guard
        if not runs:
            break
        iterations += 1
        changed = False
        # 在本轮填补前固定缩放比例，避免相邻异常段互相影响。
        scales = np.divide(cleaned, profile, out=np.full_like(cleaned, np.nan), where=profile > _EPS)
        high = scales > options.plateau_outside_ratio * np.median(cleaned)
        guarded_high = guard & high
        scales[candidates] = np.nan
        clean_scales = np.where(high, np.nan, scales)
        for start, stop in runs:
            band = slice(start, stop + 1)
            width = stop - start + 1
            max_z = max(max_z, float(z[band].max()))
            if plateau_enable and (width > options.plateau_run_max or not core[band].any()):
                continue
            if plateau_enable and guard[band].any():
                # 禁止用直线削平真实峰，也不对缺少异常证据的保护点插值。
                if not np.any((ratio[band] > _GUARD_REPAIR_RATIO) & (z[band] > _GUARD_REPAIR_Z)):
                    continue
                filled = _fill_run(cleaned, start, stop, scales, _GUARD_REPAIR_WINDOW, profile)
                if filled:
                    repaired += width
            else:
                neighbors = np.concatenate(_run_neighbors(clean_scales, start, stop, options.neighbor_points))
                usable = neighbors[np.isfinite(neighbors)]
                # 只在邻点受污染时按参考谱还原。附近有异常高的保护峰时保留原插值，避免切断平台。
                if (
                    2 <= usable.size < neighbors.size
                    and start > 0 and stop < cleaned.size - 1
                    and not guarded_high[max(0, start - margin):stop + 1 + margin].any()
                    and np.all(profile[band] > _EPS)
                ):
                    cleaned[band] = np.median(usable) * profile[band]
                    filled = True
                else:
                    filled = _fill_run(
                        cleaned, start, stop, anchors, options.neighbor_points,
                        edge_enable=not plateau_enable or width <= 2 * options.neighbor_points,
                    )
            if not filled:
                edge_skipped += 1
                continue
            removed_points += width
            removed_runs += 1
            changed = True
        if not changed:
            break

        # 只在修复后更新平台信号，循环结束时可直接复用它统计残留。
        if plateau_enable:
            signal = _compute_plateau_signal(cleaned, reference, options)

    residual_ranges = ()
    if signal is not None:
        residual_ranges = tuple(collect_candidate_runs(signal[2], gap=options.run_gap))
    return SpectrumCosmicStats(
        removed_points=removed_points,
        removed_runs=removed_runs,
        plateau_runs=removed_runs if plateau_enable else 0,
        guarded_points=int(guarded_hit.sum()),
        guard_repaired_points=repaired,
        max_z=max_z,
        iterations=iterations,
        edge_skipped_runs=edge_skipped,
        residual_ranges=residual_ranges,
    )


def remove_folder_cosmic_rays(
    intensities,
    options: FolderCosmicOptions,
) -> FolderCosmicResult:
    """对同一文件夹的全部谱执行去尖峰，返回清洗结果与统计。"""
    values = np.asarray(intensities, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"文件夹光谱必须是二维数组，当前维度为 {values.ndim}")
    count = values.shape[0]
    reference = build_folder_cosmic_reference(values, options) if count >= options.min_spectra else None
    cleaned = values.copy()
    if reference is None:
        zero_stats = tuple(SpectrumCosmicStats() for _ in range(count))
        return FolderCosmicResult("skipped_small", cleaned, zero_stats, None, count)

    # 只复制一次整批输入。两轮检测依次修改同一行，参考谱始终来自原始数据。
    stats: list[SpectrumCosmicStats] = []
    for row in cleaned:
        spike_stats = _remove_candidate_runs(row, reference, options, plateau_enable=False)
        plateau_stats = _remove_candidate_runs(row, reference, options, plateau_enable=True)
        stats.append(replace(
            plateau_stats,
            removed_points=spike_stats.removed_points + plateau_stats.removed_points,
            removed_runs=spike_stats.removed_runs + plateau_stats.removed_runs,
            guarded_points=spike_stats.guarded_points + plateau_stats.guarded_points,
            max_z=max(spike_stats.max_z, plateau_stats.max_z),
            iterations=spike_stats.iterations + plateau_stats.iterations,
            edge_skipped_runs=spike_stats.edge_skipped_runs + plateau_stats.edge_skipped_runs,
        ))

    return FolderCosmicResult("applied", cleaned, tuple(stats), reference, count)
