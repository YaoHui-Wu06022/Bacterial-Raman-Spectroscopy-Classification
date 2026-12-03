"""坏波段配置与有效点掩码。"""

from __future__ import annotations

import numpy as np


def normalize_bad_bands(bad_bands) -> tuple[tuple[float, float], ...]:
    """过滤非法配置，并将每段坏波数区间规范为升序浮点元组。"""
    if not bad_bands:
        return ()
    normalized = []
    for band in bad_bands:
        if not isinstance(band, (tuple, list)) or len(band) != 2:
            continue
        lower, upper = band
        if lower is None or upper is None:
            continue
        lower, upper = float(lower), float(upper)
        normalized.append((min(lower, upper), max(lower, upper)))
    return tuple(normalized)


def build_valid_mask(wavenumbers, bad_bands):
    """构造排除坏波段的布尔掩码；未配置时返回 ``None``。"""
    normalized = normalize_bad_bands(bad_bands)
    if not normalized:
        return None
    mask = np.ones_like(wavenumbers, dtype=bool)
    for lower, upper in normalized:
        mask &= ~((wavenumbers >= lower) & (wavenumbers <= upper))
    return mask


def contiguous_valid_slices(mask) -> tuple[slice, ...]:
    """返回掩码内连续有效的波段，保留原始采样索引。"""
    edges = np.flatnonzero(np.diff(np.asarray(mask, dtype=bool), prepend=False, append=False))
    return tuple(slice(int(start), int(stop)) for start, stop in zip(edges[::2], edges[1::2]))


