"""按来源选择单谱校正，光谱算法本身不依赖数据目录结构。"""

from pathlib import Path

import numpy as np

from ramanv2.data.naming import parse_source_date
from ramanv2.spectra.background_2019 import correct_background_2019
from ramanv2.spectra.preprocess import preprocess_single_spectrum


# 已含 710 cm⁻¹ 半量补偿。零增益日期仍使用固定左端模板。
_GAIN_710 = {
    "20191204": 0.023232161804397897,
    "20191205": 0.003213108273710459,
    "20191206": 0.0,
    "20191207": 0.053597902128839414,
    "20191211": 0.0,
    "20191213": 0.026021334242613024,
}


def preprocess_source_spectrum(
    path: Path | str, wavenumbers: np.ndarray, intensities: np.ndarray, options: dict,
):
    """对原始谱插值后按采集日校正，已建集的模型输入不再经过此入口。"""
    axis, values = preprocess_single_spectrum(wavenumbers, intensities, **options)
    date = parse_source_date(path)
    if axis is not None and date.startswith("2019"):
        values = correct_background_2019(axis, values, _GAIN_710.get(date))
    return axis, values
