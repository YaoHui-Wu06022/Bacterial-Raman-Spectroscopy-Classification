from types import SimpleNamespace

import numpy as np
import torch

from ramanv2.core.config import InputConfig
from ramanv2.core.input_spec import build_input_spec
from ramanv2.data.runtime import augmentation
from ramanv2.data.runtime.dataset import RamanDataset
from ramanv2.data.runtime.input import InputPreprocessor


def test_model_input_preserves_constant_segments_at_edges():
    for bad_bands in ((), ((900.0, 940.0),)):
        spec = build_input_spec(InputConfig(
            target_points=64, bad_bands=bad_bands, norm_method="none",
            smooth_use=True, d1_use=True,
        ))
        values = torch.stack((torch.full((spec.point_count,), 10.0), torch.full((spec.point_count,), 20.0)))
        if bad_bands:
            values[:, spec.segment_bounds[1][0]:] += 15.0
        channels = InputPreprocessor(spec, "cpu").preprocess_batch(values)
        torch.testing.assert_close(channels[:, 1].cpu(), values)
        torch.testing.assert_close(channels[:, 2].cpu(), torch.zeros_like(values), atol=1e-6, rtol=0)


def test_d1_uses_single_pass_sg_derivative():
    spec = build_input_spec(InputConfig(
        cut_min=0.0, cut_max=63.0, target_points=64, bad_bands=(),
        norm_method="none", smooth_use=True, d1_use=True, win_smooth=11, win1=11,
    ))
    axis = torch.arange(64, dtype=torch.float32)
    # 尖锐高斯峰在单次求导和二次平滑求导下差异明显，可验证 d1 未叠加 smooth。
    signal = torch.exp(-0.5 * ((axis - 32.0) / 2.5) ** 2)
    channels = InputPreprocessor(spec, "cpu").preprocess_batch(signal.unsqueeze(0))
    from scipy.signal import savgol_filter

    expected_d1 = torch.tensor(
        savgol_filter(signal.numpy(), 11, 3, deriv=1, delta=spec.step_cm),
        dtype=torch.float32,
    )
    # 避开两端边界（mode="replicate" 与 scipy mode="interp" 仅边界定义不同）。
    torch.testing.assert_close(channels[0, 2, 5:-5], expected_d1[5:-5], atol=1e-5, rtol=1e-5)


def test_training_axis_shift_keeps_bad_band_sides_separate(monkeypatch):
    spec = build_input_spec(
        InputConfig(
            cut_min=0.0, cut_max=3.5, target_points=8, bad_bands=((1.5, 2.0),),
            norm_method="none", smooth_use=False, d1_use=False,
        )
    )
    aug = augmentation.AugmentationSpec(0.0, 0.0, 1.0, 0.0, 0.0, 4)
    values = np.array([1.0, 2.0, 3.0, 100.0, 101.0, 102.0], dtype=np.float32)
    values.setflags(write=False)
    dataset_index = SimpleNamespace(
        get_raw_intensity=lambda _: values, level_labels=[[0]], samples=["sample.arc_data"],
    )
    monkeypatch.setattr(np.random, "uniform", lambda low, high: 0.25)

    actual, _, _ = RamanDataset(dataset_index, spec, aug)[0]

    np.testing.assert_array_equal(actual.numpy(), [1, 1.5, 2.5, 100, 100.5, 101.5])
    np.testing.assert_array_equal(values, [1, 2, 3, 100, 101, 102])
