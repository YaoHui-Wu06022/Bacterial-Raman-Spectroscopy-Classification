from dataclasses import replace

import numpy as np

from ramanv2.core.config import InputConfig
from ramanv2.core.input_spec import build_input_spec
from ramanv2.data.runtime import augmentation
from ramanv2.data.runtime.input import build_model_input, build_sg_kernels


def test_training_axis_shift_keeps_bad_band_sides_separate(monkeypatch):
    spec = build_input_spec(
        InputConfig(
            cut_min=0.0, cut_max=3.5, target_points=8, bad_bands=((1.5, 2.0),),
            norm_method="none", smooth_use=False,
        )
    )
    aug = augmentation.AugmentationSpec(0.0, 0.0, 1.0, 0.0, 0.0, 4)
    values = np.array([1.0, 2.0, 3.0, 100.0, 101.0, 102.0], dtype=np.float32)
    monkeypatch.setattr(np.random, "uniform", lambda low, high: 0.25)

    actual = build_model_input(values, spec, *build_sg_kernels(spec, "cpu"), "cpu", aug, True)

    np.testing.assert_array_equal(actual[0].numpy(), [1, 1.5, 2.5, 100, 100.5, 101.5])
    np.testing.assert_array_equal(values, [1, 2, 3, 100, 101, 102])


def test_smooth_gain_has_no_hard_step_on_a_flat_spectrum():
    values = np.ones(995, dtype=np.float32)
    np.random.seed(42)
    result = augmentation.augment_smooth_gain(values)

    assert result.dtype == np.float32
    assert np.ptp(result) > 0.1
    assert np.abs(np.diff(result)).max() < 0.01


def test_augmentation_executes_selected_operations_in_order(monkeypatch):
    seen = []
    for key in ("axis_shift", "smooth_gain", "strong_baseline", "gaussian_noise"):
        def record(values, *args, operation=key):
            seen.append(operation)
            return values

        monkeypatch.setattr(augmentation, f"augment_{key}", record)

    values = np.ones(6, dtype=np.float32)
    aug = augmentation.AugmentationSpec(1.0, 1.0, 1.0, 0.0, 1.0, 4)
    augmentation.augment_raw_spectrum(values, aug, step_cm=0.5, segment_bounds=((0, 6),))
    assert seen == ["axis_shift", "smooth_gain", "strong_baseline", "gaussian_noise"]

    seen.clear()
    monkeypatch.setattr(np.random, "choice", lambda n, size, replace: [3, 0, 2])
    augmentation.augment_raw_spectrum(
        values, replace(aug, max_pre_augs=3), step_cm=0.5, segment_bounds=((0, 6),),
    )
    assert seen == ["axis_shift", "strong_baseline", "gaussian_noise"]
