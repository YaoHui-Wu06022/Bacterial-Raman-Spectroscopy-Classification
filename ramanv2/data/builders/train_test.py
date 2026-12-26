"""常规数据集的 train/test 离线构建。"
构建总在同级临时目录完成；成功校验后才发布为正式产物，并保留原产物备份。"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
import os
import shutil
from pathlib import Path

import numpy as np

from ramanv2.common.paths import resolve_path
from ramanv2.core.config import InputConfig
from ramanv2.data.hierarchy_spec import HierarchySpec
from ramanv2.data.plots.train import render_train_plots
from ramanv2.spectra.axis import build_wn_ref
from ramanv2.spectra.preprocess import preprocess_single_spectrum

from ramanv2.core.config import DataBuildConfig, resolve_build_config
from ramanv2.core.input_spec import build_preprocess_kwargs
from ramanv2.data.arc_data import iter_arc_dirs, read_arc_data, write_arc_data
from ramanv2.common.file_ops import create_temporary_path, publish_directories, publish_directory



MAX_BUILD_WORKERS = 8

ProgressCallback = Callable[[str, int, int], None]


def _report_build_progress(
    progress_callback: ProgressCallback | None,
    stage: str,
    done: int,
    total: int,
) -> None:
    """在调用方提供回调时上报阶段名与完成条目数。"""
    if progress_callback is not None:
        progress_callback(stage, done, total)


def _iter_init_groups(input_dir: Path | str):
    """按叶子目录分组迭代目录形式的 init 数据。"""
    input_path = Path(input_dir).resolve()
    if not input_path.is_dir():
        raise FileNotFoundError(f"Missing init directory: {input_path}")
    for leaf_dir, filenames in iter_arc_dirs(input_path):
        samples = [
            (filename, *read_arc_data(leaf_dir / filename))
            for filename in filenames
        ]
        yield leaf_dir.relative_to(input_path), leaf_dir.name, samples


def _physical_clean_group(
    profile,
    input_config: InputConfig,
    build_config: DataBuildConfig,
    samples,
    reference_wavenumbers: np.ndarray | None = None,
):
    """将一个原始叶子目录的光谱清洗到统一轴。"""
    reference_axis = (
        build_wn_ref(
            input_config.cut_min,
            input_config.cut_max,
            input_config.target_points,
        )
        if reference_wavenumbers is None
        else _validate_reference_wavenumbers(reference_wavenumbers, input_config)
    )
    options = build_preprocess_kwargs(
        input_config,
        build_config,
        reference_axis,
    )
    cleaned = []
    for filename, wavenumbers, intensities in samples:
        if not wavenumbers.size or not intensities.size:
            continue
        try:
            output_axis, output_spectrum = preprocess_single_spectrum(
                wavenumbers,
                intensities,
                **options,
            )
        except ValueError as error:
            raise ValueError(f"预处理文件失败：{filename}：{error}") from error
        if output_axis is not None:
            cleaned.append((filename, output_axis, output_spectrum))
    return cleaned


def _resolve_build_worker_count() -> int:
    """限制离线构建进程数，避免占满训练环境的全部 CPU。"""
    return min(MAX_BUILD_WORKERS, max(1, os.cpu_count() or 1))


def _iter_physical_clean_groups(
    profile,
    input_config: InputConfig,
    build_config: DataBuildConfig,
    groups,
    reference_wavenumbers: np.ndarray | None,
):
    """按输入顺序并行清洗叶子目录，限制在途任务以控制内存。"""
    worker_count = _resolve_build_worker_count()
    if worker_count == 1:
        for relative_dir, leaf_name, raw_samples in groups:
            yield relative_dir, leaf_name, _physical_clean_group(
                profile,
                input_config,
                build_config,
                raw_samples,
                reference_wavenumbers,
            )
        return

    pending = deque()
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        for relative_dir, leaf_name, raw_samples in groups:
            future = executor.submit(
                _physical_clean_group,
                profile,
                input_config,
                build_config,
                raw_samples,
                reference_wavenumbers,
            )
            pending.append((relative_dir, leaf_name, future))
            if len(pending) >= worker_count * 2:
                ready_relative_dir, ready_leaf_name, ready_future = pending.popleft()
                yield ready_relative_dir, ready_leaf_name, ready_future.result()
        while pending:
            ready_relative_dir, ready_leaf_name, ready_future = pending.popleft()
            yield ready_relative_dir, ready_leaf_name, ready_future.result()


def _validate_reference_wavenumbers(
    reference_wavenumbers: np.ndarray,
    input_config: InputConfig,
) -> np.ndarray:
    """校验调用方提供的外部统一波数轴，避免改变常规构建默认值。"""
    axis = np.asarray(reference_wavenumbers, dtype=np.float64)
    if axis.ndim != 1 or axis.size != input_config.target_points:
        raise ValueError("外部参考波数轴长度与 InputConfig.target_points 不一致")
    if not np.isfinite(axis).all() or not np.all(np.diff(axis) > 0):
        raise ValueError("外部参考波数轴必须是有限严格递增的一维数组")
    return axis


def _ensure_name_prefix(prefix: str, filename: str) -> str:
    """为合并来源补齐目录名前缀，避免同名光谱覆盖。"""
    marker = f"{prefix}_"
    return filename if filename.startswith(marker) else f"{marker}{filename}"


def _prefix_spectra(prefix: str, samples):
    """为训练和测试的合并光谱保留来源文件夹标识。"""
    return [
        (_ensure_name_prefix(prefix, filename), wavenumbers, intensity)
        for filename, wavenumbers, intensity in samples
    ]


def _write_group(output_root: Path, relative_dir: Path, samples):
    """将完成清洗的同一类别光谱写入临时构建目录。"""
    target_dir = output_root / relative_dir
    for filename, wavenumbers, intensities in samples:
        write_arc_data(
            target_dir / filename,
            wavenumbers,
            np.asarray(intensities, dtype=np.float32),
            fmt="%.3f",
        )


def build_train(
    profile,
    base_dir: Path | str,
    config: DataBuildConfig | None = None,
    input_config: InputConfig = InputConfig(),
    reference_wavenumbers: np.ndarray | None = None,
    *,
    hierarchy: HierarchySpec,
    plot_enable: bool = True,
    progress_callback: ProgressCallback | None = None,
):
    """从 init 构建训练集，默认将 train 和 fig_train 一并发布。"""
    config = resolve_build_config(config)
    base_dir = Path(base_dir)
    input_path = resolve_path(profile.root_init, base_dir)
    if not input_path.is_dir():
        raise FileNotFoundError(f"Missing init folder: {input_path}")
    output_path = resolve_path(profile.root_train_clean, base_dir)
    temp_output = create_temporary_path(output_path)
    if temp_output.exists():
        raise FileExistsError("随机生成的临时构建路径已存在，请重试")
    temp_output.mkdir(parents=True)
    staged_dirs = {output_path: temp_output}
    merged = {}
    try:
        worker_count = _resolve_build_worker_count()
        print(f"- Preprocess workers: {worker_count}")
        total_spectra = sum(len(filenames) for _, filenames in iter_arc_dirs(input_path))
        processed_spectra = 0
        _report_build_progress(progress_callback, "预处理光谱", 0, total_spectra)
        for relative_dir, leaf_name, physical_samples in _iter_physical_clean_groups(
            profile,
            input_config,
            config,
            _iter_init_groups(input_path),
            reference_wavenumbers,
        ):
            target_relative = hierarchy.init_class_relative(relative_dir, leaf_name)
            renamed_samples = _prefix_spectra(leaf_name, physical_samples)
            merged.setdefault(target_relative.as_posix(), []).extend(renamed_samples)
            processed_spectra += len(physical_samples)
            _report_build_progress(progress_callback, "预处理光谱", processed_spectra, total_spectra)

        built_groups = 0
        plot_groups: list[tuple[tuple[str, ...], np.ndarray, np.ndarray]] = []
        merged_items = sorted(merged.items())
        for write_index, (relative_text, samples) in enumerate(merged_items, 1):
            if len(samples) < config.min_samples_per_class:
                _report_build_progress(progress_callback, "写出训练集", write_index, len(merged_items))
                continue
            _write_group(temp_output, Path(relative_text), samples)
            if plot_enable:
                parts = tuple(Path(relative_text).parts)
                wavenumbers = np.asarray(samples[0][1], dtype=np.float64)
                spectra = np.vstack([np.asarray(intensities, dtype=np.float64) for _, _, intensities in samples])
                plot_groups.append((parts, wavenumbers, spectra))
            built_groups += 1
            _report_build_progress(progress_callback, "写出训练集", write_index, len(merged_items))

        if built_groups == 0:
            raise RuntimeError("训练集构建未生成任何类别，拒绝发布空产物")
        if plot_enable:
            figure_path = resolve_path(profile.root_train_fig, base_dir)
            temp_figure = create_temporary_path(figure_path)
            temp_figure.mkdir(parents=True, exist_ok=False)
            staged_dirs[figure_path] = temp_figure
            render_train_plots(
                plot_groups,
                temp_figure,
                input_config,
                hierarchy=hierarchy,
                progress_callback=progress_callback,
            )
        with publish_directories(staged_dirs):
            pass
    finally:
        for staged_dir in staged_dirs.values():
            shutil.rmtree(staged_dir, ignore_errors=True)

    print("\nTraining dataset preprocessing finished:")
    print(f"- Final train spectra: {output_path}")
    print(f"- Groups built: {built_groups}")
    if plot_enable:
        print(f"训练审图已生成：{figure_path}")


def build_test(
    profile,
    base_dir: Path | str,
    config: DataBuildConfig | None = None,
    input_config: InputConfig = InputConfig(),
    reference_wavenumbers: np.ndarray | None = None,
    test_root: Path | str | None = None,
    *,
    hierarchy: HierarchySpec,
    progress_callback: ProgressCallback | None = None,
):
    """从 profile 专属的 ``<base_dir>/init_test`` 构建独立 test。

    输出布局为 ``test/<最后一个层级的类别>/<来源文件夹>_<原文件名>``；
    例如 PB 的 ``test/AB/AB20231221_01_cell...arc_data``。
    """
    config = resolve_build_config(config)
    base_dir = Path(base_dir)
    input_path = (
        Path(test_root).resolve()
        if test_root is not None
        else (base_dir / profile.root_init_test).resolve()
    )
    output_path = resolve_path(profile.root_test, base_dir)
    if not input_path.is_dir():
        raise FileNotFoundError(f"Missing init_test folder: {input_path}")
    temp_output = create_temporary_path(output_path)
    temp_output.mkdir(parents=True)
    groups_built = 0
    spectra_built = 0
    target_level = hierarchy.level_names[-1]
    total_spectra = sum(len(filenames) for _, filenames in iter_arc_dirs(input_path))
    processed_spectra = 0
    _report_build_progress(progress_callback, "预处理光谱", 0, total_spectra)
    try:
        for relative_dir, leaf_name, raw_samples in _iter_init_groups(input_path):
            cleaned = _physical_clean_group(
                profile,
                input_config,
                config,
                raw_samples,
                reference_wavenumbers,
            )
            processed_spectra += len(raw_samples)
            _report_build_progress(progress_callback, "预处理光谱", processed_spectra, total_spectra)
            if not cleaned:
                continue
            class_name = hierarchy.resolve_values(leaf_name)[target_level]
            renamed = _prefix_spectra(leaf_name, cleaned)
            _write_group(temp_output, Path(class_name), renamed)
            groups_built += 1
            spectra_built += len(renamed)
        if groups_built == 0:
            raise RuntimeError("测试集构建未生成任何分组，拒绝发布空产物")
        publish_directory(temp_output, output_path)
    except Exception:
        shutil.rmtree(temp_output, ignore_errors=True)
        raise

    print("\nTest dataset preprocessing finished:")
    print(f"- Final test spectra: {output_path}")
    print(f"- Groups built: {groups_built}")
    print(f"- Spectra built: {spectra_built}")
