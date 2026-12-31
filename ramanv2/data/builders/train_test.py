"""常规数据集的 train/test 离线构建。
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
from ramanv2.data.builders.freshness import record_build_source, source_fingerprint, validate_source_split
from ramanv2.data.hierarchy_spec import HierarchySpec
from ramanv2.data.plots.train import render_train_plots
from ramanv2.data.preprocessing import preprocess_source_spectrum

from ramanv2.core.config import DataBuildConfig, InputConfig, resolve_build_config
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


def _physical_clean_group(folder: Path, filenames: list[str], options: dict):
    """在读取光谱的进程内完成清洗，避免跨进程传输整夹原始数组。"""
    cleaned = []
    prefix = f"{folder.name}_"
    for filename in filenames:
        path = folder / filename
        wavenumbers, intensities = read_arc_data(path)
        if not wavenumbers.size or not intensities.size:
            continue
        try:
            axis, spectrum = preprocess_source_spectrum(path, wavenumbers, intensities, options)
        except ValueError as error:
            raise ValueError(f"预处理文件失败：{filename}：{error}") from error
        if axis is not None:
            name = filename if filename.startswith(prefix) else prefix + filename
            cleaned.append((name, axis, spectrum))
    return cleaned


def _resolve_build_worker_count() -> int:
    """限制离线构建进程数，避免占满训练环境的全部 CPU。"""
    return min(MAX_BUILD_WORKERS, max(1, os.cpu_count() or 1))


def _iter_physical_clean_groups(folders, options: dict, worker_count: int):
    """最多预取两轮任务，按目录顺序取回结果，保持合并和写出顺序。"""
    if worker_count == 1:
        for folder, names in folders:
            yield _physical_clean_group(folder, names, options)
        return

    pending = deque()
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        for folder, names in folders:
            pending.append(executor.submit(_physical_clean_group, folder, names, options))
            if len(pending) >= worker_count * 2:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _iter_clean_groups(input_path, input_config, config, reference_wavenumbers, progress_callback, worker_count=1, *, other_dir):
    """训练和独测共用文件清单与参考轴，进度按原始文件数统计，包含清洗后被跳过的谱。"""
    folders = list(iter_arc_dirs(input_path))
    if other_dir.is_dir():
        validate_source_split({path.name for path, _ in folders}, {path.name for path, _ in iter_arc_dirs(other_dir)})
    total = sum(len(names) for _, names in folders)
    _report_build_progress(progress_callback, "预处理光谱", 0, total)
    if not folders:
        return
    if reference_wavenumbers is not None:
        reference_wavenumbers = _validate_reference_wavenumbers(reference_wavenumbers, input_config)
    options = build_preprocess_kwargs(input_config, config, reference_wavenumbers)
    groups = _iter_physical_clean_groups(folders, options, worker_count)
    done = 0
    for (folder, names), samples in zip(folders, groups, strict=True):
        done += len(names)
        _report_build_progress(progress_callback, "预处理光谱", done, total)
        yield folder, samples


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
    fingerprint = source_fingerprint(input_path)
    temp_output = create_temporary_path(output_path)
    if temp_output.exists():
        raise FileExistsError("随机生成的临时构建路径已存在，请重试")
    temp_output.mkdir(parents=True)
    staged_dirs = {output_path: temp_output}
    merged = {}
    try:
        workers = _resolve_build_worker_count()
        print(f"- Preprocess workers: {workers}")
        for folder, samples in _iter_clean_groups(
            input_path, input_config, config, reference_wavenumbers, progress_callback, workers,
            other_dir=resolve_path(profile.root_init_test, base_dir),
        ):
            target = hierarchy.init_class_relative(folder.relative_to(input_path), folder.name)
            merged.setdefault(target.as_posix(), []).extend(samples)

        built_groups = 0
        plot_groups: list[tuple[tuple[str, ...], np.ndarray, np.ndarray]] = []
        merged_items = sorted(merged.items())
        for write_index, (relative_text, samples) in enumerate(merged_items, 1):
            if len(samples) >= config.min_samples_per_class:
                relative = Path(relative_text)
                _write_group(temp_output, relative, samples)
                if plot_enable:
                    wavenumbers = np.asarray(samples[0][1], dtype=np.float64)
                    spectra = np.stack([row for _, _, row in samples], dtype=np.float64)
                    plot_groups.append((relative.parts, wavenumbers, spectra))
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
        record_build_source(temp_output, input_path, fingerprint)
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
    fingerprint = source_fingerprint(input_path)
    temp_output = create_temporary_path(output_path)
    temp_output.mkdir(parents=True)
    groups_built = 0
    spectra_built = 0
    target_level = hierarchy.level_names[-1]
    try:
        for folder, samples in _iter_clean_groups(
            input_path, input_config, config, reference_wavenumbers, progress_callback,
            other_dir=resolve_path(profile.root_init, base_dir),
        ):
            if not samples:
                continue
            class_name = hierarchy.resolve_values(folder.name)[target_level]
            _write_group(temp_output, Path(class_name), samples)
            groups_built += 1
            spectra_built += len(samples)
        if groups_built == 0:
            raise RuntimeError("测试集构建未生成任何分组，拒绝发布空产物")
        record_build_source(temp_output, input_path, fingerprint)
        publish_directory(temp_output, output_path)
    except Exception:
        shutil.rmtree(temp_output, ignore_errors=True)
        raise

    print("\nTest dataset preprocessing finished:")
    print(f"- Final test spectra: {output_path}")
    print(f"- Groups built: {groups_built}")
    print(f"- Spectra built: {spectra_built}")
