"""训练集均值光谱审图。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ramanv2.common.file_ops import create_temporary_path, publish_directory
from ramanv2.common.plotting import (
    FIGURE_DPI_LEAF,
    FIGURE_DPI_SUMMARY,
    FIGURE_SIZE_LEAF,
    PLOT_BACKGROUND,
    add_bad_band_spans,
    break_bad_bands,
    configure_matplotlib_fonts,
    save_figure,
)
from ramanv2.data.arc_data import iter_arc_dirs, read_arc_data
from ramanv2.data.hierarchy_spec import DEFAULT_HIERARCHY_LEVEL_NAMES, HierarchySpec
from ramanv2.core.config import InputConfig
from ramanv2.common.paths import resolve_path
from ramanv2.spectra.bad_bands import build_valid_mask, normalize_bad_bands
from ramanv2.spectra.normalize import normalize_spectrum


@dataclass(frozen=True)
class TrainPlotConfig:
    """训练集均值图使用的归一化和坏段配置。"""

    norm_method: str
    bad_bands: tuple[tuple[float, float], ...]


def build_train_plot_config(input_config: InputConfig) -> TrainPlotConfig:
    """从统一输入配置提取绘图所需的确定性参数。"""
    return TrainPlotConfig(input_config.norm_method, input_config.bad_bands)


def _read_train_group(folder: Path, filenames: list[str]) -> tuple[np.ndarray, np.ndarray] | None:
    """读取同一训练叶子目录，并验证其波数轴一致。"""
    reference_axis = None
    spectra = []
    for filename in filenames:
        wavenumbers, intensities = read_arc_data(folder / filename)
        if not wavenumbers.size or not intensities.size:
            continue
        if reference_axis is None:
            reference_axis = wavenumbers
        elif wavenumbers.shape != reference_axis.shape or not np.allclose(wavenumbers, reference_axis):
            raise ValueError(f"训练类别波数轴不一致：{folder / filename}")
        spectra.append(intensities)
    if reference_axis is None or not spectra:
        return None
    return reference_axis, np.vstack(spectra)


def _prepare_plot_data(
    wavenumbers: np.ndarray,
    spectra: np.ndarray,
    config: TrainPlotConfig,
) -> tuple[tuple[tuple[float, float], ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """计算均值、分位数，并用 NaN 断开 CCD 坏段。"""
    bad_bands = normalize_bad_bands(config.bad_bands)
    normalized = normalize_spectrum(spectra, config.norm_method)
    mean_values = np.mean(normalized, axis=0)
    q10_values = np.quantile(normalized, 0.10, axis=0)
    q90_values = np.quantile(normalized, 0.90, axis=0)
    valid_mask = build_valid_mask(wavenumbers, bad_bands)
    if valid_mask is not None:
        mean_values = np.where(valid_mask, mean_values, np.nan)
        q10_values = np.where(valid_mask, q10_values, np.nan)
        q90_values = np.where(valid_mask, q90_values, np.nan)
    axis, mean_values = break_bad_bands(wavenumbers, mean_values, bad_bands)
    _, q10_values = break_bad_bands(wavenumbers, q10_values, bad_bands)
    _, q90_values = break_bad_bands(wavenumbers, q90_values, bad_bands)
    return bad_bands, axis, mean_values, q10_values, q90_values


def _create_mean_plot_canvas(config: TrainPlotConfig) -> dict:
    """初始化可复用的单类均值图画布，避免几十张图重复构建布局与图例。"""
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch

    bad_bands = normalize_bad_bands(config.bad_bands)
    figure, plot_axis = plt.subplots(figsize=FIGURE_SIZE_LEAF)
    add_bad_band_spans(plot_axis, bad_bands, label="CCD-affected region")
    line = plot_axis.plot([], [], color="C0", label=f"Mean spectrum {config.norm_method}")[0]
    plot_axis.set(xlabel="Wavenumber (cm$^{-1}$)", ylabel="Normalized intensity")
    handles = [Patch(facecolor="C0", alpha=0.3, label="q10-q90 range")]
    handles.extend(plot_axis.get_legend_handles_labels()[0])
    plot_axis.legend(handles=handles)
    return {
        "figure": figure,
        "axis": plot_axis,
        "line": line,
        "fill": None,
        "laid_out": False,
    }


def _render_mean_plot_canvas(
    canvas: dict,
    output_path: Path,
    wavenumbers: np.ndarray,
    spectra: np.ndarray,
    title: str,
    config: TrainPlotConfig,
) -> None:
    """在复用画布上更新均值曲线与 q10-q90 填充并保存 PNG。"""
    _bad_bands, axis, mean_values, q10_values, q90_values = _prepare_plot_data(
        wavenumbers, spectra, config
    )
    plot_axis = canvas["axis"]
    if canvas["fill"] is not None:
        canvas["fill"].remove()
    canvas["line"].set_data(axis, mean_values)
    # relim 只重算曲线范围，之后添加阴影才能把分位区间纳入数据范围。
    plot_axis.relim()
    canvas["fill"] = plot_axis.fill_between(axis, q10_values, q90_values, color="C0", alpha=0.3)
    plot_axis.set_title(title)
    plot_axis.set_xlim(float(wavenumbers.min()), float(wavenumbers.max()))
    plot_axis.autoscale_view(scalex=False, scaley=True)
    if not canvas["laid_out"]:
        canvas["figure"].tight_layout()
        canvas["laid_out"] = True
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas["figure"].savefig(output_path, dpi=FIGURE_DPI_LEAF, facecolor=PLOT_BACKGROUND)


def _save_mean_plot(
    output_path: Path,
    wavenumbers: np.ndarray,
    spectra: np.ndarray,
    title: str,
    config: TrainPlotConfig,
) -> None:
    """保存一个类别的均值及 q10-q90 区间图。"""
    from matplotlib import pyplot as plt

    canvas = _create_mean_plot_canvas(config)
    try:
        _render_mean_plot_canvas(canvas, output_path, wavenumbers, spectra, title, config)
    finally:
        plt.close(canvas["figure"])


def _safe_name(parts: tuple[str, ...]) -> str:
    """将层级路径转换为可作为图像文件名的稳定名称。"""
    return "__".join(part.replace("/", "_").replace("\\", "_") for part in parts)


def _append_group(groups: dict, key: tuple[str, ...], wavenumbers, spectra) -> None:
    """向一个类别或上层分组累积同轴训练光谱。"""
    item = groups.setdefault(key, {"wn": wavenumbers, "spectra": []})
    if item["wn"].shape != wavenumbers.shape or not np.allclose(item["wn"], wavenumbers):
        raise ValueError(f"均值图波数轴不一致：{'/'.join(key)}")
    item["spectra"].append(spectra)


def _save_summary_plot(
    groups: dict,
    output_path: Path,
    config: TrainPlotConfig,
    *,
    title: str | None = None,
) -> None:
    """将同级类别均值错位绘制为一张总览图。"""
    from matplotlib import pyplot as plt

    if not groups:
        return
    rows = []
    for key, item in sorted(groups.items()):
        bad_bands, axis, mean_values, _, _ = _prepare_plot_data(
            item["wn"], np.vstack(item["spectra"]), config
        )
        rows.append((key[-1], axis, mean_values, bad_bands))
    finite_values = np.concatenate([values[np.isfinite(values)] for _, _, values, _ in rows])
    value_span = float(np.percentile(finite_values, 95) - np.percentile(finite_values, 5))
    offset_step = max(value_span * 1.05, 1e-6)
    figure, plot_axis = plt.subplots(figsize=(12, max(4.0, 0.62 * len(rows) + 1.4)))
    add_bad_band_spans(plot_axis, rows[0][3])
    for index, (label, axis, values, _bad_bands) in enumerate(rows):
        offset = (len(rows) - index - 1) * offset_step
        plot_axis.plot(axis, values + offset, linewidth=1.0)
        plot_axis.text(-0.01, offset, label, transform=plot_axis.get_yaxis_transform(), ha="right", va="center", fontsize=8)
    plot_axis.set_xlim(float(rows[0][1].min()), float(rows[0][1].max()))
    plot_axis.margins(y=0.01)
    plot_axis.tick_params(axis="y", which="both", labelleft=False, left=False)
    plot_axis.set_xlabel("Wavenumber (cm$^{-1}$)")
    if title:
        plot_axis.set_title(title)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(figure, output_path, dpi=FIGURE_DPI_SUMMARY)


def _resolve_display_names(hierarchy: HierarchySpec | None) -> tuple[str, str]:
    """解析总览图标题使用的上层和末层显示名。"""
    if hierarchy is None or not hierarchy.levels:
        return DEFAULT_HIERARCHY_LEVEL_NAMES
    if len(hierarchy.levels) == 1:
        return DEFAULT_HIERARCHY_LEVEL_NAMES[0], hierarchy.levels[0].display_name
    return hierarchy.levels[0].display_name, hierarchy.levels[-1].display_name


def _load_train_groups(train_dir: Path) -> list[tuple[tuple[str, ...], np.ndarray, np.ndarray]]:
    """按目录顺序读取训练光谱，避免大量小文件并发读取的开销。"""
    groups = []
    for folder, filenames in iter_arc_dirs(train_dir):
        payload = _read_train_group(folder, filenames)
        if payload is not None:
            wavenumbers, spectra = payload
            groups.append((folder.relative_to(train_dir).parts, wavenumbers, spectra))
    return groups


def render_train_plots(
    groups: Sequence[tuple[tuple[str, ...], np.ndarray, np.ndarray]],
    figure_dir: Path,
    input_config: InputConfig,
    *,
    hierarchy: HierarchySpec | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> tuple[int, int, int]:
    """在调用方指定的目录绘制类别及总览图，发布由调用方负责。"""
    from matplotlib import pyplot as plt

    if not groups:
        raise ValueError("训练目录没有可绘制的光谱")
    configure_matplotlib_fonts()
    config = build_train_plot_config(input_config)
    parent_display, class_display = _resolve_display_names(hierarchy)
    parent_groups: dict[tuple[str, ...], dict] = {}
    class_groups: dict[tuple[str, ...], dict] = {}
    leaf_count = 0
    canvas = _create_mean_plot_canvas(config)
    try:
        for parts, wavenumbers, spectra in groups:
            if len(parts) > 2:
                raise ValueError(f"训练目录层级超过两层，无法绘制审图：{'/'.join(parts)}")
            relative_dir = Path(*parts)
            _render_mean_plot_canvas(
                canvas,
                figure_dir / relative_dir.parent / f"{relative_dir.name}.png",
                wavenumbers,
                spectra,
                " - ".join(parts),
                config,
            )
            leaf_count += 1
            _append_group(class_groups, parts, wavenumbers, spectra)
            if len(parts) == 2:
                _append_group(parent_groups, (parts[0],), wavenumbers, spectra)
            if progress_callback is not None:
                progress_callback("生成训练审图", leaf_count, len(groups))
        summary_root = figure_dir / "_summary"
        if parent_groups:
            parent_dir = summary_root / "parent"
            for parts, item in sorted(parent_groups.items()):
                _render_mean_plot_canvas(
                    canvas,
                    parent_dir / f"{_safe_name(parts)}.png",
                    item["wn"],
                    np.vstack(item["spectra"]),
                    parts[0],
                    config,
                )
    finally:
        plt.close(canvas["figure"])

    summary_root = figure_dir / "_summary"
    summary_count = 0
    if parent_groups:
        _save_summary_plot(
            parent_groups,
            summary_root / "parent_summary.png",
            config,
            title=f"Mean Spectra - {parent_display}",
        )
        summary_count += 1
    _save_summary_plot(
        class_groups,
        summary_root / "class_summary.png",
        config,
        title=f"Mean Spectra - {class_display}",
    )
    summary_count += 1
    return leaf_count, len(parent_groups), summary_count


def plot_train(
    profile,
    base_dir: Path | str,
    input_config: InputConfig = InputConfig(),
    *,
    hierarchy: HierarchySpec | None = None,
    preloaded_groups: Sequence[tuple[tuple[str, ...], np.ndarray, np.ndarray]] | None = None,
) -> Path:
    """从已构建的 train 目录或内存分组生成并发布完整训练集审图。"""
    base_path = Path(base_dir).resolve()
    figure_dir = resolve_path(profile.root_train_fig, base_path)
    if preloaded_groups is None:
        train_dir = resolve_path(profile.root_train_clean, base_path)
        if not train_dir.is_dir():
            raise FileNotFoundError(f"缺少训练目录：{train_dir}")
        groups = _load_train_groups(train_dir)
    else:
        groups = list(preloaded_groups)
    temp_dir = create_temporary_path(figure_dir)
    temp_dir.mkdir(parents=True, exist_ok=False)
    try:
        leaf_count, parent_count, summary_count = render_train_plots(
            groups, temp_dir, input_config, hierarchy=hierarchy,
        )
        publish_directory(temp_dir, figure_dir)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    print(f"训练审图已生成：{figure_dir}")
    print(f"类别均值图：{leaf_count}，上层均值图：{parent_count}，总览图：{summary_count}")
    return figure_dir
