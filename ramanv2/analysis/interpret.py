"""模型归因与 embedding 分析的任务编排。"""

from __future__ import annotations

from contextlib import contextmanager
import shutil
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from ramanv2.analysis.attribution_report import save_task_reports
from ramanv2.analysis.embedding import write_train_val_umap
from ramanv2.analysis.integrated_gradients import (
    IntegratedGradientsResult,
    collect_task_inputs,
    compute_integrated_gradients,
    select_balanced_task_sample_indices,
)
from ramanv2.analysis.layer_attribution import (
    compute_layer_attribution,
    merge_layer_attribution_scores,
)
from ramanv2.common.file_ops import create_temporary_path, publish_directory, publish_file, remove_path
from ramanv2.common.device import configure_cuda_backend, resolve_device
from ramanv2.core.config import AnalysisConfig
from ramanv2.experiments.run_context import (
    ANALYSIS_LOG_FILE_NAME,
    ANALYSIS_RESULT_DIR_NAME,
    UMAP_FIGURE_NAME,
)
from ramanv2.experiments.data_context import (
    ExperimentDataContext,
    load_experiment_data_context,
    resolve_run_entry,
)
from ramanv2.inference.predictor import load_predictor
from ramanv2.spectra.axis import expected_wavenumbers


@dataclass(frozen=True)
class AnalysisTask:
    """一个模型槽位的分析范围。"""

    level_name: str
    class_ids: tuple[int, ...]
    class_names: tuple[str, ...]
    slot_dir: str
    train_indices: np.ndarray
    validation_indices: np.ndarray


def interpret_slot(
    source_dir: Path | str,
    device: str | None = None,
    attribution_batch_count: int | None = None,
    umap_enable: bool = True,
    train_dir: Path | str | None = None,
    *,
    ig_amp_enable: bool | None = None,
    ig_steps: int | None = None,
    separate_class_plots_enable: bool | None = None,
) -> Path:
    """分析实验根目录的模型，结果写入 analysis_result。

    ``train_dir`` 用于未注册数据集（如 BID）：数据索引与切分需显式指向训练根，
    缺省时按注册表解析。
    ``ig_amp_enable``、``ig_steps`` 与 ``separate_class_plots_enable`` 仅覆盖本次分析，
    省略时读取实验快照。
    """
    started_at = time.perf_counter()
    context = load_experiment_data_context(
        source_dir,
        train_dir=train_dir,
        load_intensity_enable=umap_enable,
        preload_train_archive_enable=True,
    )
    timings: dict[str, float] = {"data_context": time.perf_counter() - started_at}
    analysis_config = replace(
        context.config.analysis,
        attribution_batch_count=(
            context.config.analysis.attribution_batch_count
            if attribution_batch_count is None
            else int(attribution_batch_count)
        ),
        ig_amp_use=context.config.analysis.ig_amp_use if ig_amp_enable is None else bool(ig_amp_enable),
        ig_steps=context.config.analysis.ig_steps if ig_steps is None else int(ig_steps),
        separate_class_plots_use=(
            context.config.analysis.separate_class_plots_use
            if separate_class_plots_enable is None
            else bool(separate_class_plots_enable)
        ),
    )
    return _run_slot_analysis(
        context,
        build_slot_task(context),
        device,
        analysis_config,
        umap_enable,
        timings,
    )


def umap_slot(
    source_dir: Path | str,
    device: str | None = None,
    train_dir: Path | str | None = None,
) -> Path:
    """只为实验根目录的模型重新生成 Train/Val 联合 UMAP。"""
    context = load_experiment_data_context(source_dir, train_dir=train_dir)
    task = build_slot_task(context)
    target_device = resolve_device(device)
    predictor = load_predictor(task.slot_dir, target_device)
    model = predictor.model
    output_path = (
        Path(task.slot_dir)
        / ANALYSIS_RESULT_DIR_NAME
        / "figures"
        / UMAP_FIGURE_NAME
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = create_temporary_path(output_path).with_suffix(output_path.suffix)
    try:
        _save_task_umap(context, task, model, target_device, temp_path)
        publish_file(temp_path, output_path)
    finally:
        temp_path.unlink(missing_ok=True)
    return output_path


def build_slot_task(context: ExperimentDataContext) -> AnalysisTask:
    """按实验根目录加载其固定训练与验证切分。"""
    run_entry = resolve_run_entry(context)
    level_name = run_entry.level_name
    class_names = tuple(context.dataset_index.get_class_names(level_name))
    return AnalysisTask(
        level_name=level_name,
        class_ids=tuple(range(len(class_names))),
        class_names=class_names,
        slot_dir=str(run_entry.run_dir),
        train_indices=context.train_indices,
        validation_indices=context.validation_indices,
    )


@contextmanager
def _record_timing(timings: dict[str, float], name: str, device: torch.device | None = None):
    """记录单个分析阶段耗时；CUDA 阶段同步设备以获得准确计时。"""
    started_at = time.perf_counter()
    yield
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)
    timings[name] = time.perf_counter() - started_at


def _run_slot_analysis(
    context,
    task,
    device_value: str | None,
    analysis_config: AnalysisConfig,
    umap_enable: bool,
    timings: dict[str, float],
) -> Path:
    """执行单模型分析并写入槽位 analysis_result。"""
    device = resolve_device(device_value)
    if device.type == "cuda":
        configure_cuda_backend(context.config.execution.deterministic)
    output_dir = Path(task.slot_dir) / ANALYSIS_RESULT_DIR_NAME
    temp_dir = create_temporary_path(output_dir)
    run_started_at = time.perf_counter()
    try:
        figure_dir, log_dir = _prepare_analysis_dirs(temp_dir)
        ig_result, layer_scores = _analyze_task(
            context,
            task,
            device,
            figure_dir,
            analysis_config,
            collect_embedding=umap_enable,
            timings=timings,
        )
        se_lines = build_se_summary_lines(task)
        if se_lines:
            (log_dir / "se_summary.txt").write_text("\n".join(se_lines) + "\n", encoding="utf-8")
        timings["total"] = timings.get("data_context", 0.0) + (time.perf_counter() - run_started_at)
        _write_analysis_log(
            ig_result,
            merge_layer_attribution_scores(layer_scores),
            log_dir / ANALYSIS_LOG_FILE_NAME,
            level_name=task.level_name,
            device=device,
            execution_config=context.config.execution,
            channel_names=_resolve_channel_names(context.input_spec),
            se_lines=se_lines,
            figure_dir=output_dir / figure_dir.name,
            separate_class_plots_enable=analysis_config.separate_class_plots_use,
            timings=timings,
        )
        # UMAP 可以单独生成，仅重算归因时把现有图一起带入发布目录。
        previous_umap = output_dir / figure_dir.name / UMAP_FIGURE_NAME
        if not umap_enable and previous_umap.is_file():
            shutil.copy2(previous_umap, figure_dir / UMAP_FIGURE_NAME)
        publish_directory(temp_dir, output_dir)
    finally:
        if temp_dir.exists():
            remove_path(temp_dir)
    return output_dir


def _analyze_task(
    context,
    task,
    device,
    figure_dir: Path,
    analysis_config: AnalysisConfig,
    *,
    collect_embedding: bool,
    timings: dict[str, float],
) -> tuple[IntegratedGradientsResult, dict[str, float]]:
    """执行一个模型任务的 IG、层归因、图表和可选 UMAP。"""
    with _record_timing(timings, "prepare_inputs"):
        model = load_predictor(task.slot_dir, device).model
        sample_count = len(
            task.train_indices if analysis_config.attribution_split == "train" else task.validation_indices
        )
        batch_size = context.config.training.batch_size
        limit = min(sample_count, max(1, analysis_config.attribution_batch_count) * batch_size)
        selected_indices = select_balanced_task_sample_indices(
            context,
            task,
            analysis_config.attribution_split,
            limit,
            analysis_config.max_per_class,
            context.config.execution.seed,
        )
        inputs, labels = collect_task_inputs(
            context, task, analysis_config.attribution_split, device, selected_indices,
        )
    with _record_timing(timings, "ig", device):
        result = compute_integrated_gradients(
            model,
            inputs,
            labels,
            batch_size,
            analysis_config.ig_steps,
            analysis_config.max_per_class,
            len(task.class_ids),
            amp_enable=analysis_config.ig_amp_use,
        )
    with _record_timing(timings, "layer_attribution", device):
        # 层归因同样需要保存激活与梯度，沿用 IG 限制后的光谱批量。
        layer_scores = compute_layer_attribution(model, inputs[:result.batch_size], labels[:result.batch_size])
    with _record_timing(timings, "plots_and_csv"):
        save_task_reports(
            figure_dir,
            task.class_names,
            result.channel_importance,
            result.band_importance,
            result.sample_counts,
            result.mean_spectra,
            layer_scores,
            _resolve_channel_names(context.input_spec),
            expected_wavenumbers(context.config.input),
            context.config.input.bad_bands,
            analysis_config.row_norm,
            analysis_config.separate_class_plots_use,
        )
    if collect_embedding:
        with _record_timing(timings, "umap"):
            _save_task_umap(context, task, model, device, figure_dir / UMAP_FIGURE_NAME)
    return result, layer_scores


def _save_task_umap(context, task, model, device, output_path: Path) -> None:
    """收集同一模型的 Train/Val 输入并生成联合 UMAP。"""
    train_inputs, train_labels = collect_task_inputs(context, task, "train", device)
    validation_inputs, validation_labels = collect_task_inputs(context, task, "val", device)
    config = context.config.analysis
    write_train_val_umap(
        model,
        train_inputs,
        validation_inputs,
        train_labels,
        validation_labels,
        task.class_names,
        output_path,
        config.umap_neighbors,
        config.umap_min_dist,
        context.config.execution.seed,
        amp_enable=context.config.execution.use_amp,
    )


def _resolve_channel_names(input_spec) -> tuple[str, ...]:
    """按模型输入通道顺序生成归因图的显示名称。"""
    names = [input_spec.norm_method]
    if input_spec.smooth_enable:
        names.append("smooth")
    if input_spec.d1_enable:
        names.append("d1")
    return tuple(names)


def _prepare_analysis_dirs(output_dir: Path) -> tuple[Path, Path]:
    """创建分析产物目录并返回图表与日志目录。"""
    figure_dir = output_dir / "figures"
    log_dir = output_dir / "logs"
    figure_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    return figure_dir, log_dir


def _write_analysis_log(
    ig_result: IntegratedGradientsResult,
    layer_scores: dict[str, float],
    output_path: Path,
    level_name: str,
    device: torch.device,
    execution_config,
    channel_names: tuple[str, ...],
    se_lines: list[str],
    figure_dir: Path,
    separate_class_plots_enable: bool,
    timings: dict[str, float] | None = None,
) -> None:
    """按稳定段落写入通道、层、SE、波段归因与阶段耗时摘要日志。"""
    channel = ig_result.channel_importance
    sampled_classes = np.count_nonzero(ig_result.sample_counts)
    precision = "BF16 AMP" if ig_result.amp_dtype == torch.bfloat16 else "FP32"
    ig_steps = getattr(ig_result, "ig_steps", None)
    quadrature_line = (
        f"IG quadrature: Gauss-Legendre ({ig_steps} steps)"
        if ig_steps is not None
        else "IG quadrature: Gauss-Legendre"
    )
    lines = [
        f"Analysis target: {level_name}",
        "Using device: "
        f"{device.type} (config.use_gpu={execution_config.use_gpu}, "
        f"cuda_available={torch.cuda.is_available()}, "
        f"deterministic={execution_config.deterministic})",
        "",
        "=== Computing input channel importance and band importance ===",
        quadrature_line,
        f"IG precision: {precision}",
        f"IG coverage: {sampled_classes}/{len(ig_result.sample_counts)} classes, {ig_result.sample_count} spectra",
        f"Using channel names: {list(channel_names[: len(channel)])}",
        f"Input channel importance: {np.array2string(channel)}",
        "",
        "=== Running Multi-layer Grad-CAM Analysis ===",
        "",
        "=== Layer Importance (merged by stage) ===",
    ]
    lines.extend(f"{name:<30}: {value:.4f}" for name, value in layer_scores.items())
    if se_lines:
        lines.extend(["", "===== SE Module Summary (Compact) =====", *se_lines])
    lines.extend(
        [
            "",
            "=== Computing band importance heatmap ===",
            "Saved band importance heatmap figures: "
            f"{sampled_classes if separate_class_plots_enable else 1}",
            "Saved full-spectrum band importance CSV: "
            f"{figure_dir / 'band_importance_per_class.csv'}",
        ]
    )
    if timings:
        lines.extend(["", "=== Timing Summary ==="])
        lines.extend(f"{name:<20}: {elapsed:.2f}s" for name, elapsed in timings.items())
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_se_summary_lines(task) -> list[str]:
    """读取 SE 通道缩放统计并整理为分析日志行。"""
    lines: list[str] = []
    stats_path = Path(task.slot_dir) / "se_stats.pt"
    if not stats_path.is_file():
        return lines
    stats = torch.load(stats_path, map_location="cpu")
    for name, values in stats.items():
        lines.append(
            f"{name}: mean={float(values['channel_mean'].mean()):.4f}, "
            f"std={float(values['channel_std'].mean()):.4f}, "
            f"min={float(values['channel_min'].min()):.4f}, "
            f"max={float(values['channel_max'].max()):.4f}, "
            f"samples={int(values['sample_count'])}"
        )
    return lines


__all__ = ["interpret_slot", "umap_slot"]
