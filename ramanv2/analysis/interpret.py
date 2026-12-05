"""模型归因与 embedding 分析的任务编排。"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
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
from ramanv2.common.device import resolve_device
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
) -> Path:
    """分析实验根目录的模型，结果写入 analysis_result。

    ``train_dir`` 用于未注册数据集（如 BID）：数据索引与切分需显式指向训练根，
    缺省时按注册表解析。
    ``ig_amp_enable`` 仅覆盖本次分析，省略时读取实验快照。
    """
    context = load_experiment_data_context(
        source_dir,
        train_dir=train_dir,
        load_intensity_enable=umap_enable,
    )
    task = build_slot_task(context)
    return _run_slot_analysis(
        context,
        task,
        device,
        attribution_batch_count,
        umap_enable,
        ig_amp_enable=(context.config.analysis.ig_amp_use if ig_amp_enable is None else ig_amp_enable),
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


def _run_slot_analysis(
    context,
    task,
    device_value: str | None,
    attribution_batch_count: int | None,
    umap_enable: bool,
    *,
    ig_amp_enable: bool,
) -> Path:
    """执行单模型分析并写入槽位 analysis_result。"""
    device = resolve_device(device_value)
    output_dir = Path(task.slot_dir) / ANALYSIS_RESULT_DIR_NAME
    temp_dir = create_temporary_path(output_dir)
    try:
        figure_dir, log_dir = _prepare_analysis_dirs(temp_dir)
        ig_result, layer_scores = _analyze_task(
            context,
            task,
            device,
            figure_dir,
            collect_embedding=umap_enable,
            attribution_batch_count=attribution_batch_count,
            ig_amp_enable=ig_amp_enable,
        )
        se_lines = build_se_summary_lines(task)
        if se_lines:
            (log_dir / "se_summary.txt").write_text("\n".join(se_lines) + "\n", encoding="utf-8")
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
            separate_class_plots_enable=context.config.analysis.separate_class_plots_use,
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
    collect_embedding: bool,
    attribution_batch_count: int | None = None,
    *,
    ig_amp_enable: bool,
) -> tuple[IntegratedGradientsResult, dict[str, float]]:
    """执行一个模型任务的 IG、层归因、图表和可选 UMAP。"""
    predictor = load_predictor(task.slot_dir, device)
    model = predictor.model
    config = context.config.analysis
    sample_count = len(
        task.train_indices if config.attribution_split == "train" else task.validation_indices
    )
    batch_size = context.config.training.batch_size
    selected_batch_count = (
        config.attribution_batch_count
        if attribution_batch_count is None
        else int(attribution_batch_count)
    )
    limit = min(sample_count, max(1, selected_batch_count) * batch_size)
    selected_indices = select_balanced_task_sample_indices(
        context,
        task,
        config.attribution_split,
        limit,
        config.max_per_class,
        context.config.execution.seed,
    )
    inputs, labels = collect_task_inputs(
        context,
        task,
        config.attribution_split,
        device,
        selected_indices,
    )
    result = compute_integrated_gradients(
        model,
        inputs,
        labels,
        batch_size,
        config.ig_steps,
        config.max_per_class,
        len(task.class_ids),
        amp_enable=ig_amp_enable,
    )
    # 层归因同样需要保存激活与梯度，沿用 IG 限制后的光谱批量。
    layer_scores = compute_layer_attribution(model, inputs[:result.batch_size], labels[:result.batch_size])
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
        config.row_norm,
        config.separate_class_plots_use,
    )
    if collect_embedding:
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
) -> None:
    """按稳定段落写入通道、层、SE 与波段归因摘要日志。"""
    channel = ig_result.channel_importance
    sampled_classes = np.count_nonzero(ig_result.sample_counts)
    precision = "BF16 AMP" if ig_result.amp_dtype == torch.bfloat16 else "FP32"
    lines = [
        f"Analysis target: {level_name}",
        "Using device: "
        f"{device.type} (config.use_gpu={execution_config.use_gpu}, "
        f"cuda_available={torch.cuda.is_available()})",
        "",
        "=== Computing input channel importance and band importance ===",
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
