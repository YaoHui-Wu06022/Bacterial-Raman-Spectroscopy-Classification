"""单个实验的评估、Analysis 与 UMAP 页面。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from ramanv2.experiments.run_context import (
    ANALYSIS_LOG_FILE_NAME,
    ANALYSIS_RESULT_DIR_NAME,
    BASELINE_TEST_RESULT_DIR_NAME,
    BASELINE_VAL_RESULT_DIR_NAME,
    CONFUSION_MATRIX_FILE_NAME,
    HIERARCHY_META_FILE_NAME,
    MAPPED_PARENT_DIR_NAME,
    METRICS_FILE_NAME,
    TEST_RESULT_DIR_NAME,
    UMAP_FIGURE_NAME,
    VAL_RESULT_DIR_NAME,
)
from ramanv2.experiments.run_manifest import (
    can_recompute_results,
    load_hierarchy_meta,
    resolve_global_level,
)
from ramanv2.ui.components.workbench import render_stats
from ramanv2.ui.read_cache import cached_json_file, cached_text_file, list_page_experiment_dirs, render_cached_image
from ramanv2.ui.formatting import format_ratio, relative_label
from ramanv2.ui.page_state import (
    INVALIDATE_ANALYSIS,
    UI_ACTION_ERRORS,
    invalidate_ui_cache,
    render_action_error,
    ui_cache_version,
)


@dataclass(frozen=True)
class ResultSection:
    title: str
    relative_path: str
    render: Callable[[Path, str], None]
    compute: Callable[[Path], object] | None = None


def render_result_analysis_page(context) -> None:
    """直接读取选中实验的模型报告。"""
    st.title("结果分析", anchor=False)
    root = context.experiment_root(context.profile())
    experiments = list_page_experiment_dirs(root, ui_cache_version("training"), for_results=True)
    if not experiments:
        st.info("暂无实验。可在「训练配置」完成训练后查看结果。", icon=":material/bar_chart:")
        return
    experiment_dir = st.selectbox(
        "实验", experiments,
        format_func=lambda path: relative_label(path, root),
        key="result_analysis_experiment",
    )
    if experiment_dir is None:
        return
    try:
        meta = load_hierarchy_meta(experiment_dir / HIERARCHY_META_FILE_NAME) or {}
    except UI_ACTION_ERRORS:
        meta = {}
    model_level = resolve_global_level(meta)
    if model_level is None:
        st.info("实验尚未完成训练。")
        return
    levels = meta.get("levels") or []
    parent_display = levels[0]["display_name"] if len(levels) == 2 else "top"
    recompute_enable = can_recompute_results(experiment_dir)
    if not recompute_enable:
        st.caption("重算需要模型权重、配置快照和训练、验证切分。")
    _render_run_results(experiment_dir, recompute_enable, parent_display)


def _render_run_results(run_dir: Path, recompute_enable: bool, parent_display: str) -> None:
    for section in _RESULT_SECTIONS:
        result_path = run_dir / section.relative_path
        can_compute = recompute_enable and section.compute is not None
        if not result_path.exists() and not can_compute:
            continue
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader(section.title, anchor=False, width="content")
            recompute = can_compute and st.button(
                f"重新计算{section.title}", key=f"recompute_{run_dir}_{section.relative_path}",
                icon=":material/refresh:",
            )
        if recompute:
            try:
                section.compute(run_dir)
                invalidate_ui_cache(*INVALIDATE_ANALYSIS)
                st.success(f"{section.title}已更新。")
            except UI_ACTION_ERRORS as error:
                render_action_error(section.title, error)
        if result_path.exists():
            section.render(result_path, parent_display)
        else:
            st.caption("点击重新计算可生成报告。")


def _render_confusion(result_dir: Path) -> None:
    metrics_path = result_dir / METRICS_FILE_NAME
    payload = None
    if metrics_path.is_file():
        stat = metrics_path.stat()
        payload = cached_json_file(str(metrics_path.absolute()), stat.st_mtime_ns, stat.st_size)
    if isinstance(payload, dict):
        summary = payload.get("summary", {})
        cards = [
            ("Accuracy", "target", format_ratio(summary.get("accuracy"), "—"), ""),
            ("Macro F1", "analytics", format_ratio(summary.get("macro_f1"), "—"), ""),
            ("Macro Recall", "troubleshoot", format_ratio(summary.get("macro_recall"), "—"), ""),
        ]
        folder = payload.get("folder")
        if isinstance(folder, dict):
            cards.append(("文件夹投票准确率", "folder_open", format_ratio(folder.get("folder_accuracy"), "—"), ""))
        render_stats(*cards)
    image_path = result_dir / CONFUSION_MATRIX_FILE_NAME
    if image_path.is_file():
        with st.expander("混淆矩阵", expanded=payload is None, key=f"matrix_{result_dir}", on_change="rerun") as panel:
            if panel.open:
                render_cached_image(image_path, "Confusion matrix")
    if not isinstance(payload, dict):
        return
    panel = st.expander("分类报告", key=f"classes_{result_dir}", on_change="rerun")
    if panel.open:
        panel.dataframe(payload.get("classes", []), width="stretch")


def _render_text_report(path: Path, title: str) -> None:
    if not path.is_file():
        return
    panel = st.expander(title, key=f"report_{path}", on_change="rerun")
    if panel.open:
        stat = path.stat()
        panel.code(cached_text_file(str(path.absolute()), stat.st_mtime_ns, stat.st_size), language="text")


def _render_baseline(result_dir: Path, parent_display: str) -> None:
    """展示 PCA-SVM 基线的混淆矩阵、指标与 PCA 信息。"""
    _render_model_confusion(result_dir, parent_display)
    _render_text_report(result_dir / "metrics.txt", "PCA-SVM 指标与 PCA 解释方差")
    scatter_path = result_dir / "pca_scatter.png"
    if scatter_path.is_file():
        render_cached_image(scatter_path, "PCA scatter (train)")


def _render_model_confusion(result_dir: Path, parent_display: str) -> None:
    """在同一模型的评估结果下展示上层汇总结果。"""
    _render_confusion(result_dir)
    parent_dir = result_dir / MAPPED_PARENT_DIR_NAME
    if (parent_dir / METRICS_FILE_NAME).is_file():
        st.markdown(f"**上层汇总（{parent_display}，由分类预测汇总）**")
        _render_confusion(parent_dir)


def _render_analysis(analysis_dir: Path, _parent_display: str) -> None:
    _render_figures(analysis_dir / "figures", "Analysis 图表")
    _render_text_report(analysis_dir / "logs" / ANALYSIS_LOG_FILE_NAME, "Analysis 日志")


def _render_umap(image_path: Path, _parent_display: str) -> None:
    render_cached_image(image_path, "Train / Val UMAP")


@st.fragment
def _render_figures(figure_dir: Path, caption: str) -> None:
    figures = sorted(path for path in figure_dir.glob("*.png") if path.name != UMAP_FIGURE_NAME) if figure_dir.is_dir() else []
    if not figures:
        st.info(f"尚无{caption}")
        return
    names = [path.name for path in figures]
    selected = st.selectbox(caption, names, key=f"result_analysis_figure_{caption}")
    render_cached_image(figure_dir / selected)


def _evaluate_results(run_dir: Path, *, baseline_enable: bool = False):
    from ramanv2.evaluation.slot_flow import evaluate_slot_bundle

    return evaluate_slot_bundle(run_dir, include_model=not baseline_enable, include_baseline=baseline_enable)


def _compute_analysis(run_dir: Path, *, umap_enable: bool = False):
    from ramanv2.analysis.interpret import interpret_slot, umap_slot
    from ramanv2.core.config import AnalysisConfig

    if umap_enable:
        return umap_slot(run_dir)
    defaults = AnalysisConfig()
    return interpret_slot(
        run_dir,
        umap_enable=False,
        ig_amp_enable=defaults.ig_amp_use,
        ig_steps=defaults.ig_steps,
        separate_class_plots_enable=defaults.separate_class_plots_use,
    )


_RESULT_SECTIONS = (
    ResultSection(
        "验证集混淆矩阵", VAL_RESULT_DIR_NAME, _render_model_confusion,
        _evaluate_results,
    ),
    ResultSection("独立测试", TEST_RESULT_DIR_NAME, _render_model_confusion),
    ResultSection(
        "PCA-SVM 验证基线", BASELINE_VAL_RESULT_DIR_NAME, _render_baseline,
        lambda run_dir: _evaluate_results(run_dir, baseline_enable=True),
    ),
    ResultSection("PCA-SVM 独测基线", BASELINE_TEST_RESULT_DIR_NAME, _render_baseline),
    ResultSection(
        "Analysis", ANALYSIS_RESULT_DIR_NAME, _render_analysis,
        _compute_analysis,
    ),
    ResultSection(
        "UMAP", f"{ANALYSIS_RESULT_DIR_NAME}/figures/{UMAP_FIGURE_NAME}", _render_umap,
        lambda run_dir: _compute_analysis(run_dir, umap_enable=True),
    ),
)
