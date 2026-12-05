"""单个实验的评估、Analysis 与 UMAP 页面。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from ramanv2.analysis.interpret import interpret_slot, umap_slot
from ramanv2.experiments.run_context import (
    ANALYSIS_LOG_FILE_NAME,
    ANALYSIS_RESULT_DIR_NAME,
    BASELINE_TEST_RESULT_DIR_NAME,
    BASELINE_VAL_RESULT_DIR_NAME,
    CONFUSION_MATRIX_FILE_NAME,
    HIERARCHY_META_FILE_NAME,
    METRICS_FILE_NAME,
    TEST_RESULT_DIR_NAME,
    UMAP_FIGURE_NAME,
    VAL_RESULT_DIR_NAME,
)
from ramanv2.evaluation.metrics_report import MAPPED_PARENT_DIR_NAME
from ramanv2.evaluation.pca_svm import BaselineSpec
from ramanv2.evaluation.slot_flow import evaluate_slot_bundle
from ramanv2.experiments.run_manifest import (
    can_recompute_results,
    find_experiment_dirs,
    load_hierarchy_meta,
    resolve_global_level,
)
from ramanv2.ui.read_cache import cached_json_file, cached_text_file
from ramanv2.ui.formatting import format_ratio, relative_label
from ramanv2.ui.page_state import (
    INVALIDATE_ANALYSIS,
    UI_ACTION_ERRORS,
    invalidate_ui_cache,
    render_action_error,
)


@dataclass(frozen=True)
class ResultSection:
    title: str
    relative_path: str
    render: Callable[[Path, str], None]
    compute: Callable[[Path, str], object] | None = None


def render_result_analysis_page(context) -> None:
    """直接读取选中实验的模型报告。"""
    st.title("结果分析")
    root = context.experiment_root(context.profile())
    experiments = find_experiment_dirs(root, for_results=True)
    if not experiments:
        st.info("当前数据集的输出目录中没有可查看的实验。")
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
    if not can_recompute_results(experiment_dir):
        st.caption("重算需要模型权重、配置快照和训练、验证切分。")
        model_level = None
    _render_run_results(experiment_dir, model_level, parent_display)


def _render_run_results(run_dir: Path, model_level: str | None, parent_display: str) -> None:
    for section in _RESULT_SECTIONS:
        result_path = run_dir / section.relative_path
        can_compute = model_level is not None and section.compute is not None
        if not result_path.exists() and not can_compute:
            continue
        st.subheader(section.title)
        if can_compute and st.button(f"重新计算{section.title}", key=f"recompute_{run_dir}_{section.relative_path}"):
            try:
                section.compute(run_dir, model_level)
                invalidate_ui_cache(*INVALIDATE_ANALYSIS)
                st.success(f"{section.title}已更新。")
            except UI_ACTION_ERRORS as error:
                render_action_error(section.title, error)
        if result_path.exists():
            section.render(result_path, parent_display)
        else:
            st.caption("点击重新计算可生成报告。")


def _render_confusion(result_dir: Path) -> None:
    image_path = result_dir / CONFUSION_MATRIX_FILE_NAME
    if image_path.is_file():
        st.image(str(image_path), caption="Confusion matrix", width="stretch")
    metrics_path = result_dir / METRICS_FILE_NAME
    if not metrics_path.is_file():
        return
    stat = metrics_path.stat()
    payload = cached_json_file(str(metrics_path.resolve()), stat.st_mtime_ns, stat.st_size)
    if not isinstance(payload, dict):
        return
    summary = payload.get("summary", {})
    folder_metrics = payload.get("folder")
    columns = st.columns(4 if isinstance(folder_metrics, dict) else 3)
    columns[0].metric("Accuracy", format_ratio(summary.get("accuracy"), "—"))
    columns[1].metric("Macro F1", format_ratio(summary.get("macro_f1"), "—"))
    columns[2].metric("Macro Recall", format_ratio(summary.get("macro_recall"), "—"))
    if isinstance(folder_metrics, dict):
        columns[3].metric("文件夹投票准确率", format_ratio(folder_metrics.get("folder_accuracy"), "—"))
    with st.expander("分类报告", expanded=False):
        st.dataframe(payload.get("classes", []), width="stretch")


def _render_baseline(result_dir: Path, parent_display: str) -> None:
    """展示 PCA-SVM 基线的混淆矩阵、指标与 PCA 信息。"""
    _render_model_confusion(result_dir, parent_display)
    report_path = result_dir / "metrics.txt"
    if report_path.is_file():
        stat = report_path.stat()
        with st.expander("PCA-SVM 指标与 PCA 解释方差", expanded=False):
            st.code(cached_text_file(str(report_path.resolve()), stat.st_mtime_ns, stat.st_size), language="text")
    scatter_path = result_dir / "pca_scatter.png"
    if scatter_path.is_file():
        st.image(str(scatter_path), caption="PCA scatter (train)", width="stretch")


def _render_model_confusion(result_dir: Path, parent_display: str) -> None:
    """在同一模型的评估结果下展示上层汇总结果。"""
    _render_confusion(result_dir)
    parent_dir = result_dir / MAPPED_PARENT_DIR_NAME
    if (parent_dir / METRICS_FILE_NAME).is_file():
        st.markdown(f"**上层汇总（{parent_display}，由分类预测汇总）**")
        _render_confusion(parent_dir)


def _render_analysis(analysis_dir: Path, _parent_display: str) -> None:
    _render_figures(analysis_dir / "figures", "Analysis 图表")
    log_path = analysis_dir / "logs" / ANALYSIS_LOG_FILE_NAME
    if not log_path.is_file():
        return
    stat = log_path.stat()
    with st.expander("Analysis 日志", expanded=False):
        st.code(cached_text_file(str(log_path.resolve()), stat.st_mtime_ns, stat.st_size), language="text")


def _render_umap(image_path: Path, _parent_display: str) -> None:
    st.image(str(image_path), caption="Train / Val UMAP", width="stretch")


def _render_figures(figure_dir: Path, caption: str) -> None:
    figures = sorted(path for path in figure_dir.glob("*.png") if path.name != UMAP_FIGURE_NAME) if figure_dir.is_dir() else []
    if not figures:
        st.info(f"尚无{caption}")
        return
    names = [path.name for path in figures]
    selected = st.selectbox(caption, names, key=f"result_analysis_figure_{caption}")
    st.image(str(figures[names.index(selected)]), width="stretch")


_RESULT_SECTIONS = (
    ResultSection(
        "验证集混淆矩阵", VAL_RESULT_DIR_NAME, _render_model_confusion,
        lambda run_dir, model_level: evaluate_slot_bundle(
            run_dir, level_name=model_level, include_model=True, include_baseline=False,
        ),
    ),
    ResultSection("独立测试", TEST_RESULT_DIR_NAME, _render_model_confusion),
    ResultSection(
        "PCA-SVM 验证基线", BASELINE_VAL_RESULT_DIR_NAME, _render_baseline,
        lambda run_dir, model_level: evaluate_slot_bundle(
            run_dir, level_name=model_level, include_model=False, include_baseline=True,
            baseline_spec=BaselineSpec(),
        ),
    ),
    ResultSection("PCA-SVM 独测基线", BASELINE_TEST_RESULT_DIR_NAME, _render_baseline),
    ResultSection(
        "Analysis", ANALYSIS_RESULT_DIR_NAME, _render_analysis,
        lambda run_dir, model_level: interpret_slot(run_dir, model_level, umap_enable=False),
    ),
    ResultSection("UMAP", f"{ANALYSIS_RESULT_DIR_NAME}/figures/{UMAP_FIGURE_NAME}", _render_umap, umap_slot),
)
