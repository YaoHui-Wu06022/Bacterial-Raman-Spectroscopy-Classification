"""分类评估产物写入。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.artist import setp
from matplotlib.figure import Figure
from sklearn.metrics import classification_report, confusion_matrix

from ramanv2.common.file_ops import write_json
from ramanv2.common.metrics import compute_classification_metrics
from ramanv2.experiments.run_context import CONFUSION_MATRIX_FILE_NAME, METRICS_FILE_NAME
from ramanv2.experiments.run_manifest import ParentLabels
from ramanv2.inference.folder_labels import compute_folder_metrics
from ramanv2.common.plotting import (
    configure_matplotlib_fonts,
    resolve_confusion_matrix_figsize,
    resolve_confusion_matrix_font_sizes,
    resolve_confusion_matrix_left_margin,
    shorten_class_names,
)


configure_matplotlib_fonts()
MAPPED_PARENT_DIR_NAME = "mapped_parent"


def write_model_report(
    result_dir: Path | str,
    class_names: Sequence[str],
    paths: Sequence[str],
    labels: Sequence[int],
    predictions: Sequence[int],
    sample_name: str = "val_eval_results.csv",
    extra_summary: Mapping[str, Any] | None = None,
    metric_class_ids: Sequence[int] | None = None,
) -> Path:
    """写入模型评估的逐样本结果、指标摘要和混淆矩阵。

    ``metric_class_ids`` 限定分类报告与 macro 指标参与的类别，None 表示全部；
    独立测试传入有样本覆盖的类别，避免 support=0 的类按 F1=0 拉低 macro。
    """
    target_dir = Path(result_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    _write_classification_outputs(
        target_dir,
        class_names,
        paths,
        labels,
        predictions,
        report_name=None,
        sample_name=sample_name,
        extra_summary=extra_summary,
        metric_class_ids=metric_class_ids,
    )
    return target_dir


def write_mapped_parent_report(
    result_dir: Path,
    parent: ParentLabels,
    paths: list[str],
    labels: list[int],
    predictions: list[int],
    *,
    folders: list[str] | None = None,
    sample_name: str = "val_eval_results.csv",
    extra_summary: Mapping[str, Any] | None = None,
) -> Path:
    """用同一批末层 Top-1 结果生成映射报告，区分属内和跨属错误。"""
    mapping = parent.child_to_parent
    parent_truth = [mapping[int(label)] for label in labels]
    parent_predictions = [mapping[int(label)] for label in predictions]
    cross_parent = sum(a != b for a, b in zip(parent_truth, parent_predictions))
    leaf_errors = sum(a != b for a, b in zip(labels, predictions))
    summary = {
        **(extra_summary or {}),
        "prediction_mode": "leaf_top1_mapping",
        "level_name": parent.level_name,
        "leaf_errors": {"within_parent": leaf_errors - cross_parent, "cross_parent": cross_parent},
    }
    if folders is not None:
        summary["folder"] = compute_folder_metrics(
            folders, parent_truth, parent_predictions, parent.class_names
        )
    return write_model_report(
        result_dir / MAPPED_PARENT_DIR_NAME,
        parent.class_names,
        paths,
        parent_truth,
        parent_predictions,
        sample_name=sample_name,
        extra_summary=summary,
        metric_class_ids=sorted(set(parent_truth)) if folders is not None else None,
    )


def write_baseline_report(
    result_dir: Path | str,
    class_names: Sequence[str],
    labels: Sequence[int],
    predictions: Sequence[int],
    *,
    extra_summary: Mapping[str, Any] | None = None,
) -> Path:
    """写入 PCA-SVM 的指标文本和混淆矩阵。"""
    target_dir = Path(result_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    _write_classification_outputs(
        target_dir,
        class_names,
        (),
        labels,
        predictions,
        report_name="metrics.txt",
        sample_name=None,
        extra_summary=extra_summary,
    )
    return target_dir


def write_pca_scatter(
    result_dir: Path | str,
    features: np.ndarray | None,
    labels: np.ndarray | None,
    class_names: Sequence[str],
) -> Path | None:
    """在 PCA 至少保留两个成分时写入训练集散点图。"""
    if features is None or labels is None or features.shape[1] < 2:
        return None
    path = Path(result_dir) / "pca_scatter.png"
    figure = Figure(figsize=(8, 6))
    axis = figure.subplots()
    for class_id, class_name in enumerate(class_names):
        mask = labels == class_id
        if mask.any():
            axis.scatter(features[mask, 0], features[mask, 1], s=12, alpha=0.6, label=class_name)
    axis.set(xlabel="PC1", ylabel="PC2", title="PCA scatter")
    axis.legend(fontsize=7, ncol=2)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    return path


def _write_classification_outputs(
    result_dir: Path,
    class_names: Sequence[str],
    paths: Sequence[str],
    labels: Sequence[int],
    predictions: Sequence[int],
    *,
    report_name: str | None,
    sample_name: str | None,
    extra_summary: Mapping[str, Any] | None = None,
    metric_class_ids: Sequence[int] | None = None,
) -> None:
    """以统一指标内核生成一个分类结果目录。

    混淆矩阵保持模型完整类别布局，分类报告与 macro 指标按 ``metric_class_ids`` 取子集。
    """
    label_values = np.asarray(labels, dtype=np.int64)
    prediction_values = np.asarray(predictions, dtype=np.int64)
    if label_values.size == 0:
        raise RuntimeError("评估后没有有效验证样本")
    class_ids = list(range(len(class_names)))
    metric_ids = class_ids if metric_class_ids is None else list(metric_class_ids)
    metrics = compute_classification_metrics(label_values, prediction_values, metric_ids)
    report = classification_report(
        label_values,
        prediction_values,
        labels=class_ids,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    if report_name is not None:
        (result_dir / report_name).write_text(
            _format_report(
                report,
                [class_names[class_id] for class_id in metric_ids],
                metrics,
            ),
            encoding="utf-8",
        )
    matrix = confusion_matrix(label_values, prediction_values, labels=class_ids)
    _write_confusion_matrix(result_dir / CONFUSION_MATRIX_FILE_NAME, matrix, class_names)
    if sample_name is not None:
        pd.DataFrame(
            {"path": list(paths), "label_true": label_values, "label_pred": prediction_values}
        ).to_csv(result_dir / sample_name, index=False)
    _write_metrics_json(result_dir, class_names, report, metrics, matrix, extra_summary)


def _write_metrics_json(
    result_dir: Path,
    class_names: Sequence[str],
    report: dict,
    metrics: dict[str, float],
    matrix: np.ndarray,
    extra_summary: Mapping[str, Any] | None = None,
) -> None:
    """写入供界面稳定读取的评估摘要。"""
    support = int(matrix.sum())
    classes = [
        {
            "name": name,
            "precision": float(report[name]["precision"]),
            "recall": float(report[name]["recall"]),
            "f1_score": float(report[name]["f1-score"]),
            "support": int(report[name]["support"]),
        }
        for name in class_names
    ]
    values = {
        "summary": {
            "accuracy": float(metrics["accuracy"]),
            "macro_f1": float(metrics["macro_f1"]),
            "macro_recall": float(metrics["macro_recall"]),
            "support": support,
        },
        "classes": classes,
        "matrix": matrix.astype(int).tolist(),
    }
    values.update(extra_summary or {})
    write_json(result_dir / METRICS_FILE_NAME, values)


def _format_report(report: dict, class_names: Sequence[str], metrics: dict[str, float]) -> str:
    """将 sklearn 报告整理为固定的可读文本格式。"""
    lines = [f"{'':<20}{'precision':>12}{'recall':>12}{'f1-score':>12}{'support':>12}", ""]
    for name in class_names:
        row = report[name]
        lines.append(
            f"{name:<20}{row['precision'] * 100:>11.4f}%{row['recall'] * 100:>11.4f}%"
            f"{row['f1-score'] * 100:>11.4f}%{int(round(row['support'])):>12d}"
        )
    support = int(sum(report[name]["support"] for name in class_names))
    lines.extend(
        [
            "",
            f"{'summary metric':<20}{'value':>12}{'support':>12}",
            f"{'Accuracy':<20}{metrics['accuracy'] * 100:>11.4f}%{support:>12d}",
            f"{'Macro F1-score':<20}{metrics['macro_f1'] * 100:>11.4f}%{support:>12d}",
            f"{'Macro Recall':<20}{metrics['macro_recall'] * 100:>11.4f}%{support:>12d}",
        ]
    )
    return "\n".join(lines)


def _write_confusion_matrix(path: Path, matrix: np.ndarray, class_names: Sequence[str]) -> None:
    """写入同时标注行归一化比例和计数的混淆矩阵图。"""
    divisor = matrix.sum(axis=1, keepdims=True).astype(np.float32)
    divisor[divisor == 0] = 1.0
    normalized = matrix.astype(np.float32) / divisor
    annotations = np.array(
        [
            ["0\n(0)" if value == 0 else f"{normalized[row, col] * 100:.1f}%\n({value})" for col, value in enumerate(line)]
            for row, line in enumerate(matrix)
        ],
        dtype=object,
    )
    display_names = shorten_class_names(class_names)
    annotation_size, tick_size = resolve_confusion_matrix_font_sizes(len(display_names))
    # 报告只需保存图片，直接构建画布，兼容无 GUI 的训练与 Notebook 环境。
    figure = Figure(figsize=resolve_confusion_matrix_figsize(display_names))
    axis = figure.subplots()
    sns.heatmap(
        normalized,
        cmap="Blues",
        xticklabels=display_names,
        yticklabels=display_names,
        annot=annotations,
        fmt="",
        annot_kws={"size": annotation_size},
        square=True,
        cbar_kws={"fraction": 0.035, "pad": 0.025, "aspect": 35},
        ax=axis,
    )
    colorbar = axis.collections[0].colorbar
    if colorbar is not None:
        colorbar.ax.tick_params(labelsize=tick_size)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.0)
    setp(axis.get_xticklabels(), rotation=45, ha="right", fontsize=tick_size)
    setp(axis.get_yticklabels(), rotation=0, fontsize=tick_size)
    figure.tight_layout()
    figure.subplots_adjust(
        left=max(
            figure.subplotpars.left,
            resolve_confusion_matrix_left_margin(display_names),
        )
    )
    if colorbar is not None:
        heatmap_position = axis.get_position()
        colorbar_position = colorbar.ax.get_position()
        colorbar.ax.set_position(
            [
                colorbar_position.x0,
                heatmap_position.y0,
                colorbar_position.width,
                heatmap_position.height,
            ]
        )
    figure.savefig(path, dpi=300, bbox_inches="tight")
