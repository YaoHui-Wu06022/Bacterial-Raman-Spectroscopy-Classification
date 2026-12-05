"""单模型槽位的验证集模型与 PCA-SVM 基线评估。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ramanv2.common.file_ops import read_json
from ramanv2.evaluation.result_text import build_result_summary
from ramanv2.experiments.data_context import load_experiment_data_context, resolve_run_entry
from ramanv2.experiments.run_context import METRICS_FILE_NAME
from ramanv2.experiments.run_manifest import resolve_slot_level
from ramanv2.evaluation.model_eval import evaluate_model_slot
from ramanv2.evaluation.metrics_report import MAPPED_PARENT_DIR_NAME
from ramanv2.evaluation.pca_svm import BaselineSpec, evaluate_baseline_slot


@dataclass(frozen=True)
class SlotEvaluation:
    """一个模型槽位的模型、基线结果目录与指标；未请求的一侧为 None。"""

    slot_dir: Path
    level_name: str
    model_result_dir: Path | None
    baseline_result_dir: Path | None
    model_metrics: dict[str, Any] | None
    baseline_metrics: dict[str, Any] | None
    mapped_parent_result_dir: Path | None = None
    mapped_parent_metrics: dict[str, Any] | None = None
    baseline_mapped_parent_result_dir: Path | None = None
    baseline_mapped_parent_metrics: dict[str, Any] | None = None


def evaluate_slot_bundle(
    slot_dir: Path | str,
    *,
    include_model: bool = True,
    include_baseline: bool = True,
    level_name: str | None = None,
    device: str | None = None,
    baseline_spec: BaselineSpec | None = None,
    train_dir: Path | str | None = None,
) -> SlotEvaluation:
    """按开关评估槽位的模型与/或 PCA-SVM 基线。"""
    target_dir = Path(slot_dir).resolve()
    resolved_level = resolve_slot_level(target_dir)
    target_level = resolved_level if level_name is None else str(level_name)
    model_result_dir = None
    model_metrics = None
    mapped_parent_result_dir = None
    mapped_parent_metrics = None
    baseline_result_dir = None
    baseline_metrics = None
    baseline_mapped_parent_result_dir = None
    baseline_mapped_parent_metrics = None
    if include_model or include_baseline:
        context = load_experiment_data_context(target_dir, train_dir)
        entry = resolve_run_entry(context, target_level)
        target_dir = entry.run_dir
        if include_model:
            model_result_dir = evaluate_model_slot(context, entry, device)
            model_metrics = _read_metrics(model_result_dir)
            candidate = model_result_dir / MAPPED_PARENT_DIR_NAME
            if (candidate / METRICS_FILE_NAME).is_file():
                mapped_parent_result_dir = candidate
                mapped_parent_metrics = _read_metrics(candidate)
        if include_baseline:
            baseline_result_dir = evaluate_baseline_slot(context, entry, baseline_spec or BaselineSpec())
            baseline_metrics = _read_metrics(baseline_result_dir)
            candidate = baseline_result_dir / MAPPED_PARENT_DIR_NAME
            if (candidate / METRICS_FILE_NAME).is_file():
                baseline_mapped_parent_result_dir = candidate
                baseline_mapped_parent_metrics = _read_metrics(candidate)
    return SlotEvaluation(
        slot_dir=target_dir,
        level_name=resolved_level,
        model_result_dir=model_result_dir,
        baseline_result_dir=baseline_result_dir,
        model_metrics=model_metrics,
        baseline_metrics=baseline_metrics,
        mapped_parent_result_dir=mapped_parent_result_dir,
        mapped_parent_metrics=mapped_parent_metrics,
        baseline_mapped_parent_result_dir=baseline_mapped_parent_result_dir,
        baseline_mapped_parent_metrics=baseline_mapped_parent_metrics,
    )


def evaluate_slot_with_baseline(
    slot_dir: Path | str,
    device: str | None = None,
    baseline_spec: BaselineSpec | None = None,
) -> SlotEvaluation:
    """自动识别槽位层级并评估模型与 PCA-SVM 基线。"""
    return evaluate_slot_bundle(
        slot_dir,
        device=device,
        baseline_spec=baseline_spec,
    )


def _read_metrics(result_dir: Path) -> dict[str, Any]:
    return read_json(result_dir / METRICS_FILE_NAME)


def format_test_report(report: dict[str, Any], *, baseline_enable: bool = False) -> str:
    """统一格式化模型或 PCA-SVM 的独立测试报告。"""
    result_key = "baseline_result_dir" if baseline_enable else "result_dir"
    result_dir = Path(report[result_key])
    metrics = _read_metrics(result_dir)
    header = f"slot_dir = {report['run_dir']}  level_name = {report['level_name']}\n\n"
    output = header + build_result_summary(
        metrics,
        report["level_name"],
        "pca_svm" if baseline_enable else "model",
        title="PCA-SVM 基线独立测试" if baseline_enable else "模型独立测试",
    ).rstrip()
    parent_dir = result_dir / MAPPED_PARENT_DIR_NAME
    if (parent_dir / METRICS_FILE_NAME).is_file():
        parent_metrics = _read_metrics(parent_dir)
        output += "\n\n" + build_result_summary(
            parent_metrics,
            parent_metrics["level_name"],
            "mapped_parent",
            title="PCA-SVM 上层映射独立测试" if baseline_enable else "上层映射独立测试",
        ).rstrip()
    return output


__all__ = [
    "SlotEvaluation",
    "evaluate_slot_bundle",
    "evaluate_slot_with_baseline",
    "format_test_report",
]
