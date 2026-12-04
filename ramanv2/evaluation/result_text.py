"""测试/验证结果的人类可读 summary 统一格式。"""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ramanv2.common.file_ops import read_json, write_text_atomic
from ramanv2.experiments.run_context import CASCADE_MODE_DIR_NAME, METRICS_FILE_NAME, TEST_SAMPLE_CSV_NAME
from ramanv2.inference.cascade import SUMMARY_JSON_NAME, SUMMARY_TEXT_NAME
from ramanv2.inference.cascade_report import format_folder_table

SUMMARY_SEPARATOR = "=" * 37


def build_result_summary(
    metrics: Mapping[str, Any],
    level_name: str,
    mode: str,
    *,
    title: str = "独立测试集评估汇总",
    inference_payload: Mapping[str, Any] | None = None,
) -> str:
    """按模型指标和可选文件夹表生成一份 summary。"""
    summary = metrics.get("summary") or {}
    classes = metrics.get("classes") or []
    covered = sum(1 for item in classes if int(item.get("support", 0)) > 0)
    lines = [
        title,
        SUMMARY_SEPARATOR,
        f"target_level = {level_name}  mode = {mode}",
        f"Spectrum Accuracy = {float(summary.get('accuracy', 0.0)) * 100:.4f}%  "
        f"(support={int(summary.get('support', 0))})",
    ]
    folder = metrics.get("folder")
    if not isinstance(folder, Mapping) and inference_payload:
        folder = {
            "folder_accuracy": inference_payload.get("folder_accuracy", 0.0),
            "folder_correct": inference_payload.get("folder_correct_count", 0),
            "folder_count": inference_payload.get("evaluated_folder_count", 0),
        }
    if isinstance(folder, Mapping):
        lines.append(
            f"Folder Accuracy   = {float(folder.get('folder_accuracy', 0.0)) * 100:.4f}%  "
            f"({int(folder.get('folder_correct', 0))}/{int(folder.get('folder_count', 0))})"
        )
    baseline = metrics.get("baseline")
    if isinstance(baseline, Mapping):
        lines.append(f"PCA components    = {baseline['pca_components']}  fit = {baseline['fit_key'][:12]}")
    lines.extend(
        [
            f"Class Coverage    = {covered}/{len(classes)}",
            f"Macro F1          = {float(summary.get('macro_f1', 0.0)) * 100:.4f}%",
            f"Macro Recall      = {float(summary.get('macro_recall', 0.0)) * 100:.4f}%",
            SUMMARY_SEPARATOR,
        ]
    )
    if inference_payload:
        rows = inference_payload.get("rows") or []
        table = format_folder_table(rows, evaluate_enable=True) if rows else ""
        if table:
            lines.extend(["", table])
    return "\n".join(lines) + "\n"


def merge_level_test_inference_summary(inference_dir: Path, level_name: str) -> None:
    """合并评估指标与已发布的级联推理明细。"""
    test_result_dir = inference_dir.parent
    metrics_path = test_result_dir / METRICS_FILE_NAME
    samples_path = test_result_dir / TEST_SAMPLE_CSV_NAME
    summary_path = inference_dir / SUMMARY_JSON_NAME
    if not metrics_path.is_file() or not samples_path.is_file() or not summary_path.is_file():
        return
    metrics = read_json(metrics_path)
    inference = read_json(summary_path)
    input_dir = inference.get("input_dir")
    if (
        not input_dir or not inference.get("evaluation_enable")
        or inference.get("spectrum_total_count") != metrics.get("summary", {}).get("support")
    ):
        return
    with samples_path.open(encoding="utf-8", newline="") as file:
        evaluated = Counter(Path(row["path"]) for row in csv.DictReader(file))
    inferred = Counter(
        Path(input_dir) / row["folder"] / item["file"]
        for row in inference.get("rows", ()) if row.get("expected_in_model")
        for item in row.get("file_predictions", ())
    )
    if evaluated != inferred:
        return
    mode = CASCADE_MODE_DIR_NAME if test_result_dir.parent.name == CASCADE_MODE_DIR_NAME else "model"
    write_text_atomic(
        test_result_dir / SUMMARY_TEXT_NAME,
        build_result_summary(
            metrics, level_name, mode, inference_payload=inference
        ),
    )
    (inference_dir / SUMMARY_TEXT_NAME).unlink(missing_ok=True)
