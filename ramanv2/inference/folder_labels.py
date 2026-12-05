"""测试文件夹预期标签解析与文件夹级统计。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Mapping

from ramanv2.data.naming import parse_folder_prefix
from ramanv2.data.hierarchy_spec import build_class_prefix_map
from ramanv2.inference.votes import aggregate_top1_votes


def build_test_input_selection(
    folder_names: list[str],
    meta: Mapping[str, Any],
    level_name: str,
    class_names: list[str],
) -> tuple[set[str], list[dict[str, str | bool]]]:
    """按目标层标签空间筛选可推理的测试文件夹。"""
    labels_by_prefix = build_class_prefix_map(meta)
    model_labels = set(class_names)
    selected_names = set()
    rows = []
    for folder_name in folder_names:
        species_prefix = parse_folder_prefix(folder_name, uppercase_enable=True)
        # 优先采用完整类名，日期和编号等后缀只通过精确前缀匹配处理。
        if folder_name in model_labels:
            expected_label = folder_name
        else:
            expected_label = labels_by_prefix.get(folder_name.upper()) or labels_by_prefix.get(species_prefix)
        expected_in_model = expected_label in model_labels
        if expected_in_model:
            selected_names.add(folder_name)
        rows.append(
            {
                "folder": folder_name,
                "species_prefix": species_prefix,
                "target_level": level_name,
                "expected_label": expected_label or "",
                "expected_in_model": expected_in_model,
                "selected": folder_name in selected_names,
                "reason": "selected" if expected_in_model else "unknown_label",
            }
        )
    return selected_names, rows


def build_test_folder_labels(
    folder_names: list[str],
    meta: Mapping[str, Any],
    level_name: str,
    class_names: list[str],
) -> tuple[dict[str, int], list[dict[str, str | bool]]]:
    """把扁平测试文件夹名映射到目标层全局类别索引，无法归属时记为 ``-1``。

    独立测试集目录不带属名层，标签只能从文件夹前缀反查。返回的索引与
    ``class_names`` 的位置一一对应，可直接作为评估真值。
    """
    position = {str(name): index for index, name in enumerate(class_names)}
    _, rows = build_test_input_selection(folder_names, meta, level_name, class_names)
    labels = {
        str(row["folder"]): position.get(str(row["expected_label"]), -1)
        for row in rows
    }
    return labels, rows


def build_folder_summary(
    folder_name: str,
    expected_label: str | None,
    class_names: Sequence[str],
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    """汇总文件夹投票，直接取票数最多的标签作为文件夹输出。"""
    votes = aggregate_top1_votes([str(item["top1_label"]) for item in predictions])
    majority_label, majority_count, _ = max(votes, key=lambda item: item[1]) if votes else ("unknown", 0, 0.0)
    total_count = len(predictions)
    expected_in_model = expected_label in set(class_names)
    correct_count = (
        sum(item["top1_label"] == expected_label for item in predictions)
        if expected_in_model
        else 0
    )
    return {
        "folder": folder_name,
        "expected_label": expected_label or "unknown",
        "expected_in_model": bool(expected_in_model),
        "predicted_label": majority_label,
        "majority_count": int(majority_count),
        "total_count": total_count,
        "correct_count": int(correct_count),
        "correct_ratio": correct_count / total_count if total_count else 0.0,
        "folder_correct": bool(expected_in_model and majority_label == expected_label),
    }


def compute_folder_metrics(
    folders: list[str],
    truth: list[int],
    predictions: list[int],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """按文件夹汇总逐谱的 Top-1 标签，保留各文件夹的票选结果。"""
    predictions_by_folder: dict[str, list[dict[str, str]]] = {}
    truth_by_folder: dict[str, int] = {}
    for folder, expected, predicted in zip(folders, truth, predictions):
        predictions_by_folder.setdefault(folder, []).append(
            {"top1_label": class_names[int(predicted)]}
        )
        truth_by_folder.setdefault(folder, int(expected))
    rows = [
        build_folder_summary(folder, class_names[truth_by_folder[folder]], class_names, votes)
        for folder, votes in predictions_by_folder.items()
    ]
    correct = sum(row["folder_correct"] for row in rows)
    return {
        "folder_count": len(rows),
        "folder_correct": correct,
        "folder_accuracy": correct / len(rows) if rows else 0.0,
        "rows": rows,
    }
