"""分类任务的通用指标计算。"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def compute_classification_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
    labels: range | list[int],
) -> dict[str, float]:
    """计算 accuracy、macro-F1 和 macro recall。"""
    targets = np.asarray(targets)
    predictions = np.asarray(predictions)
    if targets.size == 0 or predictions.size == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0, "macro_recall": 0.0}
    # 两个宏平均指标共用一次类别计数，未出现的指定类别仍按 0 计入。
    _, recall, f1, _ = precision_recall_fscore_support(
        targets, predictions, average="macro", labels=list(labels), zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1),
        "macro_recall": float(recall),
    }
