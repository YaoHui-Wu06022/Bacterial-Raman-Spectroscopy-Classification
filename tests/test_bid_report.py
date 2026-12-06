"""BID 论文风格混淆矩阵与 8 类经验用药 mapped_parent 报告单元测试。"""

from __future__ import annotations

import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ramanv2.bid.report import (
    BID_CONFUSION_STYLE,
    BID_TREATMENT_LEVEL_NAME,
    _aggregate_treatment_matrix,
    _format_species_label,
    build_bid_parent_labels,
    write_bid_confusion_matrix,
    write_bid_mapped_parent_report,
)
from ramanv2.common.file_ops import read_json, write_json
from ramanv2.evaluation.metrics_report import MAPPED_PARENT_DIR_NAME
from ramanv2.experiments.run_context import (
    CONFUSION_MATRIX_FILE_NAME,
    METRICS_FILE_NAME,
    TEST_SAMPLE_CSV_NAME,
)


def _create_synthetic_bid_result(result_dir: Path, *, sample_csv_name: str) -> list[str]:
    """构造 30 类 BID 评估目录，包含 1 条同组误判和 1 条跨组误判。"""
    class_names = sorted(name for band in BID_CONFUSION_STYLE.bands for name in band.classes)
    count = len(class_names)
    matrix = np.zeros((count, count), dtype=int)
    rows: list[dict[str, object]] = []

    mrsa1_id = class_names.index("MRSA 1")
    mrsa2_id = class_names.index("MRSA 2")
    ecoli1_id = class_names.index("E. coli 1")

    for class_id, name in enumerate(class_names):
        for idx in range(10):
            pred = class_id
            if class_id == mrsa1_id and idx == 0:
                pred = mrsa2_id  # 同组（Vancomycin 内）误判
            elif class_id == mrsa1_id and idx == 1:
                pred = ecoli1_id  # 跨组（Vancomycin -> Meropenem）误判
            matrix[class_id, pred] += 1
            rows.append(
                {
                    "path": f"/root/dataset/bacteriaID/test/{name}/s{idx:03d}.arc_data",
                    "label_true": class_id,
                    "label_pred": pred,
                }
            )

    result_dir.mkdir(parents=True, exist_ok=True)
    with (result_dir / sample_csv_name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["path", "label_true", "label_pred"])
        writer.writeheader()
        writer.writerows(rows)

    write_json(
        result_dir / METRICS_FILE_NAME,
        {
            "summary": {
                "accuracy": float(np.trace(matrix) / matrix.sum()),
                "macro_f1": 0.99,
                "macro_recall": 0.99,
                "support": int(matrix.sum()),
            },
            "classes": [
                {
                    "name": name,
                    "precision": 1.0,
                    "recall": float(matrix[idx, idx] / matrix[idx].sum()),
                    "f1_score": 1.0,
                    "support": int(matrix[idx].sum()),
                }
                for idx, name in enumerate(class_names)
            ],
            "matrix": matrix.tolist(),
        },
    )
    return class_names


def test_bid_parent_labels_and_species_formatting() -> None:
    """验证 30 类到 8 类用药组映射与生物学斜体排版规则。"""
    alphabetical = sorted(name for band in BID_CONFUSION_STYLE.bands for name in band.classes)
    parent = build_bid_parent_labels(alphabetical)
    assert parent.level_name == BID_TREATMENT_LEVEL_NAME
    assert parent.class_names == (
        "Vancomycin",
        "Ceftriaxone",
        "Penicillin",
        "Daptomycin",
        "Meropenem",
        "Ciprofloxacin",
        "TZP",
        "Caspofungin",
    )
    assert len(parent.child_to_parent) == 30
    assert parent.class_names[parent.child_to_parent[alphabetical.index("MRSA 1")]] == "Vancomycin"
    assert parent.class_names[parent.child_to_parent[alphabetical.index("E. coli 1")]] == "Meropenem"
    assert parent.class_names[parent.child_to_parent[alphabetical.index("C. albicans")]] == "Caspofungin"

    with pytest.raises(ValueError):
        build_bid_parent_labels(alphabetical[:-1])

    assert _format_species_label("MRSA 1") == "MRSA 1"
    assert _format_species_label("Group A Strep") == r"Group A $\mathbfit{Strep.}$"
    assert _format_species_label("E. coli 1") == r"$\mathbfit{E.\ coli}$ 1"
    assert _format_species_label("C. albicans") == r"$\mathbfit{C.\ albicans}$"


def test_bid_mapped_parent_and_paper_confusion_matrix(tmp_path: Path) -> None:
    """验证 BID mapped_parent 统计、文件夹投票与带右上角插图 b 的混淆矩阵生成。"""
    test_result = tmp_path / "test_result"
    _create_synthetic_bid_result(test_result, sample_csv_name=TEST_SAMPLE_CSV_NAME)

    parent_dir = write_bid_mapped_parent_report(test_result, is_test_enable=True)
    assert parent_dir == test_result / MAPPED_PARENT_DIR_NAME
    assert (parent_dir / METRICS_FILE_NAME).is_file()
    assert (parent_dir / TEST_SAMPLE_CSV_NAME).is_file()
    assert (parent_dir / "summary.txt").is_file()
    assert (parent_dir / CONFUSION_MATRIX_FILE_NAME).is_file()

    parent_metrics = read_json(parent_dir / METRICS_FILE_NAME)
    assert parent_metrics["level_name"] == BID_TREATMENT_LEVEL_NAME
    assert parent_metrics["leaf_errors"] == {"within_parent": 1, "cross_parent": 1}
    assert parent_metrics["summary"]["support"] == 300
    assert parent_metrics["summary"]["accuracy"] == pytest.approx(299 / 300)
    assert parent_metrics["folder"]["folder_count"] == 30
    assert parent_metrics["folder"]["folder_correct"] == 30

    # 验证主图（含右上角 8 类插图 b）与不含插图模式均能正常输出。
    main_fig = write_bid_confusion_matrix(test_result)
    assert main_fig.is_file() and main_fig.stat().st_size > 10_000

    no_inset_style = replace(BID_CONFUSION_STYLE, include_treatment_inset_enable=False)
    no_inset_fig = write_bid_confusion_matrix(test_result, style=no_inset_style)
    assert no_inset_fig.is_file() and no_inset_fig.stat().st_size > 10_000

    # 验证 30x30 聚合到 8x8 矩阵与 mapped_parent 矩阵严格相等。
    raw = read_json(test_result / METRICS_FILE_NAME)
    names = [item["name"] for item in raw["classes"]]
    order = [name for band in BID_CONFUSION_STYLE.bands for name in band.classes]
    idx = [names.index(name) for name in order]
    ordered = np.asarray(raw["matrix"], dtype=np.int64)[np.ix_(idx, idx)]
    aggregated = _aggregate_treatment_matrix(ordered, BID_CONFUSION_STYLE)
    assert np.array_equal(aggregated, np.asarray(parent_metrics["matrix"], dtype=np.int64))

    # 验证验证集（val_eval_results.csv）也能生成 mapped_parent 且不包含文件夹字段。
    val_result = tmp_path / "val_result"
    _create_synthetic_bid_result(val_result, sample_csv_name="val_eval_results.csv")
    val_parent = write_bid_mapped_parent_report(val_result, is_test_enable=False)
    val_parent_metrics = read_json(val_parent / METRICS_FILE_NAME)
    assert "folder" not in val_parent_metrics
    assert val_parent_metrics["leaf_errors"] == {"within_parent": 1, "cross_parent": 1}
