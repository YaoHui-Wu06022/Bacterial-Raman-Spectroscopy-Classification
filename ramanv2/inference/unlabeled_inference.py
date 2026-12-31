"""实际样本推理：按日期现场仿射并输出每个样本文件夹的无标签预测。"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from ramanv2.data.arc_data import has_arc_data, read_arc_data
from ramanv2.common.file_ops import publish_directories, publish_directory, write_json
from ramanv2.data.naming import SPECIAL_FOLDER_NAMES
from ramanv2.common.paths import build_natural_key
from ramanv2.data.calibration.affine import analyze_date, build_corrected_folder
from ramanv2.data.datasets import DatasetSpec
from ramanv2.spectra.cosmic import FolderCosmicOptions
from ramanv2.data.folder_cosmic import (
    clean_spectrum_folder,
    read_spectrum_folder,
    write_spectrum_folder,
)
from ramanv2.inference.votes import aggregate_top1_votes

if TYPE_CHECKING:
    from ramanv2.inference.predictor import Predictor


INFERENCE_DATA_DIR_NAME = "inference_data"
UNLABELED_RESULT_DIR_NAME = "result"
RAW_DATA_DIR_NAME = "raw_data"
COSMIC_DATA_DIR_NAME = "cosmic_data"
SHIFT_DATA_DIR_NAME = "shift_data"
AFFINE_VALID_STATUSES = frozenset({"ready", "limited_replicates"})


def resolve_inference_data_root(dataset_dir: Path | str) -> Path:
    """返回数据集的 inference_data 根目录。"""
    return Path(dataset_dir).resolve() / INFERENCE_DATA_DIR_NAME


def list_inference_dates(dataset_dir: Path | str) -> list[Path]:
    """按自然序列出 inference_data 下的日期目录。"""
    root = resolve_inference_data_root(dataset_dir)
    if not root.is_dir():
        return []
    return sorted(
        (
            path
            for path in root.iterdir()
            if path.is_dir()
            and not path.name.startswith(".")
            and path.name != UNLABELED_RESULT_DIR_NAME
        ),
        key=lambda path: build_natural_key(path.name),
    )




def run_unlabeled_inference(
    experiment_dir: Path | str,
    date_dir: Path | str,
    *,
    predictor: Predictor | None = None,
    device: str | None = None,
    top_k: int = 3,
    dataset_spec: DatasetSpec | None = None,
) -> dict[str, Any]:
    """对 inference_data 的一个日期执行无标签实际推理。

    每个 CS 文件夹从 raw_data 或已有 cosmic_data 开始，生成 shift_data。
    日期级仿射由当天小球拟合，只接受 ready /
    limited_replicates。预测只读取 shift_data，文件夹结果取 top-1 多数票。
    仅发布预测成功的样本派生目录。全失败时将诊断写入 result/.failed/<日期>。
    """
    from ramanv2.common.device import resolve_device
    from ramanv2.data.runtime.input import InputPreprocessor
    from ramanv2.inference.predictor import load_predictor
    from ramanv2.inference.spectrum_input import build_inference_options

    source = Path(date_dir).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"推理日期目录不存在：{source}")
    input_dirs = _sample_input_dirs(source)
    if not input_dirs:
        raise RuntimeError(f"{source} 中没有含 .arc_data 的样本 raw_data 或 cosmic_data 目录")
    result_root = source.parent / UNLABELED_RESULT_DIR_NAME
    if predictor is None:
        predictor = load_predictor(experiment_dir, resolve_device(device))
    parent_labels = predictor.parent_labels

    cosmic_options = dataset_spec.cosmic_removal if dataset_spec is not None else FolderCosmicOptions()

    top_k = max(int(top_k), 1)
    options = build_inference_options(predictor.input_config)
    preprocessor = InputPreprocessor(predictor.input_spec, predictor.device)

    failed_dir = result_root / ".failed" / source.name
    result_root.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".inference_", dir=result_root) as workspace:
        temporary = Path(workspace) / UNLABELED_RESULT_DIR_NAME / source.name
        temporary.mkdir(parents=True)
        affine = analyze_date(source, temporary.parent)
        status = str(affine.get("status", ""))
        scale = affine.get("scale")
        offset = affine.get("offset")
        if status not in AFFINE_VALID_STATUSES or scale is None or offset is None:
            publish_directory(temporary, failed_dir)
            reason = "仿射参数缺失"
            if status not in AFFINE_VALID_STATUSES:
                reason = f"小球仿射未通过验收：{status or 'unknown'}"
            raise RuntimeError(f"{source.name} {reason}。详情见 {failed_dir / 'shift' / 'affine.json'}")

        staged_dirs: dict[Path, Path | None] = {}
        folder_reports = []
        for input_dir in input_dirs:
            folder = input_dir.parent
            # 单谱预处理从 <日期>/<样本>/shift_data 识别采集日。
            staged_folder = Path(workspace) / "samples" / source.name / folder.name
            derived_shift_dir = _build_folder_derived(
                input_dir,
                staged_folder,
                cosmic_options,
                float(scale),
                float(offset),
            )
            report = _predict_folder(
                folder,
                shift_dir=derived_shift_dir,
                predictor=predictor,
                preprocessor=preprocessor,
                options=options,
                top_k=top_k,
            )
            _write_folder_outputs(temporary / folder.name, report)
            if report["status"] == "ok":
                staged_dirs[folder / SHIFT_DATA_DIR_NAME] = derived_shift_dir
                if input_dir.name == RAW_DATA_DIR_NAME:
                    staged_dirs[folder / COSMIC_DATA_DIR_NAME] = staged_folder / COSMIC_DATA_DIR_NAME
            # 日期汇总保留投票结果，逐谱明细和失败原因只写入样本目录。
            folder_reports.append({k: v for k, v in report.items() if k not in ("rows", "failures")})
        succeeded = sum(report["status"] == "ok" for report in folder_reports)
        result_dir = result_root / source.name if succeeded else failed_dir
        summary = {
            "date": source.name,
            "experiment_dir": str(Path(experiment_dir).resolve()),
            "target_level": predictor.predict_level,
            "model_class_count": len(predictor.resolve_target_class_names()),
            "top_k": top_k,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "affine": {
                key: affine.get(key)
                for key in ("status", "scale", "offset", "valid_repeat_count", "errors")
            },
            "folder_count": len(folder_reports),
            "succeeded_folder_count": succeeded,
            "failed_folder_count": len(folder_reports) - succeeded,
            "result_dir": str(result_dir),
            "folders": folder_reports,
        }
        if parent_labels is not None:
            summary["mapped_parent_level"] = parent_labels.level_name
        _write_summary(temporary, summary)
        staged_dirs[result_dir] = temporary
        with publish_directories(staged_dirs):
            pass
    return summary


def _sample_input_dirs(date_dir: Path) -> list[Path]:
    """为每个样本选择有光谱的来源目录，优先使用 raw_data。"""
    result = []
    for path in sorted(date_dir.iterdir(), key=lambda item: build_natural_key(item.name)):
        if not path.is_dir() or path.name.startswith("."):
            continue
        if path.name in SPECIAL_FOLDER_NAMES or path.name == UNLABELED_RESULT_DIR_NAME:
            continue
        raw_dir = path / RAW_DATA_DIR_NAME
        cosmic_dir = path / COSMIC_DATA_DIR_NAME
        if has_arc_data(raw_dir):
            result.append(raw_dir)
        elif has_arc_data(cosmic_dir):
            result.append(cosmic_dir)
    return result


def _build_folder_derived(
    input_dir: Path,
    staged_folder: Path,
    cosmic_options: FolderCosmicOptions,
    scale: float,
    offset: float,
) -> Path:
    """在临时样本目录中按需生成 cosmic_data，再校准到 shift_data。"""
    cosmic_dir = input_dir
    if input_dir.name == RAW_DATA_DIR_NAME:
        spectrum_folder = read_spectrum_folder(input_dir, folder_key=staged_folder.name)
        cleaned, report = clean_spectrum_folder(spectrum_folder, cosmic_options)
        if report["status"] != "applied":
            raise RuntimeError(f"{staged_folder.name} 去宇宙射线未完成：{report['status']}")
        cosmic_dir = staged_folder / COSMIC_DATA_DIR_NAME
        write_spectrum_folder(spectrum_folder, cleaned, cosmic_dir)

    shift_dir = staged_folder / SHIFT_DATA_DIR_NAME
    shift_dir.mkdir(parents=True)
    build_corrected_folder(cosmic_dir, shift_dir, scale, offset)
    return shift_dir


def _predict_folder(
    folder: Path,
    *,
    shift_dir: Path,
    predictor: Predictor,
    preprocessor,
    options: dict[str, Any],
    top_k: int,
) -> dict[str, Any]:
    """推理一个样本文件夹的 shift_data 全部光谱，并聚合 top-1 多数票。"""
    from ramanv2.inference.predictor import predict_spectrum
    from ramanv2.inference.spectrum_input import list_spectrum_paths
    from ramanv2.data.preprocessing import preprocess_source_spectrum

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for path in list_spectrum_paths(shift_dir):
        try:
            wavenumbers, intensity = read_arc_data(path)
            output_axis, spectrum = preprocess_source_spectrum(path, wavenumbers, intensity, options)
            if output_axis is None or spectrum is None:
                raise ValueError("预处理未产生有效光谱")
            inputs = preprocessor.preprocess_intensity(spectrum)
            rows.append(predict_spectrum(predictor, inputs, path.name, top_k))
        except Exception as error:
            failures.append({"file": path.name, "error": str(error)})

    top_labels = [str(row["predictions"][0]["label"]) for row in rows]
    top_probabilities = [float(row["predictions"][0]["probability"]) for row in rows]

    def rank_votes(labels):
        """无标签推理先按票数排序，平票依次比较平均概率和标签名。"""
        votes = aggregate_top1_votes(labels, top_probabilities)
        return sorted(votes, key=lambda item: (-item[1], -item[2], item[0]))

    ranked = rank_votes(top_labels)
    predicted_label, majority_count, _ = ranked[0] if ranked else ("", 0, 0.0)
    total_count = len(rows)
    report = {
        "folder": folder.name,
        "status": "ok" if rows else "failed",
        "predicted_label": predicted_label,
        "majority_count": majority_count,
        "total_count": total_count,
        "failed_count": len(failures),
        "majority_ratio": majority_count / total_count if total_count else 0.0,
        "mean_top1_probability": sum(top_probabilities) / total_count if total_count else 0.0,
        "label_votes": [
            {"label": label, "count": count, "mean_probability": mean}
            for label, count, mean in ranked
        ],
        "rows": rows,
        "failures": failures,
    }
    if predictor.parent_labels is not None:
        parent_ranked = rank_votes([row["parent_label"] for row in rows])
        report["parent_vote"] = {
            "predicted_label": parent_ranked[0][0] if parent_ranked else "",
            "majority_count": parent_ranked[0][1] if parent_ranked else 0,
            "label_votes": [{"label": label, "count": count} for label, count, _ in parent_ranked],
        }
    return report


def _write_folder_outputs(folder_dir: Path, report: dict[str, Any]) -> None:
    """写入一个 CS 文件夹的逐谱预测与可读摘要。"""
    folder_dir.mkdir(parents=True, exist_ok=True)
    max_count = max(
        (len(row["predictions"]) for row in report["rows"]),
        default=0,
    )
    header = ["file", "status", "error"]
    for index in range(max_count):
        header.extend([f"top{index + 1}_label", f"top{index + 1}_probability"])
    parent_vote = report.get("parent_vote")
    if parent_vote is not None:
        header.append("top1_parent_label")
    with (folder_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for row in report["rows"]:
            values = [row["file"], "ok", ""]
            for prediction in row["predictions"]:
                values.extend([prediction["label"], f"{prediction['probability']:.6f}"])
            missing = len(header) - len(values) - int(parent_vote is not None)
            values.extend([""] * missing)
            if parent_vote is not None:
                values.append(row["parent_label"])
            writer.writerow(values)
        for failure in report["failures"]:
            values = [failure["file"], "failed", failure["error"]]
            values.extend([""] * (len(header) - len(values)))
            writer.writerow(values)
    lines = [
        "样本文件夹推理结果",
        f"folder = {report['folder']}",
        f"status = {report['status']}",
        f"predicted_label = {report['predicted_label']}",
        f"majority = {report['majority_count']}/{report['total_count']}",
        f"majority_ratio = {report['majority_ratio'] * 100:.2f}%",
        f"mean_top1_probability = {report['mean_top1_probability'] * 100:.2f}%",
        f"failed_spectra = {report['failed_count']}",
        "",
        "label votes:",
    ]
    lines.extend(
        f"  {item['label']}: {item['count']}  "
        f"(mean p={item['mean_probability'] * 100:.2f}%)"
        for item in report["label_votes"]
    )
    if parent_vote is not None:
        lines.extend(["", f"parent_predicted_label = {parent_vote['predicted_label']}"])
        lines.extend(f"  {item['label']}: {item['count']}" for item in parent_vote["label_votes"])
    (folder_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_summary(result_dir: Path, summary: dict[str, Any]) -> None:
    """写入日期级汇总 JSON、CSV 和文本。"""
    write_json(result_dir / "summary.json", summary)
    columns = [
        "folder",
        "status",
        "predicted_label",
        "majority_count",
        "total_count",
        "majority_ratio",
        "mean_top1_probability",
        "failed_count",
    ]
    parent_enable = "mapped_parent_level" in summary
    if parent_enable:
        columns.extend(["parent_predicted_label", "parent_majority_count"])
    with (result_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for folder in summary["folders"]:
            if parent_enable:
                vote = folder["parent_vote"]
                folder = {
                    **folder,
                    "parent_predicted_label": vote["predicted_label"],
                    "parent_majority_count": vote["majority_count"],
                }
            writer.writerow(folder)
    affine = summary["affine"]
    lines = [
        "实际样本推理汇总",
        f"date = {summary['date']}",
        f"experiment_dir = {summary['experiment_dir']}",
        f"target_level = {summary['target_level']}",
        f"model_class_count = {summary['model_class_count']}",
        f"affine_status = {affine.get('status')}",
        f"affine_scale = {affine.get('scale')}",
        f"affine_offset = {affine.get('offset')}",
        f"folders = {summary['folder_count']}",
        f"succeeded_folders = {summary['succeeded_folder_count']}",
        f"failed_folders = {summary['failed_folder_count']}",
        "",
        f"{'folder':<20}{'status':<10}{'predicted_label':<28}"
        f"{'majority':>10}{'total':>8}{'mean_p':>10}{'failed':>8}",
    ]
    for folder in summary["folders"]:
        lines.append(
            f"{folder['folder']:<20}{folder['status']:<10}"
            f"{folder['predicted_label']:<28}"
            f"{folder['majority_count']:>10}{folder['total_count']:>8}"
            f"{folder['mean_top1_probability'] * 100:>9.2f}%"
            f"{folder['failed_count']:>8}"
        )
    (result_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


__all__ = [
    "UNLABELED_RESULT_DIR_NAME",
    "INFERENCE_DATA_DIR_NAME",
    "list_inference_dates",
    "resolve_inference_data_root",
    "run_unlabeled_inference",
]
