"""test 文件夹独立推理的完整编排入口。"""

from __future__ import annotations

import csv
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import torch

from ramanv2.core.config import DEFAULT_BUILD_CONFIG
from ramanv2.core.input_spec import build_preprocess_kwargs
from ramanv2.data.runtime.input import InputPreprocessor
from ramanv2.common.device import resolve_device
from ramanv2.common.file_ops import publish_directory
from ramanv2.experiments.run_context import (
    INFERENCE_RESULT_DIR_NAME,
    TEST_RESULT_DIR_NAME,
)
from ramanv2.data.hierarchy_spec import resolve_hierarchy_from_meta
from ramanv2.experiments.snapshot import load_run_snapshot
from ramanv2.data.runtime.index import DatasetIndex
from ramanv2.data.profiles import resolve_selection
from ramanv2.inference.folder_report import (
    plot_folder_spectra,
    write_file_report,
    write_summary_json,
    write_summary_report,
)
from ramanv2.inference.predictor import Predictor, load_predictor, predict_spectrum
from ramanv2.spectra.axis import build_wn_ref, expected_wavenumbers
from ramanv2.inference.spectrum_input import (
    list_spectrum_paths,
    preprocess_spectrum_path,
    resolve_input_dirs,
    sample_folder_spectra,
    INFERENCE_SAMPLES_PER_FOLDER,
)
from ramanv2.inference.folder_labels import (
    build_folder_summary,
    build_test_input_selection,
)


SUMMARY_TEXT_NAME = "summary.txt"
SUMMARY_JSON_NAME = "summary.json"
SPECTRA_FIGURE_NAME = "spectra.png"


def run_independent_inference(
    source_dir: Path | str,
    level_name: int | str | None = None,
    *,
    predictor: Predictor | None = None,
    input_dir: Path | str | None = None,
    one_dir: Path | str | None = None,
    top_k: int = 3,
    device: torch.device | str | None = None,
    evaluate_enable: bool = True,
    plot_train_mean_enable: bool = False,
    sample_limit: int | None = INFERENCE_SAMPLES_PER_FOLDER,
    seed: int | None = None,
    output_dir: Path | None = None,
) -> Path:
    """运行单模型的独立样本推理并发布 `inference_result/`。

    每个文件夹按 cell 分组随机抽取最多 ``INFERENCE_SAMPLES_PER_FOLDER`` 条，
    同一 cell 至多一条。
    """
    target_device = predictor.device if predictor is not None else resolve_device(device)
    if predictor is None:
        predictor = load_predictor(source_dir, target_device, level_name)
    preprocessor = InputPreprocessor(predictor.input_spec, target_device)
    test_dir = _resolve_test_dir(predictor, input_dir)
    input_dirs = resolve_input_dirs(test_dir, one_dir)
    available_names = [path.name for path in input_dirs]
    selected_names, selection_rows = build_test_input_selection(
        available_names,
        predictor.meta,
        predictor.predict_level,
        predictor.resolve_target_class_names(),
    )
    if not evaluate_enable:
        selected_names = set(available_names)
        for row in selection_rows:
            if not row["selected"]:
                row["selected"] = True
                row["reason"] = "evaluation_disabled"
    input_dirs = [path for path in input_dirs if path.name in selected_names]
    if not selected_names:
        raise FileNotFoundError(f"没有属于当前模型标签空间的推理文件夹：{test_dir}")
    if seed is None:
        seed = load_run_snapshot(predictor.experiment_dir).config.execution.seed
    expected_by_folder = {
        str(row["folder"]): (str(row["expected_label"]) if row.get("expected_label") else None)
        for row in selection_rows
    }
    target_dir = output_dir or predictor.run_dir / TEST_RESULT_DIR_NAME / INFERENCE_RESULT_DIR_NAME
    temp_dir = target_dir.parent / f".{target_dir.name}_building_{uuid4().hex[:8]}"
    temp_dir.mkdir(parents=True)
    try:
        write_input_selection(temp_dir / "input_selection.csv", selection_rows)
        rows = _run_folder_predictions(
            input_dirs,
            temp_dir,
            predictor,
            preprocessor,
            top_k,
            evaluate_enable,
            plot_train_mean_enable,
            expected_by_folder,
            sample_limit,
            seed,
        )
        summary = write_summary_report(temp_dir / SUMMARY_TEXT_NAME, rows, evaluate_enable)
        parent_rows = [row["parent_vote"] for row in rows if "parent_vote" in row]
        if parent_rows:
            summary["mapped_parent"] = write_summary_report(
                temp_dir / "mapped_parent_summary.txt", parent_rows, evaluate_enable
            )
        summary["input_dir"] = str(test_dir)
        write_summary_json(temp_dir / SUMMARY_JSON_NAME, summary)
        publish_directory(temp_dir, target_dir)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    print(f"[Saved] inference results -> {target_dir}")
    return target_dir


def _run_folder_predictions(
    input_dirs: list[Path],
    output_dir: Path,
    predictor: Predictor,
    preprocessor,
    top_k: int,
    evaluate_enable: bool,
    plot_train_mean_enable: bool,
    expected_by_folder: dict[str, str | None],
    sample_limit: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    """遍历所有输入文件夹，写入逐谱结果并返回有效汇总行。"""
    train_mean_bank = (
        _build_train_mean_bank(predictor, preprocessor)
        if plot_train_mean_enable
        else {}
    )
    class_names = predictor.resolve_target_class_names()
    rows: list[dict[str, Any]] = []
    options = build_preprocess_kwargs(
        predictor.input_config, DEFAULT_BUILD_CONFIG, build_wn_ref(
            predictor.input_config.cut_min, predictor.input_config.cut_max, predictor.input_config.target_points,
        ),
    )
    for folder in input_dirs:
        folder_name = folder.name
        spectrum_items = [(path.name, path) for path in list_spectrum_paths(folder)]
        row = _run_single_folder(
            folder_name,
            sample_folder_spectra(spectrum_items, sample_limit, seed=seed, folder_name=folder_name),
            output_dir,
            predictor,
            preprocessor,
            class_names,
            expected_by_folder.get(folder_name) if evaluate_enable else None,
            evaluate_enable,
            top_k,
            train_mean_bank,
            options,
        )
        if row is not None:
            rows.append(row)
    return rows


def write_input_selection(output_path: Path, rows: list[dict[str, str | bool]]) -> None:
    """写入测试文件夹的标签匹配与筛选结果，供于追溯。"""
    fields = (
        "folder",
        "species_prefix",
        "target_level",
        "expected_label",
        "expected_in_model",
        "selected",
        "reason",
    )
    with output_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _run_single_folder(
    folder_name: str,
    spectrum_items: list[tuple[str, Path]],
    output_dir: Path,
    predictor: Predictor,
    preprocessor,
    class_names: list[str],
    expected_label: str | None,
    evaluate_enable: bool,
    top_k: int,
    train_mean_bank: dict[str, np.ndarray],
    preprocess_options: dict[str, object],
) -> dict[str, Any] | None:
    """预测一个文件夹的全部光谱，并保存文本和对照图。"""
    predictions: list[dict[str, Any]] = []
    signals: list[np.ndarray] = []
    for file_name, spectrum_path in spectrum_items:
        inputs = preprocess_spectrum_path(
            spectrum_path, preprocessor, predictor.input_config.bad_bands,
            preprocess_options=preprocess_options,
        )
        prediction = predict_spectrum(predictor, inputs, file_name, top_k)
        prediction["top1_label"] = prediction["predictions"][0]["label"]
        predictions.append(prediction)
        signals.append(inputs[0, 0].detach().cpu().numpy().astype(np.float32, copy=False))
    if not predictions:
        return None
    row = build_folder_summary(folder_name, expected_label, class_names, predictions)
    if (parent_labels := predictor.parent_labels) is not None:
        expected_parent = None
        if expected_label in class_names:
            parent_id = parent_labels.child_to_parent[class_names.index(expected_label)]
            expected_parent = parent_labels.class_names[parent_id]
        row["parent_vote"] = build_folder_summary(
            folder_name,
            expected_parent,
            parent_labels.class_names,
            [{"top1_label": item["parent_label"]} for item in predictions],
        )
    row["file_predictions"] = predictions
    folder_output_dir = output_dir / folder_name
    folder_output_dir.mkdir(parents=True)
    evaluation_row = row if evaluate_enable and row["expected_in_model"] else None
    write_file_report(
        folder_output_dir / f"{folder_name}_file.txt",
        folder_name,
        predictions,
        evaluation_row,
    )
    values = np.stack(signals, axis=0)
    wavenumbers = expected_wavenumbers(predictor.input_config)
    if wavenumbers.size != values.shape[1]:
        raise ValueError("推理绘图轴长度与模型输入不一致")
    plot_folder_spectra(
        folder_output_dir / SPECTRA_FIGURE_NAME,
        folder_name,
        values,
        wavenumbers,
        predictor.input_config.bad_bands,
        row["expected_label"] if evaluation_row is not None else None,
        row["predicted_label"],
        train_mean_bank,
    )
    return row


def _resolve_test_dir(predictor: Predictor, input_dir: Path | str | None) -> Path:
    """缺省优先用已预处理测试集，只有原始测试目录时现场预处理。"""
    if input_dir is not None:
        return Path(input_dir).resolve()
    selection = resolve_selection(predictor.dataset_id, predictor.profile_id)
    test_dir = selection.dataset_dir / selection.profile.root_test
    return test_dir if test_dir.is_dir() else selection.test_root


def _build_train_mean_bank(predictor: Predictor, preprocessor) -> dict[str, np.ndarray]:
    """按目标层级汇总训练集每个类别的均值输入谱。"""
    selection = resolve_selection(predictor.dataset_id, predictor.profile_id)
    train_dir = selection.dataset_dir / selection.profile.root_train_clean
    if not train_dir.is_dir():
        raise FileNotFoundError(f"训练目录不存在：{train_dir}")
    values_by_label: dict[str, list[np.ndarray]] = defaultdict(list)
    index = DatasetIndex(
        train_dir,
        hierarchy=resolve_hierarchy_from_meta(predictor.meta),
        load_intensity_enable=False,
    )
    for sample_index, spectrum_path in enumerate(index.samples):
        label = index.get_level_key(sample_index, predictor.predict_level)
        if label is None:
            continue
        inputs = preprocess_spectrum_path(
            Path(spectrum_path),
            preprocessor,
            predictor.input_config.bad_bands,
        )
        values_by_label[label].append(
            inputs[0, 0].detach().cpu().numpy().astype(np.float32, copy=False)
        )
    return {
        label: np.mean(np.stack(values, axis=0), axis=0)
        for label, values in values_by_label.items()
        if values
    }


__all__ = ["run_independent_inference"]
