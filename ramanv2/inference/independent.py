"""test 文件夹独立推理的完整编排入口。"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ramanv2.data.builders.freshness import validate_processed_dir
from ramanv2.data.runtime.input import InputPreprocessor
from ramanv2.common.device import resolve_device
from ramanv2.common.file_ops import stage_directory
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
from ramanv2.spectra.axis import expected_wavenumbers
from ramanv2.inference.spectrum_input import (
    build_inference_options,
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
    if predictor is None:
        predictor = load_predictor(source_dir, resolve_device(device))
    preprocessor = InputPreprocessor(predictor.input_spec, predictor.device)
    test_dir = _resolve_test_dir(predictor, input_dir)
    validate_processed_dir(test_dir)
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
        seed = load_run_snapshot(predictor.experiment_dir).execution.seed
    expected = {row["folder"]: row["expected_label"] or None for row in selection_rows}
    target_dir = output_dir or predictor.run_dir / TEST_RESULT_DIR_NAME / INFERENCE_RESULT_DIR_NAME
    train_mean_bank = _build_train_mean_bank(predictor) if plot_train_mean_enable else {}
    options = build_inference_options(predictor.input_config)
    rows = []
    with stage_directory(target_dir) as temp_dir:
        write_input_selection(temp_dir / "input_selection.csv", selection_rows)
        for folder in input_dirs:
            items = [(path.name, path) for path in list_spectrum_paths(folder)]
            selected = sample_folder_spectra(items, sample_limit, seed=seed, folder_name=folder.name)
            if selected:
                rows.append(_run_single_folder(
                    folder.name, selected, temp_dir, predictor, preprocessor,
                    expected.get(folder.name) if evaluate_enable else None,
                    top_k, train_mean_bank, options,
                ))
        summary = write_summary_report(temp_dir / SUMMARY_TEXT_NAME, rows, evaluate_enable)
        parent_rows = [row["parent_vote"] for row in rows if "parent_vote" in row]
        if parent_rows:
            summary["mapped_parent"] = write_summary_report(
                temp_dir / "mapped_parent_summary.txt", parent_rows, evaluate_enable
            )
        summary["input_dir"] = str(test_dir)
        write_summary_json(temp_dir / SUMMARY_JSON_NAME, summary)
    print(f"[Saved] inference results -> {target_dir}")
    return target_dir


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
    preprocessor: InputPreprocessor,
    expected_label: str | None,
    top_k: int,
    train_mean_bank: dict[str, np.ndarray],
    preprocess_options: dict[str, object],
) -> dict[str, Any]:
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
    class_names = predictor.resolve_target_class_names()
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
    evaluation_row = row if row["expected_in_model"] else None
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


def _build_train_mean_bank(predictor: Predictor) -> dict[str, np.ndarray]:
    """训练均谱只绘制归一化主通道，无需逐谱计算平滑和导数。"""
    main_spec = replace(predictor.input_spec, in_channels=1, smooth_enable=False, d1_enable=False)
    preprocessor = InputPreprocessor(main_spec, predictor.device)
    selection = resolve_selection(predictor.dataset_id, predictor.profile_id)
    train_dir = selection.dataset_dir / selection.profile.root_train_clean
    if not train_dir.is_dir():
        raise FileNotFoundError(f"训练目录不存在：{train_dir}")
    paths_by_label: dict[str, list[Path]] = defaultdict(list)
    index = DatasetIndex(
        train_dir,
        hierarchy=resolve_hierarchy_from_meta(predictor.meta),
        load_intensity_enable=False,
    )
    for sample_index, spectrum_path in enumerate(index.samples):
        label = index.get_level_key(sample_index, predictor.predict_level)
        if label is not None:
            paths_by_label[label].append(spectrum_path)
    # CUDA 批量归一化会改变舍入。仍按单谱归一化，每类只回传一次，再按原顺序求均值。
    means = {}
    for label, paths in paths_by_label.items():
        values = [
            preprocess_spectrum_path(path, preprocessor, predictor.input_config.bad_bands)[0, 0]
            for path in paths
        ]
        means[label] = torch.stack(values).cpu().numpy().mean(axis=0)
    return means


__all__ = ["run_independent_inference"]
