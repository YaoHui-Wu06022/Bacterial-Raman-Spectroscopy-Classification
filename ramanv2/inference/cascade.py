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
from ramanv2.experiments.run_manifest import load_hierarchy_meta
from ramanv2.common.paths import find_ancestor_dir
from ramanv2.experiments.run_context import (
    CASCADE_MODE_DIR_NAME,
    HIERARCHY_META_FILE_NAME,
    INFERENCE_RESULT_DIR_NAME,
    LEVEL_SUMMARY_DIR_NAME,
    TEST_RESULT_DIR_NAME,
)
from ramanv2.data.hierarchy_spec import resolve_hierarchy_from_meta
from ramanv2.experiments.snapshot import load_run_snapshot
from ramanv2.data.runtime.index import DatasetIndex
from ramanv2.data.profiles import resolve_selection
from ramanv2.inference.cascade_report import (
    plot_folder_spectra,
    write_file_report,
    write_summary_json,
    write_summary_report,
)
from ramanv2.inference.predictor import Predictor, load_predictor, predict_spectrum
from ramanv2.experiments.run_manifest import entry_model_exists, has_model_path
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
    level_name: int | str,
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
    """运行层级级联样本推理并发布 `inference_result/` 产物目录。

    每个文件夹按 cell 分组随机抽取最多 ``INFERENCE_SAMPLES_PER_FOLDER`` 条，
    同一 cell 至多一条。
    """
    target_device = predictor.device if predictor is not None else resolve_device(device)
    if predictor is None:
        experiment_dir = find_ancestor_dir(source_dir, HIERARCHY_META_FILE_NAME)
        predictor = load_predictor(experiment_dir, target_device, level_name)
    elif predictor.run_dir is not None:
        raise ValueError("inference_result 只记录级联预测，请从实验根加载模型")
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
    target_dir = output_dir if output_dir is not None else _resolve_result_dir(predictor)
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
        summary["input_dir"] = str(test_dir)
        write_summary_json(temp_dir / SUMMARY_JSON_NAME, summary)
        publish_directory(temp_dir, target_dir)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    print(f"[Saved] cascade inference results -> {target_dir}")
    return target_dir


def run_experiment_inference(
    source_dir: Path | str,
    input_dir: Path | str,
    levels: tuple[str, ...] = ("level_1", "level_2"),
    *,
    device: torch.device | str | None = None,
    seed: int | None = 42,
    sample_limit: int | None = INFERENCE_SAMPLES_PER_FOLDER,
    result_dirs: dict[str, Path] | None = None,
) -> dict[str, Path]:
    """按层级生成级联 inference_result；跳过未训练完整的层级。"""
    experiment_dir = find_ancestor_dir(source_dir, HIERARCHY_META_FILE_NAME)
    meta = load_hierarchy_meta(experiment_dir / HIERARCHY_META_FILE_NAME)
    if meta is None:
        raise FileNotFoundError(f"缺少 {HIERARCHY_META_FILE_NAME}：{experiment_dir}")
    test_dir = Path(input_dir).resolve()
    if not test_dir.is_dir():
        raise FileNotFoundError(f"测试目录不存在：{test_dir}")
    head_names = tuple(meta.get("head_names") or [])
    results: dict[str, Path] = {}
    for level_name in levels:
        if level_name not in head_names:
            print(f"[Inference] 跳过 {level_name}：实验未训练该层级")
            continue
        level_index = head_names.index(level_name)
        global_entry = (meta.get("level_models") or {}).get(level_name)
        prerequisites = () if has_model_path(global_entry) else head_names[:level_index]
        if any(
            not _level_models_ready(meta, experiment_dir, prerequisite)
            for prerequisite in prerequisites
        ):
            print(f"[Inference] 跳过 {level_name}：上级模型未就绪")
            continue
        if not _level_models_ready(meta, experiment_dir, level_name):
            print(f"[Inference] 跳过 {level_name}：模型槽位未补齐")
            continue
        if _is_direct_pass_level(meta, level_name):
            print(f"[Inference] 跳过 {level_name}：单类层级直通，无模型产物")
            continue
        results[level_name] = run_independent_inference(
            experiment_dir,
            level_name,
            input_dir=test_dir,
            device=device,
            sample_limit=sample_limit,
            seed=seed,
            output_dir=(result_dirs or {}).get(level_name),
        )
    return results


def _level_models_ready(
    meta: dict[str, Any],
    experiment_dir: Path,
    level_name: str,
) -> bool:
    """判断一个层级的全局模型或全部多子类父模型是否已落盘。"""
    global_entry = (meta.get("level_models") or {}).get(level_name)
    if has_model_path(global_entry):
        return entry_model_exists(experiment_dir, global_entry)
    parent_map = (meta.get("parent_to_children") or {}).get(level_name) or {}
    parent_models = (meta.get("parent_models") or {}).get(level_name) or {}
    if not parent_map:
        return _is_direct_pass_level(meta, level_name)
    for parent_text, children in parent_map.items():
        if len(children) <= 1:
            continue
        entry = parent_models.get(str(parent_text))
        if not has_model_path(entry):
            return False
        if not entry_model_exists(experiment_dir, entry):
            return False
    return True


def _is_direct_pass_level(meta: dict[str, Any], level_name: str) -> bool:
    """判断层级是否只有一个类别且没有该层模型，可直接透传。"""
    class_names = (meta.get("class_names_by_level") or {}).get(level_name) or []
    if len(class_names) != 1:
        return False
    global_entry = (meta.get("level_models") or {}).get(level_name)
    if has_model_path(global_entry):
        return False
    parent_entries = (meta.get("parent_models") or {}).get(level_name) or {}
    return not any(has_model_path(entry) for entry in parent_entries.values())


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


def resolve_cascade_test_result_dir(
    experiment_dir: Path | str,
    meta: dict[str, Any],
    level_name: str,
) -> Path:
    """返回从头级联模式的测试结果目录。"""
    level_dir = Path(experiment_dir) / level_name
    global_entry = (meta.get("level_models") or {}).get(level_name)
    if has_model_path(global_entry):
        return level_dir / TEST_RESULT_DIR_NAME
    return level_dir / LEVEL_SUMMARY_DIR_NAME / CASCADE_MODE_DIR_NAME / TEST_RESULT_DIR_NAME


def resolve_level_inference_dir(
    experiment_dir: Path | str,
    meta: dict[str, Any],
    level_name: str,
) -> Path:
    """返回挂在从头级联 test_result 下的 inference_result 目录。"""
    return resolve_cascade_test_result_dir(experiment_dir, meta, level_name) / INFERENCE_RESULT_DIR_NAME


def _resolve_result_dir(predictor: Predictor) -> Path:
    """返回层级级联推理结果目录。"""
    return resolve_level_inference_dir(
        predictor.experiment_dir,
        predictor.meta,
        predictor.predict_level,
    )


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


__all__ = [
    "resolve_cascade_test_result_dir",
    "resolve_level_inference_dir",
    "run_experiment_inference",
    "run_independent_inference",
]
