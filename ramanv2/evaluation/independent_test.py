"""独立测试集评估：按模型槽位的类别范围筛选并写入槽位结果。"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ramanv2.common.device import resolve_device
from ramanv2.common.file_ops import publish_files, read_json
from ramanv2.common.paths import build_natural_key
from ramanv2.data.builders.freshness import validate_processed_dir
from ramanv2.data.arc_data import iter_arc_data_paths, load_arc_intensity
from ramanv2.data.profiles import resolve_selection
from ramanv2.evaluation.metrics_report import (
    MAPPED_PARENT_DIR_NAME,
    write_mapped_parent_report,
    write_model_report,
)
from ramanv2.evaluation.pca_svm import BaselineSpec, predict_baseline_test
from ramanv2.evaluation.result_text import build_result_summary
from ramanv2.experiments.data_context import (
    load_experiment_data_context,
    resolve_run_entry,
)
from ramanv2.experiments.run_context import (
    BASELINE_TEST_RESULT_DIR_NAME,
    METRICS_FILE_NAME,
    TEST_RESULT_DIR_NAME,
    TEST_SAMPLE_CSV_NAME,
)
from ramanv2.inference.spectrum_input import (
    INFERENCE_SAMPLES_PER_FOLDER,
    sample_folder_spectra,
)
from ramanv2.inference.folder_labels import build_test_folder_labels, compute_folder_metrics
from ramanv2.inference.predictor import load_predictor


def resolve_preprocessed_test_dir(
    profile_id: str,
    project_root: Path | str | None = None,
    dataset_id: str | None = None,
) -> Path:
    """返回 profile 预处理后的独立测试集目录 ``dataset/<profile>/test``。"""
    selection = resolve_selection(dataset_id, profile_id, project_root)
    return selection.dataset_dir / selection.profile.root_test


def evaluate_test_set(
    source_dir: Path | str,
    device: str | None = None,
    test_dir: Path | str | None = None,
    sample_limit: int | None = INFERENCE_SAMPLES_PER_FOLDER,
    train_dir: Path | str | None = None,
    *,
    baseline_spec: BaselineSpec | None = None,
) -> dict[str, Any]:
    """评估一个模型槽位在其类别范围内的独立测试表现。

    ``sample_limit`` 控制每个测试文件夹抽查的光谱数；``None`` 表示使用全部光谱。
    ``train_dir`` 用于非注册表数据集显式指定训练根。
    传入 ``baseline_spec`` 时，PCA-SVM 在相同测试谱上评估并返回其结果目录。
    """
    context = load_experiment_data_context(
        source_dir, train_dir, load_intensity_enable=False,
        preload_train_archive_enable=baseline_spec is not None,
    )
    run_entry = resolve_run_entry(context)
    level_name = run_entry.level_name
    target_device = resolve_device(device)
    test_path = (
        resolve_preprocessed_test_dir(
            context.config.dataset.profile_id,
            dataset_id=context.config.dataset.dataset_id,
        )
        if test_dir is None
        else Path(test_dir).resolve()
    )
    if not test_path.is_dir():
        raise FileNotFoundError(f"缺少独立测试集目录：{test_path}")

    folder_names, sample_paths, sample_folders = _scan_test_set(test_path, sample_limit, seed=context.config.execution.seed)
    class_names = context.dataset_index.get_class_names(level_name)
    label_by_folder, _ = build_test_folder_labels(folder_names, context.meta, level_name, class_names)
    # 一次筛选同步保留路径、文件夹和真值的顺序，模型和基线共享同一份样本。
    test_paths, folders, truth = [], [], []
    for path, folder in zip(sample_paths, sample_folders, strict=True):
        label = label_by_folder[folder]
        if label >= 0:
            test_paths.append(path)
            folders.append(folder)
            truth.append(label)
    if not test_paths:
        raise RuntimeError(f"测试集没有属于 {run_entry.run_dir} 类别范围的样本")

    predictor = load_predictor(run_entry.run_dir, target_device)
    is_cuda = predictor.device.type == "cuda"
    # 双模型只在本次独测内共享强度，单模型仍按批读取。
    load_intensity = cache(load_arc_intensity) if baseline_spec is not None else load_arc_intensity
    predicted = predictor.predict_intensity_class_ids(
        map(load_intensity, test_paths),
        batch_size=256 if is_cuda else 64,
        probability_order_enable=not is_cuda,
    )

    result_dir = run_entry.run_dir / TEST_RESULT_DIR_NAME
    parent = predictor.parent_labels
    outputs = [(result_dir, "model", predicted, {})]
    if baseline_spec is not None:
        baseline_dir = run_entry.run_dir / BASELINE_TEST_RESULT_DIR_NAME
        baseline_predictions, baseline_metadata = predict_baseline_test(
            context, run_entry.run_dir, level_name, test_paths, baseline_spec, load_intensity=load_intensity,
        )
        outputs.append((baseline_dir, "pca_svm", baseline_predictions.tolist(), {"baseline": baseline_metadata}))

    # 生成全部评估产物后一起发布。
    with TemporaryDirectory(dir=run_entry.run_dir) as temporary:
        report_files: dict[Path, Path] = {}
        paths = [str(path) for path in test_paths]
        metric_class_ids = sorted(set(truth))
        for target_dir, mode, local_predictions, metadata in outputs:
            staged_dir = Path(temporary) / target_dir.name
            folder_metrics = compute_folder_metrics(folders, truth, local_predictions, class_names)
            write_model_report(
                staged_dir,
                class_names,
                paths,
                truth,
                local_predictions,
                sample_name=TEST_SAMPLE_CSV_NAME,
                extra_summary={"folder": folder_metrics, **metadata},
                metric_class_ids=metric_class_ids,
            )
            metrics = read_json(staged_dir / METRICS_FILE_NAME)
            if mode == "model":
                model_metrics = metrics
            (staged_dir / "summary.txt").write_text(
                build_result_summary(metrics, level_name, mode), encoding="utf-8"
            )
            if parent is not None:
                parent_dir = write_mapped_parent_report(
                    staged_dir, parent, paths, truth, local_predictions,
                    folders=folders, sample_name=TEST_SAMPLE_CSV_NAME, extra_summary=metadata,
                )
                parent_metrics = read_json(parent_dir / METRICS_FILE_NAME)
                (parent_dir / "summary.txt").write_text(
                    build_result_summary(
                        parent_metrics, parent.level_name, "mapped_parent",
                        title="PCA-SVM 上层映射独立测试" if mode == "pca_svm" else "上层映射独立测试",
                    ),
                    encoding="utf-8",
                )
            report_files.update({
                target_dir / path.relative_to(staged_dir): path
                for path in staged_dir.rglob("*") if path.is_file()
            })
        publish_files(report_files)

    summary = model_metrics["summary"]
    folder_metrics = model_metrics["folder"]
    report = {
        "run_dir": str(run_entry.run_dir),
        "level_name": level_name,
        "test_dir": str(test_path),
        "result_dir": str(result_dir),
        "sample_count": len(truth),
        "folder_count": int(folder_metrics["folder_count"]),
        "folder_correct": int(folder_metrics["folder_correct"]),
        "folder_accuracy": float(folder_metrics["folder_accuracy"]),
        "spectrum_accuracy": float(summary["accuracy"]),
        "macro_f1": float(summary["macro_f1"]),
        "macro_recall": float(summary["macro_recall"]),
        "support": int(summary["support"]),
        "class_count": len(class_names),
        "covered_class_count": len(metric_class_ids),
    }
    if baseline_spec is not None:
        report["baseline_result_dir"] = str(baseline_dir)
    if parent is not None:
        report["mapped_parent_result_dir"] = str(result_dir / MAPPED_PARENT_DIR_NAME)
    return report


def _scan_test_set(
    test_path: Path,
    sample_limit: int | None = INFERENCE_SAMPLES_PER_FOLDER,
    *,
    seed: int | None = None,
) -> tuple[list[str], list[Path], list[str]]:
    """按自然序扫描扁平测试集，返回文件夹名、抽样光谱路径与逐谱所属文件夹。

    每个文件夹按 cell 分组随机抽取最多 ``sample_limit`` 条；``None`` 时使用全部光谱。
    """
    validate_processed_dir(test_path)
    folder_names: list[str] = []
    sample_paths: list[Path] = []
    sample_folders: list[str] = []
    for folder_dir in sorted(
        (path for path in test_path.iterdir() if path.is_dir()),
        key=lambda path: build_natural_key(path.name),
    ):
        # sample_folder_spectra 已按文件名自然排序，保留相同的抽样顺序。
        items = [(path.name, path) for path in iter_arc_data_paths(folder_dir)]
        if not items:
            continue
        sampled = sample_folder_spectra(items, sample_limit, seed=seed, folder_name=folder_dir.name)
        folder_names.append(folder_dir.name)
        sample_paths.extend(path for _, path in sampled)
        sample_folders.extend([folder_dir.name] * len(sampled))
    if not sample_paths:
        raise RuntimeError(f"测试目录中没有 .arc_data 光谱：{test_path}")
    return folder_names, sample_paths, sample_folders


__all__ = [
    "TEST_RESULT_DIR_NAME",
    "TEST_SAMPLE_CSV_NAME",
    "compute_folder_metrics",
    "evaluate_test_set",
    "resolve_preprocessed_test_dir",
]
