"""深度模型验证集评估。"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from ramanv2.common.device import resolve_device
from ramanv2.common.file_ops import publish_directory
from ramanv2.experiments.run_context import VAL_RESULT_DIR_NAME
from ramanv2.data.runtime.input import InputPreprocessor
from ramanv2.experiments.data_context import (
    ExperimentDataContext,
    RunEntry,
    load_experiment_data_context,
    resolve_run_class_ids,
    resolve_run_entry,
)
from ramanv2.evaluation.metrics_report import write_model_report
from ramanv2.inference.predictor import load_predictor


def evaluate_model_run(
    source_dir: Path | str,
    level_name: str,
    device: str | None = None,
    train_dir: Path | str | None = None,
) -> Path:
    """评估一个模型槽位在其类别范围内的验证集表现。"""
    context = load_experiment_data_context(source_dir, train_dir)
    return evaluate_model_slot(context, resolve_run_entry(context, level_name), device)


def evaluate_model_slot(
    context: ExperimentDataContext,
    run_entry: RunEntry,
    device: str | None = None,
) -> Path:
    """使用已加载的实验数据评估槽位，写入验证报告。"""
    predictor = load_predictor(run_entry.run_dir, resolve_device(device), run_entry.level_name)
    dataset_index = context.dataset_index
    level_index = dataset_index.head_name_to_idx[run_entry.level_name]
    class_names = predictor.resolve_target_class_names()
    class_ids = resolve_run_class_ids(context, run_entry)
    local_by_global = {class_id: local_id for local_id, class_id in enumerate(class_ids)}
    preprocessor = InputPreprocessor(context.input_spec, predictor.device)
    paths: list[str] = []
    labels: list[int] = []
    predictions: list[int] = []
    for sample_index in context.validation_indices:
        global_label = int(dataset_index.level_labels[sample_index, level_index])
        if global_label not in local_by_global:
            continue
        inputs = preprocessor.preprocess_intensity(
            dataset_index.get_raw_intensity(int(sample_index))
        )
        prediction = predictor.predict_tensor(inputs, top_k=1)[0]
        paths.append(str(dataset_index.samples[sample_index]))
        labels.append(local_by_global[global_label])
        predictions.append(local_by_global[prediction.class_id])
    target = run_entry.run_dir / VAL_RESULT_DIR_NAME
    with TemporaryDirectory(dir=target.parent) as directory:
        staged = Path(directory) / target.name
        write_model_report(staged, class_names, paths, labels, predictions)
        publish_directory(staged, target)
    return target


