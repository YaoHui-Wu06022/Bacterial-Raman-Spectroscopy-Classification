"""验证集与独立测试共用的 PCA-SVM 基线。"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import torch
from sklearn import __version__ as sklearn_version
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ramanv2.common.file_ops import publish_directories, publish_file, read_json
from ramanv2.core.input_spec import InputSpec
from ramanv2.data.arc_data import load_arc_intensity
from ramanv2.data.runtime.input import InputPreprocessor
from ramanv2.evaluation.metrics_report import write_baseline_report, write_mapped_parent_report, write_pca_scatter
from ramanv2.experiments.data_context import ExperimentDataContext
from ramanv2.experiments.run_context import BASELINE_VAL_RESULT_DIR_NAME, METRICS_FILE_NAME
from ramanv2.experiments.run_manifest import RunEntry, resolve_parent_labels
from ramanv2.spectra.normalize import normalize_spectrum


_BASELINE_MODEL_FILE_NAME = "pca_svm.joblib"


@dataclass(frozen=True)
class BaselineSpec:
    """PCA-SVM 的可复现实验参数。"""

    all_channels_enable: bool = False
    pca_components: int | float = 20
    svm_c: float = 1.0
    svm_kernel: str = "rbf"
    svm_gamma: str = "scale"
    random_state: int = 42


def evaluate_baseline_slot(context: ExperimentDataContext, run_entry: RunEntry, spec: BaselineSpec) -> Path:
    """使用已加载的训练与验证切分拟合并发布 PCA-SVM 基线。"""
    level_name = run_entry.level_name
    train_indices = context.train_indices
    class_names = context.dataset_index.get_class_names(level_name)
    train_features, train_labels = _extract_features(
        context, train_indices, level_name, spec.all_channels_enable
    )
    validation_features, validation_labels = _extract_features(
        context, context.validation_indices, level_name, spec.all_channels_enable
    )
    baseline = _fit_baseline(train_features, train_labels, spec)
    predictions = baseline.predict(validation_features)
    train_pca = baseline[:-1].transform(train_features)
    result_dir = run_entry.run_dir / BASELINE_VAL_RESULT_DIR_NAME
    fit_key = _compute_fit_key(context, level_name, spec)
    metadata = {"baseline": _build_baseline_metadata(baseline, spec, fit_key)}
    with TemporaryDirectory(dir=run_entry.run_dir) as temporary:
        staged_dir = Path(temporary) / result_dir.name
        write_baseline_report(
            staged_dir, class_names, validation_labels, predictions,
            extra_summary=metadata,
        )
        parent = resolve_parent_labels(context.meta, level_name)
        if parent is not None:
            paths = [str(path) for path in context.dataset_index.samples[context.validation_indices]]
            parent_dir = write_mapped_parent_report(
                staged_dir, parent, paths, validation_labels.tolist(), predictions.tolist(),
                extra_summary=metadata,
            )
            parent_train_labels = np.asarray(
                [parent.child_to_parent[int(label)] for label in train_labels],
                dtype=np.int64,
            )
            write_pca_scatter(parent_dir, train_pca, parent_train_labels, parent.class_names)
        _write_pca_summary(staged_dir, baseline.named_steps["pca"])
        write_pca_scatter(staged_dir, train_pca, train_labels, class_names)
        with publish_directories({result_dir: staged_dir}):
            _save_baseline(run_entry.run_dir / _BASELINE_MODEL_FILE_NAME, fit_key, baseline)
    return result_dir


def predict_baseline_test(
    context: ExperimentDataContext,
    run_dir: Path,
    level_name: str,
    sample_paths: Sequence[Path],
    spec: BaselineSpec,
    *,
    load_intensity: Callable[[Path], np.ndarray] = load_arc_intensity,
) -> tuple[np.ndarray, dict[str, object]]:
    """在调用方抽取的测试谱上预测，并返回本次基线的配置与拟合标识。"""
    fit_key = _compute_fit_key(context, level_name, spec)
    validation_metrics = run_dir / BASELINE_VAL_RESULT_DIR_NAME / METRICS_FILE_NAME
    if validation_metrics.is_file():
        validation_baseline = read_json(validation_metrics).get("baseline") or {}
        if validation_baseline.get("fit_key") != fit_key:
            raise ValueError("验证集 PCA-SVM 报告缺少匹配的拟合记录，请用相同配置重新评估验证集基线后再运行独立测试")
    model_path = run_dir / _BASELINE_MODEL_FILE_NAME
    baseline = _load_baseline(model_path, fit_key)
    if baseline is None:
        train_features, train_labels = _extract_features(
            context, context.train_indices, level_name, spec.all_channels_enable
        )
        baseline = _fit_baseline(train_features, train_labels, spec)
        _save_baseline(model_path, fit_key, baseline)

    test_features = _collect_spectrum_features(
        map(load_intensity, sample_paths), context.input_spec, spec.all_channels_enable,
    )
    return baseline.predict(test_features), _build_baseline_metadata(baseline, spec, fit_key)


def _build_baseline_metadata(baseline: Pipeline, spec: BaselineSpec, fit_key: str) -> dict[str, object]:
    """记录请求的配置、实际保留的维数和共同拟合标识。"""
    return {
        "spec": asdict(spec),
        "pca_components": int(baseline.named_steps["pca"].n_components_),
        "fit_key": fit_key,
    }


def _fit_baseline(features: np.ndarray, labels: np.ndarray, spec: BaselineSpec) -> Pipeline:
    """仅用训练数据拟合标准化器、PCA 和 SVM。"""
    components = spec.pca_components
    if isinstance(components, int):
        components = min(components, *features.shape)
    baseline = make_pipeline(
        StandardScaler(),
        PCA(n_components=components, random_state=spec.random_state),
        SVC(C=spec.svm_c, kernel=spec.svm_kernel, gamma=spec.svm_gamma),
    )
    return baseline.fit(features, labels)


def _compute_fit_key(
    context: ExperimentDataContext,
    level_name: str,
    spec: BaselineSpec,
) -> str:
    """对训练划分、类别顺序和原始强度做指纹，识别同路径下改过的光谱。"""
    train_indices = context.train_indices
    class_ids = tuple(range(context.dataset_index.num_classes_by_level[level_name]))
    settings = (sklearn_version, "batched_sg", context.input_spec, level_name, class_ids, spec)
    digest = sha256(repr(settings).encode("utf-8"))
    level_index = context.dataset_index.head_name_to_idx[level_name]
    digest.update(train_indices.tobytes())
    digest.update(context.dataset_index.level_labels[train_indices, level_index].tobytes())
    for index in train_indices:
        intensity = context.dataset_index.get_raw_intensity(int(index))
        digest.update(intensity.size.to_bytes(8, "little"))
        digest.update(intensity.tobytes())
    return digest.hexdigest()


def _load_baseline(path: Path, fit_key: str) -> Pipeline | None:
    """仅加载模型槽位内由本项目生成的基线；缺失或损坏时由调用方重新拟合。"""
    try:
        saved = joblib.load(path)
    except (AttributeError, EOFError, ImportError, OSError, UnpicklingError, ValueError):
        return None
    if isinstance(saved, dict) and saved.get("fit_key") == fit_key:
        return saved.get("baseline")
    return None


def _save_baseline(path: Path, fit_key: str, baseline: Pipeline) -> None:
    """完整保存拟合管道后再替换槽位内的旧产物。"""
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged_path = Path(temporary) / path.name
        joblib.dump({"fit_key": fit_key, "baseline": baseline}, staged_path)
        publish_file(staged_path, path)


def _extract_features(
    context: ExperimentDataContext,
    indices: np.ndarray,
    level_name: str,
    all_channels_enable: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """从确定性模型输入提取特征和对应类别标签。"""
    level_index = context.dataset_index.head_name_to_idx[level_name]
    features = _collect_spectrum_features(
        (context.dataset_index.get_raw_intensity(int(index)) for index in indices),
        context.input_spec,
        all_channels_enable,
    )
    return features, context.dataset_index.level_labels[indices, level_index].astype(np.int64, copy=False)


def _collect_spectrum_features(
    intensities: Iterable[np.ndarray],
    input_spec: InputSpec,
    all_channels_enable: bool,
) -> np.ndarray:
    """主通道只做归一化，全通道按推理批次构建并保留逐谱展开顺序。"""
    if all_channels_enable:
        preprocessor = InputPreprocessor(input_spec, "cpu")
        features = [batch.flatten(1).numpy() for batch in preprocessor.iter_input_batches(intensities)]
    else:
        features = list(intensities)
    if not features:
        raise RuntimeError("筛选后没有有效样本")
    if all_channels_enable:
        return np.concatenate(features)
    matrix = np.stack(features)
    return normalize_spectrum(torch.from_numpy(matrix), input_spec.norm_method).numpy()


def _write_pca_summary(result_dir: Path, pca: PCA) -> None:
    """在 baseline 指标文本前写入 PCA 成分和解释方差。"""
    path = result_dir / "metrics.txt"
    report = path.read_text(encoding="utf-8")
    summary = (
        f"PCA components: {pca.n_components_}\n"
        "Explained variance ratio:\n"
        f"{np.array2string(pca.explained_variance_ratio_, precision=4)}\n\n"
    )
    path.write_text(summary + report, encoding="utf-8")
