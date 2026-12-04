"""实验与模型槽位的产物名称及目录布局。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ramanv2.core.config import Config

from ramanv2.experiments.snapshot import (
    SHARED_CONFIG_NAME,
    assert_shared_compatible,
    read_yaml_dict,
    write_shared_config,
)


TRAIN_SPLIT_FILE_NAME = "train_split.json"
VALIDATION_SPLIT_FILE_NAME = "val_split.json"
HIERARCHY_META_FILE_NAME = "hierarchy_meta.json"
RUN_LOG_FILE_NAME = "run.log"
METRICS_LOG_FILE_NAME = "training_metrics.jsonl"
DIAGNOSTIC_FILE_NAME = "numerical_diagnostic.json"
MODEL_FILE_NAME = "model.pt"
SE_STATS_FILE_NAME = "se_stats.pt"
CHECKPOINT_FILE_NAME = "checkpoint.pt"
VAL_RESULT_DIR_NAME = "val_result"
BASELINE_VAL_RESULT_DIR_NAME = "baseline_val_result"
BASELINE_TEST_RESULT_DIR_NAME = "baseline_test_result"
TEST_RESULT_DIR_NAME = "test_result"
TEST_SAMPLE_CSV_NAME = "test_eval_results.csv"
LEVEL_SUMMARY_DIR_NAME = "level_summary"
CASCADE_MODE_DIR_NAME = "cascade"
PARENT_KNOWN_MODE_DIR_NAME = "parent_known"
ANALYSIS_RESULT_DIR_NAME = "analysis_result"
INFERENCE_RESULT_DIR_NAME = "inference_result"
METRICS_FILE_NAME = "metrics.json"
CONFUSION_MATRIX_FILE_NAME = "confusion_matrix.png"
UMAP_FIGURE_NAME = "umap_hier_train_val.png"
ANALYSIS_LOG_FILE_NAME = "analysis_log.txt"


@dataclass(frozen=True)
class ExperimentContext:
    """一个实验根目录持有的共享产物路径。"""

    experiment_dir: Path
    shared_config_path: Path
    train_split_path: Path
    validation_split_path: Path
    hierarchy_meta_path: Path


def open_experiment_context(
    experiment_dir: Path | str,
    config: Config,
) -> ExperimentContext:
    """打开实验根目录，并创建或校验共享配置快照。"""
    target_dir = Path(experiment_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    shared_config_path = target_dir / SHARED_CONFIG_NAME
    if shared_config_path.is_file():
        assert_shared_compatible(config, read_yaml_dict(shared_config_path))
    else:
        write_shared_config(shared_config_path, config)
    return ExperimentContext(
        experiment_dir=target_dir,
        shared_config_path=shared_config_path,
        train_split_path=target_dir / TRAIN_SPLIT_FILE_NAME,
        validation_split_path=target_dir / VALIDATION_SPLIT_FILE_NAME,
        hierarchy_meta_path=target_dir / HIERARCHY_META_FILE_NAME,
    )


def resolve_run_dir(
    experiment_dir: Path,
    level_name: str,
    *,
    registered_run_dir: Path | None = None,
    resume_run_dir: Path | str | None = None,
    resume_enable: bool = False,
) -> Path:
    """新实验直接用实验根，已有实验或旧 checkpoint 保留原位置。"""
    legacy_dir = experiment_dir / level_name
    allowed = (experiment_dir, legacy_dir)
    if registered_run_dir is not None and registered_run_dir not in allowed:
        raise ValueError(f"已登记的模型目录不属于当前实验：{registered_run_dir}")
    if resume_run_dir is not None:
        target_dir = Path(resume_run_dir).resolve()
        if target_dir not in ((registered_run_dir,) if registered_run_dir is not None else allowed):
            raise ValueError(f"恢复目录与当前实验不一致：{target_dir}")
        return target_dir
    if registered_run_dir is not None:
        return registered_run_dir
    if resume_enable and not (experiment_dir / CHECKPOINT_FILE_NAME).is_file():
        if (legacy_dir / CHECKPOINT_FILE_NAME).is_file():
            return legacy_dir
    return experiment_dir
