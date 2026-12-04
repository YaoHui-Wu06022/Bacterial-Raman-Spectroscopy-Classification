"""单模型权重加载和光谱预测。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import torch

from ramanv2.common.paths import find_ancestor_dir
from ramanv2.core.config import InputConfig
from ramanv2.core.input_spec import InputSpec, build_input_spec
from ramanv2.data.labels import normalize_level_name
from ramanv2.experiments.run_context import HIERARCHY_META_FILE_NAME
from ramanv2.experiments.run_manifest import (
    ParentLabels,
    find_run_entry,
    load_hierarchy_meta,
    resolve_entry_path,
    resolve_parent_labels,
)
from ramanv2.experiments.snapshot import load_run_snapshot
from ramanv2.modeling.factory import build_model, validate_model_input
from ramanv2.modeling.model_spec import ModelSpec, build_model_spec


@dataclass(frozen=True)
class Prediction:
    """模型输出类别、概率和类别索引。"""

    label: str
    probability: float
    class_id: int


@dataclass
class Predictor:
    """加载一个全局模型，并按实验快照映射末层预测。"""

    experiment_dir: Path
    run_dir: Path
    meta: dict[str, Any]
    profile_id: str
    dataset_id: str
    input_config: InputConfig
    input_spec: InputSpec
    model_spec: ModelSpec
    model_path: Path
    device: torch.device
    predict_level: str

    def resolve_target_class_names(self) -> list[str]:
        return self.meta["class_names_by_level"][self.predict_level]

    @cached_property
    def parent_labels(self) -> ParentLabels | None:
        return resolve_parent_labels(self.meta, self.predict_level)

    @cached_property
    def model(self) -> torch.nn.Module:
        """按实验快照严格加载模型权重，每个预测器只加载一次。"""
        validate_model_input(self.model_spec, self.input_spec)
        model = build_model(len(self.resolve_target_class_names()), self.model_spec).to(self.device)
        model.load_state_dict(torch.load(self.model_path, map_location=self.device), strict=True)
        return model.eval()

    def predict_tensor(self, values: torch.Tensor, top_k: int = 3) -> list[Prediction]:
        """对一条谱执行一次前向并按概率返回候选类别。"""
        with torch.no_grad():
            probabilities = self.model(values.to(self.device)).softmax(dim=1)[0]
        class_names = self.resolve_target_class_names()
        count = min(max(int(top_k), 1), len(class_names))
        return [
            Prediction(class_names[index], float(probabilities[index]), index)
            for index in probabilities.argsort(descending=True)[:count].tolist()
        ]

    def predict_batch_class_ids(self, values: torch.Tensor) -> list[int]:
        """返回一批光谱的 Top-1 类别索引。"""
        with torch.no_grad():
            return self.model(values.to(self.device)).argmax(dim=1).tolist()


def predict_spectrum(predictor: Predictor, inputs: torch.Tensor, filename: str, top_k: int) -> dict[str, Any]:
    """返回单谱候选标签，并从同一次预测映射 Top-1 的上层标签。"""
    predictions = predictor.predict_tensor(inputs, top_k)
    row = {"file": filename, "predictions": [asdict(item) for item in predictions]}
    parent = predictor.parent_labels
    if parent is not None:
        row["parent_label"] = parent.class_names[parent.child_to_parent[predictions[0].class_id]]
    return row


def load_predictor(
    source_dir: Path | str,
    device: torch.device | str,
    predict_level: int | str | None = None,
) -> Predictor:
    """从已登记的模型槽位或实验根加载末层全局模型。"""
    source = Path(source_dir).resolve()
    experiment = find_ancestor_dir(source, HIERARCHY_META_FILE_NAME)
    meta = load_hierarchy_meta(experiment / HIERARCHY_META_FILE_NAME)
    if meta is None:
        raise FileNotFoundError(f"缺少 hierarchy_meta.json：{experiment}")

    requested = normalize_level_name(predict_level) if predict_level is not None else None
    run = find_run_entry(experiment, meta, source)
    level, entry, run_dir = run.level_name, run.values, run.run_dir
    if requested is not None and requested != level:
        raise ValueError(f"末层模型位于 {level}，请求的是 {requested}")

    snapshot = load_run_snapshot(run_dir, experiment)
    input_spec = build_input_spec(snapshot.config.input)
    return Predictor(
        experiment_dir=experiment,
        run_dir=run_dir,
        meta=meta,
        profile_id=snapshot.config.dataset.profile_id,
        dataset_id=snapshot.config.dataset.dataset_id,
        input_config=snapshot.config.input,
        input_spec=input_spec,
        model_spec=build_model_spec(snapshot.config.model, input_spec),
        model_path=resolve_entry_path(experiment, entry, "model_path"),
        device=torch.device(device),
        predict_level=level,
    )
