"""项目唯一的可编辑配置源。

配置只描述可复现的处理、模型与训练参数；训练范围、输出目录和恢复目录由
入口请求与运行上下文分别持有，避免它们在进程间互相污染。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Mapping

from ramanv2.core.label_schema import HIERARCHY_LABEL_SCHEMA


DEFAULT_BAD_BANDS: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class DatasetConfig:
    """数据集标识与 profile；空 dataset_id 表示使用数据集目录的默认项。"""

    dataset_id: str = ""
    profile_id: str = ""
    label_schema: str = HIERARCHY_LABEL_SCHEMA


@dataclass(frozen=True)
class InputConfig:
    """训练与推理共用的光谱输入规格。"""

    # 统一插值波数轴与 CCD 坏段；训练、推理和审核均以此为准。
    cut_min: float = 400.0
    cut_max: float = 1800.0
    target_points: int = 1024
    bad_bands: tuple[tuple[float, float], ...] = DEFAULT_BAD_BANDS
    # 模型输入通道：原谱始终保留，平滑谱和一阶导由开关额外叠加；dual_view_use 开启 SNV+Smooth / SNV+D1 双塔独立监督。
    norm_method: str = "snv"
    smooth_use: bool = True
    d1_use: bool = False
    dual_view_use: bool = True
    win_smooth: int = 11
    win1: int = 11


@dataclass(frozen=True)
class ModelConfig:
    """影响网络模块树与前向计算的模型参数。"""

    # CNN 主干与可选 SE 注意力模块。
    se_use: bool = True
    reduction: int = 8
    backbone_activation_negative_slope: float = 0.05
    backbone_type: str = "cnn"
    cnn_block_type: str = "resnext"
    cardinality: int = 4
    base_width: int = 4
    resnet_bottleneck_ratio: int = 4
    # CNN 输出后的序列编码器；none 用于纯 CNN 对照。
    encoder_type: str = "transformer"
    transformer_nhead: int = 8
    transformer_dim: int = 256
    transformer_ffn_dim: int = 1024
    transformer_layers: int = 2
    transformer_dropout: float = 0.2
    lstm_hidden: int = 256
    lstm_layers: int = 2
    lstm_dropout: float = 0.2
    lstm_bidirectional: bool = False
    # 聚合方式与分类头形式
    pooling_type: str = "attn"
    head_dropout: float = 0.2
    intensity_fusion_weight: float = 0.7  # 双塔预测中强度塔的权重，导数塔取补数；训练损失仍等权。
    logit_fusion_use: bool = True  # 默认先加权两塔 logits 再归一化，关闭时加权概率。
    cosine_head: bool = False
    cosine_scale: float = 25.0
    stem_kernel_sizes: tuple[int, ...] = (3, 7, 15)
    # 四个卷积 stage 是否在开头做 2 倍下采样；默认与历史结构一致。
    backbone_pool_stages: tuple[bool, ...] = (False, True, True, False)

    def __post_init__(self) -> None:
        if not math.isfinite(self.head_dropout) or not 0.0 <= self.head_dropout < 1.0:
            raise ValueError("head_dropout 必须落在 [0, 1) 区间")
        if not 0.0 <= self.intensity_fusion_weight <= 1.0:
            raise ValueError("intensity_fusion_weight 必须落在 [0, 1] 区间")


@dataclass(frozen=True)
class TrainingConfig:
    """数据划分、增强、优化、损失与早停参数。"""

    # 数据划分与 DataLoader 参数。
    train_split: float = 0.8
    epochs: int = 80
    patience: int = 50
    batch_size: int = 64
    source_balanced_sampling_use: bool = True
    # -1 表示按 CPU 核数自动解析（上限见 training.train_spec.MAX_LOADER_WORKERS），0 表示不用额外进程。
    train_loader_num_workers: int = -1
    val_loader_num_workers: int = -1
    loader_pin_memory: bool = True
    loader_persistent_workers: bool = True
    loader_prefetch_factor: int = 2
    # 优化器、梯度裁剪与余弦退火调度器。
    learning_rate: float = 4e-4
    weight_decay: float = 1e-3
    grad_clip_norm: float = 5.0
    scheduler_t_max: int | None = None
    scheduler_eta_min: float = 1e-5
    # 辅助损失仅在对应开关启用时参与总损失。
    use_align_loss: bool = True
    align_loss_weight: float = 0.01
    align_start: int = 20
    align_end: int = 40
    use_supcon_loss: bool = True
    supcon_loss_weight: float = 0.01
    supcon_tau: float = 0.12
    supcon_cross_source_weight: float = 2.0  # 单塔和双塔强度塔的跨来源同类正对权重，导数塔保持等权。
    supcon_start: int = 25
    supcon_end: int = 45
    decay_start_ratio: float = 0.6
    # Focal 损失、类别难度 EMA 与早停评分。
    gamma: float = 1.2
    parent_loss_weight: float = 0.0 # 上层级辅助loss
    use_ema: bool = True
    ema_alpha: float = 0.9
    ema_start_epoch: int = 1
    ema_difficulty_weight: float = 1.0
    early_stop_w_f1: float = 0.6
    early_stop_w_acc: float = 0.4
    # 训练集随机增强的触发概率与单样本叠加上限。
    p_piecewise_gain: float = 0.40
    p_noise: float = 0.55
    p_axis: float = 0.30
    p_baseline_weak: float = 0.30
    p_baseline_strong: float = 0.20
    max_pre_augs: int = 4
    # 同标签 mixup：每个样本的触发概率与 Beta 分布参数。
    use_mixup: bool = True
    p_mixup: float = 0.15
    mixup_alpha: float = 0.2

    def __post_init__(self) -> None:
        if not math.isfinite(self.supcon_cross_source_weight) or self.supcon_cross_source_weight < 1:
            raise ValueError("supcon_cross_source_weight 必须为不小于 1 的有限数")
        if not math.isfinite(self.parent_loss_weight) or self.parent_loss_weight < 0:
            raise ValueError("parent_loss_weight 必须是有限非负数")


@dataclass(frozen=True)
class ExecutionConfig:
    """单次运行的随机性、设备、混合精度与断点保存策略。"""

    # 运行随机性、设备、混合精度和断点保存策略。
    seed: int = 42
    resume_training: bool = True  # 目录已有 checkpoint.pt 时自动续训。
    checkpoint_interval: int = 20  # 周期保存续训 checkpoint 的间隔轮数。
    use_gpu: bool = True  # 有可用 CUDA 设备时优先使用 GPU。
    use_amp: bool = True  # 自动混合精度；Ampere+(如 3090)优先 bf16，其余(如 2080 Ti)回退 fp16+GradScaler。
    deterministic: bool = False  # 为 False 时开启 cuDNN benchmark 与 TF32 加速；需严格复现时设为 True。
    cuda_graph_use: bool = True  # 仅捕获固定形状的训练前后向，CPU、LSTM 和不同形状的尾批走常规路径。


@dataclass(frozen=True)
class AnalysisConfig:
    """UMAP 与模型归因分析的默认采样和绘图参数。"""

    umap_neighbors: int = 15
    umap_min_dist: float = 0.1
    attribution_split: str = "train"
    attribution_batch_count: int = 10
    ig_steps: int = 8  # 使用 Gauss-Legendre 数值求积，8 步即可逼近原 32 步中点法。
    ig_amp_use: bool = True  # 仅对支持原生 BF16 的 CUDA 设备开启混合精度，其余设备安全走 FP32。
    max_per_class: int = 50
    row_norm: str = "max"
    separate_class_plots_use: bool = False  # 默认跳过逐类单图，总热图与完整 CSV 照常输出。


@dataclass(frozen=True)
class Config:
    """由职责明确的配置组组成的不可变配置对象。"""

    dataset: DatasetConfig = DatasetConfig()
    input: InputConfig = InputConfig()
    model: ModelConfig = ModelConfig()
    training: TrainingConfig = TrainingConfig()
    execution: ExecutionConfig = ExecutionConfig()
    analysis: AnalysisConfig = AnalysisConfig()

    def to_dict(self) -> dict[str, Any]:
        """导出完整扁平快照，供 YAML 与文本日志使用。"""
        return _yaml_ready({key: value for group in asdict(self).values() for key, value in group.items()})


def build_config(values: Mapping[str, Any] | None = None) -> Config:
    """用扁平快照或局部覆盖构建不可变配置对象。"""
    source = dict(values or {})
    input_config = _build_group(InputConfig, source)
    if input_config.dual_view_use:
        # 双塔模式固定使用 SNV+Smooth 与 SNV+D1 两个视角，自动补齐所需通道开关。
        input_config = replace(input_config, smooth_use=True, d1_use=True)
    return Config(
        dataset=_build_group(DatasetConfig, source),
        input=input_config,
        model=_build_group(ModelConfig, source),
        training=_build_group(TrainingConfig, source),
        execution=_build_group(ExecutionConfig, source),
        analysis=_build_group(AnalysisConfig, source),
    )


def _build_group(group_type, values: Mapping[str, Any]):
    """按数据类声明字段提取覆盖值，并统一序列字段的容器类型。"""
    selected = {
        item.name: _coerce_field_value(item.name, values[item.name])
        for item in fields(group_type)
        if item.name in values
    }
    return group_type(**selected)


def _coerce_field_value(name: str, value: Any) -> Any:
    """恢复 YAML 中列表表示的固定元组字段。"""
    if name in {"parent_loss_weight", "head_dropout", "intensity_fusion_weight", "supcon_cross_source_weight"}:
        return float(value)
    if name == "bad_bands":
        return tuple((float(start), float(end)) for start, end in value)
    if name == "stem_kernel_sizes":
        return tuple(int(item) for item in value)
    if name == "backbone_pool_stages":
        return tuple(
            item.strip().lower() in {"1", "true", "yes"} if isinstance(item, str) else bool(item)
            for item in value
        )
    return value


def _yaml_ready(value: Any) -> Any:
    """将配置中的 tuple 递归转换为 YAML 的列表表示。"""
    if isinstance(value, tuple):
        return [_yaml_ready(item) for item in value]
    if isinstance(value, list):
        return [_yaml_ready(item) for item in value]
    if isinstance(value, dict):
        return {key: _yaml_ready(item) for key, item in value.items()}
    return value


@dataclass(frozen=True)
class DataBuildConfig:
    """描述常规数据集从 init 到 train/test 的固定清洗参数。"""

    baseline_method: str = "AsLS"
    baseline_lam: float = 1e5
    baseline_asls_p: float = 0.005
    baseline_max_iter: int = 15
    # 未指定的边界随输入裁切范围向外扩展 200 cm⁻¹。
    baseline_fit_min: float | None = None
    baseline_fit_max: float | None = None
    min_samples_per_class: int = 8


DEFAULT_BUILD_CONFIG = DataBuildConfig()


def resolve_build_config(config: DataBuildConfig | None = None) -> DataBuildConfig:
    """返回调用方配置，缺失时使用默认常规数据构建配置。"""
    return DEFAULT_BUILD_CONFIG if config is None else config
