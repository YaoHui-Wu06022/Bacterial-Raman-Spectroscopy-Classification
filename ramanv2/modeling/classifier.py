"""一维拉曼分类模型组装。"""

from __future__ import annotations

from dataclasses import replace
from functools import partial
import math

import torch
import torch.nn as nn
from torch.nn import functional

from ramanv2.modeling.layers import PositionalEncoding1D, ResidualBottleneck1D, build_activation, build_conv_block
from ramanv2.modeling.model_spec import ModelSpec


def _is_cuda_bf16_autocast_active() -> bool:
    """判断当前是否处于 CUDA bfloat16 自动混合精度上下文。"""
    try:
        if not torch.is_autocast_enabled("cuda"):
            return False
    except TypeError:
        if not torch.is_autocast_enabled():
            return False
    if hasattr(torch, "get_autocast_dtype"):
        return torch.get_autocast_dtype("cuda") == torch.bfloat16
    return torch.get_autocast_gpu_dtype() == torch.bfloat16


class CosineClassifier(nn.Module):
    """使用特征和类别向量方向相似度的分类头。"""

    def __init__(self, in_features: int, out_features: int, scale: float = 30.0):
        super().__init__()
        self.scale = float(scale)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        features = functional.normalize(values, p=2, dim=1)
        weights = functional.normalize(self.weight, p=2, dim=1)
        return self.scale * torch.matmul(features, weights.t())


class RamanClassifier1D(nn.Module):
    """按主干、序列编码、池化与分类头组装的一维拉曼分类器。"""

    def __init__(self, num_classes: int, model_spec: ModelSpec):
        super().__init__()
        if isinstance(num_classes, (dict, list, tuple)):
            raise ValueError("num_classes must be a single int.")
        self.num_classes = int(num_classes)
        self.cnn_backbone_enable = model_spec.backbone_type == "cnn"
        self.transformer_enable = model_spec.encoder_type == "transformer"
        self.lstm_enable = model_spec.encoder_type == "lstm"
        self.in_channels = model_spec.in_channels
        self.proj_dim = model_spec.transformer_dim
        self.pooling_type = model_spec.pooling_type
        self.cosine_head_enable = model_spec.cosine_head_enable
        self.build_backbone(model_spec)
        self.build_sequence_encoder(model_spec)
        self.build_pooling()
        self.head_dropout = nn.Dropout(model_spec.head_dropout)
        self.build_classifier_head(model_spec.cosine_scale)

    def build_backbone(self, model_spec: ModelSpec) -> None:
        """按规格创建 CNN 主干或完整谱轴投影路径。"""
        if self.cnn_backbone_enable:
            self.build_cnn_backbone(model_spec)
            return
        self.input_proj = nn.Sequential(nn.Conv1d(self.in_channels, self.proj_dim, 1, bias=False), nn.BatchNorm1d(self.proj_dim), nn.GELU())

    def split_channels(self, total_channels: int, branch_count: int) -> list[int]:
        """将 stem 通道尽量均匀分配给多个卷积分支。"""
        base, remainder = divmod(total_channels, branch_count)
        return [base + (index < remainder) for index in range(branch_count)]

    def build_cnn_backbone(self, model_spec: ModelSpec) -> None:
        """创建多尺度 stem、四个残差 stage 和统一投影层。"""
        kernel_sizes = model_spec.stem_kernel_sizes
        pool_stages = model_spec.backbone_pool_stages
        make_activation = partial(build_activation, negative_slope=model_spec.activation_negative_slope)
        block_kwargs = {
            "block_type": model_spec.cnn_block_type,
            "cardinality": model_spec.cardinality,
            "base_width": model_spec.base_width,
            "bottleneck_ratio": model_spec.resnet_bottleneck_ratio,
            "reduction": model_spec.reduction,
            "se_enable": model_spec.se_enable,
            "activation_negative_slope": model_spec.activation_negative_slope,
        }
        self.stem_branches = nn.ModuleList(
            [
                build_conv_block(
                    self.in_channels,
                    channels,
                    kernel_size,
                    make_activation,
                )
                for kernel_size, channels in zip(
                    kernel_sizes,
                    self.split_channels(64, len(kernel_sizes)),
                )
            ]
        )
        self.layer1 = self.build_stage(64, 64, pool_stages[0], block_kwargs)
        self.layer2 = self.build_stage(64, 128, pool_stages[1], block_kwargs)
        self.layer3 = self.build_stage(128, 256, pool_stages[2], block_kwargs)
        self.layer4 = self.build_stage(256, 512, pool_stages[3], block_kwargs)
        self.proj = nn.Conv1d(512, self.proj_dim, 1, bias=False)

    def build_stage(self, in_channels: int, out_channels: int, pool_first_enable: bool, block_kwargs: dict) -> nn.Sequential:
        """构建残差 stage，保留已有权重文件的层路径。"""
        modules = [nn.AvgPool1d(2)] if pool_first_enable else []
        modules.append(nn.Sequential(
            ResidualBottleneck1D(in_channels, out_channels, **block_kwargs),
            ResidualBottleneck1D(out_channels, out_channels, **block_kwargs),
        ))
        return nn.Sequential(*modules)

    def build_sequence_encoder(self, model_spec: ModelSpec) -> None:
        """创建 Transformer、LSTM 或空序列编码器。"""
        self.seq_dim = self.proj_dim
        if self.transformer_enable:
            self.pos_encoder = PositionalEncoding1D(self.proj_dim)
            layer = nn.TransformerEncoderLayer(
                d_model=self.proj_dim,
                nhead=model_spec.transformer_nhead,
                dim_feedforward=model_spec.transformer_ffn_dim,
                dropout=model_spec.transformer_dropout,
                batch_first=True,
                activation="gelu",
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                layer,
                num_layers=model_spec.transformer_layers,
                enable_nested_tensor=False,
            )
            self.lstm = None
        else:
            self.pos_encoder = None
            self.transformer = None
            if self.lstm_enable:
                hidden = model_spec.lstm_hidden
                layers = model_spec.lstm_layers
                bidirectional_enable = model_spec.lstm_bidirectional_enable
                self.lstm = nn.LSTM(
                    self.proj_dim,
                    hidden,
                    layers,
                    dropout=model_spec.lstm_dropout if layers > 1 else 0.0,
                    bidirectional=bidirectional_enable,
                    batch_first=True,
                )
                self.seq_dim = hidden * (2 if bidirectional_enable else 1)
            else:
                self.lstm = None

    def build_pooling(self) -> None:
        """创建注意力或统计池化，并设置最终特征维度。"""
        if self.pooling_type == "attn":
            self.att_pool = nn.Sequential(
                nn.Linear(self.seq_dim, self.seq_dim // 2),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(self.seq_dim // 2, 1),
            )
            self.feat_dim = self.seq_dim
        elif self.pooling_type == "stat":
            self.att_pool = None
            self.feat_dim = self.seq_dim * 2
        else:
            raise ValueError(f"Unknown pooling_type: {self.pooling_type}")

    def build_classifier_head(self, cosine_scale: float) -> None:
        """创建余弦或线性分类头。"""
        self.head = (
            CosineClassifier(
                self.feat_dim,
                self.num_classes,
                cosine_scale,
            )
            if self.cosine_head_enable
            else nn.Linear(self.feat_dim, self.num_classes)
        )

    def load_state_dict(self, state_dict, *args, **kwargs):
        """加载权重时丢弃旧 checkpoint 中的位置编码表；该表由公式重建。"""
        filtered = {
            name: value for name, value in state_dict.items() if name != "pos_encoder.pe"
        }
        return super().load_state_dict(filtered, *args, **kwargs)

    def forward_features(self, values: torch.Tensor) -> torch.Tensor:
        """将输入谱转换为主干序列特征。"""
        if self.cnn_backbone_enable:
            values = torch.cat([branch(values) for branch in self.stem_branches], dim=1)
            return self.proj(self.layer4(self.layer3(self.layer2(self.layer1(values)))))
        return self.input_proj(values)

    def forward_sequence(self, values: torch.Tensor) -> torch.Tensor:
        """执行可选的序列编码。"""
        if self.transformer_enable:
            return self.transformer(self.pos_encoder(values))
        if self.lstm_enable:
            # cuDNN 融合 LSTM 不支持 bfloat16，退回逐时间步循环会慢数十倍；
            # 处于 CUDA bf16 autocast 且权重为 FP32 时临时切 FP32（走 cuDNN 融合核 + TF32，无需 GradScaler）。
            if (
                values.is_cuda
                and self.lstm.weight_ih_l0.dtype == torch.float32
                and (values.dtype == torch.bfloat16 or _is_cuda_bf16_autocast_active())
            ):
                with torch.amp.autocast("cuda", enabled=False):
                    return self.lstm(values.float())[0]
            return self.lstm(values)[0]
        return values

    def pool_features(self, values: torch.Tensor) -> torch.Tensor:
        """将序列特征聚合为样本级 embedding。"""
        if self.pooling_type == "attn":
            return (values * torch.softmax(self.att_pool(values), dim=1)).sum(dim=1)
        return torch.cat([values.mean(dim=1), values.std(dim=1, unbiased=False)], dim=1)

    def forward(self, values: torch.Tensor, return_embedding_enable: bool = False):
        """执行特征提取、序列编码、池化和分类。"""
        features = self.pool_features(self.forward_sequence(self.forward_features(values).permute(0, 2, 1)))
        logits = self.head(self.head_dropout(features))
        return (logits, features) if return_embedding_enable else logits


class DualViewRamanClassifier(nn.Module):
    """强度视角 [snv, smooth] 与导数视角 [snv, d1] 的单权重双塔分类器。"""

    def __init__(self, num_classes: int, model_spec: ModelSpec):
        super().__init__()
        if model_spec.in_channels != 3:
            raise ValueError("双塔模式需要 3 通道输入（原谱、平滑谱、一阶导）")
        self.num_classes = int(num_classes)
        self.in_channels = model_spec.in_channels
        self.intensity_fusion_weight = model_spec.intensity_fusion_weight
        branch_spec = replace(model_spec, in_channels=2, dual_view_enable=False)
        self.intensity_branch = RamanClassifier1D(self.num_classes, branch_spec)
        self.derivative_branch = RamanClassifier1D(self.num_classes, branch_spec)
        self.feat_dim = self.intensity_branch.feat_dim + self.derivative_branch.feat_dim

    def forward_branches(
        self,
        values: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        """分别对强度塔与导数塔前向，供训练循环独立计算两塔损失。"""
        intensity_inputs = values[:, :2, :]
        derivative_inputs = torch.stack((values[:, 0, :], values[:, 2, :]), dim=1)
        return (
            self.intensity_branch(intensity_inputs, return_embedding_enable=True),
            self.derivative_branch(derivative_inputs, return_embedding_enable=True),
        )

    def fuse_logits(
        self,
        intensity_logits: torch.Tensor,
        derivative_logits: torch.Tensor,
    ) -> torch.Tensor:
        """在 FP32 对数空间加权两塔概率，端点直接取对应塔以避开 log(0)。"""
        weight = self.intensity_fusion_weight
        if weight == 0.0:
            return functional.log_softmax(derivative_logits.float(), dim=1)
        log_p_int = functional.log_softmax(intensity_logits.float(), dim=1)
        if weight == 1.0:
            return log_p_int
        log_p_d1 = functional.log_softmax(derivative_logits.float(), dim=1)
        return torch.logaddexp(log_p_int + math.log(weight), log_p_d1 + math.log1p(-weight))

    def load_state_dict(self, state_dict, *args, **kwargs):
        """加载权重时丢弃旧 checkpoint 中的位置编码表；该表由公式重建。"""
        filtered = {
            name: value
            for name, value in state_dict.items()
            if not name.endswith("pos_encoder.pe")
        }
        return super().load_state_dict(filtered, *args, **kwargs)

    def forward(self, values: torch.Tensor, return_embedding_enable: bool = False):
        """返回双塔融合后的对数概率，需要时附带 L2 归一化拼接 embedding。"""
        (intensity_logits, intensity_features), (derivative_logits, derivative_features) = (
            self.forward_branches(values)
        )
        fused_log_probs = self.fuse_logits(intensity_logits, derivative_logits)
        if not return_embedding_enable:
            return fused_log_probs
        joint_embedding = torch.cat(
            (
                functional.normalize(intensity_features, p=2, dim=1),
                functional.normalize(derivative_features, p=2, dim=1),
            ),
            dim=1,
        )
        return fused_log_probs, joint_embedding
