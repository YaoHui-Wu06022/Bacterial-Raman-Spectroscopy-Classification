"""训练损失与类别权重的纯张量计算。"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn
import torch.nn.functional


def build_class_weights(level_labels: np.ndarray, num_classes: int) -> np.ndarray:
    """按当前训练层标签分布构建对数平滑的类别权重。"""
    valid_mask = level_labels >= 0
    if not valid_mask.any():
        return np.ones(num_classes, dtype=np.float32)

    counts = np.bincount(level_labels[valid_mask], minlength=num_classes)
    counts = np.maximum(counts, 1)
    weights = 1.0 / np.log(counts + 1.5)
    weights = weights / weights.mean()
    return weights.astype(np.float32)


def compute_linear_weight(
    epoch: int,
    start: int,
    end: int,
    minimum: float,
    maximum: float,
) -> float:
    """在指定 epoch 区间内线性调整辅助损失权重。"""
    if epoch < start:
        return minimum
    if epoch >= end:
        return maximum

    ratio = (epoch - start) / (end - start)
    return minimum + ratio * (maximum - minimum)


def compute_difficulty_weights(
    base_weights: torch.Tensor,
    ema_class_ce: torch.Tensor,
    difficulty_weight: float,
) -> torch.Tensor:
    """按当前 EMA 难度从基础类别权重重新计算，避免逐轮累乘。"""
    difficulty = ema_class_ce / (ema_class_ce.mean() + 1e-12)
    factor = 1.0 + difficulty_weight * (difficulty - 1.0)
    weights = base_weights * factor.clamp_min(1e-6)
    return weights / (weights.mean() + 1e-12)


class FocalLoss(torch.nn.Module):
    """逐样本 Focal 分类损失，调用方负责对返回值进行聚合。"""

    def __init__(
        self,
        gamma: float,
        weight: torch.Tensor | None = None,
        ignore_index: int | None = -1,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.ignore_index = -100 if ignore_index is None else ignore_index

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        *,
        all_valid_enable: bool = False,
    ) -> torch.Tensor:
        """以 float32 计算分类损失，避免混合精度下高置信样本过早舍入。"""
        logits = logits.float()
        ce_loss = torch.nn.functional.cross_entropy(
            logits,
            targets,
            weight=None,
            reduction="none",
            ignore_index=self.ignore_index,
        )
        if not all_valid_enable:
            valid_mask = targets != self.ignore_index
            if not valid_mask.any():
                return torch.tensor(0.0, device=logits.device, dtype=logits.dtype)
            targets = targets[valid_mask]
            ce_loss = ce_loss[valid_mask]

        if 0 < self.gamma < 1:
            # 交叉熵恰好为零时，Focal Loss 的梯度极限也是零。
            positive = ce_loss > 0
            focal_base = (-torch.expm1(-ce_loss)).masked_fill(~positive, 1)
            focal_factor = focal_base.pow(self.gamma).masked_fill(~positive, 0)
        else:
            focal_factor = (1 - torch.exp(-ce_loss)) ** self.gamma
        if self.weight is not None:
            return self.weight[targets] * focal_factor * ce_loss
        return focal_factor * ce_loss


def compute_parent_logits(logits: torch.Tensor, parent_child_mask: torch.Tensor) -> torch.Tensor:
    """对同一父类内的末层 logits 做归并，softmax 后等于父类概率和。"""
    grouped_logits = logits.float().unsqueeze(1).masked_fill(~parent_child_mask, -torch.inf)
    return torch.logsumexp(grouped_logits, dim=-1)


def compute_align_loss(
    features: torch.Tensor, labels: torch.Tensor, num_classes: int,
) -> torch.Tensor:
    """用固定类别维度聚合每类离散度，仅对有多个样本的类别等权平均。"""
    valid_mask = labels >= 0
    class_ids = labels.clamp_min(0)
    counts = features.new_zeros((num_classes,)).scatter_add_(0, class_ids, valid_mask.to(features.dtype))
    class_mask = counts > 1
    sample_mask = valid_mask & class_mask[class_ids]
    grouped_features = features.masked_fill(~sample_mask[:, None], 0)
    class_sums = features.new_zeros((num_classes, features.size(1))).scatter_add_(
        0, class_ids[:, None].expand_as(features), grouped_features,
    )
    denominators = counts.clamp_min(1)
    centers = class_sums / denominators[:, None]
    centered = (grouped_features - centers[class_ids]).masked_fill(~sample_mask[:, None], 0)
    class_distances = features.new_zeros((num_classes,)).scatter_add_(
        0, class_ids, centered.square().sum(dim=1),
    )
    return (class_distances / denominators).sum() / class_mask.sum().clamp_min(1)


def build_supcon_anchor_indices(targets_cpu: torch.Tensor, device: torch.device) -> torch.Tensor:
    """按过滤后的标签顺序找出有同类正对的锚点，双塔共用，避免 GPU 动态取行。"""
    targets = targets_cpu[targets_cpu >= 0]
    counts = torch.bincount(targets)
    indices = (counts[targets] > 1).nonzero(as_tuple=True)[0]
    return indices.to(device, non_blocking=True)


class SupConLoss(torch.nn.Module):
    """单视角监督式对比损失。"""

    def __init__(self, tau: float = 0.1, cross_source_weight: float = 1.0) -> None:
        super().__init__()
        self.tau = float(tau)
        self.cross_source_weight = cross_source_weight
        if self.tau <= 0:
            raise ValueError("对比学习温度必须大于 0")

    def forward(
        self, features: torch.Tensor, labels: torch.Tensor, source_ids: torch.Tensor | None = None,
        *, anchor_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """只加权已知异来源的同类正对，每个锚点按正对权重和归一化。"""
        batch_size = features.size(0)
        if batch_size <= 1 or (anchor_indices is not None and not anchor_indices.numel()):
            return torch.tensor(0.0, device=features.device)

        normalized = torch.nn.functional.normalize(features, p=2, dim=1)
        similarity = torch.matmul(normalized, normalized.t()).float() / self.tau
        off_diagonal_mask = torch.ones_like(similarity, dtype=torch.bool)
        off_diagonal_mask.fill_diagonal_(False)

        column_labels = labels.view(-1, 1)
        positive_mask = (column_labels == column_labels.t()) & off_diagonal_mask
        weights = positive_mask.float()
        if source_ids is not None and self.cross_source_weight != 1:
            known = source_ids >= 0
            cross = known[:, None] & known[None, :] & (source_ids[:, None] != source_ids[None, :])
            weights.masked_fill_(positive_mask & cross, self.cross_source_weight)
        weight_sum = weights.sum(dim=1)
        if anchor_indices is None:
            # 独立调用没有训练批次的 CPU 标签，仍按实际正对权重筛选。
            anchor_indices = (weight_sum > 0).nonzero(as_tuple=True)[0]
            if not anchor_indices.numel():
                return torch.tensor(0.0, device=features.device)
        logits = similarity.masked_fill(~off_diagonal_mask, -torch.inf)
        # 对角线只在分母屏蔽，避免求加权和时出现 0 × (-inf)。
        log_probability = similarity - torch.logsumexp(logits, dim=1, keepdim=True)
        positive_log_probability = (log_probability * weights).sum(dim=1) / weight_sum.clamp_min(1)
        # 保持原先的锚点顺序和 mean 归约，避免补零求和改变浮点末位。
        if anchor_indices.numel() != batch_size:
            positive_log_probability = positive_log_probability.index_select(0, anchor_indices)
        return -positive_log_probability.mean()
