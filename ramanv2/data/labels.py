"""层级类别键与标签索引。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


ROOT_TAG = "__root__"


def parts_to_key(parts: Sequence[str]) -> str:
    """将目录层级片段转换为稳定的层级类别键。"""
    if not parts:
        return ROOT_TAG
    return "/".join(str(part) for part in parts)


def normalize_level_name(level: int | str) -> str:
    """将 ``1``、``level1``、``level_1`` 规范为 ``level_1``。"""
    text = str(level).strip()
    if text.startswith("level_"):
        return text
    if text.startswith("level"):
        return f"level_{text[5:].lstrip('_')}"
    if text.isdigit():
        return f"level_{text}"
    raise ValueError(f"Invalid level: {level}")


def select_level_targets(labels: torch.Tensor, level_index: int | None = None) -> torch.Tensor:
    """从多层标签矩阵选择指定层级；一维标签直接返回。"""
    if labels.ndim != 2:
        return labels
    target_index = labels.size(1) - 1 if level_index is None else level_index
    return labels[:, target_index]
