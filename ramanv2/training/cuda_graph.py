"""训练专用的固定形状 CUDA Graph，验证和权重保存始终使用原模型。"""

from __future__ import annotations

from collections.abc import Callable

import torch

from ramanv2.modeling.classifier import DualViewRamanClassifier


class _TrainingForward(torch.nn.Module):
    """单独包装训练入口，避免 make_graphed_callables 替换原模型的 forward。"""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, inputs: torch.Tensor):
        if isinstance(self.model, DualViewRamanClassifier):
            return self.model.forward_branches(inputs)
        return self.model(inputs, return_embedding_enable=True)


def build_train_forward(
    model: torch.nn.Module,
    device: torch.device,
    cuda_graph_enable: bool,
    log_message: Callable[[str], None],
):
    """为每次训练选择前向入口。仅重放与首批同形状的批次，尾批不填充。"""
    wrapper = _TrainingForward(model)
    forward = wrapper.forward
    if not cuda_graph_enable or device.type != "cuda":
        return forward
    # cuDNN LSTM 的 Dropout 有独立状态，预热后只恢复 PyTorch RNG 无法复现原轨迹。
    if any(isinstance(layer, torch.nn.LSTM) for layer in model.modules()):
        log_message("[CUDA Graph] LSTM 使用常规前向以保留原有随机序列")
        return forward

    graph = None
    shape = None

    def run(inputs: torch.Tensor):
        nonlocal graph, shape
        if shape is None:
            shape = inputs.shape
            # 预热会执行多次训练前向，须还原 Dropout 随机流和 BatchNorm 缓冲区。
            buffers = [(value, value.clone()) for value in model.buffers()]
            try:
                with torch.random.fork_rng(devices=[inputs.device]), torch.autocast(
                    "cuda", enabled=torch.is_autocast_enabled(), dtype=torch.get_autocast_dtype("cuda"),
                    cache_enabled=False,
                ):
                    graph = torch.cuda.make_graphed_callables(wrapper, (inputs,), allow_unused_input=True)
                log_message(f"[CUDA Graph] 已捕获训练批次 {tuple(shape)}")
            except RuntimeError as error:
                log_message(f"[CUDA Graph] 捕获失败，回退常规训练：{error}")
            finally:
                for value, saved in buffers:
                    value.copy_(saved)
        if graph is not None and inputs.shape == shape:
            return graph(inputs)
        return forward(inputs)

    return run
