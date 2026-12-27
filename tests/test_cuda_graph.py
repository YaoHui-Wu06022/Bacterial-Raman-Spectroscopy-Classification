import copy

import pytest
import torch

from ramanv2.bid.config import build_bid_config
from ramanv2.core.config import build_config
from ramanv2.training.cuda_graph import build_train_forward
from ramanv2.training.train_spec import build_execution_spec


class _Model(torch.nn.Sequential):
    def forward(self, inputs, *, return_embedding_enable):
        features = super().forward(inputs)
        return features.square(), features


def test_training_acceleration_defaults_and_overrides():
    for config in (build_config(), build_bid_config("ref"), build_bid_config("finetune")):
        spec = build_execution_spec(config.execution)
        assert spec.cuda_graph_enable
    assert not build_execution_spec(build_config({"cuda_graph_use": False}).execution).cuda_graph_enable


def test_regular_forward_when_disabled_on_cpu_or_with_lstm():
    inputs = torch.randn(8, 4)
    for device, enabled in (("cpu", True), ("cuda", False)):
        forward = build_train_forward(_Model(), torch.device(device), enabled, print)
        assert torch.equal(forward(inputs)[0], inputs.square())
    messages = []
    build_train_forward(torch.nn.LSTM(4, 4), torch.device("cuda"), True, messages.append)
    assert "LSTM" in messages[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_graph_preserves_rng_buffers_and_tail():
    model = _Model(torch.nn.BatchNorm1d(4), torch.nn.Dropout()).cuda()
    reference = copy.deepcopy(model)
    messages = []
    forward = build_train_forward(model, torch.device("cuda"), True, messages.append)
    with torch.random.fork_rng():
        for size in (8, 8, 3, 8):
            inputs = torch.randn(size, 4, device="cuda")
            state = torch.cuda.get_rng_state()
            expected, _ = reference(inputs, return_embedding_enable=True)
            expected.sum().backward()
            expected_state = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(state)
            actual, _ = forward(inputs)
            actual.sum().backward()
            assert torch.equal(actual, expected)
            assert torch.equal(torch.cuda.get_rng_state(), expected_state)
            torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=0, atol=0)
            for param, ref in zip(model.parameters(), reference.parameters()):
                assert torch.equal(param.grad, ref.grad)
            model.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
    assert len(messages) == 1 and "已捕获" in messages[0]
