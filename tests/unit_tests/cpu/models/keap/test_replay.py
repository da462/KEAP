"""CPU checks for exact forward values and fixed-selector replay gradients."""

import copy
from dataclasses import dataclass

import pytest
import torch

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.attention import InnerAttention, QKVLinear
from torchtitan.models.common.linear import (
    ColumnParallelLinear,
    Linear,
    RowParallelLinear,
)
from torchtitan.models.keap import (
    KEAPAttention,
    KEAPConfig,
    KEAPFeedForward,
    ReplayPolicy,
    apply_keap,
)
from torchtitan.models.keap import model as keap_model
from torchtitan.models.keap.selection import select_replay_factor
from torchtitan.models.llama3 import build_model_config


class SumAttention(InnerAttention):
    @dataclass(kw_only=True, slots=True)
    class Config(InnerAttention.Config):
        pass

    def __init__(self, config: Config):
        super().__init__()

    def forward(self, q, k, v, **kwargs):
        del kwargs
        if q.shape[-2] != k.shape[-2]:
            repeats = q.shape[-2] // k.shape[-2]
            k = k.repeat_interleave(repeats, dim=-2)
            v = v.repeat_interleave(repeats, dim=-2)
        return q + k + v


def make_module(
    target: str,
    policy: ReplayPolicy,
    *,
    gqa: bool = False,
    parallel_projection: bool = False,
):
    column = ColumnParallelLinear if parallel_projection else Linear
    row = RowParallelLinear if parallel_projection else Linear
    if target == "ffn":
        config = KEAPFeedForward.Config(
            w13=column.Config(in_features=4, out_features=6, num_linears=2),
            w2=row.Config(in_features=6, out_features=4),
            policy=policy,
        )
    else:
        heads = 4
        kv_heads = 2 if gqa else heads
        config = KEAPAttention.Config(
            dim=4,
            n_heads=heads,
            n_kv_heads=kv_heads,
            head_dim=2,
            qkv_linear=QKVLinear.Config(
                head_dim=2,
                n_heads=heads,
                n_kv_heads=kv_heads,
                wqkv=column.Config(
                    in_features=4,
                    out_features=(heads + 2 * kv_heads) * 2,
                ),
            ),
            wo=row.Config(in_features=8, out_features=4),
            inner_attention=SumAttention.Config(),
            rope=None,
            policy=policy,
        )
    torch.manual_seed(7)
    return config.build()


@pytest.mark.parametrize("target", ["ffn", "attention"])
@pytest.mark.parametrize("selection", ["topk", "randk", "sampling"])
@pytest.mark.parametrize(
    "granularity,replay", [("token", "mask"), ("microbatch", "slice")]
)
@pytest.mark.parametrize("parallel_projection", [False, True])
def test_forward_and_gradients_use_one_selector(
    monkeypatch, target, selection, granularity, replay, parallel_projection
):
    policy = ReplayPolicy(
        keep_fraction=0.5,
        selection=selection,
        granularity=granularity,
        replay=replay,
        max_inverse_probability=4 if selection == "sampling" else None,
    )
    module = make_module(target, policy, parallel_projection=parallel_projection)
    reference = copy.deepcopy(module)
    x = torch.randn(3, 4, requires_grad=True)
    x_reference = x.detach().clone().requires_grad_()
    captured = []
    original = keap_model.select_replay_factor

    def capture(scores, selected_policy):
        factor = original(scores, selected_policy)
        captured.append(factor.clone())
        return factor

    monkeypatch.setattr(keap_model, "select_replay_factor", capture)
    args = () if target == "ffn" else (None, None)
    actual = module(x, *args)
    with torch.no_grad():
        expected_forward = reference(x_reference, *args)
    torch.testing.assert_close(actual, expected_forward)
    assert len(captured) == 1

    # Backward runs after unrelated random draws. It must not redraw a mask.
    torch.rand(41)
    actual.square().sum().backward()
    assert len(captured) == 1
    factor = captured[0]
    if target == "ffn":
        expected_replay = reference._masked_replay(x_reference, factor)
    else:
        expected_replay = reference._masked_replay(x_reference, factor, None, None)
    (2 * expected_forward.detach() * expected_replay).sum().backward()
    torch.testing.assert_close(x.grad, x_reference.grad)
    for (name, param), (other_name, other) in zip(
        module.named_parameters(), reference.named_parameters()
    ):
        assert name == other_name
        torch.testing.assert_close(param.grad, other.grad)


def test_sampling_cap_and_budget():
    policy = ReplayPolicy(
        keep_fraction=0.5,
        selection="sampling",
        granularity="token",
        replay="mask",
        max_inverse_probability=4,
    )
    scores = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    factors = torch.stack([select_replay_factor(scores, policy) for _ in range(50)])
    assert torch.isfinite(factors).all()
    assert factors.min() >= 0
    assert factors.max() <= 4


@pytest.mark.parametrize(
    "granularity,replay", [("token", "mask"), ("microbatch", "slice")]
)
def test_randk_has_exact_size_and_ignores_scores(granularity, replay):
    policy = ReplayPolicy(
        keep_fraction=0.5,
        selection="randk",
        granularity=granularity,
        replay=replay,
        token_group_size=2 if granularity == "token" else 1,
        unit_group_size=2,
    )
    scores = torch.arange(40, dtype=torch.float32).reshape(5, 8)
    torch.manual_seed(23)
    factor = select_replay_factor(scores, policy)
    torch.manual_seed(23)
    torch.testing.assert_close(factor, select_replay_factor(-scores, policy))
    assert factor.shape == ((5, 8) if granularity == "token" else (8,))
    assert torch.all((factor == 0) | (factor == 2))
    assert torch.all((factor != 0).sum(dim=-1) == 4)
    assert torch.all(factor.sum(dim=-1) == 8)
    torch.testing.assert_close(factor[..., 0::2], factor[..., 1::2])
    if granularity == "token":
        torch.testing.assert_close(factor[0], factor[1])
        torch.testing.assert_close(factor[2], factor[3])


def test_randk_rejects_bernoulli_cap():
    with pytest.raises(ValueError, match="only applies to sampling"):
        ReplayPolicy(
            keep_fraction=0.5,
            selection="randk",
            granularity="token",
            replay="mask",
            max_inverse_probability=4,
        )


def test_sliced_attention_rejects_gqa():
    policy = ReplayPolicy(
        keep_fraction=0.5,
        selection="topk",
        granularity="microbatch",
        replay="slice",
    )
    with pytest.raises(ValueError, match="equal Q and KV"):
        make_module("attention", policy, gqa=True)


def test_token_and_channel_grouping():
    policy = ReplayPolicy(
        keep_fraction=0.5,
        selection="topk",
        granularity="token",
        replay="mask",
        token_group_size=2,
        unit_group_size=2,
    )
    scores = torch.tensor(
        [[8.0, 7.0, 1.0, 2.0], [1.0, 2.0, 8.0, 7.0], [2.0, 1.0, 9.0, 8.0]]
    )
    factor = select_replay_factor(scores, policy)
    assert factor.shape == scores.shape
    torch.testing.assert_close(factor[0], factor[1])
    torch.testing.assert_close(factor[2], torch.tensor([0.0, 0.0, 1.0, 1.0]))
    torch.testing.assert_close(factor[:, 0], factor[:, 1])
    torch.testing.assert_close(factor[:, 2], factor[:, 3])


def test_checkpoint_preserves_rng_for_stochastic_replay():
    draws = []

    def dense(x):
        draw = torch.rand_like(x)
        draws.append(draw)
        return x * draw, torch.ones_like(x)

    def replay(x, factor):
        draw = torch.rand_like(x)
        draws.append(draw)
        return x * draw * factor

    x = torch.randn(3, 4, requires_grad=True)
    output = keap_model._checkpoint_replay(x, dense_forward=dense, replay=replay)
    torch.rand(27)
    output.sum().backward()
    assert len(draws) == 2
    torch.testing.assert_close(draws[0], draws[1])
    torch.testing.assert_close(x.grad, draws[0])


def test_empty_sampled_head_slice_matches_mask(monkeypatch):
    policy = ReplayPolicy(
        keep_fraction=0.5,
        selection="sampling",
        granularity="microbatch",
        replay="slice",
        max_inverse_probability=4,
    )
    module = make_module("attention", policy)
    reference = copy.deepcopy(module)
    monkeypatch.setattr(
        keap_model,
        "select_replay_factor",
        lambda scores, policy: torch.zeros(scores.shape[-1]),
    )
    x = torch.randn(3, 4, requires_grad=True)
    x_reference = x.detach().clone().requires_grad_()
    output = module(x, None)
    output.sum().backward()
    expected = reference._masked_replay(x_reference, torch.zeros(4), None, None)
    expected.sum().backward()
    torch.testing.assert_close(x.grad, x_reference.grad)
    for (_, param), (_, other) in zip(
        module.named_parameters(), reference.named_parameters()
    ):
        torch.testing.assert_close(param.grad, other.grad)


def test_parameter_gradients_when_input_does_not_require_grad():
    policy = ReplayPolicy(
        keep_fraction=0.5,
        selection="topk",
        granularity="microbatch",
        replay="slice",
    )
    module = make_module("ffn", policy)
    module(torch.randn(3, 4)).sum().backward()
    assert all(parameter.grad is not None for parameter in module.parameters())


def test_llama_config_builds_keap_modules():
    attention_policy = ReplayPolicy(
        keep_fraction=0.5,
        selection="topk",
        granularity="token",
        replay="mask",
    )
    ffn_policy = ReplayPolicy(
        keep_fraction=0.5,
        selection="topk",
        granularity="microbatch",
        replay="slice",
    )
    base = build_model_config(
        "debugmodel", parallelism=ParallelismConfig(), seq_len=8, attn_backend="flex"
    )
    configured = apply_keap(
        base, KEAPConfig(attention=attention_policy, feed_forward=ffn_policy)
    )
    block = configured.layers[0].build()
    assert isinstance(block.attention, KEAPAttention)
    assert isinstance(block.feed_forward, KEAPFeedForward)
    block.feed_forward(torch.randn(2, base.dim)).sum().backward()
    assert all(
        parameter.grad is not None for parameter in block.feed_forward.parameters()
    )
