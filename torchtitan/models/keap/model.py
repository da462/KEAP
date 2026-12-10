"""KEAP modules for exact-forward, selective checkpoint replay.

Each checkpoint invocation owns its selector.  Random selection occurs once
from the dense forward; replay consumes that detached factor without touching
the sampler.  No module-global cache or RNG-state replay is used for selection.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint

from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.common.activation import SwiGLU
from torchtitan.models.common.attention import GQAttention
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.linear import (
    ColumnParallelLinear,
    Linear,
    RowParallelLinear,
)

from .selection import ReplayPolicy, select_replay_factor


@dataclass(frozen=True, kw_only=True)
class KEAPConfig:
    """Set either policy to ``None`` to leave that submodule unchanged."""

    attention: ReplayPolicy | None = None
    feed_forward: ReplayPolicy | None = None


def _require_sliced_linears(first: Linear, second: Linear, target: str) -> None:
    if (
        type(first) not in (Linear, ColumnParallelLinear)
        or type(second) not in (Linear, RowParallelLinear)
        or spmd_mesh_group(MeshAxisName.TP) is not None
        or isinstance(first.weight, DTensor)
        or isinstance(second.weight, DTensor)
    ):
        raise ValueError(
            f"sliced KEAP {target} requires unsharded dense Linear projections"
        )


def _checkpoint_replay(
    x: torch.Tensor,
    *,
    dense_forward: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    replay: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Bind one detached selector to one reentrant checkpoint invocation."""

    factor_slot: list[torch.Tensor] = []

    def run(input_tensor: torch.Tensor, _grad_token: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled():
            if len(factor_slot) != 1:
                raise RuntimeError("KEAP replay has no selector from its dense forward")
            return replay(input_tensor, factor_slot[0])
        if factor_slot:
            raise RuntimeError("KEAP dense forward tried to replace its selector")
        output, factor = dense_forward(input_tensor)
        factor_slot.append(factor.detach())
        return output

    # Reentrant checkpoint needs an autograd input even if this module is the
    # first trainable operation and its input does not require gradients.
    grad_token = x.new_zeros((), requires_grad=True)
    return checkpoint(
        run,
        x,
        grad_token,
        use_reentrant=True,
        preserve_rng_state=True,
    )


class KEAPFeedForward(DenseFeedForward):
    """SwiGLU FFN with token masking or microbatch-wide sliced replay."""

    @dataclass(kw_only=True, slots=True)
    class Config(DenseFeedForward.Config):
        policy: ReplayPolicy

    def __init__(self, config: Config):
        super().__init__(config)
        self.policy = config.policy

    def _dense_with_factor(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        activation = self.activation_fn(self.w13(x))
        with torch.no_grad():
            if self.policy.selection == "randk":
                scores = activation.detach()
            else:
                column_norm = self.w2.weight.detach().float().norm(dim=0)
                scores = activation.detach().float().abs() * column_norm
            factor = select_replay_factor(scores, self.policy)
        return self.w2(activation), factor

    def _masked_replay(self, x: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
        activation = self.activation_fn(self.w13(x))
        if factor.ndim == 1:
            factor = factor.unsqueeze(0)
        return self.w2(activation * factor.to(dtype=activation.dtype))

    def _sliced_replay(self, x: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
        _require_sliced_linears(self.w13, self.w2, "FFN")
        if type(self.activation_fn) is not SwiGLU:
            raise ValueError("sliced KEAP FFN requires SwiGLU")
        if self.w13.weight.ndim != 3 or self.w2.weight.ndim != 2:
            raise ValueError("sliced KEAP FFN requires dense projection weights")
        selected = torch.nonzero(factor, as_tuple=False).flatten()
        w13 = self.w13.weight.index_select(1, selected)
        b13 = None if self.w13.bias is None else self.w13.bias.index_select(1, selected)
        gate_up = F.linear(
            x,
            w13.flatten(0, 1),
            None if b13 is None else b13.flatten(),
        ).unflatten(-1, (2, selected.numel()))
        gate, up = gate_up.unbind(-2)
        activation = F.silu(gate) * up
        activation = activation * factor.index_select(0, selected).to(
            dtype=activation.dtype
        )
        w2 = self.w2.weight.index_select(1, selected)
        return F.linear(activation, w2, self.w2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or not torch.is_grad_enabled():
            return super().forward(x)
        replay = (
            self._sliced_replay
            if self.policy.replay == "slice"
            else self._masked_replay
        )
        return _checkpoint_replay(
            x,
            dense_forward=self._dense_with_factor,
            replay=replay,
        )


class KEAPAttention(GQAttention):
    """Attention with exact dense forward and selected replay heads."""

    @dataclass(kw_only=True, slots=True)
    class Config(GQAttention.Config):
        policy: ReplayPolicy

    def __init__(self, config: Config):
        super().__init__(config)
        self.policy = config.policy
        if self.policy.replay == "slice" and self.n_heads != self.n_kv_heads:
            raise ValueError(
                "sliced KEAP attention requires equal Q and KV head counts"
            )

    def _dense_context(
        self,
        x: torch.Tensor,
        attention_metadata,
        positions: torch.Tensor | None,
    ) -> torch.Tensor:
        q, k, v = self.qkv_linear(x)
        if self.q_norm is not None or self.k_norm is not None:
            assert self.q_norm is not None and self.k_norm is not None
            q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None:
            q, k = self.rope(q, k, positions)
        return self.inner_attention(
            q,
            k,
            v,
            attention_metadata=attention_metadata,
            scale=self.scaling,
            enable_gqa=self.enable_gqa,
        ).contiguous()

    def _scores(self, context: torch.Tensor) -> torch.Tensor:
        num_heads = context.shape[-2]
        if (
            self.wo.weight.ndim != 2
            or self.wo.weight.shape[1] != num_heads * self.head_dim
        ):
            raise ValueError("KEAP attention requires an unsharded output projection")
        # ||W_h c_h||^2 = c_h^T (W_h^T W_h) c_h.  The Gram form avoids a
        # potentially very large [tokens, heads, model_dim] temporary.
        blocks = (
            self.wo.weight.detach()
            .float()
            .view(self.wo.weight.shape[0], num_heads, self.head_dim)
        )
        gram = torch.einsum("dhv,dhw->hvw", blocks, blocks)
        context = context.detach().float()
        squared = torch.einsum("thv,hvw,thw->th", context, gram, context)
        return squared.clamp_min(0).sqrt()

    def _dense_with_factor(
        self, x: torch.Tensor, attention_metadata, positions: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        context = self._dense_context(x, attention_metadata, positions)
        with torch.no_grad():
            scores = (
                context.detach()[..., 0]
                if self.policy.selection == "randk"
                else self._scores(context)
            )
            factor = select_replay_factor(scores, self.policy)
        return self.wo(context.flatten(-2)), factor

    def _masked_replay(
        self,
        x: torch.Tensor,
        factor: torch.Tensor,
        attention_metadata,
        positions: torch.Tensor | None,
    ) -> torch.Tensor:
        context = self._dense_context(x, attention_metadata, positions)
        if factor.ndim == 1:
            factor = factor.unsqueeze(0)
        context = context * factor.unsqueeze(-1).to(dtype=context.dtype)
        return self.wo(context.flatten(-2))

    def _sliced_replay(
        self,
        x: torch.Tensor,
        factor: torch.Tensor,
        attention_metadata,
        positions: torch.Tensor | None,
    ) -> torch.Tensor:
        _require_sliced_linears(self.qkv_linear.wqkv, self.wo, "attention")
        qkv_weight = self.qkv_linear.wqkv.weight
        if (
            qkv_weight.ndim != 2
            or qkv_weight.shape[0] != 3 * self.n_heads * self.head_dim
        ):
            raise ValueError("sliced KEAP attention requires dense fused QKV weights")
        if not torch.any(factor):
            return self._masked_replay(x, factor, attention_metadata, positions)
        selected = torch.nonzero(factor, as_tuple=False).flatten()
        weight = qkv_weight.view(
            self.n_heads, 3, self.head_dim, qkv_weight.shape[-1]
        ).index_select(0, selected)
        qkv_bias = self.qkv_linear.wqkv.bias
        bias = (
            None
            if qkv_bias is None
            else qkv_bias.view(self.n_heads, 3, self.head_dim)
            .index_select(0, selected)
            .flatten()
        )
        packed = F.linear(x, weight.flatten(0, 2), bias).view(
            x.shape[0], selected.numel(), 3, self.head_dim
        )
        q, k, v = packed.unbind(-2)
        if self.q_norm is not None or self.k_norm is not None:
            assert self.q_norm is not None and self.k_norm is not None
            q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None:
            q, k = self.rope(q, k, positions)
        context = self.inner_attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            attention_metadata=attention_metadata,
            scale=self.scaling,
            enable_gqa=False,
        ).contiguous()
        context = context * factor.index_select(0, selected).view(1, -1, 1).to(
            dtype=context.dtype
        )
        output_weight = self.wo.weight.view(
            self.wo.weight.shape[0], self.n_heads, self.head_dim
        ).index_select(1, selected)
        return F.linear(context.flatten(-2), output_weight.flatten(1), self.wo.bias)

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.training or not torch.is_grad_enabled():
            return super().forward(x, attention_metadata, positions)

        def capture(input_tensor: torch.Tensor):
            return self._dense_with_factor(input_tensor, attention_metadata, positions)

        def replay(input_tensor: torch.Tensor, factor: torch.Tensor):
            method = (
                self._sliced_replay
                if self.policy.replay == "slice"
                else self._masked_replay
            )
            return method(input_tensor, factor, attention_metadata, positions)

        return _checkpoint_replay(x, dense_forward=capture, replay=replay)


def _attention_config(config: GQAttention.Config, policy: ReplayPolicy):
    return KEAPAttention.Config(
        dim=config.dim,
        n_heads=config.n_heads,
        n_kv_heads=config.n_kv_heads,
        head_dim=config.head_dim,
        qkv_linear=config.qkv_linear,
        wo=config.wo,
        qk_norm=config.qk_norm,
        inner_attention=config.inner_attention,
        rope=config.rope,
        param_init=config.param_init,
        sharding_config=config.sharding_config,
        preserve_dtype_params=config.preserve_dtype_params,
        policy=policy,
    )


def _feed_forward_config(config: DenseFeedForward.Config, policy: ReplayPolicy):
    return KEAPFeedForward.Config(
        w13=config.w13,
        w2=config.w2,
        activation_fn=config.activation_fn,
        param_init=config.param_init,
        sharding_config=config.sharding_config,
        preserve_dtype_params=config.preserve_dtype_params,
        policy=policy,
    )


def apply_keap(model_config: Decoder.Config, config: KEAPConfig) -> Decoder.Config:
    """Return a decoder config with KEAP on the selected submodules."""

    layers = []
    for layer in model_config.layers:
        attention = layer.attention
        feed_forward = layer.feed_forward
        if config.attention is not None:
            if not isinstance(attention, GQAttention.Config):
                raise ValueError("KEAP attention requires GQAttention.Config")
            attention = _attention_config(attention, config.attention)
        if config.feed_forward is not None:
            if not isinstance(feed_forward, DenseFeedForward.Config):
                raise ValueError("KEAP FFN requires DenseFeedForward.Config")
            feed_forward = _feed_forward_config(feed_forward, config.feed_forward)
        layers.append(replace(layer, attention=attention, feed_forward=feed_forward))
    return replace(model_config, layers=layers)
