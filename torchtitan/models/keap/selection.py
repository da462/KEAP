"""Selection rules for approximate activation rematerialization.

Selectors are computed from the exact forward pass.  The returned replay factor
is detached and must be reused unchanged when the checkpoint is reconstructed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch

Selection = Literal["topk", "randk", "sampling"]
Granularity = Literal["token", "microbatch"]
Replay = Literal["mask", "slice"]


@dataclass(frozen=True, kw_only=True)
class ReplayPolicy:
    """One module's selector and replay implementation.

    ``max_inverse_probability`` bounds a sampled component's replay weight.
    It is required for Bernoulli sampling and unused for Top-k and Rand-k.
    """

    keep_fraction: float
    selection: Selection
    granularity: Granularity
    replay: Replay
    max_inverse_probability: float | None = None
    token_group_size: int = 1
    unit_group_size: int = 1

    def __post_init__(self) -> None:
        if not math.isfinite(self.keep_fraction) or not 0 < self.keep_fraction <= 1:
            raise ValueError("keep_fraction must be finite and in (0, 1]")
        if self.selection not in {"topk", "randk", "sampling"}:
            raise ValueError("selection must be 'topk', 'randk', or 'sampling'")
        if self.granularity not in {"token", "microbatch"}:
            raise ValueError("granularity must be 'token' or 'microbatch'")
        if self.replay not in {"mask", "slice"}:
            raise ValueError("replay must be 'mask' or 'slice'")
        if self.replay == "slice" and self.granularity != "microbatch":
            raise ValueError("sliced replay requires a microbatch-wide selector")
        if self.selection == "sampling":
            cap = self.max_inverse_probability
            if cap is None or not math.isfinite(cap) or cap < 1:
                raise ValueError(
                    "sampling requires a finite max_inverse_probability >= 1"
                )
        elif self.max_inverse_probability is not None:
            raise ValueError("max_inverse_probability only applies to sampling")
        if self.token_group_size < 1 or self.unit_group_size < 1:
            raise ValueError("group sizes must be positive")
        if self.granularity == "microbatch" and self.token_group_size != 1:
            raise ValueError("microbatch selection already groups all tokens")


def _keep_count(num_units: int, fraction: float) -> int:
    if num_units <= 0:
        raise ValueError("the selected dimension must be nonempty")
    return max(1, min(num_units, math.floor(num_units * fraction)))


def _sampling_probabilities(
    scores: torch.Tensor, *, keep_count: int, max_inverse_probability: float
) -> torch.Tensor:
    """Solve the clipped Bernoulli budget independently for each score row."""

    num_units = scores.shape[-1]
    if keep_count == num_units:
        return torch.ones_like(scores, dtype=torch.float32)
    min_prob = 1.0 / max_inverse_probability
    if keep_count < num_units * min_prob:
        raise ValueError(
            "the requested keep budget is infeasible under the probability cap"
        )

    scores = scores.detach().float()
    if not torch.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("sampling scores must be finite and nonnegative")
    mean = scores.mean(dim=-1, keepdim=True)
    normalized = torch.where(
        mean > 0, scores / mean.clamp_min(torch.finfo(torch.float32).tiny), 1
    )
    normalized = normalized.clamp_min(torch.finfo(torch.float32).eps)

    lower = torch.zeros_like(mean)
    upper = 1 / normalized.amin(dim=-1, keepdim=True)
    # A monotone bisection solves sum_i clamp(tau * score_i, p_min, 1) = k.
    for _ in range(64):
        middle = (lower + upper) / 2
        expected = (
            (middle * normalized).clamp(min=min_prob, max=1).sum(dim=-1, keepdim=True)
        )
        lower = torch.where(expected < keep_count, middle, lower)
        upper = torch.where(expected >= keep_count, middle, upper)
    return (upper * normalized).clamp(min=min_prob, max=1)


def select_replay_factor(scores: torch.Tensor, policy: ReplayPolicy) -> torch.Tensor:
    """Select channels or heads from exact-forward scores.

    The leading dimension denotes packed tokens.  Microbatch selection reduces
    their scores with an L2 norm and returns one factor shared by all tokens.
    Rand-k draws exactly k groups and scales them by n/k. Sampling stores the
    Bernoulli mask divided by its (clipped) probability. Rand-k uses only the
    tensor's shape and device; its values need not contain importance scores.
    """

    if scores.ndim != 2 or scores.shape[0] == 0 or scores.shape[-1] == 0:
        raise ValueError("scores must have shape [nonempty tokens, nonempty units]")
    num_tokens, num_units = scores.shape
    if num_units % policy.unit_group_size:
        raise ValueError("selected dimension must be divisible by unit_group_size")
    num_groups = num_units // policy.unit_group_size
    keep_count = _keep_count(num_groups, policy.keep_fraction)
    if policy.selection == "randk":
        num_rows = (
            1
            if policy.granularity == "microbatch"
            else math.ceil(num_tokens / policy.token_group_size)
        )
        factor = torch.ones((num_rows, num_groups), device=scores.device)
        if keep_count != num_groups:
            chosen = (
                torch.rand(factor.shape, device=scores.device)
                .topk(keep_count, dim=-1, sorted=False)
                .indices
            )
            factor.zero_().scatter_(-1, chosen, num_groups / keep_count)
    else:
        scores = scores.detach().float()
        if not torch.isfinite(scores).all() or (scores < 0).any():
            raise ValueError("selection scores must be finite and nonnegative")
        if policy.granularity == "microbatch":
            scores = scores.square().sum(dim=0, keepdim=True).sqrt()
        elif policy.token_group_size > 1:
            scores = torch.stack(
                [
                    part.square().sum(dim=0).sqrt()
                    for part in scores.split(policy.token_group_size)
                ]
            )
        if policy.unit_group_size > 1:
            scores = scores.unflatten(-1, (-1, policy.unit_group_size))
            scores = scores.square().sum(dim=-1).sqrt()

        if keep_count == num_groups:
            factor = torch.ones_like(scores)
        elif policy.selection == "topk":
            chosen = torch.topk(scores, k=keep_count, dim=-1, sorted=False).indices
            factor = torch.zeros_like(scores)
            factor.scatter_(-1, chosen, 1)
        else:
            assert policy.max_inverse_probability is not None
            probabilities = _sampling_probabilities(
                scores,
                keep_count=keep_count,
                max_inverse_probability=policy.max_inverse_probability,
            )
            drawn = (
                torch.rand(probabilities.shape, device=probabilities.device)
                < probabilities
            )
            factor = drawn.float() / probabilities
    factor = factor.repeat_interleave(policy.unit_group_size, dim=-1)
    if policy.granularity == "microbatch":
        return factor.squeeze(0).detach()
    if policy.token_group_size > 1:
        factor = factor.repeat_interleave(policy.token_group_size, dim=0)[:num_tokens]
    return factor.detach()
