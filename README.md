# KEAP

**Know What You Need: Efficient Activation Checkpointing** is a selective replay implementation for [TorchTitan](https://github.com/pytorch/torchtitan). It keeps the training forward pass dense and exact, then reconstructs only selected attention heads or feed-forward channels during backward. See the [paper](https://arxiv.org/abs/2611.09614) for the method and analysis.

This repository is based on TorchTitan [`97230c2`](https://github.com/pytorch/torchtitan/commit/97230c20a4c69f225df654ad7ddbad4e624eff7f). The implementation lives in [`torchtitan/experiments/keap`](torchtitan/experiments/keap); the remaining training stack comes from upstream TorchTitan.

## Replay modes

| Selection | Granularity | Replay | Effect |
| --- | --- | --- | --- |
| Top-k or capped Bernoulli | Per token | Zero mask | Dense reconstruction with selected contributions to the gradient. |
| Top-k or capped Bernoulli | Per microbatch | Sliced projections | Smaller FFN matrices or attention head projections during reconstruction. |

Token and unit grouping can be configured independently. For FFNs, units are channels; for attention, units are heads. Grouped token selection shares a mask within each token group. Grouped unit selection retains complete channel or head groups. Sliced replay uses one selection for the entire local microbatch. It is the mode that reduces replay matrix dimensions; zero masking provides the fine-grained reference behavior.

Bernoulli replay scales retained contributions by their inverse selection probability. `max_inverse_probability` clips that scale and the selector rejects infeasible probability budgets. The exact forward determines the selector once per checkpoint invocation. Backward reuses that detached selector, and PyTorch preserves RNG state for other stochastic operations inside the checkpoint. A missing selector raises an error instead of silently resampling.

## Use with a TorchTitan recipe

Install this fork as you would [TorchTitan](https://github.com/pytorch/torchtitan#quick-start). Apply KEAP to a model config before building the model:

```python
from torchtitan.experiments.keap import KEAPConfig, ReplayPolicy, apply_keap


def configure_keap(recipe, *, ffn_keep_fraction: float, head_keep_fraction: float):
    recipe.model = apply_keap(
        recipe.model,
        KEAPConfig(
            feed_forward=ReplayPolicy(
                keep_fraction=ffn_keep_fraction,
                selection="topk",
                granularity="microbatch",
                replay="slice",
            ),
            attention=ReplayPolicy(
                keep_fraction=head_keep_fraction,
                selection="topk",
                granularity="token",
                replay="mask",
            ),
        ),
    )
    recipe.activation_remat = None
    return recipe
```

Use `selection="sampling"` and supply `max_inverse_probability` for capped Bernoulli sampling. Set `token_group_size` and `unit_group_size` on a `ReplayPolicy` to group tokens and channels or heads. Keep the upstream activation rematerialization wrapper disabled for KEAP modules, since each KEAP module owns its checkpoint.

TorchTitan's optimizer configuration already supports independent rates for Muon and AdamW. The optional Moonshot Muon learning-rate adjustment is `adjust_lr_fn="match_rms_adamw"`:

```python
from dataclasses import replace
from torchtitan.components.optim import OptimizersContainer


def configure_optimizer_rates(
    muon_config, adamw_config, *, muon_lr: float, adamw_lr: float,
    moonshot_adjustment: bool = False,
):
    return OptimizersContainer.Config(optimizers=[
        replace(
            muon_config,
            lr=muon_lr,
            adjust_lr_fn="match_rms_adamw" if moonshot_adjustment else None,
        ),
        replace(adamw_config, lr=adamw_lr),
    ])
```

Pass existing `DistMuon.Config` and `AdamW.Config` objects with their parameter patterns and Muon bucket/sharding definitions. No experiment optimizer settings or training recipes are included here.

## Validation and scope

Run the CPU replay checks with `python -m pytest -q tests/unit_tests/cpu/experiments/keap`. They compare dense forward values and fixed-selector gradients for Top-k and sampling, zero masking and slicing, FFN and attention, and check that backward does not draw a new selector.

The sliced paths currently require ordinary unsharded `Linear` projections and SwiGLU FFNs. Sliced attention also requires equal query and key/value head counts; zero-mask attention supports grouped-query attention. GPU, tensor-parallel, and distributed throughput are not claimed by the CPU tests. This is a research implementation of approximate backward replay, so evaluate accuracy and performance for the intended model and hardware.

## Attribution

KEAP: Danyal Ahmed and Edouard Oyallon, [*Know What You Need: Efficient Activation Checkpointing*](https://arxiv.org/abs/2611.09614). TorchTitan is copyright Meta Platforms, Inc. and affiliates and remains under the [BSD 3-Clause License](LICENSE).
