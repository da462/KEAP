# KEAP

A [TorchTitan](https://github.com/pytorch/torchtitan) port of **Know What You Need: Efficient Activation Checkpointing**. The method keeps the forward pass exact and reconstructs selected components during backward. Read the [paper](https://arxiv.org/abs/2611.09614).

Based on TorchTitan [`97230c2`](https://github.com/pytorch/torchtitan/commit/97230c20a4c69f225df654ad7ddbad4e624eff7f). The KEAP implementation is in [`torchtitan/models/keap`](torchtitan/models/keap).

## What is included

- Top-k, uniform Rand-k, or capped Bernoulli selection for FFN channels and attention heads.
- Per-token zero masking, with optional token and channel grouping.
- Per-microbatch sliced replay that reduces FFN or attention projection dimensions.
- Checkpoint-local selectors reused in backward, with PyTorch RNG preservation for stochastic recomputation.

## Use

Apply a policy to a TorchTitan model config before building the model:

```python
from torchtitan.models.keap import KEAPConfig, ReplayPolicy, apply_keap


def configure(recipe, *, keep_fraction: float):
    recipe.model = apply_keap(recipe.model, KEAPConfig(
        feed_forward=ReplayPolicy(
            keep_fraction=keep_fraction,
            selection="topk",
            granularity="microbatch",
            replay="slice",
        ),
    ))
    recipe.activation_remat = None
    return recipe
```

Use `selection="randk"` for uniform fixed-size selection, or `selection="sampling"` with `max_inverse_probability` for clipped Bernoulli sampling. Set `token_group_size` or `unit_group_size` for grouped selection. Attention can be configured through `KEAPConfig.attention`.

TorchTitan supports separate Muon and AdamW learning rates. To use the Moonshot Muon adjustment, set `adjust_lr_fn="match_rms_adamw"` on the existing Muon config:

```python
from dataclasses import replace

muon_config = replace(muon_config, lr=muon_lr, adjust_lr_fn="match_rms_adamw")
adamw_config = replace(adamw_config, lr=adamw_lr)
```

## Validation

Run `python -m pytest -q tests/unit_tests/cpu/models/keap`. The tests cover forward values, fixed-selector gradients, sampling, slicing, grouping, and RNG replay. Sliced paths require unsharded `Linear` projections; sliced attention requires equal query and key/value head counts. GPU and distributed performance have not yet been validated.

KEAP is by Danyal Ahmed and Edouard Oyallon. TorchTitan remains under the [BSD 3-Clause License](LICENSE).
