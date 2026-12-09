# Contributing to KEAP

KEAP is a research port built on TorchTitan. Issues and focused pull requests are welcome for replay correctness, supported model configurations, documentation, and measured performance improvements.

## Local checks

Use Python 3.11 or newer. Install TorchTitan's dependencies for full development, or the CPU replay test dependencies for work confined to `torchtitan/experiments/keap`:

```bash
python -m pip install torch numpy spmd_types torch_remat pytest ruff
python -m pytest -q tests/unit_tests/cpu/experiments/keap
ruff check torchtitan/experiments/keap tests/unit_tests/cpu/experiments/keap
ruff format --check torchtitan/experiments/keap tests/unit_tests/cpu/experiments/keap
```

Please include a test that checks gradients against an explicit fixed selector when changing replay behavior. For stochastic paths, verify that recomputation reuses the forward selection. State the model, hardware, and measurement method for performance claims. Keep private experiment configurations and run settings out of pull requests.

For changes to TorchTitan outside this experiment, see the [upstream contribution guide](https://github.com/pytorch/torchtitan/blob/main/CONTRIBUTING.md). Contributions to this repository use the [BSD 3-Clause License](LICENSE).
