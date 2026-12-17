# ADR-0007: Tooling: uv, ruff, strict mypy, pytest with a coverage floor, GitHub Actions

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

The repository must install the same way on a laptop (macOS, Apple silicon, MPS) and on a
Linux CI runner without a GPU, and stay readable and typed as it grows into an edge agent and
fleet services.

## Decision

- **uv** with Python 3.12, a committed `uv.lock`, src layout (`src/gutteil/`).
- **CPU-only PyTorch wheels on Linux** through a uv index with a platform marker; macOS uses
  the default wheels with MPS. CI therefore does not download 2 GB of CUDA libraries.
- **ruff** (lint and format) and **mypy --strict** on the package.
- **pytest** with **≥ 85 % branch-aware coverage** on `gutteil`, enforced in CI. Tests use tiny
  synthetic images and a tiny stand-in CNN, so CI downloads no data and no pretrained weights;
  the WideResNet architecture itself is tested with `weights=None`.
- **GitHub Actions**: lint, type check, tests on every push and pull request.
- **make** targets reproduce everything: `setup`, `lint`, `test`, `data`, `eval`, `edge`,
  `figures`.

## Alternatives considered

- **Poetry / pip-tools.** Slower, and platform-specific torch indexes are clumsier. Rejected.
- **Conda.** Heavier, and not needed without CUDA. Rejected.
- **Running the real backbone in CI.** Needs a 270 MB weight download per run. Rejected; the
  real-data path is exercised by the experiments, whose commands are recorded.

## Consequences

- Positive: a clean checkout runs `make setup test` in minutes on any machine.
- Negative: CI does not exercise MPS-specific code paths; those are covered by the
  experiments on the development machine and marked `pragma: no cover`.

## Links

- `pyproject.toml` · `Makefile` · `.github/workflows/ci.yml` · [COMPUTE](../COMPUTE.md)
