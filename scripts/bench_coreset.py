"""Micro-benchmark of one k-center greedy step (FAIL-002).

Compares the naive broadcast difference with the matrix-vector expansion used in
``gutteil.patchcore.greedy_select``. Run: ``uv run python scripts/bench_coreset.py``.
"""

from __future__ import annotations

import time

import torch


def step_naive(x: torch.Tensor, mind: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    d = ((x - x[idx]) ** 2).sum(1, dtype=torch.float32)
    torch.minimum(mind, d, out=mind)
    return torch.argmax(mind)


def step_matvec(
    x: torch.Tensor, xn: torch.Tensor, mind: torch.Tensor, idx: torch.Tensor
) -> torch.Tensor:
    d = xn - 2 * (x @ x[idx]).float() + xn[idx]
    torch.minimum(mind, d, out=mind)
    return torch.argmax(mind)


def main(n: int = 737_000, dim: int = 128, steps: int = 500) -> None:
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for name in devices:
        dev = torch.device(name)
        sync = torch.mps.synchronize if name == "mps" else (lambda: None)
        for dtype in (torch.float32, torch.float16):
            if name == "cpu" and dtype == torch.float16:
                continue
            x = torch.randn(n, dim, device=dev, dtype=dtype)
            xn = x.float().pow(2).sum(1)
            for label in ("naive", "matvec"):
                mind = torch.full((n,), float("inf"), device=dev)
                idx = torch.zeros((), dtype=torch.long, device=dev)
                sync()
                t0 = time.perf_counter()
                for _ in range(steps):
                    if label == "naive":
                        idx = step_naive(x, mind, idx)
                    else:
                        idx = step_matvec(x, xn, mind, idx)
                sync()
                ms = (time.perf_counter() - t0) / steps * 1e3
                print(f"{name:4s} {dtype!s:14s} {label:7s} {ms:7.2f} ms/step  (n={n})")
            del x, xn


if __name__ == "__main__":
    main()
