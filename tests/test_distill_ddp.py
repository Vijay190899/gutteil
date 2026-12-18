"""DDP correctness on the CPU: two gloo processes against one process.

``test_ddp_step_matches_full_batch`` is the gradient-parity proof: one step of 2-process DDP,
each rank on half of a batch, gives the same gradients (and the same weights after the
optimiser step) as a single process on the whole batch. It holds exactly because the student
has no batch norm and the loss is a mean over equal halves; the tolerance only absorbs float32
summation order.

``test_ddp_training_run`` runs the real training loop under two processes and checks what DDP
promises beyond one step: replicas stay identical, only rank 0 writes checkpoints, and the
two ranks see disjoint halves of the data.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from gutteil.data.visa import read_split_csv
from gutteil.distill.student import StudentNet
from gutteil.distill.train import (
    DistEnv,
    TrainConfig,
    forward_backward,
    init_distributed,
    load_student,
    optimiser_step,
    seed_everything,
    train_student,
    weights_digest,
)
from tests.conftest import SyntheticVisa, make_synthetic_visa
from tests.distill_helpers import (
    CHANNELS,
    STUDENT_SIZE,
    loopback_for_gloo,
    tiny_cache,
    tiny_student_config,
)

WORLD = 2
BATCH = 8
GRID = STUDENT_SIZE // 8


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(123)
    x = torch.rand(BATCH, 3, STUDENT_SIZE, STUDENT_SIZE, generator=gen)
    t = torch.randn(BATCH, CHANNELS, GRID, GRID, generator=gen)
    return x, t


def _one_step(model: torch.nn.Module, x: torch.Tensor, t: torch.Tensor) -> dict[str, torch.Tensor]:
    """Gradients of one step, then the weights after an AdamW step with clipping."""
    params = dict(model.named_parameters())
    optimiser = torch.optim.AdamW(params.values(), lr=1e-2, weight_decay=1e-4)
    optimiser.zero_grad()
    forward_backward(model, x, t)
    grads = {f"grad/{k}": p.grad.detach().clone() for k, p in params.items() if p.grad is not None}
    optimiser_step(model, optimiser, None, grad_clip=0.5)
    weights = {f"weight/{k}": p.detach().clone() for k, p in params.items()}
    return {**grads, **weights}


def _parity_worker(rank: int, init_file: str, out_dir: str) -> None:
    loopback_for_gloo()
    init_distributed(DistEnv(rank, WORLD, rank), torch.device("cpu"), f"file://{init_file}")
    try:
        seed_everything(0)
        ddp = DistributedDataParallel(StudentNet(tiny_student_config()))
        x, t = _batch()
        half = slice(rank * BATCH // WORLD, (rank + 1) * BATCH // WORLD)
        result = _one_step(ddp, x[half], t[half])
        clean = {k.replace("module.", ""): v for k, v in result.items()}
        torch.save(clean, Path(out_dir) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_ddp_step_matches_full_batch(tmp_path: Path) -> None:
    mp.spawn(_parity_worker, args=(str(tmp_path / "pg"), str(tmp_path)), nprocs=WORLD, join=True)
    seed_everything(0)
    x, t = _batch()
    reference = _one_step(StudentNet(tiny_student_config()), x, t)
    for rank in range(WORLD):
        got = torch.load(tmp_path / f"rank{rank}.pt", weights_only=True)
        assert set(got) == set(reference)
        for name, ref in reference.items():
            torch.testing.assert_close(got[name], ref, rtol=1e-5, atol=1e-6, msg=name)
    # The halves really differ, so equality is not an accident of identical shards.
    seed_everything(0)
    half_only = _one_step(StudentNet(tiny_student_config()), x[: BATCH // 2], t[: BATCH // 2])
    some = next(k for k in reference if k.startswith("grad/"))
    assert not torch.allclose(half_only[some], reference[some])


def _train_worker(rank: int, init_file: str, visa_root: str, csv: str, out_dir: str) -> None:
    loopback_for_gloo()
    env = DistEnv(rank, WORLD, rank)
    init_distributed(env, torch.device("cpu"), f"file://{init_file}")
    try:
        cfg = TrainConfig(
            cache_dir=Path(out_dir) / "cache",
            out_dir=Path(out_dir) / "ckpt",
            categories=("candle",),
            seed=0,
            epochs=2,
            batch_size=4,
            min_cal=20,
            student=tiny_student_config(),
        )
        summary = train_student(cfg, read_split_csv(Path(csv)), device=torch.device("cpu"), env=env)
        keep = ("world_size", "steps", "weights_sha256", "images_last_epoch", "n_train")
        torch.save({k: summary[k] for k in keep}, Path(out_dir) / f"summary{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.slow
def test_ddp_training_run(tmp_path: Path) -> None:
    visa: SyntheticVisa = make_synthetic_visa(tmp_path / "visa", n_train=40, seed=3)
    tiny_cache(visa, tmp_path / "run" / "cache")
    out = tmp_path / "run"
    mp.spawn(
        _train_worker,
        args=(str(tmp_path / "pg"), str(visa.root), str(visa.csv), str(out)),
        nprocs=WORLD,
        join=True,
    )
    summaries = [torch.load(out / f"summary{r}.pt", weights_only=True) for r in range(WORLD)]
    assert all(s["world_size"] == WORLD for s in summaries)
    # Replicas end identical, and identical to what rank 0 wrote.
    assert summaries[0]["weights_sha256"] == summaries[1]["weights_sha256"]
    student, _ = load_student(out / "ckpt" / "student-seed0.pt")
    assert weights_digest(student) == summaries[0]["weights_sha256"]
    # Each rank sees its own half of the training images (drop_last per rank).
    per_rank = (summaries[0]["n_train"] // WORLD) // 4 * 4
    assert [s["images_last_epoch"] for s in summaries] == [per_rank, per_rank]
    # Only rank 0 writes: the checkpoint directory holds one final and one resume file.
    assert sorted(p.name for p in (out / "ckpt").iterdir()) == [
        "last-seed0.pt",
        "student-seed0.pt",
    ]
