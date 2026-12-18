"""Student training: one process on the laptop, or PyTorch DDP under ``torchrun``.

The same function runs in both settings. Under ``torchrun`` every process reads ``RANK``,
``WORLD_SIZE`` and ``LOCAL_RANK`` from the environment, joins the process group (NCCL on CUDA,
gloo on the CPU) and wraps the student in ``DistributedDataParallel``:

* **Data:** a ``DistributedSampler`` gives each rank a disjoint shard of the training images,
  reshuffled every epoch from the run seed (``set_epoch``); ``batch_size`` is per rank.
* **Seeding:** every rank seeds with the run seed before building the student, so all replicas
  start identical (DDP also broadcasts rank 0's weights); afterwards each rank reseeds with
  ``seed * 1000 + rank + 1`` for anything random that should differ between ranks.
* **Gradients:** DDP averages them across ranks after ``backward``. The student has no batch
  norm, so a step on two half-batches equals a step on the full batch
  (``tests/test_distill_ddp.py``).
* **Rank 0 only:** MLflow logging, the per-epoch resume checkpoint and the final checkpoint;
  the other ranks wait at a barrier.
* **Collectives:** a forward pass through the DDP wrapper is a collective. Anything that may
  run a different number of times on different ranks (validation on uneven shards) uses the
  bare module instead, or the ranks deadlock (FAIL-009).

Leakage rule: a student for seed ``s`` trains only on the **fit** images of seed ``s`` of every
category (``gutteil.data.splits``). Calibration and test images are never read here, so the
calibration scores later come from images neither the student nor the memory bank has seen. A
seeded 5 % of the fit images is held out to monitor the distillation loss; nothing is
selected on it.
"""

from __future__ import annotations

import hashlib
import inspect
import math
import os
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.data.distributed import DistributedSampler

from gutteil.data.contracts import check_disjoint
from gutteil.data.splits import DEFAULT_CAL_FRACTION, DEFAULT_MIN_CAL, make_split
from gutteil.data.visa import Sample
from gutteil.device import select_device
from gutteil.distill.cache import CategoryCache, open_category
from gutteil.distill.student import StudentConfig, StudentNet, parameter_count
from gutteil.errors import LeakageError
from gutteil.logs import get_logger
from gutteil.tracking import Tracker, peak_rss_mb

log = get_logger(__name__)

CHECKPOINT_FORMAT = 1
Item = tuple[str, int]  # (category, row in that category's cache)


@dataclass(frozen=True)
class TrainConfig:
    """Everything that defines one student training run."""

    cache_dir: Path
    out_dir: Path
    categories: tuple[str, ...]
    seed: int = 0
    epochs: int = 30
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_fraction: float = 0.03
    grad_clip: float | None = 5.0
    val_fraction: float = 0.05
    num_workers: int = 0
    amp: bool = False
    max_steps: int | None = None
    resume: bool = True
    cal_fraction: float = DEFAULT_CAL_FRACTION
    min_cal: int = DEFAULT_MIN_CAL
    student: StudentConfig = field(default_factory=StudentConfig)

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly form for logs, checkpoints and results files."""
        out = asdict(self)
        out["cache_dir"] = str(self.cache_dir)
        out["out_dir"] = str(self.out_dir)
        out["categories"] = list(self.categories)
        out["student"] = self.student.to_dict()
        return out


@dataclass(frozen=True, slots=True)
class DistEnv:
    """Position of this process in a (possibly single-process) job."""

    rank: int = 0
    world_size: int = 1
    local_rank: int = 0

    @property
    def is_main(self) -> bool:
        """Rank 0 logs and writes checkpoints."""
        return self.rank == 0

    @property
    def distributed(self) -> bool:
        """True when more than one process takes part."""
        return self.world_size > 1


def dist_env() -> DistEnv:
    """Read the rank layout that ``torchrun`` puts into the environment (defaults: 1 process)."""
    return DistEnv(
        rank=int(os.environ.get("RANK", "0")),
        world_size=int(os.environ.get("WORLD_SIZE", "1")),
        local_rank=int(os.environ.get("LOCAL_RANK", "0")),
    )


def resolve_device(name: str) -> torch.device:
    """``cuda`` (this process's ``LOCAL_RANK``) when asked for or available, else MPS or CPU.

    ``gutteil.device.select_device`` only knows MPS and CPU, the laptop's devices; training and
    evaluation on Kaggle need CUDA as well.
    """
    if name == "cuda" or (name == "auto" and torch.cuda.is_available()):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device is visible")
        local = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local)
        return torch.device("cuda", local)
    return select_device(name)


def init_distributed(env: DistEnv, device: torch.device, init_method: str = "env://") -> None:
    """Join the process group: NCCL for CUDA devices, gloo otherwise."""
    backend = "nccl" if device.type == "cuda" else "gloo"
    dist.init_process_group(
        backend, init_method=init_method, rank=env.rank, world_size=env.world_size
    )
    log.info("process_group_ready", extra={"backend": backend, **asdict(env)})


def no_buffer_sync() -> dict[str, Any]:
    """DDP keyword that skips the per-forward buffer broadcast, for old and new PyTorch.

    The student's only buffers are the constant input normalisation, so there is nothing to
    broadcast on each step. PyTorch 2.16 renamed ``broadcast_buffers`` to
    ``forward_sync_buffers``; Kaggle images ship older versions.
    """
    params = inspect.signature(DistributedDataParallel.__init__).parameters
    key = "forward_sync_buffers" if "forward_sync_buffers" in params else "broadcast_buffers"
    return {key: False}


def seed_everything(seed: int) -> None:
    """Seed Python's and PyTorch's generators (NumPy code here uses explicit generators)."""
    random.seed(seed)
    torch.manual_seed(seed)


def training_items(
    samples: Sequence[Sample],
    caches: Mapping[str, CategoryCache],
    seed: int,
    val_fraction: float,
    cal_fraction: float = DEFAULT_CAL_FRACTION,
    min_cal: int = DEFAULT_MIN_CAL,
) -> tuple[list[Item], list[Item]]:
    """(train, validation) items from the fit images of ``seed``; calibration is never used."""
    fit_items: list[Item] = []
    for category, cache in caches.items():
        split = make_split(samples, category, seed, cal_fraction, min_cal)
        row_of = cache.row_of()
        fit_keys = [s.key for s in split.fit]
        cal_keys = {s.key for s in split.calibration}
        check_disjoint({"fit": fit_keys, "calibration": cal_keys})
        missing = [k for k in fit_keys if k not in row_of]
        if missing:
            raise LeakageError(f"{category}: fit image {missing[0]} is not in the cache")
        fit_items.extend((category, row_of[k]) for k in fit_keys)
    fit_items.sort()
    rng = np.random.default_rng([seed, 7])
    order = rng.permutation(len(fit_items))
    n_val = round(val_fraction * len(fit_items))
    val = sorted(fit_items[i] for i in order[:n_val])
    train = sorted(fit_items[i] for i in order[n_val:])
    return train, val


def items_digest(items: Sequence[Item], caches: Mapping[str, CategoryCache]) -> str:
    """SHA-256 over the image keys a student trained on (recorded in checkpoints)."""
    digest = hashlib.sha256()
    for category, row in items:
        digest.update(caches[category].keys[row].encode() + b"\n")
    return digest.hexdigest()


class DistillDataset(Dataset[tuple[Tensor, Tensor]]):
    """(uint8 image (3, S, S), float16 teacher features (C, h, w)) per item."""

    def __init__(self, caches: Mapping[str, CategoryCache], items: Sequence[Item]) -> None:
        self.caches = dict(caches)
        self.items = list(items)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        category, row = self.items[index]
        cache = self.caches[category]
        image = torch.from_numpy(cache.images.read([row])[0]).permute(2, 0, 1)
        return image, torch.from_numpy(cache.teacher.read([row])[0])


def channel_stats(
    caches: Mapping[str, CategoryCache], items: Sequence[Item], chunk: int = 64
) -> tuple[Tensor, Tensor]:
    """Per-channel mean and standard deviation of the teacher features over ``items``."""
    total = 0
    s1: npt.NDArray[np.float64] | None = None
    s2: npt.NDArray[np.float64] | None = None
    by_cat: dict[str, list[int]] = {}
    for category, row in items:
        by_cat.setdefault(category, []).append(row)
    for category, rows in by_cat.items():
        for start in range(0, len(rows), chunk):
            feats = caches[category].teacher.read(rows[start : start + chunk]).astype(np.float64)
            c = feats.shape[1]
            flat = feats.transpose(1, 0, 2, 3).reshape(c, -1)
            s1 = flat.sum(axis=1) if s1 is None else s1 + flat.sum(axis=1)
            s2 = (flat**2).sum(axis=1) if s2 is None else s2 + (flat**2).sum(axis=1)
            total += flat.shape[1]
    if s1 is None or s2 is None or total == 0:
        raise ValueError("no teacher features to standardise")
    mean = s1 / total
    std = np.sqrt(np.maximum(s2 / total - mean**2, 1e-12))
    return torch.from_numpy(mean).float(), torch.from_numpy(std).float()


def distill_loss(pred: Tensor, target: Tensor) -> Tensor:
    """Mean squared error between student output and standardised teacher features."""
    return ((pred.float() - target) ** 2).mean()


def prepare_batch(
    images: Tensor, feats: Tensor, mean: Tensor, std: Tensor, device: torch.device
) -> tuple[Tensor, Tensor]:
    """uint8 images -> float [0, 1]; fp16 teacher features -> standardised float32 targets."""
    x = images.to(device, non_blocking=True).float().div_(255.0)
    t = feats.to(device, non_blocking=True).float()
    t = (t - mean.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)
    return x, t


def forward_backward(
    model: nn.Module,
    x: Tensor,
    target: Tensor,
    scaler: torch.amp.GradScaler | None = None,
) -> Tensor:
    """One forward and backward pass; returns the (unscaled) loss, detached."""
    device_type = x.device.type
    if scaler is not None:
        with torch.autocast(device_type=device_type, dtype=torch.float16):
            pred = model(x)
        loss = distill_loss(pred, target)
        torch.autograd.backward(scaler.scale(loss))
    else:
        loss = distill_loss(model(x), target)
        torch.autograd.backward(loss)
    return loss.detach()


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Linear warm-up, then cosine decay to 1 % of the peak learning rate."""
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _mean_across_ranks(total: float, count: int, env: DistEnv, device: torch.device) -> float:
    if env.distributed:
        buf = torch.tensor([total, float(count)], dtype=torch.float64, device=device)
        dist.all_reduce(buf)
        total, count = float(buf[0]), int(buf[1])
    return total / max(count, 1)


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    loader: DataLoader[Any],
    mean: Tensor,
    std: Tensor,
    device: torch.device,
    env: DistEnv,
) -> float:
    """Distillation loss over a loader, averaged over all ranks' images."""
    was_training = model.training
    model.eval()
    running = torch.zeros((), dtype=torch.float64, device="cpu")
    count = 0
    for images, feats in loader:
        x, t = prepare_batch(images, feats, mean, std, device)
        running += float(distill_loss(model(x), t)) * x.shape[0]
        count += x.shape[0]
    total = float(running)
    model.train(was_training)
    return _mean_across_ranks(total, count, env, device)


def _unwrap(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


def save_checkpoint(path: Path, payload: Mapping[str, Any]) -> None:
    """Write atomically (temporary file, then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), tmp)
    tmp.replace(path)


def load_checkpoint(path: Path) -> dict[str, Any]:
    """Load a checkpoint with ``weights_only=True`` (tensors and plain Python values only)."""
    raw: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
    if raw.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: unknown checkpoint format {raw.get('format')}")
    return raw


def load_student(path: Path) -> tuple[StudentNet, dict[str, Any]]:
    """Student network and checkpoint metadata from a final checkpoint."""
    raw = load_checkpoint(path)
    model = StudentNet(StudentConfig(**raw["student_config"]))
    model.load_state_dict(raw["state_dict"])
    return model.eval(), raw


def weights_digest(model: nn.Module) -> str:
    """SHA-256 over a model's state dict (names and float32 values), device-independent."""
    digest = hashlib.sha256()
    for name, value in sorted(_unwrap(model).state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def checkpoint_paths(cfg: TrainConfig) -> tuple[Path, Path]:
    """(final checkpoint, per-epoch resume checkpoint) for this seed."""
    return cfg.out_dir / f"student-seed{cfg.seed}.pt", cfg.out_dir / f"last-seed{cfg.seed}.pt"


def optimiser_step(
    model: nn.Module,
    optimiser: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    grad_clip: float | None,
) -> None:
    """Clip (after unscaling, with mixed precision) and apply the gradients."""
    if scaler is not None:
        scaler.unscale_(optimiser)
    if grad_clip is not None:
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    if scaler is not None:
        scaler.step(optimiser)
        scaler.update()
    else:
        optimiser.step()


@dataclass
class _Progress:
    """Training state that survives a resume."""

    first_epoch: int = 0
    step: int = 0
    history: list[dict[str, float]] = field(default_factory=list)


def _resume(
    path: Path,
    cfg: TrainConfig,
    digest: str,
    model: nn.Module,
    optimiser: torch.optim.Optimizer,
    schedule: torch.optim.lr_scheduler.LRScheduler,
) -> _Progress:
    """Continue from the per-epoch checkpoint if it belongs to this exact run."""
    if not (cfg.resume and path.exists()):
        return _Progress()
    raw = load_checkpoint(path)
    if raw.get("items_sha256") != digest or raw.get("train_config") != cfg.to_dict():
        log.info("resume_skipped", extra={"reason": "checkpoint from a different run"})
        return _Progress()
    _unwrap(model).load_state_dict(raw["state_dict"])
    optimiser.load_state_dict(raw["optimiser"])
    schedule.load_state_dict(raw["schedule"])
    progress = _Progress(int(raw["epoch"]) + 1, int(raw["step"]), list(raw["history"]))
    log.info("training_resumed", extra={"epoch": progress.first_epoch, "step": progress.step})
    return progress


def train_student(
    cfg: TrainConfig,
    samples: Sequence[Sample],
    *,
    device: torch.device,
    env: DistEnv | None = None,
    tracker: Tracker | None = None,
    tags: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Train one student; returns a summary (identical on every rank)."""
    env = env or DistEnv()
    if cfg.amp and device.type != "cuda":
        raise ValueError("mixed precision (amp) is only used on CUDA devices")
    start = time.perf_counter()
    seed_everything(cfg.seed)
    student = StudentNet(cfg.student).to(device)
    model: nn.Module = student
    if env.distributed:
        ids = [device.index] if device.type == "cuda" else None
        model = DistributedDataParallel(student, device_ids=ids, **no_buffer_sync())
    seed_everything(cfg.seed * 1000 + env.rank + 1)

    caches = {c: open_category(cfg.cache_dir, c) for c in cfg.categories}
    train_items, val_items = training_items(
        samples, caches, cfg.seed, cfg.val_fraction, cfg.cal_fraction, cfg.min_cal
    )
    mean_cpu, std_cpu = channel_stats(caches, train_items)
    mean, std = mean_cpu.to(device), std_cpu.to(device)

    train_ds = DistillDataset(caches, train_items)
    sampler: DistributedSampler[tuple[Tensor, Tensor]] = DistributedSampler(
        train_ds, num_replicas=env.world_size, rank=env.rank, shuffle=True, seed=cfg.seed
    )
    loader_kw: dict[str, Any] = {
        "batch_size": cfg.batch_size,
        "num_workers": cfg.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": cfg.num_workers > 0,
    }
    train_loader = DataLoader(train_ds, sampler=sampler, drop_last=True, **loader_kw)
    # Validation shards are strided without padding, so every held-out image counts once.
    val_shard = Subset(
        DistillDataset(caches, val_items), range(env.rank, len(val_items), env.world_size)
    )
    val_loader = DataLoader(val_shard, shuffle=False, **loader_kw)
    if len(train_loader) == 0:
        raise ValueError("fewer training images than one batch per rank")
    total_steps = cfg.epochs * len(train_loader)
    if cfg.max_steps is not None:
        total_steps = min(total_steps, cfg.max_steps)
    warmup = round(cfg.warmup_fraction * total_steps)
    optimiser = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: lr_factor(s, total_steps, warmup)
    )
    scaler = torch.amp.GradScaler(device.type) if cfg.amp else None

    final_path, last_path = checkpoint_paths(cfg)
    digest = items_digest(train_items, caches)
    progress = _resume(last_path, cfg, digest, model, optimiser, schedule)
    meta = {
        "format": CHECKPOINT_FORMAT,
        "seed": cfg.seed,
        "student_config": cfg.student.to_dict(),
        "train_config": cfg.to_dict(),
        "items_sha256": digest,
        "n_train": len(train_items),
        "n_val": len(val_items),
        "target_mean": mean_cpu,
        "target_std": std_cpu,
        "world_size": env.world_size,
    }
    params = {**cfg.to_dict(), "world_size": env.world_size, "n_train": len(train_items)}
    tracker = tracker if (tracker is not None and env.is_main) else Tracker("off", enabled=False)
    with tracker.run(f"student-seed{cfg.seed}", params, dict(tags or {})) as run:
        model.train()
        step, count = progress.step, 0
        for epoch in range(progress.first_epoch, cfg.epochs):
            if step >= total_steps:
                break
            sampler.set_epoch(epoch)
            t0 = time.perf_counter()
            running = torch.zeros((), dtype=torch.float32, device=device)
            count = 0
            for images, feats in train_loader:
                if step >= total_steps:
                    break
                x, t = prepare_batch(images, feats, mean, std, device)
                optimiser.zero_grad(set_to_none=True)
                running += forward_backward(model, x, t, scaler) * x.shape[0]
                optimiser_step(model, optimiser, scaler, cfg.grad_clip)
                schedule.step()
                step += 1
                count += x.shape[0]
            seconds = time.perf_counter() - t0
            record = {
                "epoch": float(epoch),
                "step": float(step),
                "train_loss": _mean_across_ranks(float(running), count, env, device),
                # Validation runs on the bare module: shards may differ in size by one image,
                # and a forward through the DDP wrapper is a collective that would deadlock.
                "val_loss": evaluate_loss(student, val_loader, mean, std, device, env),
                "lr": float(schedule.get_last_lr()[0]),
                "seconds": seconds,
                "images_per_s": count * env.world_size / max(seconds, 1e-9),
            }
            progress.history.append(record)
            if env.is_main:
                log.info("epoch_done", extra={k: round(v, 5) for k, v in record.items()})
                _log_step_metrics(run.run_id, record, epoch)
                state = {
                    "state_dict": _unwrap(model).state_dict(),
                    "optimiser": optimiser.state_dict(),
                    "schedule": schedule.state_dict(),
                }
                save_checkpoint(
                    last_path,
                    {**meta, **state, "history": progress.history, "epoch": epoch, "step": step},
                )
        history = progress.history
        wall = time.perf_counter() - start
        summary: dict[str, Any] = {
            "seed": cfg.seed,
            "world_size": env.world_size,
            "device": device.type,
            "epochs_run": len(history),
            "steps": step,
            "n_train": len(train_items),
            "n_val": len(val_items),
            "items_sha256": digest,
            "parameters": parameter_count(student),
            "final_train_loss": history[-1]["train_loss"] if history else math.nan,
            "final_val_loss": history[-1]["val_loss"] if history else math.nan,
            "history": history,
            "images_last_epoch": count if history else 0,
            "weights_sha256": weights_digest(model),
            "wall_time_s": round(wall, 1),
            "peak_rss_mb": round(peak_rss_mb(), 1),
            "mlflow_run_id": run.run_id,
            "config": cfg.to_dict(),
        }
        if env.is_main:
            final = {**meta, "state_dict": _unwrap(model).state_dict(), "history": history}
            save_checkpoint(final_path, final)
            summary["checkpoint"] = final_path.name
            run.log_metrics(
                {
                    "final_train_loss": summary["final_train_loss"],
                    "final_val_loss": summary["final_val_loss"],
                    "wall_time_s": wall,
                }
            )
    if env.distributed:
        dist.barrier()
    return summary


def _log_step_metrics(run_id: str | None, record: Mapping[str, float], epoch: int) -> None:
    if run_id is None:
        return
    import mlflow  # noqa: PLC0415  # only when tracking is on

    mlflow.log_metrics({k: float(v) for k, v in record.items() if k != "epoch"}, step=epoch)
