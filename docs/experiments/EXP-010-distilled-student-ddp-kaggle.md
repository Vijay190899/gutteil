# EXP-010: The distilled student trained with DDP on 2 × T4 (Kaggle)

- **Date:** 2026-12-18 (planned)
- **Status:** **planned, not run**
- **Results file:** `results/EXP-010.json` (does not exist yet)
- **Runner:** [`kaggle/run_exp010.sh`](../../kaggle/run_exp010.sh), instructions in [`kaggle/README.md`](../../kaggle/README.md)

> [!WARNING]
> **Read EXP-009 before running this.** The single-device run trained the same student to a
> flat validation loss and still failed the stage-1 gate by a wide margin (escape at α = 1 %
> 81.6 % against 42.7 % for PatchCore, both with the part region). More epochs on two GPUs
> are unlikely to close that gap. [EXP-009's decision](EXP-009-distilled-student-mps.md#decision)
> lists the design changes (generic distillation data, a wider student, a second per-category
> student) that should come first; this record and its runner describe the run as written.

## Question

With the full training budget that one laptop GPU cannot give (three seeds, more epochs, mixed
precision on two GPUs), does the distilled student pass the stage-1 gate that
[EXP-009](EXP-009-distilled-student-mps.md) applies?

## Hypothesis

Longer training lowers the distillation loss on held-out fit images below EXP-009's and, through
better features, the escape rate at α = 1 %. The false-reject guarantee holds as in EXP-009,
since it does not depend on the model.

## Setup (as written in the runner; nothing measured yet)

| Item | Setting |
|---|---|
| Data, splits, teacher, student, objective | as in EXP-009; seeds 0, 1, 2 |
| Training | `torchrun --standalone --nproc_per_node=2`, PyTorch DDP over NCCL, `DistributedSampler`, per-GPU batch 32 (global 64), AdamW 3e-3, cosine, float16 autocast with `GradScaler`, 100 epochs (adjustable) |
| Evaluation | `gutteil distill exp009 --experiment EXP-010`: primary score student + ROI paired against PatchCore + ROI (EXP-004, three seeds) and the pair without ROI against EXP-001; gap score for all seeds; stage-1 gate on escape and FRR as amended in EXP-009; no latency (measured on the laptop in EXP-009) |
| Hardware | Kaggle notebook, 2 × NVIDIA T4 (16 GB each), free weekly GPU quota |
| Cost | €0 |

## What is already tested

The DDP code path on the CPU: one step of two gloo processes on half-batches equals the
single-process step on the full batch (gradients and weights after AdamW), and a two-process
training run keeps the replicas identical with rank-0-only checkpoints
(`tests/test_distill_ddp.py`, run in CI). **Not tested anywhere:** NCCL, CUDA, float16
autocast with this network, Kaggle's package versions.

## Results

Not yet run. No EXP-010 number exists; none may be quoted until `results/EXP-010.json` is
committed with its `meta.git_sha`.

## Links

- [EXP-009](EXP-009-distilled-student-mps.md) · [ADR-0014](../adr/0014-dinov2-distillation-ddp.md) ·
  [ADR-0016](../adr/0016-student-architecture.md) · [kaggle/README.md](../../kaggle/README.md)
