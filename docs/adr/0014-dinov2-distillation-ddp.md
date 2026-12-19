# ADR-0014: Distil a frozen DINOv2 teacher into a small CNN student with PyTorch DDP

- **Status:** Partly superseded. The student network is decided by
  [ADR-0016](0016-student-architecture.md) and the anomaly score by
  [ADR-0017](0017-student-anomaly-score.md), both implemented and measured on the laptop in
  [EXP-009](../experiments/EXP-009-distilled-student-mps.md), where the student failed the stage-1
  gate on escapes. Training with DDP on Kaggle's
  2 × T4 is implemented and tested on the CPU but still Proposed: its run,
  [EXP-010](../experiments/EXP-010-distilled-student-ddp-kaggle.md), has not happened.
- **Date:** 2026-12-17

## Context

PatchCore's cost on a station is the WideResNet-50 backbone plus a nearest-neighbour search
over a memory bank that grows with the number of good images. The WRN-50 ImageNet weights also
carry non-commercial terms. A small network that runs in a few milliseconds in INT8, with
weights we trained ourselves on top of a permissively licensed teacher, fits the edge story
better. Distributed training is also a skill the project wants to show for real.

## Decision (proposed)

- **Teacher:** DINOv2 ViT-S/14 or ViT-B/14 (Apache-2.0), frozen; patch features at stride 14.
- **Student:** a small CNN (EfficientAD-style patch description network, about 2–8 M
  parameters) trained to reproduce the teacher's patch features on good parts only; anomaly
  score = student–teacher disagreement (plus an autoencoder branch for logical defects, as in
  EfficientAD, if needed).
- **Training:** PyTorch DistributedDataParallel on Kaggle's free 2 × T4 (NCCL), mixed precision,
  seeded; the same script runs single-process on the laptop for tests.
- **Ablation:** student size against the accuracy lost in INT8 ([ADR-0010](0010-int8-ptq-before-qat.md)).
- **Gate:** at α = 1 %, escape rate within the PatchCore baseline's interval (EXP-001) at a
  fraction of its latency; or a written negative result.

## Alternatives considered

- **Keep PatchCore and shrink the bank.** Simple, and EXP-002 measures it; still needs WRN-50.
- **Distil from WRN-101 like EfficientAD.** Keeps ImageNet-licensed weights in the chain.
- **Fine-tune DINOv2 directly.** Too large for the target devices.

## Consequences

- Positive: small, fast, permissively licensed student; DDP on real hardware.
- Negative: training adds a GPU dependency (Kaggle quotas) and new failure modes (collapse,
  overfitting to fit images).

## Links

- Oquab et al., "DINOv2" (arXiv:2304.07193); Batzner et al., "EfficientAD" (WACV 2024,
  arXiv:2303.14535) · [PLAN](../PLAN.md)
