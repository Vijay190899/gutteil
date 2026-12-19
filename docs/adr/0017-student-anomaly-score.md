# ADR-0017: Score the student with PatchCore's memory bank, not with the teacher–student gap

- **Status:** Accepted (implemented in `gutteil.distill.experiment`); measured in [EXP-009](../experiments/EXP-009-distilled-student-mps.md)
- **Date:** 2026-12-18

## Context

A distilled student ([ADR-0016](0016-student-architecture.md)) produces a 32 × 32 × 384 feature
map per image. There are two common ways to turn that into an anomaly score:

1. **kNN on student features.** Treat the student as the backbone of PatchCore: a coreset memory
   bank of the fit images' student features per category, image score = the largest
   nearest-neighbour patch distance ([ADR-0004](0004-own-patchcore-implementation.md)).
2. **Teacher–student discrepancy** (Bergmann et al. 2020; STPM; EfficientAD). Train the student
   on good parts only; where it fails to reproduce the teacher, the part is unusual. Image score =
   the largest per-patch squared difference.

What the station runs is what matters: the score must be computable on a €100–250 device at line
speed, in one ONNX graph, with the conformal threshold outside it
([ADR-0009](0009-onnx-interchange-format.md)).

## Decision

- **The deployed score is kNN on student features** (option 1), with PatchCore's settings
  unchanged: 10 % greedy coreset of the fit images, k = 1, maximum over patches, Gaussian-smoothed
  map (σ = 4), split-conformal threshold.
- EXP-009 computes **two reference scores on the same images**, reported but not deployable:
  - the **teacher–student gap** (option 2, with the DINOv2 teacher itself as the teacher);
  - **kNN on the teacher's own features**, to separate "DINOv2 features are a poor fit for VisA"
    from "the distillation lost information".

## Alternatives considered

- **Teacher–student gap as the deployed score.** Needs the teacher on the station for every part:
  a ViT-S/14 at 448 px, which is slower than the WideResNet-50 the student is meant to replace
  (timed in EXP-009). That defeats the purpose of distilling. Rejected for deployment, kept as a
  reference.
- **EfficientAD's two-network set-up.** Distil the teacher into a small "teacher network" on a
  large generic image set, then train a per-category student against it; only the two small
  networks run on the station. This needs ImageNet-scale generic images (licence terms again)
  and a second training stage per category. Rejected for this stage; it is the natural next step
  if the gap score turns out much stronger than kNN.
- **Both scores combined.** Needs the teacher at inference as well. Rejected for the same reason.
- **kNN on teacher features.** DINOv2 features with a memory bank are a strong anomaly detector
  in the literature (AnomalyDINO, Damm et al. 2025), but that is the expensive model the student
  replaces. Kept as the reference.

## Consequences

- Positive: on the station only the student runs; the scorer, memory-bank export, INT8 path and
  conformal calibration are the code that EXP-001 and EXP-002 already tested.
- Positive: the memory bank shrinks with the feature width: 384 instead of 1,024 floats per patch.
- Negative: the bank still lives in the graph, so size and latency grow with the number of fit
  images, as for PatchCore.
- Negative: the student must map defects it never saw to features far from good patches. A
  student trained only on good parts may instead map them close to something familiar; EXP-009
  measures whether it does.
- **Measured in EXP-009** (12 categories, seeds 0 and 1, no part region for the reference
  scores): kNN on student features reaches a mean image AUROC of 0.762 (0.786 with the part
  region); the teacher–student gap only 0.652, with escapes of 97.0 % at α = 1 %, although its
  maps localise defects better (AU-PRO 0.836 against 0.502); kNN on the teacher's own features
  0.951 (seed 0), above PatchCore's 0.920. The teacher alone takes 120 ms per image on the
  laptop CPU, more than the whole PatchCore graph with a 1 % bank (46 ms). The choice of kNN over
  the gap score holds; the student as trained does not carry enough of the teacher's signal for
  either score.

## Links

- [ADR-0014](0014-dinov2-distillation-ddp.md) · [ADR-0016](0016-student-architecture.md) ·
  [EXP-009](../experiments/EXP-009-distilled-student-mps.md) · `src/gutteil/distill/experiment.py`
- Bergmann et al., "Uninformed Students", CVPR 2020 · Batzner et al., "EfficientAD", WACV 2024 ·
  Damm et al., "AnomalyDINO", WACV 2025
