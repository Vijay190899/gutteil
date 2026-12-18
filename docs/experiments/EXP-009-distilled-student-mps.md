# EXP-009: A DINOv2-distilled CNN student, scored like PatchCore, on one Apple GPU

- **Date:** 2026-12-18
- **Status:** pre-registered (design, primary score and gate fixed before any test image was scored by a student); amended on 2026-12-18 before the run, see below
- **Results files:** `results/EXP-009.json`, `results/EXP-009/scores.csv`, `results/EXP-009-latency.json` (when run) · **MLflow experiment:** `EXP-009`

> [!IMPORTANT]
> **A single-device MPS run, not the planned 2 × T4 DDP run.** The students are trained in one
> process on the laptop's Apple GPU with a bounded budget. The distributed training code is
> tested on the CPU (two gloo processes) but its CUDA run on Kaggle is
> [EXP-010](EXP-010-distilled-student-ddp-kaggle.md), which has **not been run**.

## Question

Can a 3.4 M-parameter CNN, trained from scratch to reproduce DINOv2 patch features on good VisA
parts only, replace WideResNet-50 inside PatchCore without losing the decision quality of
EXP-001, and how much faster is it on a CPU?

## Hypothesis

1. Scored with PatchCore's memory bank, the student keeps the false-reject guarantee (it is a
   property of the conformal threshold, not of the model): pooled FRR interval at α = 1 % and 5 %
   reaches down to α.
2. The student lets more defects through than PatchCore, because it has only ever seen good
   parts and 6,500 images: pooled escape at α = 1 % higher than EXP-001. Falsified if the paired
   difference interval lies at or below zero.
3. The student graph is several times faster than the PatchCore graph on the laptop CPU at the
   same memory-bank ratio, because the embedder has 3.4 M instead of 24.9 M parameters
   (WideResNet-50 up to layer 3) and the bank has 384 instead of 1,024 dimensions.
4. kNN on DINOv2's own features is at least as good as PatchCore (the teacher is not the
   bottleneck); the teacher–student gap score is worse than kNN on student features.

## Design (fixed before scoring any test image)

| Item | Setting |
|---|---|
| Data | VisA, fingerprint `d0e0cb68fd236138`; splits of EXP-001 for **seeds 0 and 1** (same fit / calibration / test images) |
| Categories | all 12 |
| Teacher | DINOv2 ViT-S/14, `facebook/dinov2-small` at revision `ed25f3a3`, SHA-256-pinned safetensors; 448 × 448 input; final-layer patch tokens, 32 × 32 × 384 ([ADR-0016](../adr/0016-student-architecture.md)) |
| Teacher cache | train-good images of all categories, fp16, `data/cache/distill/` (8,659 images, 8.1 GB, 641 s on MPS) |
| Student | `StudentNet`, 3,385,763 parameters, no normalisation layers, random initialisation, 256 × 256 input → 32 × 32 × 384 |
| Training set | per seed s: the **fit** images of seed s of all 12 categories (calibration and test images never read); 5 % of them held out to monitor the loss |
| Objective | mean squared error to the per-channel standardised teacher features (statistics from the training images of that seed) |
| Optimiser | AdamW, learning rate 3e-3, weight decay 1e-4, 3 % linear warm-up, cosine decay to 1 %, gradient clipping at 5, batch 32, **40 epochs**; no augmentation |
| Learning rate choice | pilot of 400 steps on seed 0 at 1e-3, 3e-3 and 1e-2, judged on the held-out fit images' distillation loss only (table below) |
| Primary score | `student_knn_roi` (amended, see below): PatchCore on student features, EXP-001's settings (10 % greedy coreset on a 128-d projection, k = 1, image score = maximum patch distance, σ = 4 maps), patch scores multiplied by the part-region ROI of EXP-004 ([ADR-0017](../adr/0017-student-anomaly-score.md), [ADR-0021](../adr/0021-part-region-roi-in-the-graph.md)); `student_knn` is the same bank without the ROI |
| Reference scores | `student_teacher_gap` (seeds 0, 1); `teacher_knn`, PatchCore on DINOv2 features (seed 0 only) |
| Decision | split-conformal τ at α ∈ {1 %, 5 %} on the calibration images |
| Baselines | PatchCore + ROI from EXP-004 and PatchCore without ROI from EXP-001, each rebuilt from its committed per-image scores for seeds 0 and 1; recomputed thresholds must equal the recorded ones |
| Intervals | 95 % cluster bootstrap over test images (2,000 replicates), seeds averaged per image; paired differences resample the same images for both models (`gutteil.paired`) |
| Latency | pcb1, seed 0: student graph and PatchCore graph, each with a 1 % and a 10 % bank, ONNX FP32 and INT8 (convolutions, 64 fit images), batch 1, 100 timed calls, ONNX Runtime CPU, same session; the teacher alone at 448 px in FP32 |
| Hardware | Apple M5 laptop (10 cores, 16 GB), PyTorch MPS for training and evaluation, ONNX Runtime CPU for latency; one process; shared with other jobs under a heavy-job lock |

**Learning-rate pilot** (seed 0, 400 steps, cosine schedule over the 400 steps; held-out fit
images; not a result, a setting):

| Learning rate | Validation loss after 204 steps | after 400 steps |
|---|---|---|
| 1e-3 | 0.479 | 0.425 |
| 3e-3 | 0.414 | 0.352 |
| 1e-2 | 0.870 | 0.853 |

The loss is in units of the standardised teacher features: 1.0 is what predicting the
per-channel mean scores. At 1e-2 the norm-free network barely leaves that level; 3e-3 is the
best of the three and is used for both seeds. The pilot ran while another job shared the GPU
(70–100 images/s); its checkpoints are discarded.

## Pre-registered stage-1 gate

The PLAN's stage-1 gate for the student is "within the baseline's escape interval at α = 1 %".
In code (`gutteil.distill.experiment.stage1_gate`), on the primary score, all three must hold:

1. **Escape:** the student's pooled escape rate at α = 1 % (seeds 0, 1) is at or below the upper
   end of EXP-001's pooled escape interval at α = 1 %, **48.1 %** (three seeds).
2. **False rejects:** the student's pooled false-reject interval at α = 1 % reaches down to 1 %.
3. **Latency:** the student graph's ONNX Runtime FP32 p50 is below the PatchCore graph's at the
   same 10 % bank ratio, measured in the same session.

Reported whichever way it goes. If the gate fails, the result is recorded as negative and the
PLAN keeps PatchCore as the stage-2 model. The paired difference student − PatchCore on the
same seeds, with its interval, is reported next to the gate. If the part-region ROI of EXP-004 is
adopted on main before this record is final, the comparison is repeated with the ROI on both
sides and both are reported.

## Amendment, 2026-12-18, before the run

Track A's [EXP-004](EXP-004-part-region-roi.md) met its pre-registered criterion, and the
part-region ROI became the pipeline default ([ADR-0021](../adr/0021-part-region-roi-in-the-graph.md)): a
per-category mask, estimated from each seed's fit images only, multiplies the patch scores
before the image score is taken. This record anticipated that case. The amendment was made
and committed before any student had been trained to completion or had scored a test image.
The only student training started (34 s) was stopped and deleted when the queue order
changed.

- **Headline comparison:** student + ROI (`student_knn_roi`) against PatchCore + ROI
  (EXP-004's `roi` variant), on identical images, seeds 0 and 1, and the same calibration
  rule. The ROI is computed exactly as in EXP-004 (`gutteil.roi`, default settings, this
  seed's fit images). Both variants of the student come from the same memory bank
  (`gutteil.roi_eval.evaluate_category_roi` with the student as embedder), so the pair
  without the ROI (student against EXP-001) is reported from the same run.
- **Gate (headline):** criteria 1–3 above, applied to the ROI pair. The escape limit becomes
  the upper end of EXP-004's pooled ROI escape interval at α = 1 %, **46.4 %** (three seeds;
  PatchCore + ROI: 44.4 % [42.4, 46.4]).
- **Gate as first registered:** student without ROI against EXP-001's 48.1 %, reported next
  to it.
- **Latency:** both graphs carry the ROI mask, as a station's graph does.
- **Reference scores** (student–teacher gap, teacher kNN) stay without the ROI and are
  compared with EXP-001.

## Command

```bash
uv run gutteil distill fetch-teacher
uv run gutteil distill cache
uv run gutteil distill train --seed 0 --epochs 40 --lr 0.003
uv run gutteil distill train --seed 1 --epochs 40 --lr 0.003
uv run gutteil distill latency          # results/EXP-009-latency.json
uv run gutteil distill exp009           # results/EXP-009.json; reads the latency file and EXP-004
```

(`make distill` runs all six.)

## Results

Not yet run.

## Links

- [ADR-0014](../adr/0014-dinov2-distillation-ddp.md) · [ADR-0016](../adr/0016-student-architecture.md) ·
  [ADR-0017](../adr/0017-student-anomaly-score.md) · [EXP-001](EXP-001-patchcore-visa-conformal.md) ·
  [EXP-010](EXP-010-distilled-student-ddp-kaggle.md) · [FAIL-009](../failures/FAIL-009-ddp-validation-deadlock.md)
- Code: `src/gutteil/distill/`, `src/gutteil/paired.py`; tests: `tests/test_distill*.py`
