# EXP-009: A DINOv2-distilled CNN student, scored like PatchCore, on one Apple GPU

- **Date:** 2026-12-18
- **Status:** done. The stage-1 gate is **not met** (escapes). Design, primary score and gate were pre-registered before any test image was scored by a student, and amended on 2026-12-18 before the run (see below)
- **Results files:** [`results/EXP-009.json`](../../results/EXP-009.json), [`results/EXP-009/scores.csv`](../../results/EXP-009/scores.csv), [`results/EXP-009-latency.json`](../../results/EXP-009-latency.json) · **MLflow experiment:** `EXP-009`
- **Code version:** `f0840a2812642b62720f2c1eb4fb95daf61cf6e2` (training, latency and evaluation; captured when each run started)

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

Two students (seeds 0 and 1), each evaluated on the 12 categories with its own seed's splits;
95 % cluster-bootstrap intervals over test images (2,000 replicates), seeds averaged per image.
Code `f0840a2` for training, latency and evaluation (one clean worktree). Awake time: training
27 + 26 min, latency 13 min, evaluation 95 min (`time.perf_counter`, which does not advance
while the laptop sleeps); peak resident memory 1.9 GB (training), 4.6 GB (latency), 3.9 GB
(evaluation, from the results file). Source: [`results/EXP-009.json`](../../results/EXP-009.json),
[`results/EXP-009-latency.json`](../../results/EXP-009-latency.json), per-image scores in
[`results/EXP-009/scores.csv`](../../results/EXP-009/scores.csv); tables printed by
`uv run python scripts/distill_tables.py results/EXP-009.json results/EXP-009-latency.json`.

**Stage-1 gate at α = 1 %: passed = False**

student kNN + ROI vs EXP-004 PatchCore + ROI (amended headline).

| Check | Measured | Criterion | Passed |
|---|---|---|---|
| Escape, pooled | 81.6 % | ≤ 46.4 % (upper end of the baseline's interval) | False |
| FRR interval, pooled | lower end 0.6 % | ≤ 1 % | True |
| ONNX FP32 p50, 10 % bank | student 88.3 ms, PatchCore 196.4 ms | student < PatchCore | True |

**Stage-1 gate at α = 1 %: passed = False**

student kNN vs EXP-001 (no ROI), as first pre-registered.

| Check | Measured | Criterion | Passed |
|---|---|---|---|
| Escape, pooled | 84.4 % | ≤ 48.1 % (upper end of the baseline's interval) | False |
| FRR interval, pooled | lower end 0.5 % | ≤ 1 % | True |
| ONNX FP32 p50, 10 % bank | student 88.3 ms, PatchCore 196.4 ms | student < PatchCore | True |

**Decision rates and literature metrics, all categories**

| Score | Seeds | FRR α = 1 % | Escape α = 1 % | FRR α = 5 % | Escape α = 5 % | Image AUROC (mean) | AU-PRO (mean) |
|---|---|---|---|---|---|---|---|
| Student + ROI, kNN (primary) | 0, 1 | 1.1 % [0.6, 1.6] | 81.6 % [79.9, 83.4] | 6.0 % [4.8, 7.3] | 61.5 % [59.2, 63.8] | 0.786 [0.769, 0.803] | 0.644 |
| PatchCore WRN-50 + ROI (EXP-004) | 0, 1 | 1.2 % [0.7, 1.9] | 42.7 % [40.7, 44.8] | 5.5 % [4.2, 6.9] | 24.6 % [22.8, 26.6] | 0.923 [0.912, 0.933] | 0.914 |
| Student, kNN, no ROI | 0, 1 | 0.8 % [0.5, 1.2] | 84.4 % [82.8, 86.2] | 6.3 % [5.1, 7.6] | 66.9 % [64.8, 69.2] | 0.762 [0.745, 0.780] | 0.502 |
| PatchCore WRN-50, no ROI (EXP-001) | 0, 1 | 1.0 % [0.5, 1.6] | 44.8 % [42.7, 46.8] | 4.8 % [3.5, 6.2] | 26.7 % [24.7, 28.8] | 0.920 [0.910, 0.930] | 0.893 |
| Student–teacher gap, no ROI | 0, 1 | 0.8 % [0.4, 1.2] | 97.0 % [96.2, 97.7] | 4.8 % [3.7, 5.9] | 87.9 % [86.3, 89.5] | 0.652 [0.631, 0.674] | 0.836 |
| DINOv2 teacher, kNN, no ROI | 0 | 0.3 % [0.0, 0.7] | 56.3 % [54.2, 58.5] | 5.4 % [4.1, 6.9] | 20.8 % [18.7, 22.9] | 0.951 [0.942, 0.959] | 0.897 |

Pooled over 962 good and 1200 defective test images.

**Paired differences against PatchCore on the same images and seeds (points)**

| Score | Against | Baseline seeds | Δ escape α = 1 % | Δ FRR α = 1 % | Δ escape α = 5 % | Δ FRR α = 5 % | Δ image AUROC (mean) |
|---|---|---|---|---|---|---|---|
| Student, kNN, no ROI | PatchCore WRN-50, no ROI (EXP-001) | 0, 1 | +39.6 [+37.5, +41.9] | −0.2 [−0.8, +0.5] | +40.2 [+37.6, +42.8] | +1.5 [−0.1, +2.9] | −15.8 [−17.6, −14.0] |
| Student + ROI, kNN (primary) | PatchCore WRN-50 + ROI (EXP-004) | 0, 1 | +38.9 [+36.7, +41.1] | −0.2 [−0.9, +0.6] | +36.9 [+34.4, +39.4] | +0.5 [−1.1, +2.1] | −13.7 [−15.3, −12.0] |
| Student–teacher gap, no ROI | PatchCore WRN-50, no ROI (EXP-001) | 0, 1 | +52.2 [+50.0, +54.5] | −0.2 [−0.8, +0.5] | +61.2 [+58.7, +63.8] | −0.1 [−1.7, +1.6] | −26.8 [−29.0, −24.3] |
| DINOv2 teacher, kNN, no ROI | PatchCore WRN-50, no ROI (EXP-001) | 0 | +12.3 [+9.8, +14.8] | −0.7 [−1.5, 0.0] | −4.4 [−6.9, −2.0] | +0.5 [−1.4, +2.4] | +3.2 [+2.0, +4.5] |

**Per category, Student + ROI, kNN (primary) against PatchCore WRN-50 + ROI (EXP-004), worst escape first**

| Category | n good / defective | Student FRR α = 1 % | Student escape α = 1 % | PatchCore escape α = 1 % | Δ escape α = 1 % (points) | Student escape α = 5 % | Image AUROC student / PatchCore | AU-PRO student / PatchCore |
|---|---|---|---|---|---|---|---|---|
| capsules | 60 / 100 | 1 % [0, 2] | 93 % [89, 96] | 60 % [51, 70] | +32 [+24, +42] | 83 % [76, 89] | 0.673 / 0.749 | 0.345 / 0.823 |
| candle | 100 / 100 | 1 % [0, 2] | 90 % [86, 95] | 34 % [26, 44] | +56 [+47, +65] | 76 % [68, 83] | 0.762 / 0.973 | 0.749 / 0.963 |
| macaroni2 | 100 / 100 | 1 % [0, 2] | 90 % [85, 94] | 98 % [94, 100] | −8 [−14, −2] | 77 % [70, 84] | 0.595 / 0.641 | 0.381 / 0.867 |
| macaroni1 | 100 / 100 | 0 % [0, 0] | 87 % [81, 92] | 94 % [89, 98] | −6 [−12, −2] | 74 % [66, 81] | 0.734 / 0.928 | 0.598 / 0.953 |
| cashew | 50 / 100 | 0 % [0, 0] | 86 % [80, 92] | 46 % [38, 54] | +40 [+32, +48] | 58 % [49, 66] | 0.830 / 0.975 | 0.656 / 0.954 |
| fryum | 50 / 100 | 2 % [0, 5] | 80 % [74, 87] | 31 % [22, 40] | +50 [+40, +58] | 70 % [62, 77] | 0.709 / 0.936 | 0.570 / 0.896 |
| pcb1 | 100 / 100 | 0 % [0, 2] | 80 % [74, 87] | 44 % [38, 50] | +36 [+30, +42] | 55 % [46, 63] | 0.886 / 0.977 | 0.852 / 0.948 |
| pcb4 | 101 / 100 | 0 % [0, 0] | 78 % [70, 86] | 8 % [4, 14] | +70 [+61, +78] | 37 % [29, 45] | 0.937 / 0.996 | 0.760 / 0.891 |
| pipe_fryum | 50 / 100 | 2 % [0, 5] | 76 % [70, 83] | 8 % [4, 13] | +68 [+62, +76] | 62 % [55, 70] | 0.777 / 0.997 | 0.815 / 0.955 |
| chewinggum | 50 / 100 | 0 % [0, 0] | 76 % [68, 83] | 5 % [1, 10] | +71 [+62, +78] | 55 % [45, 64] | 0.806 / 0.998 | 0.525 / 0.897 |
| pcb2 | 100 / 100 | 4 % [2, 6] | 72 % [65, 78] | 32 % [24, 41] | +40 [+31, +48] | 43 % [36, 50] | 0.869 / 0.943 | 0.783 / 0.912 |
| pcb3 | 101 / 100 | 2 % [0, 4] | 70 % [62, 78] | 52 % [44, 62] | +18 [+8, +26] | 49 % [40, 57] | 0.852 / 0.958 | 0.690 / 0.904 |

**Training (one process, Apple MPS)**

| Seed | Training / held-out fit images | Epochs (steps) | Distillation loss, train | Distillation loss, held-out fit images | Images/s (median epoch) | Time (awake) |
|---|---|---|---|---|---|---|
| 0 | 6,542 / 344 | 40 (8,160) | 0.164 | 0.173 | 173 | 27 min |
| 1 | 6,542 / 344 | 40 (8,160) | 0.160 | 0.170 | 177 | 26 min |

**Latency on the laptop CPU (ONNX Runtime, batch 1)**

| Graph | Bank (patches × dim) | Precision | File (MB) | p50 (ms) | p95 (ms) | Image AUROC | FRR α = 5 % | Escape α = 5 % | Rank corr. vs FP32 |
|---|---|---|---|---|---|---|---|---|---|
| PatchCore WRN-50 | 7,404 × 1024 (1 %) | FP32 | 123.8 | 45.8 | 48.6 | 0.976 | 7 % | 6 % | 1.000 |
| PatchCore WRN-50 | 7,404 × 1024 (1 %) | INT8 (conv) | 53.1 | 39.9 | 42.6 | 0.977 | 7 % | 6 % | 0.996 |
| PatchCore WRN-50 | 74,035 × 1024 (10 %) | FP32 | 384.3 | 196.4 | 226.5 | 0.975 | 9 % | 5 % | 1.000 |
| PatchCore WRN-50 | 74,035 × 1024 (10 %) | INT8 (conv) | 313.6 | 199.4 | 208.9 | 0.976 | 9 % | 7 % | 0.995 |
| Student | 7,404 × 384 (1 %) | FP32 | 23.8 | 11.6 | 11.9 | 0.899 | 6 % | 42 % | 1.000 |
| Student | 7,404 × 384 (1 %) | INT8 (conv) | 14.2 | 10.9 | 12.2 | 0.900 | 7 % | 39 % | 0.876 |
| Student | 74,035 × 384 (10 %) | FP32 | 121.7 | 88.3 | 91.8 | 0.885 | 5 % | 57 % | 1.000 |
| Student | 74,035 × 384 (10 %) | INT8 (conv) | 112.1 | 84.1 | 89.7 | 0.884 | 8 % | 50 % | 0.938 |

Teacher alone (facebook/dinov2-small@ed25f3a31f01, 448 px, FP32): p50 119.9 ms, p95 133.1 ms, 84.4 MB.

## Analysis

**The stage-1 gate fails, on escapes, by a wide margin.** With the part-region ROI on both
sides, the student lets 81.6 % [79.9, 83.4] of defective parts through at α = 1 %, against
42.7 % for PatchCore on the same images and seeds: a paired difference of +38.9 points
[+36.7, +41.1]. The pre-registered limit was 46.4 %. Without the ROI the picture is the same
(84.4 % against 44.8 %, +39.6 points [+37.5, +41.9]; limit 48.1 %). The other two criteria
hold: the false-reject guarantee and the latency. The student is about 2–4× faster per part,
but at this accuracy cost the gate fails on escapes.

<p align="center"><img src="../../assets/results-exp009-student.svg" alt="With the part-region ROI on both sides, the distilled student lets 82 % of defects through at alpha 1 % against 43 % for PatchCore, a paired difference of +38.9 points; it is better only on macaroni1 and macaroni2" width="100%"></p>

**Hypothesis 1 holds: the false-reject guarantee does not care which model scores.** The
pooled false-reject rate is 1.1 % [0.6, 1.6] at α = 1 % and 6.0 % [4.8, 7.3] at α = 5 % with
the ROI, paired with PatchCore at −0.2 [−0.9, +0.6] and +0.5 [−1.1, +2.1] points. A worse
model does not scrap more good parts; it lets more defects through. That is the conformal
threshold doing its job.

**Hypothesis 2 holds, far more strongly than expected.** Mean image AUROC drops from 0.923 to
0.786 (−13.7 points [−15.3, −12.0]) and AU-PRO from 0.914 to 0.644. The student is worse in
10 of 12 categories at α = 1 %, by up to +71 points (chewinggum, where PatchCore misses 5 %).
It escapes fewer defects only on macaroni2 and macaroni1 (−8 and −6 points), the two
categories where PatchCore already lets 94–98 % through.

**Hypothesis 3 holds only in part: faster, but 2.2× at the same 10 % bank, not several times; 3.9× at the 1 % bank.** On pcb1, ONNX Runtime FP32 on the laptop
CPU, the student graph takes 88 ms per part against 196 ms for the PatchCore graph with the
10 % bank (2.2×), and 11.6 ms against 45.8 ms with a 1 % bank (3.9×). The embedder is 7× smaller
(3.4 M against 24.9 M parameters) and the bank 2.7× narrower (384 against 1,024 values), but at
the 10 % bank the nearest-neighbour search still dominates. INT8 convolutions gain little on
the student (88.3 → 84.1 ms) and perturb its scores more than PatchCore's (rank correlation with
FP32 0.876–0.938 against 0.995–0.996): without batch norm, the min-max activation ranges are
wide.

**Hypothesis 4 holds on ranking (image AUROC) and at α = 5 %, not at α = 1 %; the teacher is not the bottleneck, the distillation is.** kNN on DINOv2's
own features (seed 0) reaches a mean image AUROC of 0.951 [0.942, 0.959], 3.2 points
[+2.0, +4.5] above PatchCore. It is strongest exactly where PatchCore is weakest (capsules
0.980 against 0.749, macaroni2 0.823 against 0.640) and lets fewer defects through at α = 5 %
(20.8 % against 26.7 %), though more at α = 1 % (56.3 % against 44.8 %; at α = 1 % one
unusual good calibration image sets τ). The student reproduces 83 % of the standardised
teacher variance on held-out good fit images (validation loss 0.173 and 0.170) and keeps only a
fraction of the teacher's anomaly signal. The teacher–student gap is worse still as an image
score (AUROC 0.652, escape 97.0 % at α = 1 %), although its maps localise defects better than
the student's kNN maps (AU-PRO 0.836 against 0.502, both without ROI): the largest residual on
a good image is as large as on most defective ones.

**Why the student loses the signal.** It was trained only on good parts, so a defective patch is
outside everything it has seen; the student maps it to features near familiar good patches
instead of near the teacher's (unusual) features, which is the risk ADR-0017 named. A 17 %
unexplained variance on good images is also larger than the distance a subtle defect moves a
teacher feature. More epochs will not fix this: the validation loss fell by 0.003 over the last
ten epochs on both seeds.

## Failure slices

Worst first by the student's escape rate at α = 1 % (with ROI): capsules 93 %, candle 90 %,
macaroni2 90 %, macaroni1 87 %, cashew 86 %. Largest losses against PatchCore: chewinggum
+71 points, pcb4 +70, pipe_fryum +68: categories PatchCore solves almost perfectly
(image AUROC 0.996–0.998), where defects are small changes of fine texture on an otherwise
uniform part. The student keeps more of its separation on the PCBs (image AUROC 0.852–0.937),
whose defects change larger structures. False rejects stay at or below the budget's interval in
every category; the highest is pcb2 at 4 % [2, 6] at α = 1 %, which is also PatchCore's
problem category for false rejects (EXP-005).

## Decision

- **Stage-1 gate for the student: not met.** The student is not used as the stage-2 model;
  PatchCore with the ROI stays the model for edge export, as the PLAN's cut line foresaw.
- The DDP training path is kept: it is tested (two gloo processes) and ready for EXP-010.
- **EXP-010 as planned (the same objective, more epochs, 2 × T4) is not worth its GPU quota.**
  The loss curve has flattened, and the gap to the teacher is about the training data and
  objective, not the training length. Before EXP-010 runs, its design should change, in order
  of expected value: (1) distil on a large, licence-clean set of generic images so the
  student learns features that also describe unseen defects (EfficientAD's recipe, without
  ImageNet terms); (2) feature augmentation or a wider student; (3) score with a
  second, per-category student against this one (EfficientAD's two-network set-up,
  ADR-0017's named next step). Until then EXP-010 stays *planned, not run*.
- **A cheaper finding to follow up:** PatchCore on DINOv2 features beats PatchCore on WRN-50 in
  image AUROC (+3.2 points) and on the multiple-instance categories, with Apache-2.0 weights.
  At 120 ms per image for the teacher alone it is slower than WRN-50 with a 1 % bank, but it is a
  candidate backbone for the server-side or the GPU station; it needs its own experiment with
  all seeds and the ROI.

## What this does not show

- **The planned distributed run.** This is a single-device MPS run with a bounded budget (40
  epochs). The 2 × T4 DDP run (EXP-010) has not been run; its code path is only tested on the
  CPU.
- **Other students.** One architecture, one size, one objective, no augmentation. A different
  student or training set may behave differently; nothing here measures that.
- **The teacher's own score at the gate.** The teacher-kNN reference ran on seed 0 only and
  without the ROI.
- **Edge hardware.** Latency is from the laptop CPU, one category (pcb1), one seed, model call
  only; the machine was shared.
- **Lighting drift, other cameras, production parts**, as for EXP-001.

## Links

- [ADR-0014](../adr/0014-dinov2-distillation-ddp.md) · [ADR-0016](../adr/0016-student-architecture.md) ·
  [ADR-0017](../adr/0017-student-anomaly-score.md) · [ADR-0021](../adr/0021-part-region-roi-in-the-graph.md) ·
  [EXP-001](EXP-001-patchcore-visa-conformal.md) · [EXP-004](EXP-004-part-region-roi.md) ·
  [EXP-010](EXP-010-distilled-student-ddp-kaggle.md) · [FAIL-009](../failures/FAIL-009-ddp-validation-deadlock.md)
- Code: `src/gutteil/distill/`, `src/gutteil/paired.py`; tests: `tests/test_distill*.py`
- MLflow experiment `EXP-009` (local SQLite store, not committed): training runs
  `3389772b7963427ea6a564ccee2019ef` (seed 0) and `eb4b8bebb7b24fcd968c7cee9bd8a9ac` (seed 1);
  evaluation runs per category and seed under `per_seed` in the results file, e.g.
  `74a469d05478482580ff1a9d0c7d9b54` (student + ROI, candle, seed 0); latency run
  `4fdd3875a42c4f879773ea38af22002e`.
