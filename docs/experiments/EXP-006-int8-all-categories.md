# EXP-006: Does INT8 keep the decision on every category?

- **Date:** 2026-12-18
- **Status:** done. The stage-2 accuracy gate passes (all three checks, computed in code)
- **Results files:** [`results/EXP-006.json`](../../results/EXP-006.json) · per-image scores
  for both precisions [`results/EXP-006/scores.csv`](../../results/EXP-006/scores.csv)
- **Code version:** `c9549b1` (from the results file; clean worktree)

## Question

EXP-002 compared FP32 and INT8 on three categories and one seed. On all 12 VisA categories and
three seeds, does post-training INT8 (convolutions only) keep image AUROC within 1 point and the
false-reject rate within budget, once each precision gets its own conformal threshold? This
closes the accuracy half of the stage-2 gate in [PLAN](../PLAN.md): "INT8 loses ≤ 1 point AUROC
and keeps FRR ≤ α".

## Gate (fixed in code before the run)

`gutteil.int8_eval.stage2_accuracy_gate`, committed in `cba0487` (2026-12-18 01:20 UTC):

- **AUROC:** mean image AUROC over categories, INT8 − FP32, is at least −1 point (point
  estimate; the paired 95 % interval is reported next to it).
- **False rejects:** with INT8, the pooled false-reject interval reaches α or below at α = 1 %
  and at α = 5 %.

The gate passes only if all three checks hold. Reported in any case: the paired INT8 − FP32
differences in false-reject and escape rate at both budgets, per category and pooled; AU-PRO
per precision; per-category deltas.

## Setting

| Item | Value |
|---|---|
| Data | VisA (fingerprint `d0e0cb68fd236138`), 12 categories, official test images; EXP-001 splits, seeds 0–2 |
| Model | the edge setting of EXP-002: PatchCore, WRN-50 layer2+3, 256 px, **1 % coreset**, σ = 4; **with the part-region ROI** adopted in [EXP-004](EXP-004-part-region-roi.md), inside the graph ([ADR-0021](../adr/0021-part-region-roi-in-the-graph.md)) |
| Export | one ONNX graph per category and seed (opset 17, TorchScript exporter) |
| INT8 | ONNX Runtime static quantisation, QDQ, convolutions only, per-channel int8 weights, int8 activations, min–max calibration on the first 64 fit images (ONNX Runtime's default collection, not the chunked option: [FAIL-014](../failures/FAIL-014-ort-chunked-calibration-drops-data.md)) |
| Thresholds | split conformal per precision, on the same calibration images and the same seed's bank |
| Pairing | FP32 and INT8 score identical calibration and test images; differences INT8 − FP32 with paired 95 % cluster-bootstrap intervals over test images (seeds averaged, 2,000 resamples) |
| Hardware | Apple M5 laptop; banks on MPS, both graphs on the CPU with ONNX Runtime |
| Code | `c9549b1`, run from a clean worktree of that commit |
| Command | `uv run gutteil exp006 --roi` (`make int8`) |

## What would change the plan

- Gate passes: INT8 convolutions become the default precision of the edge package, and
  stage 2's remaining gate is latency on a device.
- AUROC check fails: INT8 is kept only where per-category results allow it, and quantisation
  of the first convolutions (or QAT, [ADR-0010](../adr/0010-int8-ptq-before-qat.md)) is the
  next step.
- False-reject check fails: the threshold is not the problem (each precision has its own), so
  INT8 changes the shape of good-part scores; the per-category exchangeability check of
  EXP-005 is rerun on INT8 scores.

## Results

12 VisA categories × seeds 0–2; 962 good and 1,200 defective test images; banks of 3,584 to
7,414 patches. 2,196 s of compute (37 min). Peak resident memory was 5,150 MB, 3 % above Track
A's 5 GB budget. The likely peak is ONNX Runtime's INT8 calibration, which holds every
activation of the 64 calibration images; the option that would chunk it is broken
([FAIL-014](../failures/FAIL-014-ort-chunked-calibration-drops-data.md)). The peak was not
measured per phase.

### Gate (computed in code, `stage2_accuracy_gate`)

| Check | Value | Limit | Result |
|---|---|---|---|
| Mean image AUROC, INT8 − FP32 | +0.10 points [−0.08, +0.27] | ≥ −1 point | ✅ |
| FRR with INT8, α = 1 %, pooled | 0.9 % [0.5, 1.4] | lower bound ≤ 1 % | ✅ |
| FRR with INT8, α = 5 %, pooled | 5.2 % [4.1, 6.5] | lower bound ≤ 5 % | ✅ |

### Pooled, paired INT8 − FP32 (same images, each precision with its own threshold)

| Metric | FP32 | INT8 | INT8 − FP32 (points, paired) |
|---|---|---|---|
| False-reject rate, α = 1 % | 1.0 % [0.5, 1.5] | 0.9 % [0.5, 1.4] | −0.1 [−0.2, +0.1] |
| Escape rate, α = 1 % | 43.9 % [41.9, 45.9] | 43.9 % [41.9, 45.8] | −0.1 [−0.4, +0.3] |
| False-reject rate, α = 5 % | 5.5 % [4.3, 6.8] | 5.2 % [4.1, 6.5] | −0.3 [−0.6, +0.1] |
| Escape rate, α = 5 % | 23.9 % [22.1, 25.8] | 23.8 % [21.9, 25.6] | −0.2 [−0.6, +0.3] |
| Image AUROC, mean of categories | 92.8 [91.8, 93.7] | 92.9 [91.9, 93.8] | +0.10 [−0.08, +0.27] |
| AU-PRO (30 % FPR), mean of categories | 89.7 | 88.5 | −1.2 |
| Pixel AUROC, mean of categories | 97.9 | 97.2 | −0.7 |
| Pixel AP, mean of categories | 39.9 | **16.2** | **−23.7** |

### Per category (seeds averaged; INT8 rate with its 95 % interval), worst escape first

| Category | Image AUROC, FP32 → INT8 | AU-PRO, FP32 → INT8 | FRR α = 1 % | Escape α = 1 % | FRR α = 5 % | Escape α = 5 % |
|---|---|---|---|---|---|---|
| macaroni2 | 0.674 → 0.676 | 80.8 → 80.6 | 1 → 1 % [0, 2] | 97 → 97 % [95, 99] | 7 → 6 % [3, 11] | 82 → 81 % [74, 88] |
| macaroni1 | 0.925 → 0.929 | 93.8 → 93.4 | 0 → 0 % [0, 0] | 85 → 82 % [77, 87] | 1 → 1 % [0, 3] | 46 → 41 % [32, 49] |
| capsules | 0.780 → 0.783 | 78.1 → 78.1 | 2 → 2 % [0, 6] | 62 → 62 % [53, 71] | 4 → 3 % [0, 8] | 55 → 54 % [45, 63] |
| pcb3 | 0.961 → 0.961 | 89.3 → 89.5 | 1 → 0 % [0, 1] | 51 → 52 % [43, 61] | 6 → 6 % [2, 10] | 17 → 19 % [12, 26] |
| cashew | 0.973 → 0.973 | 95.3 → 93.6 | 0 → 0 % [0, 0] | 45 → 45 % [37, 54] | 3 → 3 % [0, 9] | 21 → 22 % [15, 30] |
| candle | 0.975 → 0.979 | 96.3 → 91.0 | 1 → 1 % [0, 3] | 42 → 39 % [32, 47] | 5 → 5 % [2, 9] | 13 → 13 % [7, 20] |
| pcb1 | 0.980 → 0.981 | 93.7 → 92.4 | 2 → 2 % [0, 4] | 38 → 39 % [32, 46] | 8 → 7 % [3, 12] | 6 → 5 % [2, 9] |
| pcb2 | 0.950 → 0.947 | 89.5 → 88.8 | 2 → 2 % [0, 5] | 35 → 37 % [29, 45] | 5 → 5 % [2, 9] | 16 → 16 % [10, 23] |
| fryum | 0.937 → 0.941 | 88.5 → 88.0 | 1 → 0 % [0, 0] | 30 → 30 % [22, 39] | 3 → 4 % [1, 8] | 22 → 22 % [14, 29] |
| pipe_fryum | 0.995 → 0.992 | 95.5 → 93.8 | 1 → 1 % [0, 2] | 26 → 27 % [22, 33] | 9 → 9 % [3, 17] | 3 → 4 % [1, 8] |
| pcb4 | 0.994 → 0.994 | 87.9 → 86.4 | 1 → 1 % [0, 2] | 11 → 11 % [6, 16] | 10 → 9 % [5, 14] | 3 → 3 % [0, 6] |
| chewinggum | 0.992 → 0.991 | 88.2 → 86.7 | 0 → 0 % [0, 0] | 5 → 5 % [2, 10] | 1 → 0 % [0, 0] | 5 → 5 % [1, 10] |

## Analysis

- **INT8 keeps the decision.** In no category does image AUROC move by more than half a point
  (−0.31 to +0.47). With each precision's own threshold, the pooled false-reject and escape
  rates change by at most 0.3 points, and every paired interval contains 0.
- **INT8 blurs the heat map.** AU-PRO falls by 1.2 points on average, with candle −5.3 the worst.
  Pixel AP falls from 39.9 to 16.2: per-pixel scores move enough to reorder many pixels, while
  each image's peak, and so its score, barely moves (the mechanism is not analysed here). The map an operator sees at the review station is coarser with INT8;
  the accept/reject decision is not.
- **The 1 % bank, the edge setting, matches the 10 % bank of EXP-004** on these decision
  measures (FP32 here: escape 43.9 % at α = 1 % against 44.4 %; image AUROC 92.8 against 92.3).
  The comparison is not paired: banks and memory differ, the images and splits are the same.

## Decision

- The accuracy half of the stage-2 gate is met: INT8 convolutions are the default precision of
  the edge package ([ADR-0010](../adr/0010-int8-ptq-before-qat.md): post-training quantisation is
  enough; QAT is not needed for the decision).
- The review UI (stage 3) should show the FP32 map, or say that the INT8 map is coarser, until
  quantisation of the map path is improved.
- Stage 2's remaining gate is latency on a €100–250 device.

## What this does not show

- Latency: this run measures accuracy only; EXP-002 and EXP-008 hold the laptop latencies.
- Other hardware or runtimes (TensorRT, OpenVINO): their INT8 kernels may round differently.
- Why pixel AP falls so much more than AU-PRO: not analysed.

## Links

- `src/gutteil/int8_eval.py` · `gutteil exp006 --roi` · [EXP-002](EXP-002-onnx-latency-int8.md) ·
  [EXP-004](EXP-004-part-region-roi.md) · [ADR-0010](../adr/0010-int8-ptq-before-qat.md) ·
  [FAIL-014](../failures/FAIL-014-ort-chunked-calibration-drops-data.md)

