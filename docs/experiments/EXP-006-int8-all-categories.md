# EXP-006: Does INT8 keep the decision on every category?

- **Date:** 2026-12-18
- **Status:** pre-registered (question, setting and the stage-2 accuracy gate fixed before the run)
- **Results file:** `results/EXP-006.json` and `results/EXP-006/scores.csv` (when run)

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
