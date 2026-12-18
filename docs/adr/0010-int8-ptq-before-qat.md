# ADR-0010: INT8 by post-training static quantisation first; quantisation-aware training only if PTQ misses the tolerance

- **Status:** Accepted for PTQ (implemented in EXP-002); QAT remains a later option
- **Date:** 2026-12-17

## Context

Cheap edge devices are much faster in INT8, and TensorRT and OpenVINO both expect calibrated
INT8 models. Quantisation changes the score distribution, so a threshold calibrated on the FP32
model does not transfer. PatchCore has two very different parts: a convolutional backbone and
a nearest-neighbour search whose distances are differences of large numbers.

## Decision

- **Post-training static quantisation (PTQ)** with ONNX Runtime: QDQ format, per-channel INT8
  weights, INT8 activations, min-max calibration on **64 good fit images** of the category
  (never calibration or test images).
- Two variants are measured: **INT8 convolutions only** (kNN and post-processing stay FP32) and
  **everything quantisable** (including the distance MatMul).
- **Every precision gets its own conformal threshold**, calibrated on the same held-out good
  images. Accuracy is compared at equal α: FRR, escape, image AUROC and AU-PRO.
- **Tolerance for stage 2:** INT8 may lose at most 1 point of image AUROC and must still meet
  FRR ≤ α within its interval. If PTQ misses this, try QAT on the backbone, or keep the
  distance computation in FP16/FP32.

## Alternatives considered

- **QAT from the start.** Needs a training loop and labels for the backbone; PatchCore's
  backbone is frozen ImageNet weights, so there is nothing to fine-tune yet. QAT becomes
  relevant for the distilled student (stage 1/2, [ADR-0014](0014-dinov2-distillation-ddp.md)).
- **Dynamic quantisation.** Quantises weights only, mostly helps MatMul-heavy NLP models, and
  is not what TensorRT/OpenVINO consume. Rejected.
- **FP16 only.** Simple and usually lossless on GPU; not a win on CPU-only stations. Kept for
  GPU devices.

## Consequences

- Positive: PTQ needs no training and takes minutes per category.
- Positive: recalibrating the threshold per precision makes INT8 a fair comparison at equal α.
- Negative: ONNX Runtime's CPU INT8 kernels on Apple silicon are not representative of
  TensorRT or OpenVINO on edge devices; EXP-002 says so.
- Measured in EXP-002: INT8 convolutions change image AUROC by +0.2 to +0.8 points (three
  categories, 1 % bank; +0.1 with the 10 % bank) and run
  1.07–1.19× faster than FP32 on the laptop CPU; quantising the distance MatMul as well is slower
  than FP32 there, so the edge setting keeps distances in FP32.

## Links

- [EXP-002](../experiments/EXP-002-onnx-latency-int8.md) · `src/gutteil/edge.py`
