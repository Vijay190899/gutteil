# EXP-008: Does the C++ runner reproduce the Python reference on VisA, and what does it cost or save?

- **Date:** 2026-12-18
- **Status:** pre-registered (criteria fixed before the runner judged any VisA image)
- **Results file:** `results/EXP-008.json` (when run) · **MLflow experiment:** `EXP-008`

## Question

The C++ runner ([ADR-0011](../adr/0011-cpp-edge-runner.md),
[ADR-0019](../adr/0019-cpp-runner-implementation.md)) reimplements decoding and resizing and
calls ONNX Runtime from C++. On real VisA images, does it give the same scores and verdicts as
the Python reference (`gutteil judge`)? And what does it change in latency, start-up time and
memory on this laptop?

## Pre-registered criteria

- **Parity (pass/fail).** On PNG copies of the official test images of three categories (pcb1,
  macaroni2, cashew; seed-0 packages, 1 % coreset as in EXP-002), FP32 and INT8, at
  α = 1 % and 5 %:
  - every |score_C++ − score_Python| ≤ 1e-5;
  - every verdict is identical;
  - the model input tensor is bit-identical on the first 10 images per category.
  The PNG copies are decoded once by Pillow, so both runners start from the same pixels.
- **JPEG decoding (measured, no criterion).** The same comparison on the original JPEG files,
  where stb_image (C++) and libjpeg-turbo in Pillow (Python) decode independently. Reported:
  the largest score difference, the number of verdict flips, and how far the input tensors
  differ.
- **Latency (measured, no criterion).** Batch 1 on the laptop CPU, one PNG test image per
  category. Three alternating rounds of the C++ and the Python bench, each a fresh process,
  100 calls after 10 warm-up calls. Reported per runner and precision, as medians over rounds:
  - model-only p50 and p95;
  - end-to-end p50 and p95 (decode + resize + model);
  - start-up time (manifest, checksums, session);
  - peak resident memory;
  - wall time of a cold single-image run, from process start to exit.
- **Build check (measured).** The package build uses a streaming coreset instead of
  `build_memory_bank`. The memory-bank constant inside each package graph is compared with the
  one in EXP-002's export of the same category, seed and coreset ratio (`data/onnx/`).
  Identical banks mean the streaming build reproduces the in-memory one on real data.
- **Expectation.** Model-only latency is the same in both runners, because they call the same
  ONNX Runtime build. Any difference should show in decoding, resizing, start-up and memory.
  If model-only latency differs by more than the round-to-round spread, that is a finding to
  explain, not to tune away.

## Setup

| Item | Value |
|---|---|
| Data | VisA, fingerprint `d0e0cb68fd236138`, official 1-class test split |
| Packages | `gutteil package --category <c> --seed 0 --int8`: WRN-50, 1 % coreset, 256 px, the part-region ROI inside the graph (the pipeline adopted after EXP-004, [ADR-0021](../adr/0021-part-region-roi-in-the-graph.md)), FP32 + INT8 convolutions |
| Runners | `edge/cpp/build/gutteil-runner` (ONNX Runtime 1.32.0 C++) and `gutteil judge` (onnxruntime 1.32.0 Python) |
| Hardware | Apple M5 laptop, shared with other jobs (load average recorded per bench) |
| Command | `make exp008` (= `uv run gutteil exp008 --categories pcb1 macaroni2 cashew`) |

## Results

Not yet run.

## Links

- `src/gutteil/exp008.py` · `edge/cpp/` · [ADR-0018](../adr/0018-model-package-format.md) ·
  [ADR-0019](../adr/0019-cpp-runner-implementation.md)
