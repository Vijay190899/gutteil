# EXP-008: Does the C++ runner reproduce the Python reference on VisA, and what does it cost or save?

- **Date:** 2026-12-18
- **Status:** done. The parity criterion is met.
- **Results file:** [`results/EXP-008.json`](../../results/EXP-008.json) · **MLflow experiment:** `EXP-008`
- **Code version:** `2ce9769` (from the results file). The criteria below were fixed at `349358b`, before the runner judged any VisA image.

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
| Split | seed 0 of the VisA protocol: pcb1 723 fit / 181 calibration / 200 test (100 defective); macaroni2 720 / 180 / 200 (100); cashew 350 / 100 / 150 (100) |
| Hardware | Apple M5, 10 cores, 16 GB, macOS; CPU execution provider in both runners; this job held the heavy-job lock, other tracks' light work continued (1-minute load average 4.0–5.7 during the benches) |
| Builds | `gutteil package --category <c> --seed 0 --int8` for each category, then the harness; every command under `nice -n 10`, from a clean checkout of `2ce9769` |
| Command | `uv run gutteil exp008 --categories pcb1 macaroni2 cashew` (`make exp008`) |
| Wall time / peak memory | 12.4 min and 2.25 GB (2,142 MiB) for the harness process; package builds 31–62 s each, peaks 2.02–2.29 GB ([FAIL-015](../failures/FAIL-015-package-build-over-memory-cap.md)) |
| MLflow runs | pcb1 `cd5a2268`, macaroni2 `99cb4162`, cashew `4a6fc98d` |

## Results

Tables printed by `uv run python scripts/exp008_tables.py results/EXP-008.json`.

### Parity on identical pixels: criterion met

**Identical pixels (PNG copies):**

| Category | Precision | n | Max abs score diff | Identical scores | Verdict mismatches α = 1 % / 5 % | Input tensors bit-identical |
|---|---|---|---|---|---|---|
| pcb1 | fp32 | 200 | 0 | 200 of 200 | 0 / 0 | 10 of 10 |
| pcb1 | int8 | 200 | 0 | 200 of 200 | 0 / 0 | 10 of 10 |
| macaroni2 | fp32 | 200 | 0 | 200 of 200 | 0 / 0 | 10 of 10 |
| macaroni2 | int8 | 200 | 0 | 200 of 200 | 0 / 0 | 10 of 10 |
| cashew | fp32 | 150 | 0 | 150 of 150 | 0 / 0 | 10 of 10 |
| cashew | int8 | 150 | 0 | 150 of 150 | 0 / 0 | 10 of 10 |

On every one of 1,100 image–precision pairs, the C++ runner's score is the same float as the
Python reference's (difference exactly 0, below the 1e-5 criterion), and every verdict at
α = 1 % and 5 % agrees. The model input tensors are bit-identical on all 30 sampled images,
so the C++ port of Pillow's resize reproduces Pillow on full-resolution VisA images (for
example 1404 × 1070 for pcb1, down to 256 × 256), not only in the CI tests.

### Independent JPEG decoders

**Independent JPEG decoders (original files):**

| Category | Precision | Max abs score diff | Max rel diff | Scores above 1e-5 | Verdict flips α = 1 % / 5 % | Input: max diff (grey levels) | Input: share of values differing |
|---|---|---|---|---|---|---|---|
| pcb1 | fp32 | 5.1e-03 | 3.9e-03 | 198 of 200 | 0 / 0 | 1.00 | 2.5 % |
| pcb1 | int8 | 3.2e-02 | 2.4e-02 | 200 of 200 | 0 / 0 | 1.00 | 2.5 % |
| macaroni2 | fp32 | 1.1e-02 | 7.5e-03 | 200 of 200 | 0 / 1 | 2.00 | 4.6 % |
| macaroni2 | int8 | 4.3e-02 | 2.9e-02 | 199 of 200 | 1 / 1 | 2.00 | 4.6 % |
| cashew | fp32 | 1.2e-02 | 7.7e-03 | 150 of 150 | 1 / 0 | 1.00 | 5.1 % |
| cashew | int8 | 3.9e-02 | 2.9e-02 | 150 of 150 | 0 / 3 | 1.00 | 5.1 % |

stb_image and libjpeg-turbo decode VisA's 4:2:0 JPEGs differently: after the resize, 2.5–5.1 %
of the input values differ, by at most 2 grey levels. That moves scores by up to 0.012 in FP32
and 0.043 in INT8. It flips **2 of 1,100 verdicts at α = 1 % and 5 of 1,100 at α = 5 %**:

- macaroni2 `bad_001` and `bad_089`;
- cashew `bad_005`, `bad_058`, `bad_081` and `bad_092`.

All are defective parts whose score sits close to τ. In INT8 the largest score difference is
3–6 times that of FP32 for the same category.

### Latency, start-up and memory on this laptop

**Latency, batch 1, median over rounds:**

| Category | Precision | Runner | Model p50 / p95 (ms) | End-to-end p50 / p95 (ms) | Start-up (ms) | Peak memory (MB) | Cold single image (s) |
|---|---|---|---|---|---|---|---|
| pcb1 | fp32 | C++ | 40.4 / 45.0 | 62.9 / 65.8 | 134 | 513 | 0.29 |
| pcb1 | fp32 | Python | 38.8 / 41.4 | 60.6 / 62.4 | 100 | 540 | 0.33 |
| pcb1 | int8 | C++ | 38.7 / 40.7 | 60.0 / 66.7 | 144 | 281 | 0.25 |
| pcb1 | int8 | Python | 37.7 / 39.5 | 62.1 / 68.1 | 117 | 309 | 0.29 |
| macaroni2 | fp32 | C++ | 43.6 / 47.7 | 59.4 / 62.2 | 147 | 514 | 0.30 |
| macaroni2 | fp32 | Python | 39.7 / 41.5 | 60.9 / 64.3 | 104 | 540 | 0.37 |
| macaroni2 | int8 | C++ | 36.2 / 38.6 | 54.7 / 56.7 | 150 | 276 | 0.22 |
| macaroni2 | int8 | Python | 36.1 / 38.5 | 55.4 / 58.1 | 116 | 308 | 0.26 |
| cashew | fp32 | C++ | 34.0 / 35.4 | 56.6 / 59.2 | 105 | 381 | 0.25 |
| cashew | fp32 | Python | 34.0 / 35.5 | 58.1 / 60.5 | 79 | 404 | 0.29 |
| cashew | int8 | C++ | 30.3 / 31.7 | 52.4 / 54.5 | 124 | 177 | 0.20 |
| cashew | int8 | Python | 30.3 / 31.9 | 53.4 / 55.7 | 92 | 207 | 0.24 |

**Per image over the whole test set (PNG, from the parity runs):**

| Category | Precision | C++ total p50 / p95 (ms) | Python total p50 / p95 (ms) | C++ decode p50 | Python decode p50 |
|---|---|---|---|---|---|
| pcb1 | fp32 | 54.5 / 60.3 | 56.7 / 60.8 | 19.7 | 20.4 |
| pcb1 | int8 | 55.0 / 57.1 | 56.9 / 58.9 | 23.0 | 23.9 |
| macaroni2 | fp32 | 60.5 / 65.0 | 60.4 / 62.6 | 21.8 | 21.0 |
| macaroni2 | int8 | 56.2 / 58.1 | 56.9 / 59.1 | 23.9 | 23.2 |
| cashew | fp32 | 61.2 / 65.1 | 62.5 / 65.7 | 27.2 | 26.8 |
| cashew | int8 | 52.4 / 54.3 | 54.1 / 55.5 | 26.4 | 26.9 |

Load average (1 min) during the benches: 4.0 to 5.7.

### Build check against EXP-002

**Memory bank in the package graph against EXP-002's export of the same setting:**

| Category | Package bank | EXP-002 bank | Identical | Max abs diff |
|---|---|---|---|---|
| pcb1 | 1024 × 7404 | 1024 × 74035 | no | n/a |
| macaroni2 | 1024 × 7373 | 1024 × 7373 | yes | 0 |
| cashew | 1024 × 3584 | 1024 × 3584 | yes | 0 |

macaroni2 and cashew: the streaming build reproduces EXP-002's memory bank exactly. pcb1 is not
comparable, because the file on disk (`data/onnx/pcb1-fp32.onnx`) is the later 10 % export of
`EXP-002-bank10` (74,035 patches). The pcb1 package's bank has the 7,404 rows that
`results/EXP-002.json` records for the 1 % setting, but its values were not compared.

## Analysis

- **The runner is correct where it matters.** Given the same pixels, it reproduces the
  reference exactly: same input tensor, same score, same verdict, in FP32 and INT8. The
  manifest contract ([ADR-0018](../adr/0018-model-package-format.md)) is enough for a second
  implementation to reproduce τ's meaning bit for bit.
- **The decoder is part of the decision.** With JPEG input, two decoders that are both
  "correct" flip 7 of 2,200 verdicts. That is why the capture tool stores lossless PNG
  ([ADR-0020](../adr/0020-own-part-capture-and-split.md)). A station fed JPEG must calibrate τ
  with the same decoder it runs.
- **C++ is not faster at inference.** Both runners call the same ONNX Runtime build, and
  model-only p50 agrees within the round-to-round spread in four of six rows. On pcb1, in
  both precisions, the C++ runner was 1–3 % slower than Python in every round (for example,
  FP32 39.3–41.9 ms against 38.5–39.2 ms). The cause was not isolated. The bench order was
  fixed (C++ first in every round), which is a possible confound. End-to-end per part (decode
  + resize + model), the two medians differ by at most 2.3 ms: Pillow's and stb_image's PNG
  decoders, and the two resize implementations, cost about the same.
- **What C++ buys here is small, and real.**
  - A cold single-image run (process start to exit) takes 0.20–0.30 s against 0.24–0.37 s
    (medians), so C++ is 0.04–0.07 s faster in every row.
  - Peak memory per process is 23–32 MB lower.
  - The runner needs no Python on the station.
  The in-process start-up timers (C++ 105–150 ms, Python 79–117 ms) are not comparable: the
  Python timer starts after the interpreter has imported NumPy, Pillow and ONNX Runtime, while
  the C++ timer starts at `main()` and includes creating the ONNX Runtime environment.
  Hashing the package files cost most of the C++ start-up until the runner switched to
  CommonCrypto on macOS ([FAIL-012](../failures/FAIL-012-portable-sha256-slow-startup.md)).
- **INT8 is faster than FP32 per part**, 1–7 ms less model time at p50 (ROI pipeline, 1 % bank). This agrees with EXP-002's direction on the same laptop.

## Failure slices

The only disagreements are the 7 JPEG verdict flips listed above, all on defective parts near
τ. There are none on PNG input. In latency, the worst row is macaroni2 FP32 in C++: model p95
up to 47.7 ms, with round p50s of 39.4–43.6 ms, the widest spread of any row.

## Decision

- The C++ runner is accepted as the station's inference component for CPU stations
  ([ADR-0011](../adr/0011-cpp-edge-runner.md), [ADR-0019](../adr/0019-cpp-runner-implementation.md)).
  Parity is enforced on every push by the `cpp-runner` CI job.
- Stations capture lossless frames. Where a camera only delivers JPEG, τ is calibrated through
  the runner's own decoder.
- The case for C++ on a station rests on deployment (no Python runtime, a small binary, one
  versioned artefact), not on speed. On this laptop the two runners differ by a few
  milliseconds per part, in either direction.

## What this does not show

- **Edge hardware.** These are laptop numbers (Apple M5 CPU), not Raspberry Pi, Jetson,
  TensorRT or OpenVINO numbers. Linux was checked for correctness in CI, not timed.
- **A clean benchmark.** Other tracks' light work ran alongside (load average 4–6), and every
  command ran under `nice -n 10`. The bench order was fixed (C++ first). Absolute milliseconds
  are indicative; the comparison between runners is the result.
- **Other seeds or categories.** One seed and three categories; parity is a property of code,
  but the JPEG flip counts depend on how many scores lie near τ.
- **A camera.** Inputs are files on disk. No capture, trigger or I/O to a PLC is timed.
- **JPEG at the station.** VisA's JPEGs come from its own pipeline; a webcam's encoder may
  differ.

## Links

- `src/gutteil/exp008.py` · `scripts/exp008_tables.py` · `edge/cpp/` ·
  [ADR-0018](../adr/0018-model-package-format.md) · [ADR-0019](../adr/0019-cpp-runner-implementation.md) ·
  [ADR-0020](../adr/0020-own-part-capture-and-split.md) · [ADR-0021](../adr/0021-part-region-roi-in-the-graph.md) ·
  [FAIL-010](../failures/FAIL-010-ort-typeinfo-dangling-shape.md) · [FAIL-011](../failures/FAIL-011-ort-warning-on-stderr-linux.md) ·
  [FAIL-012](../failures/FAIL-012-portable-sha256-slow-startup.md) · [FAIL-015](../failures/FAIL-015-package-build-over-memory-cap.md)
