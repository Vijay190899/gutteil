# EXP-002: ONNX export, batch-1 latency and static INT8 on a laptop

- **Date:** 2026-12-17
- **Status:** done
- **Results files:** [`results/EXP-002.json`](../../results/EXP-002.json) (1 % memory bank,
  three categories) · [`results/EXP-002-bank10.json`](../../results/EXP-002-bank10.json) (10 %
  bank as in EXP-001, one category) · **MLflow experiment:** `EXP-002`
- **Code version:** `960bef942309b8ceb3f53a1654c1620384a29f65` for both runs (captured at start; run from a clean worktree of that commit)

> [!IMPORTANT]
> **This is a laptop, not edge hardware.** All numbers come from an Apple M5 laptop that was
> shared with another heavy job. TensorRT, OpenVINO, Jetson and Raspberry Pi numbers are
> **not yet run** (stage 2).

## Question

What does it cost, in latency and in decision quality, to run the PatchCore scoring path as one
ONNX graph on a CPU, and to quantise it to INT8 with static post-training quantisation
calibrated on good parts?

## Hypothesis

1. The ONNX graph reproduces PyTorch scores to within 1e-3 relative.
2. CPU latency is dominated by the nearest-neighbour search when the memory bank is large
   (10 % coreset ≈ 74,000 × 1,024), so a 1 % bank is the realistic edge setting.
3. INT8 on the convolutions only changes image AUROC by less than 1 point, and once τ is
   recalibrated for the INT8 model, FRR stays at α. Quantising the distance MatMul too breaks
   the scores (distances are differences of large numbers).

## Setup

| Item | Value |
|---|---|
| Data | VisA (fingerprint `d0e0cb68fd236138`), seed-0 split of EXP-001 for pcb1, macaroni2 and cashew (a PCB, the worst category and a small one); the 10 % bank on pcb1 only |
| Model | PatchCore as in EXP-001, but memory bank = 1 % coreset of the fit set (10 % for the bank-10 run) |
| Graph | image (1 × 3 × 256 × 256, [0, 1]) → normalisation → WRN-50 to layer3 → aggregation → kNN to the bank (constant in the graph) → upsampled, blurred map + image score; ONNX opset 17, TorchScript exporter |
| INT8 | ONNX Runtime static quantisation, QDQ, per-channel INT8 weights, INT8 activations, min-max calibration on the first 64 fit images; variant `int8_conv` quantises Conv nodes only; `int8_all` quantises every supported node including the distance MatMul |
| Thresholds | recalibrated for every precision on the same 181/100 calibration images (split conformal, α = 1 % and 5 %) |
| Latency | batch 1, one fixed test image, 10 warm-up calls then 100 timed calls, wall time per call; PyTorch on MPS includes host→device copy and read-back; ONNX Runtime CPU with default threads |
| Hardware | Apple M5 laptop (10 cores, 16 GB), shared with another heavy job; ONNX Runtime 1.32.0 CPU execution provider with default threads; ONNX 1.23.2; PyTorch 2.16 on MPS |
| Command | `uv run gutteil exp002 --categories pcb1 macaroni2 cashew --coreset-ratio 0.01` and `uv run gutteil exp002 --categories pcb1 --coreset-ratio 0.1 --no-int8-all --out results/EXP-002-bank10.json` (= `make edge`) |
| Wall time | 261 s and 401 s; maximum RSS 4.7 GB |

## Results

Latency: batch 1, wall time per call over 100 calls after 10 warm-up calls. Accuracy: on the
full test split of the category (200 or 150 images) with a threshold recalibrated for each
precision on the same calibration images (181, 180 and 100). One seed, so the decision rates
carry the noise of 50–101 good test images; no intervals are claimed for them.

| Category | Memory bank | Runtime and precision | File (MB) | p50 (ms) | p95 (ms) | Image AUROC | AU-PRO | FRR α = 1 % | Escape α = 1 % | FRR α = 5 % | Escape α = 5 % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pcb1 | 7,404 (1 %) | PyTorch FP32, GPU (MPS) | — | 16.0 | 16.4 | | | | | | |
| pcb1 | 7,404 (1 %) | ONNX Runtime FP32, CPU | 123.8 | 33.8 | 35.2 | 0.968 | 0.914 | 0 % | 70 % | 9 % | 6 % |
| pcb1 | 7,404 (1 %) | ONNX Runtime INT8 (conv), CPU | 53.1 | 28.3 | 29.0 | 0.969 | 0.899 | 0 % | 70 % | 11 % | 6 % |
| pcb1 | 7,404 (1 %) | ONNX Runtime INT8 (all), CPU | 31.4 | 35.6 | 38.5 | 0.969 | 0.915 | 0 % | 71 % | 9 % | 8 % |
| macaroni2 | 7,373 (1 %) | PyTorch FP32, GPU (MPS) | — | 16.3 | 17.6 | | | | | | |
| macaroni2 | 7,373 (1 %) | ONNX Runtime FP32, CPU | 123.6 | 37.4 | 38.6 | 0.666 | 0.778 | 3 % | 90 % | 4 % | 82 % |
| macaroni2 | 7,373 (1 %) | ONNX Runtime INT8 (conv), CPU | 53.0 | 35.1 | 43.3 | 0.674 | 0.774 | 3 % | 90 % | 4 % | 82 % |
| macaroni2 | 7,373 (1 %) | ONNX Runtime INT8 (all), CPU | 31.4 | 41.7 | 44.1 | 0.697 | 0.766 | 1 % | 90 % | 6 % | 80 % |
| cashew | 3,584 (1 %) | PyTorch FP32, GPU (MPS) | — | 15.9 | 18.6 | | | | | | |
| cashew | 3,584 (1 %) | ONNX Runtime FP32, CPU | 108.8 | 33.4 | 43.6 | 0.976 | 0.944 | 0 % | 28 % | 2 % | 21 % |
| cashew | 3,584 (1 %) | ONNX Runtime INT8 (conv), CPU | 38.1 | 28.8 | 30.6 | 0.980 | 0.925 | 0 % | 29 % | 2 % | 17 % |
| cashew | 3,584 (1 %) | ONNX Runtime INT8 (all), CPU | 27.6 | 33.2 | 34.7 | 0.977 | 0.940 | 0 % | 39 % | 0 % | 19 % |
| pcb1 | 74,035 (10 %) | PyTorch FP32, GPU (MPS) | — | 102.3 | 106.2 | | | | | | |
| pcb1 | 74,035 (10 %) | ONNX Runtime FP32, CPU | 384.3 | 202.4 | 270.8 | 0.968 | 0.937 | 0 % | 70 % | 11 % | 7 % |
| pcb1 | 74,035 (10 %) | ONNX Runtime INT8 (conv), CPU | 313.6 | 181.4 | 188.3 | 0.969 | 0.844 | 0 % | 70 % | 11 % | 6 % |

**Change against ONNX Runtime FP32** (same bank, same images):

| Category | Bank | INT8 variant | Speed-up vs ONNX FP32 (p50) | Δ image AUROC (points) | Δ AU-PRO (points) | Δ FRR α = 5 % (points) | Δ escape α = 5 % (points) | Rank correlation of scores vs FP32 |
|---|---|---|---|---|---|---|---|---|
| pcb1 | 7,404 | INT8 conv | 1.19× | +0.2 | −1.5 | +2 | 0 | 0.995 |
| pcb1 | 7,404 | INT8 all | 0.95× | +0.1 | +0.1 | 0 | +2 | 0.975 |
| macaroni2 | 7,373 | INT8 conv | 1.07× | +0.8 | −0.3 | 0 | 0 | 0.979 |
| macaroni2 | 7,373 | INT8 all | 0.90× | +3.2 | −1.2 | +2 | −2 | 0.912 |
| cashew | 3,584 | INT8 conv | 1.16× | +0.4 | −1.9 | 0 | −4 | 0.994 |
| cashew | 3,584 | INT8 all | 1.01× | 0.0 | −0.4 | −2 | −2 | 0.994 |
| pcb1 | 74,035 | INT8 conv | 1.12× | +0.1 | −9.2 | 0 | −1 | 0.997 |


**Parity.** ONNX FP32 against PyTorch FP32 on the CPU: largest relative score difference
1.7–2.4 × 10⁻⁶ over 8 test images per run; PyTorch on MPS against the CPU: 0.9–3.1 × 10⁻⁶.

## Analysis

**Hypothesis 1 holds.** The single ONNX graph reproduces PyTorch to about 2 × 10⁻⁶ relative,
far inside the 10⁻³ gate, so every ONNX number above describes the same model as EXP-001.

**Hypothesis 2 holds: the memory bank sets the CPU latency.** On pcb1, ONNX Runtime FP32 takes
33.8 ms with the 1 % bank (7,404 patches) and 202.4 ms with the 10 % bank (74,035 patches); the
file grows from 124 MB to 384 MB. The 1 % bank costs nothing measurable in image AUROC on pcb1
(0.968 both) and 2.3 points of AU-PRO (0.914 against 0.937). For a station, the 1 % bank is the
setting; the backbone is then a large share of the remaining 34 ms.

**Hypothesis 3 holds only in part.**
- *INT8 on the convolutions* is 1.07–1.19× faster on this CPU (28.3 against 33.8 ms on pcb1),
  with image AUROC +0.2 to +0.8 points against FP32 on the three categories (+0.1 for the 10 %
  bank) and, with the 1 % bank, files 2.3–2.9×
  smaller. That meets
  the stage-2 accuracy tolerance (≤ 1 point). The speed-up is small: ONNX Runtime's ARM64 INT8
  kernels on this laptop are not what TensorRT or OpenVINO deliver on their target hardware.
- *Pixel maps lose more than image scores.* AU-PRO drops 0.3–1.9 points with the 1 % bank and
  9.2 points with the 10 % bank, while image AUROC does not move. The heat maps an operator sees
  are noisier in INT8 even when the accept/reject decision is not.
- *Quantising everything* (including the distance MatMul) does not break the scores as feared
  (image AUROC within 0.0 to +3.2 points, rank correlation 0.91–0.99 with FP32), but it is
  **slower** than FP32 (0.90–1.01×) and changes which parts are rejected: on cashew the escape
  rate at α = 1 % rises from 28 % to 39 %. It is not worth it on this runtime.

**Decision rates move with the threshold, not the model.** Because each precision gets its own
threshold from the same calibration images, false-reject rates stay near the budget (pcb1's 9–11 %
at α = 5 % is the calibration–test shift found in EXP-001, present in FP32 too). A threshold
calibrated for FP32 must not be reused for INT8.

**PyTorch on the GPU (MPS)** is the fastest path on this laptop at 16 ms with the 1 % bank, but it
is a different device; it is shown for reference, not as an edge result.

## Decision

- The edge setting is the **1 % memory bank** with **INT8 convolutions and FP32 distances**
  ([ADR-0010](../adr/0010-int8-ptq-before-qat.md)): 28 ms per part on this CPU, image AUROC
  unchanged, file 53 MB.
- Every precision gets its own conformal threshold; the release pipeline must recalibrate after
  quantisation ([ADR-0013](../adr/0013-ota-rollout-policy.md)).
- The full-graph INT8 variant is dropped for ONNX Runtime on ARM; it may still pay off on
  TensorRT or OpenVINO and will be re-measured there.
- Next for stage 2: TensorRT on the RTX 2070, OpenVINO on an Intel CPU, a Raspberry Pi 5 or Jetson
  if available, and the C++ runner. None of these has been run.

## What this does not show

- **Edge hardware.** Every number is from a shared Apple M5 laptop. TensorRT, OpenVINO, Jetson and
  Raspberry Pi numbers are **not yet run**.
- **Throughput under load or with a camera in the loop.** Batch-1 wall time of the model call only;
  no image capture, resize, I/O or OPC UA in the measurement.
- **Precise decision-rate differences.** One seed and 50–101 good images per category; the
  accuracy deltas are indicative, not tested for significance.
- **Quantisation-aware training.** Only post-training static quantisation was tried.

## Links

- [ADR-0009](../adr/0009-onnx-interchange-format.md) · [ADR-0010](../adr/0010-int8-ptq-before-qat.md) ·
  [ADR-0011](../adr/0011-cpp-edge-runner.md) · [EXP-001](EXP-001-patchcore-visa-conformal.md)
- Reproduce the tables: `uv run python scripts/results_tables.py results/EXP-002.json` and `results/EXP-002-bank10.json`
- MLflow runs (experiment `EXP-002`): pcb1 `81626e5c79c743f6873d48de9d793ed4`, macaroni2 `999ca2bce3fa49f7ae49ec885a762402`, cashew `855dfbe495da492f99567bff4f65afe4`, pcb1 10 % bank `a79f934ac18c438eac338a8e772376a7`
