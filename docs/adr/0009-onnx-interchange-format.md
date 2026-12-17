# ADR-0009: ONNX as the interchange format; the whole scoring path in one graph, the threshold outside

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

Stations will run on cheap hardware with different runtimes: ONNX Runtime on a CPU, TensorRT on
a Jetson or an RTX card, OpenVINO on Intel. Training and calibration stay in PyTorch. The
artefact that moves between them must be one file per model version, checked for parity, and
the threshold must be replaceable without a new model ([ADR-0005](0005-split-conformal-threshold.md)).

## Decision

- Export `PatchCoreModel` (image in [0, 1], 1 × 3 × 256 × 256 → image score and 256 × 256
  anomaly map) to **ONNX, opset 17**, with the memory bank stored as a constant in the graph.
  Normalisation, patch aggregation, nearest-neighbour search, upsampling and the Gaussian blur
  are all inside the graph, so a runner only resizes the camera image.
- The **conformal threshold and α live outside the graph**, in a small versioned record next to
  the model (score → decision is code).
- Every export is checked against PyTorch on real images; a relative score difference above
  1e-3 raises `ExportMismatchError` and no latency is reported.
- We use the TorchScript-based exporter (`dynamo=False`), which handles this graph today; the
  newer `torch.export` exporter is the default from PyTorch 2.9 and is a known migration item
  ([RISKS](../RISKS.md)).

## Alternatives considered

- **TorchScript / ExecuTorch.** PyTorch-only runtimes; no TensorRT or OpenVINO path without
  another conversion. Rejected.
- **Export only the backbone and do kNN in the runner.** Keeps the bank outside the graph and
  allows a vector index, but splits the scoring path across two codebases. Kept as an option if
  banks grow beyond a few hundred MB.
- **TensorRT engines directly from PyTorch (torch-tensorrt).** Ties the artefact to one GPU
  family. Rejected as the interchange format; TensorRT engines are built from the ONNX file on
  the target device.

## Consequences

- Positive: one file per model version; any ONNX runtime can execute it.
- Negative: bank size drives file size and latency (a 10 % coreset of 720 images is about
  74,000 × 1,024 floats, roughly 300 MB); EXP-002 measures the 1 % bank as the edge setting.
- Negative: the legacy exporter is deprecated upstream.

## Links

- `src/gutteil/edge.py` · [EXP-002](../experiments/EXP-002-onnx-latency-int8.md) ·
  [ADR-0010](0010-int8-ptq-before-qat.md) · [ADR-0011](0011-cpp-edge-runner.md)
