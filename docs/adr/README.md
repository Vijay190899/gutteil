# Architecture decision records

Format and rules: [ADR-0001](0001-record-architecture-decisions.md). *Accepted* means
implemented and in force; *Proposed* means decided in principle for a later stage and not yet
built.

| ADR | Decision | Status | Stage |
|---|---|---|---|
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions | Accepted | all |
| [0002](0002-decision-at-a-fixed-reject-budget.md) | Frame inspection as a decision at a fixed reject budget; metric hierarchy | Accepted | 0–1 |
| [0003](0003-datasets.md) | VisA first, MVTec AD 2 for lighting robustness, own captures for the demo | Accepted (VisA in use) | 0, 3–4 |
| [0004](0004-own-patchcore-implementation.md) | Write PatchCore ourselves instead of depending on anomalib | Accepted | 0 |
| [0005](0005-split-conformal-threshold.md) | Split-conformal threshold on held-out good parts | Accepted | 1 |
| [0006](0006-split-protocol.md) | Fit / calibration / test split with written leakage rules | Accepted | 0–1 |
| [0007](0007-tooling.md) | uv, ruff, strict mypy, pytest coverage floor, GitHub Actions | Accepted | all |
| [0008](0008-mlflow-and-results-json.md) | MLflow (SQLite) plus a committed results JSON per experiment | Accepted | all |
| [0009](0009-onnx-interchange-format.md) | ONNX as the interchange format; threshold outside the graph | Accepted | 2 |
| [0010](0010-int8-ptq-before-qat.md) | INT8 by post-training static quantisation first, QAT if needed | Accepted (PTQ) | 2 |
| [0011](0011-cpp-edge-runner.md) | C++ inference runner with a Python station agent | Accepted (runner); agent Proposed | 2–3 |
| [0012](0012-opc-ua-and-mqtt.md) | Verdicts over OPC UA and MQTT with per-part traceability | Proposed | 3 |
| [0013](0013-ota-rollout-policy.md) | OTA rollout: shadow, canary, fleet, automatic rollback | Proposed | 4 |
| [0014](0014-dinov2-distillation-ddp.md) | Distil DINOv2 into a small CNN student with DDP | Partly superseded by 0016/0017; the 2 × T4 run is Proposed | 1–2 |
| [0015](0015-drift-detection.md) | Drift detection on scores and embeddings; recalibrate first | Proposed | 4 |
| [0016](0016-student-architecture.md) | Student: a normalisation-free 3.4 M-parameter CNN trained from scratch on DINOv2's 32 × 32 grid | Accepted | 1 |
| [0017](0017-student-anomaly-score.md) | Score the student with PatchCore's memory bank, not the teacher–student gap | Accepted | 1 |
| [0018](0018-model-package-format.md) | Model package: ONNX files plus a manifest with preprocessing, thresholds per precision, provenance and checksums | Accepted | 2 |
| [0019](0019-cpp-runner-implementation.md) | C++ runner: pinned ONNX Runtime, stb_image, a port of Pillow's resize, JSON lines, parity in CI | Accepted | 2 |
| [0020](0020-own-part-capture-and-split.md) | Own-part captures: lossless PNG, append-only log, placement-grouped split | Accepted | 3 |
| [0021](0021-part-region-roi-in-the-graph.md) | Score only the part region; the region is a constant inside the ONNX graph | Accepted | 1–2 |
