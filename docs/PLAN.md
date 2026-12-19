# Plan

Gutteil is built in six stages. Each stage has one deliverable and one gate; the next stage
starts only when the gate is met or a written negative result explains why not. Status is
updated in the same commit as the evidence.

✅ done · 🔄 in progress · ⚪ not started

## Stages and gates

| Stage | Weeks | Deliverable | Gate to pass | Status |
|---|---|---|---|---|
| 0 · Baseline you can trust | 1 | VisA download with fingerprints and contracts; own PatchCore ([ADR-0004](adr/0004-own-patchcore-implementation.md)); evaluation harness with cluster-bootstrap CIs ([EVAL_PROTOCOL](EVAL_PROTOCOL.md)) | Literature metrics on all 12 categories within published ranges, or the gap explained | ✅ met: image AUROC 92.0 vs 92.4 and pixel AUROC 98.4 vs 98.4 in the VisA paper ([EXP-001](experiments/EXP-001-patchcore-visa-conformal.md)) |
| 1 · Calibrated decisions + student | 1–3 | Split-conformal thresholds ([ADR-0005](adr/0005-split-conformal-threshold.md)); DINOv2 → CNN student with DDP on 2 × T4 ([ADR-0014](adr/0014-dinov2-distillation-ddp.md)) | FRR ≤ α holds on held-out good images for every category; student within the baseline's escape interval at α = 1 % | 🔄 calibration gate on the adopted pipeline (part-region ROI, [EXP-004](experiments/EXP-004-part-region-roi.md)): met at α = 5 % in 12 of 12 categories; at α = 1 % in 11 of 12, pcb1 fails on hairs and fibres beside the board; a calibration-conditional 1 % guarantee needs 230 calibration images, VisA has at most 181 ([EXP-005](experiments/EXP-005-gate-verdicts-pcb1.md)). Student measured ([EXP-009](experiments/EXP-009-distilled-student-mps.md), one MPS device, seeds 0–1): gate not met on escapes (81.6 % against a limit of 46.4 % at α = 1 %); FRR holds (1.1 % [0.6, 1.6]); 2.2× faster with the 10 % bank, 3.9× with 1 %; DDP tested on the CPU; the 2 × T4 run (EXP-010) planned, not run |
| 2 · Edge export | 3–5 | ONNX ([ADR-0009](adr/0009-onnx-interchange-format.md)); INT8 PTQ ([ADR-0010](adr/0010-int8-ptq-before-qat.md)); TensorRT and OpenVINO builds; C++ runner ([ADR-0011](adr/0011-cpp-edge-runner.md)); device benchmark table | INT8 loses ≤ 1 point image AUROC and keeps FRR ≤ α; p95 latency fits a stated line speed on a €100–250 device | 🔄 laptop benchmark done ([EXP-002](experiments/EXP-002-onnx-latency-int8.md)). C++ runner and model package built and held to the Python reference in CI, with exact parity on VisA ([EXP-008](experiments/EXP-008-cpp-runner-parity-latency.md), [ADR-0018](adr/0018-model-package-format.md), [ADR-0019](adr/0019-cpp-runner-implementation.md)). INT8 accuracy gate met on all 12 categories × 3 seeds ([EXP-006](experiments/EXP-006-int8-all-categories.md)): image AUROC +0.10 points [−0.08, +0.27], FRR with INT8 0.9 % [0.5, 1.4] at α = 1 % and 5.2 % [4.1, 6.5] at 5 %; heat maps coarser (AU-PRO −1.2, pixel AP 39.9 → 16.2). Remaining: p95 latency on a device; no device numbers yet |
| 3 · Edge station | 5–7 | Station agent, OPC UA and MQTT output ([ADR-0012](adr/0012-opc-ua-and-mqtt.md)), local buffer, review UI | End-to-end demo video on own parts | 🔄 capture tool and leakage-safe own-part split built ([ADR-0020](adr/0020-own-part-capture-and-split.md)), not yet run on a real camera; station agent, OPC UA/MQTT and review UI not started |
| 4 · Fleet MLOps | 7–9 | MLflow registry, OTA shadow → canary → fleet with rollback ([ADR-0013](adr/0013-ota-rollout-policy.md)), drift monitor ([ADR-0015](adr/0015-drift-detection.md)), retraining loop, three stations on k3s, Prometheus/Grafana | One recorded lighting-drift incident: detected, recalibrated, recovered, with numbers | ⚪ |
| 5 · Optional | — | Logical anomalies (MVTec LOCO) or synthetic defects (CutPaste/DRAEM-style) | Per-class results with CIs | ⚪ |

## Schedule

Gutteil runs alongside a second project; GPU work fits around it.

| When | Work |
|---|---|
| Week 1 | Stage 0 and the calibration half of stage 1 (this build) |
| Weeks 1–3 | Distillation with DDP on Kaggle 2 × T4 |
| Weeks 3–5 | TensorRT (RTX 2070), OpenVINO (laptop CPU), optional Raspberry Pi 5 / Jetson; C++ runner |
| Weeks 5–7 | Station agent, OPC UA, MQTT, review UI, own captures, demo video |
| Weeks 7–9 | Registry, OTA, drift monitor, k3s fleet, recorded drift incident |

## Cut lines (what goes first if time runs short)

1. ~~**C++ runner** → keep the Python agent with ONNX Runtime.~~ No longer needed: the runner
   is built ([EXP-008](experiments/EXP-008-cpp-runner-parity-latency.md)); the Python reference
   (`gutteil judge`) remains the fallback.
2. **Physical edge device** → laptop CPU and RTX numbers only, clearly labelled.
3. **Stage 5** entirely.
4. **Distillation** → **taken**: PatchCore with the part region is the edge model; the student
   failed the escape gate ([EXP-009](experiments/EXP-009-distilled-student-mps.md)) and
   distillation is future work. The next step is a redesign before EXP-010, or PatchCore on
   DINOv2 features with three seeds and the ROI.

What is not cut: the calibration guarantee, the evaluation protocol, and the recorded drift
incident. Without those the project is a generic anomaly-detection demo.

## Onboarding promise, corrected

The original pitch said "onboard a new variant from about 30 good images and hold a 1 %
false-reject rate". Split conformal cannot certify α = 1 % with fewer than 99 calibration images
([FAIL-003](failures/FAIL-003-alpha-1pct-infeasible-with-80-20.md)). The corrected promise: with
30 good images the smallest certifiable budget is 1/31 ≈ 3.2 %; α = 1 % needs about 100 good
images held out for calibration (plus the fit images for the memory bank). A guarantee that
holds for the calibration set at hand (PAC, δ = 10 %) needs 230 at α = 1 % and 45 at α = 5 %
([EXP-005](experiments/EXP-005-gate-verdicts-pcb1.md)).

## Budget

| Item | Estimate | Spent |
|---|---|---|
| GPU rental for distillation sweeps (4090 or A100) | €10–30 | €0 |
| Kaggle 2 × T4 | free quota | €0 (EXP-010 not run) |
| Hosting: k3s on Hetzner with object storage | €15–35 per month, from stage 4 | €0 |
| Webcam and lamp | ≈ €40 | €0 (the owner's first capture session is next) |
| Raspberry Pi 5 with camera, or Jetson Orin Nano Super (optional) | ≈ €120 / ≈ €250 | €0 |

Compute used so far is listed in [COMPUTE](COMPUTE.md).
