<p align="center">
  <img src="assets/banner.svg" alt="Gutteil: edge visual inspection with a guaranteed false-reject rate" width="100%">
</p>

<p align="center">
  <a href="https://github.com/Vijay190899/gutteil/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Vijay190899/gutteil/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2DD4BF"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-38BDF8">
  <img alt="Status: building in public" src="https://img.shields.io/badge/status-building%20in%20public-F08A34">
  <img alt="Stage 1 of 5: calibrated decisions" src="https://img.shields.io/badge/stage-1%20of%205%20·%20calibrated%20decisions-1C2B3D">
  <img alt="Data: VisA, CC BY 4.0" src="https://img.shields.io/badge/data-VisA%20·%20CC%20BY%204.0-3B4D63">
  <img alt="Edge: ONNX, INT8" src="https://img.shields.io/badge/edge-ONNX%20·%20INT8-3B4D63">
  <a href="https://github.com/Vijay190899/gutteil/commits/main"><img alt="Last commit" src="https://img.shields.io/github/last-commit/Vijay190899/gutteil"></a>
</p>

<p align="center">
  <b>English</b> · <a href="README.de.md">Deutsch</a>
</p>

**Gutteil** ("good part", as opposed to *Ausschuss*, scrap) is an inspection cell for a
factory line: one camera image per part, an accept or reject decision at line speed on cheap
hardware, and a false-reject rate that the plant sets and the system guarantees. An anomaly
model trained only on good parts proposes a score; a threshold calibrated on held-out good
parts decides.

A plant manager says: *"Höchstens 1 % Pseudoausschuss"*, at most 1 % of good parts may be
rejected. How many good images must be held out to guarantee that? **Exactly 99.** Split
conformal calibration certifies a false-reject rate α only with n ≥ 1/α − 1 held-out good
images; with the 30 images vendors like to quote, the best certifiable budget is
1/31 ≈ 3.2 %.

<p align="center"><img src="assets/calibration-size.svg" alt="A 1 % false-reject guarantee needs at least 99 good calibration images; with 30 the best certifiable budget is 3.2 %" width="100%"></p>

> [!NOTE]
> **Building in public.** Stage 0 is done and the calibration half of stage 1 is measured
> ([EXP-001](docs/experiments/EXP-001-patchcore-visa-conformal.md)). On all 12 VisA categories,
> with three seeds, a split-conformal threshold keeps the pooled false-reject rate at
> **1.2 % [0.7, 1.7]** for a 1 % budget and **5.1 % [3.8, 6.5]** for a 5 % budget. The price is the
> escape rate: **46 %** and **27 %** of defective parts pass. Scoring only the part region cuts
> that by 1.8 and 2.1 points and is now the default
> ([EXP-004](docs/experiments/EXP-004-part-region-roi.md)). Per category, the 5 % budget passes
> the gate in all 12 categories; the 1 % budget fails in pcb1, where hairs and fibres beside the
> board get scored ([EXP-005](docs/experiments/EXP-005-gate-verdicts-pcb1.md)). Image AUROC is
> **92.0** (92.3 with the part region), against 92.4 for PatchCore in the VisA paper. The whole
> scoring path runs as one ONNX graph; on this laptop's CPU it takes 34 ms per part in FP32 and
> 28 ms with INT8 convolutions at unchanged image AUROC
> ([EXP-002](docs/experiments/EXP-002-onnx-latency-int8.md)); edge devices are not yet measured.
> The station agent, OPC UA and fleet rollout are planned, not built; the C++ runner and the
> distilled student are in progress. Every number here comes from a committed result file that
> names the code version, data version, hardware and seed. The [build log](docs/BUILD_LOG.md)
> records progress, and every decision is an [ADR](docs/adr/README.md).

## Kurzfassung

Gutteil ist ein Prüfplatz für die visuelle Prüfung an der Linie. Ein Anomaliemodell (PatchCore,
nur auf Gutteilen aufgebaut) bewertet jedes Teil; ein split-konform kalibrierter Schwellwert
entscheidet über Gutteil oder Ausschuss und garantiert die vom Werk vorgegebene
Pseudoausschussrate. Auf allen 12 VisA-Kategorien liegt sie gepoolt bei 1,2 % für ein Budget von
1 % und bei 5,1 % für 5 %; dafür rutschen 46 % bzw. 27 % der fehlerhaften Teile durch. Die
Wird nur der Bereich des Teils bewertet, sinkt der Schlupf um 1,8 bzw. 2,1 Punkte; das ist jetzt
der Standard. Pro Kategorie hält das Budget von 5 % überall; 1 % scheitert an pcb1, wo Haare und
Fasern neben der Platine bewertet werden. Als ONNX-Graph braucht das Modell auf der Laptop-CPU
34 ms pro Teil, mit INT8-Faltungen 28 ms. Prüfplatz, OPC UA und Flottenbetrieb sind geplant.
Vollständige deutsche Fassung: [README.de.md](README.de.md).

## Why

- **A line needs a decision, not a ranking.** Anomaly-detection papers report AUROC; a
  station must accept or reject each part. What a plant manager asks is "how many good parts
  will you scrap, and how many defects will slip through?". Gutteil reports exactly that: the
  false-reject rate at a budget α the plant sets, and the escape rate (*Schlupf*) that budget
  buys, with confidence intervals.
- **The false-reject rate is guaranteed, not tuned.** A split-conformal threshold on n held-out
  good images keeps the expected false-reject rate at or below α for any model and any score
  distribution, as long as good parts keep looking like the calibration images. When the lamp
  changes, recalibration takes minutes and needs no retraining.
- **Evaluation you can audit.** Fit, calibration and test images are disjoint by code; every
  number comes from a committed result file with commit, data fingerprint, seeds, hardware and
  command; intervals come from a cluster bootstrap over test images; worst categories are shown
  first.
- **The open question.** How low can the budget go before the escape rate becomes useless, and
  how much of that survives INT8 on €100–250 hardware and a change of lighting? Gutteil
  measures it and reports the answer either way.

## What it contains

| Part | Name | What it is | Status |
|---|---|---|---|
| Data | `gutteil.data` | VisA download pinned by SHA-256, safe extraction, contracts (labels, masks, shapes), seeded fit/calibration/test split with leakage checks | Built ([DATA_CARD](docs/DATA_CARD.md), [ADR-0006](docs/adr/0006-split-protocol.md)) |
| Model | `gutteil.patchcore`, `gutteil.roi` | PatchCore written from the paper: WideResNet-50 layer2+3 features, greedy coreset on a random projection, nearest-neighbour scoring, smoothed anomaly maps; part region estimated from the good fit images, stored inside the graph | Built and measured ([ADR-0004](docs/adr/0004-own-patchcore-implementation.md), [ADR-0021](docs/adr/0021-part-region-roi-in-the-graph.md), [EXP-001](docs/experiments/EXP-001-patchcore-visa-conformal.md), [EXP-004](docs/experiments/EXP-004-part-region-roi.md)) |
| Decision | `gutteil.calibration`, `gutteil.decision`, `gutteil.gate` | Split-conformal threshold with a finite-sample false-reject guarantee (plus a calibration-conditional variant); traceable verdict per part; per-category gate with an exact exchangeability test | Built, simulation-tested, measured ([ADR-0005](docs/adr/0005-split-conformal-threshold.md), [EXP-005](docs/experiments/EXP-005-gate-verdicts-pcb1.md)) |
| Evaluation | `gutteil.metrics`, `gutteil.bootstrap` | False-reject and escape rate, image and pixel AUROC, pixel AP, exact AU-PRO, cluster bootstrap intervals | Built ([EVAL_PROTOCOL](docs/EVAL_PROTOCOL.md)) |
| Edge export | `gutteil.edge` | Whole scoring path as one ONNX graph, batch-1 latency, static INT8 calibrated on good parts | Laptop benchmark done ([EXP-002](docs/experiments/EXP-002-onnx-latency-int8.md)): 28 ms per part on the CPU with INT8 convolutions; TensorRT, OpenVINO, Jetson and Pi not yet run |
| Station | runner (C++), agent, OPC UA, MQTT, review UI | Per-part verdicts to PLC and MES with model version | Model package and C++ runner built ([ADR-0018](docs/adr/0018-model-package-format.md), [ADR-0019](docs/adr/0019-cpp-runner-implementation.md)); agent, OPC UA, MQTT and review UI planned ([ADR-0012](docs/adr/0012-opc-ua-and-mqtt.md)) |
| Fleet | registry, OTA, drift monitor, k3s | Shadow → canary → fleet with rollback; recalibration on drift | Planned ([ADR-0013](docs/adr/0013-ota-rollout-policy.md), [ADR-0015](docs/adr/0015-drift-detection.md)) |
| Student | DINOv2 → small CNN, DDP | Faster, permissively licensed model for the edge | In progress ([ADR-0016](docs/adr/0016-student-architecture.md), [ADR-0017](docs/adr/0017-student-anomaly-score.md), [EXP-009](docs/experiments/EXP-009-distilled-student-mps.md)) |

## How it works

```mermaid
flowchart LR
    subgraph Fit["Good parts only"]
        F[Fit images] --> B[WRN-50 patch features] --> C[Greedy coreset<br/>memory bank]
        F --> R[Part region]
        K[Calibration images<br/>never in the bank] --> S1[Scores] --> T["Conformal threshold τ<br/>k = ⌈(n+1)(1−α)⌉"]
    end
    subgraph Line["Each part on the line"]
        I[Camera image] --> M[Score = largest<br/>nearest-neighbour distance<br/>inside the part region]
        M --> D{"score > τ ?"}
        D -- no --> G[Gutteil]
        D -- yes --> A[Ausschuss<br/>+ heatmap]
    end
    C --> M
    R --> M
    T --> D
```

The memory bank stores patch features of good parts. A new part's score is the distance of
its most unusual patch to the nearest good patch, counting only patches inside the part
region, which is estimated from the same good images (a speck beside the part cannot reject
it). The threshold τ is the k-th smallest score
among n good images the bank never saw; with k = ⌈(n + 1)(1 − α)⌉, a new good part is rejected
with probability at most α. The decision is ten lines of tested code, outside the model, so a
drifted station can be recalibrated without retraining or re-exporting.

Details: [architecture](docs/ARCHITECTURE.md) · [evaluation protocol](docs/EVAL_PROTOCOL.md) ·
[data card](docs/DATA_CARD.md) · [model card](docs/MODEL_CARD.md) · [ADRs](docs/adr/README.md)

## Roadmap

| Stage | Goal | Gate to pass | Status |
|---|---|---|---|
| 0 · Baseline you can trust | VisA with fingerprints and contracts, own PatchCore, evaluation harness with CIs | Literature metrics within published ranges, or the gap explained | ✅ done: image AUROC 92.0 vs 92.4 published, pixel AUROC 98.4 vs 98.4 |
| 1 · Calibrated decisions | Conformal thresholds; DINOv2 → CNN student with DDP | FRR ≤ α on held-out good images for every category | 🔄 gate met at α = 5 % in 12 of 12 categories; at α = 1 % in 11 of 12 (pcb1: debris beside the board); distillation in progress |
| 2 · Edge export | ONNX, INT8 (PTQ, QAT if needed), TensorRT, OpenVINO, C++ runner | INT8 loses ≤ 1 point AUROC and keeps FRR ≤ α; latency fits a stated line speed | 🔄 ONNX + INT8 measured on the laptop (+0.2 points AUROC, 1.19× faster); no device numbers yet |
| 3 · Edge station | Agent, OPC UA and MQTT, review UI | End-to-end demo video on own parts | ⚪ |
| 4 · Fleet MLOps | Registry, OTA shadow and canary, drift monitor, retraining on k3s | One recorded lighting-drift incident: detected, recalibrated, recovered | ⚪ |
| 5 · Optional | Logical anomalies or synthetic defects | Per-class results with CIs | ⚪ |

The full plan, with schedule, cut lines and budget, is in [docs/PLAN.md](docs/PLAN.md).

## Results

VisA, official 1-class test split, 12 categories; PatchCore (WideResNet-50, 10 % coreset,
256 × 256, no crop) with a split-conformal threshold. Three seeds of the fit/calibration split;
95 % intervals from a cluster bootstrap over test images (2,000 replicates). Code `44b03e9`,
data fingerprint `d0e0cb68fd236138`, Apple M5 laptop (MPS), 101 minutes, peak RSS 4.7 GB.
Source: [`results/EXP-001.json`](results/EXP-001.json).

**Headline: decision rates at the calibrated threshold** ([EXP-001](docs/experiments/EXP-001-patchcore-visa-conformal.md)):

| Budget α | False-reject rate, pooled (n good) | Escape rate, pooled (n defective) | FRR, mean of categories | Escape, mean of categories |
|---|---|---|---|---|
| 1 % | **1.2 %** [0.7, 1.7] (962) | **46.1 %** [44.1, 48.1] (1,200) | 1.1 % [0.6, 1.6] | 46.1 % [44.1, 48.1] |
| 5 % | **5.1 %** [3.8, 6.5] (962) | **26.7 %** [24.6, 28.7] (1,200) | 4.9 % [3.7, 6.3] | 26.7 % [24.6, 28.7] |

<p align="center"><img src="assets/results-exp001.svg" alt="Pooled over 12 VisA categories the false-reject rate stays at the budget (1.2 % at alpha 1 %, 5.1 % at 5 %) while 46 % and 27 % of defects escape; pcb1 breaks the budget" width="100%"></p>

**The guarantee holds when pooled.** Both pooled intervals contain the budget, and simulation over
20,000 synthetic calibration draws confirms the rule itself (`tests/test_calibration.py`). At
α = 1 % every category's threshold is its largest calibration score (k = n for n = 100–181), so
one unusual good image sets it: candle's escape rate moves from 32 % to 69 % between seeds.

**A low budget is paid for in escapes.** Halving the defects that slip through needs a looser
budget or a better model, not a cleverer threshold. What the misses look like is shown in the
[failure-case figure](docs/experiments/EXP-001-patchcore-visa-conformal.md#failure-slices).
Worst categories first:

| Category | n fit / cal / test good / defective | FRR α = 1 % | Escape α = 1 % | FRR α = 5 % | Escape α = 5 % | Image AUROC |
|---|---|---|---|---|---|---|
| macaroni2 | 720 / 180 / 100 / 100 | 1 % [0, 2] | 98 % [96, 100] | 4 % [1, 8] | 86 % [79, 91] | 0.642 [0.569, 0.712] |
| macaroni1 | 720 / 180 / 100 / 100 | 0 % [0, 0] | 94 % [89, 98] | 2 % [0, 5] | 57 % [48, 66] | 0.903 [0.859, 0.941] |
| capsules | 433 / 109 / 60 / 100 | 2 % [0, 6] | 61 % [52, 70] | 5 % [0, 12] | 55 % [46, 64] | 0.750 [0.678, 0.816] |
| cashew | 350 / 100 / 50 / 100 | 0 % [0, 0] | 50 % [42, 59] | 1 % [0, 2] | 24 % [16, 32] | 0.976 [0.953, 0.992] |
| candle | 720 / 180 / 100 / 100 | 1 % [0, 3] | 48 % [40, 56] | 4 % [1, 8] | 17 % [10, 24] | 0.971 [0.950, 0.987] |
| pcb3 | 724 / 181 / 101 / 100 | 1 % [0, 2] | 46 % [37, 54] | 5 % [2, 10] | 24 % [16, 32] | 0.960 [0.935, 0.980] |
| pcb1 | 723 / 181 / 100 / 100 | **4 % [1, 6]** | 41 % [34, 48] | **10 % [5, 16]** | 8 % [4, 13] | 0.970 [0.949, 0.986] |
| pcb2 | 720 / 181 / 100 / 100 | 2 % [0, 5] | 39 % [31, 48] | 4 % [1, 8] | 19 % [13, 27] | 0.944 [0.912, 0.972] |
| fryum | 350 / 100 / 50 / 100 | 1 % [0, 2] | 36 % [27, 44] | 6 % [1, 13] | 23 % [15, 31] | 0.937 [0.901, 0.968] |
| pipe_fryum | 350 / 100 / 50 / 100 | 1 % [0, 2] | 24 % [19, 29] | 9 % [3, 17] | 2 % [0, 5] | 0.997 [0.992, 1.000] |
| pcb4 | 723 / 181 / 101 / 100 | 1 % [0, 3] | 11 % [6, 17] | 8 % [3, 13] | 2 % [0, 5] | 0.995 [0.988, 0.999] |
| chewinggum | 353 / 100 / 50 / 100 | 0 % [0, 0] | 5 % [2, 9] | 0 % [0, 0] | 4 % [1, 8] | 0.996 [0.989, 1.000] |

**Scoring only the part region helps a little and is now the default**
([EXP-004](docs/experiments/EXP-004-part-region-roi.md), [ADR-0021](docs/adr/0021-part-region-roi-in-the-graph.md)).
The region is estimated from the good fit images by a rule fixed before any test result;
patches outside it cannot set the score. Paired on the same memory banks, 12 categories × 3
seeds:

| Budget α | Escape rate, baseline → part region | Difference (points) | False-reject rate with the region |
|---|---|---|---|
| 1 % | 46.1 % → **44.4 %** | −1.8 [−2.2, −1.3] | 1.3 % [0.7, 1.9] |
| 5 % | 26.7 % → **24.5 %** | −2.1 [−2.8, −1.5] | 5.7 % [4.4, 7.1] |

Image AUROC rises by 0.29 points [0.06, 0.56] and AU-PRO by 2.0 points. Most escapes remain:
they are a feature problem (macaroni2 still lets 98 % through at α = 1 %), not a background
problem.

**Per category, the 5 % budget holds; 1 % fails in pcb1, and the cause is debris, not the
part** ([EXP-005](docs/experiments/EXP-005-gate-verdicts-pcb1.md)). The gate, fixed in code before
the results, passes a category when its calibration set is large enough and no seed's good
test parts contradict exchangeability (exact tail test, p ≥ 0.01). On the adopted pipeline:

| Budget and threshold | False-reject rate, pooled | Escape rate, pooled | Categories passing |
|---|---|---|---|
| 1 %, split conformal | 1.3 % [0.7, 1.9] | 44.4 % [42.4, 46.4] | 11 of 12 |
| 1 %, calibration-conditional (PAC, δ = 10 %) | — | — | none: needs 230 good calibration images, VisA has at most 181 |
| 5 %, split conformal | 5.7 % [4.4, 7.1] | 24.5 % [22.7, 26.5] | 12 of 12 |
| 5 %, calibration-conditional (PAC, δ = 10 %) | **3.4 %** [2.3, 4.4] | 31.6 % [29.5, 33.6] | 12 of 12 |

pcb1 rejects 5 of 100 good boards on two of three seeds at α = 1 % (p = 0.005). Eight of its ten
false rejects peak on hairs, fibres or a smudge lying beside the board, inside the part region;
lighting, position, board orientation and capture order are ruled out. At α = 1 % the threshold
is the largest of 181 calibration scores, so it depends on whether the worst piece of debris
lands in calibration or in test. With 50–101 good test images per category the gate only
catches large violations: at α = 5 % it flags a category whose real false-reject rate is 10 %
on one seed only 6–20 % of the time.

**The baseline reproduces published PatchCore numbers** (means over the 12 categories, %):

| Source | Image AUROC | Image AP | Pixel AUROC | Pixel AP | AU-PRO (30 % FPR) |
|---|---|---|---|---|---|
| **This repo, EXP-001** (WRN-50, 10 % coreset, 256 px, no crop, 3 seeds) | **92.0** | **93.2** | **98.4** | **39.9** | **89.4** |
| VisA paper, Table 6 (PatchCore, WRN-50) | 92.4 | 93.3 | 98.4 | 38.4 | — |
| EfficientAD, Tables 10 and 12 (PatchCore, WRN-101, 1 %, 224 px, no crop) | 94.3 | — | — | — | 79.7 |

The VisA paper does not state its resolution or coreset size, so half a point either way is
within what the settings explain. Our AU-PRO is ten points above the 79.7 that Batzner et al.
report for PatchCore; evaluating at native resolution changes ours by only −1.4 to +2.5 points
([EXP-003](docs/experiments/EXP-003-aupro-resolution.md)), so that gap is not explained and we
claim nothing from it.

<p align="center"><img src="assets/results-exp001-vs-published.svg" alt="This PatchCore matches the VisA paper on image AUROC (92.0 against 92.4); per-category image AUROC and AU-PRO with the published means" width="100%"></p> The two multiple-instance
categories with free-floating parts (macaroni2 at 0.64, capsules at 0.75) are where PatchCore
is weakest.

**Edge path on this laptop** ([EXP-002](docs/experiments/EXP-002-onnx-latency-int8.md)): batch 1,
256 × 256, p50 over 100 calls; pcb1 with a 1 % memory bank (7,404 patches); each precision
with its own conformal threshold. Source: [`results/EXP-002.json`](results/EXP-002.json).

| Runtime and precision | p50 (ms) | p95 (ms) | File (MB) | Image AUROC | FRR α = 5 % | Escape α = 5 % |
|---|---|---|---|---|---|---|
| PyTorch FP32, GPU (MPS) | 16.0 | 16.4 | — | — | — | — |
| ONNX Runtime FP32, CPU | 33.8 | 35.2 | 123.8 | 0.968 | 9 % | 6 % |
| **ONNX Runtime INT8 (convolutions), CPU** | **28.3** | 29.0 | 53.1 | **0.969** | 11 % | 6 % |
| ONNX Runtime INT8 (all ops), CPU | 35.6 | 38.5 | 31.4 | 0.969 | 9 % | 8 % |

**INT8 is safe for the decision but only a little faster here.** On three categories, INT8
convolutions change image AUROC by +0.2 to +0.8 points and run 1.07–1.19× faster than FP32 on
this CPU; the heat maps lose more (AU-PRO −0.3 to −1.9 points, −9.2 with the 10 % bank).
Quantising the distance search too is slower than FP32 on ONNX Runtime for ARM. The memory bank
dominates CPU latency: 202 ms with the 10 % bank of EXP-001 against 34 ms with 1 %, at the same
image AUROC on pcb1. **These are laptop numbers, not edge numbers.**

<p align="center"><img src="assets/results-exp002-latency.svg" alt="INT8 convolutions run 7 to 19 % faster than FP32 on the laptop CPU with no loss of image AUROC; the 10 % memory bank costs 202 ms per part against 34 ms with 1 %" width="100%"></p>

**What this does not show:**

- **Lighting drift, other cameras or real production parts.** VisA's defects were made by hand
  under one controlled set-up. The drift monitor and the recorded drift incident are stage 4.
- **Per-category guarantees with precision.** 50–101 good test images per category measure a
  1 % false-reject rate as zero, one or two rejections; only the pooled numbers are tight, and
  the per-category gate catches only large violations
  ([EXP-005](docs/experiments/EXP-005-gate-verdicts-pcb1.md)).
- **Edge numbers.** No Jetson, Raspberry Pi, TensorRT or OpenVINO result exists yet; EXP-002 ran
  on a shared laptop, one seed, model call only (no camera, resize or I/O).
- **A station.** OPC UA, MQTT, the C++ runner, OTA rollout and the review UI are designed
  ([ARCHITECTURE](docs/ARCHITECTURE.md)), not built.
- **A trained model.** The baseline builds a memory bank; the distilled student (stage 1) does
  not exist yet.

## Documentation

| Document | Contents |
|---|---|
| [PLAN](docs/PLAN.md) | Stages, gates, schedule, cut lines, budget |
| [ARCHITECTURE](docs/ARCHITECTURE.md) | Full target system: C4 context and containers, components, data flow, sequences, deployment; built vs planned |
| [EVAL_PROTOCOL](docs/EVAL_PROTOCOL.md) | Targets, splits, leakage rules, metrics, intervals, slices |
| [DATA_CARD](docs/DATA_CARD.md) | VisA source, licence, fingerprints, coverage, contracts, gaps |
| [MODEL_CARD](docs/MODEL_CARD.md) | The PatchCore baseline: intended use, settings, results, limits |
| [COMPUTE](docs/COMPUTE.md) | Where each job runs, hardware, cost log |
| [RISKS](docs/RISKS.md) | Risk register |
| [ADRs](docs/adr/README.md) | 21 decisions: 17 accepted, 4 proposed for later stages |
| [Experiments](docs/experiments/README.md) · [Failures](docs/failures/README.md) · [Results](docs/results/README.md) | Experiment records, post-mortems, results index |
| [BUILD_LOG](docs/BUILD_LOG.md) · [CHANGELOG](CHANGELOG.md) | Dated progress, releases |
| [PRIOR_ART](docs/PRIOR_ART.md) · [GLOSSARY](docs/GLOSSARY.md) | Related work; German–English quality terms |

## Repository layout

```text
gutteil/
├── src/gutteil/          # package: data, features, patchcore, calibration, decision,
│   │                     #   metrics, bootstrap, evaluate, edge (ONNX/INT8), tracking, cli
│   └── data/             # VisA catalogue, contracts, splits, download
├── tests/                # unit, property and simulation tests on synthetic images
├── scripts/              # result tables, literature check, exchangeability, gate report,
│                         #   pcb1 diagnosis, coreset benchmark
├── results/              # committed results JSON, per-image scores, failure-case PNGs
├── docs/                 # plan, architecture, protocol, cards, ADRs, experiments, failures
├── assets/               # banner and result charts (rendered by `make figures`)
├── data/                 # downloaded data, caches, ONNX files (git-ignored)
└── .github/              # CI, issue and pull-request templates
```

## Development

```bash
make setup      # uv python install 3.12 && uv sync --frozen
make lint       # ruff check, ruff format --check, mypy --strict
make test       # pytest with the 85 % coverage floor (synthetic images, no downloads)
make data       # download VisA + split CSV, verify SHA-256, extract, run contracts
make eval       # EXP-001: 12 categories x 3 seeds (about 1.5 h on an M5 laptop)
make edge       # EXP-002: ONNX export, latency, static INT8
make roi        # EXP-004: part-region ROI against the baseline, paired (about 2 h)
make gate       # EXP-005: per-category gate verdicts and pcb1 diagnosis (seconds)
make figures    # charts in assets/ from the committed results (CI checks they are fresh)
```

Python 3.12 with [uv](https://docs.astral.sh/uv/). On macOS the backbone, coreset and
nearest-neighbour search run on Apple MPS; elsewhere on the CPU. CI on Linux uses CPU-only
PyTorch wheels. MLflow runs are stored in `mlflow.db` (git-ignored);
`uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` browses them. See
[COMPUTE](docs/COMPUTE.md).

## Data and legal

- **VisA** (Zou et al., ECCV 2022) is used under **CC BY 4.0**; archive and split file are
  pinned by SHA-256 ([DATA_CARD](docs/DATA_CARD.md)). The repository does not contain the
  dataset. Committed result files contain per-image scores that name VisA files, and the
  failure-case PNGs are downscaled VisA images with heat-map overlays (adaptations under
  CC BY 4.0).
- **MVTec AD 2 / LOCO** (CC BY-NC-SA 4.0) are planned for later stages; results on them will be
  non-commercial.
- The **WideResNet-50 ImageNet weights** come from torchvision; ImageNet's terms restrict use to
  non-commercial research. A commercial deployment needs a backbone with clear terms
  ([ADR-0014](docs/adr/0014-dinov2-distillation-ddp.md)).
- Attribution details are in [NOTICE](NOTICE).

## Citation

If you use Gutteil, please cite it with the metadata in [CITATION.cff](CITATION.cff).

## Licence

Code: [MIT](LICENSE). Data: see [NOTICE](NOTICE).
