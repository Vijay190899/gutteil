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
> **Building in public.** Stage 0 is done; stage 1's calibration gate is measured. On all 12
> VisA categories with three seeds, PatchCore scoring the part region with a split-conformal
> threshold keeps the pooled false-reject rate at **1.3 % [0.7, 1.9]** for a 1 % budget and
> **5.7 % [4.4, 7.1]** for 5 %; the price is the escape rate, **44 %** and **25 %** of defective
> parts ([EXP-004](docs/experiments/EXP-004-part-region-roi.md)). Per category, **11 of 12** pass
> the false-reject gate at 1 % and **all 12** at 5 %; pcb1 fails at 1 % because hairs and fibres
> beside the board get scored ([EXP-005](docs/experiments/EXP-005-gate-verdicts-pcb1.md)). Image
> AUROC is 92.3; the whole-image baseline's 92.0 matches the 92.4 published for PatchCore in the
> VisA paper ([EXP-001](docs/experiments/EXP-001-patchcore-visa-conformal.md)). The whole
> scoring path runs as one ONNX graph; on this laptop's CPU it takes 34 ms per part in FP32 and
> 28 ms with INT8 convolutions ([EXP-002](docs/experiments/EXP-002-onnx-latency-int8.md)), and on
> all 12 categories INT8 keeps every decision rate within 0.3 points of FP32
> ([EXP-006](docs/experiments/EXP-006-int8-all-categories.md)); edge devices are not yet measured.
> A C++ runner reproduces the Python reference exactly on identical pixels
> ([EXP-008](docs/experiments/EXP-008-cpp-runner-parity-latency.md)). A distilled 3.4 M-parameter
> student keeps the false-reject guarantee but lets 82 % of defects through, so PatchCore stays
> the edge model ([EXP-009](docs/experiments/EXP-009-distilled-student-mps.md)). The station
> agent, OPC UA and fleet rollout are planned, not built. Every number here comes from a
> committed result file that names the code version, data version, hardware and seed. The
> [build log](docs/BUILD_LOG.md) records progress, and every decision is an
> [ADR](docs/adr/README.md).

## Kurzfassung

Gutteil ist ein Prüfplatz für die visuelle Prüfung an der Linie. Ein Anomaliemodell (PatchCore,
nur auf Gutteilen aufgebaut, bewertet nur den Bereich des Teils) bewertet jedes Teil; ein
split-konform kalibrierter Schwellwert entscheidet über Gutteil oder Ausschuss und garantiert
die vom Werk vorgegebene Pseudoausschussrate. Auf allen 12 VisA-Kategorien liegt sie gepoolt
bei 1,3 % für ein Budget von 1 % und bei 5,7 % für 5 %; dafür rutschen 44 % bzw. 25 % der
fehlerhaften Teile durch. Pro Kategorie bestehen 11 von 12 die Prüfung bei 1 % und alle 12 bei
5 %; pcb1 scheitert an Haaren und Fasern neben der Platine. Als ONNX-Graph braucht das Modell auf
der Laptop-CPU 34 ms pro Teil, mit INT8-Faltungen 28 ms. Ein C++-Runner auf ONNX Runtime liefert
auf identischen Pixeln exakt dieselben Scores und Entscheidungen wie die Python-Referenz. Ein
destilliertes Student-Modell hält die Garantie, lässt aber 82 % der Fehlteile durch; PatchCore
bleibt das Edge-Modell. Prüfplatz-Agent, OPC UA und Flottenbetrieb sind geplant. Vollständige
deutsche Fassung: [README.de.md](README.de.md).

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
| Station | `gutteil capture`, `gutteil own-split`, `gutteil package`, `edge/cpp` (`gutteil-runner`) | Capture tool for own parts (quality band, camera-control report, placement-grouped split); model package (ONNX with the ROI inside, manifest with τ per α and precision, SHA-256 checksums); C++17 runner on ONNX Runtime with a bit-exact port of Pillow's resize, held to the Python reference in CI | Runner and package built and measured ([ADR-0018](docs/adr/0018-model-package-format.md), [ADR-0019](docs/adr/0019-cpp-runner-implementation.md), [EXP-008](docs/experiments/EXP-008-cpp-runner-parity-latency.md)); capture tool built, not yet run on a real camera ([ADR-0020](docs/adr/0020-own-part-capture-and-split.md)); agent, OPC UA, MQTT and review UI planned |
| Fleet | registry, OTA, drift monitor, k3s | Shadow → canary → fleet with rollback; recalibration on drift | Planned ([ADR-0013](docs/adr/0013-ota-rollout-policy.md), [ADR-0015](docs/adr/0015-drift-detection.md)) |
| Student | `gutteil.distill`: DINOv2 → small CNN, DDP | A 3.4 M-parameter CNN trained to reproduce DINOv2 patch features of good parts, scored with PatchCore's memory bank | Measured on one Apple GPU, gate not met: escapes 81.6 % against PatchCore's 42.7 % at α = 1 % ([ADR-0016](docs/adr/0016-student-architecture.md), [ADR-0017](docs/adr/0017-student-anomaly-score.md), [EXP-009](docs/experiments/EXP-009-distilled-student-mps.md)); the 2 × T4 DDP run (EXP-010) not run |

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
| 1 · Calibrated decisions | Conformal thresholds; DINOv2 → CNN student with DDP | FRR ≤ α on held-out good images for every category; student within the baseline's escape interval | 🔄 calibration gate met at α = 5 % in 12 of 12 categories; at α = 1 % in 11 of 12 (pcb1: debris beside the board). Distillation measured, gate not met: the student keeps FRR but lets 81.6 % of defects through (EXP-009) |
| 2 · Edge export | ONNX, INT8 (PTQ, QAT if needed), TensorRT, OpenVINO, C++ runner | INT8 loses ≤ 1 point AUROC and keeps FRR ≤ α; latency fits a stated line speed | 🔄 INT8 accuracy gate met on all 12 categories (EXP-006: AUROC +0.10 points, FRR within budget); C++ runner and model package built, exact parity with the Python reference (EXP-008); laptop latency measured (EXP-002), no device numbers yet |
| 3 · Edge station | Agent, OPC UA and MQTT, review UI | End-to-end demo video on own parts | 🔄 capture tool and leakage-safe own-part split built, not yet run on a real camera; agent, OPC UA, MQTT and review UI not started |
| 4 · Fleet MLOps | Registry, OTA shadow and canary, drift monitor, retraining on k3s | One recorded lighting-drift incident: detected, recalibrated, recovered | ⚪ |
| 5 · Optional | Logical anomalies or synthetic defects | Per-class results with CIs | ⚪ |

The full plan, with schedule, cut lines and budget, is in [docs/PLAN.md](docs/PLAN.md).

## Results

The pipeline as it stands: PatchCore (WideResNet-50, 10 % coreset, 256 × 256, no crop) that
scores only the part region, with a split-conformal threshold per category. VisA, official
1-class test split, 12 categories, three seeds of the fit/calibration split; 95 % intervals
from a cluster bootstrap over test images (2,000 replicates). Code `0fe63ae`, data fingerprint
`d0e0cb68fd236138`, Apple M5 laptop (MPS). Sources:
[`results/EXP-004.json`](results/EXP-004.json) (rates) and
[`results/EXP-005.json`](results/EXP-005.json) (gate verdicts).

**Headline: decision rates and the per-category gate**
([EXP-004](docs/experiments/EXP-004-part-region-roi.md), [EXP-005](docs/experiments/EXP-005-gate-verdicts-pcb1.md)):

| Budget α | Threshold | False-reject rate, pooled (n good) | Escape rate, pooled (n defective) | Categories that pass the gate |
|---|---|---|---|---|
| 1 % | split conformal | **1.3 %** [0.7, 1.9] (962) | **44.4 %** [42.4, 46.4] (1,200) | **11 of 12** (pcb1 fails) |
| 1 % | calibration-conditional (PAC, δ = 10 %) | — | — | none: needs 230 good calibration images, VisA has at most 181 |
| 5 % | split conformal | **5.7 %** [4.4, 7.1] (962) | **24.5 %** [22.7, 26.5] (1,200) | **12 of 12** |
| 5 % | calibration-conditional (PAC, δ = 10 %) | 3.4 % [2.3, 4.4] (962) | 31.6 % [29.5, 33.6] (1,200) | 12 of 12 |

<p align="center"><img src="assets/results-gate.svg" alt="On the part-region pipeline 11 of 12 VisA categories pass the false-reject gate at alpha 1 % and all 12 at 5 %; pcb1 fails at 1 % because debris beside the board is scored; pooled false-reject rate 1.3 % and 5.7 %, escape rate 44 % and 25 %" width="100%"></p>

The gate certifies only the false-reject guarantee; it says nothing about escapes (macaroni2
passes with 98 % of its defects escaping at α = 1 %). Fixed in code before the results existed,
it passes a category when its calibration set is large enough for the method and no seed's
good test parts contradict exchangeability with the calibration parts (exact Beta-Binomial
tail test, p ≥ 0.01). Split conformal
guarantees the false-reject rate on average over calibration sets; PAC guarantees it for the
calibration set at hand with 90 % probability, and pays 7 points of escapes for it at α = 5 %.

**Per category, worst escape first** (seeds averaged; gate at α = 1 %):

| Category | n fit / cal / test good / defective | FRR α = 1 % | Escape α = 1 % | FRR α = 5 % | Escape α = 5 % | Image AUROC | Gate |
|---|---|---|---|---|---|---|---|
| macaroni2 | 720 / 180 / 100 / 100 | 1 % [0, 2] | 98 % [96, 100] | 6 % [2, 10] | 85 % [79, 91] | 0.642 [0.569, 0.712] | ✓ |
| macaroni1 | 720 / 180 / 100 / 100 | 0 % [0, 0] | 89 % [84, 94] | 1 % [0, 2] | 53 % [44, 63] | 0.931 [0.895, 0.960] | ✓ |
| capsules | 433 / 109 / 60 / 100 | 2 % [0, 6] | 61 % [52, 70] | 5 % [0, 12] | 55 % [46, 64] | 0.750 [0.678, 0.816] | ✓ |
| cashew | 350 / 100 / 50 / 100 | 0 % [0, 0] | 50 % [42, 59] | 2 % [0, 6] | 19 % [12, 26] | 0.976 [0.953, 0.992] | ✓ |
| candle | 720 / 180 / 100 / 100 | 1 % [0, 3] | 46 % [38, 54] | 6 % [2, 10] | 12 % [6, 18] | 0.971 [0.951, 0.987] | ✓ |
| pcb3 | 724 / 181 / 101 / 100 | 1 % [0, 2] | 46 % [37, 54] | 6 % [2, 11] | 21 % [13, 28] | 0.958 [0.933, 0.978] | ✓ |
| pcb1 | 723 / 181 / 100 / 100 | **3 % [1, 6]** | 38 % [31, 44] | 9 % [4, 15] | 5 % [2, 9] | 0.977 [0.958, 0.991] | **✗** |
| pcb2 | 720 / 181 / 100 / 100 | 2 % [0, 5] | 37 % [29, 46] | 6 % [2, 10] | 19 % [12, 27] | 0.944 [0.913, 0.971] | ✓ |
| fryum | 350 / 100 / 50 / 100 | 2 % [0, 5] | 30 % [21, 38] | 9 % [3, 17] | 17 % [11, 24] | 0.935 [0.898, 0.967] | ✓ |
| pipe_fryum | 350 / 100 / 50 / 100 | 1 % [0, 2] | 24 % [19, 30] | 12 % [5, 21] | 1 % [0, 3] | 0.997 [0.992, 1.000] | ✓ |
| pcb4 | 723 / 181 / 101 / 100 | 1 % [0, 4] | 8 % [3, 13] | 7 % [3, 12] | 2 % [0, 5] | 0.995 [0.990, 0.999] | ✓ |
| chewinggum | 353 / 100 / 50 / 100 | 0 % [0, 0] | 5 % [1, 10] | 0 % [0, 0] | 5 % [1, 10] | 0.997 [0.991, 1.000] | ✓ |

**pcb1 fails at 1 %, and the cause is debris, not the part.** It rejects 5 of 100 good boards
on two of three seeds (p = 0.005). Eight of its ten false rejects peak on hairs, fibres or a
smudge lying on the background beside the board, inside the part region; lighting, position,
board orientation and capture order are ruled out. At α = 1 % the threshold is the largest of
181 calibration scores, so it depends on whether the worst piece of debris lands in calibration
or in test. On a line, this is what the drift monitor must flag
([ADR-0015](docs/adr/0015-drift-detection.md)); a clean fixture removes it.

**The gate sees only large violations.** With 50–101 good test images per category, a category
whose real false-reject rate is 10 % at α = 5 % is flagged on one seed only 6–20 % of the time;
eight categories measure above 5 % at α = 5 % within intervals the gate cannot resolve. Only
the pooled numbers are tight.

**A low budget is paid for in escapes.** At α = 1 % almost half of all defects pass, and in the
two categories with free-floating parts (macaroni2, capsules) most do: that is the features'
limit, not the threshold's. What the misses look like is shown in the
[failure-case figure](docs/experiments/EXP-001-patchcore-visa-conformal.md#failure-slices).

### How we got here

**Baseline** ([EXP-001](docs/experiments/EXP-001-patchcore-visa-conformal.md)): the same PatchCore
scoring the whole image held the pooled budget (1.2 % [0.7, 1.7] at α = 1 %, 5.1 % [3.8, 6.5] at
5 %) and let 46.1 % and 26.7 % of defects through. Simulation over 20,000 synthetic calibration
draws confirms the threshold rule itself (`tests/test_calibration.py`). At α = 1 % every
category's threshold is its largest calibration score (k = n for n = 100–181), so one unusual
good image sets it: candle's escape rate moves from 32 % to 69 % between seeds.

**Part region** ([EXP-004](docs/experiments/EXP-004-part-region-roi.md),
[ADR-0021](docs/adr/0021-part-region-roi-in-the-graph.md)): two of the three false rejects in the
baseline's failure figure fired on specks beside the part. Scoring only the region where parts sit, estimated from the
good fit images by a rule fixed before any test result, was adopted because every
pre-registered check held. Paired on the same memory banks:

| Budget α | EXP-001: FRR / escape | EXP-004: FRR / escape | Escape change (points, paired) |
|---|---|---|---|
| 1 % | 1.2 % / 46.1 % | 1.3 % / **44.4 %** | **−1.8** [−2.2, −1.3] |
| 5 % | 5.1 % / 26.7 % | 5.7 % / **24.5 %** | **−2.1** [−2.8, −1.5] |

Image AUROC rose by 0.29 points [0.06, 0.56] (92.0 → 92.3) and AU-PRO by 2.0 points; the
false-reject change is within noise (+0.1 [−0.1, +0.3] and +0.6 [−0.1, +1.2] points). No defect
touching the edge of the region changed its verdict at α = 1 %.

**The baseline reproduces published PatchCore numbers** (means over the 12 categories, %):

| Source | Image AUROC | Image AP | Pixel AUROC | Pixel AP | AU-PRO (30 % FPR) |
|---|---|---|---|---|---|
| **This repo, EXP-001** (WRN-50, 10 % coreset, 256 px, no crop, 3 seeds) | **92.0** | **93.2** | **98.4** | **39.9** | **89.4** |
| This repo, EXP-007 (WRN-101, 1 %, 224 px, no crop: Batzner et al.'s setting, 3 seeds) | 91.8 | — | 97.9 | 38.5 | 85.2 |
| VisA paper, Table 6 (PatchCore, WRN-50) | 92.4 | 93.3 | 98.4 | 38.4 | — |
| EfficientAD, Tables 10 and 12 (PatchCore, WRN-101, 1 %, 224 px, no crop) | 94.3 | — | — | — | 79.7 |

The VisA paper does not state its resolution or coreset size, so half a point either way is
within what the settings explain. Our AU-PRO is ten points above the 79.7 that Batzner et al.
report for PatchCore. Evaluating at native resolution changes ours by only −1.4 to +2.5 points
([EXP-003](docs/experiments/EXP-003-aupro-resolution.md)). Running our PatchCore in their
setting ([EXP-007](docs/experiments/EXP-007-wrn101-224-ablation.md)) lowers AU-PRO by 4.2 points
to 85.2, about 40 % of the gap, and leaves image AUROC where it was (−0.2 points [−0.9, +0.5],
paired), 2.5 below their 94.3. The rest of both gaps is not explained, and we claim nothing
from it; untested candidates, such as PatchCore's image-score re-weighting, are listed in
EXP-007.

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
this CPU; the heat maps lose more (AU-PRO −0.3 to −1.9 points, −9.2 with the 10 % bank). On all
12 categories and three seeds of the adopted pipeline
([EXP-006](docs/experiments/EXP-006-int8-all-categories.md)), INT8 changes mean image AUROC by
+0.10 points [−0.08, +0.27] and the pooled false-reject and escape rates by at most 0.3 points
(every paired interval contains 0; FRR 0.9 % [0.5, 1.4] at α = 1 %, 5.2 % [4.1, 6.5] at 5 %): the
stage-2 accuracy gate passes. The map is coarser: AU-PRO −1.2 points, pixel AP 39.9 → 16.2.
Quantising the distance search too is slower than FP32 on ONNX Runtime for ARM. The memory bank
dominates CPU latency: 202 ms with the 10 % bank of EXP-001 against 34 ms with 1 %, at the same
image AUROC on pcb1. **These are laptop numbers, not edge numbers.**

<p align="center"><img src="assets/results-exp002-latency.svg" alt="INT8 convolutions run 7 to 19 % faster than FP32 on the laptop CPU with no loss of image AUROC; the 10 % memory bank costs 202 ms per part against 34 ms with 1 %" width="100%"></p>

**The C++ runner reproduces the Python reference exactly**
([EXP-008](docs/experiments/EXP-008-cpp-runner-parity-latency.md)). A model package
([ADR-0018](docs/adr/0018-model-package-format.md)) holds the ONNX graph with the part-region
ROI, the preprocessing spec, and τ for each α and precision. The C++17 runner on ONNX Runtime
([ADR-0019](docs/adr/0019-cpp-runner-implementation.md)) decodes with stb_image and resizes
with a bit-exact port of Pillow. On PNG copies of the pcb1, macaroni2 and cashew test images
(1,100 image–precision pairs, FP32 and INT8), every score is identical to the Python
reference, and every verdict agrees at α = 1 % and 5 %. CI repeats the parity check on Linux
on every push, with a tiny synthetic model (no VisA data). On the original JPEGs, the two
decoders differ by up to 2 grey levels and flip 7 of 2,200
verdicts, all on defects near τ; this is why the capture tool stores lossless PNG. On this
laptop C++ does not run the model faster (same ONNX Runtime, 30–44 ms per part at p50). It
finishes a cold single-image run 0.04–0.07 s sooner and uses 23–32 MB less memory. Source:
[`results/EXP-008.json`](results/EXP-008.json).

**The distilled student keeps the guarantee but misses most defects**
([EXP-009](docs/experiments/EXP-009-distilled-student-mps.md)). A 3.4 M-parameter CNN, trained
from scratch on one Apple GPU to reproduce DINOv2 patch features of good parts, was scored
exactly like PatchCore: same images, seeds 0–1, part region on both sides. It keeps the
false-reject guarantee (1.1 % [0.6, 1.6] at α = 1 %) and runs faster on the laptop CPU: 2.2×
with the 10 % bank (88 against 196 ms per part) and 3.9× with 1 % (12 against 46 ms). But it
lets 81.6 % [79.9, 83.4] of defects through against PatchCore's 42.7 % [40.7, 44.8], so the
stage-1 gate fails and PatchCore stays the edge model. The DDP training code is tested on the
CPU; the planned 2 × T4 run (EXP-010) has not been run. Sources:
[`results/EXP-009.json`](results/EXP-009.json), [`results/EXP-009-latency.json`](results/EXP-009-latency.json).

**What this does not show:**

- **Lighting drift, other cameras or real production parts.** VisA's defects were made by hand
  under one controlled set-up. The drift monitor and the recorded drift incident are stage 4.
- **Per-category guarantees with precision.** 50–101 good test images per category measure a
  1 % false-reject rate as zero, one or two rejections; only the pooled numbers are tight, and
  the per-category gate catches only large violations
  ([EXP-005](docs/experiments/EXP-005-gate-verdicts-pcb1.md)).
- **Edge numbers.** No Jetson, Raspberry Pi, TensorRT or OpenVINO result exists yet; EXP-002 ran
  on a shared laptop, one seed, model call only (no camera, resize or I/O).
- **A station.** The C++ runner and the capture tool exist; the capture tool has not yet run on
  a real camera. OPC UA, MQTT, the station agent, OTA rollout and the review UI are designed
  ([ARCHITECTURE](docs/ARCHITECTURE.md)), not built.
- **A student that replaces PatchCore.** The distilled student fails the escape gate on one
  Apple GPU with two seeds; the longer 2 × T4 DDP run (EXP-010) has not been run.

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
| [Capture runbook](docs/runbooks/capture.md) · [edge/cpp](edge/cpp/README.md) | Photographing own parts: set-up, counts, keys · building and using the C++ runner |
| [PRIOR_ART](docs/PRIOR_ART.md) · [GLOSSARY](docs/GLOSSARY.md) | Related work; German–English quality terms |

## Repository layout

```text
gutteil/
├── src/gutteil/          # package: data, features, patchcore, calibration, decision,
│   │                     #   metrics, bootstrap, evaluate, edge (ONNX/INT8), roi, gate,
│   │                     #   package, capture, tracking, cli
│   ├── data/             # VisA catalogue, contracts, splits, download
│   └── distill/          # DINOv2 teacher, student, feature cache, DDP training
├── edge/cpp/             # C++17 runner on ONNX Runtime (gutteil-runner)
├── kaggle/               # 2 × T4 DDP runner for EXP-010 (not run)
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
make distill    # EXP-009: DINOv2 teacher, student training, latency, evaluation (~2.5 h, MPS)
make runner     # C++ runner: pinned ONNX Runtime (SHA-256 checked), CMake from the uv "cpp" group
make exp008     # EXP-008: C++ runner against the Python reference on VisA
uv run gutteil capture --part <name>    # photograph own parts (docs/runbooks/capture.md)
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
