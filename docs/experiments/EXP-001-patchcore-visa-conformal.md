# EXP-001: PatchCore with split-conformal thresholds on all 12 VisA categories

- **Date:** 2026-12-17
- **Status:** done
- **Results file:** [`results/EXP-001.json`](../../results/EXP-001.json) · per-image scores
  [`results/EXP-001/scores.csv`](../../results/EXP-001/scores.csv) · **MLflow experiment:** `EXP-001`
  (36 runs, one per category and seed; run ids in the results file under `per_seed`)
- **Code version:** `44b03e9774ad76eb89fcaef63214be1a1bc8a18e` (captured when the run started)

## Question

With a PatchCore memory bank built from good parts only and a split-conformal threshold set on
held-out good parts, does the false-reject rate on VisA's test split stay at or below the budget
α = 1 % and 5 %, and what escape rate does each budget buy? Secondary: are the literature
metrics in the published range for PatchCore on VisA?

## Hypothesis

1. Pooled over categories, the achieved FRR is at or below α within its 95 % interval for both
   budgets, because the conformal guarantee holds whenever good test images are exchangeable
   with the calibration images. Falsified if the pooled interval lies above α.
2. Per category, FRR stays within its interval of α; categories where it does not point to
   train/test differences in VisA (exchangeability), not to a bug.
3. Escape rates are high at α = 1 % for the multiple-instance categories (macaroni, capsules),
   where good-part variation is large.
4. Mean image AUROC lands in the published range for PatchCore on VisA (92.4 in the VisA paper
   with WRN-50, 94.3 in EfficientAD with WRN-101); a few points either way are explained by
   resolution, crop, coreset and fit-set size.

## Setup

| Item | Value |
|---|---|
| Data | VisA 1-class split, archive SHA-256 `2eb8690c…`, split CSV `a48557e6…`, fingerprint `d0e0cb68fd236138` ([DATA_CARD](../DATA_CARD.md)) |
| Split | per category and seed: fit / calibration from train-good with `n_cal = max(⌈0.2 N⌉, 100)`; official test split ([EVAL_PROTOCOL](../EVAL_PROTOCOL.md) §3) |
| Model | PatchCore, WRN-50 layer2+3, 256 × 256 input without crop, 10 % greedy coreset on a 128-d projection, k = 1, σ = 4 ([MODEL_CARD](../MODEL_CARD.md)) |
| Decision | split-conformal τ for α ∈ {1 %, 5 %}; reject when score > τ |
| Seeds | 0, 1, 2 (each seed: its own fit/calibration split, coreset start and projection) |
| Intervals | 95 % percentile cluster bootstrap over test images, 2,000 replicates, seeds averaged inside each replicate |
| Hardware | Apple M5 laptop, 10 cores, 16 GB; PyTorch 2.16 on MPS (backbone, coreset, kNN); shared with another heavy job |
| Command | `uv run gutteil exp001` (= `make eval`) |
| Wall time / peak memory | 6,082 s (101 min); peak resident memory 4.7 GB in the results file, 5.0 GB maximum RSS from `/usr/bin/time -l` |

## Results

All rates are means over seeds 0–2 with 95 % cluster-bootstrap intervals over test images
(2,000 replicates); n is the number of test images.

**Decision rates, all categories**

| Budget α | FRR, pooled (n good) | Escape, pooled (n defective) | FRR, mean of categories | Escape, mean of categories |
|---|---|---|---|---|
| 1 % | 1.2 % [0.7, 1.7] (962) | 46.1 % [44.1, 48.1] (1200) | 1.1 % [0.6, 1.6] | 46.1 % [44.1, 48.1] |
| 5 % | 5.1 % [3.8, 6.5] (962) | 26.7 % [24.6, 28.7] (1200) | 4.9 % [3.7, 6.3] | 26.7 % [24.6, 28.7] |

<p align="center"><img src="../../assets/results-exp001.svg" alt="Pooled over 12 VisA categories the false-reject rate stays at the budget (1.2 % at alpha 1 %, 5.1 % at 5 %) while 46 % and 27 % of defects escape; pcb1 breaks the budget" width="100%"></p>

This is the whole-image baseline. The adopted pipeline scores only the part region
([EXP-004](EXP-004-part-region-roi.md)); its per-category gate verdicts are in
[EXP-005](EXP-005-gate-verdicts-pcb1.md).

**Per category, worst escape rate at α = 1 % first**

| Category | n fit / cal / test good / test defective | FRR α=1 % | Escape α=1 % | FRR α=5 % | Escape α=5 % | Image AUROC | AU-PRO |
|---|---|---|---|---|---|---|---|
| macaroni2 | 720 / 180 / 100 / 100 | 1 % [0, 2] | 98 % [96, 100] | 4 % [1, 8] | 86 % [79, 91] | 0.642 [0.569, 0.712] | 0.863 ± 0.006 |
| macaroni1 | 720 / 180 / 100 / 100 | 0 % [0, 0] | 94 % [89, 98] | 2 % [0, 5] | 57 % [48, 66] | 0.903 [0.859, 0.941] | 0.900 ± 0.003 |
| capsules | 433 / 109 / 60 / 100 | 2 % [0, 6] | 61 % [52, 70] | 5 % [0, 12] | 55 % [46, 64] | 0.750 [0.678, 0.816] | 0.822 ± 0.011 |
| cashew | 350 / 100 / 50 / 100 | 0 % [0, 0] | 50 % [42, 59] | 1 % [0, 2] | 24 % [16, 32] | 0.976 [0.953, 0.992] | 0.949 ± 0.001 |
| candle | 720 / 180 / 100 / 100 | 1 % [0, 3] | 48 % [40, 56] | 4 % [1, 8] | 17 % [10, 24] | 0.971 [0.950, 0.987] | 0.958 ± 0.002 |
| pcb3 | 724 / 181 / 101 / 100 | 1 % [0, 2] | 46 % [37, 54] | 5 % [2, 10] | 24 % [16, 32] | 0.960 [0.935, 0.980] | 0.864 ± 0.005 |
| pcb1 | 723 / 181 / 100 / 100 | 4 % [1, 6] | 41 % [34, 48] | 10 % [5, 16] | 8 % [4, 13] | 0.970 [0.949, 0.986] | 0.936 ± 0.001 |
| pcb2 | 720 / 181 / 100 / 100 | 2 % [0, 5] | 39 % [31, 48] | 4 % [1, 8] | 19 % [13, 27] | 0.944 [0.912, 0.972] | 0.893 ± 0.002 |
| fryum | 350 / 100 / 50 / 100 | 1 % [0, 2] | 36 % [27, 44] | 6 % [1, 13] | 23 % [15, 31] | 0.937 [0.901, 0.968] | 0.850 ± 0.005 |
| pipe_fryum | 350 / 100 / 50 / 100 | 1 % [0, 2] | 24 % [19, 29] | 9 % [3, 17] | 2 % [0, 5] | 0.997 [0.992, 1.000] | 0.949 ± 0.002 |
| pcb4 | 723 / 181 / 101 / 100 | 1 % [0, 3] | 11 % [6, 17] | 8 % [3, 13] | 2 % [0, 5] | 0.995 [0.988, 0.999] | 0.885 ± 0.008 |
| chewinggum | 353 / 100 / 50 / 100 | 0 % [0, 0] | 5 % [2, 9] | 0 % [0, 0] | 4 % [1, 8] | 0.996 [0.989, 1.000] | 0.854 ± 0.003 |

**Literature metrics, macro mean over categories**

| Image AUROC [95 % CI] | Pixel AUROC | Pixel AP | AU-PRO (30 % FPR) |
|---|---|---|---|
| 0.920 [0.910, 0.931] | 0.984 | 0.399 | 0.894 |

**Comparison with published PatchCore numbers on VisA** (means over 12 categories, %;
`scripts/literature_check.py`, also written to [`results/literature.json`](../../results/literature.json))

| Source | Image AU-ROC | Image AU-PR | Pixel AU-ROC | Pixel AU-PR | AU-PRO (30 %) |
|---|---|---|---|---|---|
| **This repo, EXP-001** (WRN-50, 10 % coreset, 256 px, no crop, seeds 0–2) | 92.0 | 93.2 | 98.4 | 39.9 | 89.4 |
| VisA paper, Table 6 (PatchCore, WRN-50, supervised pre-training) | 92.4 | 93.3 | 98.4 | 38.4 | — |
| EfficientAD, Tables 10/12 (PatchCore, WRN-101, 1 % coreset, 224 px, no crop) | 94.3 | — | — | — | 79.7 |

**Pixel metrics per category** (mean ± sd over seeds)

| Category | Pixel AUROC | Pixel AP | AU-PRO |
|---|---|---|---|
| candle | 0.993 ± 0.000 | 0.225 ± 0.001 | 0.958 ± 0.002 |
| capsules | 0.986 ± 0.002 | 0.615 ± 0.007 | 0.822 ± 0.011 |
| cashew | 0.989 ± 0.000 | 0.635 ± 0.001 | 0.949 ± 0.001 |
| chewinggum | 0.988 ± 0.000 | 0.427 ± 0.014 | 0.854 ± 0.003 |
| fryum | 0.952 ± 0.001 | 0.405 ± 0.001 | 0.850 ± 0.005 |
| macaroni1 | 0.984 ± 0.001 | 0.105 ± 0.002 | 0.900 ± 0.003 |
| macaroni2 | 0.966 ± 0.002 | 0.022 ± 0.000 | 0.863 ± 0.006 |
| pcb1 | 0.997 ± 0.000 | 0.881 ± 0.000 | 0.936 ± 0.001 |
| pcb2 | 0.987 ± 0.000 | 0.155 ± 0.001 | 0.893 ± 0.002 |
| pcb3 | 0.989 ± 0.000 | 0.217 ± 0.001 | 0.864 ± 0.005 |
| pcb4 | 0.986 ± 0.001 | 0.448 ± 0.004 | 0.885 ± 0.008 |
| pipe_fryum | 0.992 ± 0.000 | 0.650 ± 0.000 | 0.949 ± 0.002 |

**Thresholds per seed** (anomaly-score units)

| Category | τ at α=1 % (seeds) | τ at α=5 % (seeds) | Bank size |
|---|---|---|---|
| macaroni2 | 1.723, 1.789, 2.027 | 1.589, 1.617, 1.572 | 73728 |
| macaroni1 | 1.790, 1.621, 1.679 | 1.307, 1.364, 1.339 | 73728 |
| capsules | 1.871, 1.936, 1.956 | 1.820, 1.843, 1.828 | 44339 |
| cashew | 1.511, 1.768, 1.773 | 1.426, 1.443, 1.446 | 35840 |
| candle | 1.307, 1.380, 1.677 | 1.174, 1.167, 1.198 | 73728 |
| pcb3 | 1.555, 1.637, 1.459 | 1.378, 1.365, 1.381 | 74138 |
| pcb1 | 1.923, 1.499, 1.453 | 1.345, 1.341, 1.327 | 74035 |
| pcb2 | 1.547, 1.433, 1.639 | 1.355, 1.337, 1.320 | 73728 |
| fryum | 1.517, 1.594, 1.375 | 1.379, 1.346, 1.310 | 35840 |
| pipe_fryum | 1.320, 1.399, 1.767 | 1.254, 1.264, 1.242 | 35840 |
| pcb4 | 1.509, 1.604, 1.478 | 1.289, 1.304, 1.321 | 74035 |
| chewinggum | 1.397, 1.428, 1.441 | 1.358, 1.335, 1.362 | 36147 |


## Analysis

**Hypothesis 1 holds: the pooled false-reject rate stays at the budget.** 1.2 % [0.7, 1.7] at
α = 1 % and 5.1 % [3.8, 6.5] at α = 5 %, over 962 good test images. Both intervals contain α. The
conformal rule's expected false-reject rate for these calibration sizes is 0.55–0.99 % at α = 1 %
and 4.5–5.0 % at α = 5 % (`expected_frr_bound` in the results file), so the pooled numbers are
where the theory puts them.

**At α = 1 % the threshold is the largest calibration score.** With n = 100–181,
k = ⌈(n + 1)(1 − α)⌉ = n. One unusual good image in the calibration set therefore decides the
threshold, and the escape rate swings with it: candle 32 %, 43 %, 69 % over the three seeds;
cashew 32 %, 59 %, 60 %. The pooled interval hides this; the threshold table shows it
(candle: τ = 1.31, 1.38, 1.68). A station that keeps one threshold for weeks should use the
calibration-conditional threshold or more calibration images
([ADR-0005](../adr/0005-split-conformal-threshold.md)).

<p align="center"><img src="../../assets/results-exp001-tradeoff.svg" alt="Tightening alpha from 5 % to 1 % raises escapes in the median category (pcb3) from 24 % to 46 %" width="100%"></p>

**Hypothesis 2 fails for pcb1.** Its false-reject rate is above α on every seed (0/4/7 of 100 at
α = 1 %, 11/9/10 of 100 at α = 5 %). The exact tail test below gives p = 0.0006 and 0.015 for two
seeds at α = 1 %: the good test images of pcb1 have a heavier upper tail than its held-out good
train images, while the medians agree (KS p = 0.39–0.89). No other category shows a comparable
break; pipe_fryum's bulk is slightly shifted (KS p = 0.02–0.04 on two seeds) with one tail
p-value of 0.033. The split is VisA's own; we do not know how its authors drew it. This is the
practical meaning of the exchangeability assumption: a station whose good parts drift in the
tail breaks the guarantee while its median looks fine.

**Exchangeability diagnostic** (`scripts/exchangeability.py`; tail p-value =
P(X ≥ observed) for X ~ Beta-Binomial(m, n − k + 1, k), exact under exchangeability):

| Category | median score: calibration / test good | KS p-value (seeds) | good rejected at α=1 % (seeds) | tail p-value α=1 % | good rejected at α=5 % (seeds) | tail p-value α=5 % |
|---|---|---|---|---|---|---|
| candle | 0.942 / 0.943 | 0.88, 0.4, 0.44 | 2/100, 1/100, 0/100 | 0.13, 0.36, 1 | 4/100, 4/100, 4/100 | 0.68, 0.68, 0.68 |
| capsules | 1.702 / 1.706 | 0.88, 0.27, 0.31 | 2/60, 1/60, 1/60 | 0.12, 0.36, 0.36 | 3/60, 3/60, 3/60 | 0.48, 0.48, 0.48 |
| cashew | 1.214 / 1.187 | 0.43, 0.1, 0.13 | 0/50, 0/50, 0/50 | 1, 1, 1 | 1/50, 0/50, 0/50 | 0.87, 1, 1 |
| chewinggum | 1.230 / 1.226 | 0.43, 0.35, 0.1 | 0/50, 0/50, 0/50 | 1, 1, 1 | 0/50, 0/50, 0/50 | 1, 1, 1 |
| fryum | 1.172 / 1.181 | 0.8, 0.94, 0.35 | 0/50, 0/50, 1/50 | 1, 1, 0.33 | 2/50, 2/50, 5/50 | 0.65, 0.65, 0.14 |
| macaroni1 | 1.081 / 1.081 | 0.16, 0.44, 0.48 | 0/100, 0/100, 0/100 | 1, 1, 1 | 2/100, 2/100, 3/100 | 0.92, 0.92, 0.82 |
| macaroni2 | 1.306 / 1.317 | 0.32, 0.34, 0.48 | 1/100, 1/100, 0/100 | 0.36, 0.36, 1 | 3/100, 3/100, 7/100 | 0.82, 0.82, 0.26 |
| pcb1 | 1.153 / 1.159 | 0.65, 0.89, 0.39 | 0/100, 4/100, 7/100 | 1, 0.015, 0.00063 | 11/100, 9/100, 10/100 | 0.034, 0.1, 0.06 |
| pcb2 | 1.149 / 1.152 | 0.63, 0.45, 0.32 | 2/100, 2/100, 2/100 | 0.13, 0.13, 0.13 | 3/100, 5/100, 5/100 | 0.82, 0.52, 0.52 |
| pcb3 | 1.173 / 1.179 | 0.34, 0.37, 0.8 | 1/101, 0/101, 2/101 | 0.36, 1, 0.13 | 6/101, 6/101, 4/101 | 0.38, 0.38, 0.68 |
| pcb4 | 1.104 / 1.101 | 0.69, 0.56, 0.33 | 1/101, 0/101, 2/101 | 0.36, 1, 0.13 | 8/101, 9/101, 7/101 | 0.17, 0.11, 0.26 |
| pipe_fryum | 1.091 / 1.115 | 0.04, 0.02, 0.43 | 1/50, 0/50, 0/50 | 0.33, 1, 1 | 4/50, 3/50, 7/50 | 0.25, 0.43, 0.033 |

**Hypothesis 3 holds and is starker than expected.** The multiple-instance categories pay most
for a low budget: macaroni2 lets 98 % of defects through at α = 1 % (86 % at α = 5 %), macaroni1
94 %, capsules 61 %. For macaroni1 the median defect score (1.30) barely exceeds the 95th
percentile of good scores (1.30–1.34), and a handful of good calibration images score 1.4–1.8:
the threshold that protects good parts sits above most defects.

**Hypothesis 4 holds: the literature metrics match the VisA paper.** Mean image AUROC 92.0
against 92.4, image AP 93.2 against 93.3, pixel AUROC 98.4 against 98.4, pixel AP 39.9 against
38.4. The paper does not state its resolution, crop or coreset size, and our memory bank is fit
on 78–82 % of the training images (the rest is calibration), so agreement within half a point is
as close as the settings allow. EfficientAD reports 94.3 image AUROC for PatchCore with a
WideResNet-101 and 79.7 AU-PRO; our AU-PRO of 89.4 is ten points higher. A check at native
resolution ([EXP-003](EXP-003-aupro-resolution.md)) moved AU-PRO by only −1.4 to +2.5 points, and
the metric matches the published definition, so the gap is **not explained**; the settings differ
(backbone, input size, a 1 % coreset that EXP-002 shows lowers AU-PRO). We make no claim from it.

**Calibration-conditional thresholds** (`scripts/pac_analysis.py`, α = 5 %, δ = 10 %; same
scores, recomputed offline):

| Category | n cal | rank k marginal / PAC | FRR marginal | FRR PAC | Escape marginal | Escape PAC |
|---|---|---|---|---|---|---|
| candle | 180 | 172 / 176 | 4.0 % | 2.7 % | 16.7 % | 27.3 % |
| capsules | 109 | 105 / 107 | 5.0 % | 4.4 % | 55.0 % | 57.0 % |
| cashew | 100 | 96 / 99 | 0.7 % | 0.0 % | 23.7 % | 46.7 % |
| chewinggum | 100 | 96 / 99 | 0.0 % | 0.0 % | 4.3 % | 4.3 % |
| fryum | 100 | 96 / 99 | 6.0 % | 1.3 % | 22.7 % | 30.7 % |
| macaroni1 | 180 | 172 / 176 | 2.3 % | 1.3 % | 57.0 % | 70.7 % |
| macaroni2 | 180 | 172 / 176 | 4.3 % | 3.0 % | 85.7 % | 89.3 % |
| pcb1 | 181 | 173 / 177 | 10.0 % | 8.3 % | 8.0 % | 11.7 % |
| pcb2 | 181 | 173 / 177 | 4.3 % | 2.7 % | 19.3 % | 22.3 % |
| pcb3 | 181 | 173 / 177 | 5.3 % | 3.3 % | 23.7 % | 29.3 % |
| pcb4 | 181 | 173 / 177 | 7.9 % | 5.9 % | 2.3 % | 3.3 % |
| pipe_fryum | 100 | 96 / 99 | 9.3 % | 1.3 % | 1.7 % | 11.0 % |
| **pooled** | | | 5.1 % | 3.3 % | 26.7 % | 33.6 % |

The PAC threshold cuts the pooled false-reject rate from 5.1 % to 3.3 % and raises escapes from
26.7 % to 33.6 %. It would not have saved pcb1 (8.3 %), because pcb1's problem is not an unlucky
calibration draw but a shift between calibration and test images.

## Failure slices

Worst first by escape rate at α = 1 %: macaroni2 (98 %), macaroni1 (94 %), capsules (61 %),
cashew (50 %), candle (48 %). Worst by false-reject rate: pcb1 (4 % and 10 %), pipe_fryum and
pcb4 at α = 5 % (9 % and 8 %, on 50 and 101 good images).

<p align="center"><img src="../../assets/failure-cases.png" alt="Three missed defects and three rejected good parts at alpha 1 %, with the true defect outlined and the anomaly map overlaid" width="100%"></p>

The figure is rebuilt from the seed-0 model by `gutteil cases`, which also checks that the
recomputed scores reproduce the stored ones ([`results/EXP-001/cases/manifest.json`](../../results/EXP-001/cases/manifest.json)).
Images: VisA (Zou et al., ECCV 2022), CC BY 4.0.

For seed 0 at α = 1 %, the most confident escape and false reject per category are saved in
[`results/figures/`](../../results/figures/) (VisA images, CC BY 4.0; see the README there).
What they show:

- **Small defects vanish at 256 × 256.** chewinggum's missed defect is two specks on the corners
  of the gum; capsules' missed defect is barely visible at this size. VisA images are about
  1,500 × 1,000; downscaling 5× costs these defects.
- **Free-floating parts.** macaroni2 and capsules have parts in random positions and poses; the
  memory bank cannot cover every arrangement, so good images score high and the threshold rises.
- **Corners and borders.** candle's false reject is a hot spot in the image corner, where patches
  are rare in the memory bank.

Not saved as figures: per-defect-type results (VisA's defect classes are in the masks but were
not used).

## Decision

- **Stage 0 gate met:** the baseline reproduces the published PatchCore numbers on VisA.
- **Stage 1 gate (FRR ≤ α for every category) not met:** it holds pooled and in 11 of 12
  categories; pcb1 breaks it through a calibration–test shift. Kept as a documented failure of the
  assumption, not tuned away.
- The README headline is the pooled decision table, with pcb1 called out.
- Next: the latency and INT8 cost on the laptop (EXP-002), then the distilled student, which has
  to beat these escape rates at α = 1 %; higher resolution for the multiple-instance categories is
  a candidate ablation.

## What this does not show

- Lighting drift, other cameras, real production parts (VisA was captured under one controlled
  set-up with hand-made defects).
- Precise per-category guarantees: 50–101 good test images measure a 1 % rate as 0, 1 or 2
  rejections.
- Full calibration variability: three seeds sample the calibration draw only coarsely.
- Native-resolution pixel metrics.
- Anything about edge hardware or a running station.

## Links

- [ADR-0002](../adr/0002-decision-at-a-fixed-reject-budget.md) · [ADR-0004](../adr/0004-own-patchcore-implementation.md) ·
  [ADR-0005](../adr/0005-split-conformal-threshold.md) · [ADR-0006](../adr/0006-split-protocol.md)
- [FAIL-002](../failures/FAIL-002-slow-greedy-coreset.md) · [FAIL-003](../failures/FAIL-003-alpha-1pct-infeasible-with-80-20.md)
- Reproduce the tables: `uv run python scripts/results_tables.py results/EXP-001.json`,
  `scripts/literature_check.py`, `scripts/exchangeability.py`, `scripts/pac_analysis.py`

- MLflow runs (experiment `EXP-001`): 36 runs, one per category and seed; ids under `per_seed[].mlflow_run_id`, e.g. `3aa4f7c971d144e797c4c2ac7156bbba` (candle, seed 0).
