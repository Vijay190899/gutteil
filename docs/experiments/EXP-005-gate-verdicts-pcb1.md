# EXP-005: Which categories pass the false-reject gate, what does PAC cost, and why does pcb1 fail?

- **Date:** 2026-12-18
- **Status:** done
- **Results files:** [`results/EXP-005.json`](../../results/EXP-005.json) (gate verdicts, rates,
  power, diagnosis) · [`results/EXP-005-pcb1.json`](../../results/EXP-005-pcb1.json) (pcb1:
  orientation, position, peak location, every false reject)
- **Input:** the per-image scores of [EXP-004](EXP-004-part-region-roi.md), ROI pipeline (the
  adopted default). No model was rebuilt.
- **Code version:** gate rule `e1aeb3e`; report scripts at `4640445` (`meta.derived_by` in the results files)

## Question

Stage 1's gate says the false-reject rate must stay within α on held-out good images **for
every category**. On the pipeline adopted in EXP-004, which categories pass at α = 1 % and
5 %, with the marginal (split-conformal) threshold and with the calibration-conditional (PAC)
one? And why is pcb1 out of budget in both EXP-001 and EXP-004?

## Gate rule (fixed in code before the EXP-004 results existed)

`gutteil.gate.gate_category`, committed in `e1aeb3e` at 01:19 UTC; EXP-004's results were
written at 21:08 UTC. A category is **certified** at budget α with a method when:

1. **Feasible:** the calibration set is large enough: n ≥ 99 for split conformal at α = 1 %,
   n ≥ 230 for PAC at α = 1 % and δ = 10 % (n ≥ 45 at α = 5 %).
2. **Not contradicted:** on every seed, the number of good test parts above the threshold is
   plausible if good test and calibration scores are exchangeable. The check is an exact tail
   test, Beta-Binomial(n_good, n_cal − k + 1, k), and every seed needs p ≥ 0.01.

The rule tests whether the data contradict the guarantee. It does not estimate the
false-reject rate, so the measured rates and intervals are reported next to every verdict.

## Setup

| Item | Value |
|---|---|
| Scores | `results/EXP-004/scores.csv`, column `score_roi` (12 categories × seeds 0–2) |
| Methods | split conformal (marginal: expected FRR ≤ α); PAC with δ = 10 % (FRR ≤ α with probability ≥ 90 % over calibration sets) |
| Intervals | 95 % percentile cluster bootstrap over test images, seeds averaged |
| Commands | `uv run python scripts/gate_report.py results/EXP-004/scores.csv --results results/EXP-004.json --variant roi --out results/EXP-005.json --diagnose pcb1` · `uv run python scripts/pcb1_diagnosis.py results/EXP-004/scores.csv --results results/EXP-004.json --variant roi --out results/EXP-005-pcb1.json` |
| Compute | seconds (scores only); the pcb1 script reads the 1,104 pcb1 images once |

## Results

### Gate verdicts per category (ROI pipeline)

FRR and escape rate with 95 % intervals; ✅ certified, ❌ not certified (contradicted),
— not certifiable (too few calibration images).

| Category | n cal / good test | α = 1 %, marginal | α = 1 %, PAC | α = 5 %, marginal | α = 5 %, PAC |
|---|---|---|---|---|---|
| pcb1 | 181 / 100 | ❌ FRR **3.3 %** [1.0, 6.3], escape 37.7 % | — | ✅ FRR 9.0 % [3.7, 14.7], escape 5.0 % | ✅ FRR 7.7 % [2.7, 13.0], escape 9.0 % |
| pcb2 | 181 / 100 | ✅ 2.3 % [0.0, 5.3], 37.3 % | — | ✅ 6.0 % [2.3, 10.3], 18.7 % | ✅ 3.0 % [0.3, 6.3], 22.3 % |
| pcb3 | 181 / 101 | ✅ 1.0 % [0.0, 2.0], 46.0 % | — | ✅ 6.3 % [2.3, 10.9], 20.7 % | ✅ 3.6 % [0.7, 7.3], 29.3 % |
| pcb4 | 181 / 101 | ✅ 1.3 % [0.0, 3.6], 7.7 % | — | ✅ 6.9 % [3.0, 11.6], 2.3 % | ✅ 5.9 % [2.0, 10.9], 3.0 % |
| candle | 180 / 100 | ✅ 1.0 % [0.0, 2.7], 46.0 % | — | ✅ 5.7 % [2.0, 10.0], 12.0 % | ✅ 3.0 % [0.0, 7.0], 25.7 % |
| macaroni1 | 180 / 100 | ✅ 0.0 % [0.0, 0.0], 89.0 % | — | ✅ 0.7 % [0.0, 2.0], 53.3 % | ✅ 0.0 % [0.0, 0.0], 63.3 % |
| macaroni2 | 180 / 100 | ✅ 0.7 % [0.0, 2.0], 98.3 % | — | ✅ 5.7 % [2.0, 9.7], 85.3 % | ✅ 3.0 % [0.0, 7.0], 89.3 % |
| capsules | 109 / 60 | ✅ 2.2 % [0.0, 6.1], 61.3 % | — | ✅ 5.0 % [0.0, 11.7], 55.0 % | ✅ 4.4 % [0.0, 10.0], 57.0 % |
| cashew | 100 / 50 | ✅ 0.0 % [0.0, 0.0], 50.3 % | — | ✅ 2.0 % [0.0, 6.0], 19.0 % | ✅ 0.0 % [0.0, 0.0], 37.7 % |
| chewinggum | 100 / 50 | ✅ 0.0 % [0.0, 0.0], 5.0 % | — | ✅ 0.0 % [0.0, 0.0], 5.0 % | ✅ 0.0 % [0.0, 0.0], 5.0 % |
| fryum | 100 / 50 | ✅ 2.0 % [0.0, 5.3], 29.7 % | — | ✅ 9.3 % [3.3, 16.7], 17.0 % | ✅ 4.0 % [0.0, 9.3], 25.7 % |
| pipe_fryum | 100 / 50 | ✅ 0.7 % [0.0, 2.0], 24.3 % | — | ✅ 12.0 % [4.7, 20.7], 1.0 % | ✅ 2.7 % [0.7, 5.3], 11.3 % |

pcb1 at α = 1 %: 0, 5 and 5 of 100 good boards rejected on seeds 0, 1 and 2. The exact tail
test gives p = 0.0053 on seeds 1 and 2. The smallest p of any other category at α = 1 % is pcb2's
0.044.

### Pooled over 12 categories (962 good, 1,200 defective test images)

| Budget and method | False-reject rate | Escape rate | Categories certified |
|---|---|---|---|
| α = 1 %, marginal | 1.3 % [0.7, 1.9] | 44.4 % [42.4, 46.4] | 11 of 12 (pcb1 fails) |
| α = 1 %, PAC (δ = 10 %) | — | — | 0 of 12: needs ≥ 230 calibration images, VisA gives 100–181 |
| α = 5 %, marginal | 5.7 % [4.4, 7.1] | 24.5 % [22.7, 26.5] | 12 of 12 |
| α = 5 %, PAC (δ = 10 %) | **3.4 %** [2.3, 4.4] | 31.6 % [29.5, 33.6] | 12 of 12 |

### How much the gate can see

With 50–101 good test images per category the tail test only flags large violations. The table
shows the chance that **one seed** is flagged if a category's real false-reject rate were 2 × α
(`gutteil.gate.flag_probability`, in `results/EXP-005.json` under `power`):

| n cal / good test | α = 1 %, marginal: rejects needed, P(flag) at 2 % | α = 5 %, marginal: rejects needed, P(flag) at 10 % | α = 5 %, PAC: P(flag) at 10 % |
|---|---|---|---|
| 100 / 50 | 5 of 50, 0.3 % | 9 of 50, 5.8 % | 38 % |
| 109 / 60 | 5 of 60, 0.7 % | 10 of 60, 7.3 % | 25 % |
| 180 / 100 | 5 of 100, 5.1 % | 14 of 100, 12.4 % | 55 % |
| 181 / 100 | 5 of 100, 5.1 % | 13 of 100, 19.8 % | 55 % |

### pcb1: candidate causes

| Candidate | Evidence (seed 0 unless pooled) | Verdict |
|---|---|---|
| Lighting | Brightness median 129.0 (calibration) vs 129.2 (good test), KS p = 0.82; rank correlation with the score on good test boards 0.05 (p = 0.64) | not the cause |
| Sub-population: board orientation | Boards with the pins below score higher (median 1.19 vs 1.12–1.13, calibration and test alike). Calibration has 29 % of them, good test 38 % (Fisher p = 0.14). The 10 false rejects split 6 down / 4 up | contributes a little, not the cause |
| Position | Vertical position correlates with the score on good test boards (ρ = 0.53, p = 1.5 × 10⁻⁸), but within each orientation it does not (ρ = 0.08 and 0.14, p ≥ 0.27): orientation was the confounder. Horizontal: ρ = 0.29 and 0.32 within orientation (p = 0.02, 0.05), with no shift between calibration and test (KS p = 0.63) | not the cause |
| Capture order | Image ids span 0–997 (calibration) and 11–1000 (good test), KS p = 0.62; id vs score ρ = 0.07 | not the cause |
| **Specks beside the board** | **8 of the 10 false rejects at α = 1 % peak on the background inside the ROI.** In the images these are hairs (0920, 0694, 0306), a white fibre (0261) and a translucent smudge (0684) on the background next to the board. The other 2 are one board (0333) with white residue on its lower edge. Peak location is as common in calibration as in test (background inside the ROI: 21 % vs 20 %), but the tail of those peaks is heavier in the good test set (90th percentile 1.52 vs 1.30) | **the cause** |

The tail difference is carried by these few images; whole-distribution tests do not detect it (KS p =
0.54 for background peaks, 0.30 for peaks on the part, seed 0). On the part itself, calibration
and good test boards score alike (90th percentile 1.28 vs 1.27).

Orientation also shows a dataset bias. 98 of the 100 defective pcb1 test boards lie pins down,
against 26 % of the fit boards. Orientation alone would score an image AUROC of 0.80. PatchCore
does not lean on it: AUROC within pins-down boards is 0.963, against 0.977 overall.

## Analysis

- **At α = 1 %, pcb1 fails because of debris, not because of the part.** The threshold at
  α = 1 % with 181 calibration images is the largest calibration score. So the verdict hinges
  on whether the worst hair or fibre lands in calibration or in test. On seed 0 one calibration
  board (0872) had a large hair beside it (score 1.92): no good test board was rejected, and
  70 % of defects escaped. On seeds 1 and 2 the worst debris sat in the test set, and five good boards
  were rejected. The ROI cannot remove these specks: boards sit in different places across the
  fit images, so the region (union plus 16 px) includes the strip of background around every
  board. A station with a fixture and a clean background removes this cause physically; a
  per-image part mask would remove it in software (not tested here).
- **At α = 5 %, every category passes the rule, but that is weak evidence for a 5 % FRR.** Eight
  categories have point estimates above 5 % with the marginal threshold: pipe_fryum 12 %,
  fryum 9.3 %, pcb1 9.0 %, pcb4 6.9 %, pcb3 6.3 %, pcb2 6.0 %, candle and macaroni2 5.7 %. Their
  intervals include 5 %, and the marginal guarantee is an average over calibration sets, so a
  single calibration set may overshoot. But the gate would flag a category with a true 10 %
  FRR on one seed only 6–20 % of the time. More good test images per category would sharpen
  this; VisA has none to spare, and own captures (stage 3) are the place to get them.
- **PAC is what holds a 5 % budget per category, and it costs 7 points of escapes.** Pooled FRR
  falls from 5.7 % to 3.4 % [2.3, 4.4], below 5 % with the whole interval. Every category's
  point estimate is at or below 5 % except pcb1 (7.7 %) and pcb4 (5.9 %). The pooled escape rate
  rises from 24.5 % to 31.6 %; cashew doubles (19 % → 38 %) and pipe_fryum goes from 1 % to
  11 %.
- **At α = 1 %, PAC is not available on VisA.** It needs 230 calibration images at δ = 10 %, and
  the largest category has 181. This matches the onboarding correction in
  [PLAN](../PLAN.md): a calibration-conditional 1 % guarantee needs a few hundred good images per
  variant.

## Decision: stage-1 gate verdict

| Budget | Verdict on the adopted pipeline (ROI, split conformal) |
|---|---|
| α = 1 % | **Not met.** 11 of 12 categories pass. pcb1 fails: 3.3 % FRR [1.0, 6.3], contradicted on two seeds (p = 0.005), caused by debris beside the board. PAC cannot certify any category at 1 % with VisA's calibration sizes. |
| α = 5 % | **Met under the pre-set rule** for all 12 categories with both methods. With the marginal threshold, eight categories measure above 5 %, within intervals the gate cannot resolve. With PAC the pooled rate is 3.4 % [2.3, 4.4]. |

For a station the recommendation follows: run PAC thresholds where the calibration set
allows it (α = 5 % here), report the marginal threshold's guarantee as an average, and treat a
category flagged by the tail test as a signal for the drift monitor
([ADR-0015](../adr/0015-drift-detection.md)) rather than a model failure. For pcb1 that signal
correctly pointed at the background.

## What this does not show

- That pcb1 would pass with a cleaner background or a tighter mask: the cause is identified
  from peak locations and the images, and the fix is not tested.
- A per-category FRR at a resolution better than a few points: 50–101 good test images per
  category cannot give one.
- The multiple-testing picture: the gate makes 36 tail tests per budget (12 categories × 3
  seeds, with correlated seeds), so one flag at p ≈ 0.005 is weaker evidence alone. The pcb1
  flag stands because the cause is visible in the images, not because of the p-value.

## Links

- `src/gutteil/gate.py` · `scripts/gate_report.py` · `scripts/pcb1_diagnosis.py`
- [EXP-001](EXP-001-patchcore-visa-conformal.md) · [EXP-004](EXP-004-part-region-roi.md) ·
  [ADR-0005](../adr/0005-split-conformal-threshold.md) ·
  [FAIL-003](../failures/FAIL-003-alpha-1pct-infeasible-with-80-20.md)
