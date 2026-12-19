# Results index

Every number in the README and the experiment records comes from one of these files. Each
results file starts with a `meta` block: git commit (captured when the run started), data
fingerprint, seeds, hardware, wall time, peak memory and the exact command.

| File | Experiment | Contents |
|---|---|---|
| [`results/EXP-001.json`](../../results/EXP-001.json) | [EXP-001](../experiments/EXP-001-patchcore-visa-conformal.md) | Per category: n, image AUROC with cluster-bootstrap CI, pixel AUROC/AP and AU-PRO (mean ± sd over seeds), FRR and escape at α = 1 % and 5 % with CIs, thresholds per seed; pooled (micro) and mean-of-category (macro) rates; per-seed metrics, timings and MLflow run ids |
| [`results/EXP-001/scores.csv`](../../results/EXP-001/scores.csv) | EXP-001 | Image score of every calibration and test image for every seed (recompute thresholds and rates without the model) |
| [`results/figures/`](../../results/figures/) | EXP-001 | Most confident escape and false reject per category (seed 0, α = 1 %): part with true defect outline, map scaled so 1 = τ, overlay |
| [`results/literature.json`](../../results/literature.json) | EXP-001 | Per-category image AUROC/AP, pixel AUROC/AP, AU-PRO per seed, with the published PatchCore numbers they are compared with (written by `scripts/literature_check.py`) |
| [`results/EXP-002.json`](../../results/EXP-002.json) | [EXP-002](../experiments/EXP-002-onnx-latency-int8.md) | ONNX parity, batch-1 latency (p50/p95) for PyTorch on MPS and ONNX Runtime CPU FP32/INT8, accuracy per precision with its own threshold (1 % memory bank, three categories) |
| [`results/EXP-002-bank10.json`](../../results/EXP-002-bank10.json) | EXP-002 | The same for the 10 % memory bank of EXP-001 on pcb1 |
| [`results/EXP-003.json`](../../results/EXP-003.json) | [EXP-003](../experiments/EXP-003-aupro-resolution.md) | AU-PRO at 256 px (exact and binned) and at native resolution for three categories |
| [`results/EXP-004.json`](../../results/EXP-004.json) | [EXP-004](../experiments/EXP-004-part-region-roi.md) | Baseline and part-region ROI from the same banks: per category and pooled rates with CIs for both, paired ROI − baseline differences, the adoption checks, boundary cost, per-seed metrics, thresholds and ROI coverage |
| [`results/EXP-004/scores.csv`](../../results/EXP-004/scores.csv) | EXP-004 | Per image and seed: baseline and ROI score, argmax patch and whether it lies in the ROI, brightness, part position and size, share of the defect inside the ROI |
| [`results/EXP-005.json`](../../results/EXP-005.json) | [EXP-005](../experiments/EXP-005-gate-verdicts-pcb1.md) | Gate verdict per category, budget and method (marginal, PAC) with the per-seed tail tests; FRR and escape with CIs; the gate's power; pooled rates per method; pcb1 diagnosis (lighting, position, capture order). Written by `scripts/gate_report.py` from the EXP-004 scores |
| [`results/EXP-005-pcb1.json`](../../results/EXP-005-pcb1.json) | EXP-005 | pcb1: board orientation mix per set, scores by orientation and by peak location (part, background inside the ROI, outside), position within orientation, every false reject at α = 1 %, AUROC within orientation. Written by `scripts/pcb1_diagnosis.py` |
| [`results/EXP-006.json`](../../results/EXP-006.json) | [EXP-006](../experiments/EXP-006-int8-all-categories.md) | FP32 and INT8 (convolutions) on the 1 % bank with the part region: per category and pooled for each precision, paired INT8 − FP32 differences with CIs, and the stage-2 accuracy gate |
| [`results/EXP-006/scores.csv`](../../results/EXP-006/scores.csv) | EXP-006 | Per image and seed: FP32 and INT8 score of every calibration and test image |
| [`results/EXP-007.json`](../../results/EXP-007.json) | [EXP-007](../experiments/EXP-007-wrn101-224-ablation.md) | The EXP-001 evaluation in Batzner et al.'s PatchCore setting (WRN-101, 224 px, 1 % coreset): per category and pooled, the same contents as EXP-001 |
| [`results/EXP-007/scores.csv`](../../results/EXP-007/scores.csv) | EXP-007 | Image score of every calibration and test image for every seed |
| [`results/EXP-007-vs-EXP-001.json`](../../results/EXP-007-vs-EXP-001.json) | EXP-007 | Paired image-AUROC difference EXP-007 − EXP-001 per category and mean, with identical bootstrap resamples (written by `scripts/paired_runs.py`) |
| [`results/calibration-size.json`](../../results/calibration-size.json) | EXP-001 | Exact quantiles of the realised false-reject rate against calibration size, and EXP-001's realised rates (written by `scripts/pac_analysis.py --curve-out`) |
| [`results/EXP-008.json`](../../results/EXP-008.json) | [EXP-008](../experiments/EXP-008-cpp-runner-parity-latency.md) | C++ runner against the Python reference on three categories, FP32 and INT8: score and verdict agreement on PNG copies and on the original JPEGs (with flipped part ids), input-tensor checks, bench rounds (model and end-to-end p50/p95, start-up, peak memory, cold single-image time, load average), package thresholds and ROI pipeline, memory-bank check against EXP-002, MLflow run ids |
| [`results/EXP-009.json`](../../results/EXP-009.json) | [EXP-009](../experiments/EXP-009-distilled-student-mps.md) | Distilled student: training summaries (loss per epoch, checkpoint SHA-256), per category and pooled rates with CIs for student kNN with and without the part region, the student–teacher gap and teacher kNN, the PatchCore baselines rebuilt for seeds 0 and 1, paired differences, both stage-1 gate verdicts |
| [`results/EXP-009/scores.csv`](../../results/EXP-009/scores.csv) | EXP-009 | Per image, seed and score variant: calibration and test scores |
| [`results/EXP-009-latency.json`](../../results/EXP-009-latency.json) | EXP-009 | Student graph against PatchCore graph (pcb1, seed 0, 1 % and 10 % banks, part region in both): ONNX parity, batch-1 latency FP32 and INT8, accuracy per precision; the DINOv2 teacher alone |

## Figures

Every chart is rendered by `make figures` from the files above and nothing else; CI re-renders
them and fails if a committed chart is stale (`uv run gutteil figures --check`).

| Figure | Placed in | Claim | Source |
|---|---|---|---|
| [`assets/results-gate.svg`](../../assets/results-gate.svg) | README | On the adopted pipeline, 11 of 12 categories pass the false-reject gate at α = 1 % and all 12 at 5 %; pcb1 fails on debris beside the board | `results/EXP-005.json`, `results/EXP-005-pcb1.json` |
| [`assets/results-exp001.svg`](../../assets/results-exp001.svg) | EXP-001 | Whole-image baseline: pooled, the false-reject budget holds; the price is escapes (pcb1 breaks it) | `results/EXP-001.json`, `results/EXP-001-exchangeability.json` |
| [`assets/results-exp001-vs-published.svg`](../../assets/results-exp001-vs-published.svg) | README | This PatchCore matches the VisA paper on image AUROC; the AU-PRO gap to Batzner et al. is not explained | `results/literature.json` |
| [`assets/calibration-size.svg`](../../assets/calibration-size.svg) | README | A 1 % guarantee needs 99 good images; with 30 the best is 3.2 % | `results/calibration-size.json` |
| [`assets/results-exp002-latency.svg`](../../assets/results-exp002-latency.svg) | README | INT8 runs 7–19 % faster than FP32 on the CPU with no AUROC loss | `results/EXP-002.json`, `results/EXP-002-bank10.json` |
| [`assets/results-exp001-tradeoff.svg`](../../assets/results-exp001-tradeoff.svg) | EXP-001 | Tightening α from 5 % to 1 % raises escapes in the median category from 24 % to 46 % | `results/EXP-001-tradeoff.json` |
| [`assets/failure-cases.png`](../../assets/failure-cases.png) | EXP-001 (linked from README) | What missed defects and rejected good parts look like (VisA images, CC BY 4.0) | `results/EXP-001/cases/` |
| [`assets/results-exp009-student.svg`](../../assets/results-exp009-student.svg) | EXP-009 | With the part region on both sides, the distilled student lets 82 % of defects through at α = 1 % against 43 % for PatchCore (paired +38.9 points [+36.7, +41.1]) | `results/EXP-009.json`, `results/EXP-009-latency.json` |

Analyses that read these files (no model, no data needed):

```bash
uv run python scripts/results_tables.py results/EXP-001.json         # README / EXP tables
uv run python scripts/literature_check.py results/EXP-001.json results/EXP-001/scores.csv --out results/literature.json
uv run python scripts/exchangeability.py results/EXP-001/scores.csv  # calibration vs test good
uv run python scripts/pac_analysis.py results/EXP-001/scores.csv --results results/EXP-001.json \
    --curve-out results/calibration-size.json                        # marginal vs PAC, calibration size
uv run python scripts/results_tables.py results/EXP-002.json
uv run python scripts/exchangeability.py results/EXP-001/scores.csv --results results/EXP-001.json \
    --out results/EXP-001-exchangeability.json
uv run python scripts/tradeoff.py results/EXP-001.json results/EXP-001/scores.csv \
    --out results/EXP-001-tradeoff.json
uv run gutteil cases      # rebuilds results/EXP-001/cases/ (needs the data and the GPU or CPU)
uv run python scripts/distill_tables.py results/EXP-009.json results/EXP-009-latency.json  # EXP-009 tables
make figures              # all charts
```
