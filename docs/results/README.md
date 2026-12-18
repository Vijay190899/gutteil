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
| [`results/calibration-size.json`](../../results/calibration-size.json) | EXP-001 | Exact quantiles of the realised false-reject rate against calibration size, and EXP-001's realised rates (written by `scripts/pac_analysis.py --curve-out`) |

Analyses that read these files (no model, no data needed):

```bash
uv run python scripts/results_tables.py results/EXP-001.json         # README / EXP tables
uv run python scripts/literature_check.py results/EXP-001.json results/EXP-001/scores.csv --out results/literature.json
uv run python scripts/exchangeability.py results/EXP-001/scores.csv  # calibration vs test good
uv run python scripts/pac_analysis.py results/EXP-001/scores.csv --results results/EXP-001.json \
    --curve-out results/calibration-size.json                        # marginal vs PAC, calibration size
uv run python scripts/results_tables.py results/EXP-002.json
```
