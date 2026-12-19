# Experiments

Every experiment has a record here, a committed results file in `results/`, and MLflow runs
(local SQLite store, not committed). Template: [TEMPLATE.md](TEMPLATE.md).

| ID | Question | Status | Record | Results |
|---|---|---|---|---|
| EXP-001 | Does PatchCore with a split-conformal threshold hold FRR ≤ α on VisA, and what escape rate does that buy? | done | [EXP-001](EXP-001-patchcore-visa-conformal.md) | [`results/EXP-001.json`](../../results/EXP-001.json) |
| EXP-002 | What do ONNX export and INT8 PTQ cost in latency and accuracy on this laptop? | done | [EXP-002](EXP-002-onnx-latency-int8.md) | [`results/EXP-002.json`](../../results/EXP-002.json), [`results/EXP-002-bank10.json`](../../results/EXP-002-bank10.json) |
| EXP-003 | Does evaluating at native resolution explain our AU-PRO against the published number? | done | [EXP-003](EXP-003-aupro-resolution.md) | [`results/EXP-003.json`](../../results/EXP-003.json) |
| EXP-004 | Does restricting the image score to the part region cut false rejects and escapes? | done: adopted (escape −1.8 points at α = 1 %) | [EXP-004](EXP-004-part-region-roi.md) | [`results/EXP-004.json`](../../results/EXP-004.json) |
| EXP-005 | Which categories pass the false-reject gate, what does PAC cost, and why does pcb1 fail? | done: α = 5 % met in 12 of 12; α = 1 % not met (pcb1: debris beside the board) | [EXP-005](EXP-005-gate-verdicts-pcb1.md) | [`results/EXP-005.json`](../../results/EXP-005.json), [`results/EXP-005-pcb1.json`](../../results/EXP-005-pcb1.json) |
| EXP-006 | Does INT8 keep the decision on every category (12 categories × 3 seeds, ROI pipeline, paired against FP32)? | done: stage-2 accuracy gate passes (AUROC +0.10 points; FRR and escape within 0.3 points); heat maps coarser | [EXP-006](EXP-006-int8-all-categories.md) | [`results/EXP-006.json`](../../results/EXP-006.json) |
| EXP-007 | Does Batzner et al.'s PatchCore setting (WRN-101, 224 px, 1 % coreset) reproduce their image AUROC and AU-PRO with our implementation? | done: image AUROC unchanged (−0.2 points, paired), AU-PRO −4.2 points; the gap to the published numbers is partly explained | [EXP-007](EXP-007-wrn101-224-ablation.md) | [`results/EXP-007.json`](../../results/EXP-007.json), [`results/EXP-007-vs-EXP-001.json`](../../results/EXP-007-vs-EXP-001.json) |
| EXP-009 | Can a DINOv2-distilled 3.4 M-parameter CNN replace WideResNet-50 inside PatchCore without losing decision quality, and how much faster is it? (single-device MPS run) | done: gate not met (escape at α = 1 % 81.6 % vs 42.7 %; 2–4× faster) | [EXP-009](EXP-009-distilled-student-mps.md) | [`results/EXP-009.json`](../../results/EXP-009.json), [`results/EXP-009-latency.json`](../../results/EXP-009-latency.json) |
| EXP-010 | The same student trained with DDP on Kaggle's 2 × T4, three seeds, longer | planned, not run | [EXP-010](EXP-010-distilled-student-ddp-kaggle.md) | — |
| EXP-008 | Does the C++ runner reproduce the Python reference on VisA, and what does it cost or save in latency, start-up and memory? | done | [EXP-008](EXP-008-cpp-runner-parity-latency.md) | [`results/EXP-008.json`](../../results/EXP-008.json) |
