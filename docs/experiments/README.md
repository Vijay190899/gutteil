# Experiments

Every experiment has a record here, a committed results file in `results/`, and MLflow runs
(local SQLite store, not committed). Template: [TEMPLATE.md](TEMPLATE.md).

| ID | Question | Status | Record | Results |
|---|---|---|---|---|
| EXP-001 | Does PatchCore with a split-conformal threshold hold FRR ≤ α on VisA, and what escape rate does that buy? | done | [EXP-001](EXP-001-patchcore-visa-conformal.md) | [`results/EXP-001.json`](../../results/EXP-001.json) |
| EXP-002 | What do ONNX export and INT8 PTQ cost in latency and accuracy on this laptop? | done | [EXP-002](EXP-002-onnx-latency-int8.md) | [`results/EXP-002.json`](../../results/EXP-002.json), [`results/EXP-002-bank10.json`](../../results/EXP-002-bank10.json) |
