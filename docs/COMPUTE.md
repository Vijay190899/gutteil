# Compute

## Where each job runs

| Job | Where | Hardware | Status |
|---|---|---|---|
| Development, tests, EXP-001, EXP-002 | Laptop | Apple M5 (10 cores), 16 GB unified memory, macOS; PyTorch MPS for the backbone, coreset and kNN; ONNX Runtime CPU for EXP-002 | in use |
| CI | GitHub Actions | `ubuntu-latest`, CPU-only PyTorch wheels | in use |
| Distillation (stage 1) | Kaggle | 2 × NVIDIA T4, PyTorch DDP | planned |
| TensorRT INT8 (stage 2) | Desktop | NVIDIA RTX 2070 (8 GB) | planned, not yet run |
| OpenVINO INT8 (stage 2) | Laptop / Intel CPU | — | planned, not yet run |
| Edge device (stage 2, optional) | Raspberry Pi 5 or Jetson Orin Nano Super | — | planned, not yet run |
| Fleet (stage 4) | k3s on Hetzner | 2–3 small nodes | planned |

## Constraints on the laptop

The laptop is shared with another heavy job. Runs keep peak memory under about 6 GB: float16
embeddings on the CPU, one category at a time, fit patches projected in chunks, kNN distances
in 1,024-row chunks. Peak resident memory is recorded in every results file
(`meta.peak_rss_mb`). Timings on a shared machine are noisy; EXP-002 says so next to its
latency table.

## Cost log

| Date | Job | Hardware | Wall time | Cost |
|---|---|---|---|---|
| 2026-12-17 | VisA download (1.93 GB) and contracts | laptop | ~25 min download, 8 s checks | €0 |
| 2026-12-17 | EXP-001, 12 categories × 3 seeds | laptop (MPS) | see `results/EXP-001.json` `meta.wall_time_s` | €0 |
| 2026-12-17 | EXP-002, ONNX/INT8 on 3 categories | laptop (CPU, MPS) | see `results/EXP-002.json` `meta.wall_time_s` | €0 |

Total spent: €0.
