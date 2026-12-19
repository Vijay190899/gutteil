# Compute

## Where each job runs

| Job | Where | Hardware | Status |
|---|---|---|---|
| Development, tests, EXP-001, EXP-002 | Laptop | Apple M5 (10 cores), 16 GB unified memory, macOS; PyTorch MPS for the backbone, coreset and kNN; ONNX Runtime CPU for EXP-002 | in use |
| CI | GitHub Actions | `ubuntu-latest`, CPU-only PyTorch wheels | in use |
| Distillation, EXP-009 | Laptop | Apple M5, one MPS device, single process; ONNX Runtime CPU for latency | done |
| Distillation, EXP-010 | Kaggle | 2 × NVIDIA T4, PyTorch DDP (NCCL), runner in `kaggle/` | planned, not run |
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
| 2026-12-17 | EXP-001, 12 categories × 3 seeds | laptop (MPS) | 101 min, peak 4.7 GB | €0 |
| 2026-12-18 | EXP-002, ONNX/INT8 on 3 categories + 10 % bank on pcb1 | laptop (CPU, MPS) | 4 min + 7 min | €0 |
| 2026-12-18 | EXP-003, AU-PRO at native resolution, 3 categories, seed 0 | laptop (MPS) | 8 min, peak 4.7 GB | €0 |
| 2026-12-18 | EXP-004, baseline and part-region ROI, 12 categories × 3 seeds | laptop (MPS), shared with two other jobs | 2.0 h of compute (19.9 h elapsed: the laptop slept), peak 5.6 GB ([FAIL-013](failures/FAIL-013-embedding-store-held-twice.md)) | €0 |
| 2026-12-18 | EXP-005, gate verdicts and pcb1 diagnosis from stored scores | laptop (CPU) | under 1 min | €0 |
| 2026-12-19 | EXP-007, PatchCore with WRN-101 at 224 px and a 1 % coreset, 12 categories × 3 seeds | laptop (MPS) | 18 min, peak 4.3 GB | €0 |
| 2026-12-19 | EXP-006, FP32 and INT8 graphs for 12 categories × 3 seeds (export, quantisation, scoring) | laptop (MPS for banks, CPU for ONNX Runtime) | 37 min, peak 5.2 GB (3 % over the 5 GB budget) | €0 |
| 2026-12-18 | EXP-009, DINOv2 teacher feature cache (8,659 images, 8.1 GB on disk) | laptop (MPS) | 11 min, peak 0.8 GB | €0 |
| 2026-12-18 | EXP-009, learning-rate pilot (3 × 400 steps) | laptop (MPS), shared | 8 min | €0 |
| 2026-12-18 | EXP-009, two students × 40 epochs | laptop (MPS) | 27 + 26 min, peak 1.9 GB | €0 |
| 2026-12-18 | EXP-009, latency of student and PatchCore graphs (pcb1) | laptop (CPU, MPS) | 13 min, peak 4.8 GB | €0 |
| 2026-12-19 | EXP-009, evaluation of 12 categories × 2 seeds, four scores | laptop (MPS) | 95 min, peak 4.2 GB | €0 |

Total spent: €0.
