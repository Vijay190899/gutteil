# Model card: PatchCore baseline with a split-conformal threshold

## Model details

| Item | Value |
|---|---|
| Name | `gutteil-patchcore-wrn50` (baseline of stage 0) |
| Type | Unsupervised anomaly detection (one-class), memory-bank nearest neighbour; PatchCore (Roth et al., CVPR 2022), implemented in this repository ([ADR-0004](adr/0004-own-patchcore-implementation.md)) |
| Backbone | torchvision WideResNet-50-2, `IMAGENET1K_V1`, frozen, cut after `layer3` |
| Features | layer2 + layer3, 3 × 3 average aggregation, layer3 upsampled and reduced to 512 channels; 1,024-dimensional embedding per stride-8 patch (32 × 32 patches at 256 × 256 input) |
| Memory bank | k-center greedy coreset, 10 % of fit-set patches, selected on a 128-dimension random projection |
| Score | image: largest nearest-neighbour patch distance; map: bilinear upsampling to 256 × 256 + Gaussian blur σ = 4 |
| Decision | reject when score > τ; τ from split-conformal calibration on held-out good images for a budget α ([ADR-0005](adr/0005-split-conformal-threshold.md)) |
| Trained on | nothing is trained; the memory bank is built from good images of one product variant |
| Code version | see `meta.git_sha` in [`results/EXP-001.json`](../results/EXP-001.json) |
| Licence | code MIT; backbone weights carry ImageNet's non-commercial terms ([NOTICE](../NOTICE)) |

## Intended use

- One model and one threshold per product variant, judging one image per part at a fixed
  camera station, with a false-reject budget α set by the plant (1–5 %).
- Research and portfolio use on public data. Not validated on production parts.

## Out of scope

- Logical anomalies (wrong count or arrangement) and defects that do not change local
  appearance.
- Lighting, camera or material changes after calibration: the guarantee needs good parts to
  look like the calibration images; a drift monitor is required ([ADR-0015](adr/0015-drift-detection.md)).
- Safety-critical go/no-go decisions without human review of flagged parts.
- Commercial deployment with the ImageNet backbone weights.

## Data

VisA, official 1-class split, per category: fit set (memory bank) and calibration set (τ) drawn
from train-good images with seeds 0, 1, 2; official test split for evaluation
([DATA_CARD](DATA_CARD.md), [EVAL_PROTOCOL](EVAL_PROTOCOL.md)).

## Results

From [EXP-001](experiments/EXP-001-patchcore-visa-conformal.md), all 12 VisA categories, seeds
0–2, 95 % cluster-bootstrap intervals over test images:

| Metric | Value |
|---|---|
| False-reject rate at α = 1 %, pooled (962 good test images) | 1.2 % [0.7, 1.7] |
| Escape rate at α = 1 %, pooled (1,200 defective test images) | 46.1 % [44.1, 48.1] |
| False-reject rate at α = 5 %, pooled | 5.1 % [3.8, 6.5] |
| Escape rate at α = 5 %, pooled | 26.7 % [24.6, 28.7] |
| Image AUROC, mean of categories | 0.920 [0.910, 0.931] |
| Pixel AUROC / pixel AP / AU-PRO (30 % FPR), mean of categories | 0.984 / 0.399 / 0.894 |

Best and worst categories by image AUROC: pipe_fryum 0.997, chewinggum 0.996, pcb4 0.995; worst
macaroni2 0.642, capsules 0.750, macaroni1 0.903. Escape rate at α = 1 % ranges from 5 %
(chewinggum) to 98 % (macaroni2). pcb1 exceeds its false-reject budget (4 % at α = 1 %, 10 % at
α = 5 %) because its good test images score higher in the tail than its calibration images.

Compute: 101 minutes for 12 categories × 3 seeds on an Apple M5 laptop (MPS), peak resident
memory 4.7 GB. The memory bank holds 35,840–74,138 patches (10 % coreset), about 150–300 MB in
float32.

## Limitations and risks

- **Free-floating parts.** On macaroni2 and capsules the model barely separates good from
  defective images (AUROC 0.64 and 0.75); at α = 1 % it lets most defects through.
- **Small defects.** Images are downscaled about 5× to 256 × 256; defects of a few pixels at that
  size are missed (see the chewinggum and capsules escape figures in `results/figures/`).
- **The guarantee needs exchangeability.** pcb1 shows that a shift in the upper tail of good-part
  scores breaks it while the median looks unchanged; monitor the exceedance rate, not the median.
- **Threshold variance at low budgets.** At α = 1 % the threshold is the largest calibration score;
  one unusual good image moves the escape rate by tens of points between calibration draws.
- **Latency and size.** A 10 % memory bank is 74,000 × 1,024 floats; nearest-neighbour search
  dominates CPU latency: 202 ms per part on a laptop CPU with the 10 % bank, 34 ms with a 1 % bank
  ([EXP-002](experiments/EXP-002-onnx-latency-int8.md)).
- **Licence of the weights.** ImageNet-trained WRN-50 weights; non-commercial terms.

## How to reproduce

```bash
make setup data
make eval          # results/EXP-001.json, results/EXP-001/scores.csv, results/figures/
```
