# Model card: PatchCore baseline with a split-conformal threshold

## Model details

| Item | Value |
|---|---|
| Name | `gutteil-patchcore-wrn50` (baseline of stage 0) |
| Type | Unsupervised anomaly detection (one-class), memory-bank nearest neighbour; PatchCore (Roth et al., CVPR 2022), implemented in this repository ([ADR-0004](adr/0004-own-patchcore-implementation.md)) |
| Backbone | torchvision WideResNet-50-2, `IMAGENET1K_V1`, frozen, cut after `layer3` |
| Features | layer2 + layer3, 3 × 3 average aggregation, layer3 upsampled and reduced to 512 channels; 1,024-dimensional embedding per stride-8 patch (32 × 32 patches at 256 × 256 input) |
| Memory bank | k-center greedy coreset, 10 % of fit-set patches, selected on a 128-dimension random projection |
| Part region | default since [EXP-004](experiments/EXP-004-part-region-roi.md): a 32 × 32 patch mask estimated from the fit images (background colour from the image border, Otsu foreground, union over images, 16 px dilation); patch scores outside it are zero. A constant inside the exported graph ([ADR-0021](adr/0021-part-region-roi-in-the-graph.md)) |
| Score | image: largest nearest-neighbour patch distance inside the part region; map: bilinear upsampling to 256 × 256 + Gaussian blur σ = 4 |
| Decision | reject when score > τ; τ from split-conformal calibration on held-out good images for a budget α ([ADR-0005](adr/0005-split-conformal-threshold.md)) |
| Trained on | nothing is trained; the memory bank is built from good images of one product variant |
| Code version | see `meta.git_sha` in [`results/EXP-004.json`](../results/EXP-004.json) (adopted pipeline) and [`results/EXP-001.json`](../results/EXP-001.json) (whole-image baseline) |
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

From [EXP-004](experiments/EXP-004-part-region-roi.md) (adopted pipeline, part region) and
[EXP-001](experiments/EXP-001-patchcore-visa-conformal.md) (whole-image baseline, same banks),
all 12 VisA categories, seeds 0–2, 95 % cluster-bootstrap intervals over test images:

| Metric | Part region (adopted) | Whole image (baseline) |
|---|---|---|
| False-reject rate at α = 1 %, pooled (962 good test images) | 1.3 % [0.7, 1.9] | 1.2 % [0.7, 1.7] |
| Escape rate at α = 1 %, pooled (1,200 defective test images) | 44.4 % [42.4, 46.4] | 46.1 % [44.1, 48.1] |
| False-reject rate at α = 5 %, pooled | 5.7 % [4.4, 7.1] | 5.1 % [3.8, 6.5] |
| Escape rate at α = 5 %, pooled | 24.5 % [22.7, 26.5] | 26.7 % [24.6, 28.7] |
| Image AUROC, mean of categories | 0.923 [0.913, 0.933] | 0.920 [0.910, 0.931] |
| Pixel AUROC / pixel AP / AU-PRO (30 % FPR), mean of categories | 0.982 / 0.401 / 0.914 | 0.984 / 0.399 / 0.894 |

Per-category gate ([EXP-005](experiments/EXP-005-gate-verdicts-pcb1.md)): at α = 1 %, 11 of 12
categories pass; pcb1 fails (3.3 % [1.0, 6.3]) because hairs, fibres and a smudge on the
background beside the board are scored. At α = 5 % all 12 pass; a calibration-conditional (PAC)
threshold keeps the pooled false-reject rate at 3.4 % [2.3, 4.4] for 31.6 % escapes.

Best and worst categories by image AUROC (part region): pipe_fryum and chewinggum 0.997, pcb4
0.995; worst macaroni2 0.642, capsules 0.750, macaroni1 0.931. Escape rate at α = 1 % ranges from 5 %
(chewinggum) to 98 % (macaroni2).

Compute: 101 minutes for 12 categories × 3 seeds on an Apple M5 laptop (MPS), peak resident
memory 4.7 GB (EXP-001); EXP-004 scores both variants from the same banks in 2.0 h. The memory bank holds 35,840–74,138 patches (10 % coreset), about 150–300 MB in
float32.

## Limitations and risks

- **Free-floating parts.** On macaroni2 and capsules the model barely separates good from
  defective images (AUROC 0.64 and 0.75); at α = 1 % it lets most defects through.
- **Small defects.** Images are downscaled about 5× to 256 × 256; defects of a few pixels at that
  size are missed (see the chewinggum and capsules escape figures in `results/figures/`).
- **The guarantee needs exchangeability.** pcb1 shows that a few good parts with debris beside
  them break it while the median looks unchanged; monitor the exceedance rate, not the median.
- **The part region is estimated, not known.** It is the union of where parts sat in the fit
  images plus 16 px, so debris close to the part is still scored, and a part placed outside it
  is judged only on the portion inside. A station with a fixture should use the fixture's
  region.
- **Threshold variance at low budgets.** At α = 1 % the threshold is the largest calibration score;
  one unusual good image moves the escape rate by tens of points between calibration draws.
- **Latency and size.** A 10 % memory bank is 74,000 × 1,024 floats; nearest-neighbour search
  dominates CPU latency: 202 ms per part on a laptop CPU with the 10 % bank, 34 ms with a 1 % bank
  ([EXP-002](experiments/EXP-002-onnx-latency-int8.md)).
- **Licence of the weights.** ImageNet-trained WRN-50 weights; non-commercial terms.

## Distilled student (evaluated in EXP-009, not adopted)

A second model was built and measured as a candidate replacement for the WideResNet-50
embedder ([ADR-0014](adr/0014-dinov2-distillation-ddp.md),
[ADR-0016](adr/0016-student-architecture.md), [ADR-0017](adr/0017-student-anomaly-score.md)).
**It failed the stage-1 gate on escapes and is not used**; the deployed model stays the
PatchCore baseline above.

| Item | Value |
|---|---|
| Name | `gutteil-student-dinov2s` (one student per seed; weights in `data/students/`, not committed) |
| Teacher | DINOv2 ViT-S/14 (`facebook/dinov2-small`, Apache-2.0, pinned revision and SHA-256), frozen, 448 × 448 input, final-layer patch tokens (32 × 32 × 384) |
| Student | normalisation-free CNN, 3,385,763 parameters, 256 × 256 input, 32 × 32 × 384 output; random initialisation, no ImageNet weights |
| Training data | the fit images of all 12 VisA categories for one seed (6,542 images, 344 more held out to monitor the loss); calibration and test images never seen |
| Training | mean squared error to the per-channel standardised teacher features; AdamW 3e-3, cosine schedule, 40 epochs, batch 32; one Apple MPS device, 26–27 min per seed |
| Score | PatchCore's head on student features: 10 % coreset bank, largest nearest-neighbour patch distance inside the part region; split-conformal τ |

Results ([EXP-009](experiments/EXP-009-distilled-student-mps.md), seeds 0 and 1, 12 categories,
part region on, 95 % cluster-bootstrap intervals over test images; source
[`results/EXP-009.json`](../results/EXP-009.json)):

| Metric | Student | PatchCore, same images and seeds |
|---|---|---|
| False-reject rate at α = 1 %, pooled (962 good) | 1.1 % [0.6, 1.6] | 1.2 % [0.7, 1.9] |
| Escape rate at α = 1 %, pooled (1,200 defective) | **81.6 % [79.9, 83.4]** | 42.7 % [40.7, 44.8] |
| Escape rate at α = 5 %, pooled | 61.5 % [59.2, 63.8] | 24.6 % [22.8, 26.6] |
| Image AUROC, mean of categories | 0.786 [0.769, 0.803] | 0.923 [0.912, 0.933] |
| AU-PRO (30 % FPR), mean of categories | 0.644 | 0.914 |
| Latency per part, pcb1, ONNX Runtime FP32 on the laptop CPU, 10 % / 1 % bank | 88 / 12 ms | 196 / 46 ms |

The false-reject guarantee holds, as it does for any score; the student lets twice as many
defects through. It is 2–4× faster per part and carries no ImageNet-trained weights.
Kept for the record: kNN on the DINOv2 teacher's own features (seed 0, no part region)
reached a mean image AUROC of 0.951, so the teacher is not what limits the student.

**Do not use** the student for decisions. Its DDP training path is tested and kept for a
redesigned run ([EXP-010](experiments/EXP-010-distilled-student-ddp-kaggle.md), planned, not
run).

## How to reproduce

```bash
make setup data
make eval          # results/EXP-001.json, results/EXP-001/scores.csv, results/figures/
make roi           # results/EXP-004.json, results/EXP-004/scores.csv (adopted pipeline)
make gate          # results/EXP-005.json, results/EXP-005-pcb1.json
make distill       # EXP-009: teacher, cache, two students, latency, evaluation (MPS, ~2.7 h)
```
