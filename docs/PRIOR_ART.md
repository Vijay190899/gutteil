# Prior art

Work this project builds on or positions itself against. Numbers quoted elsewhere in the
repository come only from the sources marked "numbers quoted", with the exact table named.

## Anomaly detection models

| Work | What it contributes here |
|---|---|
| Roth, Pemula, Zepeda, Schölkopf, Brox, Gehler, "Towards Total Recall in Industrial Anomaly Detection" (PatchCore), CVPR 2022, [arXiv:2106.08265](https://arxiv.org/abs/2106.08265); code: [amazon-science/patchcore-inspection](https://github.com/amazon-science/patchcore-inspection) | The baseline: locally aggregated mid-level features, greedy coreset memory bank, nearest-neighbour scoring. Implemented from the paper ([ADR-0004](adr/0004-own-patchcore-implementation.md)). |
| Defard, Setkov, Loesch, Audigier, "PaDiM", ICPR workshops 2021, [arXiv:2011.08785](https://arxiv.org/abs/2011.08785) | Gaussian patch model; the VisA paper's main 1-class baseline. |
| Cohen, Hoshen, "Sub-Image Anomaly Detection with Deep Pyramid Correspondences" (SPADE), [arXiv:2005.02357](https://arxiv.org/abs/2005.02357) | kNN on pretrained features, the idea PatchCore makes efficient. |
| Batzner, Heckler, König, "EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies", WACV 2024, [arXiv:2303.14535](https://arxiv.org/abs/2303.14535) | Student–teacher anomaly detection at millisecond latency; template for the stage-1 student. **Numbers quoted:** PatchCore on VisA in Tables 10 and 12. Also argues against PatchCore's default centre crop. |
| Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision", [arXiv:2304.07193](https://arxiv.org/abs/2304.07193) | Apache-2.0 teacher for distillation ([ADR-0014](adr/0014-dinov2-distillation-ddp.md)). |
| Akcay et al., "Anomalib: A Deep Learning Library for Anomaly Detection", [arXiv:2202.08341](https://arxiv.org/abs/2202.08341) | The framework this project chose not to depend on; a useful cross-check. |

## Datasets and metrics

| Work | What it contributes here |
|---|---|
| Zou, Jeong, Pemula, Zhang, Dabeer, "SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation", ECCV 2022, [arXiv:2207.14315](https://arxiv.org/abs/2207.14315) | The VisA dataset and its 1-class split. **Numbers quoted:** PatchCore (WRN-50, supervised ImageNet pre-training) on VisA, Table 6 of arXiv v1. |
| Bergmann, Fauser, Sattlegger, Steger, "MVTec AD", CVPR 2019; Bergmann, Batzner, Fauser, Sattlegger, Steger, IJCV 129(4), 2021 | The AU-PRO metric (per-region overlap up to 30 % FPR) implemented in `gutteil.metrics`. |
| MVTec AD 2 and MVTec LOCO AD ([mvtec.com](https://www.mvtec.com/company/research/datasets)) | Lighting variation and logical anomalies for later stages (CC BY-NC-SA 4.0). |

## Calibration and guarantees

| Work | What it contributes here |
|---|---|
| Vovk, Gammerman, Shafer, *Algorithmic Learning in a Random World*, Springer 2005 | Conformal prediction and its finite-sample validity under exchangeability. |
| Angelopoulos, Bates, "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification", [arXiv:2107.07511](https://arxiv.org/abs/2107.07511) | The split-conformal quantile `⌈(n + 1)(1 − α)⌉ / n` and its coverage bounds, as used in [ADR-0005](adr/0005-split-conformal-threshold.md). |
| Vovk, "Conditional validity of inductive conformal predictors", ACML 2012 | Training-conditional (PAC-style) guarantees; basis of `pac_threshold`. |
| Bates, Candès, Lei, Romano, Sesia, "Testing for outliers with conformal p-values", Annals of Statistics 2023, [arXiv:2104.08279](https://arxiv.org/abs/2104.08279) | Conformal outlier detection with type-I error control, the statistical framing of "reject a good part with probability ≤ α". |

## Edge deployment and factory integration

| Work | What it contributes here |
|---|---|
| [ONNX Runtime quantisation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) | Static QDQ INT8 with calibration data ([ADR-0010](adr/0010-int8-ptq-before-qat.md)). |
| OPC UA (IEC 62541) and MQTT 5.0 (OASIS) | Output protocols to PLC and MES ([ADR-0012](adr/0012-opc-ua-and-mqtt.md)). |
| IATF 16949 | Automotive quality-management standard behind the per-part traceability requirement. |

## Gap this project addresses

Published anomaly-detection work reports threshold-free metrics. Commercial inspection systems
set thresholds by hand on validation data. Conformal outlier detection gives guarantees but is
rarely shown end to end on industrial images, quantised for edge hardware, and tied to a
recalibration loop for drift. Gutteil puts these together and measures where the guarantee
holds and where it breaks.
