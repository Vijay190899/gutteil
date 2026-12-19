# ADR-0016: Student network: a normalisation-free CNN trained from scratch on the teacher's grid

- **Status:** Accepted (implemented in `gutteil.distill`); measured in [EXP-009](../experiments/EXP-009-distilled-student-mps.md): the student fails the stage-1 gate and is not deployed
- **Date:** 2026-12-18

## Context

[ADR-0014](0014-dinov2-distillation-ddp.md) decides to distil a frozen DINOv2 teacher into a
small CNN. The student has to:

- run in a few milliseconds per part on a CPU and survive INT8 post-training quantisation
  ([ADR-0010](0010-int8-ptq-before-qat.md));
- carry no ImageNet-trained weights, which is half the reason for distilling at all;
- train on the laptop (Apple MPS, a few GB) and, unchanged, under DDP on two GPUs, with a
  training step that a CPU test can prove equal to the single-process step;
- produce features on the same 32 × 32 grid as PatchCore at 256 × 256, so that the scorer, the
  maps, the AU-PRO evaluation and the ONNX graph stay exactly as they are.

## Decision

- **Teacher target.** DINOv2 ViT-S/14 (`facebook/dinov2-small`, Apache-2.0, pinned revision and
  SHA-256) at **448 × 448** input: its final-layer patch tokens form a **32 × 32 × 384** map.
  Each channel is standardised with the mean and standard deviation over the student's training
  images (stored in the checkpoint).
- **Student.** 256 × 256 input, **3.39 M parameters**, output 32 × 32 × 384 (stride 8):
  two stride-2 stages of 3 × 3 convolutions, a stride-8 stage and a stride-16 stage with
  residual blocks, the stride-16 map upsampled and concatenated with the stride-8 map, and two
  1 × 1 convolutions. Only Conv, ReLU, Add, Mul and Resize: nothing that INT8 PTQ handles badly.
- **No normalisation layers.** Each residual block is `x + g · conv(relu(conv(x)))` with a scalar
  gate `g` initialised to zero (SkipInit, De and Smith, NeurIPS 2020), so the network starts
  shallow and trains stably without batch norm.
- **Random initialisation**, trained from scratch on good images only.
- **One student per seed, shared by all 12 categories**, trained on the union of that seed's fit
  images. Calibration and test images are never read during training.
- **Training.** Mean squared error to the standardised teacher features; AdamW, linear warm-up
  and cosine decay, gradient clipping; no augmentation, because the teacher features are cached
  once per image (a flipped image would need a new teacher pass).

## Alternatives considered

- **ResNet-18 trunk with batch norm.** The obvious choice and INT8-friendly once BN is folded.
  Rejected because a BN training step depends on how the batch is split: a 2-process DDP step
  then equals a full-batch step only with synchronised BN, which PyTorch does not support on the
  CPU, so the parity proof would have to test a different model from the one trained.
  ImageNet-pretrained ResNet weights would also bring back the licence problem.
- **MobileNetV3.** Fewer FLOPs, but depthwise convolutions, hard-swish and squeeze-excitation
  blocks are where post-training INT8 tends to lose accuracy, and ONNX Runtime's CPU INT8
  kernels gain little on depthwise layers. Rejected for a first student; a candidate for the
  size ablation in ADR-0014.
- **EfficientAD's patch description network.** Small and norm-free, but its 33-pixel receptive
  field cannot reproduce DINOv2 tokens, which mix information from the whole image, and its
  stride-4 output does not match the teacher's grid.
- **One student per category.** Twelve trainings instead of one, each on 350–720 images.
  Rejected for the laptop budget; the shared student sees 6,500–6,900 images per seed.
- **Teacher at 224 px (16 × 16 grid).** Four times cheaper to cache, but maps at half the
  resolution of PatchCore's; small defects are already PatchCore's main miss (EXP-001).

## Consequences

- Positive: a DDP step on half-batches equals the single-process step on the full batch,
  checked by `tests/test_distill_ddp.py` with two gloo processes; the same model runs on MPS,
  CPU and CUDA.
- Positive: the student plugs into the PatchCore code as an embedder (`PatchCoreModel`), so
  scoring, calibration, ONNX export and INT8 need no new code.
- Positive: no ImageNet weights anywhere in the chain; the teacher is Apache-2.0.
- Negative: the student has only seen good VisA parts. Whether its features separate defects it
  never saw is the open question EXP-009 measures.
- Negative: no augmentation and a few thousand images; a from-scratch student may underfit the
  teacher. The validation loss on held-out fit images is recorded per epoch.
- Negative: a norm-free network is more sensitive to the learning rate; the rate was chosen on a
  short pilot (validation loss on fit images only, recorded in EXP-009).
- **Measured in EXP-009** (two seeds, 40 epochs on one MPS device): the student reproduces 83 %
  of the standardised teacher variance on held-out good fit images (validation loss 0.173 and
  0.170, flat over the last ten epochs), but as an anomaly detector it reaches a mean image AUROC
  of 0.786 against 0.923 for PatchCore and fails the stage-1 gate on escapes (81.6 % against
  42.7 % at α = 1 %, both with the part region). The teacher's own features reach 0.951, so the
  loss is in the distillation. INT8 post-training quantisation perturbs the student's scores
  more than PatchCore's (rank correlation with FP32 0.876–0.938 against 0.995): without batch
  norm the activation ranges are wide. The DDP parity this design was chosen for holds and is
  tested in CI.

## Links

- [ADR-0014](0014-dinov2-distillation-ddp.md) · [ADR-0017](0017-student-anomaly-score.md) ·
  [EXP-009](../experiments/EXP-009-distilled-student-mps.md) · `src/gutteil/distill/student.py`
- Oquab et al., "DINOv2", arXiv:2304.07193 · De and Smith, "Batch normalization biases residual
  blocks towards the identity function in deep networks", NeurIPS 2020
