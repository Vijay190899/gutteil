"""Distillation of a frozen DINOv2 teacher into a small CNN student (ADR-0014).

* ``teacher``: pinned DINOv2 ViT-S/14 weights from Hugging Face, patch features at stride 14.
* ``student``: a normalisation-free CNN that maps 256 x 256 images to the teacher's 32 x 32 grid.
* ``cache``: resized images and fp16 teacher features of the good training images, on disk.
* ``train``: the training loop, single process or PyTorch DDP (``torchrun``).
* ``experiment``: EXP-009, the student scored like PatchCore and compared with EXP-001.
* ``latency``: ONNX FP32 / INT8 latency of the student graph against the PatchCore graph.
"""
