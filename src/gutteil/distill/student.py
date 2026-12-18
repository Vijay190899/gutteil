"""The student: a small CNN without normalisation layers that reproduces teacher patch features.

Input 256 x 256 (values in [0, 1], ImageNet normalisation inside the graph, as in
``gutteil.features``); output (B, 384, 32, 32), the grid and width of the DINOv2 ViT-S/14
teacher at 448 x 448, in the teacher's per-channel standardised units.

Layout (stride in brackets):

* stem: two 3 x 3 convolutions [2];
* stage 2: a strided and a plain 3 x 3 convolution [4];
* stage 3: a strided 3 x 3 convolution and residual blocks [8] -> ``f3``;
* stage 4: a strided 3 x 3 convolution and residual blocks [16] -> ``f4``;
* head: ``f4`` upsampled to the stride-8 grid, concatenated with ``f3``, two 1 x 1 convolutions.

There is no batch norm. Each residual block is ``x + g * conv(relu(conv(x)))`` with a scalar
gate ``g`` that starts at zero (SkipInit, De and Smith, NeurIPS 2020), so a deep stack starts
as a shallow one and trains stably without normalisation. Two consequences matter here: the
graph is only Conv, ReLU, Add, Mul and Resize, which INT8 post-training quantisation handles
well; and a training step does not depend on how the batch is split, so a DDP step on two
half-batches equals a single-process step on the full batch (tested in
``tests/test_distill_ddp.py``). With batch norm that would only hold with synchronised
statistics, which PyTorch does not offer on the CPU.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from gutteil.features import IMAGENET_MEAN, IMAGENET_STD


@dataclass(frozen=True, slots=True)
class StudentConfig:
    """Widths and depths of the student (defaults: about 3.4 M parameters)."""

    stem: int = 32
    stage2: int = 64
    stage3: int = 128
    stage4: int = 256
    blocks3: int = 1
    blocks4: int = 2
    out_channels: int = 384

    def to_dict(self) -> dict[str, Any]:
        """Flat dictionary for logging and checkpoints."""
        return asdict(self)


def _conv(c_in: int, c_out: int, stride: int = 1) -> nn.Conv2d:
    conv = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1)
    _init(conv, "relu")
    return conv


def _init(conv: nn.Conv2d, kind: str) -> None:
    """Kaiming-normal weights for ReLU layers, Xavier-normal for the linear output; zero bias."""
    if kind == "relu":
        nn.init.kaiming_normal_(conv.weight, nonlinearity="relu")
    else:
        nn.init.xavier_normal_(conv.weight)
    if conv.bias is not None:
        nn.init.zeros_(conv.bias)


class GatedResidual(nn.Module):
    """``x + g * conv(relu(conv(x)))`` with a learnable scalar gate initialised to zero."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = _conv(channels, channels)
        self.conv2 = _conv(channels, channels)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: Tensor) -> Tensor:
        """Residual update; identity at initialisation."""
        update: Tensor = self.conv2(F.relu(self.conv1(x)))
        return x + self.gate * update


class StudentNet(nn.Module):
    """Images in [0, 1] (B, 3, 256, 256) -> standardised teacher features (B, 384, 32, 32)."""

    mean: Tensor
    std: Tensor

    def __init__(self, config: StudentConfig | None = None) -> None:
        super().__init__()
        cfg = config or StudentConfig()
        self.config = cfg
        self.out_channels = cfg.out_channels
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        relu = nn.ReLU()
        self.stem = nn.Sequential(_conv(3, cfg.stem, 2), relu, _conv(cfg.stem, cfg.stem), relu)
        self.stage2 = nn.Sequential(
            _conv(cfg.stem, cfg.stage2, 2), relu, _conv(cfg.stage2, cfg.stage2), relu
        )
        self.stage3 = nn.Sequential(
            _conv(cfg.stage2, cfg.stage3, 2),
            relu,
            *[GatedResidual(cfg.stage3) for _ in range(cfg.blocks3)],
        )
        self.stage4 = nn.Sequential(
            _conv(cfg.stage3, cfg.stage4, 2),
            relu,
            *[GatedResidual(cfg.stage4) for _ in range(cfg.blocks4)],
        )
        self.head1 = nn.Conv2d(cfg.stage3 + cfg.stage4, cfg.out_channels, 1)
        self.head2 = nn.Conv2d(cfg.out_channels, cfg.out_channels, 1)
        _init(self.head1, "relu")
        _init(self.head2, "linear")

    def forward(self, images: Tensor) -> Tensor:
        """Student feature map at stride 8."""
        x = (images - self.mean) / self.std
        f3 = self.stage3(self.stage2(self.stem(x)))
        f4 = self.stage4(f3)
        up = F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        h = F.relu(self.head1(torch.cat([f3, up], dim=1)))
        out: Tensor = self.head2(h)
        return out


def parameter_count(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
