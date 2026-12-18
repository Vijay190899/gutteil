"""Patch features: a frozen CNN trunk plus PatchCore's local neighbourhood aggregation.

The default trunk is torchvision's WideResNet-50-2 (ImageNet weights, v1) cut after
``layer3``. Each patch embedding concatenates

* ``layer2`` features (stride 8), averaged over a 3x3 neighbourhood, and
* ``layer3`` features (stride 16), averaged over 3x3, bilinearly upsampled to the layer2
  grid, and reduced from 1024 to 512 channels by averaging adjacent channel pairs,

which gives a 1024-dimensional embedding per stride-8 patch, close to the reference
implementation's adaptive average pooling. The module takes float images in [0, 1] and
normalises internally, so an exported graph needs no separate preprocessing step.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from torchvision.models import (
    Wide_ResNet50_2_Weights,
    Wide_ResNet101_2_Weights,
    wide_resnet50_2,
    wide_resnet101_2,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


BACKBONES = ("wrn50", "wrn101")


class WideResNetTrunk(nn.Module):
    """WideResNet-50-2 (default) or -101-2 up to ``layer3``; returns layer2 and layer3 maps."""

    def __init__(self, pretrained: bool = True, arch: str = "wrn50") -> None:
        super().__init__()
        if arch == "wrn50":
            net = wide_resnet50_2(
                weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
            )
        elif arch == "wrn101":
            net = wide_resnet101_2(
                weights=Wide_ResNet101_2_Weights.IMAGENET1K_V1 if pretrained else None
            )
        else:
            raise ValueError(f"unknown backbone {arch!r}; choose from {BACKBONES}")
        self.arch = arch
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer2_channels = 512
        self.layer3_channels = 1024

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return (layer2, layer3) activations."""
        x = self.layer1(self.stem(x))
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        return f2, f3


class PatchEmbedder(nn.Module):
    """Images in [0, 1] -> patch embeddings of shape (B, D, H/8, W/8)."""

    mean: Tensor
    std: Tensor

    def __init__(self, trunk: nn.Module, layer3_reduction: int = 2) -> None:
        super().__init__()
        self.trunk = trunk.eval()
        for p in self.trunk.parameters():
            p.requires_grad_(False)
        self.layer3_reduction = layer3_reduction
        c2 = int(getattr(trunk, "layer2_channels"))  # noqa: B009
        c3 = int(getattr(trunk, "layer3_channels"))  # noqa: B009
        if c3 % layer3_reduction:
            raise ValueError(f"layer3 channels {c3} not divisible by {layer3_reduction}")
        self.embed_dim = c2 + c3 // layer3_reduction
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def train(self, mode: bool = True) -> PatchEmbedder:
        """The trunk is frozen; keep batch-norm statistics fixed whatever the caller asks."""
        super().train(False)
        return self

    def forward(self, images: Tensor) -> Tensor:
        """Embed a batch of images (B, 3, H, W) with values in [0, 1]."""
        x = (images - self.mean) / self.std
        f2, f3 = self.trunk(x)
        f2 = F.avg_pool2d(f2, kernel_size=3, stride=1, padding=1)
        f3 = F.avg_pool2d(f3, kernel_size=3, stride=1, padding=1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        if self.layer3_reduction > 1:
            b, c, h, w = f3.shape
            r = self.layer3_reduction
            f3 = f3.reshape(b, c // r, r, h, w).mean(dim=2)
        return torch.cat([f2, f3], dim=1)


def to_tensor_batch(images: list[object]) -> Tensor:
    """Stack H x W x 3 uint8 arrays into a float (B, 3, H, W) tensor in [0, 1]."""
    arr = np.stack([np.asarray(im, dtype=np.uint8) for im in images])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).float().div_(255.0)
