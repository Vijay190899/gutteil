"""The frozen teacher: DINOv2 ViT-S/14 (Oquab et al., 2023) from Hugging Face ``transformers``.

The weights are fetched from a pinned commit of ``facebook/dinov2-small`` (Apache-2.0) and
checked against SHA-256 values recorded here. Only ``config.json`` (JSON) and
``model.safetensors`` (a tensor container without executable content) are downloaded; the
pickle-based ``pytorch_model.bin`` is never fetched, and no repository code is run
(``transformers`` ships the DINOv2 architecture itself).

At 448 x 448 input the ViT-S/14 sees a 32 x 32 grid of patches; ``DinoTeacher`` returns the
final-layer patch tokens (after the model's last layer norm) as a (B, 384, 32, 32) map, the same
grid PatchCore uses at 256 x 256 with stride 8.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn
from transformers import Dinov2Config, Dinov2Model

from gutteil.data.download import verify_sha256
from gutteil.features import IMAGENET_MEAN, IMAGENET_STD
from gutteil.logs import get_logger

log = get_logger(__name__)

TEACHER_REPO = "facebook/dinov2-small"
TEACHER_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
TEACHER_SHA256 = {
    "config.json": "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d",
    "model.safetensors": "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
}
TEACHER_IMAGE_SIZE = 448
TEACHER_ID = f"{TEACHER_REPO}@{TEACHER_REVISION[:12]}"


def fetch_teacher(dest: Path) -> Path:
    """Download the pinned teacher files into ``dest`` (once) and verify their SHA-256."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415  # network only when needed

    dest.mkdir(parents=True, exist_ok=True)
    for name, sha in TEACHER_SHA256.items():
        path = dest / name
        if not path.exists():
            hf_hub_download(TEACHER_REPO, name, revision=TEACHER_REVISION, local_dir=dest)
        verify_sha256(path, sha)
    log.info("teacher_ready", extra={"dir": str(dest), "teacher": TEACHER_ID})
    return dest


class DinoTeacher(nn.Module):
    """Images in [0, 1] (B, 3, S, S), S a multiple of the patch size -> (B, C, S/p, S/p)."""

    mean: Tensor
    std: Tensor

    def __init__(self, backbone: Dinov2Model) -> None:
        super().__init__()
        nn.Module.train(backbone, False)
        backbone.requires_grad_(False)
        self.backbone = backbone
        patch = backbone.config.patch_size
        if not isinstance(patch, int):
            raise ValueError(f"square patches expected, got {patch!r}")
        self.patch_size = patch
        self.channels = int(backbone.config.hidden_size)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    @classmethod
    def from_dir(cls, path: Path) -> DinoTeacher:
        """Load verified weights from a directory written by ``fetch_teacher``."""
        for name, sha in TEACHER_SHA256.items():
            verify_sha256(path / name, sha)
        model = Dinov2Model.from_pretrained(str(path), local_files_only=True, use_safetensors=True)
        return cls(model)

    @classmethod
    def from_config(cls, config: Dinov2Config) -> DinoTeacher:
        """Randomly initialised teacher (tests and dry runs; no download)."""
        return cls(Dinov2Model(config))

    def train(self, mode: bool = True) -> DinoTeacher:
        """The teacher is frozen; it stays in eval mode whatever the caller asks."""
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, images: Tensor) -> Tensor:
        """Final-layer patch tokens as a feature map (the class token is dropped)."""
        b, _, h, w = images.shape
        if h % self.patch_size or w % self.patch_size:
            raise ValueError(f"input {h}x{w} is not a multiple of patch size {self.patch_size}")
        x = (images - self.mean) / self.std
        tokens: Tensor = self.backbone(pixel_values=x).last_hidden_state[:, 1:, :]
        gh, gw = h // self.patch_size, w // self.patch_size
        return tokens.transpose(1, 2).reshape(b, self.channels, gh, gw)
