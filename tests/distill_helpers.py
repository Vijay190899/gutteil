"""Tiny teacher, student and cache for the distillation tests (no downloads, CPU only)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
from transformers import Dinov2Config

from gutteil.data.visa import read_split_csv
from gutteil.distill.cache import CategoryCache, build_cache
from gutteil.distill.student import StudentConfig
from gutteil.distill.teacher import DinoTeacher
from tests.conftest import SyntheticVisa

TEACHER_SIZE = 56  # 4 x 4 patches of 14 px
STUDENT_SIZE = 32  # 4 x 4 cells at stride 8
CHANNELS = 16


def tiny_teacher() -> DinoTeacher:
    """A randomly initialised two-layer DINOv2 with 16 channels."""
    torch.manual_seed(0)
    cfg = Dinov2Config(
        hidden_size=CHANNELS,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        patch_size=14,
        image_size=TEACHER_SIZE,
    )
    return DinoTeacher.from_config(cfg)


def tiny_student_config() -> StudentConfig:
    """A student small enough to train in a test, with the tiny teacher's width."""
    return StudentConfig(
        stem=4, stage2=4, stage3=8, stage4=8, blocks3=1, blocks4=1, out_channels=CHANNELS
    )


def tiny_cache(
    visa: SyntheticVisa,
    cache_dir: Path,
    image_size: int = STUDENT_SIZE,
    teacher_size: int = TEACHER_SIZE,
) -> dict[str, CategoryCache]:
    """Cache of the synthetic dataset's train-good images, encoded by the tiny teacher."""
    samples = read_split_csv(visa.csv)
    return build_cache(
        root=visa.root,
        samples=samples,
        categories=visa.categories,
        cache_dir=cache_dir,
        teacher=tiny_teacher(),
        device=torch.device("cpu"),
        image_size=image_size,
        teacher_size=teacher_size,
        teacher_id="tiny-random",
        data_fingerprint="synthetic",
        batch_size=8,
    )


def loopback_for_gloo() -> None:
    """Bind gloo to the loopback interface (avoids a hostname lookup on CI machines)."""
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
