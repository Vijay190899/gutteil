"""Shared fixtures: a tiny synthetic VisA-shaped dataset and a tiny CNN trunk.

Nothing here downloads data or pretrained weights, so the suite runs offline in CI.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import Tensor, nn

from gutteil.features import PatchEmbedder

SIZE = 64


class TinyTrunk(nn.Module):
    """Two strided conv stages standing in for WideResNet layer2 (stride 8) and layer3 (16)."""

    layer2_channels = 8
    layer3_channels = 16

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.to2 = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 8, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 8, 3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.to3 = nn.Sequential(nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU())

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        f2 = self.to2(x)
        return f2, self.to3(f2)


@pytest.fixture
def tiny_embedder() -> PatchEmbedder:
    return PatchEmbedder(TinyTrunk())


def _good_image(rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    base = ((yy // 8 + xx // 8) % 2) * 60 + 90
    img = np.stack([base, base, base], axis=-1).astype(np.float64)
    img += rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


@dataclass
class SyntheticVisa:
    root: Path
    csv: Path
    categories: tuple[str, ...]


def make_synthetic_visa(
    root: Path,
    categories: tuple[str, ...] = ("candle",),
    n_train: int = 120,
    n_test_good: int = 10,
    n_test_bad: int = 10,
    seed: int = 0,
    defect_px: int = 14,
    defect_rgb: tuple[int, int, int] = (250, 30, 30),
) -> SyntheticVisa:
    rng = np.random.default_rng(seed)
    rows: list[list[str]] = []
    for cat in categories:
        normal = root / cat / "Data" / "Images" / "Normal"
        anomaly = root / cat / "Data" / "Images" / "Anomaly"
        masks = root / cat / "Data" / "Masks" / "Anomaly"
        for d in (normal, anomaly, masks):
            d.mkdir(parents=True, exist_ok=True)
        for i in range(n_train + n_test_good):
            name = f"{i:04d}.JPG"
            Image.fromarray(_good_image(rng)).save(normal / name, format="PNG")
            split = "train" if i < n_train else "test"
            rows.append([cat, split, "normal", f"{cat}/Data/Images/Normal/{name}", ""])
        for i in range(n_test_bad):
            img = _good_image(rng)
            mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
            y, x = rng.integers(8, SIZE - 24, size=2)
            img[y : y + defect_px, x : x + defect_px] = defect_rgb
            mask[y : y + defect_px, x : x + defect_px] = 3  # VisA stores class ids, not 255
            name = f"{i:03d}.JPG"
            Image.fromarray(img).save(anomaly / name, format="PNG")
            Image.fromarray(mask).save(masks / f"{i:03d}.png")
            rows.append(
                [
                    cat,
                    "test",
                    "anomaly",
                    f"{cat}/Data/Images/Anomaly/{name}",
                    f"{cat}/Data/Masks/Anomaly/{i:03d}.png",
                ]
            )
    csv_path = root / "split_csv" / "1cls.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    order = rng.permutation(len(rows))
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["object", "split", "label", "image", "mask"])
        for i in order:
            writer.writerow(rows[i])
    return SyntheticVisa(root, csv_path, categories)


@pytest.fixture(scope="session")
def synthetic_visa(tmp_path_factory: pytest.TempPathFactory) -> SyntheticVisa:
    return make_synthetic_visa(tmp_path_factory.mktemp("visa"))
