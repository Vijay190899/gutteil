"""VisA catalogue: the official 1-class split CSV, image and mask loading.

The catalogue is read from ``split_csv/1cls.csv`` of the spot-diff repository, pinned to a
commit and checked by SHA-256 (see ``gutteil.data.download``). Images are decoded with
Pillow and resized to a square working resolution; masks are resized with nearest-neighbour
interpolation and binarised (VisA stores multi-class masks; any non-zero id is a defect).
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
from PIL import Image

from gutteil.errors import DataContractError

CATEGORIES: tuple[str, ...] = (
    "candle",
    "capsules",
    "cashew",
    "chewinggum",
    "fryum",
    "macaroni1",
    "macaroni2",
    "pcb1",
    "pcb2",
    "pcb3",
    "pcb4",
    "pipe_fryum",
)

CSV_COLUMNS: tuple[str, ...] = ("object", "split", "label", "image", "mask")

Split = Literal["train", "test"]


@dataclass(frozen=True, slots=True)
class Sample:
    """One row of the split CSV."""

    category: str
    split: Split
    label: int  # 0 = good part, 1 = defective
    image: str  # path relative to the dataset root
    mask: str | None  # relative path, only for defective images

    @property
    def key(self) -> str:
        """Stable identifier used for split bookkeeping and leakage checks."""
        return self.image


def read_split_csv(path: Path) -> list[Sample]:
    """Parse the official split CSV into samples, rejecting malformed rows."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != CSV_COLUMNS:
            raise DataContractError(
                f"{path}: expected columns {CSV_COLUMNS}, got {tuple(reader.fieldnames or ())}"
            )
        samples: list[Sample] = []
        for line_no, row in enumerate(reader, start=2):
            split = row["split"]
            if split not in ("train", "test"):
                raise DataContractError(f"{path}:{line_no}: unknown split {split!r}")
            if row["label"] not in ("normal", "anomaly"):
                raise DataContractError(f"{path}:{line_no}: unknown label {row['label']!r}")
            if row["object"] not in CATEGORIES:
                raise DataContractError(f"{path}:{line_no}: unknown object {row['object']!r}")
            samples.append(
                Sample(
                    category=row["object"],
                    split=split,  # type: ignore[arg-type]  # narrowed by the check above
                    label=1 if row["label"] == "anomaly" else 0,
                    image=row["image"],
                    mask=row["mask"] or None,
                )
            )
    return samples


def select(
    samples: Sequence[Sample],
    category: str,
    split: Split | None = None,
    label: int | None = None,
) -> list[Sample]:
    """Filter samples by category, split and label, keeping CSV order."""
    return [
        s
        for s in samples
        if s.category == category
        and (split is None or s.split == split)
        and (label is None or s.label == label)
    ]


def load_image(root: Path, sample: Sample, size: int) -> npt.NDArray[np.uint8]:
    """Decode an image as RGB and resize it to ``size`` x ``size`` (H x W x 3, uint8)."""
    with Image.open(root / sample.image) as img:
        rgb = img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.uint8).copy()


def load_mask(root: Path, sample: Sample, size: int) -> npt.NDArray[np.bool_]:
    """Load the binary defect mask at ``size`` x ``size``; all-false for good parts."""
    if sample.mask is None:
        return np.zeros((size, size), dtype=bool)
    with Image.open(root / sample.mask) as img:
        resized = img.convert("L").resize((size, size), Image.Resampling.NEAREST)
        return np.asarray(resized) > 0
