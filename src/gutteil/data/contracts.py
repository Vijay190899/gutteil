"""Data contracts checked at the ingest boundary.

The checks are cheap enough to run on every pipeline start. Each raises a typed error from
``gutteil.errors`` so a failed run says which contract broke.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

from gutteil.data.visa import Sample
from gutteil.errors import DataContractError, LeakageError


def _check_row(s: Sample) -> None:
    """Path, label and mask of one row must agree with each other."""
    if not s.image.startswith(f"{s.category}/"):
        raise DataContractError(f"{s.image}: path does not belong to {s.category}")
    if s.label == 1:
        if s.mask is None:
            raise DataContractError(f"{s.image}: defective image without a mask")
        if "/Anomaly/" not in s.image:
            raise DataContractError(f"{s.image}: label 'anomaly' but not in Anomaly/")
    else:
        if s.mask is not None:
            raise DataContractError(f"{s.image}: good image with a mask")
        if "/Normal/" not in s.image:
            raise DataContractError(f"{s.image}: label 'normal' but not in Normal/")
    if s.split == "train" and s.label != 0:
        raise DataContractError(f"{s.image}: defective image in the 1-class train split")


def check_catalogue(samples: Sequence[Sample]) -> None:
    """Validate labels, paths and the 1-class protocol for a parsed split CSV."""
    if not samples:
        raise DataContractError("catalogue is empty")
    dupes = [k for k, n in Counter(s.image for s in samples).items() if n > 1]
    if dupes:
        raise DataContractError(f"{len(dupes)} image paths listed twice, e.g. {dupes[0]}")
    for s in samples:
        _check_row(s)
    by_cat: dict[str, Counter[tuple[str, int]]] = defaultdict(Counter)
    for s in samples:
        by_cat[s.category][(s.split, s.label)] += 1
    for cat, counts in by_cat.items():
        for needed in (("train", 0), ("test", 0), ("test", 1)):
            if counts[needed] == 0:
                raise DataContractError(f"{cat}: no samples for split/label {needed}")


def check_image_array(image: npt.NDArray[np.uint8], size: int) -> None:
    """A decoded image must be ``size`` x ``size`` x 3 uint8."""
    if image.shape != (size, size, 3) or image.dtype != np.uint8:
        raise DataContractError(
            f"image has shape {image.shape} dtype {image.dtype}, expected ({size}, {size}, 3) uint8"
        )


def check_mask_array(mask: npt.NDArray[np.bool_], label: int, size: int) -> None:
    """A mask must match the working resolution and agree with the image label."""
    if mask.shape != (size, size) or mask.dtype != np.bool_:
        raise DataContractError(
            f"mask has shape {mask.shape} dtype {mask.dtype}, expected ({size}, {size}) bool"
        )
    if label == 1 and not mask.any():
        raise DataContractError("defective image has an empty mask at working resolution")
    if label == 0 and mask.any():
        raise DataContractError("good image has defect pixels")


def check_sample_arrays(
    image: npt.NDArray[np.uint8], mask: npt.NDArray[np.bool_], label: int, size: int
) -> None:
    """Check one decoded image/mask pair against the working resolution and its label."""
    check_image_array(image, size)
    check_mask_array(mask, label, size)


def check_disjoint(named_splits: Mapping[str, Iterable[str]]) -> None:
    """Raise ``LeakageError`` if any key appears in more than one named split."""
    owner: dict[str, str] = {}
    for name, keys in named_splits.items():
        for key in keys:
            if key in owner and owner[key] != name:
                raise LeakageError(f"{key} is in both {owner[key]!r} and {name!r}")
            owner[key] = name


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    """Return the hex SHA-256 of a file, streamed."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def check_content_disjoint(root: Path, named_splits: Mapping[str, Iterable[str]]) -> int:
    """Catch byte-identical images filed under different splits.

    Path-level disjointness does not rule out the same photo stored twice under two names.
    Returns the number of files hashed.
    """
    seen: dict[str, tuple[str, str]] = {}
    hashed = 0
    for name, keys in named_splits.items():
        for key in keys:
            digest = file_sha256(root / key)
            hashed += 1
            if digest in seen and seen[digest][0] != name:
                other_split, other_key = seen[digest]
                raise LeakageError(
                    f"{key} ({name}) has the same bytes as {other_key} ({other_split})"
                )
            seen.setdefault(digest, (name, key))
    return hashed
