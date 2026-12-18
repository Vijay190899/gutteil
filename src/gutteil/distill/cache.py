"""On-disk cache of the distillation inputs: resized images and fp16 teacher features.

For every category the official train-good images (fit and calibration images of every seed;
which of them a student may train on is decided later, per seed, by ``gutteil.data.splits``)
are decoded once and stored as

* ``<category>.images.u8``: (n, 256, 256, 3) uint8, the student's input;
* ``<category>.teacher.f16``: (n, 384, 32, 32) float16, the teacher's patch features at 448 px;
* ``<category>.json``: row order (image keys), shapes, teacher id, data fingerprint.

Rows are read with positioned reads into fresh arrays rather than through a memory map, so
the training process's resident memory stays at one batch; the operating system's file cache
does the rest. A category whose manifest is missing or names a different teacher, size or
dataset fingerprint is rebuilt.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from gutteil.data.contracts import check_image_array
from gutteil.data.visa import Sample, load_image, select
from gutteil.distill.teacher import DinoTeacher
from gutteil.errors import DataContractError
from gutteil.logs import get_logger

log = get_logger(__name__)

CACHE_FORMAT = 1


class RowFile:
    """A flat binary file of fixed-shape rows, read row by row with ``os.pread``."""

    def __init__(self, path: Path, row_shape: tuple[int, ...], dtype: npt.DTypeLike) -> None:
        self.path = path
        self.row_shape = row_shape
        self.dtype = np.dtype(dtype)
        self.row_bytes = int(np.prod(row_shape)) * self.dtype.itemsize
        self._fd: int | None = None

    def __len__(self) -> int:
        return self.path.stat().st_size // self.row_bytes

    def _handle(self) -> int:
        if self._fd is None:
            self._fd = os.open(self.path, os.O_RDONLY)
        return self._fd

    def read(self, rows: Sequence[int]) -> npt.NDArray[Any]:
        """Rows in the order given, as a new (len(rows), *row_shape) array."""
        out = np.empty((len(rows), *self.row_shape), dtype=self.dtype)
        fd = self._handle()
        flat = out.reshape(len(rows), -1).view(np.uint8)
        for i, r in enumerate(rows):
            data = os.pread(fd, self.row_bytes, int(r) * self.row_bytes)
            if len(data) != self.row_bytes:
                raise DataContractError(f"{self.path.name}: row {r} is truncated")
            flat[i] = np.frombuffer(data, dtype=np.uint8)
        return out

    def close(self) -> None:
        """Release the file descriptor (it is reopened lazily)."""
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __getstate__(self) -> dict[str, Any]:
        """Pickle without the descriptor, so data-loader workers open their own."""
        state = dict(self.__dict__)
        state["_fd"] = None
        return state


@dataclass(frozen=True, slots=True)
class CategoryCache:
    """Cached rows of one category."""

    category: str
    keys: tuple[str, ...]
    images: RowFile
    teacher: RowFile

    def row_of(self) -> dict[str, int]:
        """Image key -> row index."""
        return {k: i for i, k in enumerate(self.keys)}


def _spec(image_size: int, teacher_size: int, teacher_id: str, fingerprint: str) -> dict[str, Any]:
    return {
        "format": CACHE_FORMAT,
        "image_size": image_size,
        "teacher_size": teacher_size,
        "teacher": teacher_id,
        "data_fingerprint": fingerprint,
    }


def train_good(samples: Sequence[Sample], category: str) -> list[Sample]:
    """The official train-good images of a category, sorted by key (the cache's row order)."""
    return sorted(select(samples, category, split="train", label=0), key=lambda s: s.key)


def open_category(cache_dir: Path, category: str) -> CategoryCache:
    """Open a complete cache for ``category``."""
    manifest = json.loads((cache_dir / f"{category}.json").read_text(encoding="utf-8"))
    if not manifest.get("complete"):
        raise DataContractError(f"{category}: cache is incomplete; rebuild it")
    keys = tuple(manifest["keys"])
    images = RowFile(cache_dir / f"{category}.images.u8", tuple(manifest["image_shape"]), np.uint8)
    teacher = RowFile(
        cache_dir / f"{category}.teacher.f16", tuple(manifest["teacher_shape"]), np.float16
    )
    for rf in (images, teacher):
        if len(rf) != len(keys):
            raise DataContractError(f"{rf.path.name}: {len(rf)} rows for {len(keys)} keys")
    return CategoryCache(category, keys, images, teacher)


def _is_current(path: Path, spec: dict[str, Any], keys: list[str]) -> bool:
    if not path.exists():
        return False
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return bool(
        manifest.get("complete")
        and all(manifest.get(k) == v for k, v in spec.items())
        and manifest.get("keys") == keys
    )


@torch.no_grad()
def build_category(
    *,
    root: Path,
    samples: Sequence[Sample],
    category: str,
    cache_dir: Path,
    teacher: DinoTeacher,
    device: torch.device,
    image_size: int,
    teacher_size: int,
    teacher_id: str,
    data_fingerprint: str,
    batch_size: int = 16,
    threads: int = 6,
) -> CategoryCache:
    """Decode, resize and teacher-encode one category's train-good images (skip if current)."""
    rows = train_good(samples, category)
    keys = [s.key for s in rows]
    spec = _spec(image_size, teacher_size, teacher_id, data_fingerprint)
    manifest_path = cache_dir / f"{category}.json"
    if _is_current(manifest_path, spec, keys):
        log.info("cache_current", extra={"category": category, "rows": len(keys)})
        return open_category(cache_dir, category)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.unlink(missing_ok=True)
    teacher = teacher.to(device).eval()
    img_path = cache_dir / f"{category}.images.u8"
    feat_path = cache_dir / f"{category}.teacher.f16"
    feat_shape: tuple[int, ...] = ()

    def decode(s: Sample) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
        small = load_image(root, s, image_size)
        check_image_array(small, image_size)
        return small, load_image(root, s, teacher_size)

    with (
        ThreadPoolExecutor(threads) as pool,
        img_path.open("wb") as img_out,
        feat_path.open("wb") as feat_out,
    ):
        for start in range(0, len(rows), batch_size):
            decoded = list(pool.map(decode, rows[start : start + batch_size]))
            for small, _ in decoded:
                img_out.write(small.tobytes())
            big = np.stack([b for _, b in decoded])
            x = torch.from_numpy(big).permute(0, 3, 1, 2).float().div_(255.0).to(device)
            feats = teacher(x).half().cpu().numpy()
            feat_shape = tuple(int(d) for d in feats.shape[1:])
            feat_out.write(np.ascontiguousarray(feats).tobytes())
    manifest = {
        **spec,
        "category": category,
        "keys": keys,
        "image_shape": [image_size, image_size, 3],
        "teacher_shape": list(feat_shape),
        "complete": True,
    }
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    log.info("cache_built", extra={"category": category, "rows": len(keys)})
    return open_category(cache_dir, category)


def build_cache(
    *,
    root: Path,
    samples: Sequence[Sample],
    categories: Sequence[str],
    cache_dir: Path,
    teacher: DinoTeacher,
    device: torch.device,
    image_size: int,
    teacher_size: int,
    teacher_id: str,
    data_fingerprint: str,
    batch_size: int = 16,
) -> dict[str, CategoryCache]:
    """Build (or confirm) the cache for every category."""
    return {
        c: build_category(
            root=root,
            samples=samples,
            category=c,
            cache_dir=cache_dir,
            teacher=teacher,
            device=device,
            image_size=image_size,
            teacher_size=teacher_size,
            teacher_id=teacher_id,
            data_fingerprint=data_fingerprint,
            batch_size=batch_size,
        )
        for c in categories
    }
