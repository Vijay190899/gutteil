"""Helpers shared by the package and C++ runner tests: a tiny real package, built offline."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from gutteil.features import PatchEmbedder
from gutteil.package_build import build_package
from tests.conftest import SyntheticVisa, TinyTrunk, make_synthetic_visa

SIZE = 64
DELETE = object()  # marker for edit_manifest: remove the key


def build_tiny_package(
    root: Path, int8: bool = True, roi: bool = True
) -> tuple[Path, SyntheticVisa]:
    """A PatchCore package on synthetic VisA with a tiny CNN, FP32 and INT8, alpha 1 % and 5 %."""
    visa = make_synthetic_visa(root / "visa", n_train=130)
    out = root / "pkg"
    build_package(
        category="candle",
        seed=0,
        coreset_ratio=0.1,
        image_size=SIZE,
        data_root=visa.root,
        split_csv=visa.csv,
        out_dir=out,
        int8=int8,
        roi=roi,
        n_quant_calibration=8,
        embedder=PatchEmbedder(TinyTrunk()),
        device_name="cpu",
        command="pytest",
    )
    return out, visa


def write_images(folder: Path, sizes: list[tuple[int, int]], seed: int = 0) -> list[Path]:
    """Random-texture PNGs of the given (width, height) sizes."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths = []
    for i, (w, h) in enumerate(sizes):
        base = rng.integers(0, 256, size=(h // 4 + 1, w // 4 + 1, 3))
        img = np.kron(base, np.ones((4, 4, 1)))[:h, :w] + rng.integers(-20, 20, (h, w, 3))
        p = folder / f"img{i:02d}_{w}x{h}.png"
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(p)
        paths.append(p)
    return paths


def edit_manifest(pkg: Path, dest: Path, change: dict[str, Any]) -> Path:
    """Copy ``pkg`` to ``dest`` and apply a dotted-path change to its manifest."""
    shutil.copytree(pkg, dest)
    m = json.loads((dest / "manifest.json").read_text())
    for dotted, value in change.items():
        node: Any = m
        *parents, last = dotted.split(".")
        for key in parents:
            node = node[int(key)] if isinstance(node, list) else node[key]
        index: Any = int(last) if isinstance(node, list) else last
        if value is DELETE:
            del node[index]
        else:
            node[index] = value
    (dest / "manifest.json").write_text(json.dumps(m))
    return dest
