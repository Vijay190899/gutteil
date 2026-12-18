"""EXP-003: does the evaluation resolution explain our AU-PRO?

EXP-001 computes pixel metrics at the model's working resolution (256 x 256, masks resized
with nearest-neighbour). EfficientAD's published PatchCore AU-PRO on VisA was computed with
anomaly maps resized back to each image's native size. This module rebuilds the EXP-001
model for a few categories (same split, seed and coreset), scores the test images, and
computes AU-PRO three ways:

* exact at 256 x 256 (the EXP-001 number),
* binned at 256 x 256 (checks the binning error),
* binned at native resolution: each map bilinearly upsampled to the image's stored size and
  compared with the full-resolution mask.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image

from gutteil import metrics
from gutteil.data.splits import make_split
from gutteil.data.visa import Sample, load_mask
from gutteil.device import select_device
from gutteil.evaluate import embed_samples, load_catalogue, score_store
from gutteil.features import PatchEmbedder, WideResNetTrunk
from gutteil.logs import get_logger
from gutteil.patchcore import PatchCoreScorer, build_memory_bank
from gutteil.tracking import git_sha, run_metadata, write_json

log = get_logger(__name__)


def native_mask(root: Path, sample: Sample) -> tuple[npt.NDArray[np.bool_], tuple[int, int]]:
    """Full-resolution binary mask (all false for good images) and the image size (H, W)."""
    with Image.open(root / sample.image) as img:
        w, h = img.size
    if sample.mask is None:
        return np.zeros((h, w), dtype=bool), (h, w)
    with Image.open(root / sample.mask) as m:
        arr = np.asarray(m.convert("L")) > 0
    if arr.shape != (h, w):
        raise ValueError(f"{sample.mask}: mask {arr.shape} vs image {(h, w)}")
    return arr, (h, w)


def upsample(amap: npt.NDArray[np.float32], size: tuple[int, int]) -> npt.NDArray[np.float32]:
    """Bilinear resize of one anomaly map to (H, W)."""
    t = torch.from_numpy(amap)[None, None]
    out = F.interpolate(t, size=size, mode="bilinear", align_corners=False)
    return out[0, 0].numpy()


def run_aupro_resolution(
    *,
    categories: Sequence[str],
    seed: int,
    coreset_ratio: float,
    image_size: int,
    data_root: Path,
    split_csv: Path,
    out_json: Path,
    data_fingerprint: Mapping[str, str] | None,
    command: str,
    bins: int = 4000,
    embedder: PatchEmbedder | None = None,
    samples: Sequence[Sample] | None = None,
) -> dict[str, Any]:
    """Score each category once and report AU-PRO at 256 px and at native resolution."""
    start = time.perf_counter()
    code_version = git_sha()
    catalogue = list(samples) if samples is not None else load_catalogue(split_csv)
    device = select_device("auto")
    emb = (embedder or PatchEmbedder(WideResNetTrunk(pretrained=True))).to(device).eval()
    rows: list[dict[str, Any]] = []
    for category in categories:
        split = make_split(catalogue, category, seed)
        test = list(split.test)
        with ThreadPoolExecutor(6) as pool:
            fit_store, grid = embed_samples(
                emb, data_root, list(split.fit), image_size, 16, device, pool
            )
            bank = build_memory_bank(
                fit_store,
                range(fit_store.shape[0]),
                coreset_ratio=coreset_ratio,
                projection_dim=128,
                seed=seed,
                device=device,
            )
            del fit_store
            test_store, _ = embed_samples(emb, data_root, test, image_size, 16, device, pool)
            masks_256 = np.stack(
                list(pool.map(lambda s: load_mask(data_root, s, image_size), test))
            )
        scorer = PatchCoreScorer(bank, image_size).to(device)
        _, maps = score_store(scorer, test_store, None, grid, device, with_maps=True)
        assert maps is not None
        lo, hi = float(maps.min()), float(maps.max())
        exact_256 = metrics.au_pro(masks_256, maps)
        binned_256 = metrics.au_pro_binned(zip(masks_256, maps, strict=True), lo, hi, bins)

        def native_pairs(
            maps: npt.NDArray[np.float32] = maps, test: list[Sample] = test
        ) -> Iterator[tuple[npt.NDArray[np.bool_], npt.NDArray[np.float32]]]:
            for s, amap in zip(test, maps, strict=True):
                mask, size = native_mask(data_root, s)
                yield mask, upsample(amap, size)

        binned_native = metrics.au_pro_binned(native_pairs(), lo, hi, bins)
        sizes = {native_mask(data_root, s)[1] for s in test[:5]}
        row = {
            "category": category,
            "bank_size": int(bank.shape[0]),
            "n_test": len(test),
            "native_sizes_sample": sorted([list(x) for x in sizes]),
            "au_pro_256_exact": exact_256,
            "au_pro_256_binned": binned_256,
            "au_pro_native_binned": binned_native,
            "bins": bins,
        }
        rows.append(row)
        log.info("aupro_resolution", extra=row)
        del scorer, maps, test_store
        if device.type == "mps":  # pragma: no cover - machine dependent
            torch.mps.empty_cache()
    payload = {
        "meta": run_metadata(
            experiment="EXP-003",
            command=command,
            seeds=[seed],
            data_fingerprint=data_fingerprint,
            wall_time_s=time.perf_counter() - start,
            extra={"device": device.type},
            code_version=code_version,
        ),
        "config": {
            "image_size": image_size,
            "coreset_ratio": coreset_ratio,
            "fpr_limit": 0.3,
            "bins": bins,
            "native_resize": "bilinear upsampling of the 256 x 256 map to the stored image size",
        },
        "categories": rows,
        "mean": {
            key: float(np.mean([r[key] for r in rows]))
            for key in ("au_pro_256_exact", "au_pro_256_binned", "au_pro_native_binned")
        },
    }
    write_json(out_json, payload)
    return payload
