"""Build a model package (``gutteil package``) for one VisA category and seed.

Steps: split the category's good training images into fit and calibration sets
(``gutteil.data.splits``), build the PatchCore memory bank from the fit set, estimate the
part-region ROI from the fit images and put it into the scorer (the pipeline adopted after
EXP-004, ADR-0021; ``roi=False`` builds the EXP-001 baseline), export the whole
scoring path to ONNX (``gutteil.edge.export_onnx``), optionally quantise it to INT8
(``gutteil.edge.quantize_int8``), score the calibration images **through the package's own
preprocessing and ONNX Runtime**, set split-conformal thresholds per precision and alpha,
and write the manifest with provenance and the SHA-256 of every file.

Memory. EXP-002 kept the fit set's patch embeddings in memory (720 images x 1,024 patches x
1,024 dimensions in float16, 1.5 GB) before the coreset search. ``streaming_memory_bank``
gives the same bank without that store: pass 1 embeds the fit images in groups of 64 and
keeps only their 128-dimensional float16 projections, the greedy search runs on those, and
pass 2 embeds the groups again and keeps only the selected rows. The grouping and the
projection are those of ``gutteil.patchcore.build_memory_bank``, so the selection is the same
whenever the backbone gives the same embeddings for the same batches; the price is running
the backbone twice.
"""

from __future__ import annotations

import gc
import hashlib
import shutil
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnx
import onnxruntime as ort
import torch
from torch import Tensor, nn

from gutteil.calibration import split_conformal_threshold
from gutteil.data.splits import make_split
from gutteil.data.visa import Sample, load_image
from gutteil.device import select_device
from gutteil.edge import export_onnx, quantize_int8
from gutteil.errors import ExportMismatchError
from gutteil.evaluate import embed_samples, load_catalogue
from gutteil.features import PatchEmbedder, WideResNetTrunk
from gutteil.logs import get_logger
from gutteil.package import (
    FORMAT,
    FORMAT_VERSION,
    MANIFEST,
    Preprocessing,
    file_entries,
    load_package,
    preprocess,
    session_for,
)
from gutteil.patchcore import (
    PatchCoreModel,
    PatchCoreScorer,
    greedy_select,
    project_chunks,
    random_projection,
)
from gutteil.roi import DEFAULT_ROI, category_roi, patch_mask
from gutteil.tracking import git_sha, peak_rss_mb, write_json

log = get_logger(__name__)

GROUP = 64  # images per projection chunk, as in build_memory_bank
BATCH = 16  # backbone batch size, as in EXP-001/EXP-002


@torch.no_grad()
def streaming_memory_bank(
    embedder: nn.Module,
    root: Path,
    fit: Sequence[Sample],
    image_size: int,
    *,
    coreset_ratio: float,
    seed: int,
    device: torch.device,
    projection_dim: int = 128,
) -> tuple[Tensor, tuple[int, int]]:
    """The memory bank of ``build_memory_bank`` without holding all fit embeddings.

    Returns the bank and the patch grid (h, w) of the embeddings.
    """
    n_img = len(fit)
    if n_img == 0:
        raise ValueError("no fit images")
    groups = [list(fit[i : i + GROUP]) for i in range(0, n_img, GROUP)]
    grid: tuple[int, int] = (0, 0)
    with ThreadPoolExecutor(6) as pool:

        def embed_group(group: list[Sample]) -> Tensor:
            nonlocal grid
            emb, grid = embed_samples(embedder, root, group, image_size, BATCH, device, pool)
            return emb

        first = embed_group(groups[0])
        per_img, dim = int(first.shape[1]), int(first.shape[2])
        n = n_img * per_img
        proj = random_projection(dim, projection_dim, seed)

        def flat_chunks(head: Tensor) -> Iterator[Tensor]:
            yield head.reshape(-1, dim)
            for group in groups[1:]:
                yield embed_group(group).reshape(-1, dim)

        z = project_chunks(flat_chunks(first), n, proj, device)
        del first
        n_select = max(1, round(coreset_ratio * n))
        idx = greedy_select(z, n_select, seed=seed)
        del z
        img_of = idx // per_img
        bank = torch.empty((n_select, dim), dtype=torch.float32)
        for gi, group in enumerate(groups):
            lo = gi * GROUP
            hit = ((img_of >= lo) & (img_of < lo + len(group))).nonzero().flatten()
            if hit.numel():
                emb = embed_group(group)
                rows = idx[hit]
                bank[hit] = emb[rows // per_img - lo, rows % per_img].float()
    log.info("streaming_coreset_built", extra={"patches": n, "bank_size": n_select})
    return bank, grid


def roi_patches(
    root: Path, fit: Sequence[Sample], image_size: int, grid: tuple[int, int]
) -> npt.NDArray[np.float32]:
    """The part-region ROI of EXP-004 (ADR-0021) on the patch grid, from the fit images only."""
    with ThreadPoolExecutor(6) as pool:
        images = list(pool.map(lambda s: load_image(root, s, image_size), fit))
    return patch_mask(category_roi(images, DEFAULT_ROI), grid)


def release_memory(device: torch.device) -> None:
    """Collect dropped tensors and return cached device memory (MPS) to the system."""
    gc.collect()
    if device.type == "mps":  # pragma: no cover - Apple silicon only
        torch.mps.empty_cache()


def score_files(model: Path, pre: Preprocessing, paths: Sequence[Path]) -> np.ndarray:
    """Scores of ``paths`` through the package preprocessing and ONNX Runtime (CPU)."""
    sess = session_for(model)
    return np.asarray(
        [
            float(np.asarray(sess.run(["score"], {"image": preprocess(p, pre)})[0]).reshape(-1)[0])
            for p in paths
        ],
        dtype=np.float32,
    )


def _thresholds(scores: np.ndarray, alphas: Sequence[float]) -> list[dict[str, Any]]:
    out = []
    for a in alphas:
        th = split_conformal_threshold(scores, a)
        out.append(
            {
                "alpha": th.alpha,
                "tau": th.threshold,
                "n_calibration": th.n_calibration,
                "rank": th.rank,
                "method": "split_conformal",
                "guarantee": th.guarantee,
                "expected_frr_upper": th.expected_frr_upper,
                "statement": th.statement(),
            }
        )
    return out


def write_manifest(
    out_dir: Path,
    *,
    name: str,
    image_size: int,
    model_info: Mapping[str, Any],
    precisions: Mapping[str, Mapping[str, Any]],
    provenance: Mapping[str, Any],
    pipeline: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write ``manifest.json`` for the model files already in ``out_dir``."""
    files = [str(p["file"]) for p in precisions.values()]
    manifest: dict[str, Any] = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "name": name,
        "model": dict(model_info),
        "pipeline": dict(pipeline or {"roi": "none"}),
        "input": {
            "name": "image",
            "shape": [1, 3, image_size, image_size],
            "dtype": "float32",
            "range": [0.0, 1.0],
        },
        "outputs": {"score": "score", "anomaly_map": "anomaly_map"},
        "preprocessing": Preprocessing(image_size, image_size).to_dict(),
        "decision": {"rule": "reject (ausschuss) if score > tau, else accept (gutteil)"},
        "precisions": {k: dict(v) for k, v in precisions.items()},
        "provenance": dict(provenance),
        "files": file_entries(out_dir, files),
    }
    write_json(out_dir / MANIFEST, manifest)
    return manifest


def build_package(
    *,
    category: str,
    seed: int,
    coreset_ratio: float,
    image_size: int,
    data_root: Path,
    split_csv: Path,
    out_dir: Path,
    alphas: Sequence[float] = (0.01, 0.05),
    int8: bool = True,
    roi: bool = True,
    n_quant_calibration: int = 64,
    data_fingerprint: Mapping[str, str] | None = None,
    command: str = "",
    embedder: PatchEmbedder | None = None,
    samples: Sequence[Sample] | None = None,
    device_name: str = "auto",
    backbone: str = "wrn50",
) -> dict[str, Any]:
    """Build, calibrate and write one package; returns its manifest."""
    start = time.perf_counter()
    code_version = git_sha()
    catalogue = list(samples) if samples is not None else load_catalogue(split_csv)
    split = make_split(catalogue, category, seed)
    device = select_device(device_name)
    emb = (embedder or PatchEmbedder(WideResNetTrunk(pretrained=True, arch=backbone))).eval()
    bank, grid = streaming_memory_bank(
        emb.to(device),
        data_root,
        split.fit,
        image_size,
        coreset_ratio=coreset_ratio,
        seed=seed,
        device=device,
    )
    roi_mask: Tensor | None = None
    pipeline: dict[str, Any] = {"roi": "none"}
    if roi:
        patches = roi_patches(data_root, split.fit, image_size, grid)
        roi_mask = torch.from_numpy(patches)
        pipeline = {
            "roi": "in-graph",
            "roi_rule": "part-region ROI from the fit images (EXP-004, ADR-0021)",
            "roi_config": DEFAULT_ROI.to_dict(),
            "roi_grid": list(grid),
            "roi_share_of_patches": float(patches.mean()),
        }
    model = PatchCoreModel(emb.cpu(), PatchCoreScorer(bank, image_size, roi=roi_mask)).eval()
    bank_size = int(bank.shape[0])
    del bank
    release_memory(device)  # the backbone's device buffers are no longer needed

    staging = out_dir.with_name(out_dir.name + ".staging")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    fp32 = export_onnx(model, staging / "model.onnx", image_size)
    pre = Preprocessing(image_size, image_size)
    fit_paths = [data_root / s.image for s in split.fit]
    cal_paths = [data_root / s.image for s in split.calibration]

    # Export check against PyTorch on the CPU, on images prepared by the package's own
    # preprocessing (the same arithmetic ONNX Runtime runs; EXP-002 uses 1e-3 relative).
    probe = [preprocess(p, pre) for p in cal_paths[:4]]
    with torch.no_grad():
        ref = np.asarray([float(model(torch.from_numpy(x))[0][0]) for x in probe])
    sess = session_for(fp32)
    got = np.asarray([float(sess.run(["score"], {"image": x})[0][0]) for x in probe])
    rel = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
    if rel > 1e-3:
        raise ExportMismatchError(f"{category}: ONNX differs from PyTorch by {rel:.2e}")
    # From here on only ONNX files are used: drop the PyTorch model before quantisation and
    # calibration so the two never share the peak.
    del sess, model, emb, roi_mask
    release_memory(device)

    files = {"fp32": "model.onnx"}
    if int8:
        q_imgs = [preprocess(p, pre)[0] for p in fit_paths[:n_quant_calibration]]
        quantize_int8(fp32, staging / "model-int8.onnx", q_imgs, ["Conv"])
        (staging / "model-pre.onnx").unlink(missing_ok=True)
        files["int8"] = "model-int8.onnx"

    precisions: dict[str, dict[str, Any]] = {}
    calib: dict[str, Any] = {}
    for precision, file in files.items():
        scores = score_files(staging / file, pre, cal_paths)
        precisions[precision] = {"file": file, "thresholds": _thresholds(scores, alphas)}
        calib[precision] = {
            "min": float(scores.min()),
            "median": float(np.median(scores)),
            "max": float(scores.max()),
        }
        if precision == "int8":
            precisions[precision]["quantisation"] = (
                "ONNX Runtime static QDQ, int8 weights per channel and activations, min-max, "
                f"Conv only, calibrated on the first {n_quant_calibration} fit images"
            )
    keys = "\n".join(s.key for s in split.calibration)
    manifest = write_manifest(
        staging,
        name=f"{category}-s{seed}",
        image_size=image_size,
        model_info={
            "architecture": "patchcore",
            "backbone": backbone,
            "category": category,
            "seed": seed,
            "coreset_ratio": coreset_ratio,
            "bank_size": bank_size,
            "image_size": image_size,
            "opset": 17,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
        },
        precisions=precisions,
        pipeline=pipeline,
        provenance={
            "code_sha": code_version,
            "command": command,
            "data_fingerprint": dict(data_fingerprint) if data_fingerprint else None,
            "dataset": "VisA 1-class split",
            "split": {
                "seed": seed,
                "n_fit": len(split.fit),
                "n_calibration": len(split.calibration),
                "calibration_keys_sha256": hashlib.sha256(keys.encode("utf-8")).hexdigest(),
            },
            "calibration_scores": calib,
            "export_check_max_rel_diff_vs_torch": rel,
            "build_seconds": round(time.perf_counter() - start, 1),
            "build_peak_rss_mb": round(peak_rss_mb(), 1),
        },
    )
    load_package(staging)  # the written package must verify before it replaces anything
    shutil.rmtree(out_dir, ignore_errors=True)
    staging.rename(out_dir)
    log.info("package_written", extra={"path": str(out_dir), "precisions": sorted(files)})
    return manifest
