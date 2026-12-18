"""EXP-001 pipeline: PatchCore + split-conformal thresholds on VisA, per category and seed.

For each category the backbone runs once over the official train-good images and once over
the test images; embeddings are kept in float16 on the CPU. For each seed the train-good
images are split into fit and calibration sets (``gutteil.data.splits``), a memory bank is
built from the fit set only, the calibration set fixes the thresholds, and the untouched
official test split is scored. See docs/EVAL_PROTOCOL.md for the rules this code follows.
"""

from __future__ import annotations

import csv
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn

from gutteil import metrics
from gutteil.bootstrap import (
    Interval,
    auroc_bootstrap,
    pooled_rate_interval,
    rate_interval,
)
from gutteil.calibration import ConformalThreshold, alpha_tag, split_conformal_threshold
from gutteil.data.contracts import (
    check_catalogue,
    check_disjoint,
    check_image_array,
    check_mask_array,
)
from gutteil.data.splits import DEFAULT_CAL_FRACTION, DEFAULT_MIN_CAL, CategorySplit, make_split
from gutteil.data.visa import Sample, load_image, load_mask, read_split_csv
from gutteil.device import synchronize
from gutteil.features import to_tensor_batch
from gutteil.figures import save_case_png
from gutteil.logs import get_logger
from gutteil.patchcore import PatchCoreConfig, PatchCoreScorer, build_memory_bank
from gutteil.tracking import RunHandle, Tracker

log = get_logger(__name__)

FloatArray = npt.NDArray[np.float32]


@dataclass(frozen=True)
class EvalConfig:
    """Everything that defines one evaluation run."""

    data_root: Path
    split_csv: Path
    categories: tuple[str, ...]
    seeds: tuple[int, ...] = (0, 1, 2)
    alphas: tuple[float, ...] = (0.01, 0.05)
    patchcore: PatchCoreConfig = field(default_factory=PatchCoreConfig)
    cal_fraction: float = DEFAULT_CAL_FRACTION
    min_cal: int = DEFAULT_MIN_CAL
    n_boot: int = 2000
    figures_dir: Path | None = None
    figure_alpha: float = 0.01
    loader_threads: int = 6


@dataclass
class SeedOutcome:
    """Scores and metrics of one (category, seed) run."""

    seed: int
    bank_size: int
    cal_keys: list[str]
    cal_scores: FloatArray
    test_scores: FloatArray
    thresholds: dict[float, ConformalThreshold]
    metrics: dict[str, float]
    mlflow_run_id: str | None
    timings_s: dict[str, float]


@dataclass
class CategoryOutcome:
    """All seeds of one category plus the shared test set."""

    category: str
    n_train_good: int
    n_fit: int
    n_cal: int
    test_keys: list[str]
    test_labels: npt.NDArray[np.int64]
    seeds: list[SeedOutcome]


def load_batch(
    root: Path, samples: Sequence[Sample], size: int, pool: ThreadPoolExecutor
) -> list[npt.NDArray[np.uint8]]:
    """Decode a batch of images in parallel and check each against the contract."""
    images = list(pool.map(lambda s: load_image(root, s, size), samples))
    for img in images:
        check_image_array(img, size)
    return images


def _fill(store: Tensor | None, emb: Tensor, start: int, total: int) -> Tensor:
    """Write one batch into a store allocated once for all images.

    Collecting batches and concatenating them at the end would hold the embeddings twice
    (1.5 GB each for 720 fit images at 256 px); filling in place keeps one copy.
    """
    if store is None:
        store = torch.empty((total, *emb.shape[1:]), dtype=emb.dtype)
    store[start : start + emb.shape[0]] = emb
    return store


@torch.no_grad()
def embed_samples(
    embedder: nn.Module,
    root: Path,
    samples: Sequence[Sample],
    size: int,
    batch_size: int,
    device: torch.device,
    pool: ThreadPoolExecutor,
) -> tuple[Tensor, tuple[int, int]]:
    """Run the backbone over ``samples``; returns (n, h*w, D) float16 CPU embeddings and (h, w)."""
    store: Tensor | None = None
    grid = (0, 0)
    for start in range(0, len(samples), batch_size):
        batch = load_batch(root, samples[start : start + batch_size], size, pool)
        emb, grid = _embed_batch(embedder, batch, device)
        store = _fill(store, emb, start, len(samples))
    if store is None:
        raise ValueError("no samples to embed")
    return store, grid


def _embed_batch(
    embedder: nn.Module, batch: Sequence[npt.NDArray[np.uint8]], device: torch.device
) -> tuple[Tensor, tuple[int, int]]:
    x = to_tensor_batch(list(batch)).to(device)
    emb = embedder(x)
    grid = (int(emb.shape[2]), int(emb.shape[3]))
    return emb.permute(0, 2, 3, 1).reshape(emb.shape[0], -1, emb.shape[1]).half().cpu(), grid


@torch.no_grad()
def embed_arrays(
    embedder: nn.Module,
    images: npt.NDArray[np.uint8],
    batch_size: int,
    device: torch.device,
) -> tuple[Tensor, tuple[int, int]]:
    """Like ``embed_samples`` for images already decoded into an (n, H, W, 3) array."""
    store: Tensor | None = None
    grid = (0, 0)
    for start in range(0, len(images), batch_size):
        emb, grid = _embed_batch(embedder, list(images[start : start + batch_size]), device)
        store = _fill(store, emb, start, len(images))
    if store is None:
        raise ValueError("no images to embed")
    return store, grid


@torch.no_grad()
def score_store(
    scorer: PatchCoreScorer,
    store: Tensor,
    rows: Sequence[int] | None,
    grid: tuple[int, int],
    device: torch.device,
    with_maps: bool,
    batch_size: int = 8,
) -> tuple[FloatArray, FloatArray | None]:
    """Score stored embeddings; returns image scores and, optionally, anomaly maps."""
    idx = list(range(store.shape[0])) if rows is None else list(rows)
    h, w = grid
    scores: list[FloatArray] = []
    maps: list[FloatArray] = []
    for start in range(0, len(idx), batch_size):
        part = store[idx[start : start + batch_size]].to(device).float()
        emb = part.reshape(part.shape[0], h, w, part.shape[2]).permute(0, 3, 1, 2)
        image_scores, amap = scorer(emb)
        scores.append(image_scores.cpu().numpy().astype(np.float32))
        if with_maps:
            maps.append(amap.cpu().numpy().astype(np.float32))
    return np.concatenate(scores), (np.concatenate(maps) if with_maps else None)


def seed_metrics(
    labels: npt.NDArray[np.int64],
    test_scores: FloatArray,
    masks: npt.NDArray[np.bool_],
    maps: FloatArray,
    thresholds: dict[float, ConformalThreshold],
) -> dict[str, float]:
    good = test_scores[labels == 0]
    bad = test_scores[labels == 1]
    out = {
        "image_auroc": metrics.image_auroc(labels, test_scores),
        "pixel_auroc": metrics.pixel_auroc(masks, maps),
        "pixel_ap": metrics.pixel_average_precision(masks, maps),
        "au_pro": metrics.au_pro(masks, maps, fpr_limit=0.3),
    }
    for alpha, th in thresholds.items():
        tag = alpha_tag(alpha)
        out[f"threshold_{tag}"] = th.threshold
        out[f"frr_{tag}"] = metrics.false_reject_rate(good, th.threshold)
        out[f"escape_{tag}"] = metrics.escape_rate(bad, th.threshold)
    return out


def _save_failure_cases(
    cfg: EvalConfig,
    category: str,
    test: Sequence[Sample],
    labels: npt.NDArray[np.int64],
    scores: FloatArray,
    maps: FloatArray,
    masks: npt.NDArray[np.bool_],
    threshold: ConformalThreshold,
) -> list[str]:
    """Save the most confident escape and the most confident false reject as small PNGs."""
    if cfg.figures_dir is None:
        return []
    saved: list[str] = []
    size = cfg.patchcore.image_size
    escapes = np.flatnonzero((labels == 1) & (scores <= threshold.threshold))
    false_rejects = np.flatnonzero((labels == 0) & (scores > threshold.threshold))
    picks: list[tuple[str, int]] = []
    if escapes.size:
        picks.append(("escape", int(escapes[np.argmin(scores[escapes])])))
    if false_rejects.size:
        picks.append(("false-reject", int(false_rejects[np.argmax(scores[false_rejects])])))
    for kind, i in picks:
        image = load_image(cfg.data_root, test[i], size)
        name = f"{category}_{kind}_{Path(test[i].image).stem}.png"
        save_case_png(
            cfg.figures_dir / name,
            image=image,
            mask=masks[i],
            anomaly_map=maps[i],
            threshold=threshold.threshold,
            title=f"{category} · {kind} · score {scores[i]:.2f} vs τ {threshold.threshold:.2f}",
        )
        saved.append(name)
    return saved


def evaluate_category(
    cfg: EvalConfig,
    category: str,
    samples: Sequence[Sample],
    embedder: nn.Module,
    device: torch.device,
    tracker: Tracker,
    tags: dict[str, str],
    on_seed: Callable[[str, SeedOutcome], None] | None = None,
) -> CategoryOutcome:
    """Run every seed for one category."""
    pc = cfg.patchcore
    size = pc.image_size
    splits: dict[int, CategorySplit] = {
        seed: make_split(samples, category, seed, cfg.cal_fraction, cfg.min_cal)
        for seed in cfg.seeds
    }
    first = splits[cfg.seeds[0]]
    train_good = sorted([*first.fit, *first.calibration], key=lambda s: s.key)
    row_of = {s.key: i for i, s in enumerate(train_good)}
    test = list(first.test)
    for sp in splits.values():
        if [s.key for s in sp.test] != [s.key for s in test]:
            raise AssertionError("test split must not depend on the seed")
        check_disjoint({"train": row_of.keys(), "test": (s.key for s in test)})

    with ThreadPoolExecutor(cfg.loader_threads) as pool:
        t0 = time.perf_counter()
        train_store, grid = embed_samples(
            embedder, cfg.data_root, train_good, size, pc.batch_size, device, pool
        )
        test_store, _ = embed_samples(
            embedder, cfg.data_root, test, size, pc.batch_size, device, pool
        )
        synchronize(device)
        t_embed = time.perf_counter() - t0
        masks = np.stack(list(pool.map(lambda s: load_mask(cfg.data_root, s, size), test)))
    labels = np.array([s.label for s in test], dtype=np.int64)
    for i, s in enumerate(test):
        check_mask_array(masks[i], s.label, size)
    log.info(
        "category_embedded",
        extra={
            "category": category,
            "n_train_good": len(train_good),
            "n_test": len(test),
            "seconds": round(t_embed, 1),
        },
    )

    outcomes: list[SeedOutcome] = []
    for seed, sp in splits.items():
        fit_rows = [row_of[s.key] for s in sp.fit]
        cal_rows = [row_of[s.key] for s in sp.calibration]
        t1 = time.perf_counter()
        bank = build_memory_bank(
            train_store,
            fit_rows,
            coreset_ratio=pc.coreset_ratio,
            projection_dim=pc.projection_dim,
            seed=seed,
            device=device,
            max_patches=pc.max_patches,
        )
        synchronize(device)
        t_bank = time.perf_counter() - t1
        scorer = PatchCoreScorer(bank, size, pc.sigma, pc.k_neighbours).to(device)
        del bank
        t2 = time.perf_counter()
        cal_scores, _ = score_store(scorer, train_store, cal_rows, grid, device, with_maps=False)
        test_scores, maps = score_store(scorer, test_store, None, grid, device, with_maps=True)
        synchronize(device)
        t_score = time.perf_counter() - t2
        assert maps is not None
        thresholds = {a: split_conformal_threshold(cal_scores, a) for a in cfg.alphas}
        m = seed_metrics(labels, test_scores, masks, maps, thresholds)
        m["bank_size"] = float(scorer.bank.shape[0])
        timings = {"embed_s": t_embed, "coreset_s": t_bank, "score_s": t_score}
        params = {
            **pc.to_dict(),
            "category": category,
            "seed": seed,
            "n_fit": len(sp.fit),
            "n_cal": len(sp.calibration),
            "n_test": len(test),
        }
        with tracker.run(f"{category}-seed{seed}", params, tags) as run:
            run.log_metrics({**m, **timings})
            if seed == cfg.seeds[0] and cfg.figure_alpha in thresholds:
                for name in _save_failure_cases(
                    cfg,
                    category,
                    test,
                    labels,
                    test_scores,
                    maps,
                    masks,
                    thresholds[cfg.figure_alpha],
                ):
                    _log_figure(run, cfg, name)
        outcome = SeedOutcome(
            seed=seed,
            bank_size=int(scorer.bank.shape[0]),
            cal_keys=[s.key for s in sp.calibration],
            cal_scores=cal_scores,
            test_scores=test_scores,
            thresholds=thresholds,
            metrics=m,
            mlflow_run_id=run.run_id,
            timings_s={k: round(v, 2) for k, v in timings.items()},
        )
        outcomes.append(outcome)
        log.info(
            "seed_done",
            extra={"category": category, "seed": seed, **{k: round(v, 4) for k, v in m.items()}},
        )
        if on_seed:
            on_seed(category, outcome)
        del scorer, maps
        if device.type == "mps":  # pragma: no cover - machine dependent
            torch.mps.empty_cache()

    return CategoryOutcome(
        category=category,
        n_train_good=len(train_good),
        n_fit=len(first.fit),
        n_cal=len(first.calibration),
        test_keys=[s.key for s in test],
        test_labels=labels,
        seeds=outcomes,
    )


def _log_figure(run: RunHandle, cfg: EvalConfig, name: str) -> None:
    if cfg.figures_dir is not None:
        run.log_artifact(cfg.figures_dir / name)


def summarise_category(
    co: CategoryOutcome, alphas: Sequence[float], n_boot: int, seed: int = 0
) -> dict[str, Any]:
    """Seed-averaged metrics with cluster-bootstrap intervals for one category."""
    labels = co.test_labels
    scores = np.stack([s.test_scores for s in co.seeds], axis=1)  # images x seeds
    auroc_est, auroc_boot = auroc_bootstrap(labels, scores, n_boot=n_boot, seed=seed)
    lo, hi = np.percentile(auroc_boot, [2.5, 97.5])
    out: dict[str, Any] = {
        "category": co.category,
        "n_train_good": co.n_train_good,
        "n_fit": co.n_fit,
        "n_cal": co.n_cal,
        "n_test_good": int((labels == 0).sum()),
        "n_test_defective": int((labels == 1).sum()),
        "image_auroc": Interval(auroc_est, float(lo), float(hi), int(labels.size)).to_dict(),
    }
    for key in ("pixel_auroc", "pixel_ap", "au_pro", "bank_size"):
        vals = np.array([s.metrics[key] for s in co.seeds])
        out[key] = {
            "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
        }
    for alpha in alphas:
        tag = alpha_tag(alpha)
        thr = np.array([s.thresholds[alpha].threshold for s in co.seeds])
        rejected = scores > thr[None, :]
        out[f"alpha_{tag}"] = {
            "alpha": alpha,
            "frr": rate_interval(rejected[labels == 0], n_boot=n_boot, seed=seed).to_dict(),
            "escape": rate_interval(~rejected[labels == 1], n_boot=n_boot, seed=seed).to_dict(),
            "expected_frr_bound": float(
                np.mean([s.thresholds[alpha].expected_frr_upper for s in co.seeds])
            ),
            "thresholds": thr.tolist(),
        }
    return out


def summarise_overall(
    outcomes: Sequence[CategoryOutcome], alphas: Sequence[float], n_boot: int, seed: int = 0
) -> dict[str, Any]:
    """Pooled (micro) and per-category-mean (macro) rates with stratified bootstrap intervals."""
    out: dict[str, Any] = {"n_categories": len(outcomes)}
    rng_seed = seed
    boots = []
    ests = []
    for co in outcomes:
        scores = np.stack([s.test_scores for s in co.seeds], axis=1)
        est, boot = auroc_bootstrap(co.test_labels, scores, n_boot=n_boot, seed=rng_seed)
        ests.append(est)
        boots.append(boot)
        rng_seed += 1
    mean_boot = np.mean(np.stack(boots), axis=0)
    lo, hi = np.percentile(mean_boot, [2.5, 97.5])
    n_images = int(sum(co.test_labels.size for co in outcomes))
    out["image_auroc_mean"] = Interval(
        float(np.mean(ests)), float(lo), float(hi), n_images
    ).to_dict()
    for key in ("pixel_auroc", "pixel_ap", "au_pro"):
        per_seed = np.array([[s.metrics[key] for s in co.seeds] for co in outcomes])  # cats x seeds
        seed_means = per_seed.mean(axis=0)
        out[f"{key}_mean"] = {
            "mean": float(per_seed.mean()),
            "sd_over_seeds": float(seed_means.std(ddof=1)) if seed_means.size > 1 else 0.0,
        }
    for alpha in alphas:
        tag = alpha_tag(alpha)
        goods, bads = [], []
        for co in outcomes:
            scores = np.stack([s.test_scores for s in co.seeds], axis=1)
            thr = np.array([s.thresholds[alpha].threshold for s in co.seeds])
            rejected = scores > thr[None, :]
            goods.append(rejected[co.test_labels == 0])
            bads.append(~rejected[co.test_labels == 1])
        out[f"alpha_{tag}"] = {
            "alpha": alpha,
            "frr_micro": pooled_rate_interval(goods, n_boot, seed, weighting="micro").to_dict(),
            "frr_macro": pooled_rate_interval(goods, n_boot, seed, weighting="macro").to_dict(),
            "escape_micro": pooled_rate_interval(bads, n_boot, seed, weighting="micro").to_dict(),
            "escape_macro": pooled_rate_interval(bads, n_boot, seed, weighting="macro").to_dict(),
        }
    return out


def write_scores_csv(path: Path, outcomes: Sequence[CategoryOutcome]) -> None:
    """Per-image scores for every seed, so thresholds and rates can be recomputed offline.

    Nine significant digits round-trip float32 exactly, so recomputed decisions match.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["category", "seed", "set", "image", "label", "score"])
        for co in outcomes:
            for so in co.seeds:
                for key, score in zip(so.cal_keys, so.cal_scores, strict=True):
                    writer.writerow([co.category, so.seed, "calibration", key, 0, f"{score:.9g}"])
                for key, label, score in zip(
                    co.test_keys, co.test_labels, so.test_scores, strict=True
                ):
                    writer.writerow([co.category, so.seed, "test", key, int(label), f"{score:.9g}"])


def load_catalogue(split_csv: Path) -> list[Sample]:
    """Read and validate the split CSV."""
    samples = read_split_csv(split_csv)
    check_catalogue(samples)
    return samples
