"""Glue for EXP-001: model, device, tracking, checkpoints, results files."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from gutteil.calibration import ConformalThreshold
from gutteil.data.splits import DEFAULT_MIN_CAL
from gutteil.data.visa import Sample
from gutteil.device import select_device
from gutteil.evaluate import (
    CategoryOutcome,
    EvalConfig,
    SeedOutcome,
    evaluate_category,
    load_catalogue,
    summarise_category,
    summarise_overall,
    write_scores_csv,
)
from gutteil.features import PatchEmbedder, WideResNetTrunk
from gutteil.logs import current_run_id, get_logger
from gutteil.patchcore import PatchCoreConfig
from gutteil.tracking import DEFAULT_TRACKING_URI, Tracker, git_sha, run_metadata, write_json

log = get_logger(__name__)


BACKBONE_ID = "torchvision wide_resnet50_2 IMAGENET1K_V1, layer2+layer3"


def config_hash(cfg: EvalConfig, data_fingerprint: str = "unknown") -> str:
    """Identifies the settings and data a checkpoint was produced with.

    The git commit is deliberately not part of it (documentation commits would invalidate
    every checkpoint); clear ``data/cache`` after changing scoring code (``make clean-cache``).
    """
    raw = json.dumps(
        {
            "data": data_fingerprint,
            "backbone": BACKBONE_ID,  # the patchcore dict also names the backbone variant
            "split_csv": cfg.split_csv.name,
            "patchcore": cfg.patchcore.to_dict(),
            "seeds": list(cfg.seeds),
            "alphas": list(cfg.alphas),
            "cal_fraction": cfg.cal_fraction,
            "min_cal": cfg.min_cal,
        },
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


def outcome_to_dict(co: CategoryOutcome) -> dict[str, Any]:
    """Serialise a category outcome for checkpoints."""
    return {
        "category": co.category,
        "n_train_good": co.n_train_good,
        "n_fit": co.n_fit,
        "n_cal": co.n_cal,
        "test_keys": co.test_keys,
        "test_labels": co.test_labels.tolist(),
        "seeds": [
            {
                "seed": s.seed,
                "bank_size": s.bank_size,
                "cal_keys": s.cal_keys,
                "cal_scores": s.cal_scores.tolist(),
                "test_scores": s.test_scores.tolist(),
                "thresholds": {str(a): asdict(t) for a, t in s.thresholds.items()},
                "metrics": s.metrics,
                "mlflow_run_id": s.mlflow_run_id,
                "timings_s": s.timings_s,
            }
            for s in co.seeds
        ],
    }


def outcome_from_dict(raw: Mapping[str, Any]) -> CategoryOutcome:
    """Inverse of ``outcome_to_dict``."""
    return CategoryOutcome(
        category=raw["category"],
        n_train_good=raw["n_train_good"],
        n_fit=raw["n_fit"],
        n_cal=raw["n_cal"],
        test_keys=list(raw["test_keys"]),
        test_labels=np.asarray(raw["test_labels"], dtype=np.int64),
        seeds=[
            SeedOutcome(
                seed=s["seed"],
                bank_size=s["bank_size"],
                cal_keys=list(s["cal_keys"]),
                cal_scores=np.asarray(s["cal_scores"], dtype=np.float32),
                test_scores=np.asarray(s["test_scores"], dtype=np.float32),
                thresholds={float(a): ConformalThreshold(**t) for a, t in s["thresholds"].items()},
                metrics=dict(s["metrics"]),
                mlflow_run_id=s["mlflow_run_id"],
                timings_s=dict(s["timings_s"]),
            )
            for s in raw["seeds"]
        ],
    )


def per_seed_records(outcomes: Sequence[CategoryOutcome]) -> list[dict[str, Any]]:
    """Flat per-(category, seed) rows for the results file."""
    rows: list[dict[str, Any]] = []
    for co in outcomes:
        for s in co.seeds:
            rows.append(
                {
                    "category": co.category,
                    "seed": s.seed,
                    "bank_size": s.bank_size,
                    "metrics": {k: round(v, 6) for k, v in s.metrics.items()},
                    "thresholds": {str(a): t.to_dict() for a, t in s.thresholds.items()},
                    "mlflow_run_id": s.mlflow_run_id,
                    "timings_s": s.timings_s,
                }
            )
    return rows


def run_evaluation(
    *,
    experiment: str,
    categories: Sequence[str],
    seeds: Sequence[int],
    coreset_ratio: float,
    image_size: int,
    device_name: str,
    tracking: bool,
    out_json: Path,
    scores_csv: Path,
    figures_dir: Path,
    data_root: Path,
    split_csv: Path,
    data_fingerprint: Mapping[str, str] | None,
    command: str,
    n_boot: int,
    cache_dir: Path | None,
    samples: Sequence[Sample] | None = None,
    embedder: PatchEmbedder | None = None,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    min_cal: int = DEFAULT_MIN_CAL,
    alphas: Sequence[float] = (0.01, 0.05),
    max_patches: int | None = None,
    backbone: str = "wrn50",
) -> dict[str, Any]:
    """Run EXP-001 end to end and write the results JSON and per-image scores."""
    start = time.perf_counter()
    cfg = EvalConfig(
        data_root=data_root,
        split_csv=split_csv,
        categories=tuple(categories),
        seeds=tuple(seeds),
        patchcore=PatchCoreConfig(
            image_size=image_size,
            coreset_ratio=coreset_ratio,
            max_patches=max_patches,
            backbone=backbone,
        ),
        n_boot=n_boot,
        figures_dir=figures_dir,
        min_cal=min_cal,
        alphas=tuple(alphas),
        figure_alpha=alphas[0],
    )
    catalogue = list(samples) if samples is not None else load_catalogue(split_csv)
    device = select_device(device_name)
    model = embedder or PatchEmbedder(WideResNetTrunk(pretrained=True, arch=backbone))
    model = model.to(device).eval()
    tracker = Tracker(experiment, uri=tracking_uri, enabled=tracking)
    code_version = git_sha()
    tags = {
        "git_sha": code_version,
        "data_fingerprint": (data_fingerprint or {}).get("combined", "unknown"),
        "pipeline_run_id": current_run_id() or "none",
        "device": device.type,
    }
    chash = config_hash(cfg, (data_fingerprint or {}).get("combined", "unknown"))
    outcomes: list[CategoryOutcome] = []
    for category in cfg.categories:
        ckpt = cache_dir / f"{category}-{chash}.json" if cache_dir else None
        if ckpt is not None and ckpt.exists():
            outcomes.append(outcome_from_dict(json.loads(ckpt.read_text(encoding="utf-8"))))
            log.info("category_resumed", extra={"category": category, "checkpoint": str(ckpt)})
            continue
        co = evaluate_category(cfg, category, catalogue, model, device, tracker, tags)
        outcomes.append(co)
        if ckpt is not None:
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            ckpt.write_text(json.dumps(outcome_to_dict(co)), encoding="utf-8")

    summaries = [summarise_category(co, cfg.alphas, cfg.n_boot) for co in outcomes]
    overall = summarise_overall(outcomes, cfg.alphas, cfg.n_boot)
    write_scores_csv(scores_csv, outcomes)
    payload: dict[str, Any] = {
        "meta": run_metadata(
            experiment=experiment,
            command=command,
            seeds=list(cfg.seeds),
            data_fingerprint=data_fingerprint,
            wall_time_s=time.perf_counter() - start,
            extra={"device": device.type, "config_hash": chash},
            code_version=code_version,
        ),
        "config": {
            "patchcore": cfg.patchcore.to_dict(),
            "backbone": BACKBONE_ID
            if backbone == "wrn50"
            else f"torchvision {backbone}_2 IMAGENET1K_V1, layer2+layer3",
            "alphas": list(cfg.alphas),
            "cal_fraction": cfg.cal_fraction,
            "min_cal": cfg.min_cal,
            "n_boot": cfg.n_boot,
            "ci_method": "percentile cluster bootstrap over test images, seeds averaged",
        },
        "categories": summaries,
        "overall": overall,
        "per_seed": per_seed_records(outcomes),
        "scores_csv": str(scores_csv),
        "figures": sorted(p.name for p in figures_dir.glob("*.png"))
        if figures_dir.exists()
        else [],
    }
    write_json(out_json, payload)
    log.info("results_written", extra={"path": str(out_json)})
    return payload
