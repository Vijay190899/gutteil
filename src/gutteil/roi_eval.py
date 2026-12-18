"""EXP-004: PatchCore with and without the part-region ROI, paired on identical banks.

For every category and seed one memory bank is built exactly as in EXP-001. Its patch scores
are used twice: as they are (the baseline, which reproduces EXP-001) and with patches outside
the ROI set to zero. Each variant gets its own split-conformal thresholds from the same
calibration images, and both are evaluated on the same test images, so every difference is
paired. The pre-registered adoption criterion (docs/experiments/EXP-004-part-region-roi.md)
is evaluated in code and written to the results file.

The per-image output also carries diagnostics used by EXP-005 (pcb1): image brightness,
foreground position and size, where the highest patch score sits, and for defective images the
share of the defect inside the ROI.
"""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from gutteil.bootstrap import auroc_bootstrap, pooled_rate_interval
from gutteil.calibration import alpha_tag, split_conformal_threshold
from gutteil.data.splits import make_split
from gutteil.data.visa import Sample, load_image, load_mask
from gutteil.device import select_device, synchronize
from gutteil.evaluate import (
    CategoryOutcome,
    SeedOutcome,
    embed_arrays,
    load_catalogue,
    seed_metrics,
    summarise_category,
    summarise_overall,
)
from gutteil.features import PatchEmbedder, WideResNetTrunk
from gutteil.logs import current_run_id, get_logger
from gutteil.patchcore import PatchCoreConfig, PatchCoreScorer, build_memory_bank
from gutteil.roi import RoiConfig, background_colour, category_roi, inside_fraction, patch_mask
from gutteil.tracking import DEFAULT_TRACKING_URI, Tracker, git_sha, run_metadata, write_json

log = get_logger(__name__)

Variant = str  # "base" or "roi"
VARIANTS: tuple[Variant, ...] = ("base", "roi")


@dataclass
class ImageRow:
    """Per-image record written to the scores CSV."""

    category: str
    seed: int
    set: str
    image: str
    label: int
    score_base: float
    score_roi: float
    argmax_r: int
    argmax_c: int
    argmax_in_roi: bool
    brightness: float
    fg_cx: float
    fg_cy: float
    fg_area: float
    defect_inside_roi: float | None = None


@dataclass
class CategoryResult:
    """Both variants for one category, plus diagnostics."""

    outcomes: dict[Variant, CategoryOutcome]
    roi_coverage: list[float] = field(default_factory=list)
    rows: list[ImageRow] = field(default_factory=list)


@torch.no_grad()
def _patch_scores(
    scorer: PatchCoreScorer,
    store: torch.Tensor,
    rows: Sequence[int],
    grid: tuple[int, int],
    device: torch.device,
    batch_size: int = 8,
) -> npt.NDArray[np.float32]:
    h, w = grid
    out = []
    for start in range(0, len(rows), batch_size):
        part = store[list(rows[start : start + batch_size])].to(device).float()
        emb = part.reshape(part.shape[0], h, w, part.shape[2]).permute(0, 3, 1, 2)
        out.append(scorer.patch_scores(emb).cpu().numpy().astype(np.float32))
    return np.concatenate(out)


@torch.no_grad()
def _maps(
    scorer: PatchCoreScorer, ps: npt.NDArray[np.float32], device: torch.device, batch: int = 16
) -> npt.NDArray[np.float32]:
    out = []
    for start in range(0, len(ps), batch):
        t = torch.from_numpy(ps[start : start + batch]).to(device)
        out.append(scorer.anomaly_map(t).cpu().numpy().astype(np.float32))
    return np.concatenate(out)


def _image_stats(
    img: npt.NDArray[np.uint8], bg: npt.NDArray[np.float64]
) -> tuple[float, float, float, float]:
    """Brightness, foreground centroid (x, y) as image fractions, and foreground area share."""
    grey = float(img.astype(np.float64).mean())
    dist = np.linalg.norm(img.astype(np.float64) - bg, axis=2)
    fg = dist > np.percentile(dist, 80)  # stable position proxy: the 20 % least background-like
    ys, xs = np.nonzero(fg)
    if ys.size == 0:
        return grey, 0.5, 0.5, 0.0
    h, w = fg.shape
    return grey, float(xs.mean() / w), float(ys.mean() / h), float(fg.mean())


def evaluate_category_roi(
    category: str,
    catalogue: Sequence[Sample],
    *,
    seeds: Sequence[int],
    pc: PatchCoreConfig,
    roi_cfg: RoiConfig,
    alphas: Sequence[float],
    data_root: Path,
    min_cal: int,
    embedder: torch.nn.Module,
    device: torch.device,
    tracker: Tracker,
    tags: Mapping[str, str],
) -> CategoryResult:
    """Run both variants for every seed of one category."""
    size = pc.image_size
    splits = {s: make_split(catalogue, category, s, min_cal=min_cal) for s in seeds}
    first = splits[seeds[0]]
    train_good = sorted([*first.fit, *first.calibration], key=lambda s: s.key)
    row_of = {s.key: i for i, s in enumerate(train_good)}
    test = list(first.test)
    with ThreadPoolExecutor(6) as pool:
        train_imgs = np.stack(list(pool.map(lambda s: load_image(data_root, s, size), train_good)))
        test_imgs = np.stack(list(pool.map(lambda s: load_image(data_root, s, size), test)))
        masks = np.stack(list(pool.map(lambda s: load_mask(data_root, s, size), test)))
    labels = np.array([s.label for s in test], dtype=np.int64)
    t0 = time.perf_counter()
    train_store, grid = embed_arrays(embedder, train_imgs, pc.batch_size, device)
    test_store, _ = embed_arrays(embedder, test_imgs, pc.batch_size, device)
    synchronize(device)
    t_embed = time.perf_counter() - t0
    # Diagnostics use one fixed background colour per category (seed 0's fit images).
    bg0 = background_colour(list(train_imgs[[row_of[s.key] for s in first.fit]]), roi_cfg.border_px)
    train_stats = [_image_stats(im, bg0) for im in train_imgs]
    test_stats = [_image_stats(im, bg0) for im in test_imgs]
    per: dict[Variant, list[SeedOutcome]] = {v: [] for v in VARIANTS}
    result = CategoryResult(outcomes={})
    for seed, sp in splits.items():
        fit_rows = [row_of[s.key] for s in sp.fit]
        cal_rows = [row_of[s.key] for s in sp.calibration]
        roi = category_roi(list(train_imgs[fit_rows]), roi_cfg)
        roi_patch = patch_mask(roi, grid)
        result.roi_coverage.append(float(roi.mean()))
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
        cal_ps = _patch_scores(scorer, train_store, cal_rows, grid, device)
        test_ps = _patch_scores(scorer, test_store, list(range(len(test))), grid, device)
        variants = {"base": (cal_ps, test_ps), "roi": (cal_ps * roi_patch, test_ps * roi_patch)}
        scores: dict[Variant, tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]] = {}
        metrics_by: dict[Variant, dict[str, float]] = {}
        for v, (c_ps, t_ps) in variants.items():
            c_s = c_ps.reshape(len(c_ps), -1).max(axis=1)
            t_s = t_ps.reshape(len(t_ps), -1).max(axis=1)
            thresholds = {a: split_conformal_threshold(c_s, a) for a in alphas}
            maps = _maps(scorer, t_ps, device)
            m = seed_metrics(labels, t_s, masks, maps, thresholds)
            del maps
            m["bank_size"] = float(scorer.bank.shape[0])
            metrics_by[v] = m
            scores[v] = (c_s, t_s)
            per[v].append(
                SeedOutcome(
                    seed=seed,
                    bank_size=int(scorer.bank.shape[0]),
                    cal_keys=[s.key for s in sp.calibration],
                    cal_scores=c_s,
                    test_scores=t_s,
                    thresholds=thresholds,
                    metrics=m,
                    mlflow_run_id=None,
                    timings_s={"embed_s": round(t_embed, 2), "coreset_s": round(t_bank, 2)},
                )
            )
        params = {
            **pc.to_dict(),
            **{f"roi_{k}": v for k, v in roi_cfg.to_dict().items()},
            "category": category,
            "seed": seed,
            "roi_coverage": round(float(roi.mean()), 4),
        }
        with tracker.run(f"{category}-seed{seed}", params, tags) as run:
            run.log_metrics(
                {f"{v}_{k}": val for v, m in metrics_by.items() for k, val in m.items()}
            )
            for v in VARIANTS:
                per[v][-1].mlflow_run_id = run.run_id
        for kind, ps, rows_idx, keys, labs, stats in (
            (
                "calibration",
                cal_ps,
                cal_rows,
                [s.key for s in sp.calibration],
                [0] * len(cal_rows),
                [train_stats[r] for r in cal_rows],
            ),
            (
                "test",
                test_ps,
                list(range(len(test))),
                [s.key for s in test],
                list(labels),
                test_stats,
            ),
        ):
            base_s, roi_s = (
                (scores["base"][0], scores["roi"][0])
                if kind == "calibration"
                else (scores["base"][1], scores["roi"][1])
            )
            for i in range(len(rows_idx)):
                r, c = divmod(int(np.argmax(ps[i])), grid[1])
                defect = None
                if kind == "test" and labs[i] == 1:
                    defect = inside_fraction(masks[i], roi)
                result.rows.append(
                    ImageRow(
                        category=category,
                        seed=seed,
                        set=kind,
                        image=keys[i],
                        label=int(labs[i]),
                        score_base=float(base_s[i]),
                        score_roi=float(roi_s[i]),
                        argmax_r=r,
                        argmax_c=c,
                        argmax_in_roi=bool(roi_patch[r, c] > 0),
                        brightness=stats[i][0],
                        fg_cx=stats[i][1],
                        fg_cy=stats[i][2],
                        fg_area=stats[i][3],
                        defect_inside_roi=defect,
                    )
                )
        log.info(
            "roi_seed_done",
            extra={
                "category": category,
                "seed": seed,
                "roi_coverage": round(float(roi.mean()), 3),
                **{
                    f"{v}_{k}": round(val, 4)
                    for v, m in metrics_by.items()
                    for k, val in m.items()
                    if k.startswith(("frr", "escape", "image_auroc"))
                },
            },
        )
        del scorer
        if device.type == "mps":  # pragma: no cover - machine dependent
            torch.mps.empty_cache()
    for v in VARIANTS:
        result.outcomes[v] = CategoryOutcome(
            category=category,
            n_train_good=len(train_good),
            n_fit=len(first.fit),
            n_cal=len(first.calibration),
            test_keys=[s.key for s in test],
            test_labels=labels,
            seeds=per[v],
        )
    del train_store, test_store
    return result


def _matrices(co: CategoryOutcome, alpha: float) -> tuple[npt.NDArray[np.bool_], ...]:
    scores = np.stack([s.test_scores for s in co.seeds], axis=1)
    thr = np.array([s.thresholds[alpha].threshold for s in co.seeds])
    rejected = scores > thr[None, :]
    return rejected[co.test_labels == 0], ~rejected[co.test_labels == 1]


def paired_summary(
    base: Sequence[CategoryOutcome],
    roi: Sequence[CategoryOutcome],
    alphas: Sequence[float],
    n_boot: int,
    seed: int = 0,
) -> dict[str, Any]:
    """ROI minus baseline, pooled, with cluster-bootstrap intervals over test images."""
    out: dict[str, Any] = {}
    for a in alphas:
        tag = alpha_tag(a)
        diffs_frr, diffs_esc = [], []
        for b, r in zip(base, roi, strict=True):
            bf, be = _matrices(b, a)
            rf, re_ = _matrices(r, a)
            diffs_frr.append(rf.astype(float) - bf.astype(float))
            diffs_esc.append(re_.astype(float) - be.astype(float))
        out[f"alpha_{tag}"] = {
            "frr_micro_diff": pooled_rate_interval(diffs_frr, n_boot, seed).to_dict(),
            "escape_micro_diff": pooled_rate_interval(diffs_esc, n_boot, seed).to_dict(),
            "escape_macro_diff": pooled_rate_interval(
                diffs_esc, n_boot, seed, weighting="macro"
            ).to_dict(),
        }
    rng_seed = seed
    boots = []
    ests = []
    for b, r in zip(base, roi, strict=True):
        sb = np.stack([s.test_scores for s in b.seeds], axis=1)
        sr = np.stack([s.test_scores for s in r.seeds], axis=1)
        eb, bb = auroc_bootstrap(b.test_labels, sb, n_boot=n_boot, seed=rng_seed)
        er, br = auroc_bootstrap(r.test_labels, sr, n_boot=n_boot, seed=rng_seed)  # same draws
        ests.append(er - eb)
        boots.append(br - bb)
        rng_seed += 1
    mean_boot = np.mean(np.stack(boots), axis=0)
    lo, hi = np.percentile(mean_boot, [2.5, 97.5])
    out["image_auroc_mean_diff"] = {
        "estimate": float(np.mean(ests)),
        "ci_low": float(lo),
        "ci_high": float(hi),
    }
    pro = [
        np.mean([s.metrics["au_pro"] for s in r.seeds])
        - np.mean([s.metrics["au_pro"] for s in b.seeds])
        for b, r in zip(base, roi, strict=True)
    ]
    out["au_pro_mean_diff"] = float(np.mean(pro))
    return out


def adoption_decision(paired: Mapping[str, Any], roi_overall: Mapping[str, Any]) -> dict[str, Any]:
    """The pre-registered criterion of EXP-004, evaluated on the results."""
    esc1 = paired["alpha_a01"]["escape_micro_diff"]
    esc5 = paired["alpha_a05"]["escape_micro_diff"]
    checks = {
        "primary_escape_a01_falls": esc1["ci_high"] < 0.0,
        "guard1_escape_a05_not_up_1pt": esc5["ci_high"] <= 0.01,
        "guard2_frr_a01_within_budget": roi_overall["alpha_a01"]["frr_micro"]["ci_low"] <= 0.01,
        "guard2_frr_a05_within_budget": roi_overall["alpha_a05"]["frr_micro"]["ci_low"] <= 0.05,
        "guard3_auroc_drop_le_half_point": paired["image_auroc_mean_diff"]["estimate"] >= -0.005,
    }
    return {"checks": checks, "adopt": all(checks.values())}


def boundary_cost(rows: Sequence[ImageRow], results: Mapping[str, Any]) -> dict[str, Any]:
    """Escape rates at alpha 1 % for defects fully inside the ROI against the rest."""
    thr: dict[tuple[str, int, str], float] = {}
    for rec in results["per_seed"]:
        for v in VARIANTS:
            thr[(rec["category"], rec["seed"], v)] = rec[v]["thresholds"]["0.01"]["threshold"]
    out: dict[str, Any] = {}

    def inside(f: float) -> bool:
        return f >= 1.0

    def partly_outside(f: float) -> bool:
        return f < 1.0

    for name, keep in (("inside", inside), ("partly_outside", partly_outside)):
        sel = [
            r
            for r in rows
            if r.set == "test"
            and r.label == 1
            and r.defect_inside_roi is not None
            and keep(r.defect_inside_roi)
        ]
        entry: dict[str, Any] = {"n_image_seed_pairs": len(sel)}
        for v in VARIANTS:
            esc = [getattr(r, f"score_{v}") <= thr[(r.category, r.seed, v)] for r in sel]
            entry[f"escape_a01_{v}"] = float(np.mean(esc)) if esc else None
        out[name] = entry
    return out


def write_rows(path: Path, rows: Sequence[ImageRow]) -> None:
    """Per-image scores and diagnostics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(ImageRow.__dataclass_fields__)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for r in rows:
            vals = []
            for f in fields:
                x = getattr(r, f)
                if isinstance(x, float):
                    vals.append(f"{x:.9g}")
                elif x is None:
                    vals.append("")
                else:
                    vals.append(str(int(x)) if isinstance(x, bool) else str(x))
            writer.writerow(vals)


def run_roi_experiment(
    *,
    categories: Sequence[str],
    seeds: Sequence[int],
    out_json: Path,
    scores_csv: Path,
    data_root: Path,
    split_csv: Path,
    data_fingerprint: Mapping[str, str] | None,
    command: str,
    coreset_ratio: float = 0.10,
    image_size: int = 256,
    device_name: str = "auto",
    tracking: bool = True,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    n_boot: int = 2000,
    alphas: Sequence[float] = (0.01, 0.05),
    roi_cfg: RoiConfig | None = None,
    min_cal: int = 100,
    cache_dir: Path | None = None,
    embedder: PatchEmbedder | None = None,
    samples: Sequence[Sample] | None = None,
) -> dict[str, Any]:
    """Run EXP-004 end to end."""
    start = time.perf_counter()
    roi_cfg = roi_cfg or RoiConfig()
    code_version = git_sha()
    catalogue = list(samples) if samples is not None else load_catalogue(split_csv)
    device = select_device(device_name)
    model = (embedder or PatchEmbedder(WideResNetTrunk(pretrained=True))).to(device).eval()
    pc = PatchCoreConfig(image_size=image_size, coreset_ratio=coreset_ratio)
    tracker = Tracker("EXP-004", uri=tracking_uri, enabled=tracking)
    tags = {
        "git_sha": code_version,
        "data_fingerprint": (data_fingerprint or {}).get("combined", "unknown"),
        "pipeline_run_id": current_run_id() or "none",
        "device": device.type,
    }
    results: list[CategoryResult] = []
    for category in categories:
        ckpt = cache_dir / f"{category}.json" if cache_dir else None
        if ckpt is not None and ckpt.exists():
            results.append(_from_checkpoint(json.loads(ckpt.read_text(encoding="utf-8"))))
            continue
        res = evaluate_category_roi(
            category,
            catalogue,
            seeds=seeds,
            pc=pc,
            roi_cfg=roi_cfg,
            alphas=alphas,
            data_root=data_root,
            min_cal=min_cal,
            embedder=model,
            device=device,
            tracker=tracker,
            tags=tags,
        )
        results.append(res)
        if ckpt is not None:
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            ckpt.write_text(json.dumps(_to_checkpoint(res)), encoding="utf-8")
    payload = summarise_roi(
        results,
        alphas=alphas,
        n_boot=n_boot,
        pc=pc,
        roi_cfg=roi_cfg,
        meta=run_metadata(
            experiment="EXP-004",
            command=command,
            seeds=list(seeds),
            data_fingerprint=data_fingerprint,
            wall_time_s=time.perf_counter() - start,
            extra={"device": device.type},
            code_version=code_version,
        ),
        scores_csv=scores_csv,
    )
    write_json(out_json, payload)
    write_rows(scores_csv, [r for res in results for r in res.rows])
    return payload


def summarise_roi(
    results: Sequence[CategoryResult],
    *,
    alphas: Sequence[float],
    n_boot: int,
    pc: PatchCoreConfig,
    roi_cfg: RoiConfig,
    meta: Mapping[str, Any],
    scores_csv: Path,
) -> dict[str, Any]:
    """All summaries of EXP-004 in one results payload."""
    base = [r.outcomes["base"] for r in results]
    roi = [r.outcomes["roi"] for r in results]
    overall = {
        "base": summarise_overall(base, alphas, n_boot),
        "roi": summarise_overall(roi, alphas, n_boot),
    }
    paired = paired_summary(base, roi, alphas, n_boot)
    per_seed = []
    for res in results:
        for i, s in enumerate(res.outcomes["base"].seeds):
            rec: dict[str, Any] = {
                "category": res.outcomes["base"].category,
                "seed": s.seed,
                "roi_coverage": res.roi_coverage[i],
                "mlflow_run_id": s.mlflow_run_id,
            }
            for v in VARIANTS:
                sv = res.outcomes[v].seeds[i]
                rec[v] = {
                    "metrics": {k: round(val, 6) for k, val in sv.metrics.items()},
                    "thresholds": {str(a): t.to_dict() for a, t in sv.thresholds.items()},
                }
            per_seed.append(rec)
    payload: dict[str, Any] = {
        "meta": dict(meta),
        "config": {
            "patchcore": pc.to_dict(),
            "roi": roi_cfg.to_dict(),
            "alphas": list(alphas),
            "n_boot": n_boot,
            "ci_method": "percentile cluster bootstrap over test images, seeds averaged; paired",
        },
        "categories": [
            {
                "category": res.outcomes["base"].category,
                "roi_coverage_mean": float(np.mean(res.roi_coverage)),
                "base": summarise_category(res.outcomes["base"], alphas, n_boot),
                "roi": summarise_category(res.outcomes["roi"], alphas, n_boot),
            }
            for res in results
        ],
        "overall": overall,
        "paired": paired,
        "decision": adoption_decision(paired, overall["roi"]),
        "per_seed": per_seed,
        "scores_csv": str(scores_csv),
    }
    payload["boundary_cost"] = boundary_cost([r for res in results for r in res.rows], payload)
    return payload


def _to_checkpoint(res: CategoryResult) -> dict[str, Any]:
    from gutteil.runner import outcome_to_dict  # noqa: PLC0415

    return {
        "outcomes": {v: outcome_to_dict(co) for v, co in res.outcomes.items()},
        "roi_coverage": res.roi_coverage,
        "rows": [r.__dict__ for r in res.rows],
    }


def _from_checkpoint(raw: Mapping[str, Any]) -> CategoryResult:
    from gutteil.runner import outcome_from_dict  # noqa: PLC0415

    return CategoryResult(
        outcomes={v: outcome_from_dict(co) for v, co in raw["outcomes"].items()},
        roi_coverage=list(raw["roi_coverage"]),
        rows=[ImageRow(**r) for r in raw["rows"]],
    )
