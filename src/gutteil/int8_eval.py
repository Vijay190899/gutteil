"""EXP-006: INT8 against FP32 on all categories and seeds, paired, on the edge pipeline.

For every category and seed the edge model is built as decided in EXP-002 (1 % memory bank;
optionally the part-region ROI of EXP-004 inside the graph), exported to ONNX FP32 and
quantised to INT8 (convolutions only, static, calibrated on 64 fit images). Both graphs score
the same calibration and test images on the CPU; each precision gets its own split-conformal
thresholds. Differences INT8 - FP32 are paired over identical images and reported with
cluster-bootstrap intervals; the stage-2 accuracy gate is evaluated in code.
"""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gutteil.calibration import split_conformal_threshold
from gutteil.data.splits import make_split
from gutteil.data.visa import Sample, load_image, load_mask
from gutteil.device import select_device
from gutteil.edge import cpu_session, export_onnx, quantize_int8, run_session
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
from gutteil.logs import get_logger
from gutteil.patchcore import PatchCoreModel, PatchCoreScorer, build_memory_bank
from gutteil.roi import RoiConfig, category_roi, patch_mask
from gutteil.roi_eval import paired_summary
from gutteil.runner import outcome_from_dict, outcome_to_dict
from gutteil.tracking import git_sha, run_metadata, write_json

log = get_logger(__name__)

PRECISIONS = ("fp32", "int8")


def stage2_accuracy_gate(
    paired: Mapping[str, Any], int8_overall: Mapping[str, Any]
) -> dict[str, Any]:
    """INT8 loses at most 1 point of mean image AUROC and keeps the FRR within budget."""
    checks = {
        "auroc_loss_le_1pt": paired["image_auroc_mean_diff"]["estimate"] >= -0.01,
        "frr_a01_within_budget": int8_overall["alpha_a01"]["frr_micro"]["ci_low"] <= 0.01,
        "frr_a05_within_budget": int8_overall["alpha_a05"]["frr_micro"]["ci_low"] <= 0.05,
    }
    return {"checks": checks, "passed": all(checks.values())}


def _images(
    root: Path, samples: Sequence[Sample], size: int, pool: ThreadPoolExecutor
) -> np.ndarray:
    return np.stack(list(pool.map(lambda s: load_image(root, s, size), samples)))


def evaluate_category_int8(
    category: str,
    catalogue: Sequence[Sample],
    *,
    seeds: Sequence[int],
    coreset_ratio: float,
    image_size: int,
    use_roi: bool,
    roi_cfg: RoiConfig,
    alphas: Sequence[float],
    data_root: Path,
    work_dir: Path,
    n_quant_calibration: int,
    min_cal: int,
    embedder: PatchEmbedder,
    device: torch.device,
) -> tuple[dict[str, CategoryOutcome], list[list[Any]]]:
    """FP32 and INT8 outcomes for every seed of one category, plus per-image rows."""
    per: dict[str, list[SeedOutcome]] = {p: [] for p in PRECISIONS}
    rows: list[list[Any]] = []
    first = None
    test: list[Sample] = []
    labels = np.zeros(0, dtype=np.int64)
    for seed in seeds:
        sp = make_split(catalogue, category, seed, min_cal=min_cal)
        first = first or sp
        test = list(sp.test)
        labels = np.array([s.label for s in test], dtype=np.int64)
        with ThreadPoolExecutor(6) as pool:
            fit_imgs = _images(data_root, list(sp.fit), image_size, pool)
            cal_imgs = _images(data_root, list(sp.calibration), image_size, pool)
            test_imgs = _images(data_root, test, image_size, pool)
            masks = np.stack(list(pool.map(lambda s: load_mask(data_root, s, image_size), test)))
        emb_dev = embedder.to(device)
        store, grid = embed_arrays(emb_dev, fit_imgs, 16, device)
        bank = build_memory_bank(
            store,
            range(store.shape[0]),
            coreset_ratio=coreset_ratio,
            projection_dim=128,
            seed=seed,
            device=device,
        )
        del store
        roi = None
        if use_roi:
            roi = torch.from_numpy(patch_mask(category_roi(list(fit_imgs), roi_cfg), grid))
        model = PatchCoreModel(embedder, PatchCoreScorer(bank, image_size, roi=roi)).eval()
        stem = f"{category}-s{seed}"
        fp32_path = export_onnx(model, work_dir / f"{stem}-fp32.onnx", image_size)

        def to_float(arr: np.ndarray) -> list[np.ndarray]:
            return [(a.astype(np.float32) / 255.0).transpose(2, 0, 1).copy() for a in arr]

        q_imgs = to_float(fit_imgs[:n_quant_calibration])
        int8_path = quantize_int8(fp32_path, work_dir / f"{stem}-int8.onnx", q_imgs, ["Conv"])
        cal_f, test_f = to_float(cal_imgs), to_float(test_imgs)
        scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for prec, path in (("fp32", fp32_path), ("int8", int8_path)):
            sess = cpu_session(path)
            c_s, _ = run_session(sess, cal_f)
            t_s, t_maps = run_session(sess, test_f)
            thresholds = {a: split_conformal_threshold(c_s, a) for a in alphas}
            m = seed_metrics(labels, t_s, masks, t_maps, thresholds)
            m["bank_size"] = float(bank.shape[0])
            per[prec].append(
                SeedOutcome(
                    seed=seed,
                    bank_size=int(bank.shape[0]),
                    cal_keys=[s.key for s in sp.calibration],
                    cal_scores=c_s,
                    test_scores=t_s,
                    thresholds=thresholds,
                    metrics=m,
                    mlflow_run_id=None,
                    timings_s={},
                )
            )
            scores[prec] = (c_s, t_s)
            del sess, t_maps
        for kind, keys, labs, idx in (
            ("calibration", [s.key for s in sp.calibration], [0] * len(cal_f), 0),
            ("test", [s.key for s in test], list(labels), 1),
        ):
            for i, key in enumerate(keys):
                rows.append(
                    [
                        category,
                        seed,
                        kind,
                        key,
                        int(labs[i]),
                        f"{scores['fp32'][idx][i]:.9g}",
                        f"{scores['int8'][idx][i]:.9g}",
                    ]
                )
        for path in (fp32_path, int8_path):
            path.unlink(missing_ok=True)
        for extra in work_dir.glob(f"{stem}-fp32-pre.onnx*"):
            extra.unlink()
        log.info(
            "int8_seed_done",
            extra={
                "category": category,
                "seed": seed,
                **{
                    f"{p}_{k}": round(per[p][-1].metrics[k], 4)
                    for p in PRECISIONS
                    for k in ("image_auroc", "frr_a01", "escape_a01", "frr_a05", "escape_a05")
                },
            },
        )
        model.cpu()
        if device.type == "mps":  # pragma: no cover - machine dependent
            torch.mps.empty_cache()
    assert first is not None
    outcomes = {
        p: CategoryOutcome(
            category=category,
            n_train_good=len(first.fit) + len(first.calibration),
            n_fit=len(first.fit),
            n_cal=len(first.calibration),
            test_keys=[s.key for s in test],
            test_labels=labels,
            seeds=per[p],
        )
        for p in PRECISIONS
    }
    return outcomes, rows


def run_int8_accuracy(
    *,
    categories: Sequence[str],
    seeds: Sequence[int],
    use_roi: bool,
    data_root: Path,
    split_csv: Path,
    work_dir: Path,
    out_json: Path,
    scores_csv: Path,
    data_fingerprint: Mapping[str, str] | None,
    command: str,
    coreset_ratio: float = 0.01,
    image_size: int = 256,
    n_boot: int = 2000,
    alphas: Sequence[float] = (0.01, 0.05),
    n_quant_calibration: int = 64,
    min_cal: int = 100,
    cache_dir: Path | None = None,
    embedder: PatchEmbedder | None = None,
    samples: Sequence[Sample] | None = None,
) -> dict[str, Any]:
    """Run EXP-006 end to end."""
    start = time.perf_counter()
    code_version = git_sha()
    roi_cfg = RoiConfig()
    catalogue = list(samples) if samples is not None else load_catalogue(split_csv)
    device = select_device("auto")
    emb = (embedder or PatchEmbedder(WideResNetTrunk(pretrained=True))).eval()
    work_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, list[CategoryOutcome]] = {p: [] for p in PRECISIONS}
    all_rows: list[list[Any]] = []
    for category in categories:
        ckpt = cache_dir / f"{category}-roi{int(use_roi)}.json" if cache_dir else None
        if ckpt is not None and ckpt.exists():
            raw = json.loads(ckpt.read_text(encoding="utf-8"))
            for p in PRECISIONS:
                results[p].append(outcome_from_dict(raw["outcomes"][p]))
            all_rows.extend(raw["rows"])
            continue
        outcomes, rows = evaluate_category_int8(
            category,
            catalogue,
            seeds=seeds,
            coreset_ratio=coreset_ratio,
            image_size=image_size,
            use_roi=use_roi,
            roi_cfg=roi_cfg,
            alphas=alphas,
            data_root=data_root,
            work_dir=work_dir,
            n_quant_calibration=n_quant_calibration,
            min_cal=min_cal,
            embedder=emb,
            device=device,
        )
        for p in PRECISIONS:
            results[p].append(outcomes[p])
        all_rows.extend(rows)
        if ckpt is not None:
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            ckpt.write_text(
                json.dumps(
                    {"outcomes": {p: outcome_to_dict(o) for p, o in outcomes.items()}, "rows": rows}
                ),
                encoding="utf-8",
            )
    overall = {p: summarise_overall(results[p], alphas, n_boot) for p in PRECISIONS}
    paired = paired_summary(results["fp32"], results["int8"], alphas, n_boot)
    payload: dict[str, Any] = {
        "meta": run_metadata(
            experiment="EXP-006",
            command=command,
            seeds=list(seeds),
            data_fingerprint=data_fingerprint,
            wall_time_s=time.perf_counter() - start,
            extra={"device_bank": device.type, "device_inference": "cpu (ONNX Runtime)"},
            code_version=code_version,
        ),
        "config": {
            "coreset_ratio": coreset_ratio,
            "image_size": image_size,
            "roi": use_roi,
            "roi_config": roi_cfg.to_dict() if use_roi else None,
            "quantisation": "ORT static QDQ, Conv only, per-channel int8 weights, int8 "
            f"activations, min-max calibration on {n_quant_calibration} fit images",
            "alphas": list(alphas),
            "n_boot": n_boot,
        },
        "categories": [
            {
                "category": f.category,
                "fp32": summarise_category(f, alphas, n_boot),
                "int8": summarise_category(i, alphas, n_boot),
            }
            for f, i in zip(results["fp32"], results["int8"], strict=True)
        ],
        "overall": overall,
        "paired_int8_minus_fp32": paired,
        "stage2_gate": stage2_accuracy_gate(paired, overall["int8"]),
        "scores_csv": str(scores_csv),
    }
    write_json(out_json, payload)
    scores_csv.parent.mkdir(parents=True, exist_ok=True)
    with scores_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["category", "seed", "set", "image", "label", "score_fp32", "score_int8"])
        writer.writerows(all_rows)
    return payload
