"""EXP-009: the distilled student, scored and calibrated exactly like the PatchCore baseline.

For every seed the student trained on that seed's fit images replaces WideResNet-50 as the
patch embedder; everything after the embedder is the PatchCore code of EXP-001 and EXP-004
(``gutteil.roi_eval.evaluate_category_roi``): the same fit / calibration / test images, a 10 %
greedy coreset of the fit images' student features, nearest-neighbour patch scores, and from
the same memory bank two variants, without and with the part-region ROI (adopted in EXP-004,
ADR-0021), each with its own split-conformal thresholds at alpha = 1 % and 5 %. The primary
score is ``student_knn_roi``, compared with PatchCore + ROI (EXP-004); ``student_knn`` is
compared with EXP-001.

Two secondary scores are computed on the same images, for the anomaly-score decision:

* ``student_teacher_gap``: per patch, the mean squared difference between the student's output
  and the teacher's standardised features; image score = the largest patch value. It needs the
  teacher at inference time.
* ``teacher_knn``: PatchCore on the teacher's own features (no student), as a reference for
  how much the distillation loses.

The PatchCore baseline is rebuilt from EXP-001's committed per-image scores for the same seeds
(thresholds recomputed and checked against the recorded ones), and every variant is compared
with it image by image (``gutteil.paired``). The stage-1 gate is evaluated in code
(``stage1_gate``) against criteria fixed before the run (docs/experiments/EXP-009-*.md).
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from gutteil.calibration import ConformalThreshold, alpha_tag, split_conformal_threshold
from gutteil.data.contracts import file_sha256
from gutteil.data.splits import DEFAULT_MIN_CAL, make_split
from gutteil.data.visa import Sample, load_image, load_mask
from gutteil.device import synchronize
from gutteil.distill.cache import CategoryCache, open_category
from gutteil.distill.student import StudentNet
from gutteil.distill.teacher import TEACHER_ID, TEACHER_IMAGE_SIZE, DinoTeacher
from gutteil.distill.train import load_student, resolve_device
from gutteil.evaluate import (
    CategoryOutcome,
    SeedOutcome,
    load_catalogue,
    score_store,
    seed_metrics,  # the metric bundle of EXP-001, reused so the definitions are identical
    summarise_category,
    summarise_overall,
)
from gutteil.logs import current_run_id, get_logger
from gutteil.paired import paired_auroc_difference, paired_rate_difference
from gutteil.patchcore import PatchCoreConfig, PatchCoreScorer, build_memory_bank, gaussian_kernel1d
from gutteil.roi import DEFAULT_ROI
from gutteil.roi_eval import evaluate_category_roi
from gutteil.runner import outcome_from_dict, outcome_to_dict, per_seed_records
from gutteil.tracking import Tracker, git_sha, run_metadata, write_json

log = get_logger(__name__)

FloatArray = npt.NDArray[np.float32]
PRIMARY = "student_knn_roi"  # with the part-region ROI adopted in EXP-004 (ADR-0021)
PRIMARY_NO_ROI = "student_knn"
BASELINE_FOR = {
    "student_knn": "patchcore_exp001",
    "student_knn_roi": "patchcore_roi_exp004",
    "student_teacher_gap": "patchcore_exp001",
    "teacher_knn": "patchcore_exp001",
}
ALPHAS = (0.01, 0.05)
GATE_ALPHA = 0.01


@dataclass(frozen=True)
class Student:
    """A trained student with its target standardisation and provenance."""

    seed: int
    model: StudentNet
    target_mean: Tensor
    target_std: Tensor
    checkpoint_sha256: str
    train_summary: dict[str, Any]


def load_students(students_dir: Path, seeds: Sequence[int]) -> dict[int, Student]:
    """Final checkpoints and training summaries written by ``gutteil distill train``."""
    out: dict[int, Student] = {}
    for seed in seeds:
        path = students_dir / f"student-seed{seed}.pt"
        model, raw = load_student(path)
        summary_path = students_dir / f"train-seed{seed}.json"
        summary = (
            json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        )
        out[seed] = Student(
            seed, model, raw["target_mean"], raw["target_std"], file_sha256(path), summary
        )
    return out


def merge_seeds(parts: Sequence[CategoryOutcome]) -> CategoryOutcome:
    """Combine single-seed outcomes of one category (same test images) into one outcome."""
    first = parts[0]
    for p in parts[1:]:
        if p.category != first.category or p.test_keys != first.test_keys:
            raise ValueError("only outcomes of the same category and test images can be merged")
    return replace(first, seeds=[s for p in parts for s in p.seeds])


def smooth_map(patch_scores: Tensor, image_size: int, sigma: float = 4.0) -> Tensor:
    """(B, h, w) patch scores -> (B, S, S) map: bilinear upsampling and a Gaussian blur.

    The same post-processing as ``PatchCoreScorer.anomaly_map``.
    """
    kernel = gaussian_kernel1d(sigma).to(patch_scores.device)
    x = F.interpolate(
        patch_scores.unsqueeze(1),
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )
    r = (kernel.numel() - 1) // 2
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), kernel.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), kernel.view(1, 1, -1, 1))
    return x.squeeze(1)


@torch.no_grad()
def gap_scores(
    student: Student,
    images: npt.NDArray[np.uint8],
    teacher_feats: npt.NDArray[np.float16],
    device: torch.device,
    image_size: int,
    with_maps: bool,
    batch_size: int = 16,
) -> tuple[FloatArray, FloatArray | None]:
    """Student-teacher gap: image scores and (optionally) smoothed maps.

    ``images`` are (n, S, S, 3) uint8 student inputs, ``teacher_feats`` the matching
    (n, C, h, w) teacher features; the gap is the channel mean of the squared difference
    between the student output and the standardised teacher features.
    """
    model = student.model.to(device).eval()
    mean = student.target_mean.to(device).view(1, -1, 1, 1)
    std = student.target_std.to(device).view(1, -1, 1, 1)
    scores: list[FloatArray] = []
    maps: list[FloatArray] = []
    for start in range(0, len(images), batch_size):
        x = torch.from_numpy(images[start : start + batch_size]).to(device)
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        t = torch.from_numpy(teacher_feats[start : start + batch_size]).to(device).float()
        gap = ((model(x) - (t - mean) / std) ** 2).mean(dim=1)
        scores.append(gap.flatten(1).max(dim=1).values.cpu().numpy().astype(np.float32))
        if with_maps:
            maps.append(smooth_map(gap, image_size).cpu().numpy().astype(np.float32))
    return np.concatenate(scores), (np.concatenate(maps) if with_maps else None)


@torch.no_grad()
def teacher_features(
    teacher: DinoTeacher,
    root: Path,
    samples: Sequence[Sample],
    device: torch.device,
    pool: ThreadPoolExecutor,
    size: int = TEACHER_IMAGE_SIZE,
    batch_size: int = 16,
) -> npt.NDArray[np.float16]:
    """Teacher features (n, C, h, w) float16 of images at the teacher's input size."""
    out: list[npt.NDArray[np.float16]] = []
    for start in range(0, len(samples), batch_size):
        batch = list(
            pool.map(
                lambda s: load_image(root, s, size),
                samples[start : start + batch_size],
            )
        )
        x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float().div_(255.0).to(device)
        out.append(teacher(x).half().cpu().numpy())
    return np.concatenate(out)


def _thresholds(cal_scores: FloatArray, alphas: Sequence[float]) -> dict[float, ConformalThreshold]:
    return {a: split_conformal_threshold(cal_scores, a) for a in alphas}


def _outcome(
    category: str,
    split_sizes: tuple[int, int, int],
    test: Sequence[Sample],
    labels: npt.NDArray[np.int64],
    seed_outcome: SeedOutcome,
) -> CategoryOutcome:
    n_train, n_fit, n_cal = split_sizes
    return CategoryOutcome(
        category=category,
        n_train_good=n_train,
        n_fit=n_fit,
        n_cal=n_cal,
        test_keys=[s.key for s in test],
        test_labels=labels,
        seeds=[seed_outcome],
    )


def _checkpointed(path: Path, compute: Any, *args: Any, **kwargs: Any) -> CategoryOutcome:
    """Load a finished (variant, category, seed) outcome, or compute and store it."""
    if path.exists():
        log.info("outcome_resumed", extra={"path": path.name})
        return outcome_from_dict(json.loads(path.read_text(encoding="utf-8")))
    outcome: CategoryOutcome = compute(*args, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(outcome_to_dict(outcome)), encoding="utf-8")
    return outcome


def _student_knn(
    path: Path,
    category: str,
    catalogue: Sequence[Sample],
    seed: int,
    pc: PatchCoreConfig,
    alphas: Sequence[float],
    data_root: Path,
    min_cal: int,
    model: torch.nn.Module,
    device: torch.device,
    tracker: Tracker,
    tags: Mapping[str, str],
) -> tuple[dict[str, CategoryOutcome], float]:
    """kNN on student features without and with the part-region ROI, from one memory bank.

    EXP-004's evaluator with the student as the embedder: the ROI comes from this seed's fit
    images (``gutteil.roi``, the pre-registered settings) and multiplies the patch scores; each
    variant gets its own conformal thresholds. Returns the outcomes and the ROI's image share.
    """
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        log.info("outcome_resumed", extra={"path": path.name})
        return {v: outcome_from_dict(raw[v]) for v in ("base", "roi")}, raw["roi_coverage"]
    res = evaluate_category_roi(
        category,
        catalogue,
        seeds=(seed,),
        pc=pc,
        roi_cfg=DEFAULT_ROI,
        alphas=alphas,
        data_root=data_root,
        min_cal=min_cal,
        embedder=model,
        device=device,
        tracker=tracker,
        tags=tags,
    )
    coverage = float(res.roi_coverage[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = {v: outcome_to_dict(res.outcomes[v]) for v in ("base", "roi")}
    path.write_text(json.dumps({**raw, "roi_coverage": coverage}), encoding="utf-8")
    return dict(res.outcomes), coverage


@dataclass
class _CategoryData:
    """Images, masks and teacher features of one category, shared by seeds and variants."""

    category: str
    cache: CategoryCache
    test: list[Sample]
    labels: npt.NDArray[np.int64]
    masks: npt.NDArray[np.bool_]
    test_images: npt.NDArray[np.uint8]
    test_teacher: npt.NDArray[np.float16]
    image_size: int


def _gap_outcome(
    data: _CategoryData,
    split: Any,
    student: Student,
    device: torch.device,
    tracker: Tracker,
    tags: Mapping[str, str],
    alphas: Sequence[float] = ALPHAS,
) -> CategoryOutcome:
    row_of = data.cache.row_of()
    cal_rows = [row_of[s.key] for s in split.calibration]
    t0 = time.perf_counter()
    cal_scores, _ = gap_scores(
        student,
        data.cache.images.read(cal_rows),
        data.cache.teacher.read(cal_rows),
        device,
        data.image_size,
        with_maps=False,
    )
    test_scores, maps = gap_scores(
        student, data.test_images, data.test_teacher, device, data.image_size, with_maps=True
    )
    assert maps is not None
    synchronize(device)
    thresholds = _thresholds(cal_scores, alphas)
    m = seed_metrics(data.labels, test_scores, data.masks, maps, thresholds)
    with tracker.run(
        f"{data.category}-seed{student.seed}-gap",
        {"variant": "student_teacher_gap", "category": data.category, "seed": student.seed},
        tags,
    ) as run:
        run.log_metrics(m)
    so = SeedOutcome(
        seed=student.seed,
        bank_size=0,
        cal_keys=[s.key for s in split.calibration],
        cal_scores=cal_scores,
        test_scores=test_scores,
        thresholds=thresholds,
        metrics={**m, "bank_size": 0.0},
        mlflow_run_id=run.run_id,
        timings_s={"score_s": round(time.perf_counter() - t0, 2)},
    )
    n_train = len(data.cache.keys)
    return _outcome(
        data.category, (n_train, len(split.fit), len(split.calibration)), data.test, data.labels, so
    )


def _teacher_knn_outcome(
    data: _CategoryData,
    split: Any,
    seed: int,
    coreset_ratio: float,
    device: torch.device,
    tracker: Tracker,
    tags: Mapping[str, str],
    alphas: Sequence[float] = ALPHAS,
) -> CategoryOutcome:
    row_of = data.cache.row_of()
    n = len(data.cache.keys)
    feats = data.cache.teacher.read(range(n))  # (n, C, h, w) float16
    c, h, w = feats.shape[1:]
    store = torch.from_numpy(feats).permute(0, 2, 3, 1).reshape(n, h * w, c)
    del feats
    fit_rows = [row_of[s.key] for s in split.fit]
    cal_rows = [row_of[s.key] for s in split.calibration]
    t0 = time.perf_counter()
    bank = build_memory_bank(
        store, fit_rows, coreset_ratio=coreset_ratio, projection_dim=128, seed=seed, device=device
    )
    scorer = PatchCoreScorer(bank, data.image_size, 4.0, 1).to(device)
    bank_size = int(bank.shape[0])
    del bank
    cal_scores, _ = score_store(scorer, store, cal_rows, (h, w), device, with_maps=False)
    del store
    tf = data.test_teacher
    test_store = torch.from_numpy(tf).permute(0, 2, 3, 1).reshape(tf.shape[0], h * w, c)
    test_scores, maps = score_store(scorer, test_store, None, (h, w), device, with_maps=True)
    assert maps is not None
    synchronize(device)
    thresholds = _thresholds(cal_scores, alphas)
    m = seed_metrics(data.labels, test_scores, data.masks, maps, thresholds)
    m["bank_size"] = float(bank_size)
    with tracker.run(
        f"{data.category}-seed{seed}-teacher-knn",
        {"variant": "teacher_knn", "category": data.category, "seed": seed},
        tags,
    ) as run:
        run.log_metrics(m)
    so = SeedOutcome(
        seed=seed,
        bank_size=bank_size,
        cal_keys=[s.key for s in split.calibration],
        cal_scores=cal_scores,
        test_scores=test_scores,
        thresholds=thresholds,
        metrics=m,
        mlflow_run_id=run.run_id,
        timings_s={"bank_and_score_s": round(time.perf_counter() - t0, 2)},
    )
    del scorer
    return _outcome(
        data.category, (n, len(split.fit), len(split.calibration)), data.test, data.labels, so
    )


def baseline_outcomes(
    baseline_json: Path,
    scores_csv: Path,
    categories: Sequence[str],
    seeds: Sequence[int],
    alphas: Sequence[float] = ALPHAS,
    variant: str | None = None,
) -> dict[str, CategoryOutcome]:
    """PatchCore outcomes for ``seeds``, rebuilt from a committed run's per-image scores.

    ``variant`` is ``None`` for EXP-001's format (one ``score`` column) or the name of one of
    EXP-004's variants (``"base"`` or ``"roi"``; columns ``score_base`` and ``score_roi``).
    Thresholds are recomputed from the stored calibration scores and must equal the ones the
    run recorded; the literature metrics come from the results file.
    """
    meta = json.loads(baseline_json.read_text(encoding="utf-8"))
    run = meta["meta"]["experiment"]
    per_seed = {(r["category"], r["seed"]): r for r in meta["per_seed"]}
    cats = {m["category"]: m for m in meta["categories"]}
    column = "score" if variant is None else f"score_{variant}"
    rows: dict[tuple[str, int, str], list[tuple[str, int, float]]] = {}
    with scores_csv.open(newline="", encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            key = (r["category"], int(r["seed"]), r["set"])
            rows.setdefault(key, []).append((r["image"], int(r["label"]), float(r[column])))
    out: dict[str, CategoryOutcome] = {}
    for c in categories:
        seed_outcomes = []
        test_keys: list[str] = []
        labels = np.zeros(0, dtype=np.int64)
        for s in seeds:
            cal = rows[(c, s, "calibration")]
            test = rows[(c, s, "test")]
            cal_scores = np.array([x[2] for x in cal], dtype=np.float32)
            thresholds = _thresholds(cal_scores, alphas)
            rec = per_seed[(c, s)] if variant is None else per_seed[(c, s)][variant]
            for a, th in thresholds.items():
                if abs(th.threshold - rec["thresholds"][str(a)]["threshold"]) > 1e-5:
                    raise ValueError(f"{c} seed {s}: recomputed {run} threshold differs")
            if test_keys and [x[0] for x in test] != test_keys:
                raise ValueError(f"{c}: {run} test order differs between seeds")
            test_keys = [x[0] for x in test]
            labels = np.array([x[1] for x in test], dtype=np.int64)
            m = dict(rec["metrics"])
            seed_outcomes.append(
                SeedOutcome(
                    seed=s,
                    bank_size=int(m["bank_size"]),
                    cal_keys=[x[0] for x in cal],
                    cal_scores=cal_scores,
                    test_scores=np.array([x[2] for x in test], dtype=np.float32),
                    thresholds=thresholds,
                    metrics=m,
                    mlflow_run_id=per_seed[(c, s)]["mlflow_run_id"],
                    timings_s={},
                )
            )
        info = cats[c] if variant is None else cats[c][variant]
        out[c] = CategoryOutcome(
            category=c,
            n_train_good=info["n_train_good"],
            n_fit=info["n_fit"],
            n_cal=info["n_cal"],
            test_keys=test_keys,
            test_labels=labels,
            seeds=seed_outcomes,
        )
    return out


def _aligned(student: CategoryOutcome, base: CategoryOutcome) -> npt.NDArray[np.int64]:
    """Row index into ``base`` for every test image of ``student`` (same images required)."""
    pos = {k: i for i, k in enumerate(base.test_keys)}
    if set(pos) != set(student.test_keys):
        raise ValueError(f"{student.category}: the two runs scored different test images")
    return np.array([pos[k] for k in student.test_keys], dtype=np.int64)


def compare_with_baseline(
    variant: Mapping[str, CategoryOutcome],
    baseline: Mapping[str, CategoryOutcome],
    n_boot: int,
    alphas: Sequence[float] = ALPHAS,
) -> dict[str, Any]:
    """Paired differences variant - baseline: pooled and per-category rates, image AUROC."""
    cats = list(variant)
    seeds = {s.seed for co in variant.values() for s in co.seeds}
    out: dict[str, Any] = {"baseline_seeds": sorted(seeds), "per_category": {}}
    labels, a_scores, b_scores = [], [], []
    for alpha in alphas:
        tag = alpha_tag(alpha)
        frr_a, frr_b, esc_a, esc_b = [], [], [], []
        for c in cats:
            co, base = variant[c], baseline[c]
            idx = _aligned(co, base)
            base_seeds = [s for s in base.seeds if s.seed in seeds]
            rej_a = np.stack(
                [s.test_scores > s.thresholds[alpha].threshold for s in co.seeds], axis=1
            )
            rej_b = np.stack(
                [s.test_scores[idx] > s.thresholds[alpha].threshold for s in base_seeds], axis=1
            )
            good, bad = co.test_labels == 0, co.test_labels == 1
            frr_a.append(rej_a[good])
            frr_b.append(rej_b[good])
            esc_a.append(~rej_a[bad])
            esc_b.append(~rej_b[bad])
            per = out["per_category"].setdefault(c, {})
            per[f"alpha_{tag}"] = {
                "frr_diff": paired_rate_difference([rej_a[good]], [rej_b[good]], n_boot).to_dict(),
                "escape_diff": paired_rate_difference(
                    [~rej_a[bad]], [~rej_b[bad]], n_boot
                ).to_dict(),
            }
            if alpha == alphas[0]:
                labels.append(co.test_labels)
                a_scores.append(np.stack([s.test_scores for s in co.seeds], axis=1))
                b_scores.append(np.stack([s.test_scores[idx] for s in base_seeds], axis=1))
        out[f"alpha_{tag}"] = {
            "frr_diff_micro": paired_rate_difference(frr_a, frr_b, n_boot).to_dict(),
            "escape_diff_micro": paired_rate_difference(esc_a, esc_b, n_boot).to_dict(),
        }
    auc = paired_auroc_difference(labels, a_scores, b_scores, n_boot=n_boot)
    out["image_auroc_mean_diff"] = auc.mean_difference.to_dict()
    for c, a, b, d in zip(cats, auc.a, auc.b, auc.differences, strict=True):
        out["per_category"][c]["image_auroc"] = {"variant": a, "baseline": b, "diff": d.to_dict()}
    return out


def stage1_gate(
    variant_overall: Mapping[str, Any],
    exp001_overall: Mapping[str, Any],
    latency: Mapping[str, Any] | None,
    alpha: float = GATE_ALPHA,
) -> dict[str, Any]:
    """The pre-registered stage-1 gate for the student (see the EXP-009 record).

    1. ``escape``: the student's pooled escape rate at alpha lies at or below the upper end of
       EXP-001's pooled escape interval (three seeds) at the same alpha.
    2. ``frr``: the student's pooled false-reject interval at alpha reaches down to alpha.
    3. ``latency``: the student graph's ONNX Runtime FP32 p50 is below the PatchCore graph's
       with the same memory-bank ratio, measured in the same session.
    """
    tag = alpha_tag(alpha)
    esc = variant_overall[f"alpha_{tag}"]["escape_micro"]
    frr = variant_overall[f"alpha_{tag}"]["frr_micro"]
    base_esc = exp001_overall[f"alpha_{tag}"]["escape_micro"]
    checks: dict[str, Any] = {
        "escape": {
            "student": esc["estimate"],
            "limit": base_esc["ci_high"],
            "passed": bool(esc["estimate"] <= base_esc["ci_high"]),
        },
        "frr": {
            "student_ci_low": frr["ci_low"],
            "alpha": alpha,
            "passed": bool(frr["ci_low"] <= alpha),
        },
    }
    if latency is not None:
        ratio = latency["gate_coreset_ratio"]
        s = latency["graphs"][f"student-{ratio}"]["variants"]["onnx_fp32"]["latency"]["p50_ms"]
        p = latency["graphs"][f"patchcore-{ratio}"]["variants"]["onnx_fp32"]["latency"]["p50_ms"]
        checks["latency"] = {
            "coreset_ratio": ratio,
            "student_p50_ms": s,
            "patchcore_p50_ms": p,
            "passed": bool(s < p),
        }
    else:
        checks["latency"] = {"passed": None, "note": "no latency results given"}
    verdicts = [c["passed"] for c in checks.values()]
    return {
        "alpha": alpha,
        "checks": checks,
        "passed": None if None in verdicts else all(verdicts),
    }


def write_variant_scores(path: Path, variants: Mapping[str, Sequence[CategoryOutcome]]) -> None:
    """Per-image calibration and test scores of every variant and seed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["variant", "category", "seed", "set", "image", "label", "score"])
        for name, outcomes in variants.items():
            for co in outcomes:
                for so in co.seeds:
                    for key, score in zip(so.cal_keys, so.cal_scores, strict=True):
                        writer.writerow(
                            [name, co.category, so.seed, "calibration", key, 0, f"{score:.9g}"]
                        )
                    for key, label, score in zip(
                        co.test_keys, co.test_labels, so.test_scores, strict=True
                    ):
                        writer.writerow(
                            [name, co.category, so.seed, "test", key, int(label), f"{score:.9g}"]
                        )


def _run_hash(parts: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12]


def run_distill_evaluation(
    *,
    experiment: str,
    categories: Sequence[str],
    seeds: Sequence[int],
    students_dir: Path,
    teacher_dir: Path,
    cache_dir: Path,
    data_root: Path,
    split_csv: Path,
    baseline_json: Path,
    baseline_scores: Path,
    out_json: Path,
    scores_csv: Path,
    work_dir: Path,
    data_fingerprint: Mapping[str, str] | None,
    command: str,
    device_name: str = "auto",
    tracking: bool = True,
    n_boot: int = 2000,
    coreset_ratio: float = 0.10,
    teacher_knn_seeds: Sequence[int] = (0,),
    latency_json: Path | None = None,
    samples: Sequence[Sample] | None = None,
    teacher: DinoTeacher | None = None,
    tracking_uri: str | None = None,
    image_size: int = 256,
    teacher_size: int = TEACHER_IMAGE_SIZE,
    min_cal: int = DEFAULT_MIN_CAL,
    alphas: Sequence[float] = ALPHAS,
    gate_alpha: float = GATE_ALPHA,
    roi_baseline_json: Path | None = None,
    roi_baseline_scores: Path | None = None,
) -> dict[str, Any]:
    """Run EXP-009 (or EXP-010 on other hardware) and write its results file.

    With ``roi_baseline_*`` (EXP-004's results and per-image scores) the headline pair is
    student + ROI against PatchCore + ROI; the pair without the ROI is reported as well.
    """
    use_roi = roi_baseline_json is not None and roi_baseline_scores is not None
    start = time.perf_counter()
    code_version = git_sha()
    catalogue = list(samples) if samples is not None else load_catalogue(split_csv)
    device = resolve_device(device_name)
    students = load_students(students_dir, seeds)
    teacher = (teacher or DinoTeacher.from_dir(teacher_dir)).to(device)
    tracker = (
        Tracker(experiment, uri=tracking_uri, enabled=tracking)
        if tracking_uri
        else Tracker(experiment, enabled=tracking)
    )
    fp = (data_fingerprint or {}).get("combined", "unknown")
    tags = {
        "git_sha": code_version,
        "data_fingerprint": fp,
        "pipeline_run_id": current_run_id() or "none",
        "device": device.type,
    }
    pc = PatchCoreConfig(image_size=image_size, coreset_ratio=coreset_ratio)
    variants: dict[str, dict[str, list[CategoryOutcome]]] = {
        "student_knn": {},
        "student_knn_roi": {},
        "student_teacher_gap": {},
        "teacher_knn": {},
    }
    roi_coverage: dict[str, list[float]] = {}
    for category in categories:
        cache = open_category(cache_dir, category)
        split0 = make_split(catalogue, category, seeds[0], min_cal=min_cal)
        test = list(split0.test)
        with ThreadPoolExecutor(6) as pool:
            masks = np.stack(list(pool.map(lambda s: load_mask(data_root, s, image_size), test)))
            test_images = np.stack(
                list(pool.map(lambda s: load_image(data_root, s, image_size), test))
            )
            test_teacher = teacher_features(teacher, data_root, test, device, pool, teacher_size)
        data = _CategoryData(
            category,
            cache,
            test,
            np.array([s.label for s in test], dtype=np.int64),
            masks,
            test_images,
            test_teacher,
            image_size,
        )
        for seed in seeds:
            st = students[seed]
            split = make_split(catalogue, category, seed, min_cal=min_cal)
            key = _run_hash({"student": st.checkpoint_sha256, "coreset": coreset_ratio, "data": fp})
            model = st.model.to(device).eval()
            knn, coverage = _student_knn(
                work_dir / f"student_knn-{category}-seed{seed}-{key}.json",
                category,
                catalogue,
                seed,
                pc,
                alphas,
                data_root,
                min_cal,
                model,
                device,
                tracker,
                tags,
            )
            variants["student_knn"].setdefault(category, []).append(knn["base"])
            variants["student_knn_roi"].setdefault(category, []).append(knn["roi"])
            roi_coverage.setdefault(category, []).append(coverage)
            variants["student_teacher_gap"].setdefault(category, []).append(
                _checkpointed(
                    work_dir / f"gap-{category}-seed{seed}-{key}.json",
                    _gap_outcome,
                    data,
                    split,
                    st,
                    device,
                    tracker,
                    tags,
                    alphas,
                )
            )
            if seed in teacher_knn_seeds:
                tkey = _run_hash({"teacher": TEACHER_ID, "coreset": coreset_ratio, "data": fp})
                variants["teacher_knn"].setdefault(category, []).append(
                    _checkpointed(
                        work_dir / f"teacher_knn-{category}-seed{seed}-{tkey}.json",
                        _teacher_knn_outcome,
                        data,
                        split,
                        seed,
                        coreset_ratio,
                        device,
                        tracker,
                        tags,
                        alphas,
                    )
                )
            if device.type == "mps":  # pragma: no cover - machine dependent
                torch.mps.empty_cache()
        log.info("category_done", extra={"category": category})

    merged = {
        name: {c: merge_seeds(parts) for c, parts in by_cat.items()}
        for name, by_cat in variants.items()
        if by_cat
    }
    baselines = {
        "patchcore_exp001": baseline_outcomes(
            baseline_json, baseline_scores, categories, seeds, alphas
        )
    }
    exp001 = json.loads(baseline_json.read_text(encoding="utf-8"))
    exp004: dict[str, Any] = {}
    if roi_baseline_json is not None and roi_baseline_scores is not None:
        baselines["patchcore_roi_exp004"] = baseline_outcomes(
            roi_baseline_json, roi_baseline_scores, categories, seeds, alphas, variant="roi"
        )
        exp004 = json.loads(roi_baseline_json.read_text(encoding="utf-8"))
    else:
        merged.pop("student_knn_roi", None)
    results: dict[str, Any] = {}
    for name, by_cat in {**merged, **baselines}.items():
        outs = [by_cat[c] for c in categories]
        results[name] = {
            "seeds": sorted({s.seed for co in outs for s in co.seeds}),
            "categories": [summarise_category(co, alphas, n_boot) for co in outs],
            "overall": summarise_overall(outs, alphas, n_boot),
        }
    paired = {
        name: {
            "baseline": BASELINE_FOR[name],
            **compare_with_baseline(by_cat, baselines[BASELINE_FOR[name]], n_boot, alphas),
        }
        for name, by_cat in merged.items()
    }
    latency = (
        json.loads(latency_json.read_text(encoding="utf-8"))
        if latency_json is not None and latency_json.exists()
        else None
    )
    gate_no_roi = stage1_gate(
        results[PRIMARY_NO_ROI]["overall"], exp001["overall"], latency, gate_alpha
    )
    gate_no_roi["comparison"] = "student kNN vs EXP-001 (no ROI), as first pre-registered"
    if use_roi:
        gate = stage1_gate(
            results[PRIMARY]["overall"], exp004["overall"]["roi"], latency, gate_alpha
        )
        gate["comparison"] = "student kNN + ROI vs EXP-004 PatchCore + ROI (amended headline)"
    else:
        gate = gate_no_roi
    write_variant_scores(
        scores_csv, {name: [by_cat[c] for c in categories] for name, by_cat in merged.items()}
    )
    payload: dict[str, Any] = {
        "meta": run_metadata(
            experiment=experiment,
            command=command,
            seeds=list(seeds),
            data_fingerprint=data_fingerprint,
            wall_time_s=time.perf_counter() - start,
            extra={"device": device.type},
            code_version=code_version,
        ),
        "config": {
            "primary_variant": PRIMARY if use_roi else PRIMARY_NO_ROI,
            "roi": DEFAULT_ROI.to_dict() if use_roi else None,
            "roi_baseline": (
                {"results": str(roi_baseline_json), "scores": str(roi_baseline_scores)}
                if use_roi
                else None
            ),
            "teacher": TEACHER_ID,
            "teacher_image_size": teacher_size,
            "student_image_size": image_size,
            "min_cal": min_cal,
            "patchcore": pc.to_dict(),
            "alphas": list(alphas),
            "n_boot": n_boot,
            "teacher_knn_seeds": list(teacher_knn_seeds),
            "baseline": {"results": str(baseline_json), "scores": str(baseline_scores)},
            "ci_method": "percentile cluster bootstrap over test images, seeds averaged",
        },
        "training": {
            str(seed): {
                "checkpoint_sha256": st.checkpoint_sha256,
                **{k: v for k, v in st.train_summary.items() if k != "config"},
                "train_config": st.train_summary.get("config"),
            }
            for seed, st in students.items()
        },
        "variants": results,
        "paired_vs_patchcore": paired,
        "gate": gate,
        "gate_no_roi": gate_no_roi,
        "roi_coverage": roi_coverage,
        "latency_results": str(latency_json) if latency is not None else None,
        "per_seed": {
            name: per_seed_records(list(by_cat.values())) for name, by_cat in merged.items()
        },
        "scores_csv": str(scores_csv),
    }
    write_json(out_json, payload)
    log.info("results_written", extra={"path": str(out_json), "gate": gate["passed"]})
    return payload
