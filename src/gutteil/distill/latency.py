"""EXP-009 latency: the student graph against the PatchCore graph, same machine, same session.

Both graphs are built the same way (``PatchCoreModel``: embedder -> nearest-neighbour distances
to a coreset memory bank stored in the graph -> part-region ROI mask (EXP-004) -> score and
map), from the same fit images of
the same category and seed, at the same bank ratios; only the embedder differs (the trained
student, 384-d features, or WideResNet-50, 1,024-d). Each graph is exported to ONNX (FP32) and
statically quantised (INT8 convolutions, calibrated on 64 fit images, as in EXP-002), timed at
batch 1 on ONNX Runtime's CPU provider, and scored on the full test split with a threshold
recalibrated for that precision on the calibration images.

The teacher (DINOv2 ViT-S/14 at 448 px) is timed alone: a student-teacher gap score would need
it on the station for every part.

Laptop numbers, not edge numbers: TensorRT, OpenVINO, Jetson and Raspberry Pi are not run.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnx
import onnxruntime as ort
import torch
from torch import nn

from gutteil.data.splits import DEFAULT_MIN_CAL, make_split
from gutteil.data.visa import Sample, load_image, load_mask
from gutteil.device import select_device
from gutteil.distill.teacher import TEACHER_ID, TEACHER_IMAGE_SIZE, DinoTeacher
from gutteil.distill.train import load_student
from gutteil.edge import (
    LAPTOP_NOTE,
    accuracy_block,
    cpu_session,
    export_onnx,
    latency_ms,
    quantize_int8,
    run_session,
)
from gutteil.errors import ExportMismatchError
from gutteil.evaluate import embed_samples, load_catalogue
from gutteil.features import PatchEmbedder, WideResNetTrunk
from gutteil.logs import get_logger
from gutteil.patchcore import PatchCoreModel, PatchCoreScorer, build_memory_bank
from gutteil.roi import DEFAULT_ROI, category_roi, patch_mask
from gutteil.tracking import Tracker, git_sha, run_metadata, write_json

log = get_logger(__name__)

FloatArray = npt.NDArray[np.float32]
GATE_CORESET_RATIO = 0.1  # the accuracy comparison in EXP-009 uses the 10 % bank of EXP-001
IMAGE_SIZE = 256


def export_features_onnx(model: nn.Module, path: Path, image_size: int, opset: int = 17) -> Path:
    """Export a single-output feature extractor (batch 1, CPU) for timing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    dummy = torch.rand(1, 3, image_size, image_size)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy,),
            str(path),
            input_names=["image"],
            output_names=["features"],
            opset_version=opset,
            dynamo=False,
        )
    onnx.checker.check_model(str(path))
    return path


def _float_images(
    root: Path, samples: Sequence[Sample], size: int, pool: ThreadPoolExecutor
) -> list[FloatArray]:
    arrays = pool.map(lambda s: load_image(root, s, size), samples)
    return [(a.astype(np.float32) / 255.0).transpose(2, 0, 1).copy() for a in arrays]


def time_graph(
    name: str,
    model: PatchCoreModel,
    work_dir: Path,
    *,
    test_imgs: Sequence[FloatArray],
    cal_imgs: Sequence[FloatArray],
    quant_imgs: Sequence[FloatArray],
    labels: npt.NDArray[np.int64],
    masks: npt.NDArray[np.bool_],
    runs: int,
    image_size: int = IMAGE_SIZE,
    alphas: Sequence[float] = (0.01, 0.05),
) -> dict[str, Any]:
    """Export, quantise, check parity, time and score one graph."""
    fp32 = export_onnx(model, work_dir / f"{name}-fp32.onnx", image_size)
    paths = {
        "onnx_fp32": fp32,
        "onnx_int8_conv": quantize_int8(
            fp32, work_dir / f"{name}-int8-conv.onnx", quant_imgs, ["Conv"]
        ),
    }
    model = model.cpu().eval()
    with torch.no_grad():
        ref = np.concatenate([model(torch.from_numpy(x[None]))[0].numpy() for x in test_imgs[:8]])
    variants: dict[str, Any] = {}
    scores: dict[str, FloatArray] = {}
    for variant, path in paths.items():
        sess = cpu_session(path)
        lat = latency_ms(partial(sess.run, None, {"image": test_imgs[0][None]}), runs=runs)
        t_scores, t_maps = run_session(sess, test_imgs)
        c_scores, _ = run_session(sess, cal_imgs)
        variants[variant] = {
            "file_mb": round(path.stat().st_size / 2**20, 1),
            "latency": lat,
            "accuracy": accuracy_block(labels, masks, t_scores, t_maps, c_scores, alphas),
        }
        scores[variant] = t_scores
        log.info("graph_timed", extra={"graph": name, "variant": variant, **lat})
    rel = float(np.max(np.abs(scores["onnx_fp32"][:8] - ref)) / np.max(np.abs(ref)))
    if rel > 1e-3:
        raise ExportMismatchError(f"{name}: ONNX FP32 differs from PyTorch by {rel:.2e}")
    ranks = {k: np.argsort(np.argsort(v)) for k, v in scores.items()}
    for variant, block in variants.items():
        block["score_rank_corr_vs_fp32"] = float(
            np.corrcoef(ranks[variant], ranks["onnx_fp32"])[0, 1]
        )
    return {"onnx_vs_torch_max_rel_diff": rel, "variants": variants}


def run_latency(
    *,
    category: str,
    seed: int,
    coreset_ratios: Sequence[float],
    students_dir: Path,
    teacher_dir: Path,
    data_root: Path,
    split_csv: Path,
    work_dir: Path,
    out_json: Path,
    data_fingerprint: Mapping[str, str] | None,
    command: str,
    runs: int = 100,
    tracking: bool = True,
    n_quant_calibration: int = 64,
    samples: Sequence[Sample] | None = None,
    patchcore_embedder: nn.Module | None = None,
    teacher: DinoTeacher | None = None,
    image_size: int = IMAGE_SIZE,
    teacher_size: int = TEACHER_IMAGE_SIZE,
    min_cal: int = DEFAULT_MIN_CAL,
    alphas: Sequence[float] = (0.01, 0.05),
) -> dict[str, Any]:
    """Time the student and PatchCore graphs (and the teacher alone); write the results file."""
    start = time.perf_counter()
    code_version = git_sha()
    catalogue = list(samples) if samples is not None else load_catalogue(split_csv)
    device = select_device("auto")
    split = make_split(catalogue, category, seed, min_cal=min_cal)
    test = list(split.test)
    labels = np.array([s.label for s in test], dtype=np.int64)
    student, raw = load_student(students_dir / f"student-seed{seed}.pt")
    embedders: dict[str, nn.Module] = {
        "student": student,
        "patchcore": patchcore_embedder or PatchEmbedder(WideResNetTrunk(pretrained=True)),
    }
    with ThreadPoolExecutor(6) as pool:
        test_imgs = _float_images(data_root, test, image_size, pool)
        cal_imgs = _float_images(data_root, list(split.calibration), image_size, pool)
        quant_imgs = _float_images(
            data_root, list(split.fit[:n_quant_calibration]), image_size, pool
        )
        masks = np.stack(list(pool.map(lambda s: load_mask(data_root, s, image_size), test)))
        # The part-region ROI (EXP-004, ADR-0021) from this seed's fit images; it multiplies
        # the patch scores inside both graphs, as on a station.
        fit_imgs = list(pool.map(lambda s: load_image(data_root, s, image_size), split.fit))
        roi = category_roi(fit_imgs, DEFAULT_ROI)
        del fit_imgs
        graphs: dict[str, Any] = {}
        for name, embedder in embedders.items():
            emb = embedder.eval()
            store, grid = embed_samples(
                emb.to(device), data_root, list(split.fit), image_size, 16, device, pool
            )
            emb.cpu()
            roi_patch = torch.from_numpy(patch_mask(roi, grid))
            # All banks first, then free the fit-image store (1.5 GB for WideResNet on pcb1)
            # before export and INT8 calibration, which need the most memory.
            banks = {
                ratio: build_memory_bank(
                    store,
                    range(store.shape[0]),
                    coreset_ratio=ratio,
                    projection_dim=128,
                    seed=seed,
                    device=device,
                )
                for ratio in coreset_ratios
            }
            del store
            for ratio, bank in banks.items():
                scorer = PatchCoreScorer(bank, image_size, roi=roi_patch)
                model = PatchCoreModel(emb, scorer).eval()
                key = f"{name}-{ratio}"
                graphs[key] = {
                    "embedder": name,
                    "coreset_ratio": ratio,
                    "bank_size": int(bank.shape[0]),
                    "feature_dim": int(bank.shape[1]),
                    **time_graph(
                        key,
                        model,
                        work_dir,
                        test_imgs=test_imgs,
                        cal_imgs=cal_imgs,
                        quant_imgs=quant_imgs,
                        labels=labels,
                        masks=masks,
                        runs=runs,
                        image_size=image_size,
                        alphas=alphas,
                    ),
                }
                del model
            del banks
    tch = teacher or DinoTeacher.from_dir(teacher_dir)
    t_path = export_features_onnx(tch, work_dir / "teacher-fp32.onnx", teacher_size)
    t_sess = cpu_session(t_path)
    t_in = np.random.default_rng(0).random((1, 3, teacher_size, teacher_size), dtype=np.float32)
    teacher_block = {
        "id": TEACHER_ID,
        "image_size": teacher_size,
        "file_mb": round(t_path.stat().st_size / 2**20, 1),
        "latency": latency_ms(partial(t_sess.run, None, {"image": t_in}), runs=runs),
    }
    with Tracker("EXP-009", enabled=tracking).run(
        f"{category}-latency", {"category": category, "seed": seed}, {"git_sha": code_version}
    ) as run:
        run.log_metrics(
            {
                f"{k}_{v}_p50_ms": g["variants"][v]["latency"]["p50_ms"]
                for k, g in graphs.items()
                for v in g["variants"]
            }
        )
        mlflow_run_id = run.run_id
    payload = {
        "meta": run_metadata(
            experiment="EXP-009",
            command=command,
            seeds=[seed],
            data_fingerprint=data_fingerprint,
            wall_time_s=time.perf_counter() - start,
            extra={
                "onnxruntime": ort.__version__,
                "onnx": onnx.__version__,
                "note": LAPTOP_NOTE,
                "mlflow_run_id": mlflow_run_id,
            },
            code_version=code_version,
        ),
        "config": {
            "category": category,
            "seed": seed,
            "image_size": image_size,
            "batch_size": 1,
            "latency_runs": runs,
            "n_quant_calibration": n_quant_calibration,
            "quantisation": (
                "ORT static QDQ, int8 weights per-channel, int8 activations, min-max; Conv only"
            ),
            "ort_threads": "ONNX Runtime default (one intra-op thread per physical core)",
            "student_checkpoint_items_sha256": raw.get("items_sha256"),
            "roi": DEFAULT_ROI.to_dict(),
            "roi_coverage": float(roi.mean()),
        },
        "gate_coreset_ratio": GATE_CORESET_RATIO,
        "graphs": graphs,
        "teacher": teacher_block,
    }
    write_json(out_json, payload)
    return payload
