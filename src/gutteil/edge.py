"""EXP-002: ONNX export, batch-1 latency and static INT8 quantisation on this machine.

The exported graph is the whole inference path of one station: float image in [0, 1]
(1 x 3 x S x S) -> backbone -> patch aggregation -> nearest-neighbour distances to the memory
bank (stored in the graph as a constant) -> upsampled, Gaussian-smoothed anomaly map and the
image score. The conformal threshold stays outside the graph, in code, so it can be
recalibrated without re-exporting the model.

This runs on a laptop (Apple silicon), not on edge hardware. TensorRT, OpenVINO, Jetson and
Raspberry Pi numbers are not produced here.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from gutteil import metrics
from gutteil.calibration import alpha_tag, split_conformal_threshold
from gutteil.data.splits import make_split
from gutteil.data.visa import Sample, load_image, load_mask
from gutteil.device import select_device, synchronize
from gutteil.errors import ExportMismatchError
from gutteil.evaluate import embed_samples, load_catalogue
from gutteil.features import PatchEmbedder, WideResNetTrunk
from gutteil.logs import get_logger
from gutteil.patchcore import PatchCoreModel, PatchCoreScorer, build_memory_bank
from gutteil.tracking import Tracker, git_sha, run_metadata, write_json

log = get_logger(__name__)

FloatArray = npt.NDArray[np.float32]
LAPTOP_NOTE = (
    "Measured on a shared Apple-silicon laptop, not on edge hardware; another heavy job was "
    "running. TensorRT, OpenVINO, Jetson and Raspberry Pi numbers are not yet run."
)


def export_onnx(model: torch.nn.Module, path: Path, image_size: int, opset: int = 17) -> Path:
    """Export ``model`` (images -> (score, map)) for batch size 1 on the CPU."""
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    dummy = torch.rand(1, 3, image_size, image_size)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy,),
            str(path),
            input_names=["image"],
            output_names=["score", "anomaly_map"],
            opset_version=opset,
            dynamo=False,
        )
    onnx.checker.check_model(str(path))
    return path


def cpu_session(path: Path, threads: int | None = None) -> ort.InferenceSession:
    """ONNX Runtime session on the CPU execution provider."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def latency_ms(fn: Callable[[], object], runs: int = 100, warmup: int = 10) -> dict[str, float]:
    """Per-call wall time of ``fn`` in milliseconds: p50, p95, mean over ``runs`` calls."""
    for _ in range(warmup):
        fn()
    times = np.empty(runs)
    for i in range(runs):
        t0 = time.perf_counter()
        fn()
        times[i] = (time.perf_counter() - t0) * 1e3
    return {
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "mean_ms": float(times.mean()),
        "runs": runs,
    }


class GoodImageReader(CalibrationDataReader):  # type: ignore[misc]
    """Feeds good-part images to ONNX Runtime's static-quantisation calibrator."""

    def __init__(self, images: Sequence[FloatArray]) -> None:
        self._images = list(images)
        self._it: Iterator[dict[str, FloatArray]] = iter(())
        self.rewind()

    def get_next(self) -> dict[str, FloatArray] | None:
        """Next calibration input, or ``None`` when exhausted."""
        return next(self._it, None)

    def rewind(self) -> None:
        """Restart from the first image."""
        self._it = ({"image": img[None]} for img in self._images)


def quantize_int8(
    fp32_path: Path,
    int8_path: Path,
    calibration_images: Sequence[FloatArray],
    op_types: Sequence[str] | None,
) -> Path:
    """Static INT8 (QDQ, per-channel weights, min-max activations) calibrated on good images."""
    pre = fp32_path.with_name(fp32_path.stem + "-pre.onnx")
    quant_pre_process(str(fp32_path), str(pre), skip_symbolic_shape=True)
    quantize_static(
        str(pre),
        str(int8_path),
        GoodImageReader(calibration_images),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=list(op_types) if op_types else None,
        calibrate_method=CalibrationMethod.MinMax,
        # Not "CalibMaxIntermediateOutputs": in ONNX Runtime 1.32 it discards each full buffer
        # of activations without merging its ranges, so only the last images calibrate
        # (FAIL-014; pinned by tests/test_edge.py).
    )
    return int8_path


def _load_images(
    root: Path, samples: Sequence[Sample], size: int, pool: ThreadPoolExecutor
) -> list[FloatArray]:
    arrays = pool.map(lambda s: load_image(root, s, size), samples)
    return [(a.astype(np.float32) / 255.0).transpose(2, 0, 1).copy() for a in arrays]


def run_session(
    session: ort.InferenceSession, images: Sequence[FloatArray]
) -> tuple[FloatArray, FloatArray]:
    """Scores and maps for a list of (3, S, S) images, one at a time (batch 1)."""
    scores, maps = [], []
    for img in images:
        s, m = session.run(None, {"image": img[None]})
        scores.append(float(s[0]))
        maps.append(m[0])
    return np.asarray(scores, dtype=np.float32), np.stack(maps).astype(np.float32)


def accuracy_block(
    labels: npt.NDArray[np.int64],
    masks: npt.NDArray[np.bool_],
    test_scores: FloatArray,
    test_maps: FloatArray,
    cal_scores: FloatArray,
    alphas: Sequence[float],
) -> dict[str, Any]:
    """Literature metrics plus decision rates at thresholds calibrated for this very model."""
    out: dict[str, Any] = {
        "image_auroc": metrics.image_auroc(labels, test_scores),
        "au_pro": metrics.au_pro(masks, test_maps),
    }
    for a in alphas:
        th = split_conformal_threshold(cal_scores, a)
        tag = alpha_tag(a)
        out[f"threshold_{tag}"] = th.threshold
        out[f"frr_{tag}"] = metrics.false_reject_rate(test_scores[labels == 0], th.threshold)
        out[f"escape_{tag}"] = metrics.escape_rate(test_scores[labels == 1], th.threshold)
    return out


def run_edge_benchmark(
    *,
    categories: Sequence[str],
    seed: int,
    coreset_ratio: float,
    image_size: int,
    data_root: Path,
    split_csv: Path,
    work_dir: Path,
    out_json: Path,
    data_fingerprint: Mapping[str, str] | None,
    command: str,
    latency_runs: int = 100,
    tracking: bool = True,
    alphas: Sequence[float] = (0.01, 0.05),
    n_quant_calibration: int = 64,
    int8_all: bool = True,
    embedder: PatchEmbedder | None = None,
    samples: Sequence[Sample] | None = None,
) -> dict[str, Any]:
    """Export, time and quantise the PatchCore path for each category; write EXP-002 JSON."""
    start = time.perf_counter()
    code_version = git_sha()
    catalogue = list(samples) if samples is not None else load_catalogue(split_csv)
    device = select_device("auto")
    emb = (embedder or PatchEmbedder(WideResNetTrunk(pretrained=True))).eval()
    tracker = Tracker("EXP-002", enabled=tracking)
    results: list[dict[str, Any]] = []
    for category in categories:
        split = make_split(catalogue, category, seed)
        test = list(split.test)
        labels = np.array([s.label for s in test], dtype=np.int64)
        with ThreadPoolExecutor(6) as pool:
            emb_dev = emb.to(device)
            fit_store, _ = embed_samples(
                emb_dev, data_root, list(split.fit), image_size, 16, device, pool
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
            test_imgs = _load_images(data_root, test, image_size, pool)
            cal_imgs = _load_images(data_root, list(split.calibration), image_size, pool)
            q_imgs = _load_images(
                data_root, list(split.fit[:n_quant_calibration]), image_size, pool
            )
            masks = np.stack(list(pool.map(lambda s: load_mask(data_root, s, image_size), test)))
        model = PatchCoreModel(emb, PatchCoreScorer(bank, image_size)).eval()
        fp32 = export_onnx(model, work_dir / f"{category}-fp32.onnx", image_size)
        paths = {
            "onnx_fp32": fp32,
            "onnx_int8_conv": quantize_int8(
                fp32, work_dir / f"{category}-int8-conv.onnx", q_imgs, ["Conv"]
            ),
        }
        if int8_all:
            paths["onnx_int8_all"] = quantize_int8(
                fp32, work_dir / f"{category}-int8-all.onnx", q_imgs, None
            )

        # Parity reference: PyTorch FP32 on the CPU, the same arithmetic ONNX Runtime runs.
        model.cpu()
        with torch.no_grad():
            ref_scores = np.concatenate(
                [model(torch.from_numpy(img[None]))[0].numpy() for img in test_imgs[:8]]
            )
        # Latency reference: PyTorch on MPS (or CPU without MPS), batch 1, including the
        # host-to-device copy and reading the results back.
        model_dev = model.to(device)
        x_cpu = torch.from_numpy(test_imgs[0][None])

        def torch_call(m: torch.nn.Module = model_dev, x: torch.Tensor = x_cpu) -> object:
            with torch.no_grad():
                s, a = m(x.to(device))
                out = (s.cpu(), a.cpu())
            synchronize(device)
            return out

        torch_lat = latency_ms(torch_call, runs=latency_runs)
        with torch.no_grad():
            dev_scores = np.concatenate(
                [model_dev(to_tensor_device(img, device))[0].cpu().numpy() for img in test_imgs[:8]]
            )
        device_rel_diff = float(
            np.max(np.abs(dev_scores - ref_scores)) / np.max(np.abs(ref_scores))
        )
        model.cpu()

        variants: dict[str, Any] = {}
        for name, path in paths.items():
            sess = cpu_session(path)
            feed = {"image": test_imgs[0][None]}
            lat = latency_ms(partial(sess.run, None, feed), runs=latency_runs)
            t_scores, t_maps = run_session(sess, test_imgs)
            c_scores, _ = run_session(sess, cal_imgs)
            acc = accuracy_block(labels, masks, t_scores, t_maps, c_scores, alphas)
            variants[name] = {
                "file_mb": round(path.stat().st_size / 2**20, 1),
                "latency": lat,
                "accuracy": acc,
                "score_rank_corr_vs_fp32": None,
                "_scores": t_scores,
            }
            log.info("variant_done", extra={"category": category, "variant": name, **lat})
        fp32_scores = variants["onnx_fp32"]["_scores"]
        max_diff = float(np.max(np.abs(fp32_scores[:8] - ref_scores)))
        rel = max_diff / float(np.max(np.abs(ref_scores)))
        if rel > 1e-3:
            raise ExportMismatchError(f"{category}: ONNX fp32 differs from PyTorch by {rel:.2e}")
        for v in variants.values():
            s = v.pop("_scores")
            v["score_rank_corr_vs_fp32"] = float(
                np.corrcoef(np.argsort(np.argsort(s)), np.argsort(np.argsort(fp32_scores)))[0, 1]
            )
        record = {
            "category": category,
            "seed": seed,
            "bank_size": int(bank.shape[0]),
            "n_test": len(test),
            "n_calibration": len(split.calibration),
            "n_quant_calibration": len(q_imgs),
            "torch": {
                "device": device.type,
                "latency": torch_lat,
                "max_rel_diff_vs_cpu": device_rel_diff,
            },
            "onnx_vs_torch_max_rel_diff": rel,
            "variants": variants,
        }
        with tracker.run(
            f"{category}-edge", {"coreset_ratio": coreset_ratio, "image_size": image_size}, {}
        ) as run:
            flat = {
                f"{k}_{m}": float(x) for k, v in variants.items() for m, x in v["accuracy"].items()
            }
            flat.update({f"{k}_p50_ms": v["latency"]["p50_ms"] for k, v in variants.items()})
            run.log_metrics(flat)
            record["mlflow_run_id"] = run.run_id
        results.append(record)
    payload = {
        "meta": run_metadata(
            experiment="EXP-002",
            command=command,
            seeds=[seed],
            data_fingerprint=data_fingerprint,
            wall_time_s=time.perf_counter() - start,
            extra={
                "onnxruntime": ort.__version__,
                "onnx": onnx.__version__,
                "note": LAPTOP_NOTE,
            },
            code_version=code_version,
        ),
        "config": {
            "image_size": image_size,
            "coreset_ratio": coreset_ratio,
            "batch_size": 1,
            "latency_runs": latency_runs,
            "quantisation": "ORT static QDQ, int8 weights per-channel, int8 activations, min-max",
            "ort_threads": "ONNX Runtime default (one intra-op thread per physical core)",
            "variants": sorted({v for r in results for v in r["variants"]}),
        },
        "categories": results,
    }
    write_json(out_json, payload)
    return payload


def to_tensor_device(img: FloatArray, device: torch.device) -> torch.Tensor:
    """(3, S, S) float array -> (1, 3, S, S) tensor on ``device``."""
    return torch.from_numpy(img[None]).to(device)
