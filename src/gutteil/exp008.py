"""EXP-008: the C++ runner against the Python ONNX Runtime reference on VisA.

For each category a model package is built (``gutteil.package_build``), or reused if it is
already on disk, and the official test images are judged twice: by ``gutteil-runner``
(C++, stb_image decoding, a port of Pillow's resize) and by the Python reference
(``gutteil.package.PackageRunner``: Pillow, NumPy). Both run the same ONNX Runtime release.

Two input forms answer two questions:

* **PNG copies** of the test images (decoded once by Pillow, stored losslessly), so both
  runners start from identical pixels: does the runner reproduce the reference scores and
  verdicts? The pre-registered criterion is |score difference| <= 1e-5 on every image.
* **The original JPEG files**: how much do the two JPEG decoders (stb_image against
  libjpeg-turbo in Pillow) move scores and verdicts? This is measured, not assumed.

Latency is measured on this laptop, batch 1, in alternating rounds of the C++ and Python
benches (each a fresh process: startup, peak memory, model-only and end-to-end times), plus
the wall time of a cold single-image run, process start to exit.
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from PIL import Image

from gutteil.data.splits import make_split
from gutteil.data.visa import Sample
from gutteil.evaluate import load_catalogue
from gutteil.logs import get_logger
from gutteil.package import (
    MANIFEST,
    PackageRunner,
    load_package,
    preprocess,
)
from gutteil.package_build import build_package
from gutteil.tracking import Tracker, git_sha, run_metadata, write_json

log = get_logger(__name__)

PARITY_TOL = 1e-5
NOTE = (
    "Shared Apple-silicon laptop (other jobs running; load average recorded per bench); not "
    "edge hardware. Batch 1, ONNX Runtime CPU execution provider, default thread count."
)


def part_name(sample: Sample, suffix: str) -> str:
    """Flat, unique file name for a test image: ``good_0000.png`` / ``bad_000.jpg``."""
    return f"{'bad' if sample.label else 'good'}_{Path(sample.image).stem}{suffix}"


def stage_inputs(test: Sequence[Sample], data_root: Path, work: Path) -> tuple[Path, Path]:
    """PNG copies (decoded by Pillow) and JPEG symlinks of the test images, in flat folders."""
    png, jpg = work / "png", work / "jpg"
    png.mkdir(parents=True, exist_ok=True)
    jpg.mkdir(parents=True, exist_ok=True)
    for s in test:
        src = (data_root / s.image).resolve()
        target = png / part_name(s, ".png")
        if not target.exists():
            with Image.open(src) as img:
                img.convert("RGB").save(target.with_suffix(".tmp"), format="PNG", compress_level=1)
            target.with_suffix(".tmp").rename(target)
        link = jpg / part_name(s, src.suffix.lower())
        if not link.exists():
            link.symlink_to(src)
    return png, jpg


def run_cpp(runner: Path, args: Sequence[str]) -> list[dict[str, Any]]:
    """Run the C++ runner; returns its JSON lines (raises on a non-zero exit)."""
    out = subprocess.run(
        [str(runner), *args], capture_output=True, text=True, check=False, timeout=3600
    )
    if out.returncode != 0:
        raise RuntimeError(f"gutteil-runner exit {out.returncode}: {out.stderr.strip()[:500]}")
    return [json.loads(line) for line in out.stdout.splitlines() if line.strip()]


def compare(cpp: Sequence[Mapping[str, Any]], py: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Score and verdict agreement of two runs over the same files."""
    if [c["id"] for c in cpp] != [p["id"] for p in py]:
        raise RuntimeError("the two runs judged different files")
    diff = np.asarray([abs(c["score"] - p["score"]) for c, p in zip(cpp, py, strict=True)])
    scale = np.asarray([max(abs(p["score"]), 1e-12) for p in py])
    flips = [c["id"] for c, p in zip(cpp, py, strict=True) if c["verdict"] != p["verdict"]]
    return {
        "n": len(cpp),
        "max_abs_diff": float(diff.max()),
        "max_rel_diff": float((diff / scale).max()),
        "n_identical": int((diff == 0).sum()),
        "n_above_tol": int((diff > PARITY_TOL).sum()),
        "verdict_mismatches": len(flips),
        "mismatched_ids": flips[:20],
    }


def python_lines(
    runner: PackageRunner, paths: Sequence[Path], alpha: float, judged: dict[Path, Any]
) -> list[dict[str, Any]]:
    """Reference JSON lines; each file is scored once and reused for every alpha."""
    out = []
    for p in paths:
        if p not in judged:
            j = runner.judge(p)
            j.tensor = j.tensor[:0]  # keep score and timings, not the 0.8 MB input
            judged[p] = j
        out.append(runner.verdict(p.name, judged[p], alpha))
    return out


def tensor_check(runner: Path, package: Path, paths: Sequence[Path], tmp: Path) -> dict[str, Any]:
    """Model inputs of the C++ runner (--dump-input) against the Python preprocessing."""
    pre = load_package(package).preprocessing
    equal, max_levels, frac = 0, 0.0, []
    for p in paths:
        dump = tmp / "input.f32"
        run_cpp(
            runner,
            ["--package", str(package), "--alpha", "0.05", "--dump-input", str(dump), str(p)],
        )
        got = np.fromfile(dump, dtype=np.float32).reshape(1, 3, pre.height, pre.width)
        want = preprocess(p, pre)
        equal += int(np.array_equal(got, want))
        d = np.abs(got - want) * pre.divide_by  # in grey levels
        max_levels = max(max_levels, float(d.max()))
        frac.append(float((d > 0).mean()))
    return {
        "n": len(paths),
        "n_bit_identical": equal,
        "max_diff_grey_levels": round(max_levels, 4),
        "mean_share_of_values_differing": float(np.mean(frac)),
    }


def _median(rounds: Sequence[Mapping[str, Any]], key: str, stat: str) -> float:
    return float(statistics.median(r[key][stat] for r in rounds))


def bench_pair(
    runner: Path,
    python_cmd: Sequence[str],
    package: Path,
    precision: str,
    image: Path,
    runs: int,
    rounds: int,
) -> dict[str, Any]:
    """Alternating C++ / Python benches in fresh processes, plus cold single-image runs."""
    common = ["--package", str(package), "--alpha", "0.01", "--precision", precision]
    cmds = {
        "cpp": [str(runner), *common],
        "python": [*python_cmd, "judge", *common],
    }
    out: dict[str, Any] = {k: {"rounds": [], "cold_start_s": []} for k in cmds}
    for _ in range(rounds):
        for name, cmd in cmds.items():
            load_before = os.getloadavg()[0]
            res = subprocess.run(
                [*cmd, "--bench", str(runs), str(image)],
                capture_output=True,
                text=True,
                check=True,
                timeout=3600,
            )
            rec = json.loads(res.stdout.strip().splitlines()[-1])
            rec["load_avg_1m"] = [round(load_before, 2), round(os.getloadavg()[0], 2)]
            out[name]["rounds"].append(rec)
            t0 = time.perf_counter()
            subprocess.run([*cmd, str(image)], capture_output=True, check=True, timeout=600)
            out[name]["cold_start_s"].append(time.perf_counter() - t0)
    for name in cmds:
        r = out[name]["rounds"]
        out[name]["summary"] = {
            "model_p50_ms": _median(r, "model_ms", "p50"),
            "model_p95_ms": _median(r, "model_ms", "p95"),
            "end_to_end_p50_ms": _median(r, "end_to_end_ms", "p50"),
            "end_to_end_p95_ms": _median(r, "end_to_end_ms", "p95"),
            "startup_ms": float(statistics.median(x["startup_ms"] for x in r)),
            "peak_rss_mb": float(statistics.median(x["peak_rss_mb"] for x in r)),
            "cold_start_s": float(statistics.median(out[name]["cold_start_s"])),
        }
    return out


def per_image_latency(lines: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """p50 / p95 of the per-image end-to-end and inference times from a directory run."""
    tot = np.asarray([x["latency_ms"]["total"] for x in lines])
    inf = np.asarray([x["latency_ms"]["inference"] for x in lines])
    dec = np.asarray([x["latency_ms"]["decode"] for x in lines])
    return {
        "total_p50_ms": float(np.percentile(tot, 50)),
        "total_p95_ms": float(np.percentile(tot, 95)),
        "inference_p50_ms": float(np.percentile(inf, 50)),
        "decode_p50_ms": float(np.percentile(dec, 50)),
    }


def _bank_constant(path: Path) -> npt.NDArray[np.float32]:
    """The memory bank inside an exported PatchCore graph: its largest 2-D constant."""
    model = onnx.load(str(path))
    mats = [t for t in model.graph.initializer if len(t.dims) == 2]
    if not mats:
        raise ValueError(f"{path.name}: no 2-D initializer")
    best = max(mats, key=lambda t: int(np.prod(t.dims)))
    return np.asarray(numpy_helper.to_array(best), dtype=np.float32)


def exp002_reference(package: Path, onnx_dir: Path, category: str) -> Any:
    """Is the package's memory bank the one EXP-002 exported for the same setting?

    The scores cannot be compared once the package carries the ROI (EXP-002 predates it), but
    the bank constant inside both graphs can: equal banks mean the streaming build reproduces
    ``build_memory_bank``.
    """
    ref = onnx_dir / f"{category}-fp32.onnx"
    if not ref.exists():
        return None
    a, b = _bank_constant(package / "model.onnx"), _bank_constant(ref)
    same_shape = a.shape == b.shape
    return {
        "reference": ref.name,
        "bank_shape": list(a.shape),
        "reference_bank_shape": list(b.shape),
        "bank_identical": bool(same_shape and np.array_equal(a, b)),
        "max_abs_diff": float(np.abs(a - b).max()) if same_shape else None,
    }


def run_exp008(
    *,
    runner: Path,
    categories: Sequence[str],
    seed: int,
    coreset_ratio: float,
    image_size: int,
    data_root: Path,
    split_csv: Path,
    packages_dir: Path,
    work_dir: Path,
    out_json: Path,
    data_fingerprint: Mapping[str, str] | None,
    command: str,
    alphas: Sequence[float] = (0.01, 0.05),
    precisions: Sequence[str] = ("fp32", "int8"),
    bench_runs: int = 100,
    rounds: int = 3,
    n_tensor_checks: int = 10,
    python_cmd: Sequence[str] = (sys.executable, "-m", "gutteil.cli"),
    build: Callable[..., Any] = build_package,
    samples: Sequence[Sample] | None = None,
    exp002_onnx_dir: Path | None = None,
    tracking: bool = True,
) -> dict[str, Any]:
    """Run EXP-008 and write its results JSON."""
    start = time.perf_counter()
    code_version = git_sha()
    catalogue = list(samples) if samples is not None else load_catalogue(split_csv)
    version = json.loads(
        subprocess.run(
            [str(runner), "--version"], capture_output=True, text=True, check=True
        ).stdout
    )
    tracker = Tracker("EXP-008", enabled=tracking)
    results: list[dict[str, Any]] = []
    for category in categories:
        package = packages_dir / f"{category}-s{seed}"
        built = False
        if not (package / MANIFEST).exists():
            build(
                category=category,
                seed=seed,
                coreset_ratio=coreset_ratio,
                image_size=image_size,
                data_root=data_root,
                split_csv=split_csv,
                out_dir=package,
                alphas=alphas,
                int8="int8" in precisions,
                data_fingerprint=data_fingerprint,
                command=command,
                samples=catalogue,
            )
            built = True
        manifest = load_package(package).manifest
        test = list(make_split(catalogue, category, seed).test)
        work = work_dir / category
        png_dir, jpg_dir = stage_inputs(test, data_root, work)
        pngs = sorted(png_dir.iterdir(), key=lambda p: p.name)
        jpgs = sorted(jpg_dir.iterdir(), key=lambda p: p.name)
        record: dict[str, Any] = {
            "category": category,
            "package": {
                "name": manifest["name"],
                "built_in_this_run": built,
                "bank_size": manifest["model"]["bank_size"],
                "pipeline": manifest.get("pipeline", {"roi": "none"}),
                "code_sha": manifest["provenance"]["code_sha"],
                "files": manifest["files"],
                "thresholds": {
                    k: [
                        {x: t[x] for x in ("alpha", "tau", "n_calibration", "rank")}
                        for t in v["thresholds"]
                    ]
                    for k, v in manifest["precisions"].items()
                },
            },
            "n_test": len(test),
            "n_test_defective": sum(s.label for s in test),
            "parity": {},
            "latency": {},
        }
        for precision in precisions:
            ref = PackageRunner(load_package(package), precision)
            judged: dict[Path, Any] = {}
            block: dict[str, Any] = {}
            for form, folder, paths in (("png", png_dir, pngs), ("jpeg", jpg_dir, jpgs)):
                per_alpha = {}
                cpp_lines: list[dict[str, Any]] = []
                py: list[dict[str, Any]] = []
                for a in alphas:
                    cpp_lines = run_cpp(
                        runner,
                        [
                            "--package",
                            str(package),
                            "--alpha",
                            str(a),
                            "--precision",
                            precision,
                            "--dir",
                            str(folder),
                        ],
                    )
                    py = python_lines(ref, paths, a, judged)
                    per_alpha[f"{a:g}"] = compare(cpp_lines, py)
                first = per_alpha[f"{alphas[0]:g}"]
                block[form] = {
                    "max_abs_diff": first["max_abs_diff"],
                    "max_rel_diff": first["max_rel_diff"],
                    "n_identical": first["n_identical"],
                    "n_above_tol": first["n_above_tol"],
                    "n": first["n"],
                    "by_alpha": per_alpha,
                    "latency_cpp": per_image_latency(cpp_lines),
                    "latency_python": per_image_latency(py),
                }
            record["parity"][precision] = block
            record["latency"][precision] = bench_pair(
                runner, python_cmd, package, precision, pngs[0], bench_runs, rounds
            )
            log.info("exp008_precision_done", extra={"category": category, "precision": precision})
        tmp = work / "tmp"
        tmp.mkdir(exist_ok=True)
        record["preprocessing"] = {
            "png": tensor_check(runner, package, pngs[:n_tensor_checks], tmp),
            "jpeg": tensor_check(runner, package, jpgs[:n_tensor_checks], tmp),
        }
        shutil.rmtree(tmp, ignore_errors=True)
        if exp002_onnx_dir is not None:
            record["exp002_reference"] = exp002_reference(package, exp002_onnx_dir, category)
        with tracker.run(
            f"{category}-cpp-runner", {"seed": seed, "precisions": precisions}, {}
        ) as r:
            flat: dict[str, float] = {}
            for prec, blk in record["parity"].items():
                for form in ("png", "jpeg"):
                    flat[f"{prec}_{form}_max_abs_diff"] = blk[form]["max_abs_diff"]
            for prec, lat in record["latency"].items():
                for who in ("cpp", "python"):
                    for k, v in lat[who]["summary"].items():
                        flat[f"{prec}_{who}_{k}"] = v
            r.log_metrics(flat)
            record["mlflow_run_id"] = r.run_id
        results.append(record)
    payload = {
        "meta": run_metadata(
            experiment="EXP-008",
            command=command,
            seeds=[seed],
            data_fingerprint=data_fingerprint,
            wall_time_s=time.perf_counter() - start,
            extra={
                "note": NOTE,
                "runner": version,
                "onnxruntime_python": ort.__version__,
                "runner_binary_sha256": _sha(runner),
            },
            code_version=code_version,
        ),
        "config": {
            "categories": list(categories),
            "coreset_ratio": coreset_ratio,
            "image_size": image_size,
            "alphas": list(alphas),
            "precisions": list(precisions),
            "parity_tolerance": PARITY_TOL,
            "bench_runs": bench_runs,
            "bench_rounds": rounds,
            "bench_warmup": 10,
            "threads": "ONNX Runtime default in both runners",
            "test_images": "official VisA 1-class test split; PNG copies decoded by Pillow, "
            "and the original JPEG files",
        },
        "categories": results,
    }
    write_json(out_json, payload)
    return payload


def _sha(path: Path) -> str:
    from gutteil.data.contracts import file_sha256  # noqa: PLC0415

    return file_sha256(path)
