"""Model packages: one directory that a station can run without this repository.

::

    <package>/
      manifest.json        format, input/outputs, preprocessing, thresholds, provenance, hashes
      model.onnx           FP32 graph: image in [0, 1], 1 x 3 x S x S -> (score, anomaly map)
      model-int8.onnx      optional: static INT8 (convolutions), with its own thresholds

The manifest states everything a runner needs to reproduce the scores the thresholds were
calibrated on: how to decode (8-bit RGB), resize (Pillow's antialiased bilinear filter) and
scale the image, which output is the score, the threshold tau for each false-reject budget
alpha and precision with the calibration size, rank and method, and the SHA-256 of every
file. ``preprocessing.roi_mask`` is reserved for packages whose region of interest lives
outside the graph; Gutteil puts its ROI inside the graph, so the field is ``null`` and
runners refuse packages that set it.

This module is the Python reference runner (``gutteil judge``) and the format's validator.
It imports no PyTorch; building a package is ``gutteil.package_build``.
"""

from __future__ import annotations

import json
import math
import resource
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
from PIL import Image

from gutteil.data.contracts import file_sha256
from gutteil.errors import GutteilError

FORMAT = "gutteil.package"
FORMAT_VERSION = 1
RESIZE_METHOD = "pillow_bilinear_antialias"
MANIFEST = "manifest.json"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")

FloatArray = npt.NDArray[np.float32]


class PackageError(GutteilError):
    """The package is unusable: bad manifest, missing file, checksum mismatch."""

    code = "bad_package"


class InputImageError(GutteilError):
    """One input image could not be decoded."""

    code = "bad_input"


@dataclass(frozen=True, slots=True)
class Preprocessing:
    """How a camera image becomes the model input."""

    width: int
    height: int
    divide_by: float = 255.0
    mean: tuple[float, float, float] = (0.0, 0.0, 0.0)
    std: tuple[float, float, float] = (1.0, 1.0, 1.0)
    in_graph: str = "ImageNet mean/std normalisation inside the ONNX graph"
    roi_mask: None = None

    def to_dict(self) -> dict[str, Any]:
        """Manifest form."""
        return {
            "decode": "rgb8",
            "resize": {"width": self.width, "height": self.height, "method": RESIZE_METHOD},
            "divide_by": self.divide_by,
            "mean": list(self.mean),
            "std": list(self.std),
            "layout": "NCHW",
            "in_graph": self.in_graph,
            "roi_mask": self.roi_mask,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Preprocessing:
        """Parse and validate the manifest form."""
        if d.get("decode") != "rgb8" or d.get("layout") != "NCHW":
            raise PackageError("preprocessing: decode must be rgb8 and layout NCHW")
        resize = d["resize"]
        if resize.get("method") != RESIZE_METHOD:
            raise PackageError(f"preprocessing: resize method {resize.get('method')!r}")
        if d.get("roi_mask") is not None:
            raise PackageError(
                "preprocessing.roi_mask is set; it is reserved for packages whose region of "
                "interest is outside the graph, which this version does not run"
            )
        mean, std = tuple(d["mean"]), tuple(d["std"])
        if len(mean) != 3 or len(std) != 3 or min(std) <= 0 or d["divide_by"] <= 0:
            raise PackageError("preprocessing: mean and std need 3 values; std, divide_by > 0")
        return cls(
            width=int(resize["width"]),
            height=int(resize["height"]),
            divide_by=float(d["divide_by"]),
            mean=(float(mean[0]), float(mean[1]), float(mean[2])),
            std=(float(std[0]), float(std[1]), float(std[2])),
            in_graph=str(d.get("in_graph", "")),
        )


def decode_rgb(path: Path) -> Image.Image:
    """Decode an image file as 8-bit RGB (Pillow; libjpeg-turbo for JPEG)."""
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except (OSError, ValueError) as exc:
        raise InputImageError(f"{path}: not a readable image ({exc})") from exc


def resize(img: Image.Image, pre: Preprocessing) -> npt.NDArray[np.uint8]:
    """Pillow's bilinear (antialiased) resize to the model size, as H x W x 3 uint8."""
    out = img.resize((pre.width, pre.height), Image.Resampling.BILINEAR)
    return np.asarray(out, dtype=np.uint8)


def to_tensor(rgb: npt.NDArray[np.uint8], pre: Preprocessing) -> FloatArray:
    """(1, 3, H, W) float32: (pixel / divide_by - mean) / std, all in float32."""
    x = rgb.astype(np.float32) / np.float32(pre.divide_by)
    x = (x - np.asarray(pre.mean, dtype=np.float32)) / np.asarray(pre.std, dtype=np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def preprocess(path: Path, pre: Preprocessing) -> FloatArray:
    """File -> model input, exactly as the manifest specifies."""
    return to_tensor(resize(decode_rgb(path), pre), pre)


@dataclass(frozen=True, slots=True)
class PackageThreshold:
    """tau for one alpha, with the calibration it came from."""

    alpha: float
    tau: float
    n_calibration: int
    rank: int
    method: str


@dataclass
class Package:
    """A loaded, checksum-verified package."""

    path: Path
    manifest: dict[str, Any]
    preprocessing: Preprocessing
    thresholds: dict[str, list[PackageThreshold]] = field(default_factory=dict)

    @property
    def name(self) -> str:
        """Package name from the manifest."""
        return str(self.manifest["name"])

    def model_path(self, precision: str) -> Path:
        """Model file for ``precision``."""
        if precision not in self.thresholds:
            have = ", ".join(sorted(self.thresholds))
            raise PackageError(f"no precision {precision!r} in {self.path}; it has {have}")
        return self.path / str(self.manifest["precisions"][precision]["file"])

    def threshold(self, precision: str, alpha: float) -> PackageThreshold:
        """The calibrated threshold for ``alpha``."""
        self.model_path(precision)
        for t in self.thresholds[precision]:
            if abs(t.alpha - alpha) < 1e-9:
                return t
        have = ", ".join(f"{t.alpha:g}" for t in self.thresholds[precision])
        raise PackageError(f"no threshold for alpha {alpha:g}; this package has {have}")

    def model_id(self, precision: str) -> str:
        """``<name>@<first 12 hex digits of the model file's SHA-256>``."""
        file = str(self.manifest["precisions"][precision]["file"])
        return f"{self.name}@{self.manifest['files'][file]['sha256'][:12]}"


def _safe_relative(name: str) -> bool:
    p = PurePosixPath(name)
    return bool(name) and not p.is_absolute() and "\\" not in name and ".." not in p.parts


def file_entries(directory: Path, names: Sequence[str]) -> dict[str, dict[str, Any]]:
    """``files`` block of a manifest: SHA-256 and size of each named file."""
    return {
        n: {"sha256": file_sha256(directory / n), "bytes": (directory / n).stat().st_size}
        for n in sorted(names)
    }


def _parse(path: Path, manifest: dict[str, Any]) -> Package:
    if manifest["format"] != FORMAT:
        raise PackageError(f"{path}: format is not {FORMAT}")
    if manifest["format_version"] != FORMAT_VERSION:
        raise PackageError(
            f"{path}: format_version {manifest['format_version']} is not supported "
            f"(this code reads {FORMAT_VERSION})"
        )
    pre = Preprocessing.from_dict(manifest["preprocessing"])
    shape = manifest["input"]["shape"]
    if shape != [1, 3, pre.height, pre.width] or manifest["input"]["dtype"] != "float32":
        raise PackageError(f"{path}: input shape/dtype disagree with preprocessing")
    outputs = manifest["outputs"]
    if not isinstance(outputs["score"], str) or not isinstance(outputs["anomaly_map"], str):
        raise PackageError(f"{path}: outputs.score and outputs.anomaly_map must be names")
    files = manifest["files"]
    unsafe = [n for n in files if not _safe_relative(n)]
    if unsafe:
        raise PackageError(f"{path}: unsafe file name {unsafe[0]!r}")
    thresholds: dict[str, list[PackageThreshold]] = {}
    for precision, block in manifest["precisions"].items():
        if block["file"] not in files:
            raise PackageError(f"{path}: {block['file']} has no checksum")
        ts = [
            PackageThreshold(
                float(t["alpha"]),
                float(t["tau"]),
                int(t["n_calibration"]),
                int(t["rank"]),
                str(t["method"]),
            )
            for t in block["thresholds"]
        ]
        if not ts or any(not 0 < t.alpha < 1 or not math.isfinite(t.tau) for t in ts):
            raise PackageError(f"{path}: invalid thresholds for {precision}")
        thresholds[str(precision)] = ts
    if not thresholds:
        raise PackageError(f"{path}: no precisions")
    return Package(path, manifest, pre, thresholds)


def verify_files(package: Package) -> None:
    """Check that every file listed in the manifest exists and matches its SHA-256."""
    for name, entry in package.manifest["files"].items():
        target = package.path / name
        if not target.is_file():
            raise PackageError(f"{package.path}: file {name} is missing")
        if file_sha256(target) != entry["sha256"]:
            raise PackageError(f"{package.path}: checksum mismatch for {name}")


def load_package(path: Path, verify: bool = True) -> Package:
    """Read ``manifest.json``, validate it and (by default) check every file's SHA-256."""
    try:
        manifest = json.loads((path / MANIFEST).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise PackageError(f"{path}: no {MANIFEST}") from exc
    except json.JSONDecodeError as exc:
        raise PackageError(f"{path / MANIFEST}: invalid JSON ({exc.msg})") from exc
    try:
        package = _parse(path, manifest)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise PackageError(f"{path / MANIFEST}: malformed ({exc!r})") from exc
    if verify:
        verify_files(package)
    return package


def session_for(path: Path, threads: int = 0) -> ort.InferenceSession:
    """CPU session with all graph optimisations; ``threads`` = 0 keeps ORT's default."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads > 0:
        opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


@dataclass
class Judgement:
    """Score and timings for one part."""

    score: float
    decode_ms: float
    preprocess_ms: float
    inference_ms: float
    total_ms: float
    tensor: FloatArray


class PackageRunner:
    """The Python reference for ``gutteil-runner``: same inputs, same JSON lines."""

    def __init__(self, package: Package, precision: str = "fp32", threads: int = 0) -> None:
        self.package = package
        self.precision = precision
        self.session = session_for(package.model_path(precision), threads)
        names = [o.name for o in self.session.get_outputs()]
        self.outputs = [
            package.manifest["outputs"]["score"],
            package.manifest["outputs"]["anomaly_map"],
        ]
        if any(n not in names for n in self.outputs):
            raise PackageError(f"model outputs {names} do not include {self.outputs}")
        self.input_name = str(package.manifest["input"]["name"])

    def run(self, tensor: FloatArray) -> float:
        """Model call on a prepared tensor; returns the score."""
        score, _ = self.session.run(self.outputs, {self.input_name: tensor})
        return float(np.asarray(score).reshape(-1)[0])

    def judge(self, path: Path) -> Judgement:
        """Decode, preprocess and score one file, timing each step."""
        pre = self.package.preprocessing
        t0 = time.perf_counter()
        img = decode_rgb(path)
        t1 = time.perf_counter()
        tensor = to_tensor(resize(img, pre), pre)
        t2 = time.perf_counter()
        score = self.run(tensor)
        t3 = time.perf_counter()
        if math.isnan(score):
            raise InputImageError(f"{path}: score is NaN")
        return Judgement(
            score,
            (t1 - t0) * 1e3,
            (t2 - t1) * 1e3,
            (t3 - t2) * 1e3,
            (t3 - t0) * 1e3,
            tensor,
        )

    def verdict(self, part_id: str, j: Judgement, alpha: float) -> dict[str, Any]:
        """The JSON line ``gutteil-runner`` prints for one part."""
        t = self.package.threshold(self.precision, alpha)
        return {
            "id": part_id,
            "score": j.score,
            "tau": t.tau,
            "alpha": t.alpha,
            "verdict": "ausschuss" if j.score > t.tau else "gutteil",
            "precision": self.precision,
            "model": self.package.model_id(self.precision),
            "calibration_n": t.n_calibration,
            "latency_ms": {
                "decode": j.decode_ms,
                "preprocess": j.preprocess_ms,
                "inference": j.inference_ms,
                "total": j.total_ms,
            },
        }


def percentile_stats(values: Sequence[float]) -> dict[str, float]:
    """p50, p95 (NumPy's linear interpolation, as the C++ runner) and the mean."""
    arr = np.asarray(values, dtype=np.float64)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "mean": float(arr.mean()),
    }


def peak_rss_mb() -> float:
    """Peak resident memory of this process (macOS reports bytes, Linux kilobytes)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def bench(runner: PackageRunner, path: Path, runs: int, startup_ms: float) -> dict[str, Any]:
    """Model-only and end-to-end latency on one image, 10 warm-up calls first."""
    j = runner.judge(path)
    for _ in range(9):
        j = runner.judge(path)
    model_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        runner.run(j.tensor)
        model_ms.append((time.perf_counter() - t0) * 1e3)
    e2e = [runner.judge(path).total_ms for _ in range(runs)]
    return {
        "mode": "bench",
        "id": path.name,
        "runs": runs,
        "warmup": 10,
        "precision": runner.precision,
        "score": j.score,
        "model_ms": percentile_stats(model_ms),
        "end_to_end_ms": percentile_stats(e2e),
        "startup_ms": startup_ms,
        "peak_rss_mb": peak_rss_mb(),
        "onnxruntime": ort.__version__,
        "runner": "python",
    }


def list_images(directory: Path) -> list[Path]:
    """PNG and JPEG files directly in ``directory``, sorted by name (as the C++ runner)."""
    return sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: p.name,
    )


def judge_files(
    runner: PackageRunner,
    paths: Sequence[Path],
    alpha: float,
    emit: Callable[[str], None],
) -> int:
    """Judge each file, emitting one JSON line per part; returns 3 if any input failed."""
    code = 0
    for p in paths:
        try:
            line = runner.verdict(p.name, runner.judge(p), alpha)
        except InputImageError as exc:
            line = {"id": p.name, "error": exc.code, "message": str(exc)}
            code = 3
        emit(json.dumps(line))
    return code


def manifest_summary(package: Package) -> dict[str, Any]:
    """Short description for logs."""
    return {
        "name": package.name,
        "precisions": {k: [asdict(t) for t in v] for k, v in package.thresholds.items()},
    }
