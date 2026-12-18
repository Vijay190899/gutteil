"""Command line: ``gutteil data | exp001 | ... | capture | own-split | distill ...``."""

from __future__ import annotations

import argparse
import os
import shlex
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from gutteil.distill.cli import register as register_distill
from gutteil.logs import bind_run_id, configure_logging, get_logger, new_run_id

if TYPE_CHECKING:
    from gutteil.capture import Display

log = get_logger(__name__)

DATA_DIR = Path("data")
RAW_ARCHIVE = DATA_DIR / "raw" / "VisA_20220922.tar"
VISA_ROOT = DATA_DIR / "visa"
SPLIT_CSV = DATA_DIR / "split_csv" / "1cls.csv"
FINGERPRINT = DATA_DIR / "fingerprint.json"
RESULTS = Path("results")
OWN_DIR = DATA_DIR / "own"
PACKAGES_DIR = DATA_DIR / "packages"


def _command_line() -> str:
    return "uv run gutteil " + " ".join(shlex.quote(a) for a in sys.argv[1:])


def cmd_data(args: argparse.Namespace) -> int:
    """Download, verify, extract and contract-check VisA."""
    from gutteil.data import download as dl  # noqa: PLC0415
    from gutteil.data.contracts import check_catalogue, check_content_disjoint  # noqa: PLC0415
    from gutteil.data.visa import read_split_csv  # noqa: PLC0415

    dl.download(dl.SPLIT_CSV_URL, SPLIT_CSV)
    csv_sha = dl.verify_sha256(SPLIT_CSV, dl.SPLIT_CSV_SHA256)
    dl.download(dl.VISA_ARCHIVE_URL, RAW_ARCHIVE)
    archive_sha = dl.verify_sha256(RAW_ARCHIVE, dl.VISA_ARCHIVE_SHA256)
    marker = VISA_ROOT / ".extracted"
    if not marker.exists():
        dl.safe_extract(RAW_ARCHIVE, VISA_ROOT)
        marker.write_text(archive_sha + "\n", encoding="utf-8")
    fp = dl.DataFingerprint(archive_sha, csv_sha)
    dl.write_fingerprint(fp, FINGERPRINT)
    samples = read_split_csv(SPLIT_CSV)
    check_catalogue(samples)
    missing = [s.image for s in samples if not (VISA_ROOT / s.image).exists()]
    missing += [s.mask for s in samples if s.mask and not (VISA_ROOT / s.mask).exists()]
    if missing:
        log.error("files_missing", extra={"count": len(missing), "example": missing[0]})
        return 1
    if not args.skip_hash_check:
        hashed = check_content_disjoint(
            VISA_ROOT,
            {
                "train": [s.image for s in samples if s.split == "train"],
                "test": [s.image for s in samples if s.split == "test"],
            },
        )
        log.info("content_disjoint_ok", extra={"files_hashed": hashed})
    log.info("data_ready", extra={"samples": len(samples), **fp.to_dict()})
    return 0


def cmd_exp001(args: argparse.Namespace) -> int:
    """PatchCore baseline + conformal thresholds on VisA (EXP-001)."""
    from gutteil.data.download import read_fingerprint  # noqa: PLC0415
    from gutteil.data.visa import CATEGORIES  # noqa: PLC0415
    from gutteil.runner import run_evaluation  # noqa: PLC0415

    os.environ.setdefault("TORCH_HOME", str(DATA_DIR / "torch"))
    categories = tuple(args.categories) if args.categories else CATEGORIES
    fp = read_fingerprint(FINGERPRINT).to_dict() if FINGERPRINT.exists() else None
    run_evaluation(
        experiment=args.experiment,
        backbone=args.backbone,
        categories=categories,
        seeds=tuple(args.seeds),
        coreset_ratio=args.coreset_ratio,
        image_size=args.image_size,
        device_name=args.device,
        tracking=not args.no_mlflow,
        out_json=Path(args.out),
        scores_csv=Path(args.scores_csv),
        figures_dir=Path(args.figures_dir),
        data_root=VISA_ROOT,
        split_csv=SPLIT_CSV,
        data_fingerprint=fp,
        command=_command_line(),
        n_boot=args.n_boot,
        cache_dir=DATA_DIR / "cache" / args.experiment.lower().replace("-", ""),
        max_patches=args.max_patches,
    )
    return 0


def cmd_exp002(args: argparse.Namespace) -> int:
    """ONNX export, latency benchmark and INT8 quantisation (EXP-002)."""
    from gutteil.data.download import read_fingerprint  # noqa: PLC0415
    from gutteil.edge import run_edge_benchmark  # noqa: PLC0415

    os.environ.setdefault("TORCH_HOME", str(DATA_DIR / "torch"))
    fp = read_fingerprint(FINGERPRINT).to_dict() if FINGERPRINT.exists() else None
    run_edge_benchmark(
        categories=tuple(args.categories),
        seed=args.seed,
        coreset_ratio=args.coreset_ratio,
        image_size=args.image_size,
        data_root=VISA_ROOT,
        split_csv=SPLIT_CSV,
        work_dir=DATA_DIR / "onnx",
        out_json=Path(args.out),
        data_fingerprint=fp,
        command=_command_line(),
        latency_runs=args.runs,
        tracking=not args.no_mlflow,
        int8_all=not args.no_int8_all,
    )
    return 0


def cmd_exp003(args: argparse.Namespace) -> int:
    """AU-PRO at the working resolution against native resolution (EXP-003)."""
    from gutteil.data.download import read_fingerprint  # noqa: PLC0415
    from gutteil.resolution import run_aupro_resolution  # noqa: PLC0415

    os.environ.setdefault("TORCH_HOME", str(DATA_DIR / "torch"))
    fp = read_fingerprint(FINGERPRINT).to_dict() if FINGERPRINT.exists() else None
    run_aupro_resolution(
        categories=tuple(args.categories),
        seed=args.seed,
        coreset_ratio=args.coreset_ratio,
        image_size=args.image_size,
        data_root=VISA_ROOT,
        split_csv=SPLIT_CSV,
        out_json=Path(args.out),
        data_fingerprint=fp,
        command=_command_line(),
    )
    return 0


def cmd_exp004(args: argparse.Namespace) -> int:
    """PatchCore with and without the part-region ROI, paired (EXP-004)."""
    from gutteil.data.download import read_fingerprint  # noqa: PLC0415
    from gutteil.data.visa import CATEGORIES  # noqa: PLC0415
    from gutteil.roi_eval import run_roi_experiment  # noqa: PLC0415

    os.environ.setdefault("TORCH_HOME", str(DATA_DIR / "torch"))
    fp = read_fingerprint(FINGERPRINT).to_dict() if FINGERPRINT.exists() else None
    payload = run_roi_experiment(
        categories=tuple(args.categories) if args.categories else CATEGORIES,
        seeds=tuple(args.seeds),
        out_json=Path(args.out),
        scores_csv=Path(args.scores_csv),
        data_root=VISA_ROOT,
        split_csv=SPLIT_CSV,
        data_fingerprint=fp,
        command=_command_line(),
        tracking=not args.no_mlflow,
        n_boot=args.n_boot,
        cache_dir=DATA_DIR / "cache" / "exp004",
    )
    log.info("roi_decision", extra=payload["decision"])
    return 0


def cmd_exp006(args: argparse.Namespace) -> int:
    """INT8 against FP32 on all categories and seeds, paired (EXP-006)."""
    from gutteil.data.download import read_fingerprint  # noqa: PLC0415
    from gutteil.data.visa import CATEGORIES  # noqa: PLC0415
    from gutteil.int8_eval import run_int8_accuracy  # noqa: PLC0415

    os.environ.setdefault("TORCH_HOME", str(DATA_DIR / "torch"))
    fp = read_fingerprint(FINGERPRINT).to_dict() if FINGERPRINT.exists() else None
    payload = run_int8_accuracy(
        categories=tuple(args.categories) if args.categories else CATEGORIES,
        seeds=tuple(args.seeds),
        use_roi=args.roi,
        data_root=VISA_ROOT,
        split_csv=SPLIT_CSV,
        work_dir=DATA_DIR / "onnx" / "exp006",
        out_json=Path(args.out),
        scores_csv=Path(args.scores_csv),
        data_fingerprint=fp,
        command=_command_line(),
        coreset_ratio=args.coreset_ratio,
        cache_dir=DATA_DIR / "cache" / "exp006",
    )
    log.info("stage2_gate", extra=payload["stage2_gate"])
    return 0


def cmd_cases(args: argparse.Namespace) -> int:
    """Rebuild per-case images, masks and maps for the failure-case figure."""
    from gutteil.cases import export_cases  # noqa: PLC0415
    from gutteil.data.download import read_fingerprint  # noqa: PLC0415

    os.environ.setdefault("TORCH_HOME", str(DATA_DIR / "torch"))
    fp = read_fingerprint(FINGERPRINT).to_dict() if FINGERPRINT.exists() else None
    manifest = export_cases(
        results_json=RESULTS / "EXP-001.json",
        scores_csv=RESULTS / "EXP-001" / "scores.csv",
        data_root=VISA_ROOT,
        split_csv=SPLIT_CSV,
        out_dir=RESULTS / "EXP-001" / "cases",
        data_fingerprint=fp,
        command=_command_line(),
    )
    return 0 if all(c["reproduced"] for c in manifest["cases"]) else 1


def cmd_figures(args: argparse.Namespace) -> int:
    """Render every chart from the committed results files, or check that they are fresh."""
    import tempfile  # noqa: PLC0415

    from gutteil.charts import check_fresh, render_all  # noqa: PLC0415

    results, assets = Path(args.results), Path(args.assets)
    if args.check:
        with tempfile.TemporaryDirectory() as tmp:
            stale = check_fresh(results, assets, Path(tmp))
        if stale:
            log.error("figures_stale", extra={"files": stale, "fix": "run `make figures`"})
            return 1
        log.info("figures_fresh")
        return 0
    written = render_all(results, assets)
    log.info("figures_written", extra={"files": [p.name for p in written]})
    return 0


def cmd_capture(args: argparse.Namespace) -> int:
    """Photograph own parts: preview, quality band, labelled saves, capture log."""
    try:
        from gutteil import capture as cap  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on the environment
        print(f"OpenCV is missing ({exc}); install it with `uv sync --group station`.")
        return 2
    from gutteil.errors import GutteilError  # noqa: PLC0415

    try:
        size = cap.parse_size(args.size)
        store = cap.CaptureStore(Path(args.root), args.part)
        source: cap.FrameSource
        if args.source:
            source = cap.FileSource(Path(args.source))
        else:
            source = cap.OpenCVCamera(args.camera, size)
        config = cap.CaptureConfig(
            rect_fraction=args.rect_fraction,
            brightness_tol=args.brightness_tol,
            sharpness_factor=args.sharpness_factor,
            warmup_frames=args.warmup,
            baseline_frames=args.baseline,
            lock=not args.no_lock,
            targets=cap.Targets(args.target_good, args.target_defect),
        )
        display = make_display(f"gutteil capture - {args.part}")
        summary = cap.run_capture(source, display, store, config, command=_command_line())
    except GutteilError as exc:
        log.error("capture_failed", extra={"code": exc.code, "error": str(exc)})
        print(f"capture failed: {exc}")
        return 1
    print(cap.controls_table(summary.controls))
    counts = ", ".join(f"{k} {v}" for k, v in sorted(summary.counts.items())) or "none"
    print(
        f"session {summary.session_id}: saved {summary.saved}, undone {summary.undone}; "
        f"on disk: {counts}"
    )
    print(f"images in {store.raw}, log in {store.log_path}")
    return 0


def make_display(title: str) -> Display:  # pragma: no cover - opens a window
    """The preview window (replaced in tests)."""
    from gutteil.capture import WindowDisplay  # noqa: PLC0415

    return WindowDisplay(title)


def cmd_own_split(args: argparse.Namespace) -> int:
    """Check an own-part data set and write its fit / calibration / test split."""
    from gutteil.errors import GutteilError  # noqa: PLC0415
    from gutteil.owndata import own_split, summary_lines  # noqa: PLC0415

    try:
        payload = own_split(
            Path(args.root) / args.part,
            alpha=args.alpha,
            seed=args.seed,
            test_good=args.test_good,
            command=_command_line(),
        )
    except GutteilError as exc:
        log.error("own_split_failed", extra={"code": exc.code, "error": str(exc)})
        print(f"own-split failed: {exc}")
        return 1
    for line in summary_lines(payload):
        print(line)
    return 0


def cmd_package(args: argparse.Namespace) -> int:
    """Build a model package (ONNX, optional INT8, manifest with thresholds) for one category."""
    from gutteil.data.download import read_fingerprint  # noqa: PLC0415
    from gutteil.package_build import build_package  # noqa: PLC0415

    os.environ.setdefault("TORCH_HOME", str(DATA_DIR / "torch"))
    fp = read_fingerprint(FINGERPRINT).to_dict() if FINGERPRINT.exists() else None
    out = Path(args.out) if args.out else PACKAGES_DIR / f"{args.category}-s{args.seed}"
    build_package(
        category=args.category,
        seed=args.seed,
        coreset_ratio=args.coreset_ratio,
        image_size=args.image_size,
        data_root=VISA_ROOT,
        split_csv=SPLIT_CSV,
        out_dir=out,
        alphas=tuple(args.alphas),
        int8=args.int8,
        roi=not args.no_roi,
        data_fingerprint=fp,
        command=_command_line(),
        device_name=args.device,
    )
    print(out)
    return 0


def cmd_exp008(args: argparse.Namespace) -> int:
    """C++ runner against the Python ONNX Runtime reference: parity and latency (EXP-008)."""
    from gutteil.data.download import read_fingerprint  # noqa: PLC0415
    from gutteil.exp008 import run_exp008  # noqa: PLC0415

    os.environ.setdefault("TORCH_HOME", str(DATA_DIR / "torch"))
    runner = Path(args.runner)
    if not runner.is_file():
        print(f"no runner at {runner}; build it with `make runner`")
        return 1
    fp = read_fingerprint(FINGERPRINT).to_dict() if FINGERPRINT.exists() else None
    run_exp008(
        runner=runner,
        categories=tuple(args.categories),
        seed=args.seed,
        coreset_ratio=args.coreset_ratio,
        image_size=args.image_size,
        data_root=VISA_ROOT,
        split_csv=SPLIT_CSV,
        packages_dir=PACKAGES_DIR,
        work_dir=DATA_DIR / "cache" / "exp008",
        out_json=Path(args.out),
        data_fingerprint=fp,
        command=_command_line(),
        bench_runs=args.runs,
        rounds=args.rounds,
        exp002_onnx_dir=DATA_DIR / "onnx",
        tracking=not args.no_mlflow,
    )
    return 0


def cmd_judge(args: argparse.Namespace) -> int:
    """Python reference runner: the same JSON lines as the C++ gutteil-runner."""
    import json  # noqa: PLC0415

    from gutteil.package import (  # noqa: PLC0415
        PackageError,
        PackageRunner,
        bench,
        judge_files,
        list_images,
        load_package,
    )

    t0 = time.perf_counter()
    try:
        package = load_package(Path(args.package))
        runner = PackageRunner(package, args.precision, args.threads)
        package.threshold(args.precision, args.alpha)
    except PackageError as exc:
        print(json.dumps({"error": exc.code, "message": str(exc)}), file=sys.stderr)
        return 2
    startup_ms = (time.perf_counter() - t0) * 1e3
    if args.bench:
        if len(args.images) != 1:
            print("--bench takes exactly one image", file=sys.stderr)
            return 64
        print(json.dumps(bench(runner, Path(args.images[0]), args.bench, startup_ms)))
        return 0
    paths = list_images(Path(args.dir)) if args.dir else [Path(p) for p in args.images]
    if not paths:
        print("no images given", file=sys.stderr)
        return 64
    return judge_files(runner, paths, args.alpha, print)


def build_parser() -> argparse.ArgumentParser:
    """Argument parser for all subcommands."""
    parser = argparse.ArgumentParser(prog="gutteil", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("data", help="download, verify and extract VisA")
    p.add_argument(
        "--skip-hash-check", action="store_true", help="skip the content-hash leakage scan"
    )
    p.set_defaults(func=cmd_data)

    p = sub.add_parser("exp001", help="PatchCore + conformal thresholds on VisA")
    p.add_argument("--experiment", default="EXP-001", help="id written to the results file")
    p.add_argument("--backbone", default="wrn50", choices=["wrn50", "wrn101"])
    p.add_argument("--categories", nargs="*", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--coreset-ratio", type=float, default=0.10)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument(
        "--max-patches", type=int, default=None, help="cap the coreset candidate pool (memory)"
    )
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--out", default=str(RESULTS / "EXP-001.json"))
    p.add_argument("--scores-csv", default=str(RESULTS / "EXP-001" / "scores.csv"))
    p.add_argument("--figures-dir", default=str(RESULTS / "figures"))
    p.set_defaults(func=cmd_exp001)

    p = sub.add_parser("exp002", help="ONNX export, latency and INT8 on this machine")
    p.add_argument("--categories", nargs="+", default=["pcb1", "macaroni2", "cashew"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--coreset-ratio", type=float, default=0.01)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--no-int8-all", action="store_true", help="skip quantising the kNN MatMul")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--out", default=str(RESULTS / "EXP-002.json"))
    p.set_defaults(func=cmd_exp002)

    p = sub.add_parser("exp003", help="AU-PRO at 256 px against native resolution")
    p.add_argument("--categories", nargs="+", default=["cashew", "pcb1", "macaroni2"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--coreset-ratio", type=float, default=0.10)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--out", default=str(RESULTS / "EXP-003.json"))
    p.set_defaults(func=cmd_exp003)

    p = sub.add_parser("exp004", help="part-region ROI against the baseline, paired")
    p.add_argument("--categories", nargs="*", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--out", default=str(RESULTS / "EXP-004.json"))
    p.add_argument("--scores-csv", default=str(RESULTS / "EXP-004" / "scores.csv"))
    p.set_defaults(func=cmd_exp004)

    p = sub.add_parser("exp006", help="INT8 vs FP32 accuracy on all categories, paired")
    p.add_argument("--categories", nargs="*", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--coreset-ratio", type=float, default=0.01)
    p.add_argument("--roi", action="store_true", help="apply the part-region ROI (EXP-004)")
    p.add_argument("--out", default=str(RESULTS / "EXP-006.json"))
    p.add_argument("--scores-csv", default=str(RESULTS / "EXP-006" / "scores.csv"))
    p.set_defaults(func=cmd_exp006)

    p = sub.add_parser("cases", help="per-case maps for the failure-case figure (EXP-001 seed 0)")
    p.set_defaults(func=cmd_cases)

    p = sub.add_parser("figures", help="render the charts from results/ into assets/")
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--assets", default="assets")
    p.add_argument("--check", action="store_true", help="fail if a committed chart is stale")
    p.set_defaults(func=cmd_figures)

    p = sub.add_parser("capture", help="photograph own parts (preview, quality band, labels)")
    p.add_argument("--part", required=True, help="part name: lower-case letters, digits, _ -")
    p.add_argument("--camera", type=int, default=0, help="camera index (0 = first camera)")
    p.add_argument("--size", default="1280x720", help="requested frame size, WIDTHxHEIGHT")
    p.add_argument("--source", default=None, help="image folder or video file instead of a camera")
    p.add_argument("--root", default=str(OWN_DIR), help="where parts are stored")
    p.add_argument("--rect-fraction", type=float, default=0.8, help="placement square size")
    p.add_argument("--brightness-tol", type=float, default=15.0, help="band, grey levels")
    p.add_argument("--sharpness-factor", type=float, default=1.5, help="band, ratio")
    p.add_argument("--warmup", type=int, default=30, help="frames before locking the camera")
    p.add_argument("--baseline", type=int, default=10, help="frames that set the band")
    p.add_argument("--no-lock", action="store_true", help="leave the camera's auto controls on")
    p.add_argument("--target-good", type=int, default=350)
    p.add_argument("--target-defect", type=int, default=50)
    p.set_defaults(func=cmd_capture)

    p = sub.add_parser("own-split", help="contract-check own captures; fit/calibration/test split")
    p.add_argument("--part", required=True)
    p.add_argument("--root", default=str(OWN_DIR))
    p.add_argument("--alpha", type=float, default=0.01, help="false-reject budget to certify")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test-good", type=int, default=50, help="good images held out for testing")
    p.set_defaults(func=cmd_own_split)

    register_distill(sub)

    p = sub.add_parser("package", help="build a model package (ONNX, INT8, manifest) for VisA")
    p.add_argument("--category", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--coreset-ratio", type=float, default=0.01)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--alphas", nargs="+", type=float, default=[0.01, 0.05])
    p.add_argument("--int8", action="store_true", help="also write model-int8.onnx (Conv INT8)")
    p.add_argument(
        "--no-roi", action="store_true", help="EXP-001 baseline without the part-region ROI"
    )
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    p.add_argument("--out", default=None, help="default: data/packages/<category>-s<seed>")
    p.set_defaults(func=cmd_package)

    p = sub.add_parser("exp008", help="C++ runner vs Python ONNX Runtime: parity, latency")
    p.add_argument("--runner", default="edge/cpp/build/gutteil-runner")
    p.add_argument("--categories", nargs="+", default=["pcb1", "macaroni2", "cashew"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--coreset-ratio", type=float, default=0.01)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--runs", type=int, default=100, help="bench calls per round")
    p.add_argument("--rounds", type=int, default=3, help="alternating C++/Python bench rounds")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--out", default=str(RESULTS / "EXP-008.json"))
    p.set_defaults(func=cmd_exp008)

    p = sub.add_parser("judge", help="Python reference runner for a package (gutteil-runner JSON)")
    p.add_argument("--package", required=True)
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--precision", default="fp32")
    p.add_argument("--threads", type=int, default=0, help="0 = ONNX Runtime default")
    p.add_argument("--dir", default=None, help="judge every PNG/JPEG in this directory")
    p.add_argument("--bench", type=int, default=0, help="latency over this many runs, one image")
    p.add_argument("images", nargs="*")
    p.set_defaults(func=cmd_judge)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point."""
    configure_logging()
    args = build_parser().parse_args(argv)
    with bind_run_id(new_run_id()):
        start = time.perf_counter()
        code: int = args.func(args)
        log.info(
            "command_done",
            extra={"command": args.command, "seconds": round(time.perf_counter() - start, 1)},
        )
    return code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
