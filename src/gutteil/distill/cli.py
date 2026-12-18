"""``gutteil distill ...``: teacher download, cache, student training, EXP-009 evaluation, latency.

Heavy imports (torch, transformers, onnxruntime) happen inside the command functions, so the
main command line stays quick to start.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from gutteil.logs import get_logger

log = get_logger(__name__)

DATA_DIR = Path("data")
VISA_ROOT = DATA_DIR / "visa"
SPLIT_CSV = DATA_DIR / "split_csv" / "1cls.csv"
FINGERPRINT = DATA_DIR / "fingerprint.json"
TEACHER_DIR = DATA_DIR / "models" / "dinov2-small"
CACHE_DIR = DATA_DIR / "cache" / "distill" / "dinov2s-ed25f3a3-448-256"
STUDENTS_DIR = DATA_DIR / "students"
RESULTS = Path("results")


def _fingerprint() -> dict[str, str] | None:
    from gutteil.data.download import read_fingerprint  # noqa: PLC0415

    return read_fingerprint(FINGERPRINT).to_dict() if FINGERPRINT.exists() else None


def _command_line() -> str:
    from gutteil.cli import _command_line as base  # noqa: PLC0415

    return base()


def cmd_fetch_teacher(args: argparse.Namespace) -> int:
    """Download the pinned DINOv2 ViT-S/14 weights and verify them."""
    from gutteil.distill.teacher import fetch_teacher  # noqa: PLC0415

    fetch_teacher(Path(args.teacher_dir))
    return 0


def cmd_cache(args: argparse.Namespace) -> int:
    """Resize every train-good image and store its teacher features (fp16)."""
    from gutteil.data.visa import CATEGORIES  # noqa: PLC0415
    from gutteil.distill.cache import build_cache  # noqa: PLC0415
    from gutteil.distill.teacher import TEACHER_ID, TEACHER_IMAGE_SIZE, DinoTeacher  # noqa: PLC0415
    from gutteil.evaluate import load_catalogue  # noqa: PLC0415

    device = _device(args.device)
    teacher = DinoTeacher.from_dir(Path(args.teacher_dir))
    fp = _fingerprint()
    build_cache(
        root=VISA_ROOT,
        samples=load_catalogue(SPLIT_CSV),
        categories=tuple(args.categories) if args.categories else CATEGORIES,
        cache_dir=Path(args.cache_dir),
        teacher=teacher,
        device=device,
        image_size=256,
        teacher_size=TEACHER_IMAGE_SIZE,
        teacher_id=TEACHER_ID,
        data_fingerprint=(fp or {}).get("combined", "unknown"),
        batch_size=args.batch_size,
    )
    return 0


def _device(name: str) -> Any:
    from gutteil.distill.train import resolve_device  # noqa: PLC0415

    return resolve_device(name)


def cmd_train(args: argparse.Namespace) -> int:
    """Train one student (single process, or one rank of a ``torchrun`` job)."""
    from gutteil.data.visa import CATEGORIES  # noqa: PLC0415
    from gutteil.distill.train import (  # noqa: PLC0415
        TrainConfig,
        dist_env,
        init_distributed,
        train_student,
    )
    from gutteil.evaluate import load_catalogue  # noqa: PLC0415
    from gutteil.logs import current_run_id  # noqa: PLC0415
    from gutteil.tracking import Tracker, git_sha, write_json  # noqa: PLC0415

    env = dist_env()
    device = _device(args.device)
    if env.distributed:
        if device.type == "mps":
            import torch  # noqa: PLC0415

            device = torch.device("cpu")  # gloo cannot reduce MPS tensors
        init_distributed(env, device)
    cfg = TrainConfig(
        cache_dir=Path(args.cache_dir),
        out_dir=Path(args.out_dir),
        categories=tuple(args.categories) if args.categories else CATEGORIES,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
        amp=args.amp,
        max_steps=args.max_steps,
    )
    code_version = git_sha()
    fp = _fingerprint()
    tags = {
        "git_sha": code_version,
        "data_fingerprint": (fp or {}).get("combined", "unknown"),
        "pipeline_run_id": current_run_id() or "none",
        "device": device.type,
        "world_size": str(env.world_size),
    }
    tracker = Tracker(args.experiment) if (env.is_main and not args.no_mlflow) else None
    try:
        summary = train_student(
            cfg, load_catalogue(SPLIT_CSV), device=device, env=env, tracker=tracker, tags=tags
        )
    finally:
        if env.distributed:
            import torch.distributed as dist  # noqa: PLC0415

            dist.destroy_process_group()
    if env.is_main:
        summary.update(
            {
                "git_sha": code_version,
                "command": _command_line(),
                "data_fingerprint": fp,
                "experiment": args.experiment,
            }
        )
        write_json(Path(args.out_dir) / f"train-seed{args.seed}.json", summary)
    return 0


def cmd_exp009(args: argparse.Namespace) -> int:
    """Score the trained students like PatchCore and compare with EXP-001 (EXP-009)."""
    from gutteil.data.visa import CATEGORIES  # noqa: PLC0415
    from gutteil.distill.experiment import run_distill_evaluation  # noqa: PLC0415

    os.environ.setdefault("TORCH_HOME", str(DATA_DIR / "torch"))
    run_distill_evaluation(
        experiment=args.experiment,
        categories=tuple(args.categories) if args.categories else CATEGORIES,
        seeds=tuple(args.seeds),
        students_dir=Path(args.students_dir),
        teacher_dir=Path(args.teacher_dir),
        cache_dir=Path(args.cache_dir),
        data_root=VISA_ROOT,
        split_csv=SPLIT_CSV,
        baseline_json=Path(args.baseline),
        baseline_scores=Path(args.baseline_scores),
        out_json=Path(args.out),
        scores_csv=Path(args.scores_csv),
        work_dir=DATA_DIR / "cache" / "distill" / "eval",
        data_fingerprint=_fingerprint(),
        command=_command_line(),
        device_name=args.device,
        tracking=not args.no_mlflow,
        n_boot=args.n_boot,
        coreset_ratio=args.coreset_ratio,
        teacher_knn_seeds=tuple(args.teacher_knn_seeds),
        latency_json=Path(args.latency) if args.latency else None,
        roi_baseline_json=None if args.no_roi else Path(args.roi_baseline),
        roi_baseline_scores=None if args.no_roi else Path(args.roi_baseline_scores),
    )
    return 0


def cmd_latency(args: argparse.Namespace) -> int:
    """ONNX FP32 / INT8 latency of the student graph against the PatchCore graph."""
    from gutteil.distill.latency import run_latency  # noqa: PLC0415

    os.environ.setdefault("TORCH_HOME", str(DATA_DIR / "torch"))
    run_latency(
        category=args.category,
        seed=args.seed,
        coreset_ratios=tuple(args.coreset_ratios),
        students_dir=Path(args.students_dir),
        teacher_dir=Path(args.teacher_dir),
        data_root=VISA_ROOT,
        split_csv=SPLIT_CSV,
        work_dir=DATA_DIR / "onnx" / "distill",
        out_json=Path(args.out),
        data_fingerprint=_fingerprint(),
        command=_command_line(),
        runs=args.runs,
        tracking=not args.no_mlflow,
    )
    return 0


def register(sub: Any) -> None:
    """Add ``gutteil distill <command>`` to the main parser's subcommands."""
    parser = sub.add_parser("distill", help="DINOv2 -> CNN student: cache, train, evaluate")
    dsub = parser.add_subparsers(dest="distill_command", required=True)

    p = dsub.add_parser("fetch-teacher", help="download and verify the pinned DINOv2 weights")
    p.add_argument("--teacher-dir", default=str(TEACHER_DIR))
    p.set_defaults(func=cmd_fetch_teacher)

    p = dsub.add_parser("cache", help="resized images and fp16 teacher features of train-good")
    p.add_argument("--categories", nargs="*", default=None)
    p.add_argument("--teacher-dir", default=str(TEACHER_DIR))
    p.add_argument("--cache-dir", default=str(CACHE_DIR))
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    p.add_argument("--batch-size", type=int, default=16)
    p.set_defaults(func=cmd_cache)

    p = dsub.add_parser("train", help="train one student (run under torchrun for DDP)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32, help="per process")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--amp", action="store_true", help="float16 autocast (CUDA only)")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--categories", nargs="*", default=None)
    p.add_argument("--cache-dir", default=str(CACHE_DIR))
    p.add_argument("--out-dir", default=str(STUDENTS_DIR / "exp009"))
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    p.add_argument("--experiment", default="EXP-009")
    p.add_argument("--no-mlflow", action="store_true")
    p.set_defaults(func=cmd_train)

    p = dsub.add_parser("exp009", help="evaluate trained students against EXP-001")
    p.add_argument("--categories", nargs="*", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    p.add_argument("--teacher-knn-seeds", nargs="*", type=int, default=[0])
    p.add_argument("--coreset-ratio", type=float, default=0.10)
    p.add_argument("--students-dir", default=str(STUDENTS_DIR / "exp009"))
    p.add_argument("--teacher-dir", default=str(TEACHER_DIR))
    p.add_argument("--cache-dir", default=str(CACHE_DIR))
    p.add_argument("--baseline", default=str(RESULTS / "EXP-001.json"))
    p.add_argument("--baseline-scores", default=str(RESULTS / "EXP-001" / "scores.csv"))
    p.add_argument("--roi-baseline", default=str(RESULTS / "EXP-004.json"))
    p.add_argument("--roi-baseline-scores", default=str(RESULTS / "EXP-004" / "scores.csv"))
    p.add_argument("--no-roi", action="store_true", help="skip the part-region ROI pair (EXP-004)")
    p.add_argument("--experiment", default="EXP-009")
    p.add_argument("--out", default=str(RESULTS / "EXP-009.json"))
    p.add_argument("--scores-csv", default=str(RESULTS / "EXP-009" / "scores.csv"))
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument(
        "--latency",
        default=str(RESULTS / "EXP-009-latency.json"),
        help="latency results for the gate's speed check ('' to skip)",
    )
    p.add_argument("--no-mlflow", action="store_true")
    p.set_defaults(func=cmd_exp009)

    p = dsub.add_parser("latency", help="ONNX latency: student graph vs PatchCore graph")
    p.add_argument("--category", default="pcb1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--coreset-ratios", nargs="+", type=float, default=[0.01, 0.1])
    p.add_argument("--students-dir", default=str(STUDENTS_DIR / "exp009"))
    p.add_argument("--teacher-dir", default=str(TEACHER_DIR))
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--out", default=str(RESULTS / "EXP-009-latency.json"))
    p.add_argument("--no-mlflow", action="store_true")
    p.set_defaults(func=cmd_latency)
