"""Tiny teacher, student and cache for the distillation tests (no downloads, CPU only)."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import torch
from transformers import Dinov2Config

from gutteil.data.visa import read_split_csv
from gutteil.distill.cache import CategoryCache, build_cache
from gutteil.distill.student import StudentConfig
from gutteil.distill.teacher import DinoTeacher
from tests.conftest import SyntheticVisa

TEACHER_SIZE = 56  # 4 x 4 patches of 14 px
STUDENT_SIZE = 32  # 4 x 4 cells at stride 8
CHANNELS = 16


def tiny_teacher() -> DinoTeacher:
    """A randomly initialised two-layer DINOv2 with 16 channels."""
    torch.manual_seed(0)
    cfg = Dinov2Config(
        hidden_size=CHANNELS,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        patch_size=14,
        image_size=TEACHER_SIZE,
    )
    return DinoTeacher.from_config(cfg)


def tiny_student_config() -> StudentConfig:
    """A student small enough to train in a test, with the tiny teacher's width."""
    return StudentConfig(
        stem=4, stage2=4, stage3=8, stage4=8, blocks3=1, blocks4=1, out_channels=CHANNELS
    )


def tiny_cache(
    visa: SyntheticVisa,
    cache_dir: Path,
    image_size: int = STUDENT_SIZE,
    teacher_size: int = TEACHER_SIZE,
) -> dict[str, CategoryCache]:
    """Cache of the synthetic dataset's train-good images, encoded by the tiny teacher."""
    samples = read_split_csv(visa.csv)
    return build_cache(
        root=visa.root,
        samples=samples,
        categories=visa.categories,
        cache_dir=cache_dir,
        teacher=tiny_teacher(),
        device=torch.device("cpu"),
        image_size=image_size,
        teacher_size=teacher_size,
        teacher_id="tiny-random",
        data_fingerprint="synthetic",
        batch_size=8,
    )


def loopback_for_gloo() -> None:
    """Bind gloo to the loopback interface (avoids a hostname lookup on CI machines)."""
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")


def exp009_results(results: Path, visa: SyntheticVisa, image_size: int = 64) -> None:
    """EXP-009.json and EXP-009-latency.json next to an EXP-001.json run on ``visa``.

    Tiny students on seeds 0 and 1, calibration floor 100 (so alpha = 1 % is certifiable),
    for the figure tests. ``results`` must already hold EXP-001.json and EXP-001/scores.csv.
    """
    from gutteil.distill.experiment import run_distill_evaluation
    from gutteil.distill.latency import run_latency
    from gutteil.distill.train import TrainConfig, train_student
    from gutteil.features import PatchEmbedder
    from gutteil.roi_eval import run_roi_experiment
    from tests.conftest import TinyTrunk

    work = results / "_distill"
    run_roi_experiment(
        categories=visa.categories,
        seeds=(0, 1),
        out_json=work / "EXP-004.json",
        scores_csv=work / "EXP-004" / "scores.csv",
        data_root=visa.root,
        split_csv=visa.csv,
        data_fingerprint={"combined": "fixture"},
        command="pytest",
        image_size=image_size,
        device_name="cpu",
        tracking=False,
        n_boot=20,
        embedder=PatchEmbedder(TinyTrunk()),
    )
    teacher_size = image_size // 8 * 14
    tiny_cache(visa, work / "cache", image_size, teacher_size)
    samples = read_split_csv(visa.csv)
    for seed in (0, 1):
        cfg = TrainConfig(
            cache_dir=work / "cache",
            out_dir=work / "students",
            categories=visa.categories,
            seed=seed,
            epochs=1,
            batch_size=4,
            student=tiny_student_config(),
        )
        summary = train_student(cfg, samples, device=torch.device("cpu"))
        (work / "students" / f"train-seed{seed}.json").write_text(json.dumps(summary))
    common = {
        "data_root": visa.root,
        "split_csv": visa.csv,
        "data_fingerprint": {"combined": "fixture"},
        "command": "pytest",
        "samples": samples,
        "teacher": tiny_teacher(),
        "image_size": image_size,
        "teacher_size": teacher_size,
    }
    run_latency(
        category=visa.categories[0],
        seed=0,
        coreset_ratios=(0.1,),
        students_dir=work / "students",
        teacher_dir=work,
        work_dir=work / "onnx",
        out_json=results / "EXP-009-latency.json",
        runs=3,
        tracking=False,
        n_quant_calibration=4,
        patchcore_embedder=PatchEmbedder(TinyTrunk()),
        **common,
    )
    run_distill_evaluation(
        experiment="EXP-009",
        categories=visa.categories,
        seeds=(0, 1),
        students_dir=work / "students",
        teacher_dir=work,
        cache_dir=work / "cache",
        baseline_json=results / "EXP-001.json",
        baseline_scores=results / "EXP-001" / "scores.csv",
        out_json=results / "EXP-009.json",
        scores_csv=results / "EXP-009" / "scores.csv",
        work_dir=work / "eval",
        device_name="cpu",
        tracking=False,
        n_boot=20,
        teacher_knn_seeds=(0,),
        latency_json=results / "EXP-009-latency.json",
        roi_baseline_json=work / "EXP-004.json",
        roi_baseline_scores=work / "EXP-004" / "scores.csv",
        **common,
    )
    shutil.rmtree(work)
