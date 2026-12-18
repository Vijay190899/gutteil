"""EXP-009 pipeline end to end on synthetic images: evaluation, paired comparison, gate, latency."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from gutteil import cli
from gutteil.data.visa import read_split_csv
from gutteil.distill import experiment as exp
from gutteil.distill.latency import run_latency
from gutteil.distill.train import TrainConfig, train_student
from gutteil.features import PatchEmbedder
from gutteil.paired import (
    auroc_pairs,
    paired_auroc_difference,
    paired_rate_difference,
)
from gutteil.roi_eval import run_roi_experiment
from gutteil.runner import run_evaluation
from tests.conftest import SyntheticVisa, TinyTrunk, make_synthetic_visa
from tests.distill_helpers import tiny_cache, tiny_student_config, tiny_teacher

SEEDS = (0, 1)
SIZE = 64  # 8 x 8 grid at stride 8
TEACHER = 112  # 8 x 8 patches of 14 px


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Synthetic data, PatchCore baselines (EXP-001 and EXP-004 formats), two tiny students."""
    root = tmp_path_factory.mktemp("exp009")
    # 100 calibration images certify alpha = 1 %, as in the real run.
    visa: SyntheticVisa = make_synthetic_visa(
        root / "visa", n_train=130, n_test_good=12, n_test_bad=12, seed=11
    )
    samples = read_split_csv(visa.csv)
    tiny_cache(visa, root / "cache", SIZE, TEACHER)
    common: dict[str, Any] = {
        "categories": ("candle",),
        "seeds": SEEDS,
        "image_size": SIZE,
        "device_name": "cpu",
        "tracking": False,
        "data_root": visa.root,
        "split_csv": visa.csv,
        "data_fingerprint": {"combined": "synthetic"},
        "command": "pytest",
        "n_boot": 50,
        "cache_dir": None,
        "embedder": PatchEmbedder(TinyTrunk()),
    }
    baseline = run_evaluation(
        experiment="EXP-BASE",
        coreset_ratio=0.1,
        out_json=root / "EXP-001.json",
        scores_csv=root / "base_scores.csv",
        figures_dir=root / "fig",
        **common,
    )
    roi_baseline = run_roi_experiment(
        out_json=root / "EXP-004.json", scores_csv=root / "EXP-004" / "scores.csv", **common
    )
    for seed in SEEDS:
        cfg = TrainConfig(
            cache_dir=root / "cache",
            out_dir=root / "students",
            categories=("candle",),
            seed=seed,
            epochs=2,
            batch_size=4,
            student=tiny_student_config(),
        )
        summary = train_student(cfg, samples, device=torch.device("cpu"))
        (root / "students" / f"train-seed{seed}.json").write_text(json.dumps(summary))
    kw: dict[str, Any] = {
        "experiment": "EXP-TEST",
        "categories": ("candle",),
        "seeds": SEEDS,
        "students_dir": root / "students",
        "teacher_dir": root / "unused",
        "cache_dir": root / "cache",
        "data_root": visa.root,
        "split_csv": visa.csv,
        "baseline_json": root / "EXP-001.json",
        "baseline_scores": root / "base_scores.csv",
        "work_dir": root / "work",
        "data_fingerprint": {"combined": "synthetic"},
        "command": "pytest",
        "device_name": "cpu",
        "n_boot": 50,
        "teacher_knn_seeds": (0,),
        "samples": samples,
        "teacher": tiny_teacher(),
        "image_size": SIZE,
        "teacher_size": TEACHER,
    }
    payload = exp.run_distill_evaluation(
        out_json=root / "EXP-009.json",
        scores_csv=root / "EXP-009" / "scores.csv",
        tracking=True,
        tracking_uri=f"sqlite:///{root / 'mlflow.db'}",
        roi_baseline_json=root / "EXP-004.json",
        roi_baseline_scores=root / "EXP-004" / "scores.csv",
        **kw,
    )
    return {
        "root": root,
        "visa": visa,
        "payload": payload,
        "baseline": baseline,
        "roi_baseline": roi_baseline,
        "kw": kw,
    }


def test_results_file_has_every_variant_and_the_baseline(pipeline: dict[str, Any]) -> None:
    payload = pipeline["payload"]
    on_disk = json.loads((pipeline["root"] / "EXP-009.json").read_text())
    assert on_disk["meta"]["experiment"] == "EXP-TEST"
    assert set(payload["variants"]) == {
        "student_knn",
        "student_knn_roi",
        "student_teacher_gap",
        "teacher_knn",
        "patchcore_exp001",
        "patchcore_roi_exp004",
    }
    assert payload["config"]["primary_variant"] == "student_knn_roi"
    assert 0 < payload["roi_coverage"]["candle"][0] <= 1
    assert payload["variants"]["student_knn"]["seeds"] == [0, 1]
    assert payload["variants"]["teacher_knn"]["seeds"] == [0]
    cat = payload["variants"]["student_knn"]["categories"][0]
    assert cat["n_test_good"] == 12
    assert cat["n_test_defective"] == 12
    assert set(payload["training"]) == {"0", "1"}
    assert len(payload["training"]["0"]["checkpoint_sha256"]) == 64
    assert payload["per_seed"]["student_knn"][0]["mlflow_run_id"]


def test_baselines_are_rebuilt_from_scores(pipeline: dict[str, Any]) -> None:
    rebuilt = pipeline["payload"]["variants"]["patchcore_roi_exp004"]["overall"]
    original = pipeline["roi_baseline"]["overall"]["roi"]
    for tag in ("alpha_a01", "alpha_a05"):
        assert rebuilt[tag]["escape_micro"]["estimate"] == pytest.approx(
            original[tag]["escape_micro"]["estimate"]
        )
    rebuilt = pipeline["payload"]["variants"]["patchcore_exp001"]["overall"]
    original = pipeline["baseline"]["overall"]
    for tag in ("alpha_a01", "alpha_a05"):
        assert rebuilt[tag]["frr_micro"]["estimate"] == pytest.approx(
            original[tag]["frr_micro"]["estimate"]
        )
        assert rebuilt[tag]["escape_micro"]["estimate"] == pytest.approx(
            original[tag]["escape_micro"]["estimate"]
        )


def test_paired_differences_match_the_two_summaries(pipeline: dict[str, Any]) -> None:
    payload = pipeline["payload"]
    paired = payload["paired_vs_patchcore"]["student_knn"]
    s = payload["variants"]["student_knn"]["overall"]["alpha_a05"]
    b = payload["variants"]["patchcore_exp001"]["overall"]["alpha_a05"]
    diff = paired["alpha_a05"]["escape_diff_micro"]
    expected = s["escape_micro"]["estimate"] - b["escape_micro"]["estimate"]
    assert diff["estimate"] == pytest.approx(expected)
    assert diff["ci_low"] <= diff["estimate"] <= diff["ci_high"]
    auc = paired["per_category"]["candle"]["image_auroc"]
    assert auc["diff"]["estimate"] == pytest.approx(auc["variant"] - auc["baseline"])
    # The teacher-kNN reference is paired with the baseline's seed 0 only.
    assert payload["paired_vs_patchcore"]["teacher_knn"]["baseline_seeds"] == [0]
    # ROI against ROI, no ROI against no ROI.
    assert payload["paired_vs_patchcore"]["student_knn_roi"]["baseline"] == "patchcore_roi_exp004"
    assert paired["baseline"] == "patchcore_exp001"
    assert "ROI" in payload["gate"]["comparison"]
    assert "no ROI" in payload["gate_no_roi"]["comparison"]


def test_scores_csv_and_resume(pipeline: dict[str, Any]) -> None:
    root = pipeline["root"]
    with (root / "EXP-009" / "scores.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert {r["variant"] for r in rows} == {
        "student_knn",
        "student_knn_roi",
        "student_teacher_gap",
        "teacher_knn",
    }
    # Every finished (variant, category, seed) is checkpointed for a resumed run.
    assert len(list((root / "work").glob("*.json"))) == 5


def test_gate_logic() -> None:
    def overall(esc: float, frr_low: float) -> dict[str, Any]:
        return {
            "alpha_a01": {
                "escape_micro": {"estimate": esc, "ci_low": esc - 0.02, "ci_high": esc + 0.02},
                "frr_micro": {"estimate": 0.01, "ci_low": frr_low, "ci_high": 0.02},
            }
        }

    base = overall(0.46, 0.007)
    latency = {
        "gate_coreset_ratio": 0.1,
        "graphs": {
            "student-0.1": {"variants": {"onnx_fp32": {"latency": {"p50_ms": 20.0}}}},
            "patchcore-0.1": {"variants": {"onnx_fp32": {"latency": {"p50_ms": 200.0}}}},
        },
    }
    ok = exp.stage1_gate(overall(0.47, 0.005), base, latency)
    assert ok["passed"] is True
    worse = exp.stage1_gate(overall(0.60, 0.005), base, latency)
    assert worse["passed"] is False
    assert worse["checks"]["escape"]["passed"] is False
    frr_broken = exp.stage1_gate(overall(0.40, 0.02), base, latency)
    assert frr_broken["checks"]["frr"]["passed"] is False
    unknown = exp.stage1_gate(overall(0.40, 0.005), base, None)
    assert unknown["passed"] is None


def test_merge_requires_same_images(pipeline: dict[str, Any]) -> None:
    root = pipeline["root"]
    parts = [
        exp.outcome_from_dict(json.loads(p.read_text()))
        for p in sorted((root / "work").glob("gap-*.json"))
    ]
    merged = exp.merge_seeds(parts)
    assert [s.seed for s in merged.seeds] == [0, 1]
    other = exp.replace(parts[1], test_keys=list(reversed(parts[1].test_keys)))
    with pytest.raises(ValueError, match="same category"):
        exp.merge_seeds([parts[0], other])


def test_latency_end_to_end(pipeline: dict[str, Any], tmp_path: Path) -> None:
    visa = pipeline["visa"]
    out = tmp_path / "lat.json"
    payload = run_latency(
        category="candle",
        seed=0,
        coreset_ratios=(0.1,),
        students_dir=pipeline["root"] / "students",
        teacher_dir=tmp_path,
        data_root=visa.root,
        split_csv=visa.csv,
        work_dir=tmp_path / "onnx",
        out_json=out,
        data_fingerprint=None,
        command="pytest",
        runs=3,
        tracking=False,
        n_quant_calibration=4,
        samples=read_split_csv(visa.csv),
        patchcore_embedder=PatchEmbedder(TinyTrunk()),
        teacher=tiny_teacher(),
        image_size=SIZE,
        teacher_size=TEACHER,
    )
    assert set(payload["graphs"]) == {"student-0.1", "patchcore-0.1"}
    for graph in payload["graphs"].values():
        assert graph["onnx_vs_torch_max_rel_diff"] < 1e-3
        assert set(graph["variants"]) == {"onnx_fp32", "onnx_int8_conv"}
    assert payload["graphs"]["student-0.1"]["feature_dim"] == 16
    assert payload["teacher"]["latency"]["runs"] == 3
    gate = exp.stage1_gate(
        pipeline["payload"]["variants"]["student_knn"]["overall"],
        pipeline["baseline"]["overall"],
        payload,
    )
    assert gate["checks"]["latency"]["coreset_ratio"] == 0.1
    assert json.loads(out.read_text())["meta"]["experiment"] == "EXP-009"


# --- paired statistics -----------------------------------------------------------------------


def test_paired_rate_difference() -> None:
    rng = np.random.default_rng(0)
    a = [rng.random((50, 2)) < 0.3, rng.random((30, 3)) < 0.3]
    same = paired_rate_difference(a, a, n_boot=200)
    assert same.estimate == 0.0
    assert same.low == same.high == 0.0
    b = [np.zeros((50, 1), dtype=bool), np.zeros((30, 1), dtype=bool)]
    diff = paired_rate_difference(a, b, n_boot=200)
    assert diff.estimate == pytest.approx(np.concatenate([x.mean(axis=1) for x in a]).mean())
    assert diff.low < diff.estimate < diff.high
    with pytest.raises(ValueError, match="same, non-zero number of groups"):
        paired_rate_difference(a, b[:1])
    with pytest.raises(ValueError, match="same, non-zero number of images"):
        paired_rate_difference([a[0]], [b[1]])


def test_auroc_pairs_matches_sklearn() -> None:
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(1)
    y = np.array([0] * 20 + [1] * 15)
    s = np.round(rng.normal(size=35) + y, 1)  # rounded: ties on purpose
    assert auroc_pairs(y, s) == pytest.approx(roc_auc_score(y, s))
    with pytest.raises(ValueError, match="both classes"):
        auroc_pairs(np.zeros(3), np.ones(3))


def test_paired_auroc_difference() -> None:
    rng = np.random.default_rng(2)
    y = np.array([0] * 30 + [1] * 30)
    good = rng.normal(size=(60, 2)) + y[:, None] * 2.0
    noise = rng.normal(size=(60, 1))
    cmp = paired_auroc_difference([y], [good], [noise], n_boot=200)
    assert cmp.a[0] > 0.8
    assert cmp.differences[0].low > 0
    assert cmp.mean_difference.estimate == pytest.approx(cmp.a[0] - cmp.b[0])


# --- command line ----------------------------------------------------------------------------


def test_distill_commands_pass_arguments_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gutteil.distill.cache as cache_mod
    import gutteil.distill.latency as lat_mod
    import gutteil.distill.teacher as teacher_mod
    import gutteil.distill.train as train_mod
    import gutteil.evaluate as eval_mod

    seen: dict[str, Any] = {}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(teacher_mod, "fetch_teacher", lambda d: seen.setdefault("fetch", d))
    monkeypatch.setattr(
        teacher_mod.DinoTeacher, "from_dir", classmethod(lambda cls, d: tiny_teacher())
    )
    monkeypatch.setattr(cache_mod, "build_cache", lambda **kw: seen.setdefault("cache", kw))
    monkeypatch.setattr(eval_mod, "load_catalogue", lambda p: [])
    monkeypatch.setattr(
        train_mod, "train_student", lambda cfg, s, **kw: seen.setdefault("train", cfg) and {}
    )
    monkeypatch.setattr(exp, "run_distill_evaluation", lambda **kw: seen.setdefault("exp009", kw))
    monkeypatch.setattr(lat_mod, "run_latency", lambda **kw: seen.setdefault("latency", kw))

    assert cli.main(["distill", "fetch-teacher", "--teacher-dir", "t"]) == 0
    assert seen["fetch"] == Path("t")
    assert cli.main(["distill", "cache", "--categories", "pcb1", "--device", "cpu"]) == 0
    assert seen["cache"]["categories"] == ("pcb1",)
    assert seen["cache"]["teacher_size"] == 448
    args = ["distill", "train", "--seed", "1", "--epochs", "3", "--device", "cpu", "--no-mlflow"]
    assert cli.main([*args, "--out-dir", "s"]) == 0
    assert seen["train"].seed == 1
    assert seen["train"].epochs == 3
    assert json.loads((tmp_path / "s" / "train-seed1.json").read_text())["experiment"] == "EXP-009"
    assert cli.main(["distill", "exp009", "--seeds", "0", "--latency", ""]) == 0
    assert seen["exp009"]["seeds"] == (0,)
    assert seen["exp009"]["latency_json"] is None
    assert cli.main(["distill", "latency", "--coreset-ratios", "0.01"]) == 0
    assert seen["latency"]["coreset_ratios"] == (0.01,)


def test_tables_script(pipeline: dict[str, Any], tmp_path: Path) -> None:
    import subprocess
    import sys

    root = pipeline["root"]
    out = subprocess.run(
        [sys.executable, "scripts/distill_tables.py", str(root / "EXP-009.json")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "Stage-1 gate at α = 1 %" in out
    assert "| candle |" in out
    assert "Student + ROI, kNN (primary)" in out
    assert "PatchCore WRN-50 + ROI (EXP-004)" in out
    assert "DINOv2 teacher, kNN, no ROI" in out


def test_without_roi_baseline_the_primary_is_plain_knn(pipeline: dict[str, Any]) -> None:
    root = pipeline["root"]
    payload = exp.run_distill_evaluation(
        out_json=root / "no-roi.json",
        scores_csv=root / "no-roi.csv",
        tracking=False,
        **pipeline["kw"],
    )  # every outcome resumes from the checkpoints of the first run
    assert payload["config"]["primary_variant"] == "student_knn"
    assert "student_knn_roi" not in payload["variants"]
    assert payload["gate"] == payload["gate_no_roi"]
