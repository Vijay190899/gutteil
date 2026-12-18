"""Teacher, student, cache and single-process training (tiny models, synthetic images)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from gutteil.data.splits import make_split
from gutteil.data.visa import read_split_csv
from gutteil.distill import teacher as teacher_mod
from gutteil.distill.cache import RowFile, open_category, train_good
from gutteil.distill.student import GatedResidual, StudentConfig, StudentNet, parameter_count
from gutteil.distill.teacher import DinoTeacher
from gutteil.distill.train import (
    DistEnv,
    TrainConfig,
    channel_stats,
    dist_env,
    forward_backward,
    load_checkpoint,
    load_student,
    lr_factor,
    no_buffer_sync,
    train_student,
    training_items,
    weights_digest,
)
from gutteil.errors import ChecksumMismatchError, DataContractError
from gutteil.tracking import Tracker
from tests.conftest import SyntheticVisa, make_synthetic_visa
from tests.distill_helpers import (
    CHANNELS,
    STUDENT_SIZE,
    TEACHER_SIZE,
    tiny_cache,
    tiny_student_config,
    tiny_teacher,
)


@pytest.fixture(scope="module")
def visa(tmp_path_factory: pytest.TempPathFactory) -> SyntheticVisa:
    return make_synthetic_visa(tmp_path_factory.mktemp("dvisa"), n_train=40, seed=5)


@pytest.fixture(scope="module")
def cache_dir(visa: SyntheticVisa, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("dcache")
    tiny_cache(visa, path)
    return path


# --- student ---------------------------------------------------------------------------------


def test_default_student_shape_and_size() -> None:
    model = StudentNet()
    assert 3_000_000 < parameter_count(model) < 4_000_000
    out = model(torch.rand(1, 3, 256, 256))
    assert out.shape == (1, 384, 32, 32)


def test_gated_residual_starts_as_identity() -> None:
    block = GatedResidual(4)
    x = torch.randn(2, 4, 5, 5)
    torch.testing.assert_close(block(x), x)
    block.gate.data.fill_(1.0)
    assert not torch.allclose(block(x), x)


def test_student_has_no_batch_norm() -> None:
    kinds = {type(m).__name__ for m in StudentNet(tiny_student_config()).modules()}
    assert not any("Norm" in k for k in kinds)


# --- teacher ---------------------------------------------------------------------------------


def test_teacher_grid_and_frozen() -> None:
    t = tiny_teacher()
    out = t(torch.rand(2, 3, TEACHER_SIZE, TEACHER_SIZE))
    assert out.shape == (2, CHANNELS, 4, 4)
    assert not any(p.requires_grad for p in t.parameters())
    t.train()
    assert not t.backbone.training
    with pytest.raises(ValueError, match="multiple of patch size"):
        t(torch.rand(1, 3, 50, 50))


def test_teacher_weights_are_pinned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_download(repo: str, name: str, *, revision: str, local_dir: Path) -> str:
        calls.append(f"{repo}/{name}@{revision}")
        (Path(local_dir) / name).write_bytes(b"not the real file")
        return str(Path(local_dir) / name)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    with pytest.raises(ChecksumMismatchError):
        teacher_mod.fetch_teacher(tmp_path / "t")
    assert calls == [f"facebook/dinov2-small/config.json@{teacher_mod.TEACHER_REVISION}"]
    with pytest.raises(ChecksumMismatchError):
        DinoTeacher.from_dir(tmp_path / "t")


def test_teacher_round_trip_from_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from gutteil.data.contracts import file_sha256

    src = tiny_teacher()
    src.backbone.save_pretrained(tmp_path, safe_serialization=True)
    shas = {n: file_sha256(tmp_path / n) for n in ("config.json", "model.safetensors")}
    monkeypatch.setattr(teacher_mod, "TEACHER_SHA256", shas)
    assert teacher_mod.fetch_teacher(tmp_path) == tmp_path  # present and verified: no download
    loaded = DinoTeacher.from_dir(tmp_path)
    x = torch.rand(1, 3, TEACHER_SIZE, TEACHER_SIZE)
    torch.testing.assert_close(loaded(x), src(x))


# --- cache -----------------------------------------------------------------------------------


def test_cache_rows_match_images_and_teacher(visa: SyntheticVisa, cache_dir: Path) -> None:
    samples = read_split_csv(visa.csv)
    cache = open_category(cache_dir, "candle")
    assert list(cache.keys) == [s.key for s in train_good(samples, "candle")]
    from gutteil.data.visa import load_image

    rows = [3, 0, 7]
    imgs = cache.images.read(rows)
    for i, r in enumerate(rows):
        expected = load_image(visa.root, train_good(samples, "candle")[r], STUDENT_SIZE)
        np.testing.assert_array_equal(imgs[i], expected)
    feats = cache.teacher.read([0])
    assert feats.shape == (1, CHANNELS, 4, 4)
    assert feats.dtype == np.float16
    cache.images.close()
    assert cache.images.read([1]).shape == (1, STUDENT_SIZE, STUDENT_SIZE, 3)  # reopens


def test_cache_is_reused_and_rebuilt_when_stale(visa: SyntheticVisa, tmp_path: Path) -> None:
    first = tiny_cache(visa, tmp_path)["candle"]
    stamp = first.teacher.path.stat().st_mtime_ns
    tiny_cache(visa, tmp_path)  # current: nothing rewritten
    assert first.teacher.path.stat().st_mtime_ns == stamp
    manifest = tmp_path / "candle.json"
    raw = json.loads(manifest.read_text())
    raw["teacher"] = "another-teacher"
    manifest.write_text(json.dumps(raw))
    tiny_cache(visa, tmp_path)  # stale: rebuilt
    assert json.loads(manifest.read_text())["teacher"] == "tiny-random"
    raw = json.loads(manifest.read_text())
    raw["complete"] = False
    manifest.write_text(json.dumps(raw))
    with pytest.raises(DataContractError, match="incomplete"):
        open_category(tmp_path, "candle")


def test_rowfile_rejects_truncated_rows(tmp_path: Path) -> None:
    path = tmp_path / "x.f16"
    np.arange(10, dtype=np.float16).tofile(path)
    rf = RowFile(path, (4,), np.float16)
    assert len(rf) == 2
    np.testing.assert_array_equal(rf.read([1])[0], np.arange(4, 8, dtype=np.float16))
    with pytest.raises(DataContractError, match="truncated"):
        rf.read([2])
    import pickle

    assert pickle.loads(pickle.dumps(rf)).read([0]).shape == (1, 4)


# --- training --------------------------------------------------------------------------------


def test_training_items_never_touch_calibration(visa: SyntheticVisa, cache_dir: Path) -> None:
    samples = read_split_csv(visa.csv)
    caches = {"candle": open_category(cache_dir, "candle")}
    train, val = training_items(samples, caches, seed=1, val_fraction=0.1, min_cal=20)
    split = make_split(samples, "candle", 1, min_cal=20)
    keys = caches["candle"].keys
    used = {keys[r] for _, r in train} | {keys[r] for _, r in val}
    assert used == {s.key for s in split.fit}
    assert not used & {s.key for s in split.calibration}
    assert not set(train) & set(val)
    assert len(val) == round(0.1 * len(split.fit))


def test_channel_stats_match_numpy(cache_dir: Path) -> None:
    caches = {"candle": open_category(cache_dir, "candle")}
    items = [("candle", r) for r in range(5)]
    mean, std = channel_stats(caches, items, chunk=2)
    feats = caches["candle"].teacher.read(range(5)).astype(np.float64)
    flat = feats.transpose(1, 0, 2, 3).reshape(CHANNELS, -1)
    np.testing.assert_allclose(mean.numpy(), flat.mean(axis=1), rtol=1e-5)
    np.testing.assert_allclose(std.numpy(), flat.std(axis=1), rtol=1e-4)
    with pytest.raises(ValueError, match="no teacher features"):
        channel_stats(caches, [])


def test_lr_schedule() -> None:
    assert lr_factor(0, 100, 10) == pytest.approx(0.1)
    assert lr_factor(9, 100, 10) == pytest.approx(1.0)
    assert lr_factor(10, 100, 10) == pytest.approx(1.0)
    assert lr_factor(100, 100, 10) == pytest.approx(0.01)
    assert lr_factor(55, 100, 10) == pytest.approx(0.505)


def test_dist_env_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    assert dist_env() == DistEnv(0, 1, 0)
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "1")
    env = dist_env()
    assert env.distributed
    assert not env.is_main
    assert set(no_buffer_sync().values()) == {False}


def test_forward_backward_with_grad_scaler() -> None:
    model = StudentNet(tiny_student_config())
    x = torch.rand(2, 3, STUDENT_SIZE, STUDENT_SIZE)
    t = torch.randn(2, CHANNELS, 4, 4)
    loss = forward_backward(model, x, t, torch.amp.GradScaler("cpu"))
    assert loss.dtype == torch.float32
    assert all(p.grad is not None for p in model.parameters())


def _cfg(cache_dir: Path, out: Path, **kw: object) -> TrainConfig:
    base: dict[str, object] = {
        "cache_dir": cache_dir,
        "out_dir": out,
        "categories": ("candle",),
        "seed": 0,
        "epochs": 2,
        "batch_size": 4,
        "lr": 3e-3,
        "min_cal": 20,
        "student": tiny_student_config(),
    }
    base.update(kw)
    return TrainConfig(**base)  # type: ignore[arg-type]


def test_single_process_training_checkpoints_and_resumes(
    visa: SyntheticVisa, cache_dir: Path, tmp_path: Path
) -> None:
    samples = read_split_csv(visa.csv)
    tracker = Tracker("EXP-TEST", uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    cfg = _cfg(cache_dir, tmp_path / "ckpt")
    summary = train_student(cfg, samples, device=torch.device("cpu"), tracker=tracker)
    assert summary["epochs_run"] == 2
    assert summary["mlflow_run_id"]
    assert np.isfinite(summary["final_val_loss"])
    assert summary["history"][-1]["train_loss"] < summary["history"][0]["train_loss"] * 1.5
    student, raw = load_student(tmp_path / "ckpt" / "student-seed0.pt")
    assert weights_digest(student) == summary["weights_sha256"]
    assert raw["target_std"].shape == (CHANNELS,)
    assert raw["items_sha256"] == summary["items_sha256"]
    # Same run again: resumes after the last finished epoch and trains nothing more.
    again = train_student(cfg, samples, device=torch.device("cpu"))
    assert again["weights_sha256"] == summary["weights_sha256"]
    assert again["steps"] == summary["steps"]
    # A longer run does not reuse the checkpoint of a different configuration.
    longer = train_student(
        _cfg(cache_dir, tmp_path / "ckpt", epochs=3, max_steps=2),
        samples,
        device=torch.device("cpu"),
    )
    assert longer["steps"] == 2
    bad = tmp_path / "bad.pt"
    torch.save({"format": 99}, bad)
    with pytest.raises(ValueError, match="checkpoint format"):
        load_checkpoint(bad)


def test_training_refuses_impossible_settings(
    visa: SyntheticVisa, cache_dir: Path, tmp_path: Path
) -> None:
    samples = read_split_csv(visa.csv)
    with pytest.raises(ValueError, match="CUDA"):
        train_student(_cfg(cache_dir, tmp_path, amp=True), samples, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="one batch"):
        train_student(
            _cfg(cache_dir, tmp_path, batch_size=10_000), samples, device=torch.device("cpu")
        )


def test_student_config_round_trip() -> None:
    cfg = StudentConfig(stem=8)
    assert StudentConfig(**cfg.to_dict()) == cfg


def test_resolve_device_knows_cuda() -> None:
    from gutteil.distill.train import resolve_device

    assert resolve_device("cpu").type == "cpu"
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="no CUDA device"):
            resolve_device("cuda")
