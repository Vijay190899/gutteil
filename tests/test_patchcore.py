from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy import ndimage

from gutteil.features import PatchEmbedder, WideResNetTrunk, to_tensor_batch
from gutteil.patchcore import (
    PatchCoreConfig,
    PatchCoreModel,
    PatchCoreScorer,
    build_memory_bank,
    gaussian_kernel1d,
    greedy_coreset,
    greedy_select,
    nearest_distance,
    project_chunks,
    random_projection,
)


def _reference_greedy(x: np.ndarray, n_select: int, start: int) -> list[int]:
    chosen = [start]
    d = np.linalg.norm(x - x[start], axis=1)
    for _ in range(n_select - 1):
        nxt = int(np.argmax(d))
        chosen.append(nxt)
        d = np.minimum(d, np.linalg.norm(x - x[nxt], axis=1))
    return chosen


def test_greedy_select_matches_reference_without_projection() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 8)).astype(np.float32)
    idx = greedy_select(torch.from_numpy(x).half(), 20, seed=3).tolist()
    ref = _reference_greedy(x, 20, idx[0])
    assert idx == ref


def test_greedy_coreset_covers_clusters_and_is_deterministic() -> None:
    rng = np.random.default_rng(1)
    centres = rng.normal(scale=20, size=(5, 256))
    x = np.concatenate([c + rng.normal(size=(200, 256)) for c in centres]).astype(np.float32)
    feats = torch.from_numpy(x)
    a = greedy_coreset(feats, 5, projection_dim=32, seed=0)
    b = greedy_coreset(feats, 5, projection_dim=32, seed=0)
    assert a.tolist() == b.tolist()
    assert sorted({int(i) // 200 for i in a}) == [0, 1, 2, 3, 4]  # one point per cluster
    assert greedy_coreset(feats, 5000).tolist() == list(range(1000))
    with pytest.raises(ValueError, match="positive"):
        greedy_select(feats[:, :8].half(), 0)


def test_projection_helpers() -> None:
    assert random_projection(8, 16, 0) is None
    p = random_projection(64, 16, 0)
    assert p is not None
    assert p.shape == (64, 16)
    rows = torch.randn(10, 64)
    z = project_chunks([rows[:4], rows[4:]], 10, p, torch.device("cpu"))
    assert z.dtype == torch.float16
    assert z.shape == (10, 16)
    with pytest.raises(ValueError, match="expected 11"):
        project_chunks([rows], 11, p, torch.device("cpu"))


def test_nearest_distance_matches_cdist() -> None:
    torch.manual_seed(0)
    q = torch.randn(50, 16)
    bank = torch.randn(70, 16)
    expected = torch.cdist(q, bank).min(dim=1).values
    got = nearest_distance(q, bank, bank.pow(2).sum(1), k=1, chunk=7)
    torch.testing.assert_close(got, expected, atol=1e-4, rtol=1e-4)
    k3 = nearest_distance(q, bank, bank.pow(2).sum(1), k=3)
    expected3 = torch.cdist(q, bank).topk(3, largest=False).values.mean(1)
    torch.testing.assert_close(k3, expected3, atol=1e-4, rtol=1e-4)


def test_gaussian_kernel_matches_scipy() -> None:
    k = gaussian_kernel1d(4.0)
    assert k.numel() == 33
    assert float(k.sum()) == pytest.approx(1.0)
    impulse = np.zeros(65)
    impulse[32] = 1.0
    ref = ndimage.gaussian_filter1d(impulse, 4.0)[16:49]
    np.testing.assert_allclose(k.numpy(), ref, atol=1e-6)


def test_anomaly_map_smoothing_matches_scipy_away_from_border() -> None:
    bank = torch.zeros(1, 4)
    scorer = PatchCoreScorer(bank, image_size=64, sigma=2.0)
    patch = torch.zeros(1, 8, 8)
    patch[0, 4, 4] = 1.0
    amap = scorer.anomaly_map(patch)[0].numpy()
    up = torch.nn.functional.interpolate(
        patch.unsqueeze(1), size=(64, 64), mode="bilinear", align_corners=False
    )[0, 0].numpy()
    ref = ndimage.gaussian_filter(up, 2.0, mode="reflect")
    np.testing.assert_allclose(amap, ref, atol=1e-5)


def test_scorer_shapes_and_validation() -> None:
    with pytest.raises(ValueError, match="memory bank"):
        PatchCoreScorer(torch.zeros(3), image_size=32)
    scorer = PatchCoreScorer(torch.randn(20, 6), image_size=32)
    scores, maps = scorer(torch.randn(2, 6, 4, 4))
    assert scores.shape == (2,)
    assert maps.shape == (2, 32, 32)


def test_embedder_shapes(tiny_embedder: PatchEmbedder) -> None:
    x = torch.rand(2, 3, 64, 64)
    emb = tiny_embedder(x)
    assert emb.shape == (2, 16, 8, 8)
    assert tiny_embedder.embed_dim == 16
    tiny_embedder.train()
    assert not tiny_embedder.training  # frozen trunk stays in eval mode


def test_embedder_rejects_bad_reduction(tiny_embedder: PatchEmbedder) -> None:
    with pytest.raises(ValueError, match="divisible"):
        PatchEmbedder(tiny_embedder.trunk, layer3_reduction=3)


def test_wide_resnet_trunk_shapes_without_weights() -> None:
    trunk = WideResNetTrunk(pretrained=False)
    emb = PatchEmbedder(trunk)
    out = emb(torch.rand(1, 3, 64, 64))
    assert out.shape == (1, 1024, 8, 8)


def test_to_tensor_batch() -> None:
    imgs = [np.full((4, 4, 3), 255, dtype=np.uint8), np.zeros((4, 4, 3), dtype=np.uint8)]
    t = to_tensor_batch(imgs)
    assert t.shape == (2, 3, 4, 4)
    assert float(t[0].min()) == 1.0
    assert float(t[1].max()) == 0.0


def test_patchcore_detects_a_synthetic_defect(tiny_embedder: PatchEmbedder) -> None:
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:64, 0:64]
    base = (((yy // 8 + xx // 8) % 2) * 60 + 90).astype(np.float64)

    def make(defect: bool) -> np.ndarray:
        img = np.stack([base] * 3, -1) + rng.normal(0, 4, (64, 64, 3))
        if defect:
            img[20:34, 30:44] = [250, 30, 30]
        return np.clip(img, 0, 255).astype(np.uint8)

    train = to_tensor_batch([make(False) for _ in range(30)])
    with torch.no_grad():
        emb = tiny_embedder(train)
    store = emb.permute(0, 2, 3, 1).reshape(30, -1, emb.shape[1]).half()
    bank = build_memory_bank(
        store, range(30), coreset_ratio=0.25, projection_dim=8, seed=0, device=torch.device("cpu")
    )
    assert bank.shape == (round(0.25 * 30 * 64), 16)
    model = PatchCoreModel(tiny_embedder, PatchCoreScorer(bank, image_size=64))
    with torch.no_grad():
        good_scores, _ = model(to_tensor_batch([make(False) for _ in range(5)]))
        bad_scores, bad_maps = model(to_tensor_batch([make(True) for _ in range(5)]))
    assert float(bad_scores.min()) > float(good_scores.max())
    peak = np.unravel_index(int(bad_maps[0].argmax()), (64, 64))
    assert 14 <= peak[0] <= 40
    assert 24 <= peak[1] <= 50


def test_config_to_dict() -> None:
    cfg = PatchCoreConfig(coreset_ratio=0.01)
    assert cfg.to_dict()["coreset_ratio"] == 0.01


def test_memory_bank_with_patch_cap_uses_fit_rows_only() -> None:
    torch.manual_seed(0)
    store = torch.randn(10, 16, 8).half()
    store[[1, 3]] += 100.0  # rows outside the fit set must never reach the bank
    fit_rows = [0, 2, 4, 5, 6, 7, 8, 9]
    bank = build_memory_bank(
        store,
        fit_rows,
        coreset_ratio=0.5,
        projection_dim=4,
        seed=3,
        device=torch.device("cpu"),
        max_patches=40,
        images_per_chunk=2,
    )
    assert bank.shape == (20, 8)
    assert float(bank.abs().max()) < 50.0
    fit_rows_set = {tuple(r.tolist()) for i in fit_rows for r in store[i].float()}
    assert all(tuple(r.tolist()) in fit_rows_set for r in bank)
    uncapped = build_memory_bank(
        store, fit_rows, coreset_ratio=0.5, projection_dim=4, seed=3, device=torch.device("cpu")
    )
    assert uncapped.shape == (64, 8)


def test_wrn101_trunk_shapes_without_weights_and_unknown_arch() -> None:
    trunk = WideResNetTrunk(pretrained=False, arch="wrn101")
    assert PatchEmbedder(trunk)(torch.rand(1, 3, 64, 64)).shape == (1, 1024, 8, 8)
    with pytest.raises(ValueError, match="unknown backbone"):
        WideResNetTrunk(pretrained=False, arch="vit")
