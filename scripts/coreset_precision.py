"""FAIL-007: how far does float16 greedy selection drift from float32?

Runs the greedy k-center selection twice on the same projected patches, once with float16
storage (as in ``gutteil.patchcore.greedy_select``) and once in float32, and compares the
covering radius (largest distance from any patch to its nearest selected patch, measured in
float32) and the overlap of the two selections.

    uv run python scripts/coreset_precision.py                     # synthetic patches, CPU
    uv run python scripts/coreset_precision.py --category cashew   # real VisA fit patches
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from gutteil.patchcore import greedy_select, project_chunks, random_projection


def greedy_fp32(z: torch.Tensor, n_select: int, seed: int) -> torch.Tensor:
    """Reference greedy selection with float32 storage and the same start point."""
    gen = torch.Generator().manual_seed(seed)
    z = z.float()
    z = z - z.mean(dim=0)
    z_sq = z.pow(2).sum(dim=1)
    min_dist = torch.full((z.shape[0],), float("inf"), device=z.device)
    selected = torch.empty(n_select, dtype=torch.long, device=z.device)
    current = torch.randint(z.shape[0], (1,), generator=gen).to(z.device).squeeze(0)
    for i in range(n_select):
        selected[i] = current
        dist = z_sq - 2.0 * (z @ z[current]) + z_sq[current]
        torch.minimum(min_dist, dist, out=min_dist)
        current = torch.argmax(min_dist)
    return selected.cpu()


def covering_radius(z: torch.Tensor, idx: torch.Tensor, chunk: int = 8192) -> float:
    """max_i min_j |z_i - z_sel_j| in float32."""
    zf = z.float()
    sel = zf[idx.to(z.device)]
    worst = 0.0
    for start in range(0, zf.shape[0], chunk):
        d = torch.cdist(zf[start : start + chunk], sel).min(dim=1).values
        worst = max(worst, float(d.max()))
    return worst


def real_patches(category: str, device: torch.device) -> torch.Tensor:
    from gutteil.data.splits import make_split  # noqa: PLC0415
    from gutteil.evaluate import embed_samples, load_catalogue  # noqa: PLC0415
    from gutteil.features import PatchEmbedder, WideResNetTrunk  # noqa: PLC0415

    samples = load_catalogue(Path("data/split_csv/1cls.csv"))
    split = make_split(samples, category, seed=0)
    emb = PatchEmbedder(WideResNetTrunk(pretrained=True)).to(device).eval()
    with ThreadPoolExecutor(6) as pool:
        store, _ = embed_samples(emb, Path("data/visa"), list(split.fit), 256, 16, device, pool)
    return store.reshape(-1, store.shape[2])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", default=None)
    parser.add_argument("--ratio", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    use_mps = args.category is not None and torch.backends.mps.is_available()
    device = torch.device("mps" if use_mps else "cpu")
    if args.category:
        feats = real_patches(args.category, device)
        source = f"VisA {args.category} fit patches (seed-0 split)"
    else:
        gen = torch.Generator().manual_seed(0)
        centres = torch.randn(50, 1024, generator=gen) * 3
        assign = torch.randint(50, (40_000,), generator=gen)
        feats = centres[assign] + torch.randn(40_000, 1024, generator=gen)
        source = "synthetic clustered patches (40,000 x 1,024)"
    proj = random_projection(feats.shape[1], 128, args.seed)
    chunks = (feats[i : i + 65_536] for i in range(0, feats.shape[0], 65_536))
    z16 = project_chunks(chunks, feats.shape[0], proj, device)
    n_select = max(1, round(args.ratio * feats.shape[0]))
    a = greedy_select(z16, n_select, seed=args.seed)
    b = greedy_fp32(z16.float(), n_select, seed=args.seed)
    first_diff = next((i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), None)
    overlap = len(set(a.tolist()) & set(b.tolist())) / n_select
    ra, rb = covering_radius(z16, a), covering_radius(z16, b)
    print(f"source: {source}; {feats.shape[0]} patches, {n_select} selected ({args.ratio:g})")
    print(f"first step where float16 and float32 selections differ: {first_diff}")
    print(f"overlap of selected sets: {overlap * 100:.1f} %")
    print(
        f"covering radius float16 / float32 selection: {ra:.3f} / {rb:.3f} ({(ra / rb - 1) * 100:+.2f} %)"
    )


if __name__ == "__main__":
    main()
