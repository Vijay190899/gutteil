"""PatchCore (Roth et al., CVPR 2022), written from the paper rather than imported.

Three pieces:

* ``greedy_coreset`` picks a subset of good-part patch embeddings that covers the full set
  well (k-center greedy). Distances during selection are computed on a random Gaussian
  projection to ``projection_dim`` dimensions, stored in float16, to save memory and time.
* ``PatchCoreScorer`` holds the memory bank and turns patch embeddings into nearest-neighbour
  distances, a Gaussian-smoothed anomaly map and an image score (the largest patch score).
* ``PatchCoreModel`` chains the embedder and the scorer into one module, which is what gets
  exported to ONNX for the edge runner.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from gutteil.logs import get_logger

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class PatchCoreConfig:
    """Hyper-parameters of the baseline (defaults are the EXP-001 settings)."""

    image_size: int = 256
    coreset_ratio: float = 0.10
    projection_dim: int = 128
    k_neighbours: int = 1
    sigma: float = 4.0
    batch_size: int = 16
    max_patches: int | None = None
    backbone: str = "wrn50"

    def to_dict(self) -> dict[str, Any]:
        """Flat dictionary for logging."""
        return asdict(self)


def gaussian_kernel1d(sigma: float, truncate: float = 4.0) -> Tensor:
    """Normalised 1-D Gaussian with radius ``round(truncate * sigma)`` (as SciPy does)."""
    radius = int(truncate * sigma + 0.5)
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    return kernel / kernel.sum()


def random_projection(dim_in: int, dim_out: int, seed: int) -> Tensor | None:
    """Gaussian Johnson-Lindenstrauss projection matrix, or ``None`` if no reduction is needed."""
    if dim_in <= dim_out:
        return None
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(dim_in, dim_out, generator=gen) / math.sqrt(dim_out)


def project_chunks(
    chunks: Iterable[Tensor], n_rows: int, proj: Tensor | None, device: torch.device
) -> Tensor:
    """Project row chunks (each r x D, any dtype/device) into one float16 (N x d) device tensor."""
    z: Tensor | None = None
    pos = 0
    p = proj.to(device) if proj is not None else None
    for block in chunks:
        b = block.to(device=device, dtype=torch.float32)
        out = (b @ p if p is not None else b).to(torch.float16)
        if z is None:
            z = torch.empty((n_rows, out.shape[1]), dtype=torch.float16, device=device)
        z[pos : pos + out.shape[0]] = out
        pos += out.shape[0]
    if z is None or pos != n_rows:
        raise ValueError(f"expected {n_rows} rows, received {pos}")
    return z


def greedy_select(z: Tensor, n_select: int, seed: int = 0) -> Tensor:
    """k-center greedy selection on projected rows ``z`` (N x d); returns CPU indices.

    Each step adds the row furthest from the current selection. Squared distances use
    |a - b|^2 = |a|^2 + |b|^2 - 2ab: the norms are kept in float32, but the dot product
    ``z @ z[current]`` is returned in float16 (z is stored in float16 to halve memory traffic,
    FAIL-002), so each step's distances carry float16 rounding. ``z`` is centred first to keep
    the values small. The selection is therefore an approximation of exact greedy k-center on
    the projection (itself an approximation); FAIL-007 measures how close it stays.
    """
    n = z.shape[0]
    if n_select <= 0:
        raise ValueError("n_select must be positive")
    if n_select >= n:
        return torch.arange(n)
    gen = torch.Generator().manual_seed(seed)
    z = z - z.float().mean(dim=0).to(z.dtype)
    z_sq = z.float().pow(2).sum(dim=1)
    min_dist = torch.full((n,), float("inf"), device=z.device)
    selected = torch.empty(n_select, dtype=torch.long, device=z.device)
    current = torch.randint(n, (1,), generator=gen).to(z.device).squeeze(0)
    for i in range(n_select):
        selected[i] = current
        dist = z_sq - 2.0 * (z @ z[current]).float() + z_sq[current]
        torch.minimum(min_dist, dist, out=min_dist)
        current = torch.argmax(min_dist)
    return selected.cpu()


def greedy_coreset(
    features: Tensor,
    n_select: int,
    *,
    projection_dim: int = 128,
    seed: int = 0,
    device: torch.device | None = None,
    chunk: int = 65_536,
) -> Tensor:
    """Indices of a k-center greedy coreset of ``features`` (N x D), selected in projection."""
    device = device or features.device
    proj = random_projection(features.shape[1], projection_dim, seed)
    chunks = (features[i : i + chunk] for i in range(0, features.shape[0], chunk))
    z = project_chunks(chunks, features.shape[0], proj, device)
    return greedy_select(z, n_select, seed=seed)


def nearest_distance(
    queries: Tensor, bank: Tensor, bank_sq: Tensor, k: int = 1, chunk: int = 1024
) -> Tensor:
    """Euclidean distance from each query row to its nearest bank row (mean over ``k``)."""
    outs: list[Tensor] = []
    for start in range(0, queries.shape[0], chunk):
        q = queries[start : start + chunk]
        d2 = (q * q).sum(dim=1, keepdim=True) - 2.0 * (q @ bank.T) + bank_sq.unsqueeze(0)
        if k == 1:
            best = d2.min(dim=1).values.clamp_min(0.0).sqrt()
        else:
            best = d2.topk(k, dim=1, largest=False).values.clamp_min(0.0).sqrt().mean(dim=1)
        outs.append(best)
    return torch.cat(outs) if len(outs) > 1 else outs[0]


class PatchCoreScorer(nn.Module):
    """Memory bank + nearest-neighbour scoring + anomaly-map post-processing."""

    bank: Tensor
    bank_sq: Tensor
    kernel: Tensor
    roi: Tensor

    def __init__(
        self,
        memory_bank: Tensor,
        image_size: int,
        sigma: float = 4.0,
        k_neighbours: int = 1,
        roi: Tensor | None = None,
    ) -> None:
        super().__init__()
        if memory_bank.ndim != 2:
            raise ValueError("memory bank must be (M, D)")
        bank = memory_bank.float()
        self.register_buffer("bank", bank)
        self.register_buffer("bank_sq", bank.pow(2).sum(dim=1))
        self.register_buffer("kernel", gaussian_kernel1d(sigma))
        self.image_size = image_size
        self.k_neighbours = k_neighbours
        self.use_roi = roi is not None
        if roi is not None:
            if roi.ndim != 2:
                raise ValueError("roi must be a (h, w) patch mask")
            # A constant of the module, so it is exported inside the ONNX graph.
            self.register_buffer("roi", roi.float())

    def patch_scores(self, embeddings: Tensor) -> Tensor:
        """(B, D, h, w) embeddings -> (B, h, w) distances; zero outside the ROI, if any."""
        b, d, h, w = embeddings.shape
        q = embeddings.permute(0, 2, 3, 1).reshape(b * h * w, d).float()
        dist = nearest_distance(q, self.bank, self.bank_sq, k=self.k_neighbours)
        scores = dist.reshape(b, h, w)
        if self.use_roi:
            if tuple(self.roi.shape) != (h, w):
                raise ValueError(f"roi {tuple(self.roi.shape)} does not match grid {(h, w)}")
            scores = scores * self.roi
        return scores

    def anomaly_map(self, patch_scores: Tensor) -> Tensor:
        """Upsample patch scores to the input resolution and smooth with a Gaussian."""
        x = F.interpolate(
            patch_scores.unsqueeze(1),
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )
        r = (self.kernel.numel() - 1) // 2
        kx = self.kernel.view(1, 1, 1, -1)
        ky = self.kernel.view(1, 1, -1, 1)
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), kx)
        x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), ky)
        return x.squeeze(1)

    def forward(self, embeddings: Tensor) -> tuple[Tensor, Tensor]:
        """Return (image scores (B,), anomaly maps (B, H, W))."""
        ps = self.patch_scores(embeddings)
        return ps.flatten(1).max(dim=1).values, self.anomaly_map(ps)


class PatchCoreModel(nn.Module):
    """Embedder + scorer: images in [0, 1] -> (image score, anomaly map)."""

    def __init__(self, embedder: nn.Module, scorer: PatchCoreScorer) -> None:
        super().__init__()
        self.embedder = embedder
        self.scorer = scorer

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        """Score a batch of images."""
        scores, maps = self.scorer(self.embedder(images))
        return scores, maps


@torch.no_grad()
def build_memory_bank(
    store: Tensor,
    image_rows: Sequence[int],
    *,
    coreset_ratio: float,
    projection_dim: int,
    seed: int,
    device: torch.device,
    images_per_chunk: int = 64,
    max_patches: int | None = None,
) -> Tensor:
    """Coreset-subsample the patches of selected images into a float32 memory bank.

    ``store`` holds per-image patch embeddings (n_images x P x D, usually float16 on the CPU);
    only the rows listed in ``image_rows`` (the fit set) are used. The fit patches are never
    copied as a whole: they are projected chunk by chunk and only the selected rows gathered.

    ``max_patches`` caps the candidate pool for the greedy search: if the fit set has more
    patches, a seeded uniform sample of ``max_patches`` of them is used, and the coreset ratio
    applies to that sample. This bounds the device memory of the projection
    (``max_patches x projection_dim`` float16) at higher resolutions. EXP-001 did not need it.
    """
    rows = torch.as_tensor(list(image_rows), dtype=torch.long)
    n_img, per_img, dim = len(rows), store.shape[1], store.shape[2]
    n = n_img * per_img
    proj = random_projection(dim, projection_dim, seed)
    pool: Tensor | None = None
    if max_patches is not None and n > max_patches:
        gen = torch.Generator().manual_seed(seed + 1)
        pool = torch.randperm(n, generator=gen)[:max_patches].sort().values
        step = images_per_chunk * per_img
        chunks = (
            store[rows[pool[i : i + step] // per_img], pool[i : i + step] % per_img]
            for i in range(0, max_patches, step)
        )
        n_pool = max_patches
    else:
        chunks = (
            store[rows[i : i + images_per_chunk]].reshape(-1, dim)
            for i in range(0, n_img, images_per_chunk)
        )
        n_pool = n
    n_select = max(1, round(coreset_ratio * n_pool))
    z = project_chunks(chunks, n_pool, proj, device)
    idx = greedy_select(z, n_select, seed=seed)
    del z
    flat = pool[idx] if pool is not None else idx
    bank = store[rows[flat // per_img], flat % per_img].float()
    log.info(
        "coreset_built",
        extra={"patches": n, "pool": n_pool, "bank_size": int(bank.shape[0])},
    )
    return bank
