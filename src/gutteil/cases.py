"""Per-case artefacts for the failure-case figure, rebuilt from the EXP-001 seed-0 model.

EXP-001 keeps image scores, not anomaly maps. For the handful of cases a figure shows, this
module rebuilds the seed-0 memory bank of the category (same split, seed and coreset as
EXP-001, so the model is the same), scores the chosen test images, checks that the scores
reproduce ``results/EXP-001/scores.csv``, and writes for each case:

* ``<case>_image.png``: the input at 256 x 256 (VisA, CC BY 4.0, resized),
* ``<case>_mask.png``: the ground-truth defect mask at 256 x 256 (white = defect),
* ``<case>_map.png``: the anomaly map divided by the threshold tau, 8-bit, value / 100 = map/tau
  (so 100 = tau, clipped at 2.55 tau),

plus ``manifest.json`` with scores, thresholds, the reproduction check and provenance.
"""

from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from gutteil.data.splits import make_split
from gutteil.data.visa import Sample, load_image, load_mask
from gutteil.device import select_device
from gutteil.evaluate import embed_samples, load_catalogue, score_store
from gutteil.features import PatchEmbedder, WideResNetTrunk
from gutteil.logs import get_logger
from gutteil.patchcore import PatchCoreScorer, build_memory_bank
from gutteil.tracking import git_sha, run_metadata, write_json

log = get_logger(__name__)


def choose_cases(results: Mapping[str, Any], per_kind: int = 3) -> list[tuple[str, str, str]]:
    """(category, kind, image stem) for the worst-escape and worst-FRR categories' saved cases."""
    figs = set(results["figures"])
    chosen: list[tuple[str, str, str]] = []
    for kind, key in (("escape", "escape"), ("false-reject", "frr")):
        order = sorted(results["categories"], key=lambda c: -c["alpha_a01"][key]["estimate"])
        n = 0
        for c in order:
            hits = sorted(f for f in figs if f.startswith(f"{c['category']}_{kind}_"))
            if hits:
                stem = hits[0].removesuffix(".png").split("_")[-1]
                chosen.append((c["category"], kind, stem))
                n += 1
            if n == per_kind:
                break
    return chosen


def export_cases(
    *,
    results_json: Path,
    scores_csv: Path,
    data_root: Path,
    split_csv: Path,
    out_dir: Path,
    data_fingerprint: Mapping[str, str] | None,
    command: str,
    embedder: PatchEmbedder | None = None,
    samples: Sequence[Sample] | None = None,
) -> dict[str, Any]:
    """Rebuild the seed-0 models of the chosen categories and write the case files."""
    start = time.perf_counter()
    code_version = git_sha()
    res = json.loads(results_json.read_text(encoding="utf-8"))
    pc = res["config"]["patchcore"]
    seed = res["meta"]["seeds"][0]
    size = pc["image_size"]
    stored: dict[tuple[str, str], float] = {}
    with scores_csv.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["set"] == "test" and int(row["seed"]) == seed:
                stored[(row["category"], Path(row["image"]).stem)] = float(row["score"])
    thresholds = {
        r["category"]: r["thresholds"]["0.01"]["threshold"]
        for r in res["per_seed"]
        if r["seed"] == seed
    }
    cases = choose_cases(res)
    by_cat: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for cat, kind, stem in cases:
        by_cat[cat].append((kind, stem))
    catalogue = list(samples) if samples is not None else load_catalogue(split_csv)
    device = select_device("auto")
    emb = (embedder or PatchEmbedder(WideResNetTrunk(pretrained=True))).to(device).eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    for cat, wanted in by_cat.items():
        split = make_split(catalogue, cat, seed)
        test = {Path(s.image).stem: s for s in split.test}
        picked = [test[stem] for _, stem in wanted]
        with ThreadPoolExecutor(6) as pool:
            fit_store, grid = embed_samples(emb, data_root, list(split.fit), size, 16, device, pool)
            bank = build_memory_bank(
                fit_store,
                range(fit_store.shape[0]),
                coreset_ratio=pc["coreset_ratio"],
                projection_dim=pc["projection_dim"],
                seed=seed,
                device=device,
                max_patches=pc.get("max_patches"),
            )
            del fit_store
            store, _ = embed_samples(emb, data_root, picked, size, 16, device, pool)
        scorer = PatchCoreScorer(bank, size, pc["sigma"], pc["k_neighbours"]).to(device)
        scores, maps = score_store(scorer, store, None, grid, device, with_maps=True)
        assert maps is not None
        tau = thresholds[cat]
        for (kind, stem), sample, score, amap in zip(wanted, picked, scores, maps, strict=True):
            name = f"{cat}_{kind}_{stem}"
            Image.fromarray(load_image(data_root, sample, size)).save(
                out_dir / f"{name}_image.png", optimize=True
            )
            mask = load_mask(data_root, sample, size)
            Image.fromarray((mask * 255).astype(np.uint8)).save(
                out_dir / f"{name}_mask.png", optimize=True
            )
            rel = np.clip(np.round(amap / tau * 100), 0, 255).astype(np.uint8)
            Image.fromarray(rel).save(out_dir / f"{name}_map.png", optimize=True)
            ref = stored[(cat, stem)]
            entries.append(
                {
                    "case": name,
                    "category": cat,
                    "kind": kind,
                    "image": sample.image,
                    "score": float(score),
                    "stored_score": ref,
                    "reproduced": bool(abs(float(score) - ref) <= 1e-4 * max(1.0, abs(ref))),
                    "tau": tau,
                    "alpha": 0.01,
                    "seed": seed,
                }
            )
        log.info("cases_exported", extra={"category": cat, "cases": len(wanted)})
        del scorer
        if device.type == "mps":  # pragma: no cover - machine dependent
            torch.mps.empty_cache()
    manifest = {
        "meta": run_metadata(
            experiment="EXP-001 cases",
            command=command,
            seeds=[seed],
            data_fingerprint=data_fingerprint,
            wall_time_s=time.perf_counter() - start,
            extra={"device": device.type, "source_results": str(results_json)},
            code_version=code_version,
        ),
        "map_encoding": "8-bit, value / 100 = anomaly map / tau, clipped at 2.55",
        "cases": entries,
    }
    write_json(out_dir / "manifest.json", manifest)
    return manifest
