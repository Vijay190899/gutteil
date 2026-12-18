"""Print the EXP-008 markdown tables from its results JSON (numbers are never typed by hand).

uv run python scripts/exp008_tables.py results/EXP-008.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def sci(x: float) -> str:
    """0 stays '0'; anything else in scientific notation with two significant digits."""
    return "0" if x == 0 else f"{x:.1e}"


def parity(data: dict[str, Any]) -> None:
    print("**Identical pixels (PNG copies):**\n")
    print(
        "| Category | Precision | n | Max abs score diff | Identical scores | "
        "Verdict mismatches α = 1 % / 5 % | Input tensors bit-identical |"
    )
    print("|---|---|---|---|---|---|---|")
    for rec in data["categories"]:
        tensors = rec["preprocessing"]["png"]
        for prec, blk in rec["parity"].items():
            p = blk["png"]
            mm = " / ".join(str(v["verdict_mismatches"]) for v in p["by_alpha"].values())
            print(
                f"| {rec['category']} | {prec} | {p['n']} | {sci(p['max_abs_diff'])} | "
                f"{p['n_identical']} of {p['n']} | {mm} | "
                f"{tensors['n_bit_identical']} of {tensors['n']} |"
            )
    print("\n**Independent JPEG decoders (original files):**\n")
    print(
        "| Category | Precision | Max abs score diff | Max rel diff | Scores above 1e-5 | "
        "Verdict flips α = 1 % / 5 % | Input: max diff (grey levels) | Input: share of values differing |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for rec in data["categories"]:
        t = rec["preprocessing"]["jpeg"]
        for prec, blk in rec["parity"].items():
            j = blk["jpeg"]
            flips = " / ".join(str(v["verdict_mismatches"]) for v in j["by_alpha"].values())
            print(
                f"| {rec['category']} | {prec} | {sci(j['max_abs_diff'])} | "
                f"{sci(j['max_rel_diff'])} | {j['n_above_tol']} of {j['n']} | {flips} | "
                f"{t['max_diff_grey_levels']:.2f} | {t['mean_share_of_values_differing'] * 100:.1f} % |"
            )


def latency(data: dict[str, Any]) -> None:
    print("\n**Latency, batch 1, median over rounds:**\n")
    print(
        "| Category | Precision | Runner | Model p50 / p95 (ms) | End-to-end p50 / p95 (ms) | "
        "Start-up (ms) | Peak memory (MB) | Cold single image (s) |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for rec in data["categories"]:
        for prec, lat in rec["latency"].items():
            for who, label in (("cpp", "C++"), ("python", "Python")):
                s = lat[who]["summary"]
                print(
                    f"| {rec['category']} | {prec} | {label} | {s['model_p50_ms']:.1f} / "
                    f"{s['model_p95_ms']:.1f} | {s['end_to_end_p50_ms']:.1f} / "
                    f"{s['end_to_end_p95_ms']:.1f} | {s['startup_ms']:.0f} | "
                    f"{s['peak_rss_mb']:.0f} | {s['cold_start_s']:.2f} |"
                )
    print("\n**Per image over the whole test set (PNG, from the parity runs):**\n")
    print(
        "| Category | Precision | C++ total p50 / p95 (ms) | Python total p50 / p95 (ms) | "
        "C++ decode p50 | Python decode p50 |"
    )
    print("|---|---|---|---|---|---|")
    for rec in data["categories"]:
        for prec, blk in rec["parity"].items():
            c, p = blk["png"]["latency_cpp"], blk["png"]["latency_python"]
            print(
                f"| {rec['category']} | {prec} | {c['total_p50_ms']:.1f} / {c['total_p95_ms']:.1f} "
                f"| {p['total_p50_ms']:.1f} / {p['total_p95_ms']:.1f} | {c['decode_p50_ms']:.1f} | "
                f"{p['decode_p50_ms']:.1f} |"
            )
    loads = [
        x
        for rec in data["categories"]
        for lat in rec["latency"].values()
        for who in ("cpp", "python")
        for r in lat[who]["rounds"]
        for x in r["load_avg_1m"]
    ]
    print(f"\nLoad average (1 min) during the benches: {min(loads):.1f} to {max(loads):.1f}.")


def reference(data: dict[str, Any]) -> None:
    rows = [r for r in data["categories"] if r.get("exp002_reference")]
    if not rows:
        return
    print("\n**Memory bank in the package graph against EXP-002's export of the same setting:**\n")
    print("| Category | Package bank | EXP-002 bank | Identical | Max abs diff |")
    print("|---|---|---|---|---|")
    for r in rows:
        ref = r["exp002_reference"]
        a = " × ".join(map(str, ref["bank_shape"]))
        b = " × ".join(map(str, ref["reference_bank_shape"]))
        diff = "n/a" if ref["max_abs_diff"] is None else sci(ref["max_abs_diff"])
        print(
            f"| {r['category']} | {a} | {b} | {'yes' if ref['bank_identical'] else 'no'} | {diff} |"
        )


def main() -> None:
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    meta = data["meta"]
    fp = meta["data_fingerprint"]["combined"] if meta["data_fingerprint"] else "none"
    print(
        f"<!-- EXP-008 git {meta['git_sha'][:7]}, data {fp}, runner "
        f"{meta['runner']['runner']}, ONNX Runtime {meta['runner']['onnxruntime']} (C++) / "
        f"{meta['onnxruntime_python']} (Python), {meta['wall_time_s'] / 60:.0f} min -->\n"
    )
    parity(data)
    latency(data)
    reference(data)


if __name__ == "__main__":
    main()
