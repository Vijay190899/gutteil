"""Every chart is checked like a reviewer would: accessible, inside the canvas, no colliding
text, nothing below 12 px, only house colours, and byte-identical across renders.

Charts are rendered from a synthetic fixture (always) and from the committed results files
(when present), so CI checks the real README charts too.
"""

from __future__ import annotations

import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gutteil import charts, style
from gutteil.edge import run_edge_benchmark
from gutteil.features import PatchEmbedder
from gutteil.roi_eval import run_roi_experiment
from gutteil.runner import run_evaluation
from tests.conftest import SyntheticVisa, TinyTrunk
from tests.distill_helpers import exp009_results
from tests.test_scripts import _run

ROOT = Path(__file__).resolve().parents[1]
SVG_NS = "{http://www.w3.org/2000/svg}"


@pytest.fixture(scope="module")
def fixture_results(
    synthetic_visa: SyntheticVisa, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """A results/ directory with every file the charts read, built from synthetic data."""
    res = tmp_path_factory.mktemp("results")
    common = {
        "categories": ("candle",),
        "image_size": 64,
        "data_root": synthetic_visa.root,
        "split_csv": synthetic_visa.csv,
        "command": "pytest",
    }
    run_evaluation(
        experiment="EXP-001",
        seeds=(0, 1),
        coreset_ratio=0.1,
        device_name="cpu",
        tracking=False,
        out_json=res / "EXP-001.json",
        scores_csv=res / "EXP-001" / "scores.csv",
        figures_dir=res / "figures",
        data_fingerprint={"combined": "fixture"},
        n_boot=20,
        cache_dir=None,
        embedder=PatchEmbedder(TinyTrunk()),
        min_cal=100,
        **common,
    )
    for out, ratio, all_ops in (("EXP-002.json", 0.1, True), ("EXP-002-bank10.json", 0.2, False)):
        run_edge_benchmark(
            seed=0,
            coreset_ratio=ratio,
            work_dir=res / "onnx",
            out_json=res / out,
            data_fingerprint={"combined": "fixture"},
            latency_runs=3,
            tracking=False,
            n_quant_calibration=4,
            int8_all=all_ops,
            embedder=PatchEmbedder(TinyTrunk()),
            **common,
        )
    shutil.rmtree(res / "onnx")
    e1, sc = str(res / "EXP-001.json"), str(res / "EXP-001" / "scores.csv")
    _run("scripts/literature_check.py", e1, sc, "--out", str(res / "literature.json"))
    _run(
        "scripts/pac_analysis.py",
        sc,
        "--results",
        e1,
        "--curve-out",
        str(res / "calibration-size.json"),
    )
    _run("scripts/tradeoff.py", e1, sc, "--out", str(res / "EXP-001-tradeoff.json"))
    _run(
        "scripts/exchangeability.py",
        sc,
        "--results",
        e1,
        "--out",
        str(res / "EXP-001-exchangeability.json"),
    )
    run_roi_experiment(
        seeds=(0, 1),
        out_json=res / "EXP-004.json",
        scores_csv=res / "EXP-004" / "scores.csv",
        data_fingerprint={"combined": "fixture"},
        device_name="cpu",
        tracking=False,
        n_boot=20,
        embedder=PatchEmbedder(TinyTrunk()),
        **common,
    )
    _run(
        "scripts/gate_report.py",
        str(res / "EXP-004" / "scores.csv"),
        "--results",
        str(res / "EXP-004.json"),
        "--variant",
        "roi",
        "--out",
        str(res / "EXP-005.json"),
    )
    exp009_results(res, synthetic_visa)
    return res


def _sources() -> list[str]:
    srcs = ["fixture"]
    if all((ROOT / "results" / s).exists() for c in charts.CHARTS for s in c.sources):
        srcs.append("committed")
    return srcs


@pytest.fixture(scope="module", params=_sources())
def rendered(
    request: pytest.FixtureRequest, fixture_results: Path, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Path]:
    results = fixture_results if request.param == "fixture" else ROOT / "results"
    out = tmp_path_factory.mktemp(f"assets-{request.param}")
    written = charts.render_all(results, out)
    expected = {c.name for c in charts.CHARTS if all((results / s).exists() for s in c.sources)}
    assert {p.name for p in written} == expected
    assert len(expected) >= len(charts.CHARTS) - 1  # the synthetic run may have no failure PNGs
    return {p.name: p for p in written} | {"__results__": results}  # type: ignore[dict-item]


def _svgs(rendered: dict[str, Path]) -> list[Path]:
    return [p for n, p in rendered.items() if n.endswith(".svg")]


def _text_boxes(root: ET.Element) -> list[tuple[str, float, float, float, float, float]]:
    boxes = []
    for el in root.iter(f"{SVG_NS}text"):
        text = "".join(el.itertext()).strip()
        if not text:
            continue
        css = el.get("style", "")
        size = float(re.search(r"font-size:\s*([\d.]+)px", css).group(1))  # type: ignore[union-attr]
        bold = any(f"font-weight: {w}" in css for w in ("600", "700", "bold"))
        anchor = (re.search(r"text-anchor:\s*(\w+)", css) or ["", "start"])[1]
        x, y = float(el.get("x", 0)), float(el.get("y", 0))
        w = len(text) * size * (0.60 if bold else 0.56)
        x0 = {"start": x, "middle": x - w / 2, "end": x - w}[anchor]
        boxes.append((text, size, x0, y - size, x0 + w, y + 0.2 * size))
    return boxes


def test_svg_structure_and_background(rendered: dict[str, Path]) -> None:
    for path in _svgs(rendered):
        root = ET.parse(path).getroot()
        assert root.get("role") == "img", path.name
        assert root.find(f"{SVG_NS}title") is not None
        assert root.find(f"{SVG_NS}desc") is not None
        w, h = (float(v) for v in root.get("viewBox", "").split()[2:])
        assert w == style.WIDTH
        rect = root.find(f"{SVG_NS}rect")
        assert rect is not None
        assert float(rect.get("width", 0)) == w
        assert float(rect.get("height", 0)) == h
        assert path.stat().st_size < 42_000, f"{path.name} is {path.stat().st_size} bytes"


def test_text_is_large_enough_inside_canvas_and_never_overlaps(rendered: dict[str, Path]) -> None:
    for path in _svgs(rendered):
        root = ET.parse(path).getroot()
        w, h = (float(v) for v in root.get("viewBox", "").split()[2:])
        boxes = _text_boxes(root)
        for text, size, x0, y0, x1, y1 in boxes:
            assert size >= 12, f"{path.name}: {text!r} at {size}px"
            inside = x0 >= 8 and x1 <= w - 8 and y0 >= 8 and y1 <= h - 8
            assert inside, f"{path.name}: {text!r} leaves the canvas"
        for i, a in enumerate(boxes):
            for b in boxes[i + 1 :]:
                overlap = a[2] < b[4] and b[2] < a[4] and a[3] < b[5] and b[3] < a[5]
                assert not overlap, f"{path.name}: {a[0]!r} overlaps {b[0]!r}"


def test_only_house_colours(rendered: dict[str, Path]) -> None:
    for path in _svgs(rendered):
        svg = path.read_text()
        used = {c.lower() for c in re.findall(r"(?:fill|stroke)(?::\s*|=\")(#[0-9a-fA-F]{6})", svg)}
        assert used <= style.PALETTE, f"{path.name}: {sorted(used - style.PALETTE)}"


def test_svg_font_is_the_house_stack(rendered: dict[str, Path]) -> None:
    for path in _svgs(rendered):
        svg = path.read_text()
        assert "DejaVu" not in svg
        assert "'Inter'" not in svg  # the family is the stack in one CSS rule
        assert style.FONT_STACK in svg


def test_rendering_is_deterministic(rendered: dict[str, Path], tmp_path: Path) -> None:
    results: Path = rendered["__results__"]  # type: ignore[assignment]
    again = {p.name: p for p in charts.render_all(results, tmp_path)}
    for name, path in rendered.items():
        if name.endswith(".svg"):
            assert path.read_bytes() == again[name].read_bytes(), name


def test_failure_grid_png(rendered: dict[str, Path]) -> None:
    if "failure-cases.png" not in rendered:
        pytest.skip("no failure-case PNGs in this results directory")
    path = rendered["failure-cases.png"]
    with Image.open(path) as img:
        assert img.size[0] == style.WIDTH
        assert img.mode == "P"
    assert path.stat().st_size < 350_000


def test_check_fresh_detects_stale_charts(fixture_results: Path, tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    charts.render_all(fixture_results, assets)
    assert charts.check_fresh(fixture_results, assets, tmp_path / "scratch") == []
    svg = next(assets.glob("*.svg"))
    svg.write_text(svg.read_text().replace("</svg>", "<!-- edited --></svg>"))
    assert charts.check_fresh(fixture_results, assets, tmp_path / "scratch2") == [svg.name]


def test_png_comparison_tolerates_nothing_big(tmp_path: Path) -> None:
    a = np.zeros((10, 10, 3), dtype=np.uint8)
    Image.fromarray(a).save(tmp_path / "a.png")
    Image.fromarray(a).save(tmp_path / "b.png")
    assert charts._same(tmp_path / "a.png", tmp_path / "b.png")
    Image.fromarray(a + 200).save(tmp_path / "c.png")
    assert not charts._same(tmp_path / "a.png", tmp_path / "c.png")
    Image.fromarray(np.zeros((5, 5, 3), dtype=np.uint8)).save(tmp_path / "d.png")
    assert not charts._same(tmp_path / "a.png", tmp_path / "d.png")


def test_nice_ticks_and_formatting() -> None:
    assert style.nice_ticks(0, 16, 4) == [0.0, 5.0, 10.0, 15.0, 20.0]
    assert style.nice_ticks(0, 100, 4) == [0.0, 25.0, 50.0, 75.0, 100.0]
    assert style.signed(-1.25, 1) == "−1.2"
    assert style.pct(0.0123) == "1.2"
