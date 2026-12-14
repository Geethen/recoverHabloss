"""The labeller's cell (labeller/src/label/cell.ts) against src/label_cell.py's ``aef_cell``.

The labeller labels the ALPHAEARTH pixel (standard UTM zone, no MGRS exceptions), not the deployed
app's Sentinel-2/MGRS cell: in 32V and on Svalbard the two are different squares.

Same contract and the same method as tests/test_label_cell.py, which checks the deployed app's
app/js/cell.js: the TypeScript is bundled with esbuild (the one in the labeller's node_modules),
run in node, and compared with label_cell.py on many points -- zone edges, 32V, Svalbard, both
hemispheres and the antimeridian included. The snap is compared EXACTLY except where a point lands
within 5 cm of a cell edge; corners are compared in metres.

Skips cleanly without node, esbuild (run labeller/setup.sh) or pyproj.
"""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
CELL_TS = ROOT / "labeller" / "src" / "label" / "cell.ts"
sys.path.insert(0, str(ROOT / "src"))

import label_cell as LC  # noqa: E402

NODE = shutil.which("node") or shutil.which("nodejs")
NM = Path(os.environ.get("LABELLER_NODE_MODULES")
          or Path.home() / ".cache" / "labeller-node" / "node_modules")
ESBUILD = NM / "esbuild" / "bin" / "esbuild"
pyproj = pytest.importorskip("pyproj")

PLACES = [
    (5.99999, 60.0),         # 1 m west of a zone meridian: the snapped cell's centre is in the next zone (re-snapped there)
    (11.99996, 59.5),        # the same at 12 E
    (-0.00002, 51.48),       # and at the prime meridian
    (10.7522, 59.9139),      # Oslo
    (5.3221, 60.3913),       # Bergen -- inside 32V, zone 31 by the naive rule
    (5.7331, 58.9700),       # Stavanger -- 32V's southern half
    (15.6469, 78.2232),      # Longyearbyen -- the Svalbard exception
    (20.9, 78.5),            # Svalbard, the 33X/35X boundary
    (2.9999, 60.0),          # just outside 32V, longitudinally
    (3.0001, 60.0),          # just inside 32V
    (12.0001, 60.0),         # just outside 32V, the other side
    (11.9999, 60.0),         # just inside 32V
    (5.9999, 55.9),          # just below 32V, latitudinally
    (6.0001, 56.0001),       # just inside 32V
    (-70.6483, -33.4569),    # Santiago -- southern hemisphere false northing
    (28.0473, -26.2041),     # Johannesburg
    (112.7773, 37.7726),
    (179.99, -16.5),         # the antimeridian, east side
    (-179.99, 64.5),         # the antimeridian, west side
    (-3.0001, 0.0),          # the equator, a zone edge
    (-2.9999, 0.0),
    (33.0, 71.99),           # just below the Svalbard row
    (8.9999, 72.0), (9.0001, 72.0), (20.9999, 80.0), (21.0001, 80.0), (32.9999, 75.0),
    (33.0001, 75.0), (41.9999, 78.0),
]


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    if NODE is None:
        pytest.skip("node not installed")
    if not ESBUILD.exists():
        pytest.skip(f"esbuild not installed at {ESBUILD} (run labeller/setup.sh)")
    out = tmp_path_factory.mktemp("cellts") / "cell.cjs"
    run = subprocess.run([str(ESBUILD), str(CELL_TS), "--bundle", "--format=cjs",
                          "--platform=node", f"--outfile={out}", "--log-level=error"],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr.strip()[:2000]
    return out


def _run_node(bundle: Path, expr: str, arg: str = "null"):
    script = ("const C = require(" + json.dumps(str(bundle)) + ");"
              "const a = JSON.parse(process.argv[1]);"
              "console.log(JSON.stringify(" + expr + "));")
    run = subprocess.run([NODE, "-e", script, arg], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr.strip()[:2000]
    return json.loads(run.stdout)


def test_the_labelled_pixel_is_the_same_size_in_both_languages(bundle):
    assert int(_run_node(bundle, "C.LABEL_CELL_M")) == int(LC.CELL_M)


def test_the_cell_is_one_pixel_in_both_languages(bundle):
    rng = random.Random(20260831)
    pts = [list(p) for p in PLACES]
    while len(pts) < 600:
        pts.append([round(rng.uniform(-180, 180), 6), round(rng.uniform(-80, 84), 6)])
    # Norway is the study area: oversample it, 32V and Svalbard included.
    while len(pts) < 900:
        pts.append([round(rng.uniform(4, 32), 6), round(rng.uniform(57, 81), 6)])
    got = _run_node(bundle, "a.map(p => C.s2Cell(p[0], p[1]))", json.dumps(pts))

    edge_skips = 0
    for (lon, lat), js in zip(pts, got):
        py = LC.aef_cell(lon, lat)
        assert js["epsg"] == py["epsg"], f"zone disagreement at {lon},{lat}"
        fwd = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{py['epsg']}", always_xy=True)
        x, y = fwd.transform(lon, lat)
        if min(x % 10, 10 - x % 10, y % 10, 10 - y % 10) < 0.05:
            edge_skips += 1
            continue
        assert (js["x0"], js["y0"]) == (py["x0"], py["y0"]), f"different pixel at {lon},{lat}"
        assert len(js["ring"]) == 5 and js["ring"][0] == js["ring"][4]
        for a, b in zip(js["ring"], py["ring"]):
            dx = (a[0] - b[0]) * 111320 * math.cos(math.radians(b[1]))
            dy = (a[1] - b[1]) * 110574
            assert math.hypot(dx, dy) < 0.05, f"corners {math.hypot(dx, dy):.3f} m apart at {lon},{lat}"
    assert edge_skips < len(pts) * 0.05


def test_the_cell_is_snapped_and_not_centred(bundle):
    c = _run_node(bundle, "C.s2Cell(10.7522, 59.9139)")
    assert c["x0"] % 10 == 0 and c["y0"] % 10 == 0
    fwd = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{c['epsg']}", always_xy=True)
    x, y = fwd.transform(10.7522, 59.9139)
    assert c["x0"] <= x < c["x0"] + 10 and c["y0"] <= y < c["y0"] + 10
    assert abs((c["x0"] + 5) - x) > 1e-9


def test_two_points_in_one_pixel_get_one_cell(bundle):
    a = _run_node(bundle, "C.s2Cell(10.7522, 59.9139)")
    inv = pyproj.Transformer.from_crs(f"EPSG:{a['epsg']}", "EPSG:4326", always_xy=True)
    lon2, lat2 = inv.transform(a["x0"] + 9.4, a["y0"] + 0.6)
    b = _run_node(bundle, "C.s2Cell(a[0], a[1])", json.dumps([lon2, lat2]))
    assert (a["x0"], a["y0"], a["epsg"]) == (b["x0"], b["y0"], b["epsg"])
