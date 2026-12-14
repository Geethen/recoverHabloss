"""errapp viewer geometry (``errapp/web/src/geo.ts``): exact cells against pyproj, and the mesh residual.

geo.ts is bundled with esbuild and run under node against reference values computed here with pyproj,
for the four corners and the centre of an Oslo tile (UTM 32N), a 69.5 N tile (UTM 34N) and a tile at a
UTM zone edge. Skipped only when node / the viewer's node_modules are absent."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
from pyproj import Transformer

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "errapp" / "web"
NM = Path(os.environ.get("ERRAPP_NODE_MODULES", Path.home() / ".cache" / "errapp-node" / "node_modules"))

# (name, epsg, xmin, ymin): 10.24 km tiles on the 10 m lattice
TILES = [
    ("oslo", 32632, 593920.0, 6635520.0),
    ("69.5N", 32634, 440320.0, 7713280.0),
    ("zone_edge", 32632, 655360.0, 6635520.0),      # 3 degrees E of the 9E meridian, i.e. the 12E zone seam at 60N
    ("southern", 32735, 316160.0, 7215360.0),       # a south-zone tile (EPSG 327xx)
]
CELLS = {"NW": (0, 0), "NE": (1023, 0), "SW": (0, 1023), "SE": (1023, 1023), "centre": (512, 512), "oddball": (777, 301)}
MESH_N = 8


def _tile(name, epsg, x0, y0):
    return {"epsg": epsg, "bounds_utm": [x0, y0, x0 + 10240.0, y0 + 10240.0]}


@pytest.fixture(scope="module")
def js(tmp_path_factory):
    node = subprocess.run(["which", "node"], capture_output=True, text=True).stdout.strip()
    esbuild = NM / "esbuild" / "bin" / "esbuild"
    if not node or not esbuild.exists() or not (NM / "proj4").exists():
        pytest.skip("node or the viewer's node_modules (errapp/web/setup.sh) are not available")
    tmp = tmp_path_factory.mktemp("geo")
    refs = {"points": [], "rings": [], "tiles": [], "meshN": [1, 2, 4, 8, 16]}
    for name, epsg, x0, y0 in TILES:
        t = _tile(name, epsg, x0, y0)
        to_ll = Transformer.from_crs(epsg, 4326, always_xy=True)
        refs["tiles"].append({"name": name, "tile": t})
        for cname, (col, row) in CELLS.items():
            # cell centre, and points 4.9 m from each of the cell's four corners (still inside the cell)
            cx, cy = x0 + 10.0 * (col + 0.5), y0 + 10240.0 - 10.0 * (row + 0.5)
            for dx, dy, tag in [(0, 0, "c"), (-4.9, -4.9, "sw"), (4.9, -4.9, "se"), (-4.9, 4.9, "nw"), (4.9, 4.9, "ne")]:
                lon, lat = to_ll.transform(cx + dx, cy + dy)
                refs["points"].append({"name": f"{name}/{cname}/{tag}", "tile": t, "lon": lon, "lat": lat,
                                       "col": col, "row": row})
            refs["rings"].append({"name": f"{name}/{cname}", "tile": t, "col": col, "row": row})
    # points just outside the tile must say so
    t = _tile(*TILES[0])
    to_ll = Transformer.from_crs(32632, 4326, always_xy=True)
    lon, lat = to_ll.transform(t["bounds_utm"][2] + 5, t["bounds_utm"][1] + 5)
    refs["points"].append({"name": "oslo/outside_E", "tile": t, "lon": lon, "lat": lat, "col": 1024, "row": 1023})
    (tmp / "refs.json").write_text(json.dumps(refs))
    bundle = tmp / "geo_check.mjs"
    env = {**os.environ, "NODE_PATH": str(NM)}
    r = subprocess.run([str(esbuild), str(WEB / "test" / "geo_check.ts"), "--bundle", "--platform=node", "--format=esm",
                        f"--outfile={bundle}"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    r = subprocess.run([node, str(bundle), str(tmp / "refs.json")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return refs, json.loads(r.stdout)


def test_cells_are_exact_at_corners_and_centre(js):
    refs, out = js
    bad = []
    for ref, got in zip(refs["points"], out["cells"]):
        assert ref["name"] == got["name"]
        if (got["col"], got["row"]) != (ref["col"], ref["row"]):
            bad.append((ref["name"], (ref["col"], ref["row"]), (got["col"], got["row"])))
    n = len(refs["points"])
    print(f"\nexact-cell check: {n - len(bad)}/{n} points give the pyproj cell")
    assert not bad, bad[:8]
    assert [c["inside"] for c in out["cells"]][:-1] == [True] * (n - 1)
    assert out["cells"][-1]["inside"] is False


def test_cell_rings_match_pyproj(js):
    refs, out = js
    worst = 0.0
    for ref, got in zip(refs["rings"], out["rings"]):
        t = ref["tile"]
        x0, y0, x1, y1 = t["bounds_utm"]
        to_ll = Transformer.from_crs(t["epsg"], 4326, always_xy=True)
        c, r = ref["col"], ref["row"]
        want = [to_ll.transform(x0 + 10.0 * a, y1 - 10.0 * b) for a, b in [(c, r), (c + 1, r), (c + 1, r + 1), (c, r + 1), (c, r)]]
        for (wl, wa), (gl, ga) in zip(want, got["ring"]):
            worst = max(worst, abs(wl - gl), abs(wa - ga))
    print(f"cell ring vs pyproj: worst {worst:.2e} degrees ({worst * 111e3 * 1000:.3f} mm)")
    assert worst < 1e-9          # ~0.1 mm


def test_mesh_residual(js):
    refs, out = js
    print("\nmesh residual (worst displacement in source px, whole tile; triangle interpolation):")
    for name, by_n in out["residual"].items():
        print(f"  {name:10s} " + "  ".join(f"N={n}: max {v['max']:.4f} centre {v['centre']:.4f}" for n, v in by_n.items()))
    for name, by_n in out["residual"].items():
        assert by_n["1"]["max"] > 0.15, "N=1 is the old two-triangle quad: it should show the error the mesh removes"
        assert by_n[str(MESH_N)]["max"] <= 0.1, (name, by_n[str(MESH_N)])
