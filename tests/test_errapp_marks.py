"""errapp marking logic (``errapp/web/src/marks.ts``, ``errorTypes.ts``), run in node against Python references.

* the nine-class error type: JS == ``src/error_types.py`` on all 81 (model, truth) pairs
* polygon -> cells: the cells whose centres lie in the polygon, against shapely in the tile's UTM grid
* the outline of a cell set (exact union, holes, diagonal touches) against shapely's union
* brush shapes, snapshot / erase / add, the cells CSV (columns, lon/lat vs pyproj, round trip) and the GeoJSON outline
Skipped only when node / the viewer's node_modules are absent."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from pyproj import Transformer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
WEB = Path(os.environ.get("ERRAPP_WEB", REPO / "errapp" / "web"))
NM = Path(os.environ.get("ERRAPP_NODE_MODULES", Path.home() / ".cache" / "errapp-node" / "node_modules"))

from error_types import ERROR_TYPES, error_type, is_stable, majority  # noqa: E402

NAMES9 = ["Artificial -> Artificial", "Artificial -> Cropland", "Artificial -> Nature", "Cropland -> Artificial",
          "Cropland -> Cropland", "Cropland -> Nature", "Nature -> Artificial", "Nature -> Cropland", "Nature -> Nature"]
TILES = {"cov": {"epsg": 32612, "bounds_utm": [418080.0, 3686400.0 + 81920.0 - 10240.0 * 0, 418080.0 + 10240.0, 3686400.0 + 81920.0 - 10240.0 * 0 + 10240.0]},
         "arctic": {"epsg": 32634, "bounds_utm": [440320.0, 7713280.0, 450560.0, 7723520.0]}}
RNG = np.random.default_rng(11)


def _rand_poly(t, kind):
    """a polygon in UTM metres inside the tile: convex star-ish or a concave 'C' / self-intersecting bow-tie"""
    x0, y0, x1, y1 = t["bounds_utm"]
    cx, cy = RNG.uniform(x0 + 2000, x1 - 2000), RNG.uniform(y0 + 2000, y1 - 2000)
    if kind == "star":
        n = 9; ang = np.sort(RNG.uniform(0, 2 * np.pi, n)); r = RNG.uniform(150, 1400, n)
        return list(zip(cx + r * np.cos(ang), cy + r * np.sin(ang)))
    if kind == "C":
        return [(cx - 800, cy - 800), (cx + 800, cy - 800), (cx + 800, cy - 300), (cx - 300, cy - 300), (cx - 300, cy + 300),
                (cx + 800, cy + 300), (cx + 800, cy + 800), (cx - 800, cy + 800)]
    if kind == "tiny":
        return [(cx, cy), (cx + 23.3, cy + 4.1), (cx + 11.0, cy + 19.7)]
    return [(cx - 600, cy - 600), (cx + 600, cy + 600), (cx + 600, cy - 600), (cx - 600, cy + 600)]       # bow-tie, even-odd


def _blob_sets():
    """cell sets with holes, an island in a hole, diagonal touches and a tile-edge run"""
    sets = []
    def box(c0, r0, c1, r1):
        return {r * 1024 + c for r in range(r0, r1) for c in range(c0, c1)}
    ring = box(100, 100, 130, 130) - box(105, 105, 125, 125)
    sets.append(sorted(ring))
    sets.append(sorted(ring | box(112, 112, 118, 118)))                                       # island inside the hole
    sets.append(sorted({100 * 1024 + 100, 101 * 1024 + 101, 102 * 1024 + 102}))               # three diagonal cells
    sets.append(sorted(box(0, 0, 3, 1024)))                                                   # the tile's west edge
    sets.append(sorted(box(1020, 1020, 1024, 1024) | box(10, 10, 12, 12)))
    sets.append(sorted(ring - {100 * 1024 + 110} | {50 * 1024 + 50}))                         # a notch (the hole opens) and a stray cell
    rnd = np.unique(RNG.integers(300, 340, 900) * 1024 + RNG.integers(300, 340, 900))         # noisy blob: many holes
    sets.append(sorted(int(i) for i in rnd))
    return sets


@pytest.fixture(scope="module")
def js(tmp_path_factory):
    node = subprocess.run(["which", "node"], capture_output=True, text=True).stdout.strip()
    esbuild = NM / "esbuild" / "bin" / "esbuild"
    if not node or not esbuild.exists() or not (NM / "proj4").exists() or not (WEB / "test" / "marks_check.ts").exists():
        pytest.skip("node, the viewer's node_modules (errapp/web/setup.sh) or test/marks_check.ts are not available")
    tmp = tmp_path_factory.mktemp("marks")
    refs: dict = {"names9": NAMES9}
    refs["counts"] = [[0, 0, 0, 0, 0], [3, 3, 0, 0, 0], [1, 2, 2, 0, 1], [0, 0, 0, 5, 5], [0, 0, 0, 0, 1], [2, 2, 2, 2, 2]]
    polys, py_polys = [], []
    for name, t in TILES.items():
        to_ll = Transformer.from_crs(t["epsg"], 4326, always_xy=True)
        for kind in ("star", "C", "tiny", "bow", "star", "star"):
            utm = _rand_poly(t, kind)
            lonlat = [list(to_ll.transform(x, y)) for x, y in utm]
            polys.append({"tile": t, "verts": lonlat, "name": f"{name}/{kind}"})
            py_polys.append((t, utm))
    refs["polygons"] = polys
    refs["cellsets"] = _blob_sets()
    refs["brush"] = [{"col": 500, "row": 500, "r": r} for r in range(4)] + [{"col": 0, "row": 0, "r": 2}, {"col": 1023, "row": 1023, "r": 3}]
    refs["tile"] = TILES["cov"]
    refs["label"] = "Nature -> Nature"
    bands = RNG.integers(0, 9, (11, 1024 * 1024), dtype=np.uint8)
    bands[2:] = RNG.integers(0, 251, (9, 1024 * 1024), dtype=np.uint8)
    bands[0, 400 * 1024 + 400: 400 * 1024 + 403] = 255                                         # three nodata cells
    refs["bands"] = bands.tolist()
    mark_cells = sorted(int(i) for i in {r * 1024 + c for r in range(400, 410) for c in range(400, 412)})
    refs["mark_cells"] = mark_cells
    refs["erase"] = mark_cells[:7]
    (tmp / "refs.json").write_text(json.dumps(refs))
    bundle = tmp / "marks_check.mjs"
    env = {**os.environ, "NODE_PATH": str(NM)}
    r = subprocess.run([str(esbuild), str(WEB / "test" / "marks_check.ts"), "--bundle", "--platform=node", "--format=esm",
                        f"--outfile={bundle}"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    r = subprocess.run([node, str(bundle), str(tmp / "refs.json")], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    return refs, json.loads(r.stdout), py_polys, bands


# ------------------------------------------------------------------ error types
def test_error_type_python_semantics():
    assert error_type("Cropland -> Cropland", "Artificial -> Artificial") == "wrong_stable_class"      # A->A read as C->C
    assert error_type("Nature -> Artificial", "Nature -> Nature") == "false_change"
    assert error_type("Nature -> Nature", "Nature -> Artificial") == "missed_change"
    assert error_type("Nature -> Artificial", "Nature -> Cropland") == "wrong_change_type"
    assert error_type("Nature -> Nature", "Nature -> Nature") == "correct"
    assert [is_stable(n) for n in NAMES9] == [True, False, False, False, True, False, False, False, True]
    assert majority(["false_change", "missed_change"]) == "false_change"          # a tie goes to the first in ERROR_TYPES order
    assert majority(["missed_change", "missed_change", "false_change"]) == "missed_change"


def test_error_type_js_equals_python_on_all_81_pairs(js):
    _, out, _, _ = js
    assert len(out["pairs"]) == 81
    bad = [(p["m"], p["t"], p["e"], error_type(p["m"], p["t"])) for p in out["pairs"] if p["e"] != error_type(p["m"], p["t"])]
    assert not bad, bad
    seen = {p["e"] for p in out["pairs"]}
    assert seen == set(ERROR_TYPES), seen
    # and the majority rule, incl. ties
    refs = js[0]
    want = [ERROR_TYPES[max(range(5), key=lambda k: (c[k], -k))] for c in refs["counts"]]
    assert out["majority"] == want


# ------------------------------------------------------------------ polygon -> cells
def test_polygon_cells_match_shapely_in_utm(js):
    import shapely
    from shapely.geometry import Polygon
    refs, out, py_polys, _ = js
    total = 0
    for ref, got, (t, utm) in zip(refs["polygons"], out["polygons"], py_polys):
        x0, y0, x1, y1 = t["bounds_utm"]
        # even-odd, like the app: shapely's make_valid of a bow-tie is a multipolygon of two triangles (the same set)
        poly = shapely.make_valid(Polygon(utm))
        cc, rr = np.meshgrid(np.arange(1024), np.arange(1024))
        cx, cy = x0 + 10.0 * (cc + 0.5), y1 - 10.0 * (rr + 0.5)
        lo_c, hi_c = int((min(p[0] for p in utm) - x0) // 10) - 2, int((max(p[0] for p in utm) - x0) // 10) + 3
        lo_r, hi_r = int((y1 - max(p[1] for p in utm)) // 10) - 2, int((y1 - min(p[1] for p in utm)) // 10) + 3
        sub = (slice(max(lo_r, 0), min(hi_r, 1024)), slice(max(lo_c, 0), min(hi_c, 1024)))
        inside = shapely.contains_xy(poly, cx[sub], cy[sub])
        want = sorted(int(i) for i in (rr[sub] * 1024 + cc[sub])[inside])
        assert got == want, (ref["name"], len(got), len(want), sorted(set(got) ^ set(want))[:6])
        total += len(got)
    print(f"\npolygon cells: {len(out['polygons'])} polygons, {total} cells, all equal to shapely contains_xy on the UTM lattice")
    assert total > 20000


def test_polygon_clipped_to_the_tile(js):
    # the cell index 1024*row + col: a polygon over the west edge cannot produce a column outside 0..1023
    _, out, _, _ = js
    for cells in out["polygons"]:
        assert all(0 <= c < 1024 * 1024 for c in cells)
        assert cells == sorted(cells)


# ------------------------------------------------------------------ the outline
def _union_of_cells(cells):
    import shapely
    from shapely.geometry import box
    return shapely.union_all([box(c % 1024, c // 1024, c % 1024 + 1, c // 1024 + 1) for c in cells])


def test_outline_is_the_exact_union(js):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    refs, out, _, _ = js
    for cells, polys in zip(refs["cellsets"], out["outlines"]):
        want = _union_of_cells(cells)
        got = unary_union([Polygon(p["outer"], p["holes"]) for p in polys])
        assert got.is_valid
        assert abs(got.area - len(cells)) < 1e-9, (got.area, len(cells))
        assert got.symmetric_difference(want).area < 1e-9
        for p in polys:                                         # outer rings clockwise on screen: positive shoelace in y-down
            o = np.array(p["outer"], float); a = 0.5 * np.sum(o[:, 0] * np.roll(o[:, 1], -1) - np.roll(o[:, 0], -1) * o[:, 1])
            assert a > 0
    diag = out["outlines"][2]
    assert len(diag) == 3 and all(len(p["holes"]) == 0 for p in diag), "diagonally touching cells stay separate polygons"
    island = out["outlines"][1]
    assert len(island) == 2 and sorted(len(p["holes"]) for p in island) == [0, 1], "an island in a hole is its own polygon"
    # straight runs are one segment: a 30 x 30 ring has 8 corners
    assert sorted(len(p["outer"]) for p in out["outlines"][0]) == [4]
    assert len(out["outlines"][0][0]["holes"][0]) == 4


def test_brush_shapes(js):
    _, out, _, _ = js
    assert [len(b) for b in out["brush"][:4]] == [1, 9, 21, 37]
    assert len(out["brush"][4]) == 8                      # radius 2 at the NW corner: the clipped quarter (3x3 minus its (2,2) corner)
    assert all(0 <= c < 1024 * 1024 for b in out["brush"] for c in b)


# ------------------------------------------------------------------ marks: snapshot, edits, CSV, GeoJSON
def test_snapshot_is_the_decoded_bands_and_drops_nodata(js):
    refs, out, _, bands = js
    m = out["mark"]
    assert m["skipped"] == 3 and m["n"] == len(refs["mark_cells"]) - 3
    for k, c in enumerate(m["cells"]):
        assert m["m9"][k] == bands[0, c] != 255 and m["m4"][k] == bands[1, c]
        assert m["p9"][9 * k:9 * k + 9] == bands[2:, c].tolist()
        assert m["et"][k] == error_type(NAMES9[bands[0, c]], refs["label"])
    cnt = [m["et"].count(t) for t in ERROR_TYPES]
    assert m["counts"] == cnt and m["majority"] == ERROR_TYPES[max(range(5), key=lambda k: (cnt[k], -k))]


def test_erase_and_add(js):
    refs, out, _, bands = js
    m = out["mark"]
    gone = set(refs["erase"])
    assert out["erase"]["cells"] == [c for c in m["cells"] if c not in gone]
    assert len(out["erase"]["p9len"] * [0]) == 9 * len(out["erase"]["cells"])
    assert out["add"]["cells"] == [c for c in m["cells"]], "adding the erased cells back restores the mark"
    assert out["add"]["same_m9"] == m["m9"]


def test_cells_csv_columns_and_values(js):
    import pandas as pd
    refs, out, _, bands = js
    df = pd.read_csv(io.StringIO(out["csv"]))
    want_cols = (["mark_id", "tile_id", "patch_id", "epsg", "col", "row", "x", "y", "lon", "lat", "label", "model9", "model4"]
                 + [f"p9_{k}" for k in range(9)]
                 + ["error_type", "mark_error_type", "mark_error_type_override", "tool", "created_at", "model", "model_sha256", "precision",
                    "label_code", "model9_name", "model4_name"])
    assert list(df.columns) == want_cols
    n = out["mark"]["n"]
    assert len(df) == 2 * n and df.mark_id.nunique() == 2
    a = df[df.mark_id == "mk_a"]
    t = refs["tile"]
    assert (a.col.to_numpy() + 1024 * a.row.to_numpy()).tolist() == out["mark"]["cells"]
    x = t["bounds_utm"][0] + 10.0 * (a.col + 0.5); y = t["bounds_utm"][3] - 10.0 * (a.row + 0.5)
    assert np.allclose(a.x, x) and np.allclose(a.y, y)
    lon, lat = Transformer.from_crs(t["epsg"], 4326, always_xy=True).transform(x.to_numpy(), y.to_numpy())
    assert np.abs(a.lon - lon).max() < 1e-7 and np.abs(a.lat - lat).max() < 1e-7        # 8 decimals: ~1 mm
    assert (a.model9.to_numpy() == bands[0, out["mark"]["cells"]]).all() and (a.model4.to_numpy() == bands[1, out["mark"]["cells"]]).all()
    for k in range(9):
        assert (a[f"p9_{k}"].to_numpy() == bands[2 + k, out["mark"]["cells"]]).all()
    assert (a.model9_name == [NAMES9[v] for v in a.model9]).all() and (a.label == "Nature -> Nature").all() and (a.label_code == 8).all()
    assert a.error_type.tolist() == out["mark"]["et"] and (a.mark_error_type == out["mark"]["majority"]).all()
    b = df[df.mark_id == "mk_b"]
    assert b.mark_error_type_override.eq("missed_change").all() and a.mark_error_type_override.isna().all()
    assert (b.tool == "brush").all() and (a.tool == "polygon").all() and (a.precision == "fp16").all() and (a.model_sha256 == "abc").all()
    assert (a.created_at == "2026-11-25T12:00:00.000Z").all()


def test_csv_import_round_trip(js):
    _, out, _, _ = js
    assert out["roundtrip"]["n"] == 2 and out["roundtrip"]["same"] is True, out["roundtrip"]


def test_geojson_outline_is_the_union_of_the_cells_in_utm(js):
    from shapely.geometry import shape
    from shapely.ops import transform
    refs, out, _, _ = js
    t = refs["tile"]
    fc = out["geojson"]
    assert fc["type"] == "FeatureCollection" and len(fc["features"]) == 2
    f = fc["features"][0]
    props = f["properties"]
    assert props["mark_id"] == "mk_a" and props["n_cells"] == out["mark"]["n"] and props["area_m2"] == 100 * out["mark"]["n"]
    assert props["mark_error_type"] == out["mark"]["majority"] and props["mark_error_type_override"] is None
    assert fc["features"][1]["properties"]["mark_error_type_override"] == "missed_change"
    ll_to_utm = Transformer.from_crs(4326, t["epsg"], always_xy=True)
    g = transform(lambda x, y, z=None: ll_to_utm.transform(x, y), shape(f["geometry"]))
    x0, y1 = t["bounds_utm"][0], t["bounds_utm"][3]
    from shapely.affinity import affine_transform
    cellpoly = affine_transform(_union_of_cells(out["mark"]["cells"]), [10, 0, 0, -10, x0, y1])
    assert g.is_valid and abs(g.area - cellpoly.area) < 0.01 and g.symmetric_difference(cellpoly).area < 0.05, (g.area, cellpoly.area)
    # RFC 7946 winding: exterior counter-clockwise
    ring = shape(f["geometry"]).exterior if f["geometry"]["type"] == "Polygon" else None
    if ring is not None:
        assert ring.is_ccw
