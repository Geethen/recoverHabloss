"""labeller step 2: the patch maps, polygons, the cells export and the deployed app's links.

Pure-logic tests run the labeller's TypeScript in node (bundled with the labeller's own esbuild; geotiff
and proj4 come from the same node_modules through NODE_PATH) against Python references:

* the data middleware lists exactly the W1ac25 nine-class files, refuses traversal, serves Range
* the qml code -> label mapping equals the qml read in Python, and the decoded raster equals rasterio
* the mesh the patch map is drawn with stays within a fraction of a pixel of the exact UTM projection
* error types: TS == src/error_types.py on all 81 (model, truth) pairs
* polygon -> cells == shapely in the polygon's own UTM zone (seams clipped to one zone)
* the cells CSV is what src/build_hard_negatives.sample_cells reads, and keeps the expected count
* the Google Earth and Wayback URLs == the ones app/js/app.js builds, byte for byte

The browser tests are in tests/test_labeller_step2_web.py.
"""
from __future__ import annotations

import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
LAB = ROOT / "labeller"
sys.path.insert(0, str(ROOT / "src"))

NODE = shutil.which("node") or shutil.which("nodejs")
NM = Path(os.environ.get("LABELLER_NODE_MODULES") or Path.home() / ".cache" / "labeller-node" / "node_modules")
ESBUILD = NM / "esbuild" / "bin" / "esbuild"
INFER = ROOT / "data" / "inference"

pytestmark = pytest.mark.skipif(not (NODE and ESBUILD.exists()), reason="node/esbuild missing (labeller/setup.sh)")
rasterio = pytest.importorskip("rasterio")
pyproj = pytest.importorskip("pyproj")
shapely = pytest.importorskip("shapely")

RUN_RE = re.compile(r"^nature4_20261210_154801_20261118b_XPc2rNo_rv02_s(0)$")   # the run server/maps.mjs serves
# candidate runs served beside it for visual comparison (server/maps.mjs EXTRA_RUNS): run -> block label
EXTRA_RUNS = {"nature4_20261120_000419_20261118b_H_p13a05_s0": "H_p13a05 (first full patch set)·s0", "nature4_20261211_014612_20261118b_XPc2rNo_c2_s0": "XPc2rNo_c2 + grazing polygons, pasture, mountain, river — newest·s0", "nature4_20261211_021014_20261118b_XPc2rNo_c1_s0": "XPc2rNo_c1 = c2 without the grazing polygons·s0"}


def expected_maps(root: Path = INFER) -> list[tuple[str, str]]:
    """(run, file) of every *_nature4_nine.tif and *_nature4_nine_sharp.tif (with its qml) in a served run: the
    independent glob."""
    out = []
    for d in sorted(p for p in root.iterdir() if RUN_RE.match(p.name) or p.name in EXTRA_RUNS):
        for pat in ("*_nature4_nine.tif", "*_nature4_nine_sharp.tif"):
            for f in d.glob(pat):
                if f.with_suffix(".qml").exists():
                    out.append((d.name, f.name))
    return sorted(out)


# ---------------------------------------------------------------------------------------------------------
# node plumbing
# ---------------------------------------------------------------------------------------------------------
HARNESS = r"""
import { parseQml } from "%(lab)s/src/patchmap/qml";
import { decodePatch } from "%(lab)s/src/patchmap/load";
import { meshQuads, meshResidual, meshDims, crs } from "%(lab)s/src/patchmap/geo";
import { ERROR_TYPES, errorType, majorityType } from "%(lab)s/src/label/errorTypes";
import { polygonCells, cellsOfRuns } from "%(lab)s/src/label/polygon";
import { cellsCsv, polygonsGeoJSON, CELLS_COLUMNS, NAMES9 } from "%(lab)s/src/label/export";
import { buildPolygonRecord, buildRecord, toCSV, recordFromExport, parseCSV, EXPORT_COLS } from "%(lab)s/src/label/store";
import { s2Cell } from "%(lab)s/src/label/cell";
import { googleEarthUrl, waybackSiteUrl } from "%(lab)s/src/layers/links";
import fs from "node:fs";

const draft = (a, b, conf = 2) => ({ c2018: a, c2024: b, flags: new Set(), conf, year: null, reason: null, reasonText: "", stash: null, notes: "" });
const G = globalThis;
G.H = {
  parseQml: (a) => { const l = parseQml(a); return { names: l.names, colors: l.colors, alpha: l.alpha, has: l.has, stable: l.stable }; },
  crs: (e) => { try { return crs(e); } catch (err) { return 'THROWS: ' + err.message; } },
  errorTypes: (pairs) => pairs.map(([m, t]) => errorType(m, t)),
  majority: (counts) => majorityType(counts),
  ERROR_TYPES,
  polygonCells: (ring) => { const r = polygonCells(ring); return { ...r, cells: [...cellsOfRuns(r.runs)] }; },
  links: (pts) => pts.map(([lat, lon]) => [googleEarthUrl(lat, lon), waybackSiteUrl(lat, lon)]),
  mesh: async (tif, qml, run) => {
    const p = await decodePatch({ run, file: "x", qml: "x", patch: "x", block: "s0", bounds: null, epsg: null, size: null, bytes: 0 },
      fs.readFileSync(tif).buffer.slice(0), fs.readFileSync(qml, "utf8"));
    return { grid: p.grid, bounds: p.bounds, resid: meshResidual(p.grid), dims: meshDims(p.grid), nq: meshQuads(p.grid).length,
             codes: Buffer.from(p.codes).toString("base64"), legend: { names: p.legend.names, has: p.legend.has } };
  },
  // records: [{kind:'poly', ring, a, b, conf, id}|{kind:'cell', lon, lat, a, b}]; patch: {tif, qml, run, patch} | null
  exportAll: async (specs, patch) => {
    const recs = specs.map((s, i) => {
      const d = draft(s.a, s.b, s.conf ?? 2);
      if (s.kind === "poly") return buildPolygonRecord(s.ring, polygonCells(s.ring), d, 2025, "tester", 5, s.id);
      const c = s2Cell(s.lon, s.lat);
      return buildRecord(c, d, 2025, "tester", 5);
    });
    let pm = null;
    if (patch) pm = await decodePatch({ run: patch.run, file: patch.file, qml: patch.qml, patch: patch.patch, block: "s0", bounds: null, epsg: null, size: null, bytes: 0 },
      fs.readFileSync(patch.tif).buffer.slice(0), fs.readFileSync(patch.qmlPath, "utf8"));
    if (pm && patch.forceEpsg) pm.grid.epsg = patch.forceEpsg;     // test: a patch whose zone differs from the polygon's
    const c = cellsCsv(recs, pm);
    const csv = toCSV(recs);
    return { cells: c, csv, geojson: polygonsGeoJSON(recs), n: recs.length, EXPORT_COLS, CELLS_COLUMNS,
             back: recs.map((r) => recordFromExport(parseCSV(toCSV([r]))[0])) , recs };
  },
};
"""


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    out = tmp_path_factory.mktemp("step2ts")
    entry = out / "harness.ts"
    entry.write_text(HARNESS % {"lab": str(LAB)})
    js = out / "harness.cjs"
    env = dict(os.environ, NODE_PATH=str(NM))
    run = subprocess.run([str(ESBUILD), str(entry), "--bundle", "--format=cjs", "--platform=node", f"--outfile={js}",
                          "--log-level=error", "--external:./node_modules/*"], capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr[:3000]
    return js


def call(harness: Path, expr: str, arg=None, timeout=300):
    """Evaluate `expr` (with `H` = the harness, `a` = arg) in node; JSON in, JSON out. Awaits promises."""
    script = (f"require({json.dumps(str(harness))}); const a = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
              f"Promise.resolve({expr}).then(r => process.stdout.write(JSON.stringify(r)))"
              ".catch(e => { console.error(e && e.stack || e); process.exit(1); });")
    run = subprocess.run([NODE, "-e", script], input=json.dumps(arg), capture_output=True, text=True,
                         env=dict(os.environ, NODE_PATH=str(NM)), timeout=timeout)
    assert run.returncode == 0, run.stderr[:3000]
    return json.loads(run.stdout)


# ---------------------------------------------------------------------------------------------------------
# 1. the data middleware
# ---------------------------------------------------------------------------------------------------------
SERVER = r"""
import { mapsMiddleware } from %(maps)s;
import http from "node:http";
const mw = mapsMiddleware({ inferenceDir: process.argv[2], appConfig: process.argv[3] });
const s = http.createServer((req, res) => mw(req, res, () => { res.writeHead(404, { "x-fell-through": "1" }); res.end("fell through"); }));
s.listen(Number(process.argv[4]), "127.0.0.1", () => console.log("up"));
"""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def mapserver(tmp_path_factory):
    d = tmp_path_factory.mktemp("srv")
    (d / "server.mjs").write_text(SERVER % {"maps": json.dumps(str(LAB / "server" / "maps.mjs"))})
    port = _free_port()
    cfg = d / "config.js"
    cfg.write_text("window.LABEL_APP_CONFIG = { sheetUrl: 'x' };\n")
    proc = subprocess.Popen([NODE, str(d / "server.mjs"), str(INFER), str(cfg), str(port)], stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "up"
    yield port
    proc.terminate()
    proc.wait(timeout=10)


def _get(port, path, headers=None, method="GET"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    c.request(method, path, headers=headers or {})
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, {k.lower(): v for k, v in r.getheaders()}, body


def test_index_lists_exactly_the_w1ac25_nine_class_maps(mapserver):
    st, _, body = _get(mapserver, "/maps/index.json")
    assert st == 200
    got = json.loads(body)["maps"]
    exp = expected_maps()
    assert exp, "no served nine-class maps on disk: nothing to test"
    assert sorted((m["run"], m["file"]) for m in got) == exp
    # the served run (H_p13a05, seed block 0: oslo and the p00xx random patches) plus the comparison runs,
    # each under its own block label so the picker can tell them apart
    served = [m for m in got if m["run"] == "nature4_20261210_154801_20261118b_XPc2rNo_rv02_s0"]
    assert {m["block"] for m in served} == {"s0", "s0 sharp"} and {"oslo", "p0000"} <= {m["patch"] for m in served}
    for m in got:
        base = "s0" if m["run"] == "nature4_20261210_154801_20261118b_XPc2rNo_rv02_s0" else EXTRA_RUNS[m["run"]]
        sharp = m["file"].endswith("_nine_sharp.tif")
        assert m["block"] == base + (" sharp" if sharp else "")
        # the sharpened map shares the plain map's posterior (sharpening moves the arg-max only)
        assert m["probs"] in (None, m["patch"] + "_nature4_nine_probs.tif")
    for m in got:  # bounds / epsg / size agree with the file itself
        with rasterio.open(INFER / m["run"] / m["file"]) as r:
            assert r.crs.to_epsg() == m["epsg"] and [r.width, r.height] == m["size"]
            lo = pyproj.Transformer.from_crs(r.crs, 4326, always_xy=True).transform(r.bounds.left, r.bounds.bottom)
            assert abs(lo[0] - m["bounds"][0]) < 0.01 and abs(lo[1] - m["bounds"][1]) < 0.01


def test_a_new_run_appears_without_a_restart_and_decoys_do_not(tmp_path):
    """The glob is read per request, and only the exact run/file pattern is listed."""
    sys.path.insert(0, str(LAB / "server"))
    script = (f"import('{LAB / 'server' / 'maps.mjs'}').then(m => console.log(JSON.stringify(m.discoverMaps(process.argv[1]))))")
    for d in ("nature4_20261210_154801_20261118b_XPc2rNo_rv02_s0", "nature4_20261204_094945_20261118b_RNgv1_s0", "nature4_20261207_153016_20261118b_XPc2_s0",
              "nature4_20261210_154801_20261118b_XPc2rNo_rv02_s5", "nature4_20261210_154801_20261118b_XPc2rNo_rv02_s0_extra", "other"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "a_nature4_nine.tif").write_bytes(b"II*\x00")
        (tmp_path / d / "a_nature4_nine.qml").write_text("<q/>")
        (tmp_path / d / "a_nature4.tif").write_bytes(b"x")
    run = subprocess.run([NODE, "-e", script, str(tmp_path)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    got = json.loads(run.stdout)
    assert [(m["run"], m["file"]) for m in got] == [("nature4_20261210_154801_20261118b_XPc2rNo_rv02_s0", "a_nature4_nine.tif")]


@pytest.mark.parametrize("path", [
    "/maps/../../app/config.js", "/maps/%2e%2e%2fconfig.js", "/maps/..%2f..%2fapp%2fconfig.js", "/maps/nature4_20261118_142447_20261118b_W1ac25_s0/../../../etc/passwd",
    "/maps/nature4_20261118_142447_20261118b_W1ac25_s0/%2e%2e%2f%2e%2e%2fapp%2fconfig.js", "/maps/%5c..%5cconfig.js",
    "/maps/nature4_20261118_142447_20261118b_W1ac25_s0/oslo_nature4.tif",           # a real file, not a served one
    "/maps/nature4_20261118_142447_20261118b_W1ac25_s0/oslo_nature4_probs.tif",
    "/maps/nature4_20261119_124231_20261118b_H_w_W1ac25_s0/cov_p0026_nature4_nine.tif",   # a refit run
    "/maps/nature4_20261118_142447_20261118b_W1ac25_s0/", "/maps/", "/maps/x/y/z", "/maps//oslo_nature4_nine.tif",
    "/maps/nature4_20261118_142447_20261118b_W1ac25_s0/oslo_nature4_nine.tif%00.png"])
def test_traversal_and_unlisted_files_are_refused(mapserver, path):
    st, h, body = _get(mapserver, path)
    assert st in (400, 404), (path, st)
    assert b"LABEL_APP_CONFIG" not in body and b"root:" not in body


def test_range_requests(mapserver):
    m = json.loads(_get(mapserver, "/maps/index.json")[2])["maps"][0]
    url = f"/maps/{m['run']}/{m['file']}"
    full = (INFER / m["run"] / m["file"]).read_bytes()
    st, h, body = _get(mapserver, url)
    assert st == 200 and body == full and h["accept-ranges"] == "bytes"
    st, h, body = _get(mapserver, url, {"Range": "bytes=0-7"})
    assert st == 206 and body == full[:8] and h["content-range"] == f"bytes 0-7/{len(full)}"
    st, h, body = _get(mapserver, url, {"Range": "bytes=100-199"})
    assert st == 206 and body == full[100:200]
    st, h, body = _get(mapserver, url, {"Range": f"bytes={len(full) - 10}-"})
    assert st == 206 and body == full[-10:]
    st, h, body = _get(mapserver, url, {"Range": "bytes=-16"})
    assert st == 206 and body == full[-16:]
    st, _, _ = _get(mapserver, url, {"Range": f"bytes={len(full) + 5}-"})
    assert st == 416
    st, h, body = _get(mapserver, url, method="HEAD")
    assert st == 200 and body == b"" and int(h["content-length"]) == len(full)
    # the qml sidecar is served too, as text
    st, h, body = _get(mapserver, f"/maps/{m['run']}/{m['qml']}")
    assert st == 200 and b"paletteEntry" in body and "xml" in h["content-type"]
    st, _, _ = _get(mapserver, url, method="POST")
    assert st == 405


def test_app_config_is_served_from_app_not_copied(mapserver):
    st, h, body = _get(mapserver, "/app-config.js")
    assert st == 200 and b"LABEL_APP_CONFIG" in body and "javascript" in h["content-type"]
    # and nothing of the deployed config (URL, token) is in the labeller's own source
    cfg = (ROOT / "app" / "config.js").read_text()
    token = re.search(r"submitToken:\s*'([^']+)'", cfg).group(1)
    exec_id = re.search(r"/macros/s/([^/']+)/exec", cfg).group(1)
    for f in LAB.rglob("*"):
        if f.is_file() and "dist" not in f.parts and f.suffix in {".ts", ".tsx", ".mjs", ".css", ".html", ".md", ".json"}:
            t = f.read_text(errors="ignore")
            assert token not in t and exec_id not in t, f"{f} contains the deployed token or /exec id"


# ---------------------------------------------------------------------------------------------------------
# 2. qml, raster, mesh
# ---------------------------------------------------------------------------------------------------------
def _qml_py(path: Path) -> dict[int, tuple[str, str]]:
    return {int(e.get("value")): (e.get("label"), e.get("color").lower()) for e in ET.parse(path).getroot().iter("paletteEntry")}


@pytest.mark.parametrize("run,file", expected_maps() if INFER.exists() else [])
def test_qml_codes_and_decoded_raster_match_python(harness, run, file):
    tif = INFER / run / file
    qml = tif.with_suffix(".qml")
    py = _qml_py(qml)
    assert py, "the qml has no entries"
    got = call(harness, "H.mesh(a[0], a[1], a[2])", [str(tif), str(qml), run])
    legend = got["legend"]
    # the code -> label mapping: every qml entry, and nothing the qml does not say
    for code in range(256):
        assert legend["has"][code] == (code in py)
        assert legend["names"][code] == (py[code][0] if code in py else "")
    # the sorted-class-list convention (CLAUDE.md): the names are in sorted order by code
    names = [py[c][0] for c in sorted(py)]
    assert names == sorted(names), "codes are not the sorted class list: do not trust the palette order"
    # decoded raster == rasterio, and its geometry
    with rasterio.open(tif) as r:
        ref = r.read(1)
        assert got["grid"]["epsg"] == r.crs.to_epsg()
        assert (got["grid"]["xmin"], got["grid"]["ymax"], got["grid"]["w"], got["grid"]["h"]) == (r.transform.c, r.transform.f, r.width, r.height)
    dec = np.frombuffer(__import__("base64").b64decode(got["codes"]), dtype=np.uint8).reshape(ref.shape)
    assert np.array_equal(dec, ref)
    present = set(np.unique(ref).tolist()) - {255}
    assert present <= set(py), f"raster codes {present - set(py)} are not in the qml"


@pytest.mark.parametrize("run,file", expected_maps() if INFER.exists() else [])
def test_mesh_is_within_a_fraction_of_a_pixel_of_the_exact_projection(harness, run, file):
    tif = INFER / run / file
    got = call(harness, "H.mesh(a[0], a[1], a[2])", [str(tif), str(tif.with_suffix('.qml')), run])
    # errapp measured 0.017 px for its 1024-cell tile at 128-cell blocks (tests/test_errapp_geo.py)
    assert got["resid"]["max"] < 0.05, got["resid"]
    nx, ny = got["dims"]
    assert nx == -(-got["grid"]["w"] // 128) and ny == -(-got["grid"]["h"] // 128) and got["nq"] == nx * ny


def test_exact_cell_transform_matches_pyproj(harness):
    """The corner of every mesh block is the exact UTM -> lon/lat of the lattice point (proj4 vs pyproj)."""
    run, file = expected_maps()[-1]
    tif = INFER / run / file
    got = call(harness, "H.mesh(a[0], a[1], a[2])", [str(tif), str(tif.with_suffix('.qml')), run])
    g = got["grid"]
    inv = pyproj.Transformer.from_crs(g["epsg"], 4326, always_xy=True)
    lon, lat = inv.transform(g["xmin"], g["ymax"])
    # bounds is the ring extent: its west/north equals the NW corner's within the curvature of the edge
    assert abs(got["bounds"][0] - min(lon, inv.transform(g["xmin"], g["ymax"] - 10 * g["h"])[0])) < 1e-6
    assert abs(got["bounds"][3] - max(lat, inv.transform(g["xmin"] + 10 * g["w"], g["ymax"])[1])) < 1e-6


# ---------------------------------------------------------------------------------------------------------
# 3. error types
# ---------------------------------------------------------------------------------------------------------
NAMES9 = ["Artificial -> Artificial", "Artificial -> Cropland", "Artificial -> Nature", "Cropland -> Artificial",
          "Cropland -> Cropland", "Cropland -> Nature", "Nature -> Artificial", "Nature -> Cropland", "Nature -> Nature"]


def test_error_types_js_equals_python_on_all_81_pairs(harness):
    from error_types import ERROR_TYPES, error_type, majority
    pairs = [[m, t] for m in NAMES9 for t in NAMES9]
    assert len(pairs) == 81
    js = call(harness, "H.errorTypes(a)", pairs)
    assert js == [error_type(m, t) for m, t in pairs]
    assert call(harness, "H.ERROR_TYPES") == list(ERROR_TYPES)
    for counts in ([0, 0, 0, 0, 0], [3, 3, 0, 0, 0], [1, 2, 2, 0, 1], [0, 0, 0, 5, 5], [2, 2, 2, 2, 2]):
        types = [t for t, c in zip(ERROR_TYPES, counts) for _ in range(c)]
        assert call(harness, "H.majority(a)", counts) == (majority(types) if types else ERROR_TYPES[0])


# ---------------------------------------------------------------------------------------------------------
# 4. polygon -> cells
# ---------------------------------------------------------------------------------------------------------
RNG = np.random.default_rng(20261125)


def _poly_around(lon, lat, kind, scale_m=400.0):
    """A ring in lon/lat around a place: a star, a concave C, a tiny triangle, a bow-tie (even-odd)."""
    k = 111320.0 * np.cos(np.radians(lat))
    def ll(pts_m):
        return [[lon + x / k, lat + y / 110574.0] for x, y in pts_m]
    s = scale_m
    if kind == "star":
        ang = np.sort(RNG.uniform(0, 2 * np.pi, 9)); r = RNG.uniform(0.3 * s, s, 9)
        pts = list(zip(r * np.cos(ang), r * np.sin(ang)))
    elif kind == "C":
        pts = [(-s, -s), (s, -s), (s, -s / 3), (-s / 3, -s / 3), (-s / 3, s / 3), (s, s / 3), (s, s), (-s, s)]
    elif kind == "tiny":
        pts = [(0, 0), (23.3, 4.1), (11.0, 19.7)]
    else:
        pts = [(-s, -s), (s, s), (s, -s), (-s, s)]
    ring = ll(pts)
    return ring + [ring[0]]


PLACES = {"oslo": (10.7522, 59.9139), "bergen_32V": (5.3221, 60.3913), "svalbard": (15.6469, 78.2232),
          "santiago_south": (-70.6483, -33.4569), "xian": (108.94, 34.34), "arizona": (-111.12, 34.0)}


@pytest.mark.parametrize("place", list(PLACES))
@pytest.mark.parametrize("kind", ["star", "C", "tiny", "bow", "star"])
def test_polygon_cells_equal_shapely(harness, place, kind):
    import shapely
    from shapely.geometry import Polygon
    ring = _poly_around(*PLACES[place], kind)
    js = call(harness, "H.polygonCells(a)", ring)
    assert not js["crossesSeam"] and not js["tooBig"]
    epsg = js["epsg"]
    import label_cell as LC
    assert epsg == LC.aef_epsg(*js["centroid"]), "the zone is the centroid's, by the cell.ts logic"
    to = pyproj.Transformer.from_crs(4326, epsg, always_xy=True)
    poly = Polygon([to.transform(x, y) for x, y in ring[:-1]])
    minx, miny, maxx, maxy = poly.bounds
    cx0, cx1, cy0, cy1 = int(minx // 10) - 1, int(maxx // 10) + 2, int(miny // 10) - 1, int(maxy // 10) + 2
    gx, gy = np.meshgrid(np.arange(cx0, cx1), np.arange(cy0, cy1))
    xs, ys = gx.ravel() * 10 + 5.0, gy.ravel() * 10 + 5.0
    # bow-tie: the polygon is invalid for shapely's `contains`; even-odd is what the labeller and errapp use
    if kind == "bow":
        inside = np.zeros(len(xs), bool)
        v = np.array(poly.exterior.coords)[:-1]
        n = len(v)
        for i in range(n):
            j = (i - 1) % n
            (xi, yi), (xj, yj) = v[i], v[j]
            cond = (yi > ys) != (yj > ys)
            with np.errstate(divide="ignore", invalid="ignore"):
                xint = xi + (ys - yi) * (xj - xi) / (yj - yi)
            inside ^= cond & (xs < xint)
        near = np.zeros(len(xs), bool)
    else:
        inside = shapely.contains_xy(poly, xs, ys)
        near = shapely.distance(poly.boundary, shapely.points(xs, ys)) < 0.02      # Snyder vs pyproj: ~mm
    want = {(int(a), int(b)) for a, b, i, nr in zip(gx.ravel(), gy.ravel(), inside, near) if i and not nr}
    got = {(c[0], c[1]) for c in js["cells"]}
    ambiguous = {(int(a), int(b)) for a, b, nr in zip(gx.ravel(), gy.ravel(), near) if nr}
    assert (want - got) == set() and (got - want) <= ambiguous, (len(want), len(got), len(want ^ got))
    assert js["count"] == len(js["cells"]) == len(got)
    if kind == "tiny":
        assert js["count"] > 0, "a 23 x 20 m triangle must hold at least one cell centre in this test's placements"
    assert js["count"] > 0
    assert abs(js["areaM2"] - 100 * len(got)) < 1e-6


def _seam_expected(ring, epsg):
    """Independent: cells whose centre is inside the ring (shapely, the polygon's zone) AND whose own zone is `epsg`."""
    import shapely
    from shapely.geometry import Polygon

    import label_cell as LC
    to = pyproj.Transformer.from_crs(4326, epsg, always_xy=True)
    back = pyproj.Transformer.from_crs(epsg, 4326, always_xy=True)
    poly = Polygon([to.transform(x, y) for x, y in ring[:-1]])
    minx, miny, maxx, maxy = poly.bounds
    gx, gy = np.meshgrid(np.arange(int(minx // 10) - 1, int(maxx // 10) + 2), np.arange(int(miny // 10) - 1, int(maxy // 10) + 2))
    xs, ys = gx.ravel() * 10 + 5.0, gy.ravel() * 10 + 5.0
    inside = shapely.contains_xy(poly, xs, ys) & (shapely.distance(poly.boundary, shapely.points(xs, ys)) > 0.02)
    lon, lat = back.transform(xs[inside], ys[inside])
    keep = [(int(a), int(b)) for a, b, lo, la in zip(gx.ravel()[inside], gy.ravel()[inside], lon, lat) if LC.aef_epsg(lo, la) == epsg]
    return set(keep), int(inside.sum())


def test_a_polygon_across_a_zone_seam_is_clipped_to_one_zone_and_flagged(harness):
    # 12.0E at 62N is the 32/33 boundary: straddle it
    ring = _poly_around(12.0, 62.0, "star", 600.0)
    ring = [[x + 0.001, y] for x, y in ring]
    js = call(harness, "H.polygonCells(a)", ring)
    assert js["crossesSeam"] is True and js["epsg"] in (32632, 32633)
    want, unclipped = _seam_expected(ring, js["epsg"])
    got = {(c[0], c[1]) for c in js["cells"]}
    assert 0 < len(want) < unclipped, "the test polygon must really cross the seam"
    # the clipped count equals the independent one (cells on the boundary of the polygon excluded: mm differences)
    assert len(got ^ want) <= 0.003 * len(want) + 3, (len(got), len(want), len(got ^ want))
    assert js["count"] == len(got) < unclipped


def test_the_zone_is_the_one_with_most_vertices_not_the_centroids(harness):
    """A C-shape across the 32/33 seam: three vertices east of 12E, one west, the centroid in the gap."""
    ring = [[12.004, 62.000], [12.010, 62.000], [12.010, 62.004], [12.004, 62.004], [11.999, 62.002], [12.004, 62.000]]
    # vertices: 12.004, 12.010, 12.010, 12.004 are in zone 33; 11.999 in zone 32
    import label_cell as LC
    zones = [LC.aef_epsg(x, y) for x, y in ring[:-1]]
    assert zones.count(32633) == 4 and zones.count(32632) == 1
    js = call(harness, "H.polygonCells(a)", ring)
    assert js["epsg"] == 32633 and js["crossesSeam"] is True


def test_non_utm_epsg_is_refused(harness):
    assert call(harness, "H.crs(a)", 32612) == "EPSG:32612"
    assert call(harness, "H.crs(a)", 32733) == "EPSG:32733"
    for bad in (4326, 3857, 32600, 32661, 25832):
        assert call(harness, "H.crs(a)", bad).startswith("THROWS"), bad


QML = """<qgis><pipe><rasterrenderer type="paletted"><colorPalette>
  <paletteEntry value="0" color="#8c8c8c" alpha="255" label="Artificial -&gt; Artificial"/>
  <paletteEntry label='Nature &amp; more -&gt; Nature' value='8' alpha='255' color='#277740'/>
  <paletteEntry value="3" color="#ff5050" alpha="0" label="Cropland -&gt; Artificial"/>
  <paletteEntry value="" color="#000000" alpha="255" label="empty value is skipped"/>
  <paletteEntry value="5" color="#78c86e" alpha="255" label="x value=&quot;7&quot; color=&quot;#ffffff&quot; -&gt; y"/>
  <paletteEntry value="300" color="#78c86e" alpha="255" label="out of range"/>
</colorPalette></rasterrenderer></pipe></qgis>"""


def test_qml_escaped_entities_attribute_order_empty_value_and_alpha(harness):
    lg = call(harness, "H.parseQml(a)", QML)
    assert lg["names"][0] == "Artificial -> Artificial" and lg["stable"][0] is True
    assert lg["names"][8] == "Nature & more -> Nature" and lg["colors"][8] == [0x27, 0x77, 0x40]     # attributes in another order
    assert lg["has"][3] and lg["alpha"][3] == 0 and lg["alpha"][0] == 255                                # alpha 0 = transparent
    # a label that CONTAINS `value="7" color="#ffffff"` is one value, not three attributes
    assert lg["names"][5] == 'x value="7" color="#ffffff" -> y' and lg["colors"][5] == [0x78, 0xc8, 0x6e] and not lg["has"][7]
    assert lg["has"][0] is True and sum(lg["has"]) == 4, "empty value and out-of-range value are skipped"
    assert lg["names"][4] == "" and not lg["has"][4]


def test_a_huge_polygon_is_refused_not_stored(harness):
    ring = _poly_around(10.75, 59.91, "star", 20000.0)
    js = call(harness, "H.polygonCells(a)", ring)
    assert js["tooBig"] is True and js["cells"] == []


# ---------------------------------------------------------------------------------------------------------
# 5. the Google Earth / Wayback links against app/js/app.js
# ---------------------------------------------------------------------------------------------------------
def _app_block(start_pat: str, end_pat: str) -> str:
    text = (ROOT / "app" / "js" / "app.js").read_text()
    i = text.index(start_pat)
    j = text.index(end_pat, i)
    return text[i:j]


def test_links_equal_the_deployed_apps(harness):
    app = _app_block("const GE_RANGE_D", "// ── Justin Braaten") + _app_block("function waybackSiteUrl", "// ═══")
    script = app + "\nconst pts = JSON.parse(process.argv[1]);\nconsole.log(JSON.stringify(pts.map(([la, lo]) => [googleEarthUrl(la, lo), waybackSiteUrl(la, lo)])));"
    pts = [[59.9139, 10.7522], [-33.4569, -70.6483], [78.2232, 15.6469], [0.0, 0.0], [34.34, 108.94], [-0.000001, 179.999999]]
    pts += [[round(float(RNG.uniform(-80, 84)), 6), round(float(RNG.uniform(-180, 180)), 6)] for _ in range(40)]
    run = subprocess.run([NODE, "-e", script, json.dumps(pts)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[:2000]
    app_urls = json.loads(run.stdout)
    assert call(harness, "H.links(a)", pts) == app_urls
    assert all(u[0].startswith("https://earth.google.com/web/search/") and "/data=" in u[0] for u in app_urls)


# ---------------------------------------------------------------------------------------------------------
# 6. the exports: labels CSV, polygons GeoJSON, cells CSV -> build_hard_negatives.sample_cells
# ---------------------------------------------------------------------------------------------------------
def _patch_spec(patch="cov_p0026"):
    # a fixture map, not what the server serves: the W1ac25 run that holds the coverage patches
    tif = sorted(INFER.glob(f"nature4_*_20261118b_W1ac25_s0/{patch}_nature4_nine.tif"))[-1]
    run, file = tif.parent.name, tif.name
    return {"tif": str(tif), "qml": file.replace(".tif", ".qml"), "qmlPath": str(tif.with_suffix(".qml")), "run": run, "patch": patch, "file": file}


def test_cells_csv_feeds_sample_cells_and_keeps_the_expected_count(harness, tmp_path):
    import pandas as pd

    from build_hard_negatives import sample_cells
    spec = _patch_spec()
    with rasterio.open(spec["tif"]) as r:
        arr = r.read(1)
        T, epsg = r.transform, r.crs.to_epsg()
    # a polygon in the middle of the patch (Arizona desert: the model says Nature -> Nature almost everywhere)
    cx, cy = T.c + 10 * arr.shape[1] / 2, T.f - 10 * arr.shape[0] / 2
    inv = pyproj.Transformer.from_crs(epsg, 4326, always_xy=True)
    ring = [list(inv.transform(cx + dx, cy + dy)) for dx, dy in [(-600, -500), (700, -400), (650, 600), (-500, 500)]]
    ring.append(ring[0])
    specs = [{"kind": "poly", "ring": ring, "a": "Cropland", "b": "Cropland", "id": "poly_test_1"},
             {"kind": "poly", "ring": ring, "a": "Nature", "b": "Nature", "id": "poly_test_2"},   # the model's own read: all "correct"
             {"kind": "cell", "lon": ring[0][0], "lat": ring[0][1], "a": "Nature", "b": "Cropland"}]
    out = call(harness, "H.exportAll(a[0], a[1])", [specs, spec])
    csv = tmp_path / "cells.csv"
    csv.write_text(out["cells"]["csv"])
    df = pd.read_csv(csv, dtype={"mark_id": str, "tile_id": str, "mark_error_type_override": str})
    assert list(df.columns) == out["CELLS_COLUMNS"] and len(df.columns) == 33
    need = {"mark_id", "epsg", "col", "row", "x", "y", "label", "error_type"}
    assert need <= set(df.columns)
    assert len(df) == out["cells"]["rows"] and out["cells"]["marks"] == 3 and out["cells"]["skipped"] == 0
    # the model read at each cell == rasterio's, and col/row index the patch
    poly1 = df[df.mark_id == "poly_test_1"]
    assert len(poly1) > 500
    rc = poly1[["row", "col"]].to_numpy().astype(int)
    code = arr[rc[:, 0], rc[:, 1]]
    assert (poly1["model9"].to_numpy() == code).all()
    names = {c: n for c, (n, _) in _qml_py(Path(spec["tif"]).with_suffix(".qml")).items()}
    assert [names[c] for c in code] == poly1["model9_name"].tolist()
    # x, y are the UTM cell centres on the patch's lattice
    xs = T.c + 10 * (poly1["col"].to_numpy() + 0.5)
    ys = T.f - 10 * (poly1["row"].to_numpy() + 0.5)
    assert np.allclose(xs, poly1["x"]) and np.allclose(ys, poly1["y"])
    from error_types import error_type
    want_et = [error_type(n, "Cropland -> Cropland") for n in poly1["model9_name"]]
    assert poly1["error_type"].tolist() == want_et
    # the "correct" polygon (label == model on Nature -> Nature pixels) drops those cells in sample_cells
    got = sample_cells(csv, 20.0, 0)
    poly2 = df[df.mark_id == "poly_test_2"]
    keep_mask = (df.error_type != "correct") | df.error_type.isna()
    expected = 0
    for _mid, g in df.groupby("mark_id", sort=False):
        sel = g[keep_mask[g.index]]
        expected += len({(int(np.floor(x / 20)), int(np.floor(y / 20))) for x, y in zip(sel.x, sel.y)})
    assert len(got) == expected > 0
    assert (poly2.error_type == "correct").sum() > 0 and (got.label == "Nature -> Nature").sum() < len(poly2)
    # without a patch the model columns are blank, error_type is blank and the rows are all kept
    out2 = call(harness, "H.exportAll(a[0], a[1])", [specs, None])
    csv2 = tmp_path / "cells_nopatch.csv"
    csv2.write_text(out2["cells"]["csv"])
    df2 = pd.read_csv(csv2, dtype={"mark_id": str, "tile_id": str})
    assert df2["model9"].isna().all() and df2["error_type"].isna().all() and df2["model9_name"].isna().all()
    got2 = sample_cells(csv2, 20.0, 0)
    exp2 = sum(len({(int(np.floor(x / 20)), int(np.floor(y / 20))) for x, y in zip(g.x, g.y)}) for _, g in df2.groupby("mark_id", sort=False))
    assert len(got2) == exp2


def test_labels_csv_geojson_and_roundtrip(harness):
    ring = _poly_around(10.7522, 59.9139, "star", 300.0)
    specs = [{"kind": "poly", "ring": ring, "a": "Nature", "b": "Artificial", "id": "poly_a"},
             {"kind": "cell", "lon": 10.7522, "lat": 59.9139, "a": "Nature", "b": "Nature"}]
    out = call(harness, "H.exportAll(a[0], a[1])", [specs, None])
    cols = out["EXPORT_COLS"]
    assert cols[-1] == "geometry" and cols[-6:-2] == ["epsg", "cell_x", "cell_y", "year_shown"]
    assert cols[-2] == "cell_mask"
    lines = out["csv"].strip().split("\n")
    assert lines[0].split(",") == cols
    import csv as _csv
    import io
    rows = list(_csv.DictReader(io.StringIO(out["csv"])))
    assert len(rows) == 2
    p = next(r for r in rows if r["point_id"] == "poly_a")
    assert p["geometry"].startswith("POLYGON((") and p["transition"] == "Nature -> Artificial" and p["is_change"] == "1"
    from shapely import wkt
    g = wkt.loads(p["geometry"])
    assert abs(float(p["lon"]) - g.centroid.x) < 1e-4 and abs(float(p["lat"]) - g.centroid.y) < 1e-4    # centroid (planar, lon/lat)
    c = next(r for r in rows if r["point_id"] != "poly_a")
    assert c["geometry"] == ""
    # GeoJSON: one feature, EPSG:4326 / CRS84, exterior counter-clockwise, same ring
    gj = out["geojson"]
    assert gj["type"] == "FeatureCollection" and len(gj["features"]) == 1
    f = gj["features"][0]
    from shapely.geometry import shape
    s = shape(f["geometry"])
    assert s.exterior.is_ccw and abs(s.area - g.area) < 1e-12 and s.is_valid
    assert f["properties"]["point_id"] == "poly_a" and f["properties"]["n_cells"] == len(call(harness, "H.polygonCells(a)", ring)["cells"])
    assert "CRS84" in gj["crs"]["properties"]["name"]
    # re-import: the polygon row comes back with its geometry
    back = out["back"]
    assert back[0]["geometry"] == p["geometry"] and back[0]["point_id"] == "poly_a" and back[1]["geometry"] == ""


def test_cells_csv_model_columns_are_blank_when_the_patch_is_in_another_zone(harness):
    import io

    import pandas as pd
    spec = _patch_spec()
    with rasterio.open(spec["tif"]) as r:
        T, epsg, h, w = r.transform, r.crs.to_epsg(), r.height, r.width
    cx, cy = T.c + 10 * w / 2, T.f - 10 * h / 2
    inv = pyproj.Transformer.from_crs(epsg, 4326, always_xy=True)
    ring = [list(inv.transform(cx + dx, cy + dy)) for dx, dy in [(-200, -200), (200, -200), (200, 200), (-200, 200)]]
    ring.append(ring[0])
    specs = [{"kind": "poly", "ring": ring, "a": "Cropland", "b": "Cropland", "id": "poly_z"}]
    same = call(harness, "H.exportAll(a[0], a[1])", [specs, spec])
    assert pd.read_csv(io.StringIO(same["cells"]["csv"]))["model9"].notna().all()
    other = call(harness, "H.exportAll(a[0], a[1])", [specs, dict(spec, forceEpsg=32613)])
    df = pd.read_csv(io.StringIO(other["cells"]["csv"]))
    assert len(df) > 100 and df["model9"].isna().all() and df["col"].isna().all() and df["error_type"].isna().all()
    assert df["x"].notna().all()          # x / y stay (the polygon's own zone)


# ---------------------------------------------------------------------------------------------------------
# middleware, live: discovery per request, symlinks, methods, errors
# ---------------------------------------------------------------------------------------------------------
def _serve(tmp_path, inference):
    d = tmp_path / "srv"
    d.mkdir(exist_ok=True)
    (d / "server.mjs").write_text(SERVER % {"maps": json.dumps(str(LAB / "server" / "maps.mjs"))})
    cfg = d / "config.js"
    cfg.write_text("window.LABEL_APP_CONFIG = { sheetUrl: 'x' };\n")
    port = _free_port()
    proc = subprocess.Popen([NODE, str(d / "server.mjs"), str(inference), str(cfg), str(port)], stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "up"
    return proc, port


def test_live_server_discovers_a_new_map_between_two_requests_and_survives_errors(tmp_path):
    inf = tmp_path / "inference"
    inf.mkdir()
    proc, port = _serve(tmp_path, inf)
    try:
        assert json.loads(_get(port, "/maps/index.json")[2])["maps"] == []
        run = "nature4_20261210_154801_20261118b_XPc2rNo_rv02_s0"
        (inf / run).mkdir()
        src = next(INFER.glob(f"{run}/p00*_nature4_nine.tif"))
        shutil.copy(src, inf / run / "a_nature4_nine.tif")
        (inf / run / "a_nature4_nine.qml").write_text("<qgis/>")
        got = json.loads(_get(port, "/maps/index.json")[2])["maps"]            # same server, no restart
        assert [(m["run"], m["file"]) for m in got] == [(run, "a_nature4_nine.tif")]
        assert _get(port, f"/maps/{run}/a_nature4_nine.tif")[0] == 200
        # a symlink that leaves the data directory is refused, whatever it is called
        secret = tmp_path / "secret.txt"
        secret.write_text("TOP SECRET")
        (inf / run / "b_nature4_nine.tif").symlink_to(secret)
        (inf / run / "b_nature4_nine.qml").write_text("<qgis/>")
        st, _, body = _get(port, f"/maps/{run}/b_nature4_nine.tif")
        assert st == 404 and b"TOP SECRET" not in body
        # listed, then gone: a 404, and the server keeps answering
        (inf / run / "a_nature4_nine.tif").unlink()
        assert _get(port, f"/maps/{run}/a_nature4_nine.tif")[0] == 404
        assert _get(port, "/maps/index.json")[0] == 200
        # methods: GET/HEAD only, the config included; HEAD sends no body
        for path in ("/app-config.js", "/maps/index.json"):
            assert _get(port, path, method="POST")[0] == 405 and _get(port, path, method="PUT")[0] == 405
        st, h, body = _get(port, "/app-config.js", method="HEAD")
        assert st == 200 and body == b"" and h["cross-origin-resource-policy"] == "same-origin"
        st, h, body = _get(port, "/app-config.js")
        assert st == 200 and h["cross-origin-resource-policy"] == "same-origin" and b"LABEL_APP_CONFIG" in body
    finally:
        proc.terminate()
        proc.wait(timeout=10)
