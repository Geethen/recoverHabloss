"""errapp marking, driven in Chromium on the cached cov_p0026 tile (no cold tiles).

The round trip: draw a polygon over the river-bed cells by mouse clicks, pick the label with a key, brush a second
mark, reload (IndexedDB), undo / redo / delete, set a mark-level override, export the cells CSV / polygons GeoJSON /
review JSON, check every exported cell and model code against the served COG read with rasterio, check that the fills
sit on the cells in a screenshot, feed the CSV to ``build_hard_negatives.sample_cells``, wipe the store and import the
files back. Screenshots go to ``ERRAPP_SHOTS``.

Own tile server on a free port (``ERRAPP_TEST_PORT`` is honoured only if something already answers there; never leave it
at the user's 8765 -- the web test reuses a server it finds). Run with ``ERRAPP_NO_PREFETCH=1 ERRAPP_BATCH=50000``."""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("playwright")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import test_errapp_web as W  # noqa: E402
from test_errapp_web import browser, errors, page, procs, server, web  # noqa: E402,F401  (fixtures)
from test_errapp_web import CLUSTER_TILE, SHOTS, _get, _repaint, _settle, _shot  # noqa: E402

from pyproj import Transformer  # noqa: E402

EPSG = 32612
TILE_JSON = None
POLY = [(508, 512), (562, 516), (556, 545), (566, 576), (512, 578), (520, 545)]      # (col, row) corners, the river-bed area
NAMES9 = ["Artificial -> Artificial", "Artificial -> Cropland", "Artificial -> Nature", "Cropland -> Artificial",
          "Cropland -> Cropland", "Cropland -> Nature", "Nature -> Artificial", "Nature -> Cropland", "Nature -> Nature"]


class Geo:
    def __init__(self, info):
        self.x0, self.y0, self.x1, self.y1 = info["bounds_utm"]
        self.to_ll = Transformer.from_crs(EPSG, 4326, always_xy=True)
        self.to_utm = Transformer.from_crs(4326, EPSG, always_xy=True)

    def lonlat(self, colf, rowf):
        return self.to_ll.transform(self.x0 + 10.0 * colf, self.y1 - 10.0 * rowf)

    def cell(self, lon, lat):
        x, y = self.to_utm.transform(lon, lat)
        return int((x - self.x0) // 10), int((self.y1 - y) // 10)


def _px(pg, lon, lat):
    xy = pg.evaluate(f"(() => {{ const p = window.__map.project([{lon}, {lat}]); return [p.x, p.y]; }})()")
    box = pg.locator("#map").bounding_box()
    return box["x"] + xy[0], box["y"] + xy[1]


def _unproject(pg, x, y):
    box = pg.locator("#map").bounding_box()
    return pg.evaluate(f"(() => {{ const p = window.__map.unproject([{x - box['x']}, {y - box['y']}]); return [p.lng, p.lat]; }})()")


def _attr(pg, name):
    return pg.evaluate(f"document.querySelector('.app').dataset.{name}")


def _wait_attr(pg, name, val, timeout=15000):
    pg.wait_for_function(f"document.querySelector('.app').dataset.{name} === '{val}'", timeout=timeout)


def _flush(pg):
    pg.evaluate("window.__errapp.flush()")


def _read_cog(server, tid):
    from rasterio.io import MemoryFile
    with MemoryFile(_get(f"http://127.0.0.1:{server}/tile/{tid}", timeout=300)) as mf, mf.open() as ds:
        return ds.read(), ds.transform


def _download(pg, button, path):
    with pg.expect_download() as d:
        pg.get_by_role("button", name=button).click()
    d.value.save_as(str(path))
    return Path(path)


@pytest.fixture(scope="module")
def tile(server):
    info = json.loads(_get(f"http://127.0.0.1:{server}/tile_info/{CLUSTER_TILE}"))
    cog, T = _read_cog(server, CLUSTER_TILE)
    assert (T.c, T.f) == (info["bounds_utm"][0], info["bounds_utm"][3])
    return Geo(info), cog


def _fresh(pg, web):
    pg.goto(f"{web}/")
    pg.evaluate("localStorage.clear()")
    pg.evaluate("new Promise(r => { const q = indexedDB.deleteDatabase('errapp'); q.onsuccess = q.onerror = q.onblocked = () => r(1); })")


def _open_view(pg, web, g, z=16, centre=(535, 545)):
    lon, lat = g.lonlat(*centre)
    pg.goto(f"{web}/?tile={CLUSTER_TILE}&z={z}&read=9&img=eox2024&c={lon},{lat}")
    pg.wait_for_selector('.app[data-load="ready"]', timeout=180000)
    pg.wait_for_function("document.querySelector('.app').dataset.overlay === '1'", timeout=30000)
    _settle(pg)


def _centre(pg):
    return pg.evaluate("(() => { const c = window.__map.getCenter(); return [c.lng, c.lat]; })()")


def test_marking_round_trip(page, server, web, tile, tmp_path):
    import pandas as pd
    import rasterio  # noqa: F401
    import shapely
    from shapely.geometry import Polygon
    from error_types import error_type
    import build_hard_negatives as B
    g, cog = tile
    out = SHOTS / "m2_marking"
    out.mkdir(parents=True, exist_ok=True)
    shot = lambda name: (page.screenshot(path=str(out / f"{name}.png")), None)[1]     # whole window: panel + picker included

    _fresh(page, web)
    _open_view(page, web, g)
    assert _attr(page, "tool") == "select" and _attr(page, "marks") == "0"
    help_before = page.locator(".help").count()
    page.keyboard.press("?"); page.wait_for_selector(".help")
    helptext = page.locator(".help").inner_text()
    for needle in ("polygon", "brush", "Ctrl Z", "Ctrl S", "1-9 (picker open)", "Delete"):
        assert needle in helptext, needle
    page.keyboard.press("?"); assert page.locator(".help").count() == help_before

    # ---- panning: select pans, the draw modes must not
    c0 = _centre(page)
    box = page.locator("#map").bounding_box(); cx, cy = box["x"] + 400, box["y"] + 300
    page.mouse.move(cx, cy); page.mouse.down(); page.mouse.move(cx + 120, cy + 60, steps=6); page.mouse.up()
    page.wait_for_timeout(300)
    c1 = _centre(page)
    assert abs(c1[0] - c0[0]) > 1e-4 or abs(c1[1] - c0[1]) > 1e-4, "select mode pans"
    _open_view(page, web, g)
    for key, tool in (("l", "polygon"), ("b", "brush")):
        page.keyboard.press(key); _wait_attr(page, "tool", tool)
        c0 = _centre(page)
        page.mouse.move(cx, cy); page.mouse.down(); page.mouse.move(cx + 120, cy + 60, steps=6); page.mouse.up()
        page.wait_for_timeout(300)
        c1 = _centre(page)
        assert max(abs(c1[0] - c0[0]), abs(c1[1] - c0[1])) < 1e-7, f"{tool} mode must not pan"
        page.keyboard.press("Escape"); page.keyboard.press("Escape")       # drop the stroke / draft, back to select
        _wait_attr(page, "tool", "select")
        assert _attr(page, "marks") == "0" and page.locator('[data-testid="picker"]').count() == 0
    _open_view(page, web, g)

    # ---- polygon over the river-bed cells, by mouse clicks at projected lon/lat
    page.keyboard.press("l"); _wait_attr(page, "tool", "polygon")
    verts_ll = [g.lonlat(c, r) for c, r in POLY]
    for lon, lat in verts_ll:
        page.mouse.click(*_px(page, lon, lat))
    try:
        _wait_attr(page, "draft", str(len(POLY)))
    except Exception:
        print("DEBUG", page.evaluate("JSON.stringify(document.querySelector('.app').dataset)"), page.locator('[data-testid="mark-msg"]').all_inner_texts(),
              [_px(page, *v) for v in verts_ll[:2]], page.locator("#map").bounding_box())
        page.screenshot(path=str(out / "debug.png")); raise
    page.mouse.move(*_px(page, *g.lonlat(540, 530))); _repaint(page)
    shot("01_polygon_draft")
    page.keyboard.press("Enter")
    page.wait_for_selector('[data-testid="picker"]')
    assert page.locator('.pk[data-label="Nature -> Nature"]').count() == 1
    names_shown = page.locator(".pk").evaluate_all("els => els.map(e => e.dataset.label)")
    assert names_shown == NAMES9, "nine classes, in /legend code order"
    keys_shown = page.locator(".pk kbd").all_inner_texts()
    assert keys_shown == [str(k) for k in range(1, 10)]
    shot("02_picker_open")
    page.keyboard.press("t")                                    # keys other than the picker's are swallowed while it is open
    assert _attr(page, "read") == "9"
    page.keyboard.press("9")                                    # code 8: Nature -> Nature
    _wait_attr(page, "marks", "1"); _wait_attr(page, "picker", "0")
    assert page.locator(".mk .row b").first.inner_text() == "Nature -> Nature"
    _repaint(page); shot("03_polygon_mark")

    # the cells it holds: centres inside the clicked polygon (+-1 m for the click's pixel rounding), model codes from the COG
    utm = [(g.x0 + 10.0 * c, g.y1 - 10.0 * r) for c, r in POLY]
    poly = Polygon(utm)
    rr, cc = np.meshgrid(np.arange(1024), np.arange(1024), indexing="ij")
    cxm, cym = g.x0 + 10.0 * (cc + .5), g.y1 - 10.0 * (rr + .5)
    must = set(map(int, (rr * 1024 + cc)[shapely.contains_xy(poly.buffer(-1.0), cxm, cym)]))
    may = set(map(int, (rr * 1024 + cc)[shapely.contains_xy(poly.buffer(1.0), cxm, cym)]))
    assert len(must) > 1500

    # ---- brush: three rows of cells, then Enter, the suggestion is the last label
    page.keyboard.press("b"); _wait_attr(page, "tool", "brush")
    assert page.locator('[data-testid="brushr"]').inner_text() == "1"
    page.keyboard.press("]"); assert page.locator('[data-testid="brushr"]').inner_text() == "2"
    page.keyboard.press("["); page.keyboard.press("[")
    assert page.locator('[data-testid="brushr"]').inner_text() == "0"
    page.keyboard.press("]"); assert page.locator('[data-testid="brushr"]').inner_text() == "1"
    a_ll, b_ll = g.lonlat(570.5, 531.5), g.lonlat(580.5, 531.5)
    ax, ay = _px(page, *a_ll); bx, by = _px(page, *b_ll)
    page.mouse.move(ax, ay); page.mouse.down(); page.mouse.move(bx, by, steps=14); page.mouse.up()
    ca, cb = g.cell(*_unproject(page, ax, ay)), g.cell(*_unproject(page, bx, by))
    assert ca[1] == cb[1]
    brush_expected = {r * 1024 + c for r in range(ca[1] - 1, ca[1] + 2) for c in range(ca[0] - 1, cb[0] + 2)}
    page.wait_for_function("document.querySelector('.app').dataset.draft !== '0'")
    _repaint(page); shot("04_brush_draft")
    page.keyboard.press("Enter")
    page.wait_for_selector('[data-testid="picker"]')
    assert page.locator(".pk.sug").get_attribute("data-label") == "Nature -> Nature", "the suggestion is the most recent label"
    page.keyboard.press("Enter")
    _wait_attr(page, "marks", "2")
    assert "brush" in page.locator(".mk").nth(1).inner_text()
    page.keyboard.press("v")
    shot("05_two_marks")

    # ---- the fills sit on the cells: z19 screenshot with the brush mark, then without it (undo), diff vs the cell squares
    bc = g.lonlat(575.5, 531.5)
    page.evaluate(f"window.__map.jumpTo({{center: [{bc[0]}, {bc[1]}], zoom: 18.5}})")
    _settle(page, 1500)
    with_marks = _shot(page, "m2_marking/06_z19_with_marks")
    page.keyboard.press("Control+z"); _wait_attr(page, "marks", "1"); _settle(page, 800)
    without = _shot(page, "m2_marking/07_z19_brush_mark_undone")
    page.keyboard.press("Control+Shift+z"); _wait_attr(page, "marks", "2"); _settle(page, 600)
    diff = (np.abs(with_marks - without).max(axis=2) > 2)
    from PIL import Image, ImageDraw
    boxm = page.locator("#map").bounding_box()
    exp = Image.new("L", (diff.shape[1], diff.shape[0]), 0)
    dr = ImageDraw.Draw(exp)
    for i in brush_expected:
        c, r = i % 1024, i // 1024
        pts = [_px(page, *g.lonlat(c + dx, r + dy)) for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1))]
        dr.polygon([(x - boxm["x"], y - boxm["y"]) for x, y in pts], fill=255)
    expm = np.asarray(exp) > 0
    from scipy import ndimage
    near = ndimage.binary_dilation(expm, iterations=3)
    core = ndimage.binary_erosion(expm, iterations=3)
    outside = (diff & ~near).sum() / max(diff.sum(), 1)
    covered = (diff & core).sum() / max(core.sum(), 1)
    print(f"\nz19 fill vs expected cell squares: {core.sum()} core px, {covered:.3f} of them tinted, {outside:.4f} of changed px outside the squares+3px")
    assert covered > 0.97 and outside < 0.01, (covered, outside)
    # ... and one cell beyond each end of the stroke is untouched
    for c in (ca[0] - 3, cb[0] + 3):
        x, y = _px(page, *g.lonlat(c + .5, ca[1] + .5)); x -= boxm["x"]; y -= boxm["y"]
        assert not diff[int(y), int(x)], f"a cell outside the mark changed at col {c}"

    # ---- persistence: reload, the marks and the queue count come back
    _flush(page)
    page.reload()
    page.wait_for_selector('.app[data-load="ready"]', timeout=180000)
    _wait_attr(page, "marks", "2")
    assert page.locator('[data-testid="qcount"]').first.inner_text() == "2 marks"
    _settle(page)
    assert page.locator(".mk").count() == 2

    # ---- select by click, delete, undo / redo
    mid = _attr(page, "sel")
    assert mid == ""
    page.evaluate("window.__map.jumpTo({zoom: 16})"); _settle(page, 500)
    page.mouse.click(*_px(page, *g.lonlat(575.5, 531.5)))
    page.wait_for_function("document.querySelector('.app').dataset.sel !== ''")
    assert page.locator(".mk.sel").count() == 1 and "brush" in page.locator(".mk.sel").inner_text()
    page.keyboard.press("Delete"); _wait_attr(page, "marks", "1")
    page.keyboard.press("Control+z"); _wait_attr(page, "marks", "2")
    page.keyboard.press("Control+Shift+z"); _wait_attr(page, "marks", "1")
    page.keyboard.press("Control+z"); _wait_attr(page, "marks", "2")
    page.keyboard.press("Control+z"); page.wait_for_timeout(200)           # the undo stack is per session: the creations before the reload are not in it
    assert _attr(page, "marks") == "2" and "nothing to undo" in page.locator('[data-testid="mark-msg"]').inner_text()

    # ---- Alt-drag erases from the selected mark, Shift-drag adds to it
    page.mouse.click(*_px(page, *g.lonlat(575.5, 531.5)))
    page.wait_for_function("document.querySelector('.app').dataset.sel !== ''")
    n_before = int(page.locator(".mk.sel").inner_text().split("cells")[0].split()[-1])
    page.keyboard.press("b")
    ex, ey = _px(page, *g.lonlat(575.5, 531.5))
    page.keyboard.down("Alt"); page.mouse.move(ex, ey); page.mouse.down(); page.mouse.move(ex + 40, ey, steps=4); page.mouse.up(); page.keyboard.up("Alt")
    page.wait_for_timeout(300)
    n_after = int(page.locator(".mk.sel").inner_text().split("cells")[0].split()[-1])
    assert n_after < n_before, (n_before, n_after)
    page.keyboard.press("Control+z"); page.wait_for_timeout(300)
    assert int(page.locator(".mk.sel").inner_text().split("cells")[0].split()[-1]) == n_before
    page.keyboard.press("v")

    # ---- a polygon closed by a double click, then undone while still a draft vertex-by-vertex
    page.keyboard.press("l")
    for c, r in [(600, 560), (610, 560), (610, 570)]:
        page.mouse.click(*_px(page, *g.lonlat(c, r)))
    _wait_attr(page, "draft", "3")
    page.keyboard.press("Control+z"); _wait_attr(page, "draft", "2")
    page.keyboard.press("Backspace"); _wait_attr(page, "draft", "1")
    page.keyboard.press("Escape"); _wait_attr(page, "draft", "0")
    for c, r in [(600, 560), (610, 560)]:
        page.mouse.click(*_px(page, *g.lonlat(c, r)))
    page.mouse.dblclick(*_px(page, *g.lonlat(610, 570)))
    page.wait_for_selector('[data-testid="picker"]')
    page.locator('.pk[data-label="Cropland -> Cropland"]').click()
    _wait_attr(page, "marks", "3")
    page.keyboard.press("Control+z"); _wait_attr(page, "marks", "2")
    page.keyboard.press("Escape")

    # ---- the override on the brush mark (judged instead of the per-cell types), tile statuses
    brush_row = page.locator(".mk").filter(has_text="brush")
    brush_row.locator('[data-testid="override"]').select_option("missed_change")
    page.wait_for_timeout(300)
    assert "majority" in brush_row.inner_text()
    page.keyboard.press("d")
    _flush(page)
    # another tile: looked at, nothing wrong
    other = "32612_418080_3686400_r7_c7"
    page.goto(f"{web}/?tile={other}&z=14.6")
    page.wait_for_selector('.app[data-load="ready"]', timeout=180000)
    page.keyboard.press("d")
    page.wait_for_timeout(300)
    page.goto(f"{web}/?tile={CLUSTER_TILE}&z=14.6")
    page.wait_for_selector('.app[data-load="ready"]', timeout=180000)
    _wait_attr(page, "marks", "2")

    # ---- export: the three buttons and Ctrl+S
    cells_p = _download(page, "cells CSV", tmp_path / "cells.csv")
    poly_p = _download(page, "polygons GeoJSON", tmp_path / "polys.geojson")
    rev_p = _download(page, "review JSON", tmp_path / "review.json")
    got_names = []
    page.on("download", lambda d: got_names.append(d.suggested_filename))
    page.keyboard.press("Control+s"); page.wait_for_timeout(1500)
    assert sorted(n.split("_")[1].split(".")[0] for n in got_names) == ["cells", "polygons", "review"], got_names
    assert "exported 2 marks" in page.locator('[data-testid="mark-msg"]').inner_text()

    df = pd.read_csv(cells_p)
    assert df.mark_id.nunique() == 2
    poly_id = df[df["tool"] == "polygon"].mark_id.iloc[0]
    pm = df[df.mark_id == poly_id]
    cells_poly = set(map(int, pm.row * 1024 + pm.col))
    assert must <= cells_poly <= may, (len(must), len(cells_poly), len(may), sorted(cells_poly ^ must)[:5])
    bm = df[df["tool"] == "brush"]
    assert set(map(int, bm.row * 1024 + bm.col)) == brush_expected
    # every exported cell against the COG read with rasterio
    r, c = df.row.to_numpy(), df.col.to_numpy()
    assert (df.model9.to_numpy() == cog[0][r, c]).all() and (df.model4.to_numpy() == cog[1][r, c]).all()
    for k in range(9):
        assert (df[f"p9_{k}"].to_numpy() == cog[2 + k][r, c]).all(), k
    x, y = g.x0 + 10.0 * (c + .5), g.y1 - 10.0 * (r + .5)
    assert np.allclose(df.x, x) and np.allclose(df.y, y)
    lon, lat = g.to_ll.transform(x, y)
    assert np.abs(df.lon - lon).max() < 1e-7 and np.abs(df.lat - lat).max() < 1e-7
    assert (df.model9_name == [NAMES9[v] for v in cog[0][r, c]]).all()
    want_et = [error_type(NAMES9[m], lab) for m, lab in zip(cog[0][r, c], df.label)]
    assert df.error_type.tolist() == want_et, "JS error types == Python error types on real cells"
    assert (df.model == "W1ac25").all() and df.model_sha256.str.len().eq(64).all() and df.precision.isin(["fp16", "fp32"]).all()
    assert (df.tile_id == CLUSTER_TILE).all() and (df.epsg == EPSG).all()
    pm_types = pm.error_type.value_counts().to_dict()
    print(f"\npolygon mark: {len(pm)} cells, {pm_types}; majority {pm.mark_error_type.iloc[0]}; brush mark {len(bm)} cells, "
          f"override {bm.mark_error_type_override.iloc[0]}")
    assert pm_types.get("false_change", 0) >= 4 and pm_types.get("wrong_stable_class", 0) > 0 and pm_types.get("correct", 0) > 0
    assert pm.mark_error_type.iloc[0] == "correct"
    assert bm.mark_error_type_override.eq("missed_change").all() and pm.mark_error_type_override.isna().all()

    gj = json.loads(poly_p.read_text())
    assert len(gj["features"]) == 2 and {f["properties"]["mark_id"] for f in gj["features"]} == set(df.mark_id)
    rev = json.loads(rev_p.read_text())
    tiles = {t["tile_id"]: t for t in rev["tiles"]}
    assert tiles[CLUSTER_TILE]["status"] == "done" and tiles[CLUSTER_TILE]["n_marks"] == 2
    assert tiles[other]["status"] == "done" and tiles[other]["n_marks"] == 0, "done with no marks is exported"
    assert rev["format"] == "errapp-review" and len(rev["legend"]["nine"]) == 9

    # ---- the cells file through the sampler
    pts = B.sample_cells(cells_p, 20.0, 0)
    for i, mid_ in enumerate(df.mark_id.drop_duplicates()):
        m = df[df.mark_id == mid_]
        keep = m if m.mark_error_type_override.notna().any() else m[m.error_type != "correct"]
        keys = {(int(np.floor(a / 20)), int(np.floor(b / 20))) for a, b in zip(keep.x, keep.y)}
        got = pts[pts.poly == i]
        print(f"  sampler {mid_} ({m.label.iloc[0]}, {m['tool'].iloc[0]}): {len(m)} cells -> keep {len(keep)} -> {len(got)} rows (expected {len(keys)})")
        assert len(got) == len(keys) > 0
        assert set(zip(got.col, got.row)) <= set(zip(keep.col, keep.row))
    allp = B.sample_cells(cells_p, 20.0, 0, keep_correct=True)
    assert len(allp) > len(pts)

    # ---- wipe the store and the statuses, import the files back
    page.evaluate("localStorage.clear()")
    page.evaluate("new Promise(r => { const q = indexedDB.deleteDatabase('errapp'); q.onsuccess = q.onerror = q.onblocked = () => r(1); })")
    page.goto(f"{web}/?tile={CLUSTER_TILE}&z=16")
    page.wait_for_selector('.app[data-load="ready"]', timeout=180000)
    _wait_attr(page, "marks", "0")
    page.locator('[data-testid="import"]').set_input_files([str(cells_p), str(rev_p), str(poly_p)])
    _wait_attr(page, "marks", "2")
    msg = page.locator('[data-testid="mark-msg"]').inner_text()
    print("\nimport message:", msg)
    assert "2 marks added, 0 replaced" in msg and "tile statuses" in msg and "outlines only" in msg
    assert json.loads(page.evaluate("localStorage.getItem('errapp.status.v1')"))[other] == "done"
    page.locator('[data-testid="import"]').set_input_files([str(cells_p)])
    page.wait_for_function("document.querySelector('[data-testid=\"mark-msg\"]').innerText.includes('0 marks added, 2 replaced')")
    page.wait_for_timeout(300)
    again = _download(page, "cells CSV", tmp_path / "cells2.csv")
    assert again.read_text() == cells_p.read_text(), "export -> import -> export is the identity"
    _settle(page, 800); shot("08_after_import")
    assert page.locator('[data-testid="qcount"]').first.inner_text() == "2 marks"


def test_no_page_errors(errors, procs):
    # a basemap tile request cancelled by the next page.goto() is maplibre's AJAXError, not an app error
    real = [e for e in errors if not ("AJAXError" in e and "tiles.maps.eox.at" in e)]
    assert not real, real[:5]
    for p in procs:
        assert p.poll() is None
