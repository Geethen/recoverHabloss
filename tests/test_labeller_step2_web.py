"""labeller step 2 in a browser: Chromium with WebGPU and the GPU switched off, the production bundle on its own
`vite preview` port (built into a temp dir: the user's dev server and labeller/dist are not touched).

Needs the network (Esri Wayback, EOX, the Earth Engine token broker, the AlphaEarth zarr). The Earth Engine
test SKIPS, with the reason printed, when the broker cannot be reached; everything else fails instead.
Screenshots go to $LABELLER_SHOTS (default: a temp dir).

Any page error fails a test. A console.error fails it too, except `Failed to load resource` lines whose
URL is on a third-party TILE host (a basemap tile 404 on a flaky network is the basemap's, not ours).
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
APP = ROOT / "labeller"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent))
import labeller_maps_fixture as FX  # noqa: E402

import label_cell as LC  # noqa: E402

sync_api = pytest.importorskip("playwright.sync_api")
rasterio = pytest.importorskip("rasterio")
pyproj = pytest.importorskip("pyproj")
PIL = pytest.importorskip("PIL.Image")
NODE = shutil.which("node")
NM = Path(os.environ.get("LABELLER_NODE_MODULES") or Path.home() / ".cache" / "labeller-node" / "node_modules")
VITE = NM / "vite" / "bin" / "vite.js"
SHOTS = Path(os.environ.get("LABELLER_SHOTS") or tempfile.mkdtemp(prefix="labeller-step2-shots-"))
INFER = ROOT / "data" / "inference"

pytestmark = pytest.mark.skipif(not (NODE and VITE.exists()), reason="labeller not installed (labeller/setup.sh)")

#: Third-party TILE hosts whose failed loads are not ours. Nothing else is allowed.
TILE_HOSTS = ("eox.at", "arcgis.com", "arcgisonline.com", "openstreetmap.org", "cartocdn.com")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


#: where the module's `server` fixture built the bundle, so a test can start a second preview of the SAME build with other data
BUILT: dict = {}


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    out = tmp_path_factory.mktemp("dist")
    cache = tmp_path_factory.mktemp("vcache")
    # the maps come from a fixed four-patch fixture, not the drive (tests/labeller_maps_fixture.py)
    env = dict(os.environ, LABELLER_VITE_CACHE=str(cache), LABELLER_INFERENCE_DIR=str(FX.inference_dir()))
    b = subprocess.run([NODE, str(VITE), "build", "--outDir", str(out), "--emptyOutDir"], cwd=APP, capture_output=True, text=True, env=env)
    assert b.returncode == 0, b.stdout[-2000:] + b.stderr[-2000:]
    BUILT.update(out=out, cache=cache)
    port = _free_port()
    proc = subprocess.Popen([NODE, str(VITE), "preview", "--host", "127.0.0.1", "--outDir", str(out)], cwd=APP,
                            env=dict(env, LABELLER_PORT=str(port)), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}/"
    for _ in range(150):
        try:
            urllib.request.urlopen(url, timeout=1)
            break
        except Exception:
            time.sleep(0.2)
    else:
        proc.kill()
        pytest.fail("vite preview did not start")
    yield url
    proc.terminate()
    proc.wait(timeout=10)


@pytest.fixture(scope="module")
def browser():
    SHOTS.mkdir(parents=True, exist_ok=True)
    with sync_api.sync_playwright() as pw:
        b = pw.chromium.launch(args=["--disable-gpu", "--disable-features=WebGPU", "--use-angle=swiftshader",
                                     "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        yield b
        b.close()


class Session:
    def __init__(self, browser, url, viewport=(1500, 900), before=None):
        self.errors: list[str] = []
        self.dialogs: list[str] = []
        self.warnings: list[str] = []
        self.accept = True
        self.extra_hosts: tuple[str, ...] = ()
        self.allow_text: tuple[str, ...] = ()      # per-test, for a failure the test itself injects
        self.ctx = browser.new_context(viewport={"width": viewport[0], "height": viewport[1]}, accept_downloads=True)
        self.page = self.ctx.new_page()
        self.page.on("pageerror", lambda e: self.errors.append(f"pageerror: {e}"))
        self.page.on("console", self._console)
        self.page.on("dialog", self._dialog)
        if before:
            before(self.ctx)                          # routes that must be in place before the page loads
        self.page.goto(url)
        self.ready()

    def ready(self):
        p = self.page
        p.wait_for_function("window.__labellerImagery != null && window.__labellerMap != null", timeout=60000)
        p.wait_for_function("document.querySelectorAll('[data-testid=patch-select] option').length > 1", timeout=30000)

    def _console(self, msg):
        if msg.type == "warning":
            self.warnings.append(msg.text)
        if msg.type != "error":
            return
        if any(t in msg.text for t in self.allow_text):
            return
        if "Failed to load resource" in msg.text:
            host = urlparse(msg.location.get("url", "")).hostname or ""
            if host.endswith(TILE_HOSTS + self.extra_hosts):
                return
            # the optional country-map tile server (labeller/server/norway_tiles.py) is not started by these tests:
            # the dev proxy answers 502 for it, and the app goes on without the server's layer list, as designed
            if "/norway/layers.json" in msg.location.get("url", "") and "502" in msg.text:
                return
        # deck.gl's TileLayer cancels the in-flight AlphaEarth (source.coop zarr) tile requests when the view
        # moves and the upstream example logs each cancellation with console.error. It is a cancelled
        # third-party tile fetch, not a fault; the signature is exact (AbortError + the tile pruner's frame).
        if msg.text.startswith("AbortError: signal is aborted without reason") and "_pruneRequests" in msg.text:
            return
        self.errors.append(f"console.error: {msg.text} @ {msg.location.get('url', '')}")

    def _dialog(self, d):
        self.dialogs.append(d.message)
        d.accept() if self.accept else d.dismiss()

    def shot(self, name):
        self.page.screenshot(path=str(SHOTS / name))

    def debug(self):
        return self.page.evaluate("window.__labellerImagery.debug()")

    def pick_patch(self, patch):
        self.page.locator("[data-testid=patch-select]").select_option(patch)
        self.page.wait_for_function("/cells/.test(document.querySelector('[data-testid=patch-status]').textContent)", timeout=30000)
        self.page.wait_for_function("window.__labellerDeck && window.__labellerDeck.some(l => l.id.startsWith('patch-'))", timeout=30000)
        time.sleep(1.0)

    def screen(self, lon, lat):
        return self.page.evaluate("""([lon, lat]) => { const m = window.__labellerMap; const p = m.project([lon, lat]);
            const r = m.getCanvas().getBoundingClientRect(); return [p.x + r.left, p.y + r.top]; }""", [lon, lat])

    def lnglat(self, x, y):
        return self.page.evaluate("""([x, y]) => { const m = window.__labellerMap; const r = m.getCanvas().getBoundingClientRect();
            const q = m.unproject([x - r.left, y - r.top]); return [q.lng, q.lat]; }""", [x, y])

    def click_lonlat(self, lon, lat):
        x, y = self.screen(lon, lat)
        self.page.mouse.click(x, y)

    def labels(self):
        raw = self.page.evaluate("Object.keys(localStorage).filter(k => k.startsWith('labeller:labels:v1:')).map(k => localStorage.getItem(k))")
        return json.loads(raw[0]) if raw else {}

    def count(self):
        return int(self.page.locator("[data-testid=saved-count]").inner_text().split()[0])

    def wait_idle(self, ms=1500):
        # 'idle' may never come if nothing is left to render: do not wait for it past 3 s
        self.page.evaluate("Promise.race([new Promise(r => window.__labellerMap.once('idle', r)), new Promise(r => setTimeout(r, 3000))])")
        time.sleep(ms / 1000)

    def finish(self):
        self.ctx.close()
        assert not self.errors, "\n".join(self.errors)


def _mapspec(patch):
    """the map the app draws for `patch` by default: the fixture's first seed block"""
    return FX.mapspec(patch)


def _qml(path):
    import xml.etree.ElementTree as ET
    return {int(e.get("value")): (e.get("label"), e.get("color")) for e in ET.parse(path.with_suffix(".qml")).getroot().iter("paletteEntry")}


def _cell_lonlat(tif, row, col, dr=0.5, dc=0.5):
    with rasterio.open(tif) as r:
        x, y = r.transform @ (col + dc, row + dr)
        return pyproj.Transformer.from_crs(r.crs, 4326, always_xy=True).transform(x, y)


# ---------------------------------------------------------------------------------------------------------
@pytest.fixture
def s(browser, server):
    sess = Session(browser, server)
    # the embedding overlay (ONNX + zarr tiles on the CPU) is the slow part of a software-GL page and is not
    # what these tests are about; the test of the overlay's own checkbox turns it back on
    sess.page.locator("#ov-embed").uncheck(force=True)
    yield sess
    sess.finish()


def test_patch_map_is_drawn_exactly_and_the_readout_equals_rasterio(s):
    tif = _mapspec("cov_p0026")
    names = _qml(tif)
    with rasterio.open(tif) as r:
        arr = r.read(1)
    s.pick_patch("cov_p0026")
    p = s.page
    p.locator("#ov-embed").uncheck(force=True)      # the embedding overlay is not under test and is the slow part
    # the legend is the qml's, shown in the picker
    legend = p.locator("[data-testid=patch-legend]").inner_text()
    for _, (n, _) in names.items():
        assert n in legend
    s.shot("s2_01_patch_picked.png")
    # (a) the cell readout at a few cells == rasterio at that cell
    h, w = arr.shape
    rng = np.random.default_rng(3)
    # the patch sits between the two panels, and the controls card covers its right part: cells from the
    # left-middle window, which is on screen and under nothing
    r0, r1, c0, c1 = int(h * 0.25), int(h * 0.75), int(w * 0.08), int(w * 0.42)
    win = arr[r0:r1, c0:c1]
    cells = []
    for code in np.unique(win):
        if code == 255:
            continue
        rr, cc = np.argwhere(win == code)[0]
        cells.append((int(rr + r0), int(cc + c0)))
    for _ in range(2):
        cells.append((int(rng.integers(r0, r1)), int(rng.integers(c0, c1))))
    seen_codes = set()
    for row, col in cells:
        lon, lat = _cell_lonlat(tif, row, col)
        # at z18 a screen pixel is ~0.5 m: the click lands on this cell and no other
        p.evaluate("([lon, lat]) => window.__labellerMap.jumpTo({ center: [lon, lat], zoom: 18 })", [lon, lat])
        s.wait_idle(300)
        s.click_lonlat(lon, lat)
        want = LC.cell(lon, lat)
        assert s.page.locator("[data-testid=cell-id]").inner_text() == f"{want['epsg']}_{int(want['x0'])}_{int(want['y0'])}"
        code = int(arr[row, col])
        seen_codes.add(code)
        txt = p.locator("[data-testid=model-read]").inner_text()
        assert f"{names[code][0]} [code {code}]" in txt, (txt, code)
    assert len(seen_codes) >= 2, "the test needs at least two different classes to be worth anything"
    # (b) alignment: at 100% opacity with the embeddings hidden the screen pixel IS the qml colour, and the
    # boundary between two adjacent cells of different classes sits where the exact UTM edge projects to
    p.locator("[data-testid=patch-opacity]").fill("100")
    p.locator("#ov-embed").uncheck(force=True)
    pair = None
    for row in range(h // 2 - 40, h // 2 + 40):
        for col in range(w // 2 - 60, w // 2 + 60):
            a, b = int(arr[row, col]), int(arr[row, col + 1])
            if a != b and 255 not in (a, b) and names[a][1] != names[b][1]:
                pair = (row, col, a, b)
                break
        if pair:
            break
    assert pair, "no adjacent pair of different classes near the middle of the patch"
    row, col, a, b = pair
    lon, lat = _cell_lonlat(tif, row, col + 1, 0.5, 0.0)          # the shared edge's midpoint
    p.evaluate("([lon, lat]) => window.__labellerMap.jumpTo({ center: [lon, lat], zoom: 18 })", [lon, lat])
    s.wait_idle(2500)
    p.locator("[data-testid=patch-opacity]").fill("100")
    time.sleep(1.0)
    x, y = s.screen(lon, lat)
    s.shot("s2_02_cell_boundary_z18.png")
    img = PIL.open(SHOTS / "s2_02_cell_boundary_z18.png").convert("RGB")
    hexrgb = lambda c: tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))
    ca, cb = hexrgb(names[a][1]), hexrgb(names[b][1])
    near = lambda u, v: max(abs(i - j) for i, j in zip(u, v)) <= 8
    yy = int(round(y))
    left, right = img.getpixel((int(x) - 6, yy)), img.getpixel((int(x) + 6, yy))
    assert near(left, ca) and near(right, cb), (left, ca, right, cb)
    # walk along the row: the colour switches within one pixel of the projected edge
    row_px = [img.getpixel((xx, yy)) for xx in range(int(x) - 15, int(x) + 16)]
    flip = next(i for i, c in enumerate(row_px) if near(c, cb)) + int(x) - 15
    assert abs(flip - x) <= 1.5, (flip, x)
    # 'change only' hides stable classes, decided from the NAME in the qml (not from a code): find a change
    # cell with a stable neighbour, look at the edge between them at z18, with and without the option
    is_change = {c: n.split(" -> ")[0].strip() != n.split(" -> ")[1].strip() for c, (n, _) in names.items()}
    pair = None
    for r_, c_ in np.argwhere(np.isin(arr, [c for c, v in is_change.items() if v])):
        if c_ + 1 < w and int(arr[r_, c_ + 1]) in is_change and not is_change[int(arr[r_, c_ + 1])]:
            pair = (int(r_), int(c_))
            break
    assert pair, "the patch has no change cell next to a stable cell"
    r_, c_ = pair
    cc, sc = hexrgb(names[int(arr[r_, c_])][1]), hexrgb(names[int(arr[r_, c_ + 1])][1])
    lon, lat = _cell_lonlat(tif, r_, c_ + 1, 0.5, 0.0)
    p.evaluate("([lon, lat]) => window.__labellerMap.jumpTo({ center: [lon, lat], zoom: 18 })", [lon, lat])
    s.wait_idle(2500)
    x, y = s.screen(lon, lat)

    def look(name):
        s.shot(name)
        im = PIL.open(SHOTS / name).convert("RGB")
        return im.getpixel((int(x) - 6, int(round(y)))), im.getpixel((int(x) + 6, int(round(y))))
    l0, r0 = look("s2_03a_change_only_off.png")
    assert near(l0, cc) and near(r0, sc), (l0, cc, r0, sc)                 # both drawn
    p.locator("[data-testid=patch-changeonly]").check(force=True)
    time.sleep(2.5)
    l1, r1 = look("s2_03b_change_only_on.png")
    assert near(l1, cc), "the change pixel must remain"
    assert not near(r1, sc), f"the stable pixel must vanish, still {r1}"
    p.locator("[data-testid=patch-changeonly]").uncheck(force=True)


def test_selected_cell_links_equal_the_deployed_apps(s):
    from test_labeller_step2 import _app_block
    s.pick_patch("cov_p0026")
    tif = _mapspec("cov_p0026")
    s.page.locator("#ov-embed").uncheck(force=True)
    lon, lat = _cell_lonlat(tif, 400, 400)
    s.page.evaluate("([lon, lat]) => window.__labellerMap.jumpTo({ center: [lon, lat], zoom: 18 })", [lon, lat])
    s.wait_idle(300)
    s.click_lonlat(lon, lat)
    # the centre of the cell the PAGE says is selected (its id is epsg_x0_y0)
    epsg, x0, y0 = map(int, s.page.locator("[data-testid=cell-id]").inner_text().split("_"))
    inv = pyproj.Transformer.from_crs(epsg, 4326, always_xy=True)
    clon, clat = inv.transform(x0 + 5, y0 + 5)
    app = _app_block("const GE_RANGE_D", "// ── Justin Braaten") + _app_block("function waybackSiteUrl", "// ═══")
    run = subprocess.run([NODE, "-e", app + f"\nconsole.log(JSON.stringify([googleEarthUrl({clat!r}, {clon!r}), waybackSiteUrl({clat!r}, {clon!r})]));"],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    ge, wb = json.loads(run.stdout)
    earth = s.page.locator("[data-testid=link-earth]")
    way = s.page.locator("[data-testid=link-wayback]")
    assert earth.get_attribute("href") == ge, (earth.get_attribute("href"), ge)
    assert way.get_attribute("href") == wb
    assert earth.get_attribute("target") == "_blank" and "noopener" in earth.get_attribute("rel")
    assert earth.inner_text() == "Google Earth" and way.inner_text() == "Wayback"      # the app's wording
    s.shot("s2_04_links.png")


def test_wayback_swipe_V_B_and_exclusivity(s):
    p = s.page
    s.pick_patch("cov_p0026")
    p.locator("#wb-on").check(force=True)
    p.wait_for_function("window.__labellerImagery.debug().wbCmpOn === true", timeout=90000)
    d = s.debug()
    assert d["mapSource"] == "wayback" and d["wbOn"] and d["release"] < d["releaseB"], d     # A older than B, on
    assert p.locator("#wb-local").is_checked(), "the local-imagery filter is on by default (AL13.6)"
    assert p.locator("#wb-swipe").is_visible() and p.locator("#wb-swipe-labels").is_visible()
    labels = p.locator("#wb-swipe-labels").inner_text()
    assert "◀" in labels and "▶" in labels
    box = p.locator("#wb-swipe-labels").bounding_box()
    cp = p.locator("[data-testid=control-side]").bounding_box()      # the left panel's width follows the window
    assert box["x"] >= cp["x"] + cp["width"], "the date labels must clear the labeller's left panel (they are top-left, section AL13.6)"
    time.sleep(4)
    s.shot("s2_05_wayback_swipe.png")
    # V: the single view of the 2018 release, swipe off
    p.keyboard.press("v")
    p.wait_for_function("window.__labellerImagery.debug().wbCmpOn === false && !!window.__labellerImagery.debug().yearLabel", timeout=20000)
    d18 = s.debug()
    pill = p.locator("[data-testid=img-year-label]")
    assert pill.is_visible() and pill.inner_text().startswith("2018 · Wayback"), pill.inner_text()
    assert not p.locator("#wb-swipe").is_visible()
    assert "On screen: Wayback" in p.locator("#img-year").inner_text()
    assert p.locator("#wb-compare").is_enabled() and not p.locator("#wb-compare").is_checked(), "the swipe stays available from the card"
    time.sleep(3)
    s.shot("s2_06_wayback_V_2018.png")
    p.keyboard.press("b")
    p.wait_for_function("window.__labellerImagery.debug().yearLabel?.startsWith('2024')", timeout=20000)
    d24 = s.debug()
    assert d24["release"] > d18["release"], (d18["release"], d24["release"])         # 2024's release is newer than 2018's
    assert "yr from 2024" in pill.inner_text() and pill.inner_text().startswith("2024 · Wayback"), pill.inner_text()
    s.shot("s2_07_wayback_B_2024.png")
    # the swipe comes back from the card
    p.locator("#wb-compare").check(force=True)
    p.wait_for_function("window.__labellerImagery.debug().wbCmpOn === true", timeout=10000)
    assert p.locator("#wb-swipe").is_visible() and not pill.is_visible()
    dd = s.debug()
    assert dd["release"] < dd["releaseB"], dd           # back on the 2018 / 2024 pair, not on the year the single view showed
    # exclusivity: picking a basemap turns the archive OFF and the basemap is what is claimed
    p.locator("#base-select").select_option("esri")
    p.wait_for_function("window.__labellerImagery.debug().wbOn === false", timeout=10000)
    d = s.debug()
    assert d["mapSource"] == "base" and d["base"] == "esri" and not p.locator("#wb-on").is_checked()
    assert not p.locator("#wb-swipe").is_visible()
    vis = p.evaluate("(() => { const m = window.__labellerMap; return { wb: m.getLayoutProperty('wayback-layer', 'visibility'), esri: m.getLayoutProperty('base-esri', 'visibility') }; })()")
    assert vis == {"wb": "none", "esri": "visible"}
    # and the other way round: Wayback back on claims the map from the basemap picker's source
    p.locator("#wb-on").check(force=True)
    p.wait_for_function("window.__labellerImagery.debug().mapSource === 'wayback'", timeout=60000)


def test_eox_V_B_layer_order_and_year_less_sources(s):
    p = s.page
    seen: list[tuple[str, int]] = []
    p.on("response", lambda r: seen.append((r.url, r.status)))
    p.locator("#base-select").select_option("s2c2024")
    s.wait_idle(1500)
    p.keyboard.press("v")
    p.wait_for_function("document.querySelector('#base-select').value === 's2c2018'")
    pill = p.locator("[data-testid=img-year-label]")
    assert pill.inner_text().startswith("2018 · ") and "2018" in pill.inner_text()
    assert "2018" in p.locator("#img-year").inner_text()
    vis = p.evaluate("(() => { const m = window.__labellerMap; const o = {}; for (const y of [2017, 2018, 2019, 2024, 2025]) o[y] = [m.getLayoutProperty('base-s2c' + y, 'visibility'), m.getPaintProperty('base-s2c' + y, 'raster-opacity')]; return o; })()")
    # the other V / B year stays loaded at opacity 0, so the next press is an opacity swap over tiles already in
    assert vis == {"2017": ["none", 0], "2018": ["visible", 1], "2019": ["none", 0], "2024": ["visible", 0], "2025": ["none", 0]}, vis
    for _ in range(120):                    # the 2018 mosaic's tiles load once V has made it visible
        if any("s2cloudless-2018_3857" in u and st == 200 for u, st in seen):
            break
        time.sleep(0.5)
    else:
        pytest.fail(f"no 200 for an EOX 2018 tile; saw {[x for x in seen if 'eox' in x[0]][:5]}")
    s.shot("s2_08_eox_2018.png")
    p.keyboard.press("b")
    p.wait_for_function("document.querySelector('#base-select').value === 's2c2024'")
    assert pill.inner_text().startswith("2024 · ")
    # the buttons in the card do the same as the keys
    p.locator("#btn-year-a").click()
    p.wait_for_function("document.querySelector('#base-select').value === 's2c2018'")
    # a source with no year pair: V turns the Wayback archive on and shows 2018 there (it used to refuse)
    p.locator("#base-select").select_option("osm")
    p.keyboard.press("v")
    p.wait_for_function("document.getElementById('wb-on').checked", timeout=30000)
    assert p.evaluate("getComputedStyle(document.getElementById('wb-select')).display") != "none"   # its controls appear
    p.locator("#wb-on").uncheck(force=True)
    assert p.evaluate("getComputedStyle(document.getElementById('wb-select').parentElement).display") == "none"
    # the raster stack sits BELOW the deck layers: every base-*, the archive slot and `labels` come before the
    # first deck (custom) layer, which is the embeddings, placed just under the deck-floor sentinel; every
    # other deck layer is above the sentinel
    order = p.evaluate("window.__labellerMap.getLayersOrder().map(id => [id, window.__labellerMap.getLayer(id).type])")
    ids = [i for i, _ in order]
    floor = ids.index("deck-floor")
    customs = [i for i, (_, t) in enumerate(order) if t == "custom"]
    assert customs, "no deck layers in the style"
    rasters = [ids.index(f"base-s2c{y}") for y in range(2017, 2026)] + [ids.index(n) for n in ("base-esri", "base-osm", "imagery-slot", "labels")]
    assert max(rasters) < min(customs), (rasters, customs)
    # deck groups its layers by beforeId: the embeddings' group is the one placed before the sentinel
    assert ids[min(customs)].endswith("before:deck-floor") and min(customs) < floor, ids[min(customs)]
    assert all(c > floor for c in customs if not ids[c].endswith("before:deck-floor")), (customs, floor)
    # the embedding overlay: its checkbox and hold-Space both hide it
    deck = lambda: {l["id"]: l["visible"] for l in p.evaluate("window.__labellerDeck")}
    p.locator("#ov-embed").check(force=True)
    p.wait_for_function("window.__labellerDeck.some(l => l.id === 'aef-zarr-layer')", timeout=60000)
    assert deck().get("aef-zarr-layer") is True
    p.locator("#ov-embed").uncheck(force=True)
    p.wait_for_function("window.__labellerDeck.find(l => l.id === 'aef-zarr-layer').visible === false")
    p.locator("#ov-embed").check(force=True)
    p.wait_for_function("window.__labellerDeck.find(l => l.id === 'aef-zarr-layer').visible === true")
    # Space is now a TOGGLE that hides every layer but the basemap imagery (it was "hold Space hides the
    # embedding overlay"): a tap hides and a second tap restores; a hold longer than the peek time (450 ms)
    # hides and restores on release. See test_space_hides_every_layer_but_the_basemap for the rest.
    p.locator("body").click(position={"x": 5, "y": 5})
    p.keyboard.press(" ")
    p.wait_for_function("window.__labellerDeck.find(l => l.id === 'aef-zarr-layer').visible === false")
    p.keyboard.press(" ")
    p.wait_for_function("window.__labellerDeck.find(l => l.id === 'aef-zarr-layer').visible === true")
    p.keyboard.down(" ")
    p.wait_for_function("window.__labellerDeck.find(l => l.id === 'aef-zarr-layer').visible === false")
    time.sleep(0.7)
    p.keyboard.up(" ")
    p.wait_for_function("window.__labellerDeck.find(l => l.id === 'aef-zarr-layer').visible === true")


def test_defaults_change_mode_and_imagery_basemap(s):
    """The app opens on plain Esri World Imagery: RGB mode with the AlphaEarth overlay OFF (it was Change mode with the
    overlay on, which covered the imagery and silently masked drawn shapes); Carto's boundaries and labels are hidden
    over imagery and come back with the 'Dark map' option."""
    p = s.page
    assert p.evaluate("document.querySelector('[data-testid=control-side] [data-state=checked]').textContent") == "RGB"
    assert p.evaluate("window.__labellerBench.mode") == "rgb"
    assert not p.locator("#ov-embed").is_checked()
    assert p.locator("#base-select").input_value() == "esri"
    vis = p.evaluate("(() => { const m = window.__labellerMap; return { esri: m.getLayoutProperty('base-esri', 'visibility'), osm: m.getLayoutProperty('base-osm', 'visibility'), b: m.getLayoutProperty('boundary_country_outline', 'visibility') }; })()")
    assert vis == {"esri": "visible", "osm": "none", "b": "none"}, vis
    p.locator("#base-select").select_option("carto")
    vis = p.evaluate("(() => { const m = window.__labellerMap; return { esri: m.getLayoutProperty('base-esri', 'visibility'), b: m.getLayoutProperty('boundary_country_outline', 'visibility') }; })()")
    assert vis == {"esri": "none", "b": "visible"}, vis
    p.locator("#base-select").select_option("esri")


def test_space_hides_every_layer_but_the_basemap(s):
    p = s.page
    p.locator("#base-select").select_option("esri-labels")
    p.locator("body").click(position={"x": 5, "y": 5})
    vis = lambda: p.evaluate("(() => { const m = window.__labellerMap; return { esri: m.getLayoutProperty('base-esri', 'visibility'), labels: m.getLayoutProperty('labels', 'visibility') }; })()")
    assert vis() == {"esri": "visible", "labels": "visible"}
    p.keyboard.press(" ")
    p.wait_for_function("window.__labellerImagery.debug().hidden === true")
    assert vis() == {"esri": "visible", "labels": "none"}                      # the basemap stays, the place labels go
    assert p.locator("[data-testid=hidden-pill]").inner_text().startswith("layers hidden")
    # every deck layer goes but the saved labels: only the eye / L hides those
    # (a saved mask is one "saved-mask-<tile>" image layer per 128-cell tile it covers, and none without masks)
    LABEL_LAYERS = {"saved-points", "saved-casing", "saved-cells", "saved-polys"}
    shown = {l["id"] for l in p.evaluate("window.__labellerDeck") if l["visible"]}
    assert {i for i in shown if not i.startswith("saved-mask-")} == LABEL_LAYERS, shown
    p.keyboard.press(" ")
    p.wait_for_function("window.__labellerImagery.debug().hidden === false")
    assert vis() == {"esri": "visible", "labels": "visible"}                   # exactly what was there
    assert p.locator("[data-testid=hidden-pill]").count() == 0
    # typing in a text box is not a Space hotkey
    p.locator("[data-testid=expert]").click()
    p.keyboard.type("a b")
    assert p.evaluate("window.__labellerImagery.debug().hidden") is False


def test_a_switch_made_while_hidden_is_honoured_and_the_pill_ends_a_peek(s):
    """Restore re-derives from the current state (no snapshot replay): a basemap chosen while hidden shows its
    labels only after Space; and a pill click during a held Space is not undone by the key-up."""
    p = s.page
    lab = lambda: p.evaluate("window.__labellerMap.getLayoutProperty('labels', 'visibility')")
    p.locator("body").click(position={"x": 5, "y": 5})
    p.keyboard.press(" ")
    p.wait_for_function("window.__labellerImagery.debug().hidden === true")
    p.locator("#base-select").select_option("esri-labels")          # picked while hidden: must NOT show yet
    assert lab() == "none"
    assert p.evaluate("document.activeElement.id") != "base-select"  # the select does not keep Space
    p.keyboard.press(" ")
    p.wait_for_function("window.__labellerImagery.debug().hidden === false")
    assert lab() == "visible"
    # hold, click the pill, release after the peek time: stays shown
    p.keyboard.down(" ")
    p.wait_for_function("window.__labellerImagery.debug().hidden === true")
    p.locator("[data-testid=hidden-pill]").click()
    p.wait_for_function("window.__labellerImagery.debug().hidden === false")
    time.sleep(0.7)
    p.keyboard.up(" ")
    time.sleep(0.4)
    assert p.evaluate("window.__labellerImagery.debug().hidden") is False


def test_box_tool_is_refused_far_out_and_a_huge_box_is_not_enumerated(s):
    p = s.page
    p.evaluate("window.__labellerMap.jumpTo({ zoom: 4 })")
    s.wait_idle(300)
    p.locator("[data-testid=tool-box]").click()
    assert p.locator("[data-testid=box-rect]").count() == 0
    assert "Zoom in" in p.locator("[data-testid=toast]").inner_text()
    p.evaluate("window.__labellerMap.jumpTo({ zoom: 12 })")
    s.wait_idle(300)
    t0 = time.time()
    p.locator("[data-testid=tool-box]").click()
    p.wait_for_selector("[data-testid=box-rect]")
    assert time.time() - t0 < 5
    p.keyboard.press("Escape")


def test_drawing_toolbar_esc_and_the_box_label_is_a_polygon_label(s):
    p = s.page
    tool = lambda: p.evaluate("document.querySelector('#draw-tools button.on').dataset.tool")
    assert tool() == "hand"
    p.keyboard.press("p")                                        # the P hotkey routes through the toolbar's state
    assert tool() == "polygon"
    p.keyboard.press("Escape")
    assert tool() == "hand"
    p.locator("[data-testid=tool-box]").click()
    assert tool() == "box"
    r = p.locator("[data-testid=box-rect]").bounding_box()
    h = p.locator("[data-testid=box-rect] .h.se").bounding_box()
    p.mouse.move(h["x"] + 7, h["y"] + 7)                         # shrink it from the corner, then move it by its inside
    p.mouse.down(); p.mouse.move(h["x"] - 120, h["y"] - 100, steps=4); p.mouse.up()
    r2 = p.locator("[data-testid=box-rect]").bounding_box()
    assert r2["width"] < r["width"] and r2["height"] < r["height"] and abs(r2["x"] - r["x"]) < 1
    p.mouse.move(r2["x"] + r2["width"] / 2, r2["y"] + r2["height"] / 2)
    p.mouse.down(); p.mouse.move(r2["x"] + r2["width"] / 2 + 30, r2["y"] + r2["height"] / 2 + 20, steps=3); p.mouse.up()
    r3 = p.locator("[data-testid=box-rect]").bounding_box()
    assert abs(r3["x"] - r2["x"] - 30) < 1.5 and abs(r3["y"] - r2["y"] - 20) < 1.5
    p.keyboard.press("Enter")                                    # commit: the same selection a closed polygon makes
    p.wait_for_function("document.querySelector('[data-testid=cell-id]')?.textContent === 'new polygon'")
    assert tool() == "hand" and p.locator("[data-testid=box-rect]").count() == 0
    p.keyboard.press("a"); p.keyboard.press("z"); p.keyboard.press("2"); p.keyboard.press("Enter")
    p.wait_for_function("document.querySelector('[data-testid=saved-count]').textContent.startsWith('1 ')")
    rec = list(s.labels().values())[0]
    assert rec["channel"] == "explore_polygon" and rec["geometry"].startswith("POLYGON((") and rec["geometry"].count(",") == 4
    # the stored geometry is a 4-vertex ring and its cells are the ones the panel announced
    n = int(re.search(r"([\d,]+) 10 m cells", p.locator(".lp .cellbox").inner_text()).group(1).replace(",", ""))
    assert n > 100


def test_the_label_form_waits_while_a_box_or_polygon_is_open(s):
    p = s.page
    t = lambda tid: p.locator(f"[data-testid={tid}]")
    p.mouse.click(600, 500)                                      # a cell, with a 2018 class picked
    p.keyboard.press("a")
    picked = t("transition").inner_text()
    assert t("panel-locked").count() == 0 and t("label-form").get_attribute("disabled") is None
    t("tool-box").click()
    assert t("panel-locked").count() == 1 and t("label-form").get_attribute("disabled") is not None
    assert t("save").is_disabled() and t("save").inner_text() == "Label these cells first"
    assert t("class-2018-Cropland").is_disabled()
    p.keyboard.press("s")                                        # the keys are held too, and say why
    assert t("transition").inner_text() == picked and "Label these cells first" in t("toast").inner_text()
    p.keyboard.press("Escape")
    assert t("panel-locked").count() == 0 and not t("class-2018-Cropland").is_disabled()
    p.keyboard.press("p")
    assert t("panel-locked").count() == 1 and t("save").inner_text() == "Close the polygon first"
    p.keyboard.press("Escape")
    assert t("panel-locked").count() == 0


def test_paint_tool_paints_erases_sizes_and_labels_exactly_the_painted_cells(s):
    p = s.page
    t = lambda tid: p.locator(f"[data-testid={tid}]")
    # the paint is redrawn once a frame: wait for the count rather than read it at once
    count_is = lambda n: p.wait_for_function(f"document.querySelector('[data-testid=paint-count]')?.textContent.startsWith('{n} cells')", timeout=3000)
    tif = _mapspec("cov_p0026")
    s.pick_patch("cov_p0026")
    with rasterio.open(tif) as r:
        h, w = r.height, r.width
    cx = _cell_lonlat(tif, h // 2, w // 2)
    p.evaluate("([lon, lat]) => window.__labellerMap.jumpTo({ center: [lon, lat], zoom: 17 })", list(cx))
    s.wait_idle(800)
    t("tool-paint").click()
    assert p.evaluate("document.querySelector('#draw-tools button.on').dataset.tool") == "paint"
    assert t("panel-locked").count() == 0                        # nothing painted yet: nothing to wait for
    # brush size: Ctrl+= / Ctrl+- step it and the page itself is not zoomed
    zoom0 = p.evaluate("[window.devicePixelRatio, window.visualViewport.scale]")
    b0 = t("brush-size").inner_text()
    p.keyboard.press("Control+Equal")
    assert t("brush-size").inner_text() != b0
    for _ in range(12):
        p.keyboard.press("Control+Minus")
    assert t("brush-size").inner_text().startswith("1 cell ")
    assert p.evaluate("[window.devicePixelRatio, window.visualViewport.scale]") == zoom0
    # a 1-cell brush: a click paints exactly the 10 m cell of the label grid under it (the patch map's own pixel)
    want = set()
    with rasterio.open(tif) as r:
        for dr, dc in [(0, 0), (0, 1), (2, 3)]:
            row, col = h // 2 + dr, w // 2 + dc
            x, y = r.transform * (col + 0.5, row + 0.5)
            want.add((int(y // 10), int(x // 10)))
            s.click_lonlat(*_cell_lonlat(tif, row, col))
    count_is(3)
    assert t("panel-locked").count() == 1 and t("save").is_disabled()
    # a right-drag erases, Backspace undoes it
    x, y = s.screen(*_cell_lonlat(tif, h // 2 + 2, w // 2 + 3))
    p.mouse.move(x, y); p.mouse.down(button="right"); p.mouse.move(x + 2, y + 1); p.mouse.up(button="right")
    count_is(2)
    p.keyboard.press("Backspace")
    count_is(3)
    s.shot("s2_paint_1_painted.png")
    # the paint is drawn as images on the label grid; the eye (L) hides it with the saved labels, the brush stays
    paint_vis = lambda: p.evaluate("window.__labellerDeck.filter(l => l.id.startsWith('paint-') && l.id !== 'paint-brush').map(l => l.visible)")
    assert paint_vis() and all(paint_vis())
    t("toggle-labels").click()
    p.wait_for_function("window.__labellerDeck.filter(l => l.id.startsWith('paint-') && l.id !== 'paint-brush').every(l => !l.visible)")
    assert p.evaluate("window.__labellerDeck.find(l => l.id === 'paint-brush').visible")
    t("toggle-labels").click()
    p.wait_for_function("window.__labellerDeck.filter(l => l.id.startsWith('paint-') && l.id !== 'paint-brush').every(l => l.visible)")
    # Clear is one undoable step: Undo brings back exactly the cells it cleared
    t("paint-clear").click()
    p.wait_for_function("document.querySelector('[data-testid=paint-count]')?.textContent.startsWith('left paints')", timeout=3000)
    p.wait_for_function("!window.__labellerDeck.some(l => l.id.startsWith('paint-') && l.id !== 'paint-brush')", timeout=3000)
    t("paint-undo").click()
    count_is(3)
    # Enter: exactly those cells are the selection, the form unlocks, and the label stores them as its cell mask
    p.keyboard.press("Enter")
    p.wait_for_function("document.querySelector('[data-testid=cell-id]')?.textContent === 'new polygon'")
    assert t("panel-locked").count() == 0
    assert "3 10 m cells" in p.locator(".lp .cellbox").inner_text()
    # the selection's mask (not yet saved) is hidden by the eye too
    sel_vis = "window.__labellerDeck.filter(l => l.id.startsWith('selected-mask-')).map(l => l.visible)"
    assert p.evaluate(sel_vis) and all(p.evaluate(sel_vis))
    p.keyboard.press("l")
    p.wait_for_function(f"{sel_vis}.every(v => !v)")
    p.keyboard.press("l")
    p.wait_for_function(f"{sel_vis}.every(v => v)")
    assert p.evaluate("document.querySelector('#draw-tools button.on').dataset.tool") == "paint"   # stays on, empty
    for k in ("a", "z", "3", "Enter"):
        p.keyboard.press(k)
    p.wait_for_function("document.querySelector('[data-testid=saved-count]').textContent.startsWith('1 ')")
    rec = next(iter(s.labels().values()))
    got = set()
    for grp in rec["cell_mask"].split(";"):
        row, cols = grp.split(":")
        for part in cols.split(","):
            a, _, b = part.partition("-")
            for c in range(int(a), int(b or a) + 1):
                got.add((int(row), c))
    assert got == want and int(rec["epsg"]) == 32612
    # the saved label's cells are drawn as mask images, hidden by the eye
    p.wait_for_function("window.__labellerDeck.some(l => l.id.startsWith('saved-mask-') && l.visible)")
    # a drag paints a stroke with no gaps; Esc ends the tool and drops what was not labelled
    p.keyboard.press("Control+Equal"); p.keyboard.press("Control+Equal")
    p.mouse.move(520, 600); p.mouse.down(); p.mouse.move(700, 640, steps=3); p.mouse.up()
    time.sleep(0.3)
    n = int(t("paint-count").inner_text().split()[0].replace(",", ""))
    assert n > 30
    p.keyboard.press("Escape")
    assert t("paint-bar").count() == 0 and "dropped" in t("toast").inner_text()
    assert p.evaluate("window.__labellerMap.dragPan.isEnabled()")


def test_paint_follows_the_picked_map_classes(s):
    p = s.page
    t = lambda tid: p.locator(f"[data-testid={tid}]")
    tif = _mapspec("cov_p0070")
    names = {c: n for c, (n, _) in _qml(tif).items()}
    s.pick_patch("cov_p0070")
    with rasterio.open(tif) as r:
        arr, tr, nd = r.read(1), r.transform, r.nodata
    # a 24 x 24 window with two classes or more, and the most common class in it as the pick
    h, w = arr.shape
    best = None
    for r0 in range(0, h - 24, 12):
        for c0 in range(0, w - 24, 12):
            win = arr[r0:r0 + 24, c0:c0 + 24]
            vals, cnt = np.unique(win[win != nd] if nd is not None else win, return_counts=True)
            if len(vals) >= 2 and win.size == cnt.sum() and cnt.max() < 0.8 * win.size and cnt.max() > 0.2 * win.size:
                best = (r0, c0, int(vals[cnt.argmax()])); break
        if best: break
    assert best, "no mixed window in the fixture patch"
    r0, c0, code = best
    cls = names[code]
    p.evaluate("([lon, lat]) => window.__labellerMap.jumpTo({ center: [lon, lat], zoom: 17 })", list(_cell_lonlat(tif, r0 + 12, c0 + 12)))
    s.wait_idle(800)
    p.locator(f"[data-testid=class-mask] button[data-class='{cls}']").click()
    t("tool-paint").click()
    for _ in range(4):
        p.keyboard.press("Control+Equal")                       # 3 -> 9 cells across
    assert t("paint-classes").inner_text().strip().endswith(cls)
    a, b = s.screen(*_cell_lonlat(tif, r0 + 4, c0 + 4)), s.screen(*_cell_lonlat(tif, r0 + 20, c0 + 20))
    p.mouse.move(*a); p.mouse.down(); p.mouse.move(*b, steps=8); p.mouse.up()
    time.sleep(0.3)
    painted = int(t("paint-count").inner_text().split()[0].replace(",", ""))
    p.keyboard.press("Enter")
    p.wait_for_function("document.querySelector('[data-testid=cell-id]')?.textContent === 'new polygon'")
    for k in ("a", "z", "3", "Enter"):
        p.keyboard.press(k)
    p.wait_for_function("document.querySelector('[data-testid=saved-count]').textContent.startsWith('1 ')")
    rec = next(iter(s.labels().values()))
    inv = ~tr
    kept = 0
    for grp in rec["cell_mask"].split(";"):
        row, cols = grp.split(":")
        for part in cols.split(","):
            lo, _, hi = part.partition("-")
            for c in range(int(lo), int(hi or lo) + 1):
                col_f, row_f = inv * (c * 10 + 5, int(row) * 10 + 5)
                assert arr[int(row_f), int(col_f)] == code, "a stored cell is not of the picked class"
                kept += 1
    assert 0 < kept < painted                                    # the stroke crossed other classes, and they were left out


def test_theme_toggle_is_remembered(s):
    p = s.page
    assert p.evaluate("document.documentElement.dataset.theme || 'light'") == "light"
    p.locator("[data-testid=theme-toggle]").click()
    assert p.evaluate("document.documentElement.dataset.theme") == "dark"
    assert p.evaluate("localStorage.getItem('recover-labels:theme')") == "dark"
    p.reload()
    p.wait_for_function("window.__labellerImagery != null")
    assert p.evaluate("document.documentElement.dataset.theme") == "dark"
    p.locator("[data-testid=theme-toggle]").click()
    assert p.evaluate("document.documentElement.dataset.theme || 'light'") == "light"


def _ee_ready_or_skip(s):
    """Skip ONLY when the page itself says the broker could not be reached (a failed step in #ee-note, a broker
    fault in the console, or a network error); a timeout with no such sign is a failure, not a skip."""
    p = s.page
    p.locator("#c-ee .hdr").click()
    try:
        p.wait_for_function("window.__labellerImagery.debug().ee.ready === true", timeout=60000)
    except sync_api.TimeoutError:
        note = re.sub(r"\s+", " ", p.locator("#ee-note").inner_text())
        if re.search(r"✗|deployment problem|did not connect|Failed to fetch|NetworkError|HTTP \d{3}|could not load", note + " " + " ".join(s.warnings)):
            pytest.skip(f"Earth Engine broker unreachable (the page says so): {note[:300]}")
        raise


def test_earth_engine_broker_mints_dw24_and_a_tile_loads(s):
    p = s.page
    _ee_ready_or_skip(s)
    s.pick_patch("cov_p0026")
    with p.expect_response(lambda r: "earthengine.googleapis.com" in r.url and "/tiles/" in r.url, timeout=120000) as resp:
        p.locator("[data-ee=dw24]").click()
        p.wait_for_function("window.__labellerImagery.debug().ee.layer === 'ee-active'", timeout=120000)
    assert resp.value.status == 200, resp.value.url
    assert resp.value.headers.get("content-type", "").startswith("image/")
    s.shot("s2_09_ee_dw24.png")
    # the overlay covers the WHOLE loaded patch (it used to be 7 km round the last click, wherever that was) ...
    with rasterio.open(_mapspec("cov_p0026")) as r:
        H, W = r.height, r.width
    side_km = max(W, H) * 10 / 1000
    m = s.debug()["ee"]["minted"]
    assert m["id"].startswith("area:") and m["km"] >= side_km, (m, side_km)
    corners = [_cell_lonlat(_mapspec("cov_p0026"), rr, cc) for rr, cc in [(0, 0), (0, W - 1), (H - 1, 0), (H - 1, W - 1)]]
    for lon, lat in corners:
        assert abs(lat - m["lat"]) * 110.574 < m["km"] / 2 and abs(lon - m["lon"]) * 111.32 * math.cos(math.radians(m["lat"])) < m["km"] / 2, (lon, lat, m)
    # ... and follows the view off it: 40 km away the box is the view's, and back on the patch it is the patch's again
    p.evaluate("([lon, lat]) => window.__labellerMap.jumpTo({ center: [lon + 0.45, lat] })", [m["lon"], m["lat"]])
    p.wait_for_function("window.__labellerImagery.debug().ee.minted?.id.startsWith('view:')", timeout=60000)
    p.evaluate("([lon, lat]) => window.__labellerMap.jumpTo({ center: [lon, lat] })", [m["lon"], m["lat"]])
    p.wait_for_function("window.__labellerImagery.debug().ee.minted?.id.startsWith('area:')", timeout=60000)
    assert p.locator("#ee-legend-box").is_visible() and "Dynamic World 2024" in p.locator("#ee-legend-title").inner_text()
    assert p.locator("#ee-layer-note").inner_text().strip() == "", p.locator("#ee-layer-note").inner_text()
    d = s.debug()
    assert d["mapSource"] == "ee" and not d["wbOn"]
    # V on an Earth Engine layer with a year pair switches to its 2018 member
    with p.expect_response(lambda r: "earthengine.googleapis.com" in r.url and "/tiles/" in r.url, timeout=120000):
        p.keyboard.press("v")
        p.wait_for_function("window.__labellerImagery.debug().ee.key === 'dw18'", timeout=30000)
    pill = p.locator("[data-testid=img-year-label]")
    assert pill.inner_text().startswith("2018 · Dynamic World 2018"), pill.inner_text()
    # mutual exclusivity: a basemap pick drops the EE layer
    p.locator("#base-select").select_option("esri")
    p.wait_for_function("window.__labellerImagery.debug().ee.key === null")
    assert not p.locator("#ee-legend-box").is_visible()


def test_polygon_drawing_keys_and_no_accidental_drawing(s):
    p = s.page
    s.pick_patch("cov_p0026")
    p.keyboard.press("p")
    assert "Drawing a polygon: 0 vertices" in p.locator("[data-testid=draw-status]").inner_text()
    # a drag pans the map, it does not draw
    before = p.evaluate("window.__labellerMap.getCenter().lng")
    p.mouse.move(520, 700); p.mouse.down(); p.mouse.move(600, 720, steps=6); p.mouse.up()
    assert "0 vertices" in p.locator("[data-testid=draw-status]").inner_text()
    assert p.evaluate("window.__labellerMap.getCenter().lng") != before, "the drag should have panned the map"
    for xy in [(480, 200), (740, 200), (740, 300)]:
        p.mouse.click(*xy)
    assert "3 vertices" in p.locator("[data-testid=draw-status]").inner_text()
    p.keyboard.press("Backspace")
    assert "2 vertices" in p.locator("[data-testid=draw-status]").inner_text()      # Backspace drops one while drawing
    p.keyboard.press("Enter")                                                       # too few: says so, keeps drawing
    assert "at least 3" in p.locator("[data-testid=toast]").inner_text()
    p.keyboard.press("Escape")
    assert p.locator("[data-testid=draw-status]").count() == 0 and "cancelled" in p.locator("[data-testid=toast]").inner_text()
    assert s.count() == 0
    # double-click closes
    p.keyboard.press("p")
    for xy in [(480, 200), (740, 200), (740, 300)]:
        p.mouse.click(*xy)
    p.mouse.dblclick(480, 300)
    p.wait_for_function("document.querySelector('[data-testid=cell-id]')?.textContent === 'new polygon'")
    txt = p.locator(".cellbox").inner_text()
    assert "Polygon, EPSG:32612" in txt and "10 m cells" in txt
    # a second P press with nothing drawn does nothing harmful; Esc blurs
    s.shot("s2_10_polygon_closed_by_dblclick.png")


def test_polygon_label_persists_exports_and_deletes(s, tmp_path):
    p = s.page
    tif = _mapspec("cov_p0026")
    names = {c: n for c, (n, _) in _qml(tif).items()}
    with rasterio.open(tif) as r:
        arr = r.read(1)
    s.pick_patch("cov_p0026")
    h, w = arr.shape
    # draw a quadrilateral in the middle of the patch, by clicking
    cx = _cell_lonlat(tif, h // 2, w // 2)
    p.evaluate("([lon, lat]) => window.__labellerMap.jumpTo({ center: [lon, lat], zoom: 14.5 })", list(cx))
    s.wait_idle(2000)
    clicks = [(520, 300), (730, 310), (740, 560), (510, 580)]      # all left of the controls card (x < 784)
    vertices = [s.lnglat(x, y) for x, y in clicks]
    p.keyboard.press("p")
    for x, y in clicks:
        p.mouse.click(x, y)
    p.keyboard.press("Enter")
    assert p.locator("[data-testid=cell-id]").inner_text() == "new polygon"
    s.shot("s2_11_polygon_selected.png")
    assert f"Model (cov_p0026, {FX.block_a()})" in p.locator("[data-testid=model-read]").inner_text()
    # label it with the app's own keys: 2018 = Nature (A), 2024 = Cropland (X), confidence 2, Enter saves
    for k in ("a", "x", "2", "Enter"):
        p.keyboard.press(k)
    p.wait_for_function("document.querySelector('[data-testid=toast]')?.textContent.includes('Saved')")
    assert "Nature -> Cropland" in p.locator("[data-testid=toast]").inner_text()
    assert s.count() == 1
    pid = p.locator("[data-testid=cell-id]").inner_text()
    assert pid.startswith("poly_")
    rec = next(iter(s.labels().values()))
    assert rec["point_id"] == pid and rec["transition"] == "Nature -> Cropland" and rec["is_change"] == 1 and rec["confidence"] == 2
    ring = [[float(v) for v in pt.split()] for pt in re.search(r"\(\((.*)\)\)", rec["geometry"]).group(1).split(", ")]
    assert len(ring) == 5 and ring[0] == ring[-1]
    for got, want in zip(ring[:4], vertices):
        assert abs(got[0] - want[0]) < 2e-7 and abs(got[1] - want[1]) < 2e-7, (got, want)    # where it was clicked
    # a saved polygon is drawn: yellow outline while selected, coloured fill once it is not
    p.keyboard.press("Escape")
    s.shot("s2_12_polygon_saved.png")
    # persists across a reload
    p.reload()
    s.ready()
    assert s.count() == 1
    s.pick_patch("cov_p0026")
    p.evaluate("([lon, lat]) => window.__labellerMap.jumpTo({ center: [lon, lat], zoom: 14.5 })", list(cx))
    s.wait_idle(2000)
    mx, my = 600, 350
    p.mouse.click(mx, my)                                              # inside the polygon: selects the POLYGON
    assert p.locator("[data-testid=cell-id]").inner_text() == pid
    assert "Nature -> Cropland" in p.locator("[data-testid=transition]").inner_text()
    assert p.locator("[data-testid=conf-2]").get_attribute("aria-pressed") == "true"
    s.shot("s2_13_polygon_reselected_after_reload.png")
    # Alt+click reaches the cell under it
    p.keyboard.down("Alt")
    p.mouse.click(mx, my)
    p.keyboard.up("Alt")
    assert p.locator("[data-testid=cell-id]").inner_text() != pid and re.match(r"^\d+_\d+_\d+$", p.locator("[data-testid=cell-id]").inner_text())
    # a cell label too, then walk with the arrows (polygons are in the walk)
    for k in ("a", "z", "3", "Enter"):
        p.keyboard.press(k)
    p.wait_for_function("document.querySelector('[data-testid=saved-count]').textContent.startsWith('2 ')")
    p.keyboard.press("Shift+ArrowLeft")
    assert p.locator("[data-testid=cell-id]").inner_text() == pid
    p.keyboard.press("Shift+ArrowRight")
    assert re.match(r"^\d+_\d+_\d+$", p.locator("[data-testid=cell-id]").inner_text())
    p.keyboard.press("Shift+ArrowLeft")
    assert p.locator("[data-testid=cell-id]").inner_text() == pid
    # ---- exports ----
    def download(testid, name):
        # the export buttons sit in the folded "Export, import and label colours" section: open it, as a user does
        p.evaluate("document.querySelector('[data-testid=files]').open = true")
        with p.expect_download() as dl:
            p.locator(f"[data-testid={testid}]").click()
        path = tmp_path / name
        dl.value.save_as(str(path))
        return path
    labels_csv = download("export", "labels.csv")
    rows = list(csv.DictReader(io.StringIO(labels_csv.read_text())))
    assert len(rows) == 2 and list(rows[0].keys())[-1] == "geometry"
    prow = next(r for r in rows if r["point_id"] == pid)
    assert prow["geometry"].startswith("POLYGON((") and prow["geometry"] == rec["geometry"]
    crow = next(r for r in rows if r["point_id"] != pid)
    assert crow["geometry"] == "" and crow["transition"] == "Nature -> Nature"
    geo = json.loads(download("export-geojson", "polygons.geojson").read_text())
    assert len(geo["features"]) == 1 and geo["features"][0]["properties"]["point_id"] == pid
    gring = geo["features"][0]["geometry"]["coordinates"][0]
    from shapely.geometry import shape
    assert shape(geo["features"][0]["geometry"]).exterior.is_ccw
    key = lambda pts: sorted((round(x, 6), round(y, 6)) for x, y in pts)
    assert key(gring[:-1]) == key(ring[:-1]), (gring, ring)               # the same vertices as were clicked
    cells_path = download("export-cells", "cells.csv")
    import pandas as pd
    df = pd.read_csv(cells_path, dtype={"mark_id": str, "tile_id": str, "mark_error_type_override": str})
    pc = df[df.mark_id == pid]
    assert len(pc) == geo["features"][0]["properties"]["n_cells"] > 1000
    assert (df.mark_id == crow["point_id"]).sum() == 1
    # the model's nine-class read at each exported cell == rasterio
    rc = pc[["row", "col"]].to_numpy().astype(int)
    assert [names[int(c)] for c in arr[rc[:, 0], rc[:, 1]]] == pc["model9_name"].tolist()
    assert set(pc["label"]) == {"Nature -> Cropland"} and set(pc["tool"]) == {"polygon"}
    from build_hard_negatives import sample_cells
    got = sample_cells(cells_path, 20.0, 0)
    assert 0 < len(got) <= len(df)
    # ---- import restores polygons ----
    p.evaluate("localStorage.clear()")
    p.reload()
    s.ready()
    assert s.count() == 0
    p.locator("[data-testid=import-file]").set_input_files(str(labels_csv))
    p.wait_for_function("document.querySelector('[data-testid=saved-count]').textContent.startsWith('2 ')")
    back = s.labels()
    assert back[pid]["geometry"] == rec["geometry"] and back[pid]["transition"] == "Nature -> Cropland"
    # ---- delete: Delete asks first; a refusal keeps the label ----
    s.pick_patch("cov_p0026")
    p.evaluate("([lon, lat]) => window.__labellerMap.jumpTo({ center: [lon, lat], zoom: 14.5 })", list(cx))
    s.wait_idle(2000)
    p.mouse.click(600, 350)
    assert p.locator("[data-testid=cell-id]").inner_text() == pid
    s.accept = False                                     # refuse the confirm: the label must survive
    n_dialogs = len(s.dialogs)
    p.keyboard.press("Delete")
    p.wait_for_function("true")
    time.sleep(1.0)
    assert len(s.dialogs) == n_dialogs + 1 and s.count() == 2 and pid in s.labels()
    s.accept = True
    p.keyboard.press("Delete")
    p.wait_for_function("document.querySelector('[data-testid=saved-count]').textContent.startsWith('1 ')")
    assert any("Delete the saved label" in m for m in s.dialogs), s.dialogs
    assert pid not in s.labels()
    s.shot("s2_14_after_delete.png")


def test_the_new_keys_are_not_bound_in_the_deployed_app():
    """V, B, P (and Delete) are free in app/js/app.js: the labeller's bindings do not shadow anything there."""
    text = (ROOT / "app" / "js" / "app.js").read_text()
    i = text.index("    if (e.ctrlKey || e.metaKey || e.altKey) return;\n    // Enter and Space belong to whatever")
    handler = text[i:text.index("window.addEventListener('keyup'", i)]      # the app-wide hotkeys, not the lightbox's
    assert not re.search(r"k === '[vbp]'|key === '[vbp]'|key === 'Delete'", handler)
    keys = set(re.findall(r"k: '([A-Z])'", text)) | set(re.findall(r"k2: '([A-Z])'", text))
    assert not keys & {"V", "B", "P"}, keys


def test_B_single_view_survives_a_point_change(s):
    """After B, selecting another cell re-snaps the single view to 2024 (not the swipe pair), the pill still says
    2024, and no 2018 gap warning appears for a 2024 picture."""
    p = s.page
    s.pick_patch("cov_p0026")
    p.locator("#wb-on").check(force=True)
    p.wait_for_function("window.__labellerImagery.debug().wbCmpOn === true", timeout=90000)
    p.keyboard.press("b")
    p.wait_for_function("window.__labellerImagery.debug().wbYear === 2024 && window.__labellerImagery.debug().wbCmpOn === false", timeout=30000)
    pill = p.locator("[data-testid=img-year-label]")
    assert pill.inner_text().startswith("2024 · Wayback")
    first = s.debug()["release"]
    for xy in [(500, 300), (560, 620)]:                       # two other cells, left of the controls card
        p.mouse.click(*xy)
        time.sleep(1.5)
        d = s.debug()
        assert d["wbYear"] == 2024 and d["wbCmpOn"] is False, d      # still a 2024 single view, swipe not reopened
        assert pill.inner_text().startswith("2024 · Wayback"), pill.inner_text()
        assert not p.locator("#wb-swipe").is_visible()
    # wait for the capture-date lookups to settle (Esri is slow on old releases), then check what they said
    p.wait_for_function("(document.querySelector('#wb-meta')?.textContent || '').includes('captured')", timeout=150000)
    time.sleep(2)
    d = s.debug()
    assert d["wbYear"] == 2024 and d["wbCmpOn"] is False
    meta = p.locator("#wb-meta").inner_text() + " " + pill.inner_text() + " " + p.locator("#img-year").inner_text()
    assert "from 2018" not in meta and "2018 is" not in meta, meta        # no false gap against 2018
    assert abs((np.datetime64(d["release"]) - np.datetime64("2024-07-01")).astype(int)) < abs((np.datetime64(d["release"]) - np.datetime64("2018-07-01")).astype(int)), d
    assert first and d["release"] >= "2020"


def test_a_forced_earth_engine_tile_failure_is_reported(s):
    p = s.page
    s.extra_hosts = ("earthengine.googleapis.com",)           # the 400 we inject is a failed load on that host
    s.allow_text = ("AJAXError: Bad Request (400): https://earthengine.googleapis.com/",)   # maplibre logs each injected tile failure
    _ee_ready_or_skip(s)
    s.pick_patch("cov_p0026")
    body = json.dumps({"error": {"code": 400, "message": "Image.select: Band pattern 'zzz' did not match any bands."}})
    def fail_tiles(route):
        route.fulfill(status=400, content_type="application/json", body=body,
                      headers={"access-control-allow-origin": "*"})
    p.route(re.compile(r"https://earthengine\.googleapis\.com/.*/tiles/.*"), fail_tiles)
    p.locator("[data-ee=dw24]").click()
    p.wait_for_function("window.__labellerImagery.debug().ee.layer === 'ee-active'", timeout=120000)
    p.wait_for_function("(document.querySelector('#ee-layer-note')?.textContent || '').includes('refused the tiles')", timeout=60000)
    note = p.locator("#ee-layer-note").inner_text()
    assert "Dynamic World 2024" in note and "HTTP 400" in note
    assert "do NOT read the empty map" in note or "did not match" in note
    p.wait_for_function("(document.querySelector('#ee-layer-note')?.textContent || '').includes('did not match')", timeout=30000)   # eeTileReason's own sentence
    s.shot("s2_15_ee_tile_failure_note.png")


def test_point_tool_labels_cells_inside_a_polygon_and_stays_on(s):
    """The point-sample tool (toolbar / O): every click is the 10 m cell under it, even inside a saved polygon
    (no Alt), it is still on after a save, saved points are dots when zoomed out, and Points GeoJSON exports them."""
    p = s.page
    p.evaluate("window.__labellerMap.jumpTo({ center: [10.75, 59.91], zoom: 14.5 })")   # needs no patch map
    s.wait_idle(1500)
    # a saved polygon around (600, 350)
    p.keyboard.press("p")
    for x, y in [(520, 300), (730, 310), (740, 560), (510, 580)]:
        p.mouse.click(x, y)
    p.keyboard.press("Enter")
    for k in ("a", "x", "2", "Enter"):
        p.keyboard.press(k)
    p.wait_for_function("document.querySelector('[data-testid=saved-count]').textContent.startsWith('1 ')")
    p.keyboard.press("o")
    assert p.locator("[data-testid=tool-point]").get_attribute("aria-pressed") == "true"
    for i, (x, y) in enumerate([(600, 350), (650, 420)]):              # both inside the polygon
        p.mouse.click(x, y)
        assert re.match(r"^\d+_\d+_\d+$", p.locator("[data-testid=cell-id]").inner_text()), "the point tool selects the CELL"
        for k in ("d", "c", "3", "Enter"):
            p.keyboard.press(k)
        p.wait_for_function(f"document.querySelector('[data-testid=saved-count]').textContent.startsWith('{i + 2} ')")
        assert p.locator("[data-testid=tool-point]").get_attribute("aria-pressed") == "true", "the tool stays on after a save"
    p.evaluate("window.__labellerMap.jumpTo({ zoom: 12 })")
    p.wait_for_function("window.__labellerDeck.find(l => l.id === 'saved-points')?.visible === true")
    with p.expect_download() as dl:
        p.evaluate("document.querySelector('[data-testid=files]').open = true")   # the export buttons sit in a closed menu
        p.locator("[data-testid=export-points]").click()
    gj = json.loads(Path(dl.value.path()).read_text())
    assert [f["geometry"]["type"] for f in gj["features"]] == ["Point", "Point"]
    assert all(f["properties"]["transition"] == "Artificial -> Artificial" for f in gj["features"])
    p.keyboard.press("Escape")
    assert p.locator("[data-testid=tool-hand]").get_attribute("aria-pressed") == "true"


def test_V_B_and_Space_survive_a_mouse_focused_select_and_button(s):
    """A <select> opened with the mouse and closed without a change kept the focus and swallowed V / B / Space; a
    mouse-clicked year button kept it too (Firefox then clicks it on Space's keyup)."""
    p = s.page
    p.locator("#base-select").select_option("s2c2024")
    p.evaluate("document.querySelector('#base-select').focus()")     # as after a click that changed nothing
    p.keyboard.press("v")
    p.wait_for_function("document.querySelector('#base-select').value === 's2c2018'", timeout=5000)
    p.evaluate("document.querySelector('#base-select').focus()")
    p.keyboard.press(" ")
    p.wait_for_function("window.__labellerImagery.debug().hidden === true", timeout=5000)
    p.keyboard.press(" ")
    p.wait_for_function("window.__labellerImagery.debug().hidden === false", timeout=5000)
    p.locator("#btn-year-b").click()
    p.wait_for_function("document.querySelector('#base-select').value === 's2c2024'")
    p.keyboard.press(" ")
    p.wait_for_function("window.__labellerImagery.debug().hidden === true", timeout=5000)
    assert p.evaluate("document.activeElement.id") != "btn-year-b", "Space lets go of a mouse-focused button"
    p.keyboard.press("v")
    p.wait_for_function("document.querySelector('#base-select').value === 's2c2018'", timeout=5000)
    p.keyboard.press(" ")
    p.wait_for_function("window.__labellerImagery.debug().hidden === false", timeout=5000)
    assert p.evaluate("document.querySelector('#base-select').value") == "s2c2018"


# ---- the published site's folder chooser (no /maps server) on Chrome on Linux -------------------------------------
# The File System Access dialog cannot be driven by a test, so showDirectoryPicker is stubbed to hand back a folder of
# the origin-private file system holding the fixture runs under the share's real Linux path
# (data/P-Prosjekter2/155069_habloss/.../data/inference). navigator.platform reads as Linux. Every getFile() waits a
# little, so files read one after another and files read side by side can be told apart.
FOLDER_INIT = """(() => {
  Object.defineProperty(Navigator.prototype, 'platform', { get: () => 'Linux x86_64' });
  let live = 0; window.__getFile = { n: 0, max: 0, names: [] }; window.__pickerCalls = 0;
  const g = FileSystemFileHandle.prototype.getFile;
  FileSystemFileHandle.prototype.getFile = async function () {
    live++; window.__getFile.n++; window.__getFile.names.push(this.name); window.__getFile.max = Math.max(window.__getFile.max, live);
    await new Promise((r) => setTimeout(r, 15));
    try { return await g.call(this); } finally { live--; }
  };
  // asleep: the remembered folder must be allowed again (as after a browser restart), until requestPermission
  let granted = !sessionStorage.getItem('asleep');
  FileSystemHandle.prototype.queryPermission = async function () { return granted ? 'granted' : 'prompt'; };
  FileSystemHandle.prototype.requestPermission = async function () { window.__asked = true; granted = true; return 'granted'; };
  // which files' CONTENTS are read from the "share" (a cache hit is a Response, not a File)
  window.__reads = [];
  for (const m of ['arrayBuffer', 'text']) {
    const o = Blob.prototype[m];
    Blob.prototype[m] = function () { if (this instanceof File) window.__reads.push(this.name); return o.call(this); };
  }
  window.showDirectoryPicker = async () => {
    window.__pickerCalls++;
    return (await navigator.storage.getDirectory()).getDirectoryHandle(window.__pickName || 'data');
  };
})()"""


def test_chrome_on_linux_connects_the_mount_reads_lazily_prefetches_caches_and_allows_again(browser, server):
    runs = sorted(d.name for d in FX.inference_dir().iterdir() if d.is_dir())
    files = {r: sorted(f.name for f in (FX.inference_dir() / r).iterdir()) for r in runs}
    ctx = browser.new_context(viewport={"width": 1500, "height": 900})
    ctx.grant_permissions(["clipboard-read", "clipboard-write"], origin=server.rstrip("/"))
    errors: list[str] = []
    try:
        # no data server: the published site's chooser
        ctx.route("**/maps/index.json", lambda r: r.fulfill(status=404, body="not here"))
        ctx.route("**/__fx/**", lambda r: r.fulfill(path=str(FX.inference_dir() / "/".join(urlparse(r.request.url).path.split("/")[-2:]))))
        ctx.add_init_script(FOLDER_INIT)
        p = ctx.new_page()
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.goto(server)
        p.wait_for_selector("[data-testid=drive-connect]", timeout=60000)
        t = lambda tid: p.locator(f"[data-testid={tid}]")
        # the share under /data, as on the project's Linux machines
        p.evaluate("""async (files) => {
          let d = await navigator.storage.getDirectory();
          for (const n of ['data', 'P-Prosjekter2', '155069_habloss', 'Geethen', 'recoverHabloss', 'data', 'inference']) d = await d.getDirectoryHandle(n, { create: true });
          for (const [run, names] of Object.entries(files)) {
            const dir = await d.getDirectoryHandle(run, { create: true });
            for (const n of names) {
              const w = await (await dir.getFileHandle(n, { create: true })).createWritable();
              await w.write(await (await fetch('/__fx/' + run + '/' + n)).blob()); await w.close();
            }
          }
        }""", files)
        linux = "/data/P-Prosjekter2/155069_habloss/Geethen/recoverHabloss/data/inference"
        # Linux words and paths, nothing of P:\ or backslashes
        assert t("drive-connect").inner_text() == "Connect the project drive…"
        quick = p.locator("[data-testid=quick-folders] button").first
        assert quick.get_attribute("title").startswith(linux + "/")
        t("folder-help").locator("summary").click()
        help_text = t("folder-help").inner_text()
        assert linux in help_text and "P:\\" not in help_text and "data\\inference" not in help_text
        # a folder off the path is refused, and says so in Linux terms
        p.evaluate("navigator.storage.getDirectory().then(d => d.getDirectoryHandle('elsewhere', { create: true })); window.__pickName = 'elsewhere'")
        t("drive-connect").click()
        p.wait_for_selector("[data-testid=folder-note]:has-text('is not on the way to')", timeout=30000)
        assert linux in t("folder-note").inner_text()
        # pick /data itself (the mount's parent): the rest of the way is walked by name; the path went to the clipboard
        p.evaluate("window.__pickName = 'data'")
        t("drive-connect").click()
        p.wait_for_selector("text=Project drive connected (2 map folders)", timeout=30000)
        assert p.evaluate("navigator.clipboard.readText()") == linux
        assert p.evaluate("window.__pickerCalls") == 2
        # a quick select opens its folder as a listing: only the sidecars are fetched (side by side), and the first patch
        p.evaluate("window.__getFile = { n: 0, max: 0, names: [] }; window.__reads = []")
        p.locator(f"[data-testid=quick-folders] button[data-folder='{runs[1]}']").click()
        p.wait_for_function("document.querySelectorAll('[data-testid=patch-select] option').length > 1", timeout=30000)
        p.wait_for_selector("[data-testid=patch-status]:has-text('EPSG')", timeout=30000)
        sidecars = [n for n in files[runs[1]] if n.endswith("_nature4.json")]
        class_maps = [n for n in files[runs[1]] if n.endswith("_nine.tif")]
        assert len(sidecars) >= 3 and len(class_maps) >= 3
        # the sidecars are read in the background: the list and the first patch did not wait for them
        p.wait_for_function(f"{json.dumps(sidecars)}.every((n) => window.__reads.includes(n))", timeout=30000)
        gf = p.evaluate("window.__getFile")
        assert sorted(n for n in gf["names"] if n.endswith(".json")) == sorted(sidecars), gf
        assert gf["max"] >= 3, gf
        # ...and with no probability view on, no posterior is fetched at all
        assert not [n for n in gf["names"] if n.endswith("_probs.tif")], gf
        # the other patches' class maps are read in the background, none of them picked
        p.wait_for_function(f"{json.dumps(class_maps)}.every((n) => window.__reads.includes(n))", timeout=30000)
        assert p.evaluate("window.__reads.filter((n) => n.endsWith('_nine.tif')).length") == len(class_maps)
        # stepping to the next patch reads nothing more from the share
        before = p.evaluate("window.__reads.length")
        p.locator("[data-testid=patch-select]").select_option(index=2)
        p.wait_for_function("document.querySelector('[data-testid=patch-status]').textContent.includes('EPSG') && "
                            "document.querySelector('[data-testid=patch-select]').selectedIndex === 2", timeout=30000)
        assert p.evaluate("window.__reads.length") == before
        # the next visit after a browser restart: the folder is remembered, one click allows it again, no dialog
        p.evaluate("sessionStorage.setItem('asleep', '1')")
        p.reload()
        p.wait_for_selector("[data-testid=drive-connect]", timeout=60000)
        p.wait_for_function("document.querySelector('[data-testid=drive-connect]').textContent === 'Allow again'", timeout=10000)
        assert "remembered" in t("drive-status").inner_text()
        t("drive-connect").click()
        p.wait_for_selector("text=Project drive connected (2 map folders)", timeout=30000)
        assert p.evaluate("window.__asked") is True and p.evaluate("window.__pickerCalls") == 0
        # the same folder again: its index comes from the cache (no sidecar read) and its maps from this browser, not the share
        p.evaluate("window.__getFile = { n: 0, max: 0, names: [] }; window.__reads = []")
        p.locator(f"[data-testid=quick-folders] button[data-folder='{runs[1]}']").click()
        p.wait_for_selector("[data-testid=patch-status]:has-text('EPSG')", timeout=30000)
        p.wait_for_timeout(500)
        reads = p.evaluate("window.__reads")
        assert not [n for n in reads if n.endswith(".json") or n.endswith(".tif") or n.endswith(".qml")], reads
        # "Remove the cached maps" empties it: the next open reads the sidecars from the share again
        p.locator("[data-testid=open-more] > summary").click()
        t("folder-help").locator("summary").click()
        t("clear-file-cache").click()
        p.wait_for_selector("[data-testid=folder-note]:has-text('Cached maps removed')", timeout=10000)
        p.reload()
        p.wait_for_selector("[data-testid=drive-connect]", timeout=60000)
        p.evaluate("window.__reads = []")
        p.locator(f"[data-testid=quick-folders] button[data-folder='{runs[1]}']").click()
        p.wait_for_selector("[data-testid=patch-status]:has-text('EPSG')", timeout=30000)
        p.wait_for_function(f"{json.dumps(sidecars)}.every((n) => window.__reads.includes(n))", timeout=30000)
        assert sorted(n for n in p.evaluate("window.__reads") if n.endswith(".json")) == sorted(sidecars)
        assert not errors, errors
    finally:
        ctx.close()


def test_each_opened_set_replaces_the_strip_and_decodes_off_the_main_thread(browser, server):
    """Two run folders opened one after the other are two sets: the strip, the Patch list and the counts show the set
    opened last, a Set list switches back (no reopening), and the maps are decoded in the decode worker."""
    run = FX.runs()[0]
    src = sorted(f.name for f in (FX.inference_dir() / run).iterdir())
    pats = sorted({n.split("_nature4")[0] for n in src})
    assert len(pats) >= 4
    sets = {"nature4_test_setA": pats[:2], "nature4_test_setB": pats[2:4]}
    files = {s: [n for n in src if n.split("_nature4")[0] in ps] for s, ps in sets.items()}
    ctx = browser.new_context(viewport={"width": 1500, "height": 900})
    errors: list[str] = []
    try:
        ctx.route("**/maps/index.json", lambda r: r.fulfill(status=404, body="not here"))
        ctx.route("**/__fx/**", lambda r: r.fulfill(path=str(FX.inference_dir() / run / urlparse(r.request.url).path.split("/")[-1])))
        ctx.add_init_script(FOLDER_INIT)
        ctx.add_init_script("""(() => { const W = window.Worker; window.__workers = [];
          window.__workerReplies = 0;
          window.Worker = function (url, o) { window.__workers.push(String(url)); const w = new W(url, o);
            w.addEventListener('message', () => window.__workerReplies++); return w; }; })()""")
        p = ctx.new_page()
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.goto(server)
        p.wait_for_selector("[data-testid=drive-connect]", timeout=60000)
        t = lambda tid: p.locator(f"[data-testid={tid}]")
        p.evaluate("""async (files) => {
          let d = await navigator.storage.getDirectory();
          for (const n of ['data', 'P-Prosjekter2', '155069_habloss', 'Geethen', 'recoverHabloss', 'data', 'inference']) d = await d.getDirectoryHandle(n, { create: true });
          for (const [run, names] of Object.entries(files)) {
            const dir = await d.getDirectoryHandle(run, { create: true });
            for (const n of names) {
              const w = await (await dir.getFileHandle(n, { create: true })).createWritable();
              await w.write(await (await fetch('/__fx/' + n)).blob()); await w.close();
            }
          }
        }""", files)
        p.evaluate("window.__pickName = 'data'")
        t("drive-connect").click()
        p.wait_for_selector("text=Project drive connected (2 map folders)", timeout=30000)

        def open_set(name: str) -> None:
            more = p.locator("[data-testid=open-more] > summary")
            if more.count() and not p.evaluate("document.querySelector('[data-testid=open-more]').open"):
                more.click()
            t("other-folder").select_option(name)
            t("other-open").click()

        def shows(patches: list[str]) -> None:
            p.wait_for_function(f"document.querySelector('[data-testid=patch-status]')?.textContent.startsWith({json.dumps(patches[0] + ' ')})",
                                timeout=30000)
            assert t("counts").inner_text().startswith(f"{len(patches)} patches"), t("counts").inner_text()
            opts = [o for o in t("patch-select").locator("option").all_inner_texts() if o != "none"]
            assert opts == patches, opts

        open_set("nature4_test_setA")
        shows(sets["nature4_test_setA"])
        assert t("set-select").count() == 0                    # one set: no Set list
        # the second set replaces the strip (not 4 patches), and its first patch is opened
        open_set("nature4_test_setB")
        shows(sets["nature4_test_setB"])
        assert t("set-select").locator("option").count() == 2
        # back to the first set from the list, without reopening its folder
        p.evaluate("window.__getFile.names = []")
        t("set-select").select_option(index=0)
        shows(sets["nature4_test_setA"])
        assert p.evaluate("window.__getFile.names.filter((n) => n.endsWith('.json'))") == []
        # the GeoTIFFs were decoded in the worker
        assert any("decode.worker" in u for u in p.evaluate("window.__workers")), p.evaluate("window.__workers")
        assert p.evaluate("window.__workerReplies") >= 3        # it answered (no silent fall-back to the main thread)
        assert not errors, errors
    finally:
        ctx.close()


def test_every_labelling_tool_saves_to_the_sheet(browser, server):
    """Each way of making a label -- a cell with flags and notes, "cannot interpret", a point sample, a polygon, a box,
    a paint stroke, a paint stroke limited to a map class -- plus an edit, a delete and a checked mark, against the real
    Code.gs (tests/gas_fake.mjs): every row in the sheet equals the label the browser stored, field by field."""
    port = _free_port()
    fake = subprocess.Popen([NODE, str(ROOT / "tests" / "gas_fake.mjs"), "serve", str(port), "tok"], stdout=subprocess.PIPE, text=True)
    try:
        assert fake.stdout.readline().startswith("ready")
        sheet = f"http://127.0.0.1:{port}/exec"
        cfg = f"window.LABELLER_CONFIG = {{ sheetUrl: '{sheet}', submitToken: 'tok' }};"
        s = Session(browser, server, before=lambda ctx: ctx.route(
            "**/labeller-config.js", lambda r: r.fulfill(content_type="text/javascript", body=cfg)))
        # once the map is up, no more internet: basemap and imagery tiles are not what is tested, and how fast the
        # network answered made this test take 40 s one run and 450 s the next (tiles decoded in software rendering)
        s.ctx.route(re.compile(r"^https?://(?!127\.0\.0\.1|localhost)"), lambda r: r.abort())
        p = s.page
        t = lambda tid: p.locator(f"[data-testid={tid}]")                                       # noqa: E731
        keys = lambda *ks: [p.keyboard.press(k) for k in ks]                                     # noqa: E731
        n = [0]

        def saved():
            n[0] += 1
            p.wait_for_function(f"document.querySelector('[data-testid=saved-count]').textContent.startsWith('{n[0]} ')", timeout=15000)

        p.locator("#ov-embed").uncheck(force=True)
        t("expert").fill("Ann"); t("expert").press("Enter")
        tif = _mapspec("cov_p0070")
        s.pick_patch("cov_p0070")
        with rasterio.open(tif) as r:
            arr, nd = r.read(1), r.nodata
        h, w = arr.shape
        p.evaluate("([lon, lat]) => window.__labellerMap.jumpTo({ center: [lon, lat], zoom: 15 })", list(_cell_lonlat(tif, h // 2, w // 2)))
        s.wait_idle(800)
        # 1. a cell: classes, confidence, a flag, a note (and later edited)
        p.mouse.click(450, 120)                                # the panels cover x < 400 and x > 784
        cell1 = t("cell-id").inner_text()
        keys("a", "x", "2", "t")
        t("notes").fill("first, with a comma and \"quotes\" -5")
        keys("Control+Enter"); saved()
        # 2. cannot interpret, with a reason
        p.mouse.click(760, 120)
        keys("k"); t("reason-cloud").click(); t("save").click(); saved()
        # 3. a point sample
        keys("o"); p.mouse.click(460, 830); keys("d", "c", "3", "Enter"); saved(); keys("Escape")
        # 4. a polygon
        keys("p")
        for x, y in [(520, 300), (730, 310), (740, 560), (510, 580)]:
            p.mouse.click(x, y)
        keys("Enter", "a", "x", "2", "Enter"); saved()
        poly_id = t("cell-id").inner_text()
        keys("Escape")
        # 5. a box (as it opens), committed
        t("tool-box").click(); keys("Enter")
        p.wait_for_function("document.querySelector('[data-testid=cell-id]')?.textContent === 'new polygon'")
        keys("a", "z", "2", "Enter"); saved(); keys("Escape")
        # 6. a paint stroke (zoomed in, as the paint test does: a cell is then several pixels)
        p.evaluate("([lon, lat]) => window.__labellerMap.jumpTo({ center: [lon, lat], zoom: 17 })", list(_cell_lonlat(tif, h // 3, w // 3)))
        s.wait_idle(800)
        t("tool-paint").click()
        for _ in range(12):
            keys("Control+Minus")
        for x, y in [(600, 800), (620, 800), (640, 810)]:
            p.mouse.click(x, y)
        p.wait_for_function("document.querySelector('[data-testid=paint-count]')?.textContent.startsWith('3 cells')", timeout=5000)
        keys("Enter")
        p.wait_for_function("document.querySelector('[data-testid=cell-id]')?.textContent === 'new polygon'")
        keys("d", "c", "3", "Enter"); saved(); keys("Escape")
        # 7. a paint stroke limited to the map's most common class (a cell mask)
        # the class most common under the stroke itself (read from the map file at the stroke's own points)
        with rasterio.open(tif) as r:
            to_map = pyproj.Transformer.from_crs(4326, r.crs, always_xy=True)
            under = []
            for k in range(11):
                lon, lat = s.lnglat(420 + 30 * k, 300 + 20 * k)
                row, col = r.index(*to_map.transform(lon, lat))
                if 0 <= row < h and 0 <= col < w and arr[row, col] != nd:
                    under.append(int(arr[row, col]))
        assert under, "the stroke is off the patch"
        cls = {c: nm for c, (nm, _) in _qml(tif).items()}[max(set(under), key=under.count)]
        t("class-mask").locator(f"button[data-class='{cls}']").click()
        t("tool-paint").click()
        for _ in range(4):
            keys("Control+Equal")
        p.mouse.move(420, 300); p.mouse.down(); p.mouse.move(720, 500, steps=10); p.mouse.up()   # clear of the paint toolbar (y < 180)
        time.sleep(0.3)
        keys("Enter")
        p.wait_for_function("document.querySelector('[data-testid=cell-id]')?.textContent === 'new polygon'")
        keys("a", "z", "3", "Enter"); saved(); keys("Escape")
        t("class-mask").locator(f"button[data-class='{cls}']").click()
        p.evaluate("([lon, lat]) => window.__labellerMap.jumpTo({ center: [lon, lat], zoom: 15 })", list(_cell_lonlat(tif, h // 2, w // 2)))
        s.wait_idle(800)
        # 8. an edit (cell 1, confidence 2 -> 3) and a delete (the polygon or box under the centre)
        p.mouse.click(450, 120)
        assert t("cell-id").inner_text() == cell1
        keys("3", "Enter")
        p.wait_for_function("document.querySelector('[data-testid=toast]')?.textContent.includes('Saved')")
        p.mouse.click(620, 450)
        poly_id = t("cell-id").inner_text()
        assert poly_id.startswith("poly_")
        keys("Delete")
        n[0] -= 2; saved()                                       # n was one ahead after the edit (no new label)
        # 9. the patch marked checked
        keys("y")
        # the sheet itself, polled: the status line is set just AFTER the render that changes the labels, so right after
        # the last change it can still say "All labels are in the Sheet" about the state before it
        local = s.labels()
        for _ in range(150):
            got = json.loads(urllib.request.urlopen(f"{sheet}?action=mine&expert=x-ann&token=tok").read())
            live_ids = {r["point_id"] for r in got["rows"] if not r["deleted_at"]}
            if live_ids == set(local) and [c["patch"] for c in got["checked"]] == ["cov_p0070"]:
                break
            p.wait_for_timeout(200)
        p.wait_for_function("document.querySelector('[data-testid=sheet-status]')?.textContent.includes('All labels are in the Sheet')", timeout=30000)
        rows = {r["point_id"]: r for r in got["rows"]}
        assert rows[poly_id]["deleted_at"] and poly_id not in local
        live = {k: v for k, v in rows.items() if not v["deleted_at"]}
        assert set(live) == set(local) and len(local) == 6
        channels = {r["channel"] for r in local.values()}
        assert any(r["geometry"] for r in local.values()) and any(r.get("cell_mask") for r in local.values()), channels
        assert local[cell1]["confidence"] == 3 and "uninterpretable" in "|".join(f for r in local.values() for f in r["flags"])
        for pid, rec in local.items():
            for col, want in rec.items():
                have = live[pid].get(col, "")
                want = "|".join(want) if isinstance(want, list) else want
                if isinstance(want, (int, float)) and not isinstance(want, bool) and have != "":
                    assert float(have) == float(want), (pid, col, have, want)
                else:
                    assert str(have) == str("" if want is None else want), (pid, col, have, want)
        assert [c["patch"] for c in got["checked"]] == ["cov_p0070"]
    finally:
        fake.terminate()
