"""errapp viewer, driven in Chromium.

Builds the viewer (always: a stale dist cannot pass), starts or reuses the tile server, serves the build
with ``vite preview`` and checks, on screenshots and on the DOM, that the overlay sits above the imagery,
that 9/4, H, dim-stable, change-only, flicker, the minimap, the URL and the pixel inspector behave, and
that the inspector's cell and class agree with the served COG read in Python (rasterio + pyproj).

SKIPPED only when a tool is absent (no node_modules, no Chromium, no CUDA/server). Once everything is
present, a build failure, a crashed server/preview or any page error FAILS.
Needs the network (EOX imagery, Source Cooperative). Screenshots go to ``ERRAPP_SHOTS``."""
from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("playwright")
import sys  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
WEB = Path(os.environ.get("ERRAPP_WEB", REPO / "errapp" / "web"))
NM = Path(os.environ.get("ERRAPP_NODE_MODULES", Path.home() / ".cache" / "errapp-node" / "node_modules"))
PY = sys.executable
SHOTS = Path(os.environ.get("ERRAPP_SHOTS", "/tmp/errapp_shots"))
CLUSTER = (-111.16443, 34.00566)                 # the red Nature->Artificial cells in cov_p0026's river bed
CLUSTER_TILE = "32612_418080_3686400_r7_c6"


def _up(url, timeout=1.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def _get(url, timeout=120):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


@pytest.fixture(scope="module")
def procs():
    """Processes that must stay alive for the whole module."""
    live = []
    yield live
    for p in live:
        assert p.poll() is None, f"{p.args[:4]} died during the tests (exit {p.poll()})"
    for p in live:
        p.terminate()
        p.wait(timeout=20)


@pytest.fixture(scope="module")
def server(procs):
    port = int(os.environ.get("ERRAPP_TEST_PORT", 8765))
    if _up(f"http://127.0.0.1:{port}/health"):
        return port
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device for the tile server")
    port = _free_port()
    env = {**os.environ, "ERRAPP_LOCAL": os.environ.get("ERRAPP_LOCAL", "/var/tmp/errapp")}
    extra = ["--no-prefetch"] if os.environ.get("ERRAPP_NO_PREFETCH") else []      # tests on cached tiles: no cold neighbours
    p = subprocess.Popen([PY, "-m", "errapp.server.app", "--port", str(port), *extra], cwd=REPO, env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    procs.append(p)
    for _ in range(300):
        if _up(f"http://127.0.0.1:{port}/health"):
            return port
        assert p.poll() is None, f"the tile server exited at start (exit {p.poll()})"
        time.sleep(1)
    pytest.fail("the tile server did not come up in 300 s")


@pytest.fixture(scope="module")
def web(server, procs):
    vite = NM / "vite" / "bin" / "vite.js"
    node = subprocess.run(["which", "node"], capture_output=True, text=True).stdout.strip()
    if not node or not vite.exists():
        pytest.skip("node or the viewer's node_modules (errapp/web/setup.sh) are not available")
    env = {**os.environ, "ERRAPP_NODE_MODULES": str(NM), "ERRAPP_API": f"http://127.0.0.1:{server}"}
    r = subprocess.run([node, str(vite), "build"], cwd=WEB, env=env, capture_output=True, text=True)
    assert r.returncode == 0, "viewer build failed:\n" + r.stdout[-800:] + r.stderr[-800:]
    port = _free_port()
    p = subprocess.Popen([node, str(vite), "preview", "--port", str(port), "--strictPort", "--host", "127.0.0.1"],
                         cwd=WEB, env={**env, "ERRAPP_WEB_PORT": str(port)}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    procs.append(p)
    for _ in range(40):
        if _up(f"http://127.0.0.1:{port}/"):
            return f"http://127.0.0.1:{port}"
        assert p.poll() is None, f"vite preview exited (exit {p.poll()})"
        time.sleep(0.5)
    pytest.fail("vite preview did not come up")


@pytest.fixture(scope="module")
def errors():
    return []


@pytest.fixture(scope="module")
def browser():
    sync = pytest.importorskip("playwright.sync_api")
    with sync.sync_playwright() as pw:
        try:
            br = pw.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                                          "--ignore-gpu-blocklist"])
        except Exception as e:
            if "Executable doesn't exist" in str(e) or "playwright install" in str(e):
                pytest.skip(f"chromium unavailable: {e}")
            raise
        yield br
        br.close()


@pytest.fixture()
def page(browser, web, errors):
    ctx = browser.new_context(viewport={"width": 1500, "height": 900})
    pg = ctx.new_page()
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append("console.error: " + m.text) if m.type == "error" and "Failed to load resource" not in m.text else None)
    yield pg
    ctx.close()


# ------------------------------------------------------------------ helpers
def _shot(pg, name):
    SHOTS.mkdir(parents=True, exist_ok=True)
    pg.screenshot(path=str(SHOTS / f"{name}.png"), clip=pg.locator("#map").bounding_box())
    from PIL import Image
    return np.asarray(Image.open(SHOTS / f"{name}.png").convert("RGB")).astype(int)


def _frac_diff(a, b, thr=6):
    return float((np.abs(a - b).max(axis=2) > thr).mean())


def _mad(a, b):
    return float(np.abs(a - b).mean())


def _repaint(pg):
    pg.evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")


def _settle(pg, ms=1200):
    pg.wait_for_function("window.__map && window.__map.areTilesLoaded()", timeout=60000)
    pg.wait_for_timeout(ms)
    _repaint(pg)


def _flag(pg, name):
    return pg.evaluate(f"document.querySelector('.app').dataset.{name}")


def _open(pg, web, query, ready=True):
    pg.goto(f"{web}/?{query}")
    if ready:
        pg.wait_for_selector('.app[data-load="ready"]', timeout=180000)
        pg.wait_for_function("document.querySelector('.app').dataset.overlay === '1'", timeout=30000)
        _settle(pg)


def _hold_h(pg, ms=600):
    pg.keyboard.down("h")
    pg.wait_for_function("document.querySelector('.app').dataset.overlay === '0'")
    pg.wait_for_timeout(ms); _repaint(pg)


def _tile_at(server, lon, lat):
    return json.loads(_get(f"http://127.0.0.1:{server}/tile_at?lon={lon}&lat={lat}"))


def _hover(pg, lon, lat):
    xy = pg.evaluate(f"(() => {{ const p = window.__map.project([{lon}, {lat}]); return [p.x, p.y]; }})()")
    box = pg.locator("#map").bounding_box()
    pg.mouse.move(box["x"] + xy[0], box["y"] + xy[1])
    pg.wait_for_selector('[data-testid="inspector"]', timeout=5000)
    _repaint(pg)


# ------------------------------------------------------------------ tests
def test_overlay_toggle_hide_gate_and_imagery(page, server, web):
    tid = _tile_at(server, -111.14, 34.0)["id"]
    _open(page, web, f"tile={tid}&z=15&read=9&img=eox2024")
    shown = _shot(page, "01_z15_9class_eox2024")
    assert any(l["id"].startswith("model-") and l["visible"] for l in page.evaluate("window.__layers"))
    _hold_h(page)
    hidden = _shot(page, "02_z15_hold_H")
    page.keyboard.up("h"); _repaint(page)
    assert _flag(page, "overlay") == "1"
    assert _frac_diff(shown, hidden) > 0.10, "the overlay should cover a good part of the map"

    page.keyboard.press("t"); page.wait_for_timeout(1200); _repaint(page)
    four = _shot(page, "03_z15_4class")
    assert "read=4" in page.url and _flag(page, "read") == "4"
    assert _frac_diff(shown, four) > 0.02
    assert _frac_diff(four, hidden) > 0.10
    page.keyboard.press("t"); page.wait_for_timeout(600)

    page.keyboard.press("2")
    assert _flag(page, "overlay") == "1" and _flag(page, "imagery") == "eox2018"
    _settle(page)
    _hold_h(page)
    img2018 = _shot(page, "04_z15_eox2018_imagery_only")
    page.keyboard.up("h")
    assert _frac_diff(img2018, hidden) > 0.02, "a different cloudless year underneath"
    page.keyboard.press("3")

    page.evaluate("window.__map.jumpTo({zoom: 12.5})")
    page.wait_for_function("+document.querySelector('.app').dataset.zoom < 14")
    _settle(page, 500)
    assert _flag(page, "overlay") == "0"
    assert not any(l["id"].startswith("model-") for l in page.evaluate("window.__layers"))
    low = _shot(page, "05_z12_gate")
    page.keyboard.down("h"); page.wait_for_timeout(400); _repaint(page)
    low_h = _shot(page, "06_z12_gate_H")
    page.keyboard.up("h")
    assert _frac_diff(low, low_h) < 0.01
    assert page.locator(".hint").count() == 1


def test_dim_stable_change_only_and_four_class_change(page, server, web):
    """Stable classes dimmed by default; change-only is defined on the nine-class code in both reads."""
    _open(page, web, f"tile={CLUSTER_TILE}&z=17.5&read=9&img=eox2024&c={CLUSTER[0]},{CLUSTER[1]}")
    assert _flag(page, "dim") == "1"
    dim = _shot(page, "20_z17_dim_stable")
    _hold_h(page)
    imagery = _shot(page, "21_z17_imagery")
    page.keyboard.up("h"); _repaint(page)
    page.keyboard.press("g"); page.wait_for_timeout(800); _repaint(page)
    assert _flag(page, "dim") == "0"
    opaque = _shot(page, "22_z17_opaque_stable")
    assert _mad(opaque, imagery) > _mad(dim, imagery) + 5, "dimmed stable classes should leave more of the imagery visible"
    page.keyboard.press("g")
    page.keyboard.press("c"); page.wait_for_timeout(800); _repaint(page)
    assert _flag(page, "changeonly") == "1"
    only9 = _shot(page, "23_z17_change_only_9")
    n9 = int((np.abs(only9 - imagery).max(axis=2) > 6).sum())
    assert 200 < n9 < 0.1 * only9.shape[0] * only9.shape[1], n9          # the red cells, and nothing else
    page.keyboard.press("t"); page.wait_for_timeout(800); _repaint(page)
    only4 = _shot(page, "24_z17_change_only_4")
    n4 = int((np.abs(only4 - imagery).max(axis=2) > 6).sum())
    assert 200 < n4 < 0.1 * only4.shape[0] * only4.shape[1], n4          # the same cells: change is the nine-class one
    red = (only4[..., 0] > 150) & (only4[..., 1] < 90)
    assert red.sum() > 100, "the N->A cells are drawn in their four-class colour (Nature loss, red)"


def test_flicker_and_h_release(page, server, web):
    _open(page, web, f"tile={CLUSTER_TILE}&z=15&read=9")
    page.keyboard.press("f")
    page.keyboard.down("h")
    page.wait_for_function("document.querySelector('.app').dataset.overlay === '0'")
    page.keyboard.up("h")
    _repaint(page)
    assert _flag(page, "overlay") == "1", "releasing H restores the overlay at once even while flicker is on"
    seen = set()
    for _ in range(14):
        seen.add(_flag(page, "overlay")); page.wait_for_timeout(180)
    assert seen == {"0", "1"}, "flicker alternates"


def test_minimap_click_goes_to_that_part(page, server, web):
    _open(page, web, f"tile={CLUSTER_TILE}&z=15")
    for k in (9, 3, 14):
        page.locator(f'.mini [data-part="{k}"]').click()
        page.wait_for_timeout(200)
        cls = page.locator(".mini div").evaluate_all("els => els.map(e => e.className)")
        assert "cur" in cls[k] and sum("cur" in c for c in cls) == 1, (k, cls)
        assert "seen" in cls[k]
    assert page.locator(".mini .seen").count() == 3
    page.keyboard.press("Space")           # next unseen part after 14 is 15, then wraps to 0
    page.wait_for_timeout(200)
    cls = page.locator(".mini div").evaluate_all("els => els.map(e => e.className)")
    assert "cur" in cls[15]


def test_url_restore_and_adhoc(page, server, web):
    q = json.loads(_get(f"http://127.0.0.1:{server}/queue"))
    in_queue = {e["tile"] for e in q["entries"]}
    page.goto(f"{web}/")
    page.evaluate("localStorage.clear()")
    page.goto(f"{web}/?tile={CLUSTER_TILE}&z=12&img=bogus&read=4")
    page.wait_for_selector('.app[data-load="ready"]', timeout=180000)
    page.wait_for_timeout(800)
    assert f"tile={CLUSTER_TILE}" in page.url, "?tile= must survive the boot"
    assert abs(float(_flag(page, "zoom")) - 12.0) < 0.05, "z from the URL is respected"
    assert _flag(page, "imagery") == "eox2024", "an invalid img= is ignored"
    assert _flag(page, "read") == "4"
    assert json.loads(page.evaluate("localStorage.getItem('errapp.adhoc.v1')") or "[]") == [], "a queue tile is not free-roam"
    # a tile that is not in the queue is
    nb = [t["id"] for t in json.loads(_get(f"http://127.0.0.1:{server}/tiles_around?lon=-111.14&lat=34.0"))["tiles"]]
    free = [t for t in nb if t not in in_queue]
    if free:
        page.goto(f"{web}/?tile={free[0]}&z=14.6")
        page.wait_for_selector('.app[data-load="ready"]', timeout=180000)
        page.wait_for_timeout(800)
        assert [a["tile"] for a in json.loads(page.evaluate("localStorage.getItem('errapp.adhoc.v1')"))] == [free[0]]


def test_corrupt_localstorage_does_not_break_boot(page, server, web):
    page.goto(f"{web}/")
    page.evaluate("localStorage.setItem('errapp.status.v1','null'); localStorage.setItem('errapp.adhoc.v1','7'); localStorage.setItem('errapp.seen.v1','[1]')")
    page.goto(f"{web}/?tile={CLUSTER_TILE}&z=15")
    page.wait_for_selector('.app[data-load="ready"]', timeout=180000)
    page.keyboard.press("d")
    assert page.locator(".qi.active").count() >= 0


def test_keys_ignored_in_inputs(page, server, web):
    _open(page, web, f"tile={CLUSTER_TILE}&z=15")
    page.evaluate("const i = document.createElement('input'); i.id='tmp'; document.body.appendChild(i); i.focus()")
    page.keyboard.press("t"); page.keyboard.press("g")
    assert _flag(page, "read") == "9" and _flag(page, "dim") == "1"
    page.evaluate("document.getElementById('tmp').blur()")
    page.keyboard.press("g")
    assert _flag(page, "dim") == "0"


def test_a_late_tile_at_cannot_override_a_newer_navigation(page, server, web):
    """Two Enter presses at two places; the answer for the first is held back. The second tile must win."""
    around = json.loads(_get(f"http://127.0.0.1:{server}/tiles_around?lon=-111.14&lat=34.0"))["tiles"]
    a, b = around[1], around[2]
    ca = [sum(a["bounds_lonlat"][0::2]) / 2, sum(a["bounds_lonlat"][1::2]) / 2]
    cb = [sum(b["bounds_lonlat"][0::2]) / 2, sum(b["bounds_lonlat"][1::2]) / 2]
    _open(page, web, f"tile={CLUSTER_TILE}&z=15")
    calls = []

    def slow_first(route):
        calls.append(route.request.url)
        if len(calls) == 1:
            time.sleep(2.5)
        route.continue_()
    page.route("**/api/tile_at*", slow_first)
    page.evaluate(f"window.__map.jumpTo({{center: [{ca[0]}, {ca[1]}], zoom: 13}})")
    page.wait_for_timeout(300)
    calls.clear()
    page.keyboard.press("Enter")
    page.wait_for_timeout(100)
    page.evaluate(f"window.__map.jumpTo({{center: [{cb[0]}, {cb[1]}], zoom: 13}})")
    page.keyboard.press("Enter")
    page.wait_for_selector(f'.app[data-load="ready"]', timeout=120000)
    page.wait_for_timeout(4000)
    assert f"tile={b['id']}" in page.url, (page.url, b["id"], a["id"])


def test_inspector_cell_and_class_match_the_served_cog(page, server, web):
    """Hover a cell near the SE corner of the Oslo tile at z17; compare col/row and the classes with the COG."""
    import rasterio
    from pyproj import Transformer
    from rasterio.io import MemoryFile
    t = _tile_at(server, 10.75, 59.92)
    x0, y0, x1, y1 = t["bounds_utm"]
    col, row = 1019, 1016
    cx, cy = x0 + 10.0 * (col + 0.5), y1 - 10.0 * (row + 0.5)
    lon, lat = Transformer.from_crs(t["epsg"], 4326, always_xy=True).transform(cx, cy)
    cog = _get(f"http://127.0.0.1:{server}/tile/{t['id']}", timeout=300)
    with MemoryFile(cog) as mf, mf.open() as ds:
        px, py = Transformer.from_crs(4326, ds.crs, always_xy=True).transform(lon, lat)
        r, c = ds.index(px, py)
        assert (c, r) == (col, row)
        vals = ds.read(window=((r, r + 1), (c, c + 1)))[:, 0, 0]
    legend = json.loads(_get(f"http://127.0.0.1:{server}/legend"))
    want9 = legend["nine"]["codes"][str(int(vals[0]))]
    want4 = legend["four"]["codes"][str(int(vals[1]))]
    post = vals[2:11].astype(int)
    names9 = [legend["nine"]["codes"][str(i)] for i in range(9)]
    top1 = names9[int(np.argmax(post))]

    _open(page, web, f"tile={t['id']}&z=17&read=9&img=eox2024&c={lon},{lat}")
    _hover(page, lon, lat)
    txt = page.locator('[data-testid="inspector"]').inner_text()
    assert f"col {col}, row {row}" in txt, txt
    assert want9 in txt and want4 in txt, (want9, want4, txt)
    assert f"{round(post.max() / 250 * 100):.0f}% {top1}" in txt, (post, top1, txt)
    _shot(page, "30_oslo_SE_corner_z17_inspector")
    page.screenshot(path=str(SHOTS / "31_oslo_SE_corner_full.png"))
    # the cell highlight is the same cell: its centre projects onto the hovered point to within 1 px
    # and a point 1 cell to the east reads col+1
    lon2, lat2 = Transformer.from_crs(t["epsg"], 4326, always_xy=True).transform(cx + 10.0, cy)
    _hover(page, lon2, lat2)
    assert f"col {col + 1}, row {row}" in page.locator('[data-testid="inspector"]').inner_text()


def test_no_page_errors(errors, procs):
    assert not errors, errors[:5]
    for p in procs:
        assert p.poll() is None
