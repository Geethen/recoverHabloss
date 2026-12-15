"""Browser tests for labeller/ in Chromium with WebGPU switched off (the CPU/WebAssembly path).

The production bundle is REBUILT first (`vite build`; a failed build fails the test, so a stale
dist/ can never be what is tested). `vite preview` runs it on a free port. One test runs against
`vite` dev instead, because React StrictMode only double-invokes state updaters in development and
that is how a mutating updater is caught. Needs the network (the AlphaEarth zarr on source.coop and
the basemap style), exactly like the app. Screenshots go to $LABELLER_SHOTS (default: a temp dir).
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
APP = ROOT / "labeller"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent))
import labeller_maps_fixture as FX  # noqa: E402

import label_cell as LC  # noqa: E402

sync_api = pytest.importorskip("playwright.sync_api")
NODE = shutil.which("node")
NM = Path(os.environ.get("LABELLER_NODE_MODULES") or Path.home() / ".cache" / "labeller-node" / "node_modules")
VITE = NM / "vite" / "bin" / "vite.js"
SHOTS = Path(os.environ.get("LABELLER_SHOTS") or tempfile.mkdtemp(prefix="labeller-shots-"))

pytestmark = pytest.mark.skipif(not (NODE and VITE.exists()), reason="labeller not installed (labeller/setup.sh)")

#: console.error messages that are not the app's fault and are safe to ignore. Everything else fails.
#: Map tiles / sprites / glyphs the basemap style points at can 404 or be blocked on a flaky network;
#: that is the third-party basemap, not this app.
BENIGN_CONSOLE = (
    "Failed to load resource",          # a basemap tile / glyph / sprite request failed
)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve(cmd: str):
    port = _free_port()
    # a fixed four-patch set of maps, not the drive's runs (tests/labeller_maps_fixture.py)
    env = dict(os.environ, LABELLER_PORT=str(port), LABELLER_INFERENCE_DIR=str(FX.inference_dir()))
    proc = subprocess.Popen([NODE, str(VITE), cmd, "--host", "127.0.0.1"], cwd=APP, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}/"
    for _ in range(150):
        try:
            urllib.request.urlopen(url, timeout=1)
            return proc, url
        except Exception:
            time.sleep(0.2)
    proc.kill()
    pytest.fail(f"vite {cmd} did not start")


@pytest.fixture(scope="module")
def server():
    build = subprocess.run([NODE, str(VITE), "build"], cwd=APP, capture_output=True, text=True)
    assert build.returncode == 0, build.stdout[-2000:] + build.stderr[-2000:]
    proc, url = _serve("preview")
    yield url
    proc.terminate()
    proc.wait(timeout=10)


@pytest.fixture(scope="module")
def devserver():
    proc, url = _serve("")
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
    """One page in a fresh context (fresh localStorage), failing on page errors and console errors."""

    def __init__(self, browser, url):
        self.errors: list[str] = []
        self.ctx = browser.new_context(viewport={"width": 1500, "height": 900}, accept_downloads=True)
        self.page = self.ctx.new_page()
        self.page.on("pageerror", lambda e: self.errors.append(f"pageerror: {e} @ {(getattr(e, 'stack', '') or '')[:300]}"))
        self.page.on("console", self._console)
        self.page.goto(url)
        self.page.wait_for_function("document.querySelector('[data-testid=backend]')?.textContent.includes('CPU')",
                                    timeout=30000)
        self.page.wait_for_function("window.__labellerMap != null")

    def _console(self, msg):
        if msg.type == "error" and not any(b in msg.text for b in BENIGN_CONSOLE):
            self.errors.append(f"console.error: {msg.text}")

    def click_at(self, dx: int, dy: int):
        p = self.page
        p.wait_for_function("window.__labellerMap != null")      # a reload() in the test resets it
        box = p.locator("canvas.maplibregl-canvas").bounding_box()
        x, y = box["x"] + box["width"] * 0.5 + dx, box["y"] + box["height"] * 0.5 + dy
        ll = p.evaluate("([x, y]) => { const m = window.__labellerMap; const r = m.getCanvas().getBoundingClientRect();"
                        " const q = m.unproject([x - r.left, y - r.top]); return [q.lng, q.lat]; }", [x, y])
        p.mouse.click(x, y)
        return ll

    def cell_id(self) -> str:
        return self.page.locator("[data-testid=cell-id]").inner_text()

    def transition(self) -> str:
        return self.page.locator("[data-testid=transition]").inner_text()

    def pressed(self, testid: str) -> bool:
        return self.page.locator(f"[data-testid={testid}]").get_attribute("aria-pressed") == "true"

    def keys(self, *ks):
        for k in ks:
            self.page.keyboard.press(k)

    def count(self) -> int:
        return int(self.page.locator("[data-testid=saved-count]").inner_text().split()[0])

    def export(self, path: Path) -> list[dict]:
        with self.page.expect_download() as dl:
            # the export buttons sit in a menu that starts closed (a click would close an open one)
            self.page.evaluate("document.querySelector('[data-testid=files]').open = true")
            self.page.locator("[data-testid=export]").click()
        dl.value.save_as(str(path))
        return list(csv.DictReader(io.StringIO(path.read_text())))

    def done(self):
        self.ctx.close()
        assert not self.errors, self.errors


def cid(c) -> str:
    return f"{int(c['epsg'])}_{int(c['x0'])}_{int(c['y0'])}"


# The old test_labeller_end_to_end, split in two: the similarity pass on the CPU is most of its time (a software-
# rendered browser), and nothing in steps 2-8 needs the overlay on.
def test_similarity_runs_on_the_cpu(server, browser):
    s = Session(browser, server)
    p = s.page
    # 1. similarity runs (CPU backend asserted in Session; WebGPU really is off)
    assert p.evaluate("navigator.gpu ? navigator.gpu.requestAdapter().then(a => a === null) : true")
    # the AlphaEarth overlay and Change mode are opt-in now (plain imagery first): turn both on
    p.locator("#ov-embed").check(force=True)
    p.get_by_text("Change", exact=True).first.click()
    # (the Engine & diagnostics section is collapsed by default, so read its status line by textContent; the default
    # Change mode has its task before the tiles, so each tile runs as it loads and the line says that, not 'Last pass')
    p.wait_for_function("/Last pass|as they loaded/.test(document.querySelector('[data-testid=engine-status]')?.textContent || '')", timeout=180000)
    p.screenshot(path=str(SHOTS / "01_similarity_cpu.png"))
    s.done()


def test_cell_labels_save_reload_navigate_export_and_import(server, browser, tmp_path):
    s = Session(browser, server)
    p = s.page
    # 2. a click selects the cell label_cell.py names for that lon/lat
    lon, lat = s.click_at(-60, 20)
    want = LC.cell(lon, lat)
    assert s.cell_id() == cid(want)

    # 3. A, Z, 2, Enter saves
    s.keys("a", "z", "2")
    assert "Nature -> Nature" in s.transition()
    s.keys("Enter")
    p.wait_for_function("document.querySelector('[data-testid=saved-count]').textContent.startsWith('1 ')")
    assert p.locator("[data-testid=toast]").inner_text().startswith("Saved")

    lon2, lat2 = s.click_at(-130, -40)   # step 2: x > 33 px right of centre is under the Map controls card
    want2 = LC.cell(lon2, lat2)
    id2 = cid(want2)
    assert s.cell_id() == id2
    s.keys("a", "x", "3", "t", "Enter")
    p.wait_for_function("document.querySelector('[data-testid=saved-count]').textContent.startsWith('2 ')")

    # the outline: a crisp 10 m square at zoom 19.5, a small one at 16
    p.evaluate("([lo, la]) => window.__labellerMap.jumpTo({center: [lo, la], zoom: 19.5})", [lon2, lat2])
    p.wait_for_timeout(1500)
    p.screenshot(path=str(SHOTS / "02_cell_outline_zoom19.png"))
    p.evaluate("([lo, la]) => window.__labellerMap.jumpTo({center: [lo, la], zoom: 16})", [lon2, lat2])
    p.wait_for_timeout(1200)
    p.screenshot(path=str(SHOTS / "03_cells_zoom16.png"))

    # 4. labels survive a reload; arrows navigate
    p.reload()
    p.wait_for_function("document.querySelector('[data-testid=saved-count]')?.textContent.startsWith('2 ')")
    s.keys("Shift+ArrowLeft")
    assert s.cell_id() == id2
    s.keys("Shift+ArrowLeft")
    assert s.cell_id() == cid(want) and "Nature -> Nature" in s.transition()
    s.keys("Shift+ArrowRight")
    assert s.cell_id() == id2 and "Nature -> Cropland" in s.transition()

    # 5. keys do nothing inside the notes box (they are text)
    before = s.transition()
    p.locator("[data-testid=notes]").click()
    p.keyboard.type("azd 123 kmgt ")
    s.keys("ArrowLeft", "Backspace")
    assert s.cell_id() == id2 and s.transition() == before
    assert p.locator("[data-testid=notes]").input_value() == "azd 123 kmg "   # caret moved, "t" deleted
    assert not s.pressed("flag-unsure") and s.pressed("conf-3")
    s.keys("Control+Enter")                       # saves from inside the notes box
    p.wait_for_function("document.querySelector('[data-testid=toast]')?.textContent.includes('Saved')")
    s.keys("Escape")

    # 6. help overlay
    s.keys("?")
    assert p.locator("[data-testid=help-overlay]").count() == 1
    p.screenshot(path=str(SHOTS / "05_help.png"))
    s.keys("Escape")
    assert p.locator("[data-testid=help-overlay]").count() == 0

    # 7. export
    rows = s.export(tmp_path / "labels.csv")
    assert len(rows) == 2
    for c in ["campaign", "batch_id", "point_id", "lon", "lat", "class_2018", "class_2024", "transition",
              "is_change", "flags", "confidence", "notes", "expert_id", "labeller", "labelled_at",
              "seconds_on_point", "epsg", "cell_x", "cell_y", "year_shown"]:
        assert c in rows[0], c
    by_id = {r["point_id"]: r for r in rows}
    r1, r2 = by_id[cid(want)], by_id[id2]
    assert (r1["class_2018"], r1["class_2024"], r1["transition"], r1["is_change"], r1["confidence"]) == \
        ("Nature", "Nature", "Nature -> Nature", "0", "2")
    assert (r2["class_2018"], r2["class_2024"], r2["transition"], r2["is_change"], r2["confidence"]) == \
        ("Nature", "Cropland", "Nature -> Cropland", "1", "3")
    assert r2["flags"] == "transient_change" and r2["notes"] == "azd 123 kmg"
    assert (int(r2["epsg"]), int(r2["cell_x"]), int(r2["cell_y"])) == (int(want2["epsg"]), int(want2["x0"]), int(want2["y0"]))
    assert r1["year_shown"] == "2025" and r1["campaign"] == "labeller" and r1["batch_id"] == "explore"
    assert r1["expert_id"] == "x-anon" and int(r1["seconds_on_point"]) >= 0
    again = LC.cell(float(r1["lon"]), float(r1["lat"]))
    assert (again["x0"], again["y0"]) == (want["x0"], want["y0"])

    # 8. import restores VALUES into an empty store, not just a count
    p.evaluate("localStorage.clear()")
    p.reload()
    p.wait_for_function("document.querySelector('[data-testid=saved-count]')?.textContent.startsWith('0 ')")
    p.locator("[data-testid=import-file]").set_input_files(str(tmp_path / "labels.csv"))
    p.wait_for_function("document.querySelector('[data-testid=saved-count]').textContent.startsWith('2 ')")
    s.keys("Shift+ArrowLeft")                           # newest label = r2
    assert s.cell_id() == id2 and "Nature -> Cropland" in s.transition()
    assert s.pressed("class-2018-Nature") and s.pressed("class-2024-Cropland")
    assert s.pressed("flag-transient_change") and not s.pressed("flag-unsure") and s.pressed("conf-3")
    assert p.locator("[data-testid=notes]").input_value() == "azd 123 kmg"
    s.keys("Shift+ArrowLeft")
    assert s.cell_id() == cid(want) and s.pressed("conf-2") and "Nature -> Nature" in s.transition()
    s.done()


def test_flag_k_twice_restores_the_class_pair(devserver, browser):
    """Item 2. Against the DEV server: StrictMode runs state updaters twice there, which is what a
    stash mutated inside an updater loses the pair to."""
    s = Session(browser, devserver)
    s.click_at(0, 0)
    s.keys("a", "x")
    assert "Nature -> Cropland" in s.transition()
    s.keys("k")
    assert s.transition().startswith("Cannot interpret")
    assert not s.pressed("class-2018-Nature")
    s.page.locator("[data-testid=reason-cloud]").click()
    assert s.pressed("reason-cloud")
    s.keys("k")
    assert s.pressed("class-2018-Nature") and s.pressed("class-2024-Cropland")
    assert "Nature -> Cropland" in s.transition()
    assert s.page.locator("#sec-uninterp").count() == 0
    s.keys("k")                                   # and the reason is gone, not remembered
    assert s.page.locator("#sec-uninterp").count() == 1
    assert not s.pressed("reason-cloud")
    s.keys("k")                                   # and one more K gives the pair back again
    assert s.pressed("class-2018-Nature") and s.pressed("class-2024-Cropland")
    s.done()


def test_change_year_is_cleared_when_it_stops_applying(server, browser, tmp_path):
    """Item 3 (app.js 1319-1322): A, X, pick 2021, Z, 2, Enter exports an EMPTY change_year."""
    s = Session(browser, server)
    s.click_at(0, 0)
    s.keys("a", "x")
    s.page.locator("[data-testid='year-2021']").click()
    assert s.pressed("year-2021")
    s.keys("z")                                   # Nature -> Nature: no change to time
    assert s.page.locator("#sec-year").count() == 0
    s.keys("2", "Enter")
    s.page.wait_for_function("document.querySelector('[data-testid=saved-count]').textContent.startsWith('1 ')")
    assert s.export(tmp_path / "y.csv")[0]["change_year"] == ""
    # ... and a year picked on a real change is kept
    s.keys("x")
    s.page.locator("[data-testid='year-2021']").click()
    s.keys("Enter")
    assert s.export(tmp_path / "y2.csv")[0]["change_year"] == "2021"
    s.done()


def test_hotkeys_and_focus(server, browser):
    """Item 1: slider focus swallows only its navigation keys; the help overlay owns the keyboard."""
    s = Session(browser, server)
    p = s.page
    # the embedding sliders and modes are in the AlphaEarth group, which opens with the overlay
    p.locator("#ov-embed").check(force=True)
    s.click_at(0, 0)
    slider = p.locator("[role=slider]").first
    slider.focus()
    before = slider.get_attribute("aria-valuenow")
    s.keys("a")                                   # a hotkey still works with a slider focused
    assert s.pressed("class-2018-Nature")
    s.keys("ArrowRight")                          # the slider keeps its arrows
    assert slider.get_attribute("aria-valuenow") != before
    s.keys("2")
    assert s.pressed("conf-2")
    # a mode radio focused by the MOUSE does not silence the hotkeys
    p.get_by_text("Clusters").click()
    s.keys("z")
    assert s.pressed("class-2024-Nature")
    # help overlay: only ? and Esc act
    s.keys("?")
    assert p.locator("[data-testid=help-overlay]").count() == 1
    s.keys("x", "3", "u")
    assert s.pressed("class-2024-Nature") and not s.pressed("conf-3") and not s.pressed("flag-unsure")
    s.keys("?")
    assert p.locator("[data-testid=help-overlay]").count() == 0
    s.keys("3")
    assert s.pressed("conf-3")
    s.done()


def test_import_merge_by_date_and_reload_of_selected(server, browser, tmp_path):
    """Item 7: dates compared as dates; added / replaced / older / rejected reported; the selected
    cell's draft is reloaded when its label was replaced."""
    s = Session(browser, server)
    p = s.page
    lon, lat = s.click_at(-50, 0)
    id1 = s.cell_id()
    s.keys("a", "z", "2", "Enter")
    p.wait_for_function("document.querySelector('[data-testid=saved-count]').textContent.startsWith('1 ')")
    s.click_at(-110, 0)
    id2 = s.cell_id()
    s.keys("s", "c", "1", "Enter")
    p.wait_for_function("document.querySelector('[data-testid=saved-count]').textContent.startsWith('2 ')")
    rows = s.export(tmp_path / "a.csv")
    by = {r["point_id"]: r for r in rows}
    s.keys("Shift+ArrowLeft")                           # select cell 1, whose label is about to be replaced
    assert s.cell_id() == id1

    existing2 = dt.datetime.fromisoformat(by[id2]["labelled_at"].replace("Z", "+00:00"))
    older2 = existing2.replace(microsecond=0) if existing2.microsecond else existing2 - dt.timedelta(seconds=1)
    new1 = dict(by[id1], class_2024="Artificial", transition="Nature -> Artificial", is_change="1", confidence="3",
                flags="unsure", notes="restored note", labelled_at="2099-01-01T00:00:00Z")
    # same instant as the stored one, written without milliseconds: older as a date, newer as a string
    old2 = dict(by[id2], class_2024="Nature", transition="Cropland -> Nature", labelled_at=older2.strftime("%Y-%m-%dT%H:%M:%SZ"))
    added = dict(by[id1], point_id=f"{by[id1]['epsg']}_{int(by[id1]['cell_x']) + 10}_{by[id1]['cell_y']}",
                 cell_x=str(int(by[id1]["cell_x"]) + 10), labelled_at="2099-01-02T00:00:00Z")
    bad = dict(by[id1], point_id="bad_row", lon="", labelled_at="2099-01-03T00:00:00Z")
    cols = list(rows[0].keys())
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    for r in (new1, old2, added, bad):
        w.writerow(r)
    (tmp_path / "b.csv").write_text(buf.getvalue())

    p.locator("[data-testid=import-file]").set_input_files(str(tmp_path / "b.csv"))
    p.wait_for_function("document.querySelector('[data-testid=toast]')?.textContent.includes('Restored')")
    toast = p.locator("[data-testid=toast]").inner_text()
    assert "1 added, 1 replaced, 1 skipped as older, 1 rejected" in toast, toast
    assert s.count() == 3
    # the selected cell's draft was reloaded from the replacing row, immediately
    assert s.cell_id() == id1 and "Nature -> Artificial" in s.transition()
    assert s.pressed("conf-3") and s.pressed("flag-unsure")
    assert p.locator("[data-testid=notes]").input_value() == "restored note"
    out = {r["point_id"]: r for r in s.export(tmp_path / "c.csv")}
    assert out[id2]["class_2024"] == "Artificial"                  # the older row did not overwrite it
    assert out[id1]["notes"] == "restored note" and out[id1]["flags"] == "unsure"
    s.done()


def test_storage_is_per_expert_and_failures_are_not_saved(server, browser):
    """Item 8: one workspace per labeller; a failed write is not announced as Saved."""
    s = Session(browser, server)
    p = s.page
    name = p.locator("[data-testid=expert]")
    name.fill("Ann")
    name.press("Enter")
    s.click_at(0, 0)
    s.keys("a", "z", "3", "Enter")
    p.wait_for_function("document.querySelector('[data-testid=saved-count]').textContent.startsWith('1 ')")
    p.reload()
    p.wait_for_function("document.querySelector('[data-testid=saved-count]')?.textContent.startsWith('1 ')")
    assert name.input_value() == "Ann"
    name.fill("Bob")
    name.press("Enter")
    p.wait_for_function("document.querySelector('[data-testid=saved-count]').textContent.startsWith('0 ')")
    name.fill("ann ")                              # slugs to the same expert as "Ann"
    name.press("Enter")
    p.wait_for_function("document.querySelector('[data-testid=saved-count]').textContent.startsWith('1 ')")
    # a quota error is reported, not swallowed
    p.evaluate("() => { Storage.prototype.setItem = function () { throw new DOMException('full', 'QuotaExceededError'); }; }")
    s.click_at(-100, 0)
    s.keys("a", "z", "3", "Enter")
    p.wait_for_function("document.querySelector('[data-testid=toast]')?.textContent.length > 0")
    toast = p.locator("[data-testid=toast]").inner_text()
    assert toast.startswith("Not stored") and "Saved" not in toast, toast
    s.errors = [e for e in s.errors if "QuotaExceeded" not in e and "storage" not in e.lower()]
    s.done()


def test_selection_works_before_any_tile_is_loaded(server, browser):
    """Item 6, smoke only: a click selects a cell with no 'Last pass' yet (the cell layers no longer
    wait for the zarr source; whether the outline is drawn is read from the screenshot, 06_*.png,
    not asserted)."""
    s = Session(browser, server)
    s.click_at(0, 0)
    assert s.cell_id()
    s.page.screenshot(path=str(SHOTS / "06_selected_before_tiles.png"))
    s.done()


def test_a_click_on_a_wrapped_world_copy_is_wrapped_to_180(server, browser):
    """Item 4: MapLibre unprojects to lng > 180 on a wrapped copy of the world; the cell must be
    the one at lng - 360."""
    s = Session(browser, server)
    s.page.evaluate("() => window.__labellerMap.jumpTo({center: [370.7522, 59.9139], zoom: 18})")
    s.page.wait_for_timeout(800)
    lon, lat = s.click_at(0, 0)
    assert lon > 180
    assert s.cell_id() == cid(LC.cell(lon - 360, lat))
    s.done()
