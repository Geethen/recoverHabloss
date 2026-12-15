"""The labeller's Google Sheet backend: labeller/apps_script/Code.gs itself, run in node against an in-memory
spreadsheet (tests/gas_fake.mjs), and once end to end through the app."""
from __future__ import annotations

import json
import shutil
import socket
import subprocess
import urllib.request
from pathlib import Path

import pytest
from test_labeller_web import (  # noqa: F401  (the app's build and browser fixtures)
    Session,
    browser,
    server,
)

ROOT = Path(__file__).parents[1]
FAKE = ROOT / "tests" / "gas_fake.mjs"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(not NODE, reason="node is not installed")

SCRIPT = r"""
import { loadScript } from %(fake)s;
const g = loadScript("tok");
const out = {};
const r = { campaign: "labeller", batch_id: "explore", point_id: "32632_10_20", expert_id: "x-ann", labeller: "Ann",
  lon: 10.5, lat: 59.9, labelled_at: "2026-12-15T10:00:00.123Z", notes: "-5", flags: ["a", "b"], change_year: "2021",
  geometry: "POLYGON((" + "10.1234567 59.1234567,".repeat(4000) + "10 59))" };
out.ping = g.get({ action: "ping" });
out.badToken = g.post({ token: "no", rows: [r] });
out.badGet = g.get({ action: "mine", expert: "x-ann" });
out.first = g.post({ token: "tok", rows: [r] });
out.fix = g.post({ token: "tok", rows: [{ ...r, notes: "fixed" }] });                       // same key: in place
out.other = g.post({ token: "tok", rows: [{ ...r, expert_id: "x-bob", labeller: "Bob" }] });  // other expert: beside it
out.unknown = g.post({ token: "tok", rows: [{ ...r, bogus: 1 }] });
out.rows = g.sheets.get("labels").getLastRow() - 1;
out.ann = g.get({ action: "mine", expert: "x-ann", token: "tok" });
out.del = g.post({ token: "tok", rows: [{ campaign: "labeller", batch_id: "explore", point_id: "32632_10_20", expert_id: "x-ann",
  labeller: "Ann", deleted_at: "2026-12-15T11:00:00.000Z" }] });
out.annAfter = g.get({ action: "mine", expert: "x-ann", token: "tok" });
out.export = g.getText({ action: "export", token: "tok" }).split("\n").length - 1;
out.checked = g.post({ token: "tok", action: "checked", rows: [{ patch: "p0100", expert_id: "x-ann", checked_at: "2026-12-15T10:00:00Z", labels_at_check: 0 }] });
out.checkedMine = g.get({ action: "mine", expert: "x-ann", token: "tok" }).checked;
// newest wins on the sheet: a delayed older post neither undoes the deletion nor overwrites a later edit
out.stale = g.post({ token: "tok", rows: [{ ...r, notes: "stale", labelled_at: "2026-12-15T09:00:00.000Z" }] });
out.annStale = g.get({ action: "mine", expert: "x-ann", token: "tok" });
out.bobNew = g.post({ token: "tok", rows: [{ ...r, expert_id: "x-bob", labeller: "Bob", notes: "new", labelled_at: "2026-12-15T12:00:00.000Z" }] });
out.bobOld = g.post({ token: "tok", rows: [{ ...r, expert_id: "x-bob", labeller: "Bob", notes: "old", labelled_at: "2026-12-15T11:30:00.000Z" }] });
out.bob = g.get({ action: "mine", expert: "x-bob", token: "tok" });
out.checkedOld = g.post({ token: "tok", action: "checked", rows: [{ patch: "p0100", expert_id: "x-ann", cleared_at: "2026-12-15T09:00:00Z" }] });
out.checkedStill = g.get({ action: "mine", expert: "x-ann", token: "tok" }).checked;
out.geomLen = r.geometry.length;
console.log(JSON.stringify(out));
"""


def test_code_gs_upserts_per_expert_keeps_text_long_values_and_tombstones():
    js = SCRIPT % {"fake": json.dumps(FAKE.as_uri())}
    o = json.loads(subprocess.run([NODE, "--input-type=module", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert o["ping"]["service"] == "labeller-labels" and o["ping"]["token_required"] is True
    assert "geometry" in o["ping"]["cols"] and "deleted_at" in o["ping"]["cols"]
    assert not o["badToken"]["ok"] and not o["badGet"]["ok"]
    assert o["first"]["accepted"] == ["32632_10_20"] and o["fix"]["ok"] and o["other"]["ok"]
    assert not o["unknown"]["ok"] and "bogus" in o["unknown"]["error"]          # never dropped silently
    assert o["rows"] == 2                                                        # Ann (corrected in place) and Bob
    (ann,) = o["ann"]["rows"]
    # exactly what was sent: text stays text, the timestamp keeps its milliseconds, the >50k-char ring comes back whole
    assert ann["notes"] == "fixed" and ann["change_year"] == "2021" and ann["labelled_at"] == "2026-12-15T10:00:00.123Z"
    assert ann["flags"] == "a|b" and len(ann["geometry"]) == o["geomLen"] > 50000
    (gone,) = o["annAfter"]["rows"]
    assert gone["deleted_at"] and o["export"] == 1                               # the tombstone, and only Bob exported
    assert o["checked"]["accepted"] == ["p0100"] and o["checkedMine"][0]["patch"] == "p0100"
    # an older row is acknowledged (the sender stops resending) but does not replace the newer one
    assert o["stale"]["accepted"] == ["32632_10_20"]
    (still,) = o["annStale"]["rows"]
    assert still["deleted_at"] and still["notes"] == ""
    assert o["bobOld"]["ok"] and o["bob"]["rows"][0]["notes"] == "new"
    assert o["checkedOld"]["ok"] and not o["checkedStill"][0]["cleared_at"]


# ── end to end: the app against the real Code.gs (served by gas_fake.mjs) ─────────────────────────────────────────────

def _until(check, timeout: float = 30.0):
    """Poll the sheet until `check()` holds: the status line is set in an effect AFTER the render that changes the
    labels, so for a moment after a delete it still says "All labels are in the Sheet" about the state before it."""
    import time
    end = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < end, "the sheet never got there"
        time.sleep(0.2)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class SheetSession(Session):
    """A Session whose page is pointed at the fake sheet BEFORE it loads (labeller-config.js is read on start)."""

    def __init__(self, browser, url, sheet):  # noqa: F811
        self.errors = []
        self.ctx = browser.new_context(viewport={"width": 1500, "height": 900})
        self.ctx.route("**/labeller-config.js", lambda r: r.fulfill(
            content_type="text/javascript", body=f"window.LABELLER_CONFIG = {{ sheetUrl: '{sheet}', submitToken: 'tok' }};"))
        self.page = self.ctx.new_page()
        self.page.on("pageerror", lambda e: self.errors.append(f"pageerror: {e}"))
        self.page.on("dialog", lambda d: d.accept())
        self.page.goto(url)
        self.page.wait_for_function("window.__labellerMap != null", timeout=60000)

    def status(self, text: str):
        self.page.wait_for_function(f"document.querySelector('[data-testid=sheet-status]')?.textContent.includes({json.dumps(text)})",
                                    timeout=30000)

    def saved(self, n: int):
        self.page.wait_for_function(f"document.querySelector('[data-testid=saved-count]')?.textContent.startsWith('{n} ')", timeout=30000)


def test_labels_go_to_the_sheet_come_back_on_another_computer_and_deletes_follow(server, browser):  # noqa: F811
    port = _free_port()
    fake = subprocess.Popen([NODE, str(FAKE), "serve", str(port), "tok"], stdout=subprocess.PIPE, text=True)
    try:
        assert fake.stdout.readline().startswith("ready")
        sheet = f"http://127.0.0.1:{port}/exec"
        mine = lambda: json.loads(urllib.request.urlopen(f"{sheet}?action=mine&expert=x-ann&token=tok").read())["rows"]  # noqa: E731
        a = SheetSession(browser, server, sheet)
        a.status("Type your name")                                    # a sheet, but no name to file labels under
        name = a.page.locator("[data-testid=expert]")
        name.fill("Ann"); name.press("Enter")
        a.click_at(0, 0)
        cell = a.cell_id()
        a.keys("a", "z", "3", "Enter")
        a.saved(1)
        a.status("All labels are in the Sheet")
        (row,) = mine()
        assert row["point_id"] == cell and row["transition"] and row["labeller"] == "Ann"
        # another computer (fresh browser storage), the same person typing their name another way: the label is there
        b = SheetSession(browser, server, sheet)
        name_b = b.page.locator("[data-testid=expert]")
        name_b.fill("ann "); name_b.press("Enter")
        b.saved(1)
        # deleted there ...
        b.click_at(0, 0)
        assert b.cell_id() == cell
        b.keys("Delete")
        b.saved(0)
        _until(lambda: mine()[0]["deleted_at"])
        b.status("All labels are in the Sheet")
        # ... and gone here on the next start
        a.page.reload()
        a.saved(0)
        # a deletion the sheet has not heard of yet is not undone by the next start's pull (the sheet still holds the
        # label exactly as it was sent: the deletion is newer)
        a.click_at(0, 80)
        cell2 = a.cell_id()
        a.keys("a", "z", "3", "Enter")
        a.saved(1)
        a.status("All labels are in the Sheet")
        a.ctx.route(f"{sheet}*", lambda r: r.abort() if r.request.method == "POST" else r.continue_())
        a.keys("Delete")
        a.saved(0)
        a.status("not yet in the Sheet")
        # the pull on switching back to Ann (a reload would send the tombstone as the page unloads: keepalive)
        for who in ("Bob", "Ann"):
            name.fill(who); name.press("Enter")
        a.status("not yet in the Sheet")
        a.page.wait_for_timeout(1000)
        a.saved(0)
        a.ctx.unroute(f"{sheet}*")
        _until(lambda: next(r for r in mine() if r["point_id"] == cell2)["deleted_at"])
        a.status("All labels are in the Sheet")
        # a second tab of the same browser: what it saves shows up in the first, which would otherwise write its older
        # copy over it on its next save (and send the difference to the sheet as deletions)
        first = a.page
        a.page = a.ctx.new_page()
        a.page.on("pageerror", lambda e: a.errors.append(f"pageerror: {e}"))
        a.page.goto(server)
        a.page.wait_for_function("window.__labellerMap != null", timeout=60000)
        a.click_at(0, 160)
        a.keys("a", "z", "3", "Enter")
        a.saved(1)
        a.page = first
        a.saved(1)
        a.click_at(0, -80)
        a.keys("a", "z", "2", "Enter")
        a.saved(2)
        _until(lambda: sum(1 for r in mine() if not r["deleted_at"]) == 2)
        a.status("All labels are in the Sheet")
        assert not a.errors and not b.errors, a.errors + b.errors
        a.ctx.close(); b.ctx.close()
    finally:
        fake.terminate()
