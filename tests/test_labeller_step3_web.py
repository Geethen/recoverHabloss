# ruff: noqa: F811  -- pytest fixtures imported from test_labeller_step2_web are used by name as arguments
"""labeller step 3 in a browser (same harness as test_labeller_step2_web.py): the "Stable only" filter with real pixels,
the patch strip and its keys, the Change mode against NumPy, and the 2018 + difference features through the app.
"""
from __future__ import annotations

import base64
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import labeller_maps_fixture as FX  # noqa: E402
from test_labeller_step2_web import (  # noqa: E402,F401  (fixtures are used by name)
    BUILT,
    PIL,
    SHOTS,
    Session,
    _cell_lonlat,
    _free_port,
    _mapspec,
    _qml,
    browser,
    rasterio,
    server,
)

hexrgb = lambda c: tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))
near = lambda u, v: max(abs(i - j) for i, j in zip(u, v)) <= 8


@pytest.fixture
def s(browser, server):
    sess = Session(browser, server)
    sess.page.locator("#ov-embed").uncheck(force=True)      # the embedding overlay is not what these test (except where they use it)
    yield sess
    sess.finish()


@pytest.fixture
def s_embed(browser, server):
    sess = Session(browser, server)
    # these test the embeddings: the overlay on (which also opens the panel's AlphaEarth group, where the modes are)
    sess.page.locator("#ov-embed").check(force=True)
    sess.page.evaluate("window.__labellerKeepOutputs = true")
    yield sess
    sess.finish()


# ---------------------------------------------------------------------------------------------------------
# 1. Stable only
# ---------------------------------------------------------------------------------------------------------
def test_stable_only_hides_change_pixels_and_is_exclusive_with_change_only(s):
    p = s.page
    tif = _mapspec("cov_p0026")
    names = _qml(tif)
    with rasterio.open(tif) as r:
        arr = r.read(1)
    h, w = arr.shape
    is_change = {c: n.split(" -> ")[0].strip() != n.split(" -> ")[1].strip() for c, (n, _) in names.items()}
    pair = None
    for r_, c_ in np.argwhere(np.isin(arr, [c for c, v in is_change.items() if v])):
        if c_ + 1 < w and int(arr[r_, c_ + 1]) in is_change and not is_change[int(arr[r_, c_ + 1])]:
            pair = (int(r_), int(c_))
            break
    assert pair, "no change cell next to a stable cell in cov_p0026"
    r_, c_ = pair
    cc, sc = hexrgb(names[int(arr[r_, c_])][1]), hexrgb(names[int(arr[r_, c_ + 1])][1])
    s.pick_patch("cov_p0026")
    p.locator("[data-testid=patch-opacity]").fill("100")
    time.sleep(1.0)
    lon, lat = _cell_lonlat(tif, r_, c_ + 1, 0.5, 0.0)          # the edge between the change cell (left) and the stable cell (right)
    p.evaluate("([lon, lat]) => window.__labellerMap.jumpTo({ center: [lon, lat], zoom: 18 })", [lon, lat])
    s.wait_idle(2500)
    p.locator("[data-testid=patch-opacity]").fill("100")
    time.sleep(1.5)
    x, y = s.screen(lon, lat)

    def look(name):
        s.shot(name)
        im = PIL.open(SHOTS / name).convert("RGB")
        return im.getpixel((int(x) - 10, int(round(y)) + 8)), im.getpixel((int(x) + 10, int(round(y)) + 8))     # inside each 20 px cell, clear of the query marker at the view centre
    chk = lambda tid: p.locator(f"[data-testid={tid}]").is_checked()
    left, right = look("s3_01_all.png")
    assert near(left, cc) and near(right, sc), (left, cc, right, sc)               # neither ticked: both drawn
    p.locator("[data-testid=patch-stableonly]").check(force=True)
    time.sleep(2.5)
    left, right = look("s3_02_stable_only.png")
    assert near(right, sc), "the stable pixel must remain"
    assert not near(left, cc), f"the change pixel must vanish, still {left}"
    # exclusive: ticking Change only unticks Stable only
    p.locator("[data-testid=patch-changeonly]").check(force=True)
    time.sleep(2.5)
    assert chk("patch-changeonly") and not chk("patch-stableonly")
    left, right = look("s3_03_change_only.png")
    assert near(left, cc) and not near(right, sc)
    # ... and back the other way
    p.locator("[data-testid=patch-stableonly]").check(force=True)
    time.sleep(2.5)
    assert chk("patch-stableonly") and not chk("patch-changeonly")
    # neither ticked shows all again
    p.locator("[data-testid=patch-stableonly]").uncheck(force=True)
    time.sleep(2.5)
    assert not chk("patch-stableonly") and not chk("patch-changeonly")
    left, right = look("s3_04_all_again.png")
    assert near(left, cc) and near(right, sc)


# ---------------------------------------------------------------------------------------------------------
# 2. the patch strip
# ---------------------------------------------------------------------------------------------------------
def dots(p):
    return p.evaluate("[...document.querySelectorAll('#strip .dot')].map(d => ({ text: d.textContent, cls: d.className, title: d.title, tab: d.tabIndex, cur: d.getAttribute('aria-current'), i: d.dataset.i, role: d.getAttribute('role') }))")


def cur_patch(p):
    return p.locator("[data-testid=patch-select]").input_value()


def test_strip_one_dot_per_patch_click_keys_and_done_state(s):
    p = s.page
    ds = dots(p)
    assert [d["text"] for d in ds] == ["1", "2", "3", "4"], ds                       # one dot per PATCH, numbered
    assert all(d["role"] == "button" for d in ds)
    names = [re.match(r"^(\S+)", d["title"]).group(1) for d in ds]
    assert sorted(names) == ["cov_p0026", "cov_p0070", "oslo", "xian_slide4"], names     # the tooltip names the patch, once each
    assert all("no saved labels" in d["title"] for d in ds) and not any("cur" in d["cls"] or "done" in d["cls"] for d in ds)
    assert p.locator("#strip").get_attribute("role") == "toolbar"
    # nothing loaded yet: the first dot is the strip's one Tab stop (else Tab skips the strip entirely)
    assert [d["tab"] for d in ds] == [0, -1, -1, -1], ds
    # a click loads the patch exactly as the picker does, and the picker follows
    dot = lambda n: p.locator(f"[data-testid=strip-dot-{n}]")

    def settle(name, block=None):
        """the patch is LOADED: the final status line (`name · sN · EPSG:...`), not 'Loading ...' and not 'Could not load ...'"""
        blk = re.escape(block) if block else "(" + "|".join(re.escape(b) for b in (FX.block_a(), FX.block_b())) + ")"
        rx = rf"^{name} · {blk} · EPSG:"
        p.wait_for_function("rx => { const t = document.querySelector('[data-testid=patch-status]').textContent; "
                            "if (t.startsWith('Could not load')) throw new Error(t); return new RegExp(rx).test(t); }", arg=rx, timeout=30000)
        assert p.evaluate("!!window.__labellerPatch") and p.evaluate("window.__labellerPatch.entry.patch") == name
    dot("cov_p0070").click()
    settle("cov_p0070")
    assert cur_patch(p) == "cov_p0070" and "cur" in dot("cov_p0070").get_attribute("class")
    assert dot("cov_p0070").get_attribute("aria-current") == "true" and dot("cov_p0070").get_attribute("tabindex") == "0"
    assert dot("oslo").get_attribute("tabindex") == "-1"                              # roving tabindex: one tab stop
    # ... and the other way: the picker moves the strip
    p.locator("[data-testid=patch-select]").select_option("cov_p0026")
    settle("cov_p0026")
    assert "cur" in dot("cov_p0026").get_attribute("class") and "cur" not in dot("cov_p0070").get_attribute("class")
    # ←/→ walk the patches, clamped at the ends
    order = names
    here = order.index("cov_p0026")
    if here < len(order) - 1:
        p.keyboard.press("ArrowRight")
        settle(order[here + 1])
        assert cur_patch(p) == order[here + 1]
    p.keyboard.press("ArrowLeft")
    settle("cov_p0026")
    assert cur_patch(p) == "cov_p0026"
    for _ in range(len(order)):
        p.keyboard.press("ArrowLeft")
        time.sleep(0.6)
    settle(order[0])
    assert cur_patch(p) == order[0]
    # clamped at the end: the already-current patch is a NO-OP (no refetch of the tif, no fitBounds)
    reqs = []
    p.on("request", lambda rq: reqs.append(rq.url))
    p.evaluate("window.__labellerMap.jumpTo({ zoom: 17 })")
    before = p.evaluate("[window.__labellerMap.getZoom(), window.__labellerMap.getCenter().lng]")
    for _ in range(3):
        p.keyboard.press("ArrowLeft")
        time.sleep(0.6)
    assert not any("_nature4_nine" in u for u in reqs), reqs
    assert p.evaluate("[window.__labellerMap.getZoom(), window.__labellerMap.getCenter().lng]") == before
    assert cur_patch(p) == order[0]
    # the seed block stays the picker's choice across ←/→
    p.locator("[data-testid=block-select]").select_option(FX.block_b())
    settle(order[0], FX.block_b())
    p.keyboard.press("ArrowRight")
    settle(order[1], FX.block_b())                                                    # every fixture patch is in both blocks
    assert p.locator("[data-testid=block-select]").input_value() == FX.block_b()
    # saved labels: none yet, so Shift+← does nothing
    p.keyboard.press("Shift+ArrowLeft")
    assert cur_patch(p) == order[1]
    # --- a label inside cov_p0026 makes its dot `done`, and Shift+←/→ walk the labels, not the patches ---
    p.locator("[data-testid=patch-select]").select_option("cov_p0026")
    settle("cov_p0026", FX.block_b())                                                 # the picker keeps the block where the patch has it
    p.locator("[data-testid=block-select]").select_option(FX.block_a())
    settle("cov_p0026", FX.block_a())
    time.sleep(1)
    ids = []
    for xy in [(500, 300), (560, 620)]:
        p.mouse.click(*xy)
        ids.append(p.locator("[data-testid=cell-id]").inner_text())
        for k in ("a", "z", "2", "Enter"):
            p.keyboard.press(k)
        p.wait_for_function(f"document.querySelector('[data-testid=saved-count]').textContent.startsWith('{len(ids)} ')")
    assert ids[0] != ids[1]
    d = {x["title"].split(" ")[0]: x for x in dots(p)}
    assert "done" in d["cov_p0026"]["cls"] and d["cov_p0026"]["text"] == "" and "2 saved labels" in d["cov_p0026"]["title"], d["cov_p0026"]
    assert not any("done" in v["cls"] for k_, v in d.items() if k_ != "cov_p0026")      # other patches hold none of them
    p.keyboard.press("Shift+ArrowLeft")                                               # newest label -> previous one
    assert p.locator("[data-testid=cell-id]").inner_text() == ids[0]
    assert cur_patch(p) == "cov_p0026"                                                # the patch did not change
    p.keyboard.press("Shift+ArrowRight")
    assert p.locator("[data-testid=cell-id]").inner_text() == ids[1]
    s.shot("s3_05_strip_done.png")
    # --- the focused strip's own keys (wireStrip): Home / End / Enter / Space / arrows, one step at a time, focus follows ---
    dot("cov_p0026").focus()
    p.keyboard.press("End")
    settle(order[-1])
    assert cur_patch(p) == order[-1]
    assert p.evaluate("document.activeElement.dataset.i") == str(len(order) - 1)
    p.keyboard.press("Home")
    settle(order[0])
    assert cur_patch(p) == order[0] and p.evaluate("document.activeElement.dataset.i") == "0"
    p.keyboard.press("ArrowRight")                                                    # exactly ONE patch (the window handler must not also step)
    settle(order[1])
    time.sleep(1.0)
    assert cur_patch(p) == order[1] and p.evaluate("document.activeElement.dataset.i") == "1"
    # Enter and Space on a focused dot that is NOT the current patch LOAD it (a state they change); Space lands on the
    # labelled patch, cov_p0026, for the Shift+arrow check below
    ci = order.index("cov_p0026")
    ei = next(i for i in (3, 2, 0) if i not in (1, ci))
    dot(order[ei]).focus()
    assert cur_patch(p) == order[1]
    p.keyboard.press("Enter")
    settle(order[ei])
    assert cur_patch(p) == order[ei] and p.evaluate("document.activeElement.dataset.i") == str(ei)
    dot(order[ci]).focus()
    assert cur_patch(p) == order[ei]
    p.keyboard.press("Space")
    settle(order[ci])
    assert cur_patch(p) == order[ci] and p.evaluate("document.activeElement.dataset.i") == str(ci)
    # modified arrows on a focused dot are NOT the strip's: Shift+arrows step the saved labels, the patch stays
    assert p.locator("[data-testid=saved-count]").inner_text().startswith("2 ")
    dot(order[ci]).focus()
    here_id = p.locator("[data-testid=cell-id]").inner_text()
    p.keyboard.press("Shift+ArrowLeft")
    # (selecting a label blurs the focused control, as selectAt always has: only the patch and the label are asserted)
    assert cur_patch(p) == "cov_p0026" and p.evaluate("window.__labellerPatch.entry.patch") == "cov_p0026"
    assert p.locator("[data-testid=cell-id]").inner_text() != here_id


def test_range_sliders_keep_their_arrow_keys(s):
    """A focused native range input (patch opacity, low-confidence t) owns ← / → (and with Shift): they must not walk the patches."""
    p = s.page
    s.pick_patch("cov_p0026")
    time.sleep(1)
    before_patch = p.evaluate("window.__labellerPatch.entry.patch")
    op = p.locator("[data-testid=patch-opacity]")
    op.focus()
    v0 = int(op.input_value())
    for key, sign in (("ArrowLeft", -1), ("ArrowRight", 1), ("Shift+ArrowLeft", -1)):
        v = int(op.input_value())
        p.keyboard.press(key)
        assert int(op.input_value()) == v + sign, (key, v, op.input_value())          # the slider moved
        assert p.evaluate("window.__labellerPatch.entry.patch") == before_patch and cur_patch(p) == before_patch
    assert int(op.input_value()) != v0
    # the Wayback card's native range as well
    p.locator("#wb-opacity").evaluate("e => { e.disabled = false; e.focus(); }")
    p.keyboard.press("ArrowRight")
    assert cur_patch(p) == before_patch


def test_no_other_key_handler_uses_bare_arrows():
    """The only places that handle ArrowLeft/ArrowRight in the labeller source: the key hook (patchStep / step), the
    strip's own handler, and the upstream slider/radio guards."""
    root = Path(__file__).parents[1] / "labeller" / "src"
    hits = sorted(str(p.relative_to(root)) for p in root.rglob("*.ts*") if re.search(r"ArrowLeft|ArrowRight", p.read_text()))
    assert hits == ["label/keys.ts", "ui/patch-strip.tsx"], hits
    keys = (root / "label" / "keys.ts").read_text()
    assert "if (e.shiftKey) a.step(1); else a.patchStep(1)" in keys and "if (e.shiftKey) a.step(-1); else a.patchStep(-1)" in keys


# ---------------------------------------------------------------------------------------------------------
# 3. Change mode and the 2018 + difference features, against NumPy on the recorded tile
# ---------------------------------------------------------------------------------------------------------
GET_TILE = """(model) => {
  const a = window.__labellerAnalysis, b = window.__labellerBench;
  const b64 = (u8) => { let s = ''; for (let i = 0; i < u8.length; i += 32768) s += String.fromCharCode.apply(null, u8.subarray(i, i + 32768)); return btoa(s); };
  for (const t of a.residentTiles()) {
    const out = a.outputs.get(t.key);
    if (!out || !t.embeddings2 || t.result == null || t.result.model !== model || !a.isCurrent(t)) continue;
    return { key: t.key, h: t.height, w: t.width, e1: b64(new Uint8Array(t.embeddings.buffer, t.embeddings.byteOffset, t.embeddings.length)),
             e2: b64(new Uint8Array(t.embeddings2.buffer, t.embeddings2.byteOffset, t.embeddings2.length)),
             out: b64(new Uint8Array(out.buffer, out.byteOffset, out.byteLength)), model: t.result.model };
  }
  return null;
}"""


def get_tile(p, model):
    p.wait_for_function(f"(() => {{ const a = window.__labellerAnalysis; return a && a.residentTiles().some(t => t.embeddings2 && t.result && t.result.model === '{model}' && a.outputs.get(t.key)); }})()", timeout=120000)
    t = p.evaluate(GET_TILE, model)
    assert t["model"] == model, t["model"]
    h, w = t["h"], t["w"]
    d = lambda k, dt: np.frombuffer(base64.b64decode(t[k]), dtype=dt)
    e1 = d("e1", np.int8).reshape(64, h * w)
    e2 = d("e2", np.int8).reshape(64, h * w)
    return t, e1, e2, d("out", np.float32)


INJECT = """(model) => {
  // edit ONE resident pair tile so it has no-data in 2018 only, in 2024 only and in both (Oslo has none), then run the task again on it
  const a = window.__labellerAnalysis;
  const t = a.residentTiles().find((x) => x.embeddings2 && a.isCurrent(x) && x.result && x.result.model === model && a.outputs.get(x.key));   // the tile get_tile() will return
  const n = t.height * t.width, A = 1000, B = 2000, C = 3000;
  t.embeddings[A] = -128;                       // band 0, pixel A: 2018 only
  t.embeddings2[B] = -128;                      // pixel B: 2024 only
  t.embeddings[C] = -128; t.embeddings2[C] = -128;
  a.outputs.delete(t.key);
  window.__labellerRerun();
  return { key: t.key, A, B, C };
}"""


def inject_nodata(p, model):
    inj = p.evaluate(INJECT, model)
    p.wait_for_function("k => { const a = window.__labellerAnalysis; const t = a.residentTiles().find(x => x.key === k); return t && t.result && a.outputs.get(k); }", arg=inj["key"], timeout=120000)
    return inj


def deq(e):
    v = e.astype(np.float32) / np.float32(127.5)
    return v * np.abs(v)


def test_change_mode_equals_numpy_one_minus_cosine(s_embed):
    s = s_embed
    p = s.page
    p.get_by_text("Change", exact=True).first.click()
    get_tile(p, "change")                                           # the natural tile first (Oslo has no no-data)
    inj = inject_nodata(p, "change")
    t, e1, e2, out = get_tile(p, "change")
    assert t["key"] == inj["key"]
    a, b = deq(e1), deq(e2)
    cos = (a * b).sum(0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-12)
    nodata = (e1[0] == -128) | (e2[0] == -128)
    want = np.where(nodata, -1.0, 1.0 - cos).astype(np.float32)
    assert out.shape == want.shape and out.size == t["h"] * t["w"]
    assert int(nodata.sum()) >= 3, "the tile must really hold no-data pixels (2018 only, 2024 only, both): else this check is vacuous"
    assert (out[nodata] == -1.0).all(), "no-data in either year must come out as -1, the value the threshold hides"
    print(f"\nchange tile {t['key']}: {int(nodata.sum())} nodata pixels, max |graph - numpy| = {np.abs(out - want).max():.2e}, "
          f"mean change {float(want[~nodata].mean()):.4f}, max {float(want.max()):.3f}")
    assert np.abs(out - want).max() < 1e-4
    assert want.max() > 0.1, "a tile of Oslo with no change at all would make this check vacuous"
    # the year selector does not apply here, and the panel says so
    assert "not used" in p.get_by_text(re.compile(r"Year \(not used here\)")).first.inner_text()
    assert p.locator("[data-testid=year-select]").is_disabled()
    assert p.evaluate("window.__labellerBench.pair") is True
    s.shot("s3_06_change_mode.png")


def test_diff_features_similarity_and_clusters_equal_numpy(s_embed):
    s = s_embed
    p = s.page
    p.get_by_text("Similarity", exact=True).first.click()
    p.get_by_text("2018 + difference", exact=True).first.click()
    p.wait_for_function("window.__labellerBench.query && window.__labellerBench.query.length === 128", timeout=120000)
    get_tile(p, "similarity")
    inject_nodata(p, "similarity")
    t, e1, e2, out = get_tile(p, "similarity")
    nd = (e1[0] == -128) | (e2[0] == -128)
    assert nd.sum() >= 3 and (out[nd] == -2.0).all(), "no-data in either year (including one year only) is -2 for similarity, below the slider's range"
    q = np.array(p.evaluate("window.__labellerBench.query"), dtype=np.float32)
    assert abs(np.linalg.norm(q) - 1) < 1e-4, "the query handed to the similarity_diff graph is unit length"
    a, b = deq(e1), deq(e2)
    feat = np.concatenate([a, b - a], axis=0)
    want = (q @ feat) / (np.linalg.norm(feat, axis=0) + 1e-12)
    ok = (e1[0] != -128) & (e2[0] != -128)
    assert np.abs(out[ok] - want[ok]).max() < 1e-4
    assert out[ok].max() > 0.5 and out[ok].min() < out[ok].max(), "the similarity map has real structure"
    # clusters: 128-d e-means fit, Euclidean assignment through the bias
    p.evaluate("window.__labellerKeepOutputs = true")
    p.get_by_text("Clusters", exact=True).first.click()
    p.wait_for_function("window.__labellerBench.clusterFit && window.__labellerBench.clusterFit.dims === 128", timeout=120000)
    text = p.locator("[data-testid=cluster-fit]").inner_text()
    assert "e-means, 128-d" in text and "mean squared distance" in text, text
    get_tile(p, "clusters")
    inject_nodata(p, "clusters")
    t, e1, e2, out = get_tile(p, "clusters")
    nd = (e1[0] == -128) | (e2[0] == -128)
    assert nd.sum() >= 3 and (out[nd] == -1.0).all(), "no-data in either year is -1 for clusters: the overlay discards it"
    fit = p.evaluate("window.__labellerBench.clusterFit")
    c = np.array(fit["centroids"], dtype=np.float32).reshape(fit["k"], 128)
    bias = np.array(fit["bias"], dtype=np.float32)
    assert np.allclose(bias, -0.5 * (c ** 2).sum(1), atol=1e-4)
    a, b = deq(e1), deq(e2)
    feat = np.concatenate([a, b - a], axis=0)
    ok = (e1[0] != -128) & (e2[0] != -128)
    want_e = np.argmin(((feat[None] - c[:, :, None]) ** 2).sum(1), axis=0)        # Euclidean nearest centroid
    got = out.astype(int)
    agree = (got[ok] == want_e[ok]).mean()
    print(f"\nclusters_diff vs numpy Euclidean argmin: agreement {agree:.6f}, {len(np.unique(got[ok]))} clusters used")
    assert agree > 0.9995
    # the fit toggle: k-means is still there to compare
    p.get_by_text("k-means", exact=True).first.click()
    p.wait_for_function("window.__labellerBench.clusterFit && window.__labellerBench.clusterFit.method === 'kmeans'", timeout=120000)
    assert "k-means, 128-d" in p.locator("[data-testid=cluster-fit]").inner_text()
    s.shot("s3_07_clusters_diff.png")
    # one year again: 64-d, the year selector applies
    p.get_by_text("One year", exact=True).first.click()
    p.wait_for_function("window.__labellerBench.clusterFit && window.__labellerBench.clusterFit.dims === 64", timeout=120000)
    assert p.evaluate("window.__labellerBench.pair") is False and not p.locator("[data-testid=year-select]").is_disabled()
    # the fit was made on the SELECTED year's tiles (2025 = index 8), not on the pair tiles that were still resident when the switch happened
    p.wait_for_function("window.__labellerAnalysis.residentTiles().some(t => window.__labellerAnalysis.isCurrent(t))", timeout=120000)
    p.wait_for_function("window.__labellerBench.clusterFit.sampleYearIdx === 8", timeout=120000)
    assert p.evaluate("window.__labellerAnalysis.residentTiles().filter(t => window.__labellerAnalysis.isCurrent(t)).every(t => t.yearIdx === 8 && !t.embeddings2)")


def test_strip_is_the_apps_full_width_bar_under_the_map_with_counts(s):
    """label_app.html 502-503: `#strip` then `#counts`, under the map, full width; dot geometry and colours are the app's."""
    p = s.page
    bb = p.locator("#strip").bounding_box()
    cb = p.locator("#counts").bounding_box()
    assert bb["x"] == 0 and bb["width"] == 1500 and abs(bb["height"] - 38) < 1.5
    assert abs(cb["y"] - (bb["y"] + bb["height"])) < 1.5 and cb["y"] + cb["height"] <= 900.5          # the counts row is under the strip
    assert p.locator("#counts").inner_text().startswith("4 patches · 0 with labels · 0 checked")
    map_bottom = p.evaluate("document.querySelector('canvas.maplibregl-canvas').getBoundingClientRect().bottom")
    assert map_bottom <= bb["y"] + 1, "the strip is a row under the map, not floating over it"
    css = p.evaluate("""(() => { const d = document.querySelector('#strip .dot'), st = getComputedStyle(document.querySelector('#strip')), c = getComputedStyle(d);
        return { w: c.width, h: c.height, r: c.borderTopLeftRadius, fs: c.fontSize, color: c.color, bg: c.backgroundColor, bw: c.borderTopWidth, bcol: c.borderTopColor,
                 sbg: st.backgroundColor, pad: st.padding, gap: st.gap, minh: st.minHeight, bt: st.borderTopWidth, after: getComputedStyle(d, '::after').top }; })()""")
    assert css == {"w": "17px", "h": "17px", "r": "4px", "fs": "11.5px", "color": "rgb(111, 111, 107)", "bg": "rgb(242, 242, 239)",
                   "bw": "1px", "bcol": "rgb(215, 215, 210)", "sbg": "rgb(242, 242, 239)", "pad": "6px 10px", "gap": "8px", "minh": "38px", "bt": "1px", "after": "-4px"}, css
    p.locator("[data-testid=patch-select]").select_option("cov_p0026")
    p.wait_for_function("document.querySelector('[data-testid=patch-status]').textContent.includes('cov_p0026')", timeout=30000)
    time.sleep(1)
    p.mouse.click(500, 300)
    for k in ("a", "z", "2", "Enter"):
        p.keyboard.press(k)
    p.wait_for_function("document.querySelector('[data-testid=saved-count]').textContent.startsWith('1 ')")
    assert p.locator("#counts").inner_text().startswith("4 patches · 1 with labels · 0 checked")
    done = p.evaluate("(() => { const d = document.querySelector('#strip .dot.done'); const c = getComputedStyle(d); return [c.backgroundColor, c.color, d.textContent]; })()")
    assert done == ["rgb(31, 111, 67)", "rgb(255, 255, 255)", ""]                      # var(--ok) fill, var(--on-ok); no number once labelled
    cur = p.evaluate("(() => { const c = getComputedStyle(document.querySelector('#strip .dot.cur')); return [c.outlineWidth, c.outlineStyle, c.outlineColor, c.outlineOffset]; })()")
    assert cur == ["2px", "solid", "rgb(32, 100, 212)", "1px"], cur                       # 2px var(--accent) at offset 1px
    s.shot("s3_08_strip_done_app_look.png")


# ---------------------------------------------------------------------------------------------------------
# 4. the max-class probability layer
# ---------------------------------------------------------------------------------------------------------
def probs_of(tif):
    pf = tif.with_name(tif.name.replace("_nine.tif", "_nine_probs.tif"))
    with rasterio.open(pf) as r:
        return r.read()


def test_probability_layer_values_colours_filters_readout_and_laziness(s):
    p = s.page
    tif = _mapspec("cov_p0070")
    names = _qml(tif)
    with rasterio.open(tif) as r:
        cls = r.read(1)
    probs = probs_of(tif)
    h, w = cls.shape
    requests = []
    p.on("request", lambda rq: requests.append(rq.url))
    s.pick_patch("cov_p0070")
    time.sleep(1)
    # lazy: nothing about the probabilities has been fetched, and the page holds none
    assert not any("_probs" in u for u in requests) and p.evaluate("window.__labellerPatch.probs === undefined")
    p.get_by_text("Max p", exact=True).first.click()
    p.wait_for_function("window.__labellerPatch && window.__labellerPatch.probs", timeout=60000)
    assert any("_nine_probs.tif" in u for u in requests), "turning the layer on fetches the probability tif"
    # the legend: 1/9 .. 1
    assert p.locator("[data-testid=prob-legend-min]").inner_text() == "0.11" and p.locator("[data-testid=prob-legend-max]").inner_text() == "1.00"
    lo, hi = p.evaluate("[window.__labellerProbColor(1 / 9), window.__labellerProbColor(1)]")
    assert lo == [68, 1, 84] and hi == [253, 231, 37]                                # the viridis ends: the legend's two ends
    # decoded posterior == rasterio: every band at 60 random cells, and the whole max / argmax planes
    rng = np.random.default_rng(5)
    pts = [(int(rng.integers(0, h)), int(rng.integers(0, w))) for _ in range(60)]
    got = p.evaluate("pts => pts.map(([r, c]) => window.__labellerPatch.probs.bands.map(b => b[r * window.__labellerPatch.grid.w + c]))", pts)
    assert got == [[int(v) for v in probs[:, r, c]] for r, c in pts]
    b64 = lambda e: base64.b64decode(p.evaluate(f"(() => {{ const u = {e}; let s = ''; for (let i = 0; i < u.length; i += 32768) s += String.fromCharCode.apply(null, u.subarray(i, i + 32768)); return btoa(s); }})()"))
    maxp = np.frombuffer(b64("window.__labellerPatch.probs.maxp"), np.uint8).reshape(h, w)
    arg = np.frombuffer(b64("window.__labellerPatch.probs.arg"), np.uint8).reshape(h, w)
    valid = probs[0] != 255
    assert (maxp[valid] == probs.max(0)[valid]).all() and (maxp[~valid] == 255).all()
    disagree = int(((arg != cls) & valid).sum())
    print(f"\ncov_p0070: argmax(probs) vs class map: {disagree} disagreeing pixels (first-index argmax would differ at "
          f"{int(((probs.argmax(0) != cls) & valid).sum())}, all exact ties; the layer resolves ties to the class map)")
    assert disagree == 0
    # pixel colours at z18 == the colormap of max p (100% opacity, embeddings off)
    p.locator("[data-testid=patch-opacity]").fill("100")
    two = [pt for pt in pts if valid[pt]][:60]
    lowc = next(pt for pt in two if maxp[pt] / 250 < 0.5)
    highc = next(pt for pt in two if maxp[pt] / 250 >= 0.8)
    seen = {}
    for name, (r_, c_) in (("low", lowc), ("high", highc)):
        lon, lat = _cell_lonlat(tif, r_, c_)
        p.evaluate("([lon, lat]) => window.__labellerMap.jumpTo({ center: [lon, lat], zoom: 18 })", [lon, lat])
        s.wait_idle(1500)
        time.sleep(1.0)
        x, y = s.screen(lon, lat)
        s.shot(f"s3_09_prob_{name}.png")
        img = PIL.open(SHOTS / f"s3_09_prob_{name}.png").convert("RGB")
        px = img.getpixel((int(x) + 8, int(round(y)) + 8))   # inside the 20 px cell, clear of the query marker at the view centre
        want = p.evaluate(f"window.__labellerProbColor({int(maxp[r_, c_])} / 250)")
        assert near(px, tuple(want)), (name, px, want, int(maxp[r_, c_]))
        seen[name] = (px, lon, lat, r_, c_)
        # the readout: top 3 classes with their probabilities, as errapp's inspector
        p.mouse.click(x, y)
        txt = p.locator("[data-testid=model-read]").inner_text()
        order = sorted(range(9), key=lambda k: (-int(probs[k, r_, c_]), k != int(cls[r_, c_]), k))[:3]       # ties: the class map's pick first
        assert order[0] == int(cls[r_, c_]), "Top 3's first class is the Model line's class"
        want_line = "Top 3: " + ", ".join(f"{names[k][0]} {int(probs[k, r_, c_]) / 250:.2f}" for k in order)
        assert want_line in txt, (txt, want_line)
    assert seen["low"][0] != seen["high"][0]
    # opacity slider applies to this layer
    p.locator("[data-testid=patch-opacity]").fill("30")
    time.sleep(1.0)
    s.shot("s3_10_prob_opacity30.png")
    dim = PIL.open(SHOTS / "s3_10_prob_opacity30.png").convert("RGB").getpixel((int(x) + 8, int(round(y)) + 8))
    assert not near(dim, tuple(p.evaluate(f"window.__labellerProbColor({int(maxp[highc]) } / 250)"))), "30% opacity must blend with what is under it"
    p.locator("[data-testid=patch-opacity]").fill("100")
    # low-confidence threshold: only where max p < t
    p.locator("[data-testid=patch-lowconf]").check(force=True)
    p.locator("[data-testid=patch-lowconf-t]").fill("50")
    time.sleep(2.0)
    for name, expect_visible in (("low", True), ("high", False)):
        _, lon, lat, r_, c_ = seen[name]
        p.evaluate("([lon, lat]) => window.__labellerMap.jumpTo({ center: [lon, lat], zoom: 18 })", [lon, lat])
        s.wait_idle(1500)
        time.sleep(1.0)
        x, y = s.screen(lon, lat)
        s.shot(f"s3_11_lowconf_{name}.png")
        px = PIL.open(SHOTS / f"s3_11_lowconf_{name}.png").convert("RGB").getpixel((int(x) + 8, int(round(y)) + 8))
        want = tuple(p.evaluate(f"window.__labellerProbColor({int(maxp[r_, c_])} / 250)"))
        assert near(px, want) == expect_visible, (name, px, want)
    p.locator("[data-testid=patch-lowconf]").uncheck(force=True)
    time.sleep(1.5)
    # the change-only / stable-only filters work on the argmax class: find a cell whose argmax is stable and its neighbour's is change
    is_change = {c: n[0].split(" -> ")[0].strip() != n[0].split(" -> ")[1].strip() for c, n in names.items()}
    pair = None
    for r_, c_ in np.argwhere(np.isin(arg, [c for c, v in is_change.items() if v])):
        if c_ + 1 < w and valid[r_, c_ + 1] and not is_change[int(arg[r_, c_ + 1])] and valid[r_, c_]:
            pair = (int(r_), int(c_))
            break
    assert pair
    r_, c_ = pair
    lon, lat = _cell_lonlat(tif, r_, c_ + 1, 0.5, 0.0)
    cc = tuple(p.evaluate(f"window.__labellerProbColor({int(maxp[r_, c_])} / 250)"))
    sc = tuple(p.evaluate(f"window.__labellerProbColor({int(maxp[r_, c_ + 1])} / 250)"))
    p.locator("[data-testid=patch-changeonly]").check(force=True)
    time.sleep(2.0)
    p.evaluate("([lon, lat]) => window.__labellerMap.jumpTo({ center: [lon, lat], zoom: 18 })", [lon, lat])
    s.wait_idle(1500)
    time.sleep(1.0)
    x, y = s.screen(lon, lat)
    s.shot("s3_12_prob_changeonly.png")
    im = PIL.open(SHOTS / "s3_12_prob_changeonly.png").convert("RGB")
    left, right = im.getpixel((int(x) - 10, int(round(y)) + 8)), im.getpixel((int(x) + 10, int(round(y)) + 8))
    assert near(left, cc) and not near(right, sc), (left, cc, right, sc)               # change class kept, stable class gone
    p.locator("[data-testid=patch-stableonly]").check(force=True)
    time.sleep(2.0)
    s.shot("s3_13_prob_stableonly.png")
    im = PIL.open(SHOTS / "s3_13_prob_stableonly.png").convert("RGB")
    left, right = im.getpixel((int(x) - 10, int(round(y)) + 8)), im.getpixel((int(x) + 10, int(round(y)) + 8))
    assert not near(left, cc) and near(right, sc), (left, cc, right, sc)


# ---------------------------------------------------------------------------------------------------------
# review fixes in the browser
# ---------------------------------------------------------------------------------------------------------
def _examples(p):
    return p.get_by_text(re.compile(r"\d+ positive, \d+ negative")).first.inner_text()


def _add_example(p, x, y, negative, want):
    """click until the example is taken: a click on a tile that is not loaded yet only says so (slow under load)"""
    for _ in range(60):
        if negative:
            p.keyboard.down("Shift")
        p.mouse.click(x, y)
        if negative:
            p.keyboard.up("Shift")
        time.sleep(0.5)
        if want in _examples(p):
            return
    raise AssertionError(f"example never taken: {_examples(p)}")


def test_switching_features_with_classifier_examples_does_not_crash(s_embed):
    """Classifier + 2018 + difference with two 128-d examples, then back to One year: the memo must not fit or copy the old
    examples (RangeError before the clearing effect ran) -- a page error would fail the session."""
    p = s_embed.page
    p.get_by_text("Classifier", exact=True).first.click()
    p.get_by_text("2018 + difference", exact=True).first.click()
    p.wait_for_function("window.__labellerBench.pair === true && window.__labellerAnalysis.residentTiles().some(t => window.__labellerAnalysis.isCurrent(t))", timeout=120000)
    _add_example(p, 500, 300, False, "1 positive, 0 negative")
    _add_example(p, 600, 560, True, "1 positive, 1 negative")
    p.get_by_text("One year", exact=True).first.click()
    time.sleep(2)
    assert p.locator("[data-testid=saved-count]").is_visible(), "the app must still be mounted"
    assert "0 positive, 0 negative" in _examples(p)
    # and the other direction, with examples picked in one year
    p.wait_for_function("window.__labellerAnalysis.residentTiles().some(t => window.__labellerAnalysis.isCurrent(t))", timeout=120000)
    _add_example(p, 500, 300, False, "1 positive, 0 negative")
    _add_example(p, 600, 560, True, "1 positive, 1 negative")
    p.get_by_text("2018 + difference", exact=True).first.click()
    time.sleep(2)
    assert p.locator("[data-testid=saved-count]").is_visible()
    assert "0 positive, 0 negative" in _examples(p)


@pytest.fixture
def noprobs_server(tmp_path):
    """A second `vite preview` of the same build over a data directory whose only map has NO probability tif."""
    import shutil as sh
    import subprocess as sp
    run = FX.runs()[0]
    src = FX.inference_dir() / run
    inf = tmp_path / "inference"
    (inf / run).mkdir(parents=True)
    for f in ("cov_p0026_nature4_nine.tif", "cov_p0026_nature4_nine.qml", "cov_p0026_nature4.json"):
        sh.copy(src / f, inf / run / f)
    port = _free_port()
    env = dict(os.environ, LABELLER_VITE_CACHE=str(BUILT["cache"]), LABELLER_PORT=str(port), LABELLER_INFERENCE_DIR=str(inf))
    proc = sp.Popen([sh.which("node"), str(Path(os.environ.get("LABELLER_NODE_MODULES") or Path.home() / ".cache/labeller-node/node_modules") / "vite/bin/vite.js"),
                     "preview", "--host", "127.0.0.1", "--outDir", str(BUILT["out"])], cwd=Path(__file__).parents[1] / "labeller", env=env,
                    stdout=sp.DEVNULL, stderr=sp.STDOUT)
    import urllib.request
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1)
            break
        except Exception:
            time.sleep(0.2)
    yield f"http://127.0.0.1:{port}/"
    proc.terminate()
    proc.wait(timeout=10)


def test_a_patch_without_a_probability_map_disables_the_probability_controls_and_keeps_the_class_map(browser, server, noprobs_server):
    sess = Session(browser, noprobs_server)
    try:
        p = sess.page
        p.locator("#ov-embed").uncheck(force=True)
        assert p.evaluate("fetch('/maps/index.json').then(r => r.json()).then(j => j.maps.map(m => m.probs))") == [None]
        sess.pick_patch("cov_p0026")
        item = p.locator("[data-testid=patch-layer] input[value=prob]")
        assert item.is_disabled(), "Max-class probability is not offered where there is no probability map"
        assert p.locator("[data-testid=patch-lowconf]").is_disabled()
        assert "no probability files" in p.locator("label:has([data-testid=patch-lowconf])").inner_text()
        # the class map is still drawn (not blanked)
        time.sleep(1.5)
        assert p.evaluate("window.__labellerDeck.filter(l => l.id.startsWith('patch-') && l.visible).length") > 0
        # a patch WITH probs left selected on "prob" falls back to the class map when switching to one without: here the only
        # patch has none, so forcing the state shows the guard
        assert p.locator("[data-testid=patch-layer] input[value=class]").is_checked()
    finally:
        sess.finish()


# ---------------------------------------------------------------------------------------------------------
# the checked mark: a patch looked over, with or without labels
# ---------------------------------------------------------------------------------------------------------
def test_checked_mark_without_labels_persists_and_exports(s):
    p = s.page
    p.wait_for_selector("#strip .dot", timeout=60000)
    first = p.locator("#strip .dot").first
    name = re.match(r"^(\S+)", first.get_attribute("title")).group(1)
    first.click()
    p.wait_for_function("n => document.querySelector('[data-testid=patch-status]').textContent.startsWith(n + ' · ') "
                        "&& / · EPSG:/.test(document.querySelector('[data-testid=patch-status]').textContent)", arg=name, timeout=60000)
    dot = p.locator(f"[data-testid=strip-dot-{name}]")
    assert "checked" not in dot.get_attribute("class") and "done" not in dot.get_attribute("class")
    p.evaluate("document.activeElement && document.activeElement.blur()")
    p.keyboard.press("y")                                                          # no label needed
    p.wait_for_function("n => document.querySelector(`[data-testid=strip-dot-${n}]`).classList.contains('checked')", arg=name)
    assert dot.text_content() == "\u2713" and "done" not in dot.get_attribute("class")
    assert "1 checked" in p.locator("[data-testid=counts]").text_content()
    stored = p.evaluate("Object.keys(localStorage).filter(k => k.startsWith('labeller:checked:v1:')).map(k => JSON.parse(localStorage[k]))")
    rec = [r for st in stored for r in st.values() if r["patch"] == name]
    assert rec and rec[0]["labels_at_check"] == 0
    with p.expect_download() as dl:
        p.locator("[data-testid=export-checked]").click()
    text = Path(dl.value.path()).read_text()
    assert text.splitlines()[0] == "campaign,patch_id,block,run,expert_id,labeller,checked_at,labels_at_check"
    assert f",{name}," in text and text.strip().endswith(",0")
    # the button clears it again
    p.locator("[data-testid=mark-checked]").click()
    p.wait_for_function("n => !document.querySelector(`[data-testid=strip-dot-${n}]`).classList.contains('checked')", arg=name)
    assert "0 checked" in p.locator("[data-testid=counts]").text_content()


def test_class_definitions_link(s):
    """the LUCAS cribsheet, linked as the deployed app's `#legend-crib` (CRIBSHEET_URL, app/js/app.js 139-140)"""
    a = s.page.locator("[data-testid=cribsheet-link]")
    a.wait_for(timeout=30000)
    app_js = (Path(__file__).parent.parent / "app" / "js" / "app.js").read_text()
    default = re.search(r"\|\|\s*'(https://docs\.google\.com/document/[^']+)'", app_js).group(1)
    assert a.get_attribute("href") == default and a.get_attribute("target") == "_blank"
    assert "noopener" in a.get_attribute("rel") and a.is_visible()
