"""Benchmark: one-year vs 2018 + difference features (Similarity, Clusters, Classifier) and the Change mode.

Headless Chromium, WebGPU and the GPU off (the CPU/WebAssembly backend, as the user's browser runs), the Oslo default
view, a COLD cache for every run (a fresh browser context: no HTTP cache, no ONNX model cache). Protocol per run:

 1. load the page, switch to RGB (the app opens in Similarity), wait until the view has all its tiles and is idle;
 2. t0 = the click that picks the arm's mode (and its feature set); counters reset;
 3. measure until every visible tile is rendered with the arm's model (all resident tiles carry its result), the
    analysis is idle and the tile count is stable for two polls. Classifier: after the tiles are in, one positive and one
    negative example are clicked (that is the arm's input), and the time to the classified tiles is the end point.

Reported per arm, median and range over the repeats: time to rendered (s) from t0; tiles resident; zarr chunk requests
and MB transferred from t0 (the incremental cost of switching to the arm on top of the default RGB view; the
one-year arms reuse the tiles the RGB view already holds, so they download nothing); MB transferred from navigation
(the whole cold run); and the per-tile model time in ms (the panel's "Last pass" figure: sum of the model runs over
their count), plus the first-session cost (ONNX Runtime + the arm's graph).

    python tests/bench_labeller_step3.py [--repeats 3] [--out bench.json]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from playwright.sync_api import sync_playwright  # noqa: E402
from test_labeller_step2_web import _free_port  # noqa: E402

NODE = shutil.which("node")
NM = Path(os.environ.get("LABELLER_NODE_MODULES") or Path.home() / ".cache" / "labeller-node" / "node_modules")
VITE = NM / "vite" / "bin" / "vite.js"
APP = ROOT / "labeller"

ARMS = [  # (name, mode, feature, expected model)
    ("similarity, one year", "Similarity", "One year", "similarity"),
    ("similarity, 2018+diff", "Similarity", "2018 + difference", "similarity"),
    ("clusters, one year", "Clusters", "One year", "clusters"),
    ("clusters, 2018+diff", "Clusters", "2018 + difference", "clusters"),
    ("classifier, one year", "Classifier", "One year", "classifier"),
    ("classifier, 2018+diff", "Classifier", "2018 + difference", "classifier"),
    ("change", "Change", None, "change"),
]
ZARR_HOSTS = ("s3.us-west-2.amazonaws.com", "data.source.coop")

STATE = """(() => { const b = window.__labellerBench, a = window.__labellerAnalysis; if (!b || !a) return null;
  const tiles = a.residentTiles(); const model = %(model)r, pair = %(pair)s;
  return { tiles: tiles.length, busy: b.status.busy, runs: b.status.runCount, runMs: b.status.runMsTotal, err: b.status.error,
           ready: tiles.length > 0 && tiles.every(t => t.result && t.result.model === model && (!pair || t.embeddings2)),
           pairTiles: tiles.every(t => !pair || t.embeddings2), first: b.status.firstSessionMs, last: b.status.lastPass }; })()"""


def build_and_serve():
    out = Path(os.environ.get("TMPDIR", "/tmp")) / f"bench-dist-{os.getpid()}"
    cache = Path(os.environ.get("TMPDIR", "/tmp")) / f"bench-cache-{os.getpid()}"
    env = dict(os.environ, LABELLER_VITE_CACHE=str(cache))
    b = subprocess.run([NODE, str(VITE), "build", "--outDir", str(out), "--emptyOutDir"], cwd=APP, capture_output=True, text=True, env=env)
    assert b.returncode == 0, b.stderr[-2000:]
    port = _free_port()
    proc = subprocess.Popen([NODE, str(VITE), "preview", "--host", "127.0.0.1", "--outDir", str(out)], cwd=APP,
                            env=dict(env, LABELLER_PORT=str(port)), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    time.sleep(3)
    return proc, f"http://127.0.0.1:{port}/", out, cache


def run_arm(browser, url, arm):
    name, mode, feature, model = arm
    pair = "true" if (feature == "2018 + difference" or mode == "Change") else "false"
    ctx = browser.new_context(viewport={"width": 1500, "height": 900})          # fresh context = cold cache
    p = ctx.new_page()
    errors = []
    p.on("pageerror", lambda e: errors.append(str(e)))
    zarr = {"n": 0, "bytes": 0, "n0": 0, "bytes0": 0}
    state = {"t0": None}

    def on_finished(req):
        if not any(h in req.url for h in ZARR_HOSTS) or "/embeddings/" not in req.url:
            return
        sz = req.sizes()
        total = sz["responseBodySize"] + sz["responseHeadersSize"]
        zarr["n"] += 1
        zarr["bytes"] += total
        if state["t0"] is not None:
            zarr["n0"] += 1
            zarr["bytes0"] += total
    p.on("requestfinished", on_finished)
    p.goto(url)
    p.wait_for_function("window.__labellerBench && window.__labellerAnalysis", timeout=60000)
    # the app opens in Similarity mode (one year): start from the plain RGB view, so no arm begins already rendered
    p.get_by_text("RGB", exact=True).first.click()
    # 1. the default RGB view settles: tiles in and stable
    last, stable = None, 0
    t_nav = time.time()
    while stable < 4:
        time.sleep(0.5)
        st = p.evaluate(STATE % dict(model="__none__", pair="false"))
        key = (st["tiles"], st["busy"]) if st else None
        stable = stable + 1 if key == last and st and st["tiles"] > 0 and not st["busy"] else 0
        last = key
        assert time.time() - t_nav < 180, "the RGB view never settled"
    base_tiles = st["tiles"]
    # 2. t0
    p.locator("#ov-embed").uncheck(force=True) if False else None
    zarr["n0"] = zarr["bytes0"] = 0
    runs0, ms0 = st["runs"], st["runMs"]
    t0 = time.time()
    state["t0"] = t0
    p.get_by_text(mode, exact=True).first.click()
    if feature and mode != "Change":
        p.get_by_text(feature, exact=True).first.click()
    # 3. rendered
    clicked = False
    good, t_done, t_tiles = 0, None, None
    while True:
        time.sleep(0.25)
        st = p.evaluate(STATE % dict(model=model, pair=pair))
        now = time.time() - t0
        assert now < 420, f"{name}: not rendered after 7 min"
        if st is None:
            continue
        if st["err"]:
            errors.append(st["err"])
        if mode == "Classifier" and not clicked and st["tiles"] >= base_tiles and st["pairTiles"] and not st["busy"]:
            t_tiles = now
            p.mouse.click(500, 300)                                   # a positive example
            time.sleep(0.4)
            p.keyboard.down("Shift"); p.mouse.click(600, 560); p.keyboard.up("Shift")      # a negative one
            clicked = True
            continue
        if mode == "Classifier" and not clicked:
            continue
        if st["ready"] and not st["busy"] and st["tiles"] >= base_tiles:
            good += 1
            if good == 1:
                t_done = now
            if good >= 3:
                break
        else:
            good, t_done = 0, None
    time.sleep(0.5)
    st = p.evaluate(STATE % dict(model=model, pair=pair))
    runs, ms = st["runs"] - runs0, st["runMs"] - ms0
    res = dict(arm=name, t_render_s=round(t_done, 2), t_tiles_s=None if t_tiles is None else round(t_tiles, 2), tiles=st["tiles"],
               chunk_requests=zarr["n0"], mb=round(zarr["bytes0"] / 1e6, 2), chunk_requests_total=zarr["n"], mb_total=round(zarr["bytes"] / 1e6, 2),
               model_runs=runs, per_tile_ms=round(ms / max(1, runs), 1), first_session_ms=None if st["first"] is None else round(st["first"]),
               last_pass=st["last"], errors=errors[:2])
    ctx.close()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="bench_step3.json")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    proc, url, out, cache = build_and_serve()
    results = []
    try:
        with sync_playwright() as pw:
            b = pw.chromium.launch(args=["--disable-gpu", "--disable-features=WebGPU", "--use-angle=swiftshader",
                                         "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            for arm in ARMS:
                if a.only and a.only not in arm[0]:
                    continue
                for r in range(a.repeats):
                    res = run_arm(b, url, arm)
                    res["repeat"] = r
                    results.append(res)
                    print(json.dumps(res), flush=True)
                    Path(a.out).write_text(json.dumps(results, indent=1))
            b.close()
    finally:
        proc.terminate()
        shutil.rmtree(out, ignore_errors=True)
        shutil.rmtree(cache, ignore_errors=True)
    # table
    print("\n| arm | time to rendered s (median, range) | chunk requests | MB from t0 | MB from navigation | per-tile model ms | first session ms |")
    print("|---|---|---|---|---|---|---|")
    fmt = lambda xs, nd=1: f"{statistics.median(xs):.{nd}f} ({min(xs):.{nd}f}-{max(xs):.{nd}f})"
    for arm in ARMS:
        rs = [r for r in results if r["arm"] == arm[0]]
        if not rs:
            continue
        print(f"| {arm[0]} | {fmt([r['t_render_s'] for r in rs])} | {fmt([r['chunk_requests'] for r in rs], 0)} | {fmt([r['mb'] for r in rs])} | "
              f"{fmt([r['mb_total'] for r in rs])} | {fmt([r['per_tile_ms'] for r in rs])} | {fmt([r['first_session_ms'] or 0 for r in rs], 0)} |")


if __name__ == "__main__":
    main()
