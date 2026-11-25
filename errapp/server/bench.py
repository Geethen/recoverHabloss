"""errapp M0 latency measurements -> errapp/server/BENCH.md.

    /home/geethen.singh/.pixi/envs/geo/bin/python -m errapp.server.bench [--skip-fit]

Runs the real aiohttp app in-process over loopback. Tiles are chosen cold: a fresh
tile cache and (unless --keep-raw) a fresh raw-block cache directory are used."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import statistics as st
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

# (label, lon, lat)
PLACES = [("Oslo", 10.75, 59.92), ("Bergen", 5.33, 60.39), ("Tromso", 18.96, 69.65),
          ("Trondheim", 10.40, 63.43), ("Denver", -105.0, 39.7), ("Kenya", 36.82, -1.29),
          ("Altiplano", -67.73, -16.20)]


async def main(a):
    from aiohttp.test_utils import TestClient, TestServer
    from . import model_store
    from .app import make_app
    from .engine import Engine
    from . import tiles as T

    res = {}
    root = Path(os.environ.get("ERRAPP_LOCAL", "/var/tmp/errapp"))
    if not a.skip_fit:
        d = root / "models" / "bench_fit"
        shutil.rmtree(d, ignore_errors=True)
        man, dt = model_store.fit_and_save(d)
        res["fit_s"] = dt
        res["fit_pickle_mb"] = (d / "ensemble.pkl").stat().st_size / 1e6
        shutil.rmtree(d, ignore_errors=True)

    # Cold means cold: a throw-away cache root (tiles, raw blocks, headers, index answers) unless
    # --keep-raw. The persisted model is reused through model_dir.
    fresh_root = None
    if not a.keep_raw:
        fresh_root = Path(tempfile.mkdtemp(prefix="bench_", dir=root))
    eng = Engine(prefetch_enabled=True, root=fresh_root or root, model_dir=model_store.model_dir(),
                 precision=a.precision)
    eng.load_model()
    eng.warmup()
    res["load"] = dict(eng.timings_load)
    client = TestClient(TestServer(make_app(eng)))
    await client.start_server()

    async def get(path):
        t = time.perf_counter()
        r = await client.get(path)
        body = await r.read()
        return r.status, body, time.perf_counter() - t, r.headers

    # (c) cold tiles; prefetch is held off while measuring (drained between tiles)
    cold = []
    for name, lon, lat in PLACES:
        t0 = time.perf_counter()
        s, body, dt_at, _ = await get(f"/tile_at?lon={lon}&lat={lat}")
        if s != 200:
            cold.append({"place": name, "error": body.decode()[:120]})
            continue
        info = json.loads(body)
        eng.prefetch_enabled = False
        s, body, dt, h = await get(f"/tile/{info['id']}")
        if s != 200:
            cold.append({"place": name, "id": info["id"], "error": body.decode()[:200]})
            continue
        if h["X-Tile-Cache"] != "miss" or not h["X-Tile-Timings"] or h["X-Tile-Timings"] == "{}":
            raise SystemExit(f"{name}: expected a COLD tile but got cache={h['X-Tile-Cache']}; "
                             "use a fresh cache (omit --keep-raw) or another tile")
        tm = json.loads(h["X-Tile-Timings"])
        cold.append({"place": name, "id": info["id"], "tile_at_s": dt_at, "http_s": dt,
                     "bytes": len(body), **tm})
    res["cold"] = cold
    ok = [c for c in cold if "total_s" in c]

    # (d) cached tile response
    if ok:
        tid = ok[0]["id"]
        ts = []
        for _ in range(20):
            _, body, dt, h = await get(f"/tile/{tid}")
            assert h["X-Tile-Cache"] == "hit"
            ts.append(dt)
        res["cached"] = {"id": tid, "n": 20, "median_s": st.median(ts), "max_s": max(ts),
                         "bytes": len(body)}

    # (e) prefetch overlap: serve one tile, see how fast its 8 neighbours land, then ask for one
    eng.prefetch_enabled = True
    name, lon, lat = PLACES[0] if not a.prefetch_place else next(p for p in PLACES if p[0] == a.prefetch_place)
    pf = {}
    # use a tile NOT in the cold set: shift 3 tiles east
    s, body, _, _ = await get(f"/tile_at?lon={lon + 0.5}&lat={lat}")
    info = json.loads(body)
    t0 = time.perf_counter()
    s, body, dt, h = await get(f"/tile/{info['id']}")
    pf["centre_tile_s"] = dt
    centre = T.parse_tile_id(info["id"])
    nbs = await eng.neighbour_tiles(centre)
    pf["n_neighbours"] = len(nbs)
    # a user pans to the east neighbour after `think` seconds
    await asyncio.sleep(a.think)
    east = next(n for n in nbs if (n.by, n.bx) == (centre.by, centre.bx + 1)) if any(
        (n.by, n.bx) == (centre.by, centre.bx + 1) for n in nbs) else nbs[0]
    pf["state_at_request"] = eng.status(east)
    s, body, dt, h = await get(f"/tile/{east.id}")
    pf["neighbour_request_s"] = dt
    pf["neighbour_was_cache_hit"] = h["X-Tile-Cache"]
    # wait for the whole ring
    t1 = time.perf_counter()
    while any(eng.status(n) in ("queued", "running") for n in nbs) and time.perf_counter() - t1 < 120:
        await asyncio.sleep(0.5)
    pf["ring_done_after_centre_s"] = time.perf_counter() - t0
    pf["ring_status"] = [eng.status(n) for n in nbs]
    pf["ring_job_totals_s"] = [round(eng.jobs[n.id].timings.get("total_s", -1), 2) for n in nbs
                               if n.id in eng.jobs]
    res["prefetch"] = pf
    await client.close()
    await eng.close()
    if fresh_root is not None:
        shutil.rmtree(fresh_root, ignore_errors=True)

    res["precision"] = eng.precision
    out = REPO / "errapp" / "server" / f"bench_results_{eng.precision}.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-fit", action="store_true")
    ap.add_argument("--keep-raw", action="store_true",
                    help="reuse the existing caches (tiles will then likely be hits and the run fails)")
    ap.add_argument("--precision", default=None, choices=["fp32", "fp16"])
    ap.add_argument("--think", type=float, default=15.0)
    ap.add_argument("--prefetch-place", default=None)
    asyncio.run(main(ap.parse_args()))
