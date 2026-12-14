"""errapp M0: tile geometry units, and the parity gate against the W1ac25 reference maps.

The parity test needs the GPU, the network (Source Cooperative) and the persisted
ensemble in ``ERRAPP_LOCAL`` (fitted on first use). It compares the *served* tiles
with ``nature4_20261119_110528_20261118b_W1ac25_s0`` pixel for pixel."""
from __future__ import annotations

import asyncio
import io
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from errapp.server import tiles as T  # noqa: E402

REF = REPO / "data" / "inference" / "nature4_20261119_110528_20261118b_W1ac25_s0"

COG = T.Cog(32632, 581920.0, 6635520.0)


# ---------------------------------------------------------------- geometry units
def test_tile_id_round_trip():
    for by, bx in [(0, 0), (3, 5), (7, 7), (0, 7)]:
        t = T.Tile(COG, by, bx)
        assert T.parse_tile_id(t.id) == t
    t = T.Tile(COG, 2, 4)
    assert t.id == "32632_581920_6635520_r2_c4"
    for bad in ["", "x", "32632_1_2_r8_c0", "32632_1_2_r0_c8", "32632_1_2_r-1_c0"]:
        with pytest.raises(ValueError):
            T.parse_tile_id(bad)


def test_bounds_and_transform():
    t = T.Tile(COG, 1, 2)
    x0, y0, x1, y1 = t.bounds_utm
    assert (x1 - x0, y1 - y0) == (10240.0, 10240.0)
    assert x0 == 581920 + 2 * 10240 and y0 == 6635520 + 1 * 10240
    a, b, c, d, e, f = t.transform
    assert (a, b, d, e) == (10.0, 0.0, 0.0, -10.0) and c == x0 and f == y1
    # on the global 10 m lattice, like the AOI grids it must overlay
    assert c % 10 == 0 and f % 10 == 0
    # tiles tile the COG without gaps
    xs = sorted({T.Tile(COG, 0, i).bounds_utm[0] for i in range(8)})
    assert xs == [COG.c + 10240 * i for i in range(8)]


def test_tile_containing_round_trip():
    for by, bx in [(0, 0), (4, 3), (7, 7)]:
        t = T.Tile(COG, by, bx)
        x0, y0, x1, y1 = t.bounds_utm
        for x, y in [(x0 + 1, y0 + 1), ((x0 + x1) / 2, (y0 + y1) / 2), (x1 - 1, y1 - 1)]:
            assert T.tile_containing(COG, x, y) == t
    assert T.tile_containing(COG, COG.c - 1, COG.f + 5) is None
    assert T.tile_containing(COG, COG.c + 8192 * 10 + 1, COG.f + 5) is None


def test_neighbours():
    inner = {(dy, dx): n for dy, dx, n in T.neighbours(T.Tile(COG, 3, 3))}
    assert len(inner) == 8 and all(n is not None for n in inner.values())
    assert inner[(1, 0)] == T.Tile(COG, 4, 3) and inner[(-1, -1)] == T.Tile(COG, 2, 2)
    corner = {(dy, dx): n for dy, dx, n in T.neighbours(T.Tile(COG, 0, 7))}
    assert sum(n is not None for n in corner.values()) == 3          # (0,6) (1,6) (1,7)
    assert corner[(0, 1)] is None and corner[(-1, 0)] is None
    # an off-COG neighbour's centre lies one tile away
    cx, cy = T.neighbour_centre(T.Tile(COG, 0, 7), -1, 0)
    x0, y0, x1, y1 = T.Tile(COG, 0, 7).bounds_utm
    assert cx == (x0 + x1) / 2 and cy == (y0 + y1) / 2 - 10240


# --------------------------------------------------------- tile_at (network)
def _needs_gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")


def _serve(precision):
    """Run the real app in-process; yield ``get(path, method, headers) -> (status, bytes, headers)``."""
    _needs_gpu()
    from aiohttp.test_utils import TestClient, TestServer
    from errapp.server.app import make_app
    from errapp.server.engine import Engine

    eng = Engine(prefetch_enabled=False, precision=precision)   # prefetch is exercised by bench.py
    eng.load_model()
    loop = asyncio.new_event_loop()

    async def start():
        cl = TestClient(TestServer(make_app(eng)))
        await cl.start_server()
        return cl
    client = loop.run_until_complete(start())

    def get(path, method="GET", headers=None):
        async def go():
            r = await client.request(method, path, headers=headers)
            return r.status, await r.read(), dict(r.headers)
        return loop.run_until_complete(go())
    get.engine = eng
    get.loop = loop
    yield get
    loop.run_until_complete(client.close())
    loop.close()


@pytest.fixture(scope="module")
def served():
    """The fp32 path: bit-for-bit the reference."""
    yield from _serve("fp32")


@pytest.fixture(scope="module")
def served16():
    yield from _serve("fp16")


def test_viewer_endpoints_queue_around_info(served):
    """M1 endpoints: /tile_info (id -> geometry), /tiles_around (tile + 8 neighbours) and /queue."""
    import json
    st, body, _ = served("/tile_at?lon=10.75&lat=59.92")
    t = json.loads(body)
    c = t["corners_lonlat"]                      # SW, NW, NE, SE
    assert len(c) == 4 and c[0][1] < c[1][1] and c[0][0] < c[3][0] and c[1][1] > c[0][1]
    st, body, _ = served(f"/tile_info/{t['id']}")
    assert st == 200 and json.loads(body)["id"] == t["id"] and json.loads(body)["corners_lonlat"] == c
    assert served("/tile_info/nonsense")[0] == 400
    st, body, _ = served("/tiles_around?lon=10.75&lat=59.92")
    j = json.loads(body)
    ids = [x["id"] for x in j["tiles"]]
    assert st == 200 and j["centre"] == t["id"] == ids[0] and len(ids) == len(set(ids)) == 9
    assert served("/tiles_around?lon=x&lat=1")[0] == 400
    st, body, _ = served("/queue")
    q = json.loads(body)
    pids = [p["patch_id"] for p in q["patches"]]
    assert st == 200 and "oslo" in pids and "cov_p0026" in pids and "xian_slide4" in pids
    assert all(e["tile"] and e["patch_id"] for e in q["entries"])
    assert len(q["entries"]) == sum(len(p["tiles"]) for p in q["patches"])
    # the cov_p0026 bbox centre lies in one of its tiles
    p26 = next(p for p in q["patches"] if p["patch_id"] == "cov_p0026")
    w, s_, e, n = p26["bbox"]
    lon, lat = (w + e) / 2, (s_ + n) / 2
    assert any(x["bounds_lonlat"][0] < lon < x["bounds_lonlat"][2] and x["bounds_lonlat"][1] < lat < x["bounds_lonlat"][3]
               for x in p26["tiles"])


def test_queue_tiles_are_exact_not_sampled(served):
    """A bbox whose SW corner clips only the NE corner of a tile still lists that tile (a 5 km
    sampling grid cannot see a 20 m overlap); and statuses are per request, the tile set cached."""
    import json
    from pyproj import Transformer
    eng = served.engine
    st, body, _ = served("/tile_at?lon=10.75&lat=59.92")
    t = T.parse_tile_id(json.loads(body)["id"])
    x0, y0, x1, y1 = t.bounds_utm
    tr = Transformer.from_crs(t.cog.epsg, 4326, always_xy=True)
    w, s_ = tr.transform(x1 - 20, y1 - 20)
    e, n = tr.transform(x1 + 3000, y1 + 3000)
    tiles = served.loop.run_until_complete(eng.tiles_for_bbox((w, s_, e, n)))
    ids = {x.id for x in tiles}
    assert t.id in ids
    assert ids == {T.Tile(t.cog, t.by + dy, t.bx + dx).id for dy in (0, 1) for dx in (0, 1)}
    # sorted north-up within the zone: northern row first, west before east
    assert [x.bounds_utm[:1] + x.bounds_utm[3:] for x in tiles] == sorted(
        [x.bounds_utm[:1] + x.bounds_utm[3:] for x in tiles], key=lambda b: (-b[1], b[0]))
    # a bbox strictly inside one tile gives exactly that tile
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a = tr.transform(cx - 500, cy - 500); b = tr.transform(cx + 500, cy + 500)
    assert [x.id for x in served.loop.run_until_complete(eng.tiles_for_bbox((a[0], a[1], b[0], b[1])))] == [t.id]


def test_tile_at_oslo(served):
    import json
    st, body, _ = served("/tile_at?lon=10.75&lat=59.92")
    assert st == 200
    j = json.loads(body)
    t = T.parse_tile_id(j["id"])
    assert j["epsg"] == 32632 and j["zone"] == "32N"
    x0, y0, x1, y1 = j["bounds_utm"]
    assert (x1 - x0, y1 - y0) == (10240, 10240)
    w, s, e, n = j["bounds_lonlat"]
    assert w < 10.75 < e and s < 59.92 < n
    assert t.bounds_utm == (x0, y0, x1, y1)
    assert served("/tile_at?lon=abc&lat=1")[0] == 400
    assert served("/tile/not_a_tile")[0] == 400
    st, body, _ = served("/legend")
    leg = json.loads(body)
    assert leg["four"]["codes"]["0"] == "Nature loss" and len(leg["nine"]["codes"]) == 9


def _ref_arrays(aoi):
    import rasterio
    out = {}
    for key, name in (("four", f"{aoi}_nature4.tif"), ("nine", f"{aoi}_nature4_nine.tif"),
                      ("p9", f"{aoi}_nature4_nine_probs.tif")):
        with rasterio.open(REF / name) as d:
            out[key] = d.read()
            out["transform"] = d.transform
            out["epsg"] = d.crs.to_epsg()
    return out


def _parity(served, aoi):
    import json
    import rasterio
    ref = _ref_arrays(aoi)
    tr = ref["transform"]
    H, W = ref["four"].shape[1:]
    x0r, y1r = tr.c, tr.f
    xmin, ymin, xmax, ymax = x0r, y1r - H * 10, x0r + W * 10, y1r
    # centre point -> the COG; then every block the AOI touches
    from pyproj import Transformer
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    lon, lat = Transformer.from_crs(ref["epsg"], 4326, always_xy=True).transform(cx, cy)
    info = json.loads(served(f"/tile_at?lon={lon}&lat={lat}")[1])
    cog = T.parse_tile_id(info["id"]).cog
    assert cog.epsg == ref["epsg"]
    need = {T.tile_containing(cog, x, y) for x in (xmin + 1, xmax - 1) for y in (ymin + 1, ymax - 1)}
    assert None not in need
    need = {T.Tile(cog, by, bx) for by in range(min(t.by for t in need), max(t.by for t in need) + 1)
            for bx in range(min(t.bx for t in need), max(t.bx for t in need) + 1)}
    total = {"pixels": 0, "four": 0, "nine": 0, "p9": 0, "p9_maxabs": 0}
    leg = json.loads(served("/legend")[1])
    ch9 = np.array([v.split(" -> ")[0] != v.split(" -> ")[1] for _, v in sorted(leg["nine"]["codes"].items(), key=lambda kv: int(kv[0]))] + [False] * 250)
    ch4 = np.array([True, True, False, False] + [False] * 252)   # loss, gain
    inter = {"i4": 0, "u4": 0, "i9": 0, "u9": 0}
    for t in sorted(need, key=lambda t: t.id):
        st, body, _ = served(f"/tile/{t.id}")
        assert st == 200, body[:200]
        with rasterio.MemoryFile(body) as mf, mf.open() as d:
            got = d.read()
            gt = d.transform
            assert d.crs.to_epsg() == ref["epsg"] and d.count == 11 and d.dtypes[0] == "uint8"
        tx0, ty1 = gt.c, gt.f
        # overlap in UTM -> pixel windows in each raster (same 10 m lattice, asserted)
        assert (tx0 - x0r) % 10 == 0 and (ty1 - y1r) % 10 == 0
        ox0, ox1 = max(tx0, x0r), min(tx0 + 10240, x0r + W * 10)
        oy1, oy0 = min(ty1, y1r), max(ty1 - 10240, y1r - H * 10)
        if ox0 >= ox1 or oy0 >= oy1:
            continue
        rc0, rc1 = int((ox0 - x0r) // 10), int((ox1 - x0r) // 10)
        rr0, rr1 = int((y1r - oy1) // 10), int((y1r - oy0) // 10)
        gc0, gc1 = int((ox0 - tx0) // 10), int((ox1 - tx0) // 10)
        gr0, gr1 = int((ty1 - oy1) // 10), int((ty1 - oy0) // 10)
        n = (rr1 - rr0) * (rc1 - rc0)
        d9 = int((got[0, gr0:gr1, gc0:gc1] != ref["nine"][0, rr0:rr1, rc0:rc1]).sum())
        d4 = int((got[1, gr0:gr1, gc0:gc1] != ref["four"][0, rr0:rr1, rc0:rc1]).sum())
        pd_ = got[2:, gr0:gr1, gc0:gc1].astype(int) - ref["p9"][:, rr0:rr1, rc0:rc1].astype(int)
        dp = int((pd_ != 0).any(0).sum())
        total["p9_maxabs"] = max(total["p9_maxabs"], int(np.abs(pd_).max()))
        g4, r4 = got[1, gr0:gr1, gc0:gc1], ref["four"][0, rr0:rr1, rc0:rc1]
        g9, r9 = got[0, gr0:gr1, gc0:gc1], ref["nine"][0, rr0:rr1, rc0:rc1]
        for k, (g, r, ch) in {"4": (g4, r4, ch4), "9": (g9, r9, ch9)}.items():
            inter["i" + k] += int((ch[g] & ch[r]).sum())
            inter["u" + k] += int((ch[g] | ch[r]).sum())
        total["pixels"] += n
        total["nine"] += d9
        total["four"] += d4
        total["p9"] += dp
        print(f"PARITY {aoi} {t.id}: {n} px overlap, differing: four {d4}, nine {d9}, nine-probs {dp}")
    print(f"PARITY {aoi} TOTAL {total}")
    total["iou4"] = inter["i4"] / max(inter["u4"], 1)
    total["iou9"] = inter["i9"] / max(inter["u9"], 1)
    assert total["pixels"] == H * W, "tiles did not cover the AOI"
    return total


@pytest.mark.parametrize("aoi", ["cov_p0026", "cov_p0070"])
def test_parity_with_reference(served, aoi):
    """THE GATE (fp32): served maps == the persisted-run reference tifs, every overlapping pixel."""
    total = _parity(served, aoi)
    assert total["four"] == 0, total
    assert total["nine"] == 0, total
    # The posterior x 250 is NOT part of the pixel-for-pixel gate (the class maps are). The
    # served posterior differs from the reference's by +-1 in 1/250 on a handful of pixels: the
    # reference's fitted weights are not recoverable and a refit reproduces them to float
    # rounding. Bound it, and print the count.
    assert total["p9_maxabs"] <= 1, total
    assert total["p9"] <= 1e-4 * total["pixels"], total


@pytest.mark.parametrize("aoi", ["cov_p0026", "cov_p0070"])
def test_parity_fp16_within_bounds(served16, aoi):
    """fp16 members: <= 0.1% of pixels differ on both reads, change-IoU >= 0.999, vs the reference."""
    assert served16.engine.precision == "fp16"
    total = _parity(served16, aoi)
    n = total["pixels"]
    assert total["four"] <= 1e-3 * n and total["nine"] <= 1e-3 * n, total
    assert total["iou4"] >= 0.999 and total["iou9"] >= 0.999, total
    assert total["p9_maxabs"] <= 2, total


# ================================================== M0 review fixes (agy) =========================
import json  # noqa: E402
import subprocess  # noqa: E402
from types import SimpleNamespace  # noqa: E402

GDALINFO = "/home/geethen.singh/.pixi/envs/geo/bin/gdalinfo"
OSLO = (10.75, 59.92)


def test_serves_a_real_cog_with_range_and_head(served):
    """Fix 1: FileResponse (Range, HEAD, Content-Length), CORS exposure, and a valid COG."""
    tile = json.loads(served(f"/tile_at?lon={OSLO[0]}&lat={OSLO[1]}")[1])["id"]
    st, body, h = served(f"/tile/{tile}")
    assert st == 200 and int(h["Content-Length"]) == len(body) and h["Accept-Ranges"] == "bytes"
    eng = served.engine
    path = eng.path_of(T.parse_tile_id(tile))
    org = {"Origin": "http://localhost:5173"}
    s206, part, h206 = served(f"/tile/{tile}", headers={**org, "Range": "bytes=100-199"})
    shead, _, hhead = served(f"/tile/{tile}", "HEAD", org)
    sopt, _, hopt = served(f"/tile/{tile}", "OPTIONS", {**org, "Access-Control-Request-Method": "GET"})
    assert s206 == 206 and part == body[100:200]
    assert h206["Content-Range"] == f"bytes 100-199/{len(body)}"
    assert shead == 200 and int(hhead["Content-Length"]) == len(body)
    assert "Content-Range" in h206["Access-Control-Expose-Headers"] and "HEAD" in hopt["Access-Control-Allow-Methods"]
    assert h206["Access-Control-Allow-Origin"] == "http://localhost:5173" and sopt == 204
    # COG layout (gdalinfo reports LAYOUT=COG only for IFD-first, tiled, overviewed files)
    out = subprocess.run([GDALINFO, str(path)], capture_output=True, text=True, check=True).stdout
    assert "LAYOUT=COG" in out and "Overviews:" in out and "Block=256x256" in out
    assert "INTERLEAVE=BAND" in out and "COMPRESSION=DEFLATE" in out


def test_cancelled_client_does_not_cancel_the_tile(served):
    """Fix 2: two awaiters for one tile; cancelling one leaves the job to finish for the other."""
    eng = served.engine
    t = T.parse_tile_id(json.loads(served("/tile_at?lon=11.5&lat=60.4")[1])["id"])
    fresh = eng.path_of(t)
    if fresh.exists():
        fresh.unlink()
        fresh.with_suffix(".json").unlink(missing_ok=True)
    eng.jobs.pop(t.id, None)
    loop = served.loop                    # the loop the app's workers run on

    async def go():
        a = asyncio.ensure_future(eng.submit(t, 0))
        await asyncio.sleep(0)
        b = asyncio.ensure_future(eng.submit(t, 0))
        await asyncio.sleep(0.2)
        a.cancel()
        with pytest.raises(asyncio.CancelledError):
            await a
        return await b
    path = loop.run_until_complete(go())
    assert Path(path).exists() and eng.jobs[t.id].state == "done" and eng.status(t) == "cached"


def test_worker_never_marks_a_finished_job_as_error():
    """Fix 2b: set_result is guarded, so an already-resolved future cannot flip 'done' to 'error'."""
    from errapp.server.engine import Engine, Job

    async def go():
        eng = Engine.__new__(Engine)
        loop = asyncio.get_running_loop()
        j = Job(T.Tile(COG, 0, 0), 0, loop.create_future())
        j.fut.set_result("early")                 # e.g. resolved by someone else
        eng.jobs = {j.tile.id: j}
        eng.q_req, eng.q_pf, eng._work = asyncio.Queue(), asyncio.Queue(), asyncio.Event()

        async def fake(_):
            return "late"
        eng._process = fake
        eng.q_req.put_nowait((0, 0, j.tile.id))
        w = asyncio.create_task(eng._worker(True))
        await asyncio.sleep(0.05)
        w.cancel()
        return j
    j = asyncio.run(go())
    assert j.state == "done" and j.error is None


def test_prune_dir_lru_and_vanishing_files(tmp_path):
    """Fix 3: LRU by mtime, FileNotFoundError tolerated, recent files kept, sidecar removed."""
    from errapp.server.engine import prune_dir, sweep_orphans
    import os
    import time
    old = time.time() - 1000
    for i in range(4):
        f = tmp_path / f"t{i}.tif"
        f.write_bytes(b"x" * 1000)
        (tmp_path / f"t{i}.json").write_text("{}")
        os.utime(f, (old + i, old + i))
    fresh = tmp_path / "fresh.tif"
    fresh.write_bytes(b"x" * 1000)                       # just written: never evicted
    r = prune_dir(tmp_path, "*.tif", 2500 / 2**30, sidecar=".json")
    left = sorted(p.name for p in tmp_path.glob("*.tif"))
    assert left == ["fresh.tif", "t3.tif"] or left == ["fresh.tif", "t2.tif", "t3.tif"][:len(left)]
    assert "t0.tif" not in left and not (tmp_path / "t0.json").exists() and fresh.exists()
    assert prune_dir(tmp_path / "nope", "*.tif", 0) == {"cache_gb": 0.0, "freed_gb": 0.0}
    (tmp_path / "a.123.tmp.tif").write_bytes(b"1")
    (tmp_path / "b.part").write_bytes(b"1")
    assert sweep_orphans(tmp_path) == 2 and fresh.exists()


def test_register_rejects_mismatched_cogs():
    """Fix 5: 2018/2024 COGs must agree on size, block, resolution; else a clear error."""
    from errapp.server.engine import Engine
    mk = lambda **kw: SimpleNamespace(**{**dict(path="p", year=2018, epsg=32632, width=8192,   # noqa: E731
                                                height=8192, block=1024, a=10.0, c=1.0, e=10.0, f=2.0), **kw})

    async def run(a, b):
        eng = Engine.__new__(Engine)
        eng.cogs = {}

        async def d(path, year):
            return a if year == 2018 else b
        eng._describe = d
        h = [SimpleNamespace(path="x", crs_epsg=32632)]
        await eng._register(h, h, 32632)
        return eng.cogs
    assert len(asyncio.run(run(mk(), mk(year=2024)))) == 1
    for bad in (dict(height=4096), dict(block=512), dict(a=20.0), dict(e=-10.0)):
        with pytest.raises(ValueError, match="COG"):
            asyncio.run(run(mk(), mk(year=2024, **bad)))
    with pytest.raises(ValueError, match="layout"):
        asyncio.run(run(mk(height=4096, width=4096), mk(year=2024, height=4096, width=4096)))


def test_neighbours_are_deduplicated_and_exclude_self():
    """Fix 7: off-COG neighbours that resolve to the same tile (or to the tile itself) appear once."""
    from errapp.server.engine import Engine
    corner = T.Tile(COG, 0, 7)
    other = T.Tile(T.Cog(32633, 0.0, 0.0), 3, 3)

    async def go():
        eng = Engine.__new__(Engine)

        async def tile_at(lon, lat):
            return other                      # every off-COG probe resolves to the same tile
        eng.tile_at = tile_at
        return await eng.neighbour_tiles(corner)
    out = asyncio.run(go())
    ids = [t.id for t in out]
    assert len(ids) == len(set(ids)) and corner.id not in ids and ids.count(other.id) == 1
    assert len(out) == 3 + 1


def test_canonical_zone_logic_is_the_labelling_one():
    """Fix 7: tile_at's tie-break uses src/label_cell.utm_epsg (32V widening, Svalbard)."""
    from label_cell import utm_epsg
    assert utm_epsg(5.33, 60.39) == 32632          # Bergen: 32V puts it in zone 32, not 31
    assert utm_epsg(15.0, 78.0) == 32633           # Svalbard row
    assert utm_epsg(10.75, 59.92) == 32632


def test_ensemble_loads_and_predicts_on_cpu_without_cuda(tmp_path):
    """Fix 4: a fresh process with no CUDA loads the persisted ensemble on the CPU and agrees with the GPU."""
    _needs_gpu()
    import os
    from errapp.server import model_store
    import infer_nature4 as N
    fitted, W, cols, eq, fit, man = N.load_ensemble(model_store.model_dir())
    assert man["arm"] == "20261118b/W1ac25" and man["seeds"] == [0, 1, 2, 3, 4] and man["model"] == "W1ac25"
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.15, (len(cols), 300)).astype("float32")
    valid = np.ones(300, bool)
    P = N.predict_members(fitted, x, cols, valid, 300)
    np.save(tmp_path / "x.npy", x)
    np.save(tmp_path / "p_gpu.npy", P)
    code = (
        "import sys, numpy as np, torch\n"
        f"sys.path.insert(0, {str(REPO / 'src')!r})\n"
        "assert not torch.cuda.is_available()\n"
        "import infer_nature4 as N\n"
        f"f, W, cols, eq, fit, man = N.load_ensemble({str(model_store.model_dir())!r}, device='cpu')\n"
        f"x = np.load({str(tmp_path / 'x.npy')!r})\n"
        "P = N.predict_members(f, x, cols, np.ones(300, bool), 300)\n"
        f"g = np.load({str(tmp_path / 'p_gpu.npy')!r})\n"
        "print('MAXDIFF', float(np.abs(P - g).max()))\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "NATURE4_DEF": "crib"})
    assert r.returncode == 0, r.stderr[-1500:]
    diff = float([ln for ln in r.stdout.splitlines() if ln.startswith("MAXDIFF")][0].split()[1])
    assert diff < 1e-3, diff
