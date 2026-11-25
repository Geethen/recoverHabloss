"""Offline tests for inferenceengine.tiles, the stream/WriteBehind plumbing it
relies on, and DeployedEnsemble's compaction. No network, GPU or model weights.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from collections import Counter

import numpy as np
import pytest
import rasterio
import torch

from inferenceengine import tiles as T
from inferenceengine.engine import (SharedBlocks, Stats, WriteBehind, gpu_sink,
                                    stream_items)
from inferenceengine.grid import SourceTile, plan_windows
from inferenceengine.model import DeployedEnsemble

SIZE, BLK, RES = 64, 16, 10
EPSG = 32632
KEYS = [f"2018/32N/h{i}-{i}-0.tiff" for i in range(3)]
MERGED = ["Vegetation -> Vegetation", "Vegetation -> Artificial",
          "Artificial -> Artificial", "Artificial -> Vegetation"]
FINE = [f"c{i} -> c{i}" for i in range(9)]


def origin(i):
    return 400000 + i * 100000, 6600000          # north-up tile: (c, f=top edge)


def mk(path, year, i, e=-RES, epsg=EPSG, c_shift=0):
    c, f = origin(i)
    return SourceTile(path, year, epsg, SIZE, SIZE, BLK, RES, c + c_shift, e,
                      f if e < 0 else f - SIZE * RES)


def val(tile, year, r, c):
    s = int(tile.c // 1000) % 7
    return (r * 5 + c * 3 + s + (year - 2018)) % 50


class FakeReader:
    """describe/read_block over a registry {url: {year: SourceTile}}."""

    def __init__(self, fail_describe=()):
        self.reg: dict[str, SourceTile] = {}
        self.fail = set(fail_describe)
        self.bytes = 0
        self.calls = Counter()

    def add(self, url, tile):
        self.reg[url] = tile

    async def describe(self, url, year):
        await asyncio.sleep(0)
        if any(k in url for k in self.fail):
            raise RuntimeError(f"cannot describe {url}")
        return self.reg[url]

    async def read_block(self, tile, bx, by):
        self.calls[(tile.path, bx, by)] += 1
        await asyncio.sleep(0)
        r = np.arange(by * BLK, (by + 1) * BLK)[:, None]
        c = np.arange(bx * BLK, (bx + 1) * BLK)[None, :]
        s = int(tile.c // 1000) % 7
        blk = np.zeros((64, BLK, BLK), np.int8)
        blk[0] = (r * 5 + c * 3 + s + (tile.year - 2018)) % 50
        return blk


class Hit:
    def __init__(self, path, epsg):
        self.path, self.crs_epsg = path, epsg


class FakeIndex:
    def __init__(self, hits):
        self.hits, self.queries = hits, []

    async def query(self, bbox=None, years=None):
        self.queries.append((bbox, years))
        return list(self.hits)


class FakeEns:
    merged_classes, fine_classes = MERGED, FINE
    group = np.zeros((9, 4))
    device = torch.device("cpu")
    probs = False
    fp16 = False

    def __call__(self, q18, q24):
        a, b = q18[0].long(), q24[0].long()
        m = ((a + b) % 4).to(torch.uint8)
        f = (a % 9).to(torch.uint8)
        return m, f, (m % 2).to(torch.uint8), torch.ones_like(m, dtype=torch.bool)


def build_world(n=3, with_decoys=True):
    reader = FakeReader()
    hits = []
    for i in range(n):
        reader.add(T.BUCKET_URL + KEYS[i], mk(KEYS[i], 2018, i))
        p24 = f"2024/32N/h{i}-{i}-0.tiff"
        reader.add(p24, mk(p24, 2024, i))
        hits.append(Hit(p24, EPSG))
    if with_decoys:
        reader.add("2024/33N/other", mk("2024/33N/other", 2024, 0, epsg=32633))
        hits.append(Hit("2024/33N/other", 32633))
    return reader, FakeIndex(hits)


# ---------------------------------------------------------------- pure helpers

def test_tile_geobox_north_up_and_south_up_agree():
    n = mk("n", 2018, 0, e=-RES)
    s = mk("s", 2018, 0, e=RES)
    gn, gs = T.tile_geobox(n), T.tile_geobox(s)
    assert gn.shape.y == gn.shape.x == SIZE
    assert gn.transform.e == -RES and gn.transform.a == RES
    assert gn.transform.c == n.c and gn.transform.f == n.f
    assert gn.crs.epsg == EPSG
    # south-up tile with f = south edge covers the same ground => same top edge
    assert gs.transform.e == -RES and gs.transform.f == s.f + SIZE * RES == n.f
    assert gs.transform.c == n.c


def test_tile_bbox_wgs84_inset_and_order():
    t = mk("n", 2018, 0)
    b = T.tile_bbox_wgs84(t)
    assert b[0] < b[2] and b[1] < b[3]
    assert 0 < b[0] < 15 and 55 < b[1] < 62           # UTM 32N, Norway-ish
    wide = T.tile_bbox_wgs84(t, inset_px=0)
    assert wide[0] < b[0] and wide[2] > b[2]
    # south-up flavour of the same ground gives the same box
    s = mk("s", 2018, 0, e=RES)
    np.testing.assert_allclose(T.tile_bbox_wgs84(s), b)


def test_tile_stem():
    assert T.tile_stem("a/b/2018/32N/abc-1-2.tiff") == "32N_abc-1-2"
    assert T.tile_stem("s3://x/2018/33N/h.v-3-4.tif") == "33N_h.v-3-4"


def test_partition():
    ks = list("abcdefg")
    assert T.partition(ks, None) == ks
    assert T.partition(ks, "0/3") == ["a", "d", "g"]
    assert T.partition(ks, "2/3") == ["c", "f"]
    assert sorted(sum((T.partition(ks, f"{i}/3") for i in range(3)), [])) == ks
    for bad in ("3/3", "-1/2", "1/0"):
        with pytest.raises(SystemExit):
            T.partition(ks, bad)
    with pytest.raises(ValueError):
        T.partition(ks, "x")


def test_list_tiles_sorted_unique():
    idx = FakeIndex([Hit("b", 1), Hit("a", 1), Hit("b", 1)])
    assert asyncio.run(T.list_tiles((0, 0, 1, 1), idx)) == ["a", "b"]
    assert idx.queries[0][1] == 2018


# ------------------------------------------------------------------ plan_tile

def test_plan_tile_prefers_identical_bounds_and_filters_epsg():
    reader, _ = build_world(1, with_decoys=False)
    t18 = reader.reg[T.BUCKET_URL + KEYS[0]]
    reader.add("2024/shifted", mk("2024/shifted", 2024, 0, c_shift=BLK * RES))
    reader.add("2024/same", mk("2024/same", 2024, 0))
    reader.add("2024/other_zone", mk("2024/other_zone", 2024, 0, epsg=32633))
    idx = FakeIndex([Hit("2024/shifted", EPSG), Hit("2024/same", EPSG),
                     Hit("2024/other_zone", 32633)])
    stem, gb, wins, tiles = asyncio.run(T.plan_tile(KEYS[0], reader, idx))
    assert stem == "32N_h0-0-0"
    assert [t.path for t in tiles[2024]] == ["2024/same"]
    assert tiles[2018] == [t18]
    assert len(wins) == (SIZE // BLK) ** 2 and gb.shape.y == SIZE
    assert idx.queries[0][1] == 2024
    # an already-absolute s3 key is used as is
    asyncio.run(T.plan_tile(T.BUCKET_URL + KEYS[0], reader, idx))


def test_plan_tile_falls_back_to_all_same_epsg_when_no_exact_match():
    reader, _ = build_world(1, with_decoys=False)
    reader.add("2024/shifted", mk("2024/shifted", 2024, 0, c_shift=BLK * RES))
    idx = FakeIndex([Hit("2024/shifted", EPSG)])
    _, _, _, tiles = asyncio.run(T.plan_tile(KEYS[0], reader, idx))
    assert [t.path for t in tiles[2024]] == ["2024/shifted"]


def test_plan_tile_no_2024_in_zone_raises():
    reader, _ = build_world(1, with_decoys=False)
    reader.add("2024/other_zone", mk("2024/other_zone", 2024, 0, epsg=32633))
    idx = FakeIndex([Hit("2024/other_zone", 32633)])
    with pytest.raises(RuntimeError, match="no 2024 tile"):
        asyncio.run(T.plan_tile(KEYS[0], reader, idx))


# ------------------------------------------------------------------ run_tiles

def expected_merged(i):
    t = mk("x", 2018, i)
    r, c = np.mgrid[0:SIZE, 0:SIZE]
    v18, v24 = val(t, 2018, r, c), val(t, 2024, r, c)
    return ((v18 + v24) % 4).astype(np.uint8), (v18 % 9).astype(np.uint8)


def run(coro, timeout=30):
    return asyncio.run(asyncio.wait_for(coro, timeout))


def test_run_tiles_end_to_end_and_resume(tmp_path):
    reader, idx = build_world(3)
    out = tmp_path / "out"
    res = run(T.run_tiles(KEYS, reader, FakeEns(), out, idx, prefetch=4,
                          overviews=False))
    assert (res["shards_total"], res["shards_skipped"], res["shards_done"]) == (3, 0, 3)
    assert res["stats"]["windows"] == 3 * 16 and res["stats"]["pixels"] == 3 * SIZE**2
    for i, k in enumerate(KEYS):
        stem = f"{T.tile_stem(k)}_{T.STEM_SUFFIX}"
        em, ef = expected_merged(i)
        with rasterio.open(out / f"{stem}_merged2.tif") as ds:
            assert ds.crs.to_epsg() == EPSG and ds.transform.c == origin(i)[0]
            np.testing.assert_array_equal(ds.read(1), em)
        with rasterio.open(out / f"{stem}_coarse3.tif") as ds:
            np.testing.assert_array_equal(ds.read(1), ef)
        with rasterio.open(out / f"{stem}_change.tif") as ds:
            np.testing.assert_array_equal(ds.read(1), em % 2)
        rec = json.loads((out / f"{stem}.json").read_text())
        assert rec["windows"] == 16 and rec["pixels"] == SIZE**2 and rec["fp16"] is False
        assert rec["geobox"] == [SIZE, SIZE] and rec["epsg"] == EPSG
        assert sum(rec["counts"]["merged2"].values()) == SIZE**2
        assert not list(out.glob("*.part"))
    assert not any(c[0].startswith("2024/33N") for c in reader.calls)

    # resume: every record present -> nothing planned, fetched or written
    reader2, idx2 = build_world(3)
    res2 = run(T.run_tiles(KEYS, reader2, FakeEns(), out, idx2, overviews=False))
    assert (res2["shards_skipped"], res2["shards_done"]) == (3, 0)
    assert not reader2.calls and not idx2.queries
    # partial resume: drop one record, only that shard reruns
    stem1 = f"{T.tile_stem(KEYS[1])}_{T.STEM_SUFFIX}"
    (out / f"{stem1}.json").unlink()
    reader3, idx3 = build_world(3)
    res3 = run(T.run_tiles(KEYS, reader3, FakeEns(), out, idx3, overviews=False))
    assert (res3["shards_skipped"], res3["shards_done"]) == (2, 1)
    assert {c[0].split("/")[1] for c in reader3.calls} == {"32N"}
    assert all("h1-" in c[0] for c in reader3.calls)
    # resume=False reruns everything
    res4 = run(T.run_tiles(KEYS, reader3, FakeEns(), out, idx3, overviews=False,
                           resume=False))
    assert res4["shards_skipped"] == 0 and res4["shards_done"] == 3


def test_run_tiles_with_overviews(tmp_path):
    reader, idx = build_world(1)
    run(T.run_tiles(KEYS[:1], reader, FakeEns(), tmp_path, idx, overviews=True))
    stem = f"{T.tile_stem(KEYS[0])}_{T.STEM_SUFFIX}"
    with rasterio.open(tmp_path / f"{stem}_merged2.tif") as ds:
        assert ds.overviews(1)
    assert (tmp_path / f"{stem}_merged2.qml").exists()


def test_run_tiles_planning_error_in_shard_2_is_isolated(tmp_path):
    # A tile that will not plan is recorded as failed and the others finish;
    # it used to abort the whole worker (and every tile after it).
    reader, idx = build_world(3)
    reader.fail = {"2018/32N/h2-"}
    res = run(T.run_tiles(KEYS, reader, FakeEns(), tmp_path, idx, prefetch=2,
                          overviews=False), timeout=15)
    assert (res["shards_ok"], res["shards_failed"]) == (2, 1)
    assert res["failed"] == [KEYS[2]]
    # no resume marker for the failed shard, one failure line naming the stage
    assert not (tmp_path / f"{T.tile_stem(KEYS[2])}_{T.STEM_SUFFIX}.json").exists()
    lines = [json.loads(ln) for f in (tmp_path / "_failures").glob("*.jsonl")
             for ln in f.read_text().splitlines()]
    assert [(r["stage"], r["exc_type"]) for r in lines] == [("plan", "RuntimeError")]
    assert "cannot describe" in lines[0]["exc"] and "Traceback" in lines[0]["traceback"]


# ------------------------------------------------------------ stream_items

def _windows():
    t18, t24 = mk("a", 2018, 0), mk("b", 2024, 0)
    return plan_windows(T.tile_geobox(t18), {2018: [t18], 2024: [t24]}, 2018)


def test_stream_items_producer_exception_propagates():
    wins = _windows()
    reader = FakeReader()
    shared = SharedBlocks(reader, wins)
    seen = []

    async def items():
        for w in wins[:2]:
            yield w, shared
        raise KeyError("planner died")

    t0 = time.perf_counter()
    with pytest.raises(KeyError, match="planner died"):
        run(stream_items(items(), reader, lambda w, a: seen.append(w), prefetch=2),
            timeout=10)
    assert time.perf_counter() - t0 < 10
    assert len(seen) <= 2


def test_stream_items_producer_exception_before_first_item():
    async def items():
        raise ValueError("immediate")
        yield  # pragma: no cover

    with pytest.raises(ValueError, match="immediate"):
        run(stream_items(items(), FakeReader(), lambda w, a: None), timeout=10)


# ---------------------------------------------------------------- WriteBehind

class RecWriter:
    def __init__(self, name="w", log=None, fail_on=None, delay=0.0):
        self.name, self.log, self.fail_on, self.delay = name, log, fail_on, delay
        self.threads = set()

    def write(self, w, *outs):
        self.threads.add(threading.current_thread().name)
        if self.delay:
            time.sleep(self.delay)
        if w == self.fail_on:
            raise OSError(f"disk full at {w}")
        self.log.append((self.name, "write", w))

    def close(self, overviews=True):
        self.log.append((self.name, "close", overviews))


def test_writebehind_order_single_thread():
    log = []
    wb = WriteBehind(Stats(), depth=2)
    w = RecWriter(log=log, delay=0.005)
    for i in range(10):
        wb.submit(w, i, [])
    wb.drain()
    wb.shutdown()
    assert [e[2] for e in log] == list(range(10))
    assert len(w.threads) == 1 and "ie-write" in next(iter(w.threads))


def test_writebehind_failed_write_surfaces_on_later_submit_or_drain():
    log = []
    wb = WriteBehind(Stats(), depth=2)
    w = RecWriter(log=log, fail_on=1)
    raised = None
    try:
        for i in range(6):
            wb.submit(w, i, [])
            time.sleep(0.02)                 # let the failing job finish
    except OSError as e:
        raised = e
    if raised is None:
        with pytest.raises(OSError, match="disk full"):
            wb.drain()
    else:
        assert "disk full" in str(raised)
    wb.shutdown()


def test_writebehind_failure_does_not_leak_slots():
    wb = WriteBehind(Stats(), depth=1)
    w = RecWriter(log=[], fail_on=0)
    wb.submit(w, 0, [])
    time.sleep(0.05)
    with pytest.raises(OSError):
        wb.submit(w, 1, [])               # would block forever if the slot leaked
    wb.shutdown()


def test_writebehind_close_after_prior_writes_then_callback():
    log = []
    wb = WriteBehind(Stats(), depth=2)
    a, b = RecWriter("a", log, delay=0.01), RecWriter("b", log)
    for i in range(4):
        wb.submit(a, i, [])
    wb.close_async(a, True, then=lambda: log.append(("a", "then", None)))
    for i in range(4, 6):
        wb.submit(b, i, [])
    wb.drain()
    wb.shutdown()
    names = [e[:2] for e in log]
    ia, ic = max(i for i, e in enumerate(log) if e[:2] == ("a", "write")), names.index(("a", "close"))
    assert ia < ic and log[ic + 1] == ("a", "then", None)
    assert [e[2] for e in log if e[:2] == ("a", "write")] == [0, 1, 2, 3]


def test_writebehind_close_error_surfaces_on_drain():
    class Bad(RecWriter):
        def close(self, overviews=True):
            raise RuntimeError("close failed")
    wb = WriteBehind(Stats())
    wb.close_async(Bad(log=[]), True, then=lambda: pytest.fail("then must not run"))
    with pytest.raises(RuntimeError, match="close failed"):
        wb.drain()
    wb.shutdown()


def test_gpu_sink_callable_router_picks_writer_per_window():
    log = []
    wa, wb_ = RecWriter("a", log), RecWriter("b", log)
    routed = []

    def router(w):
        routed.append(w)
        return wa if w % 2 == 0 else wb_

    stats = Stats()
    behind = WriteBehind(stats)
    sink = gpu_sink(FakeEns(), router, stats, pin=False, behind=behind)

    class W:                                   # window stand-in; router sees the object
        def __init__(self, n):
            self.n = n
        def __eq__(self, o):
            return self.n == o
        def __mod__(self, k):
            return self.n % k
    arr = {y: np.zeros((64, 2, 2), np.int8) for y in (2018, 2024)}
    for n in range(4):
        sink(W(n), arr)
    behind.drain()
    behind.shutdown()
    assert [e[0] for e in log] == ["a", "b", "a", "b"] and len(routed) == 4
    assert stats.t_gpu > 0


# --------------------------------------------------------------- compaction

class _Probe(DeployedEnsemble):
    """Skip __init__ (needs a real model); `_run` is a deterministic per-pixel fn."""


def make_ens(probs=False, compact=True):
    e = object.__new__(_Probe)
    e.device = torch.device("cpu")
    e.compact, e.probs = compact, probs
    e.fine_classes = FINE
    e.merged_classes = MERGED
    e._is_change_t = torch.tensor([False, True, False, True])
    e.run_calls = []

    def _run(q18, q24, valid):
        e.run_calls.append(q18.shape[1])
        a, b = q18[0].long(), q24[0].long()
        m = ((a * 3 + b) % 4).to(torch.uint8)
        f = ((a + 2 * b) % 9).to(torch.uint8)
        change = e._is_change_t[m.long()].to(torch.uint8)
        if probs:
            p = ((q18[:9].long().abs() + q24[:9].long().abs()) % 100).to(torch.uint8)
            p[:, ~valid] = 255
            return m, f, change, valid, p
        return m, f, change, valid
    e._run = _run
    return e


def rand_q(n, frac_invalid, seed=0):
    g = np.random.default_rng(seed)
    q18 = g.integers(-100, 100, (64, n)).astype(np.int8)
    q24 = g.integers(-100, 100, (64, n)).astype(np.int8)
    bad = g.random(n) < frac_invalid
    # invalid via either year, whole column or a single band
    q18[:, bad & (np.arange(n) % 2 == 0)] = -128
    q24[5, bad & (np.arange(n) % 2 == 1)] = -128
    return torch.from_numpy(q18), torch.from_numpy(q24)


@pytest.mark.parametrize("probs", [False, True])
def test_compaction_matches_full_run_at_valid_pixels(probs):
    q18, q24 = rand_q(1000, 0.4)
    full = make_ens(probs, compact=False)(q18, q24)
    comp_e = make_ens(probs, compact=True)
    comp = comp_e(q18, q24)
    valid = full[3].numpy()
    assert 0 < valid.sum() < 1000 and comp_e.run_calls == [int(valid.sum())]
    np.testing.assert_array_equal(comp[3].numpy(), valid)
    for k in (0, 1, 2):
        np.testing.assert_array_equal(comp[k].numpy()[valid], full[k].numpy()[valid])
        assert comp[k].dtype == torch.uint8
    assert (comp[0].numpy()[~valid] == 0).all()
    if probs:
        np.testing.assert_array_equal(comp[4].numpy(), full[4].numpy())
        assert (comp[4].numpy()[:, ~valid] == 255).all() and comp[4].shape == (9, 1000)
    else:
        assert len(comp) == 4


def test_compaction_all_valid_shortcut_runs_once_on_full_width():
    q18, q24 = rand_q(500, 0.0)
    e = make_ens()
    out = e(q18, q24)
    assert e.run_calls == [500] and out[3].all()


def test_compaction_zero_valid_skips_model():
    q18, q24 = rand_q(300, 0.0)
    q18[:, 0] = -128
    q18 = torch.full_like(q18, -128)
    for probs in (False, True):
        e = make_ens(probs)
        out = e(q18, q24)
        assert e.run_calls == []
        assert not out[3].any()
        assert (out[0] == 0).all() and (out[1] == 0).all() and (out[2] == 0).all()
        if probs:
            assert (out[4] == 255).all() and out[4].shape == (9, 300)


def test_compaction_change_flag_derives_from_scattered_merged():
    q18, q24 = rand_q(400, 0.3, seed=3)
    out = make_ens(compact=True)(q18, q24)
    np.testing.assert_array_equal(
        out[2].numpy(), np.array([False, True, False, True])[out[0].numpy()].astype(np.uint8))
