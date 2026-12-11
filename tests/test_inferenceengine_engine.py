"""Offline tests for inferenceengine.engine (SharedBlocks, fetch_window, stream).

A FakeReader serves int8 (64, B, B) blocks derived from the synthetic rasters of
test_inferenceengine_grid, so stitched output can be checked against its oracle.
"""
from __future__ import annotations

import asyncio
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_inferenceengine_grid import (  # noqa: E402
    C0,
    F0,
    RES,
    SENT,
    B,
    N,
    aoi,
    make_tile,
    oracle,
    raster,
)

from inferenceengine.engine import Stats, stream  # noqa: E402
from inferenceengine.grid import plan_windows  # noqa: E402

YEARS = (2018, 2024)


def to_i8(ids):
    """raster id -> int8 band 0 value; in [-100, 99], never -128."""
    return (ids % 200 - 100).astype(np.int64)


def expected_full(v, k):
    return (v + k % 20).astype(np.int8)


class FakeReader:
    name = "fake"

    def __init__(self, tiles, jitter=0.0, fail_on=None, seed=0):
        self.rasters = {t.path: raster(t)[0] for ts in tiles.values() for t in ts}
        self.calls = Counter()
        self.jitter, self.fail_on = jitter, fail_on
        self.rng = random.Random(seed)
        self.inflight = self.max_inflight = 0

    async def read_block(self, tile, bx, by):
        self.calls[(tile.path, bx, by)] += 1
        self.inflight += 1
        self.max_inflight = max(self.max_inflight, self.inflight)
        try:
            if self.jitter:
                await asyncio.sleep(self.rng.random() * self.jitter)
            if self.fail_on == (tile.path, bx, by):
                raise RuntimeError("boom")
            ids = self.rasters[tile.path][by * B:(by + 1) * B, bx * B:(bx + 1) * B]
            band = np.arange(64).reshape(64, 1, 1) % 20
            return (to_i8(ids)[None] + band).astype(np.int8)
        finally:
            self.inflight -= 1


def scene(offset=0):
    ta = make_tile("a", 2018, C0, F0, True)
    d = offset * RES
    tb = make_tile("b", 2024, C0 + d, F0 + d, True)
    gb = aoi(C0 + 130, F0 + 390, 23, 25)                # not block-aligned
    tiles = {2018: [ta], 2024: [tb]}
    return gb, tiles, plan_windows(gb, tiles, 2018)


def make_sink(shape, hook=None):
    out = {y: np.full((64, *shape), -128, np.int8) for y in YEARS}
    n = [0]

    def sink(w, arrs):
        n[0] += 1
        if hook:
            hook(n[0])
        for y, a in arrs.items():
            out[y][:, w.row0:w.row0 + w.height, w.col0:w.col0 + w.width] = a
    return sink, out


def expected(gb, tiles):
    want = {y: oracle(gb, tiles[y], y) for y in YEARS}
    both = np.logical_and.reduce([w != SENT for w in want.values()])
    k = np.arange(64).reshape(64, 1, 1)
    return {y: np.where(both, expected_full(to_i8(want[y])[None], k), -128).astype(np.int8)
            for y in YEARS}


@pytest.mark.parametrize("offset", [0, 3 * B + 5], ids=["aligned", "mismatched"])
def test_stitching_and_single_fetch(offset):
    gb, tiles, wins = scene(offset)
    reader = FakeReader(tiles, jitter=0.005)
    sink, out = make_sink((gb.shape.y, gb.shape.x))
    stats = asyncio.run(stream(wins, reader, sink, prefetch=3))
    want = expected(gb, tiles)
    for y in YEARS:
        np.testing.assert_array_equal(out[y], want[y])
    # BUG in engine.SharedBlocks.get (mismatched case fails, left failing on purpose):
    # `if self.uses[k] <= 1` tests the *remaining* count, which the finally block has
    # already decremented. When window 1 finishes before window 2 starts, uses[k]
    # is 1, so window 2 bypasses the live task and refetches (observed: a block
    # fetched twice). Fix: decide "shared" from the original count, or check
    # self.live first.
    assert max(reader.calls.values()) == 1            # SharedBlocks: once per block
    assert stats.extra["block_fetches"] == len(reader.calls)
    assert stats.windows == len(wins) and stats.pixels == sum(w.npix for w in wins)
    if offset:  # a block really is split across windows here, so sharing was exercised
        assert sum(1 for w in wins for ys in w.reads.values() for _ in ys) > len(reader.calls)


async def _run_and_leftovers(coro):
    me = asyncio.current_task()
    try:
        await asyncio.wait_for(coro, timeout=5)
    except BaseException as e:
        await asyncio.sleep(0.05)               # let cancellations settle
        return e, [t for t in asyncio.all_tasks() if t is not me and not t.done()]
    return None, []


@pytest.mark.parametrize("offset", [0, 3 * B + 5], ids=["aligned", "mismatched"])
def test_sink_error_propagates_and_cleans_up(offset):
    gb, tiles, wins = scene(offset)
    reader = FakeReader(tiles, jitter=0.01)

    def boom(n):
        if n == 2:
            raise ValueError("sink failed")
    sink, _ = make_sink((gb.shape.y, gb.shape.x), boom)
    t0 = time.perf_counter()
    err, pending = asyncio.run(_run_and_leftovers(stream(wins, reader, sink, prefetch=2)))
    assert isinstance(err, ValueError) and "sink failed" in str(err)
    assert time.perf_counter() - t0 < 5
    assert pending == [], f"tasks left pending: {pending}"


@pytest.mark.parametrize("offset", [0, 3 * B + 5], ids=["aligned", "mismatched"])
def test_reader_error_propagates(offset):
    gb, tiles, wins = scene(offset)
    br = wins[len(wins) // 2].reads[2024][0]
    reader = FakeReader(tiles, jitter=0.005, fail_on=(br.tile.path, br.bx, br.by))
    sink, _ = make_sink((gb.shape.y, gb.shape.x))
    err, pending = asyncio.run(_run_and_leftovers(stream(wins, reader, sink, prefetch=3)))
    assert isinstance(err, RuntimeError) and "boom" in str(err)
    assert pending == []


def test_prefetch_bound():
    # Whole-AOI aligned scene, many windows. Windows with live fetch tasks: the
    # queue holds <= prefetch, the producer has created one more task before its
    # put blocks, and the consumer holds one (already fetched, inside the sink).
    # Only un-finished fetches count, so in-flight windows <= prefetch + 1; we
    # assert the looser prefetch + 2 windows' worth of blocks.
    ta, tb = make_tile("a", 2018, C0, F0, True), make_tile("b", 2024, C0, F0, True)
    tiles = {2018: [ta], 2024: [tb]}
    gb = aoi(C0 + 30, F0 + N * RES - 30, N - 5, N - 5)
    wins = plan_windows(gb, tiles, 2018)
    per_window = max(sum(len(r) for r in w.reads.values()) for w in wins)
    assert len(wins) > 8
    for prefetch in (1, 3):
        reader = FakeReader(tiles, jitter=0.002)
        sink, _ = make_sink((gb.shape.y, gb.shape.x), lambda n: time.sleep(0.02))
        asyncio.run(stream(wins, reader, sink, prefetch=prefetch, stats=Stats()))
        bound = (prefetch + 2) * per_window
        assert reader.max_inflight <= bound, (prefetch, reader.max_inflight, bound)
        assert reader.max_inflight > per_window or prefetch == 1  # prefetch really overlaps
