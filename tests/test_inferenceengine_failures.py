"""Offline tests for the global-run failure handling: per-tile isolation, the
failure log and status records, resume validation, staging + publish, the
circuit breaker, exact UTM pairing, reader integrity checks, and the model's
OOM / fp16 recoveries. No network, GPU or model weights.
"""
from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest
import rasterio
import torch
from test_inferenceengine_tiles import (  # noqa: E402
    KEYS,
    FakeEns,
    build_world,
    expected_merged,
    make_ens,
    run,
)

from inferenceengine import tiles as T
from inferenceengine.engine import Stats, WriteBehind


def stem(i):
    return f"{T.tile_stem(KEYS[i])}_{T.STEM_SUFFIX}"


def failure_lines(out):
    return [json.loads(ln) for f in (out / "_failures").glob("*.jsonl")
            for ln in f.read_text().splitlines()]


CFG = {"recipe": "r", "seeds": 5, "years": [2018, 2024], "fp16": False,
       "tf32": False, "probs": None}


# ------------------------------------------------------- isolation per stage

class FlakyReader:
    """Wraps FakeReader: block reads of tiles matching ``bad`` raise."""

    def __init__(self, inner, bad, times=10**9):
        self.inner, self.bad, self.left = inner, bad, times
        self.bytes = 0
        self.forgotten = []

    async def describe(self, url, year):
        return await self.inner.describe(url, year)

    async def read_block(self, tile, bx, by):
        if self.bad in tile.path and self.left > 0:
            self.left -= 1
            raise IOError(f"simulated read failure {tile.path} ({bx},{by})")
        return await self.inner.read_block(tile, bx, by)

    def forget(self, key):
        self.forgotten.append(key)


def test_fetch_failure_isolates_one_tile_and_cleans_up(tmp_path):
    inner, idx = build_world(3)
    reader = FlakyReader(inner, "h1-")
    out, stage = tmp_path / "out", tmp_path / "stage"
    res = run(T.run_tiles(KEYS, reader, FakeEns(), out, idx, prefetch=4,
                          overviews=False, staging_dir=stage, config=CFG))
    assert (res["shards_ok"], res["shards_failed"], res["failed"]) == (2, 1, [KEYS[1]])
    for i in (0, 2):
        rec = json.loads((out / f"{stem(i)}.json").read_text())
        assert rec["status"] == "ok" and rec["config"] == CFG
        assert rec["sources"]["2018"] == [KEYS[i]] or rec["sources"][2018] == [KEYS[i]]
        with rasterio.open(out / f"{stem(i)}_merged2.tif") as ds:
            np.testing.assert_array_equal(ds.read(1), expected_merged(i)[0])
    # the failed tile left nothing behind: no record, no rasters, empty staging
    assert not list(out.glob(f"{stem(1)}*"))
    assert not list(stage.iterdir())
    assert not list(out.glob(".*.part"))
    lines = failure_lines(out)
    assert {r["stage"] for r in lines} == {"fetch"} and {r["key"] for r in lines} == {KEYS[1]}
    assert lines[0]["window"] is not None
    # reader tables for finished shards were released
    assert any("h0-" in k for k in reader.forgotten)


def test_retry_pass_picks_up_only_the_failed_tile(tmp_path):
    inner, idx = build_world(3)
    out = tmp_path / "out"
    run(T.run_tiles(KEYS, FlakyReader(inner, "h2-"), FakeEns(), out, idx,
                    overviews=False, config=CFG))
    assert T.failed_keys(out, CFG) == [KEYS[2]]
    st = T.status_report(out, KEYS, CFG)
    assert (st["ok"], st["failed"]) == (2, 1)
    # the "network" recovers; resume runs exactly the failed tile
    inner2, idx2 = build_world(3)
    res = run(T.run_tiles(KEYS, inner2, FakeEns(), out, idx2, overviews=False,
                          config=CFG, attempt=2))
    assert (res["shards_skipped"], res["shards_ok"]) == (2, 1)
    assert {c[0].split("/")[-1].split("-")[0] for c in inner2.calls} == {"h2"}
    assert T.failed_keys(out, CFG) == []
    assert T.status_report(out, KEYS, CFG) == {"total": 3, "ok": 3}
    assert json.loads((out / f"{stem(2)}.json").read_text())["attempt"] == 2


def test_write_failure_isolates_tile(tmp_path, monkeypatch):
    from inferenceengine import writer as W
    orig = W.ClassMapWriter.write

    def write(self, window, *a, **k):
        if "h0-" in str(self.paths["merged2"]):
            raise OSError("disk full (simulated)")
        return orig(self, window, *a, **k)
    monkeypatch.setattr(W.ClassMapWriter, "write", write)
    reader, idx = build_world(3)
    out = tmp_path / "out"
    res = run(T.run_tiles(KEYS, reader, FakeEns(), out, idx, overviews=False,
                          staging_dir=tmp_path / "stage"))
    assert res["failed"] == [KEYS[0]] and res["shards_ok"] == 2
    assert [r["stage"] for r in failure_lines(out)] == ["write"]
    assert not list(out.glob(f"{stem(0)}*"))


def test_close_failure_isolates_tile(tmp_path, monkeypatch):
    from inferenceengine import writer as W
    orig = W.ClassMapWriter.close

    def close(self, overviews=True):
        if "h1-" in str(self.paths["merged2"]):
            raise RuntimeError("overview build failed (simulated)")
        return orig(self, overviews)
    monkeypatch.setattr(W.ClassMapWriter, "close", close)
    reader, idx = build_world(3)
    out = tmp_path / "out"
    res = run(T.run_tiles(KEYS, reader, FakeEns(), out, idx, overviews=False))
    assert res["failed"] == [KEYS[1]] and res["shards_ok"] == 2
    assert [r["stage"] for r in failure_lines(out)] == ["close"]
    assert not (out / f"{stem(1)}.json").exists()
    assert not (out / f"{stem(1)}_merged2.tif").exists()      # aborted in place


def test_gpu_failure_isolates_tile(tmp_path):
    class BadEns(FakeEns):
        def __call__(self, q18, q24):
            if int(q18[0, 0]) == 1:                # only tile 1's first value hits this
                raise RuntimeError("CUDA error (simulated)")
            return super().__call__(q18, q24)
    reader, idx = build_world(3)
    out = tmp_path / "out"
    res = run(T.run_tiles(KEYS, reader, BadEns(), out, idx, overviews=False))
    assert res["shards_failed"] >= 1
    assert {r["stage"] for r in failure_lines(out)} == {"gpu"}
    for k in res["failed"]:
        assert not (out / f"{T.tile_stem(k)}_{T.STEM_SUFFIX}.json").exists()


def test_circuit_opens_after_consecutive_failures(tmp_path):
    inner, idx = build_world(3)
    out = tmp_path / "out"
    with pytest.raises(T.CircuitOpen):
        run(T.run_tiles(KEYS, FlakyReader(inner, "/32N/"), FakeEns(), out, idx,
                        overviews=False, max_consecutive_failures=2, plan_ahead=1,
                        prefetch=1))
    assert len({r["key"] for r in failure_lines(out)}) >= 2


# -------------------------------------------------------- records and resume

def test_resume_rejects_other_settings_and_bad_records(tmp_path):
    reader, idx = build_world(3)
    out = tmp_path / "out"
    run(T.run_tiles(KEYS, reader, FakeEns(), out, idx, overviews=False, config=CFG))
    assert T.tile_state(out, KEYS[0], CFG)[0] == "done"
    # other pixel-changing settings: refused, not skipped and not overwritten
    with pytest.raises(T.ConfigMismatch, match="fp16"):
        run(T.run_tiles(KEYS, reader, FakeEns(), out, idx, overviews=False,
                        config={**CFG, "fp16": True}))
    # a truncated record, or a record whose raster vanished, is not "done"
    (out / f"{stem(0)}.json").write_text('{"status": "o')
    (out / f"{stem(1)}_coarse3.tif").unlink()
    assert T.tile_state(out, KEYS[0], CFG)[0] == "todo"
    assert T.tile_state(out, KEYS[1], CFG)[0] == "todo"
    reader2, idx2 = build_world(3)
    res = run(T.run_tiles(KEYS, reader2, FakeEns(), out, idx2, overviews=False, config=CFG))
    assert (res["shards_skipped"], res["shards_ok"]) == (1, 2)


def test_empty_tiles_get_terminal_records(tmp_path):
    class Pairs:
        def partners(self, key):
            return [] if "h1-" in key else [f"2024/32N/h{key.split('/h')[1][0]}-"
                                             f"{key.split('/h')[1][0]}-0.tiff"]
    reader, idx = build_world(3)
    out = tmp_path / "out"
    res = run(T.run_tiles(KEYS, reader, FakeEns(), out, idx, overviews=False,
                          pairs=Pairs()))
    assert (res["shards_ok"], res["shards_empty"], res["shards_failed"]) == (2, 1, 0)
    rec = json.loads((out / f"{stem(1)}.json").read_text())
    assert rec["status"] == "empty_no_2024"
    assert not idx.queries                       # pairing replaces the index query
    # terminal: a resume plans nothing
    reader2, idx2 = build_world(3)
    res2 = run(T.run_tiles(KEYS, reader2, FakeEns(), out, idx2, overviews=False,
                           pairs=Pairs()))
    assert res2["shards_skipped"] == 3 and not reader2.calls


def test_all_nodata_tile_is_empty_all_nodata(tmp_path):
    class NoValid(FakeEns):
        def __call__(self, q18, q24):
            m, f, c, v = super().__call__(q18, q24)
            return m, f, c, torch.zeros_like(v)
    reader, idx = build_world(1)
    out = tmp_path / "out"
    res = run(T.run_tiles(KEYS[:1], reader, NoValid(), out, idx, overviews=False))
    assert res["shards_empty"] == 1
    rec = json.loads((out / f"{stem(0)}.json").read_text())
    assert rec["status"] == "empty_all_nodata" and rec["valid_pixels"] == 0


def test_zone_layout_and_staging_publish(tmp_path):
    reader, idx = build_world(2)
    out, stage = tmp_path / "out", tmp_path / "stage"
    prov = {"code_sha256": "abc", "model": {"recipe": "r", "cache_sha256": "m"},
            "config": CFG}
    run(T.run_tiles(KEYS[:2], reader, FakeEns(), out, idx, overviews=True,
                    staging_dir=stage, layout="zone", provenance=prov, config=CFG))
    zdir = out / "32N"
    assert (zdir / f"{stem(0)}.json").exists() and not list(out.glob("*.tif"))
    rec = json.loads((zdir / f"{stem(0)}.json").read_text())
    assert all(str(p).startswith(str(zdir)) for p in rec["paths"].values())
    assert (zdir / f"{stem(0)}_merged2.qml").exists()
    with rasterio.open(zdir / f"{stem(0)}_merged2.tif") as ds:
        assert ds.overviews(1) and ds.tags()["IE_CODE_SHA256"] == "abc"
        assert ds.tags()["IE_SRC_2018"].endswith("h0-0-0.tiff")
    assert not list(stage.iterdir()) and not list(zdir.glob(".*"))
    assert T.tile_state(out, KEYS[0], CFG, "zone")[0] == "done"


def test_publish_replaces_existing_file(tmp_path):
    src, dst = tmp_path / "s", tmp_path / "d"
    src.mkdir()
    dst.mkdir()
    (src / "a.tif").write_bytes(b"new")
    (dst / "a.tif").write_bytes(b"old-and-longer")
    T.publish([src / "a.tif", src / "missing.qml"], dst)
    assert (dst / "a.tif").read_bytes() == b"new" and not list(dst.glob(".*"))


# ---------------------------------------------------------------- pairing

def test_tile_pairs_exact_fallback_and_unpaired(tmp_path):
    import pandas as pd

    from inferenceengine.pairing import TilePairs
    rows = []
    def add(path, year, crs, w, s):
        rows.append(dict(path=path, year=year, crs=crs, utm_west=w, utm_south=s,
                         utm_east=w + 81920.0, utm_north=s + 81920.0))
    add("a18", 2018, "EPSG:32752", 0.0, 10_000_000.0)          # equatorial: exact
    add("a24", 2024, "EPSG:32752", 0.0, 10_000_000.0)
    add("a24n", 2024, "EPSG:32652", 0.0, 0.0)                   # other zone: ignored
    add("b18", 2018, "EPSG:32633", 0.0, 0.0)                    # shifted: overlap
    add("b24", 2024, "EPSG:32633", 40960.0, 0.0)
    add("c18", 2018, "EPSG:32622", 0.0, 0.0)                    # nothing in 2024
    add("x19", 2019, "EPSG:32633", 0.0, 0.0)
    f = tmp_path / "idx.parquet"
    pd.DataFrame(rows).to_parquet(f)
    p = TilePairs(f)
    assert p.keys == ["a18", "b18", "c18"]
    assert p.partners("a18") == ["a24"] and p.partners("b18") == ["b24"]
    assert p.partners("c18") == [] and p.unpaired() == ["c18"] and p.fallback == 1
    with pytest.raises(KeyError):
        p.partners("zzz")


# --------------------------------------------------------- WriteBehind hooks

class _W:
    closed = False

    def __init__(self, fail_write=False, fail_close=False):
        self.fail_write, self.fail_close, self.aborted = fail_write, fail_close, 0

    def write(self, w, *a):
        if self.fail_write:
            raise OSError("write boom")

    def close(self, overviews=True):
        if self.fail_close:
            raise OSError("close boom")

    def abort(self):
        self.aborted += 1


def test_writebehind_on_error_routes_and_does_not_raise():
    errs = []
    wb = WriteBehind(Stats())
    wb.submit(_W(fail_write=True), 0, [], on_error=errs.append)
    wb.close_async(_W(fail_close=True), True, then=lambda: errs.append("then?"),
                   on_error=errs.append)
    w = _W()
    wb.abort_async(w, then=lambda: errs.append("aborted"))
    wb.drain()
    wb.shutdown()
    assert [str(e) for e in errs if not isinstance(e, str)] == ["write boom", "close boom"]
    assert "aborted" in errs and "then?" not in errs and w.aborted == 1


def test_writebehind_close_error_surfaces_on_next_close_async():
    wb = WriteBehind(Stats())
    wb.close_async(_W(fail_close=True))
    wb.closes[0].exception()                      # wait for it
    with pytest.raises(OSError, match="close boom"):
        wb.close_async(_W())
    wb.shutdown()


# ---------------------------------------------------------- reader integrity

def _range_reader(tmp_path, monkeypatch, blob_fn, nb=3, blk=1024, cache=False):
    import imagecodecs
    import obstore

    from inferenceengine.grid import SourceTile
    from inferenceengine.readers import RangeReader
    rng = np.random.default_rng(1)
    planes = rng.integers(-127, 128, (nb, blk, blk), dtype=np.int8)
    comp = [bytes(imagecodecs.zstd_encode(p.tobytes())) for p in planes]
    lens = np.array([len(c) for c in comp], np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)[:-1]])
    blob = b"".join(comp)
    calls = []

    async def fake_get_range(store, path, start, length):
        calls.append(start)
        return blob_fn(blob, start, length, len(calls))
    monkeypatch.setattr(obstore, "get_async", _as_get_async(fake_get_range))
    monkeypatch.setattr("inferenceengine.readers.asyncio.sleep", _nosleep)
    rd = RangeReader(block_cache=(tmp_path / "bc") if cache else None)
    key = "tiles/fake.tiff"
    rd._layout[key] = (offs, lens, 1, 1, nb, True)
    rd._etag[key] = '"v1"'
    tile = SourceTile(key, 2024, 32632, blk, blk, blk, 10.0, 0.0, -10.0, 0.0)
    return rd, tile, planes, calls


async def _nosleep(*_):
    return None


def test_short_read_is_retried_then_ok(tmp_path, monkeypatch):
    def fn(blob, s, n, k):
        return blob[s:s + n - 5] if k == 1 else blob[s:s + n]
    rd, tile, planes, calls = _range_reader(tmp_path, monkeypatch, fn)
    out = asyncio.run(rd.read_block(tile, 0, 0))
    assert np.array_equal(out, planes) and rd.block_retries == 1


def test_persistent_short_read_raises_blockreaderror(tmp_path, monkeypatch):
    from inferenceengine.readers import BLOCK_ATTEMPTS, BlockReadError
    rd, tile, *_ = _range_reader(tmp_path, monkeypatch, lambda b, s, n, k: b"")
    with pytest.raises(BlockReadError, match="short read"):
        asyncio.run(rd.read_block(tile, 0, 0))
    assert rd.block_retries == BLOCK_ATTEMPTS - 1


def test_sparse_plane_is_nodata_without_a_request(tmp_path, monkeypatch):
    rd, tile, planes, calls = _range_reader(tmp_path, monkeypatch,
                                            lambda b, s, n, k: b[s:s + n])
    offs, lens, *rest = rd._layout[tile.path]
    lens = lens.copy()
    lens[1] = 0
    rd._layout[tile.path] = (offs, lens, *rest)
    out = asyncio.run(rd.read_block(tile, 0, 0))
    assert (out[1] == -128).all() and np.array_equal(out[0], planes[0])
    assert len(calls) == 2


def test_corrupt_block_cache_file_is_removed_and_refetched(tmp_path, monkeypatch):
    rd, tile, planes, calls = _range_reader(tmp_path, monkeypatch,
                                            lambda b, s, n, k: b[s:s + n], cache=True)
    asyncio.run(rd.read_block(tile, 0, 0))
    f = next((tmp_path / "bc").glob("*.zst64"))
    f.write_bytes(b"\x00" * f.stat().st_size)          # right size, wrong bytes
    out = asyncio.run(rd.read_block(tile, 0, 0))
    assert np.array_equal(out, planes) and rd.cache_corrupt == 1
    assert len(calls) == 2 * planes.shape[0]


def test_corrupt_layout_cache_is_removed(tmp_path):
    from inferenceengine.readers import RangeReader
    rd = RangeReader(layout_cache=tmp_path / "lc")
    key = "tiles/x.tiff"
    rd._cache_file(key).write_bytes(b"PK\x03\x04 not a zip")
    assert rd._load_cached(key, 2018) is False
    assert not rd._cache_file(key).exists() and rd.cache_corrupt == 1


# ------------------------------------------------------------ model recovery

def test_oom_halves_sub_batch_and_retries():
    e = make_ens(compact=False)
    e.sub_batch, e.min_sub_batch, e.oom_backoffs = 1 << 16, 1 << 13, 0
    real = e._run
    n = {"calls": 0}

    def flaky(q18, q24, valid):
        n["calls"] += 1
        if e.sub_batch > 1 << 14:
            raise torch.cuda.OutOfMemoryError("simulated")
        return real(q18, q24, valid)
    e._run = flaky
    q = torch.zeros((64, 10), dtype=torch.int8)
    with pytest.warns(UserWarning, match="sub_batch"):
        e(q, q)
    assert e.sub_batch == 1 << 14 and e.oom_backoffs == 2 and n["calls"] == 3


def _as_get_async(fake_get_range):
    """Adapt a ``(store, path, start, length) -> bytes`` stub to the reader's
    conditional ``obstore.get_async(store, path, options={"range": (a, b), ...})``."""
    class _R:
        def __init__(self, b):
            self._b = b

        async def bytes_async(self):
            return self._b

    async def get_async(store, path, options=None):
        a, b = options["range"]
        return _R(await fake_get_range(store, path, a, b - a))
    return get_async
