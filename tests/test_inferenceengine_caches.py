"""Offline tests for the TileLookup answer cache and the RangeReader block cache."""
import asyncio
import os
from types import SimpleNamespace

import numpy as np
import pytest

from inferenceengine.grid import SourceTile
from inferenceengine.lookup import TileLookup
from inferenceengine.readers import (
    RangeReader,
    _read_if_size,
    _write_atomic,
    prune_block_cache,
)


# ---- 1. TileLookup ---------------------------------------------------------
class FakeIndex:
    def __init__(self, rows):
        self.rows, self.loads, self.queries = rows, 0, 0
        self._gdf_loaded = False

    def load(self):
        self.loads += 1

    async def query(self, bbox, years):
        self.queries += 1
        return [SimpleNamespace(path=p, crs_epsg=e) for p, e in self.rows]


def make_lookup(tmp_path, rows=(("a/b.tiff", 32632),), cache=True):
    ipath = tmp_path / "index.parquet"
    ipath.write_bytes(b"index-v1")
    lk = TileLookup(tmp_path / "cache" if cache else None)
    lk._index_path = ipath
    lk._index = FakeIndex(list(rows))
    return lk, ipath


def test_lookup_hit_miss_invalidate(tmp_path):
    lk, ipath = make_lookup(tmp_path)
    bbox = (10.0, 59.0, 11.0, 60.0)
    r1 = asyncio.run(lk.query(bbox, 2024))
    assert [(r.path, r.crs_epsg) for r in r1] == [("a/b.tiff", 32632)]
    assert (lk.misses, lk.hits, lk._index.loads, lk._index.queries) == (1, 0, 1, 1)

    r2 = asyncio.run(lk.query(bbox, 2024))
    assert [(r.path, r.crs_epsg) for r in r2] == [("a/b.tiff", 32632)]
    assert (lk.hits, lk._index.loads, lk._index.queries) == (1, 1, 1)

    asyncio.run(lk.query((10.0, 59.0, 11.0, 60.5), 2024))   # other bbox
    asyncio.run(lk.query(bbox, 2018))                       # other year
    assert (lk.misses, lk.hits) == (3, 1)

    # invalidation by mtime, then by size
    st = ipath.stat()
    os.utime(ipath, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    asyncio.run(lk.query(bbox, 2024))
    assert lk.misses == 4
    ipath.write_bytes(b"index-v2-longer")
    asyncio.run(lk.query(bbox, 2024))
    assert lk.misses == 5


def test_lookup_no_cache_dir_and_empty_answer(tmp_path):
    lk, _ = make_lookup(tmp_path, cache=False)
    asyncio.run(lk.query((0, 0, 1, 1), 2024))
    asyncio.run(lk.query((0, 0, 1, 1), 2024))
    assert (lk.hits, lk.misses) == (0, 2)
    assert not list((tmp_path).glob("**/*.json"))

    (tmp_path / "e").mkdir()
    lk, _ = make_lookup(tmp_path / "e", rows=())
    assert asyncio.run(lk.query((0, 0, 1, 1), 2024)) == []
    assert asyncio.run(lk.query((0, 0, 1, 1), 2024)) == []
    assert (lk.hits, lk.misses) == (0, 2)
    assert not list(lk.cache_dir.iterdir())


# ---- 2. _write_atomic / _read_if_size ---------------------------------------
def test_atomic_roundtrip(tmp_path):
    bufs = [os.urandom(n) for n in (1, 100, 5000)]
    f = tmp_path / "x.zst64"
    _write_atomic(f, bufs)
    total = sum(map(len, bufs))
    assert _read_if_size(f, total) == b"".join(bufs)
    assert _read_if_size(f, total + 1) is None
    assert _read_if_size(f, total - 1) is None
    assert _read_if_size(tmp_path / "missing.zst64", 3) is None
    _write_atomic(f, [memoryview(b"abc")])                  # overwrite, memoryview ok
    assert f.read_bytes() == b"abc"
    assert not list(tmp_path.glob("*.part"))


# ---- 3. prune_block_cache ---------------------------------------------------
def test_prune_oldest_first_and_lru_by_use(tmp_path):
    size = 1000
    now = 1_700_000_000
    for i in range(5):                                      # f0 oldest ... f4 newest
        p = tmp_path / f"f{i}.zst64"
        p.write_bytes(b"x" * size)
        os.utime(p, (now + i * 100, now + i * 100))
    (tmp_path / "keep.txt").write_bytes(b"y" * 10)

    # a read refreshes f0's mtime, so it becomes the newest
    assert _read_if_size(tmp_path / "f0.zst64", size) is not None
    cap_gb = 2.5 * size / 2**30
    res = prune_block_cache(tmp_path, cap_gb)
    left = sorted(p.name for p in tmp_path.glob("*.zst64"))
    assert left == ["f0.zst64", "f4.zst64"]                 # f1, f2, f3 evicted (oldest un-used)
    assert sum(p.stat().st_size for p in tmp_path.glob("*.zst64")) <= cap_gb * 2**30
    assert res["freed_gb"] == pytest.approx(3 * size / 2**30)
    assert (tmp_path / "keep.txt").exists()


# ---- 4. RangeReader block cache ---------------------------------------------
def test_rangereader_block_cache(tmp_path, monkeypatch):
    import imagecodecs
    import obstore

    nb, blk = 4, 1024
    rng = np.random.default_rng(0)
    planes = rng.integers(-128, 128, (nb, blk, blk), dtype=np.int8)
    comp = [bytes(imagecodecs.zstd_encode(p.tobytes())) for p in planes]
    lens = np.array([len(c) for c in comp], np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)[:-1]]) + 7   # arbitrary header gap
    blob = b"\0" * 7 + b"".join(comp)

    calls = []

    async def fake_get_range(store, path, start, length):
        calls.append((path, start, length))
        return blob[start:start + length]

    monkeypatch.setattr(obstore, "get_async", _as_get_async(fake_get_range))

    rd = RangeReader(block_cache=tmp_path / "bc")
    key = "tiles/fake.tiff"
    rd._layout[key] = (offs, lens, 1, 1, nb, True)
    rd._etag[key] = '"v1"'
    tile = SourceTile(key, 2024, 32632, blk, blk, blk, 10.0, 0.0, -10.0, 0.0)

    a = asyncio.run(rd.read_block(tile, 0, 0))
    assert np.array_equal(a, planes)
    assert (rd.cache_misses, rd.cache_hits, len(calls)) == (1, 0, nb)
    files = list((tmp_path / "bc").glob("*.zst64"))
    assert len(files) == 1 and files[0].stat().st_size == int(lens.sum())
    assert not list((tmp_path / "bc").glob("*.part"))

    b = asyncio.run(rd.read_block(tile, 0, 0))
    assert np.array_equal(b, planes)
    assert (rd.cache_hits, rd.cache_misses, len(calls)) == (1, 1, nb)

    # truncated cache file -> miss and refetch (and the file is repaired)
    files[0].write_bytes(files[0].read_bytes()[:-5])
    c = asyncio.run(rd.read_block(tile, 0, 0))
    assert np.array_equal(c, planes)
    assert (rd.cache_misses, len(calls)) == (2, 2 * nb)
    assert files[0].stat().st_size == int(lens.sum())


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
