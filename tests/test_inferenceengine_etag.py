"""Offline tests: RangeReader pins one version (ETag) of each source object.

Runs against obstore's real in-memory store, which issues ETags and enforces
``If-Match`` the way S3 does (412 -> PreconditionError), so "republish the
object" is just a second ``put``.
"""
import asyncio

import numpy as np
import pytest

from inferenceengine.grid import SourceTile
from inferenceengine.provenance import raster_tags
from inferenceengine.readers import RangeReader, SourceChangedError

KEY = "tiles/fake.tiff"
NB, BLK = 3, 1024


def _blob(seed):
    import imagecodecs
    planes = np.random.default_rng(seed).integers(-127, 128, (NB, BLK, BLK), dtype=np.int8)
    comp = [bytes(imagecodecs.zstd_encode(p.tobytes())) for p in planes]
    lens = np.array([len(c) for c in comp], np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)[:-1]])
    return planes, b"".join(comp), offs, lens


def _reader(tmp_path, block_cache=True):
    import obstore
    from obstore.store import MemoryStore
    rd = RangeReader(block_cache=(tmp_path / "bc") if block_cache else None)
    rd.store = MemoryStore()
    planes, blob, offs, lens = _blob(0)
    obstore.put(rd.store, KEY, blob)
    rd._layout[KEY] = (offs, lens, 1, 1, NB, True)
    tile = SourceTile(KEY, 2024, 32632, BLK, BLK, BLK, 10.0, 0.0, -10.0, 0.0)
    return rd, tile, planes


def _spy_gets(monkeypatch):
    import obstore
    real, seen = obstore.get_async, []

    async def spy(store, path, options=None):
        seen.append(dict(options or {}))
        return await real(store, path, options=options)
    monkeypatch.setattr(obstore, "get_async", spy)
    return seen


def test_one_head_per_object_and_if_match_on_every_plane(tmp_path, monkeypatch):
    rd, tile, planes = _reader(tmp_path, block_cache=False)
    seen = _spy_gets(monkeypatch)
    assert np.array_equal(asyncio.run(rd.read_block(tile, 0, 0)), planes)
    assert np.array_equal(asyncio.run(rd.read_block(tile, 0, 0)), planes)
    assert rd.heads == 1
    etag = rd._etag[KEY]
    assert etag and len(seen) == 2 * NB
    assert all(o.get("if_match") == etag for o in seen)


def test_republished_object_fails_the_tile_without_retrying(tmp_path, monkeypatch):
    import obstore
    rd, tile, planes = _reader(tmp_path, block_cache=False)
    asyncio.run(rd.read_block(tile, 0, 0))              # pins version 1
    obstore.put(rd.store, KEY, _blob(1)[1])             # republished in place
    seen = _spy_gets(monkeypatch)
    with pytest.raises(SourceChangedError, match="republished"):
        asyncio.run(rd.read_block(tile, 0, 0))
    assert rd.block_retries == 0 and rd.source_changed == 1
    # later reads of the same tile fail at once, with no request at all: they
    # must not re-pin the new version under the old plan
    n = len(seen)
    with pytest.raises(SourceChangedError, match="changed since"):
        asyncio.run(rd.read_block(tile, 0, 0))
    assert len(seen) == n
    # shard cleanup forgets the key; the retry pass then pins the new version
    rd.forget(KEY)
    assert KEY not in rd._changed and KEY not in rd._etag
    planes2, _, offs2, lens2 = _blob(1)
    rd._layout[KEY] = (offs2, lens2, 1, 1, NB, True)    # what a re-describe yields
    assert np.array_equal(asyncio.run(rd.read_block(tile, 0, 0)), planes2)


def test_block_cache_is_per_version(tmp_path):
    import obstore
    rd, tile, planes = _reader(tmp_path)
    asyncio.run(rd.read_block(tile, 0, 0))
    asyncio.run(rd.read_block(tile, 0, 0))
    assert (rd.cache_misses, rd.cache_hits) == (1, 1)
    old = {p.name for p in (tmp_path / "bc").glob("*.zst64")}

    # a fresh process after a republish: same key, new ETag, so the old cached
    # block (same key, same size!) must NOT be served
    planes2, blob2, offs2, lens2 = _blob(1)
    obstore.put(rd.store, KEY, blob2)
    rd2 = RangeReader(block_cache=tmp_path / "bc")
    rd2.store = rd.store
    rd2._layout[KEY] = (offs2, lens2, 1, 1, NB, True)
    assert np.array_equal(asyncio.run(rd2.read_block(tile, 0, 0)), planes2)
    assert (rd2.cache_hits, rd2.cache_misses) == (0, 1)
    new = {p.name for p in (tmp_path / "bc").glob("*.zst64")}
    assert len(new - old) == 1 and old <= new           # old version ages out by LRU


def _write_layout(rd, key, etag):
    f = rd._cache_file(key)
    extra = {} if etag is None else {"etag": np.array(etag)}
    np.savez(f.with_suffix(""), key=np.array(key), off=np.zeros(4, np.int64),
             len=np.ones(4, np.int64), ints=np.array([2, 2, 1, 1]),
             geo_i=np.array([BLK, BLK, BLK, 32632]),
             geo_f=np.array([10.0, 0.0, -10.0, 0.0]), **extra)
    return f


def test_layout_cache_is_used_only_for_the_same_version(tmp_path):
    rd = RangeReader(layout_cache=tmp_path / "lc")
    f = _write_layout(rd, KEY, '"v1"')
    assert rd._load_cached(KEY, 2018, '"v2"') is False
    assert rd.layout_stale == 1 and rd.cache_corrupt == 0 and f.exists()
    assert rd._load_cached(KEY, 2018, '"v1"') is True


def test_layout_cache_without_etag_is_a_quiet_miss(tmp_path):
    rd = RangeReader(layout_cache=tmp_path / "lc")
    _write_layout(rd, KEY, None)                        # written before this change
    assert rd._load_cached(KEY, 2018, '"v1"') is False
    assert rd.layout_stale == 1 and rd.cache_corrupt == 0


def test_records_and_raster_tags_carry_the_etags(tmp_path):
    rd, tile, _ = _reader(tmp_path, block_cache=False)
    asyncio.run(rd.read_block(tile, 0, 0))
    et = rd.source_etags({2018: [KEY], 2024: [KEY, "never/read.tiff"]})
    assert et == {2018: [rd._etag[KEY]], 2024: [rd._etag[KEY], None]}
    tags = raster_tags({}, {2018: [KEY]}, {2018: [rd._etag[KEY]]})
    assert tags["IE_ETAG_2018"] == rd._etag[KEY] and tags["IE_SRC_2018"] == KEY
    assert "IE_ETAG_2018" not in raster_tags({}, {2018: [KEY]})
