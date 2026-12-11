"""Offline tests: row coalescing (``RangeReader.row_group`` + ``SharedBlocks``).

A synthetic planar COG body on obstore's in-memory store, laid out like the
AlphaEarth source: band-major, then block rows, then blocks, each plane behind
an 8-byte leader. Coalescing must return exactly the per-plane bytes, issue
fewer requests, respect the cap, decline dense rows, and fall back to
per-plane reads when the row fetch fails.
"""
import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

import inferenceengine.readers as R
from inferenceengine.engine import SharedBlocks
from inferenceengine.grid import SourceTile
from inferenceengine.readers import RangeReader, SourceChangedError

KEY = "tiles/planar.tiff"
NB, BLK, TX, TY = 4, 64, 3, 2


def _blob(seed=0):
    import imagecodecs
    rng = np.random.default_rng(seed)
    planes = rng.integers(-127, 128, (NB, TY, TX, BLK, BLK), dtype=np.int8)
    planes[:, :, 1] = -128                                  # a "sparse" block column
    body, offs, lens = bytearray(b"HDR" * 100), [], []
    for band in range(NB):
        for by in range(TY):
            for bx in range(TX):
                c = bytes(imagecodecs.zstd_encode(planes[band, by, bx].tobytes()))
                body += b"\0" * 8                           # the leader
                offs.append(len(body))
                lens.append(len(c))
                body += c
    return planes, bytes(body), np.array(offs, np.int64), np.array(lens, np.int64)


def _reader(tmp_path, block_cache=False, seed=0):
    import obstore
    from obstore.store import MemoryStore
    rd = RangeReader(block_cache=(tmp_path / "bc") if block_cache else None)
    rd.store = MemoryStore()
    planes, blob, offs, lens = _blob(seed)
    obstore.put(rd.store, KEY, blob)
    rd._layout[KEY] = (offs, lens, TX, TY, NB, True)
    tile = SourceTile(KEY, 2024, 32632, TX * BLK, TY * BLK, BLK, 10.0, 0.0, -10.0, 0.0)
    return rd, tile, planes


def _spy(monkeypatch):
    import obstore
    real, seen = obstore.get_async, []

    async def spy(store, path, options=None):
        seen.append(dict(options or {}))
        return await real(store, path, options=options)
    monkeypatch.setattr(obstore, "get_async", spy)
    return seen


def _shared(rd, tile, rows=tuple(range(TY)), cols=tuple(range(TX))):  # noqa: B008
    brs = [SimpleNamespace(tile=tile, bx=bx, by=by) for by in rows for bx in cols]
    windows = [SimpleNamespace(reads={2024: [br]}) for br in brs]
    return SharedBlocks(rd, windows), brs


async def _all(shared, brs):
    return await asyncio.gather(*(shared.get(br) for br in brs))


def test_row_group_is_the_per_plane_bytes_in_fewer_requests(tmp_path, monkeypatch):
    rd, tile, planes = _reader(tmp_path)
    seen = _spy(monkeypatch)
    shared, brs = _shared(rd, tile)
    got = asyncio.run(_all(shared, brs))
    for br, blk in zip(brs, got):
        assert np.array_equal(blk, planes[:, br.by, br.bx])
    # one merged range per (band, row): planes of a band's row are 8 bytes apart
    assert len(seen) == NB * TY == rd.requests
    assert rd.coalesced_rows == TY
    etag = rd._etag[KEY]
    assert all(o.get("if_match") == etag for o in seen)
    assert not shared.row_live and shared.row_failures == 0


def test_cap_splits_ranges(tmp_path, monkeypatch):
    rd, tile, planes = _reader(tmp_path)
    one = int(rd._layout[KEY][1].max())
    monkeypatch.setattr(R, "COALESCE_CAP", 2 * one)
    seen = _spy(monkeypatch)
    shared, brs = _shared(rd, tile)
    got = asyncio.run(_all(shared, brs))
    assert all(np.array_equal(b, planes[:, br.by, br.bx]) for br, b in zip(brs, got))
    lengths = [o["range"][1] - o["range"][0] for o in seen]
    assert max(lengths) <= 2 * one
    assert NB * TY < len(seen) < NB * TY * TX


def test_dense_row_keeps_per_plane_reads(tmp_path, monkeypatch):
    rd, tile, planes = _reader(tmp_path)
    monkeypatch.setattr(R, "COALESCE_ROW_MAX", 10)
    seen = _spy(monkeypatch)
    shared, brs = _shared(rd, tile)
    got = asyncio.run(_all(shared, brs))
    assert all(np.array_equal(b, planes[:, br.by, br.bx]) for br, b in zip(brs, got))
    assert len(seen) == NB * TY * TX and rd.coalesced_rows == 0


def test_single_planned_block_is_not_grouped(tmp_path, monkeypatch):
    rd, tile, planes = _reader(tmp_path)
    seen = _spy(monkeypatch)
    shared, brs = _shared(rd, tile, rows=[1], cols=[2])     # an AOI using one block
    (blk,) = asyncio.run(_all(shared, brs))
    assert np.array_equal(blk, planes[:, 1, 2])
    assert len(seen) == NB and rd.coalesced_rows == 0


def test_only_planned_blocks_are_fetched(tmp_path, monkeypatch):
    rd, tile, planes = _reader(tmp_path)
    _spy(monkeypatch)
    shared, brs = _shared(rd, tile, rows=[0], cols=[0, 1])  # block 2 not planned
    asyncio.run(_all(shared, brs))
    off, ln = rd._layout[KEY][:2]
    planned = sum(int(ln[b * TX * TY + bx]) for b in range(NB) for bx in (0, 1))
    assert planned <= rd.bytes <= planned + 8 * NB          # + the leaders between


def test_failed_row_falls_back_to_per_plane(tmp_path, monkeypatch):
    rd, tile, planes = _reader(tmp_path)

    async def boom(*a, **k):
        raise IOError("row stalled")
    monkeypatch.setattr(rd, "row_group", boom)
    shared, brs = _shared(rd, tile)
    got = asyncio.run(_all(shared, brs))
    assert all(np.array_equal(b, planes[:, br.by, br.bx]) for br, b in zip(brs, got))
    assert shared.row_failures == TY                        # logged once per row


def test_short_merged_body_falls_back(tmp_path, monkeypatch):
    rd, tile, planes = _reader(tmp_path)
    real = rd._get

    async def short(key, start, length, etag):
        buf = await real(key, start, length, etag)
        return buf[:-1] if length > int(rd._layout[KEY][1].max()) else buf
    monkeypatch.setattr(rd, "_get", short)
    shared, brs = _shared(rd, tile)
    got = asyncio.run(_all(shared, brs))
    assert all(np.array_equal(b, planes[:, br.by, br.bx]) for br, b in zip(brs, got))
    assert shared.row_failures == TY


def test_republished_object_still_fails_the_tile(tmp_path):
    import obstore
    rd, tile, planes = _reader(tmp_path)
    asyncio.run(rd.etag_of(KEY))                            # pins version 1
    obstore.put(rd.store, KEY, _blob(1)[1])                 # republished in place
    shared, brs = _shared(rd, tile)
    with pytest.raises(SourceChangedError):
        asyncio.run(_all(shared, brs))


def test_cached_blocks_are_not_refetched(tmp_path, monkeypatch):
    rd, tile, planes = _reader(tmp_path, block_cache=True)
    asyncio.run(rd.read_block(tile, 0, 0))                  # block (0,0) now cached
    seen = _spy(monkeypatch)
    shared, brs = _shared(rd, tile, rows=[0])
    got = asyncio.run(_all(shared, brs))
    assert all(np.array_equal(b, planes[:, br.by, br.bx]) for br, b in zip(brs, got))
    assert len(seen) == NB                                  # blocks 1-2 merged per band
    assert rd.cache_hits >= 1


def test_republished_object_fails_without_a_fallback_storm(tmp_path, monkeypatch):
    import obstore
    rd, tile, planes = _reader(tmp_path)
    asyncio.run(rd.etag_of(KEY))
    obstore.put(rd.store, KEY, _blob(1)[1])
    seen = _spy(monkeypatch)
    shared, brs = _shared(rd, tile, rows=[0])
    with pytest.raises(SourceChangedError, match="republished"):
        asyncio.run(_all(shared, brs))
    # only the row's merged ranges went out: no per-plane 412s after them
    assert len(seen) <= NB and rd.source_changed == 1 and KEY in rd._changed
    assert shared.row_failures == 0


def test_blocks_shared_by_windows_fetch_the_row_once_and_free_it(tmp_path, monkeypatch):
    rd, tile, planes = _reader(tmp_path)
    seen = _spy(monkeypatch)
    brs = [SimpleNamespace(tile=tile, bx=bx, by=0) for bx in range(TX)]
    # mismatched grids: every block is read by two windows
    windows = [SimpleNamespace(reads={2024: [br]}) for br in brs for _ in range(2)]
    shared = SharedBlocks(rd, windows)
    calls = []
    real = rd.row_group

    async def counted(*a):
        calls.append(a)
        return await real(*a)
    monkeypatch.setattr(rd, "row_group", counted)

    async def go():
        return await asyncio.gather(*(shared.get(br) for br in brs for _ in range(2)))
    got = asyncio.run(go())
    assert all(np.array_equal(b, planes[:, 0, i // 2]) for i, b in enumerate(got))
    assert len(calls) == 1 and len(seen) == NB
    assert not shared.row_live and shared.row_uses[(KEY, 0)] == 0
