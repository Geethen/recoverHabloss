"""v13: one decode task per block, row merging in ``country``, download layout.

Offline, on the synthetic planar object of ``test_inferenceengine_coalesce``.
"""
import asyncio
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from test_inferenceengine_coalesce import BLK, KEY, NB, TX, TY, _reader, _spy

import inferenceengine.country as C
import inferenceengine.download as D
import inferenceengine.readers as R


# ------------------------------------------------------- one decode task a block
class CountingPool:
    """The reader's pool, with every submitted callable recorded."""

    def __init__(self, pool):
        self.pool, self.names = pool, []

    def submit(self, fn, *a):
        self.names.append(fn.__name__)
        return self.pool.submit(fn, *a)


@pytest.mark.parametrize("cached", [False, True])
def test_a_block_is_one_decode_task(tmp_path, cached):
    rd, tile, planes = _reader(tmp_path, block_cache=cached)
    if cached:
        asyncio.run(rd.read_block(tile, 0, 1))
    rd.pool = CountingPool(rd.pool)
    before = rd.decoded_bytes
    blk = asyncio.run(rd.read_block(tile, 0, 1))
    assert blk.dtype == np.int8 and np.array_equal(blk, planes[:, 1, 0])
    assert rd.pool.names.count("_decode_block") == 1
    assert len(rd.pool.names) == (2 if cached else 1)           # + the cache file's read
    assert rd.decoded_bytes - before == NB * BLK * BLK and rd.decode_s > 0
    assert rd.cache_hits == int(cached)


def test_sparse_planes_decode_to_nodata(tmp_path):
    rd, tile, planes = _reader(tmp_path)
    off, ln, *rest = rd._layout[KEY]
    ln = ln.copy()
    ln[2 * TX * TY] = 0                                         # band 2 of block (0, 0)
    rd._layout[KEY] = (off, ln, *rest)
    blk = asyncio.run(rd.read_block(tile, 0, 0))
    assert (blk[2] == R.NODATA).all()
    assert np.array_equal(blk[[0, 1, 3]], planes[[0, 1, 3], 0, 0])


def test_a_bad_frame_is_named_and_never_cached(tmp_path):
    rd, tile, _ = _reader(tmp_path, block_cache=True)
    import imagecodecs
    good = bytes(imagecodecs.zstd_encode(b"\1" * (BLK * BLK)))
    short = bytes(imagecodecs.zstd_encode(b"\1" * 10))
    with pytest.raises(ValueError, match="plane 1 decoded to 10"):
        rd._decode_block([good, short], BLK)

    async def bad(key, start, length, etag):
        return bytes(length)
    rd._get = bad
    with pytest.raises(Exception):                              # noqa: B017 - the codec's own
        asyncio.run(rd._read_block_once(tile, 0, 0, *rd._layout[KEY][:5], etag="x"))
    assert not list((tmp_path / "bc").glob("*.zst64"))


# ------------------------------------------------------------- country's blocks
def _country(rd, tile, uses, sure=None):
    keys = {(KEY, bx, by): n for (bx, by), n in uses.items()}
    return C.Blocks(rd, Counter(keys), keys if sure is None else {(KEY, *k) for k in sure})


def test_country_merges_sparse_rows_and_frees_them(tmp_path, monkeypatch):
    rd, tile, planes = _reader(tmp_path)
    seen = _spy(monkeypatch)
    cells = [(bx, by) for by in range(TY) for bx in range(TX)]
    blocks = _country(rd, tile, dict.fromkeys(cells, 2))

    async def go():
        return await asyncio.gather(*(blocks.get(tile, *k) for k in cells for _ in range(2)))
    got = asyncio.run(go())
    assert all(np.array_equal(b, planes[:, cells[i // 2][1], cells[i // 2][0]]) for i, b in enumerate(got))
    assert len(seen) == NB * TY and rd.coalesced_rows == TY and blocks.fetched == TX * TY
    assert not blocks.row_live                                  # the compressed rows are gone
    for _ in range(2):
        blocks.release([(KEY, *k) for k in cells])
    assert not blocks.live


def test_a_planned_block_never_read_does_not_hold_its_row(tmp_path):
    rd, tile, _ = _reader(tmp_path)
    blocks = _country(rd, tile, {(0, 0): 1, (1, 0): 1, (2, 0): 1})

    async def go():
        await asyncio.gather(blocks.get(tile, 0, 0), blocks.get(tile, 1, 0))
    asyncio.run(go())
    assert blocks.row_live                                      # block 2 may still come
    blocks.release([(KEY, bx, 0) for bx in range(TX)])          # its window was empty
    assert not blocks.row_live and not blocks.live
    blocks.release([(KEY, 2, 0)])                               # settling twice is harmless
    assert blocks.row_uses[KEY, 0] == 0


def test_a_fallback_zone_block_is_not_downloaded_with_the_row(tmp_path, monkeypatch):
    rd, tile, planes = _reader(tmp_path)
    _spy(monkeypatch)
    blocks = _country(rd, tile, {(0, 0): 1, (1, 0): 1, (2, 0): 1}, sure=[(0, 0), (1, 0)])

    async def go(cols):
        return await asyncio.gather(*(blocks.get(tile, bx, 0) for bx in cols))
    asyncio.run(go([0, 1]))
    ln = rd._layout[KEY][1]
    sure = sum(int(ln[b * TX * TY + bx]) for b in range(NB) for bx in (0, 1))
    assert sure <= rd.bytes <= sure + 8 * NB and not blocks.row_live
    (blk,) = asyncio.run(go([2]))                               # needed after all: on its own
    assert np.array_equal(blk, planes[:, 0, 2])


def test_sure_blocks_are_those_of_each_windows_first_zone():
    a, b = SimpleNamespace(path="a"), SimpleNamespace(path="b")
    planned = [((0, 0, 1, 1), True, [(0, {2018: [(a, 0, 0)], 2024: [(a, 1, 0)]}), (1, {2018: [(b, 5, 5)]})]),
               ((1, 0, 1, 1), True, [(1, {2018: [(b, 6, 5)]})])]
    assert C._sure(planned) == {("a", 0, 0), ("a", 1, 0), ("b", 6, 5)}


def test_a_retried_block_fetches_itself_not_the_row(tmp_path, monkeypatch):
    rd, tile, planes = _reader(tmp_path)
    blocks = _country(rd, tile, {(0, 0): 1, (1, 0): 1, (2, 0): 1})
    real, fail = rd.read_block, [True]

    async def flaky(t, bx, by, planes=None):
        if bx == 0 and fail:
            fail.pop()
            raise R.BlockReadError("reset")
        return await real(t, bx, by, planes=planes)
    monkeypatch.setattr(rd, "read_block", flaky)

    async def go(cols):
        return await asyncio.gather(*(blocks.get(tile, bx, 0) for bx in cols), return_exceptions=True)
    first = asyncio.run(go(range(TX)))
    assert isinstance(first[0], R.BlockReadError) and rd.coalesced_rows == 1
    seen = _spy(monkeypatch)
    (blk,) = asyncio.run(go([0]))
    assert np.array_equal(blk, planes[:, 0, 0])
    assert len(seen) == NB and rd.coalesced_rows == 1 and not blocks.row_live


def test_country_row_failure_and_republish(tmp_path, monkeypatch):
    import obstore
    from test_inferenceengine_coalesce import _blob
    rd, tile, planes = _reader(tmp_path)
    cells = {(bx, 0): 1 for bx in range(TX)}

    async def boom(*a, **k):
        raise IOError("stalled")

    async def go(blocks):
        return await asyncio.gather(*(blocks.get(tile, bx, 0) for bx in range(TX)))
    with monkeypatch.context() as m:
        m.setattr(rd, "row_group", boom)
        blocks = _country(rd, tile, cells)
        got = asyncio.run(go(blocks))
    assert all(np.array_equal(b, planes[:, 0, bx]) for bx, b in enumerate(got)) and blocks.row_failures == 1
    obstore.put(rd.store, KEY, _blob(1)[1])
    with pytest.raises(R.SourceChangedError):
        asyncio.run(go(_country(rd, tile, cells)))


# --------------------------------------------------------------- download mode
@pytest.fixture
def patch_world(monkeypatch):
    """``download_patch`` over two windows that split its 512 px output tiles."""
    from affine import Affine
    from odc.geo.geobox import GeoBox

    from inferenceengine.engine import YEARS
    H, W = 700, 900
    rng = np.random.default_rng(3)
    smooth = np.cumsum(rng.integers(-2, 3, (64, H, W)), axis=2)
    data = {y: np.clip(smooth + k, -127, 127).astype(np.int8) for k, y in enumerate(YEARS)}
    for a in data.values():
        a[:, :40, :50] = R.NODATA
    gb = GeoBox((H, W), Affine(10, 0, 500000, 0, -10, 6600000), "EPSG:32632")
    wins = [SimpleNamespace(row0=r, col0=c, height=min(400, H - r), width=min(333, W - c), reads={})
            for r in range(0, H, 400) for c in range(0, W, 333)]

    async def resolve(*a):
        return gb, None, wins

    async def fetch(reader, w, shared):
        return {y: a[:, w.row0:w.row0 + w.height, w.col0:w.col0 + w.width] for y, a in data.items()}
    monkeypatch.setattr(D, "resolve", resolve)
    monkeypatch.setattr(D, "fetch_window", fetch)
    return data


def test_both_download_layouts_hold_the_same_pixels(patch_world, tmp_path):
    sizes = {}
    for layout in ("band", "pixel"):
        rec = asyncio.run(D.download_patch(None, object(), tmp_path / layout, "t", interleave=layout))
        sizes[layout] = rec["bytes_on_disk"]
        for y, p in D.patch_paths(tmp_path / layout, "t").items():
            with rasterio.open(p) as d:
                assert d.profile["interleave"] == layout and d.nodata == R.NODATA
                assert d.tags(ns="IMAGE_STRUCTURE").get("PREDICTOR", "1") == ("2" if layout == "band" else "1")
                assert d.dtypes[0] == "int8" and np.array_equal(d.read(), patch_world[y])
    assert sizes["band"] < sizes["pixel"]


def test_the_default_layout_is_by_band_and_an_old_patch_is_reused(patch_world, tmp_path):
    asyncio.run(D.download_patch(None, object(), tmp_path, "old", interleave="pixel"))
    assert asyncio.run(D.download_patch(None, object(), tmp_path, "old"))["cached"]
    asyncio.run(D.download_patch(None, object(), tmp_path, "new"))
    rd = R.LocalReader()
    blocks = {}
    for stem, layout in (("old", "pixel"), ("new", "band")):
        p = D.patch_paths(tmp_path, stem)[2024]
        with rasterio.open(p) as d:
            assert d.profile["interleave"] == layout
        t = asyncio.run(rd.describe(str(p), 2024))
        assert t.block == 512
        blocks[stem] = asyncio.run(rd.read_block(t, 1, 1))
    assert np.array_equal(blocks["old"], blocks["new"])
    assert np.array_equal(blocks["new"], patch_world[2024][:, 512:, 512:])


def test_local_reads_use_few_threads():
    assert 1 <= R.LocalReader().pool._max_workers <= 8
    assert R.LocalReader(3).pool._max_workers == 3
