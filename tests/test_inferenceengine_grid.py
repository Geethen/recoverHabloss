"""Brute-force oracle tests for ``inferenceengine.grid.plan_windows``.

Each synthetic tile carries a raster whose value encodes the world position of
every pixel (lattice x/y index, plus the year).  We assemble each window exactly
as ``engine.fetch_window`` does (sentinel fill, slice block by ``src``, reverse
rows if ``flip``, paste at ``dst``), stitch windows into the AOI array, and
compare with an oracle that looks every AOI pixel up directly in the covering
tile by world coordinate.  Nothing in grid.py is mocked.
"""
from __future__ import annotations

import numpy as np
import pytest
from affine import Affine
from odc.geo.geobox import GeoBox

from inferenceengine.grid import NotAligned, SourceTile, n_blocks, plan_windows

RES, B, N = 10, 8, 40
SENT = -1


def make_tile(name, year, c, f, south_up, epsg=32632, a=RES, size=N):
    e = RES if south_up else -RES
    return SourceTile(f"{name}_{year}", year, epsg, size, size, B, a, c, e, f)


def raster(t: SourceTile) -> np.ndarray:
    """(1, H, W) int64: unique id of each pixel from its lattice cell + year."""
    rows, cols = np.mgrid[0:t.height, 0:t.width]
    ix = round(t.c / RES) + cols
    # south-lattice index of the pixel's cell
    iy = round(t.f / RES) + rows if t.e > 0 else round(t.f / RES) - rows - 1
    return (t.year * 10**12 + ix * 10**7 + iy).astype(np.int64)[None]


def aoi(x0, y0, H, W, epsg=32632):
    return GeoBox((H, W), Affine(RES, 0, x0, 0, -RES, y0), f"EPSG:{epsg}")


def assemble(windows, tiles_by_year, shape):
    """Stitch windows the way fetch_window does; returns {year: (H, W)}."""
    rasters = {t.path: raster(t) for ts in tiles_by_year.values() for t in ts}
    out = {y: np.full(shape, SENT, np.int64) for y in tiles_by_year}
    for w in windows:
        for year, reads in w.reads.items():
            arr = np.full((1, w.height, w.width), SENT, np.int64)
            for br in reads:
                t = br.tile
                blk = rasters[t.path][:, br.by * B:(br.by + 1) * B,
                                      br.bx * B:(br.bx + 1) * B]
                src = blk[:, br.src[0], br.src[1]]
                arr[:, br.dst[0], br.dst[1]] = src[:, ::-1] if br.flip else src
            out[year][w.row0:w.row0 + w.height, w.col0:w.col0 + w.width] = arr[0]
    return out


def oracle(gb, tiles, year):
    """Per AOI pixel, look the covering tile pixel up by world coordinate."""
    H, W = gb.shape.y, gb.shape.x
    x0, y0 = gb.transform.c, gb.transform.f
    out = np.full((H, W), SENT, np.int64)
    for t in tiles:
        r = raster(t)[0]
        for i in range(H):
            yc = y0 - RES * (i + 0.5)
            row = (yc - t.f) / t.e
            for j in range(W):
                col = (x0 + RES * (j + 0.5) - t.c) / t.a
                if 0 <= row < t.height and 0 <= col < t.width:
                    out[i, j] = r[int(np.floor(row)), int(np.floor(col))]
    return out


def check(gb, tiles_by_year, ref_year=None):
    ref_year = ref_year or min(tiles_by_year)
    wins = plan_windows(gb, tiles_by_year, ref_year)
    got = assemble(wins, tiles_by_year, (gb.shape.y, gb.shape.x))
    want = {year: oracle(gb, tiles, year) for year, tiles in tiles_by_year.items()}
    # A pixel is only planned where EVERY year has data (the model needs both
    # endpoints); where any year is absent, all years stay at the sentinel.
    both = np.logical_and.reduce([w != SENT for w in want.values()])
    for year in tiles_by_year:
        np.testing.assert_array_equal(got[year], np.where(both, want[year], SENT))
    return wins


C0, F0 = 500000, 6640000      # tile origin; south-up -> south edge, north-up -> north edge
TOP = F0 + N * RES            # north edge of the tile in world y


@pytest.mark.parametrize("south_up", [True, False], ids=["south_up", "north_up"])
def test_single_tile_aoi_inside_unaligned(south_up):
    f = F0 if south_up else TOP
    t = make_tile("t", 2018, C0, f, south_up)
    gb = aoi(C0 + 130, TOP - 70, 19, 17)          # 13 px / 7 px in, off block edges
    wins = check(gb, {2018: [t]})
    assert sum(w.npix for w in wins) == 19 * 17


@pytest.mark.parametrize("south_up", [True, False], ids=["south_up", "north_up"])
@pytest.mark.parametrize("x0,y0", [(C0 - 50, TOP - 100),     # off the west edge
                                   (C0 + 250, TOP + 80),     # off the north edge
                                   (C0 + 330, F0 + 90)])     # off east and south
def test_aoi_hanging_off_edges(south_up, x0, y0):
    f = F0 if south_up else TOP
    t = make_tile("t", 2018, C0, f, south_up)
    gb = aoi(x0, y0, 20, 20)
    check(gb, {2018: [t]})


def test_2x2_adjacent_tiles_south_up():
    tiles = [make_tile(f"t{i}{j}", 2018, C0 + i * N * RES, F0 + j * N * RES, True)
             for i in range(2) for j in range(2)]
    gb = aoi(C0 + 300, F0 + 2 * N * RES - 100, 37, 41)     # straddles both seams
    wins = check(gb, {2018: tiles})
    assert {br.tile.path for w in wins for br in w.reads[2018]} == {t.path for t in tiles}


def test_two_years_with_different_grids():
    ta = make_tile("a", 2018, C0, F0, True)
    tb = make_tile("b", 2024, C0 + (3 * B + 5) * RES, F0 + (3 * B + 5) * RES, True)
    gb = aoi(C0 + 280, F0 + 390, 20, 40)                 # partly outside year B
    wins = check(gb, {2018: [ta], 2024: [tb]}, ref_year=2018)
    # windows are cut on BOTH grids, so no window is left unbounded by year A
    assert any(w.reads[2024] for w in wins)
    # With mismatched grids a block of one year is necessarily split across
    # windows; each window still reads exactly one block per year, and the
    # engine's SharedBlocks makes the split cost one fetch (engine tests).
    for y in (2018, 2024):
        assert all(len(w.reads[y]) == 1 for w in wins)


@pytest.mark.parametrize("south_up", [True, False], ids=["south_up", "north_up"])
def test_each_block_read_once_per_year_when_grids_shared(south_up):
    f = F0 if south_up else TOP
    tiles = {y: [make_tile("t", y, C0, f, south_up)] for y in (2018, 2024)}
    gb = aoi(C0 + 130, TOP - 70, 25, 25)
    wins = check(gb, tiles)
    expected = set()                              # brute force: blocks under any AOI pixel
    o = oracle(gb, tiles[2018], 2018)
    for v in o[o != SENT]:
        ix, iy = int((v % 10**12) // 10**7), int(v % 10**7)
        col = ix - C0 // RES
        row = iy - F0 // RES if south_up else TOP // RES - iy - 1
        expected.add((col // B, row // B))
    for y in (2018, 2024):
        keys = [(br.bx, br.by) for w in wins for br in w.reads[y]]
        assert len(keys) == len(set(keys)), "a block was read by two windows"
        assert set(keys) == expected
    assert n_blocks(wins) == 2 * len(expected)


@pytest.mark.parametrize("south_up", [True, False], ids=["south_up", "north_up"])
def test_windows_tile_the_aoi_exactly(south_up):
    f = F0 if south_up else TOP
    t = make_tile("t", 2018, C0, f, south_up)
    gb = aoi(C0 + 130, TOP - 70, 23, 25)
    wins = plan_windows(gb, {2018: [t]}, 2018)
    cover = np.zeros((23, 25), int)
    for w in wins:
        cover[w.row0:w.row0 + w.height, w.col0:w.col0 + w.width] += 1
    assert (cover == 1).all()
    assert sum(w.npix for w in wins) == 23 * 25


def test_not_aligned_raises():
    gb = aoi(C0 + 130, TOP - 70, 10, 10)
    bad = {
        "other epsg": make_tile("t", 2018, C0, F0, True, epsg=32633),
        "origin off lattice": make_tile("t", 2018, C0 + 5, F0, True),
        "origin off lattice (y)": make_tile("t", 2018, C0, F0 + 5, True),
        "pixel size 20": make_tile("t", 2018, C0, F0, True, a=20),
    }
    for name, t in bad.items():
        if name == "pixel size 20":
            t = SourceTile(t.path, 2018, 32632, N, N, B, 20, C0, 20, F0)
        with pytest.raises(NotAligned):
            plan_windows(gb, {2018: [t]}, 2018)
