"""Window plan: which source blocks feed which pixels of the AOI grid.

The AOI grid is the deployed one -- ``aoi_geobox`` in the AOI's UTM zone,
snapped to the global 10 m lattice, north-up -- so every raster this engine
writes overlays ``infer_s2.py``'s maps exactly.

Source Cooperative's AlphaEarth COGs are 8192^2 x 64-band int8, zstd,
**band-interleaved (planar) with 1024^2 blocks**, and **south-up** (GDAL reads
their transform with ``e = +10``). So one block is 64 byte ranges and is the
natural unit of I/O; a work window is the AOI's intersection with one block of
the reference year's grid, which means a block is fetched exactly once per year
when the two years share a grid (they do: the tiles carry identical UTM bounds).

This is a *fast path*, not a reprojection: it requires every tile to be in the
AOI's CRS at the AOI's resolution with a lattice-aligned origin, in which case
nearest-neighbour reprojection is a pure copy and slicing is bit-identical to
it. Anything else (an AOI across a UTM seam) raises ``NotAligned`` and the
caller should use the reprojecting path (``infer_s2.py``).
"""
from __future__ import annotations

from dataclasses import dataclass, field


class NotAligned(ValueError):
    """A tile is not a pure pixel shift of the AOI grid."""


@dataclass(frozen=True)
class SourceTile:
    """One COG, with its affine as GDAL reads it (``e`` may be positive)."""
    path: str            # object key inside the bucket
    year: int
    epsg: int
    width: int
    height: int
    block: int           # square block edge, px
    a: float             # x pixel size
    c: float             # x of pixel (0, 0) corner
    e: float             # y pixel size (+ for south-up)
    f: float             # y of pixel (0, 0) corner


@dataclass
class BlockRead:
    """Paste ``tile`` block (bx, by), sub-slice ``src`` into window slice ``dst``."""
    tile: SourceTile
    bx: int
    by: int
    src: tuple[slice, slice]      # rows, cols inside the 1024^2 block (tile row order)
    dst: tuple[slice, slice]      # rows, cols inside the window (north-up)
    flip: bool                    # south-up source: reverse rows after slicing


@dataclass
class Window:
    row0: int
    col0: int
    height: int
    width: int
    reads: dict[int, list[BlockRead]] = field(default_factory=dict)  # year -> reads
    shard: int | None = None      # which output raster, in a multi-shard stream

    @property
    def npix(self) -> int:
        return self.height * self.width


def plan_windows(geobox, tiles_by_year: dict[int, list[SourceTile]],
                 ref_year: int) -> list[Window]:
    """Cover the AOI with windows aligned to ``ref_year``'s block grid."""
    aff = geobox.transform
    res = aff.a
    if not (aff.b == 0 and aff.d == 0 and aff.e == -res):
        raise NotAligned("AOI grid must be north-up and square")
    H, W = geobox.shape.y, geobox.shape.x
    x0, y0 = aff.c, aff.f
    epsg = geobox.crs.epsg

    for year, tiles in tiles_by_year.items():
        for t in tiles:
            if t.epsg != epsg:
                raise NotAligned(f"{t.path}: EPSG:{t.epsg} != AOI EPSG:{epsg}")
            if abs(t.a) != res or abs(t.e) != res or t.a < 0:
                raise NotAligned(f"{t.path}: pixel size ({t.a},{t.e}) != {res}")
            for off in ((x0 - t.c) / res, (y0 - t.f) / res):
                if abs(off - round(off)) > 1e-6:
                    raise NotAligned(f"{t.path}: origin is off the AOI lattice")

    def aoi_span(t: SourceTile):
        """AOI (row0, row1, col0, col1) covered by tile ``t``, clipped to AOI."""
        cols = ((t.c - x0) / res, (t.c + t.a * t.width - x0) / res)
        ys = (t.f, t.f + t.e * t.height)
        rows = ((y0 - max(ys)) / res, (y0 - min(ys)) / res)
        r0, r1 = max(0, round(rows[0])), min(H, round(rows[1]))
        c0, c1 = max(0, round(cols[0])), min(W, round(cols[1]))
        return r0, r1, c0, c1

    def block_reads(t: SourceTile, wr0, wr1, wc0, wc1) -> list[BlockRead]:
        """Every block of ``t`` that overlaps AOI rows wr0:wr1, cols wc0:wc1."""
        tr0, tr1, tc0, tc1 = aoi_span(t)
        r0, r1, c0, c1 = max(wr0, tr0), min(wr1, tr1), max(wc0, tc0), min(wc1, tc1)
        if r0 >= r1 or c0 >= c1:
            return []
        col_off = round((x0 - t.c) / res)          # tile col = AOI col + col_off
        out = []
        # tile row of AOI row i: south-up -> decreasing in i, north-up -> increasing
        flip = t.e > 0
        base = round((y0 - t.f) / t.e)             # tile-row "edge" index of AOI row 0
        def trow(i):  # tile row containing AOI row i
            return base - i - 1 if flip else base + i
        tro = sorted((trow(r0), trow(r1 - 1)))
        for by in range(tro[0] // t.block, tro[1] // t.block + 1):
            for bx in range((c0 + col_off) // t.block, (c1 - 1 + col_off) // t.block + 1):
                # tile-pixel extent of this block, intersected with the request
                br0, br1 = by * t.block, min((by + 1) * t.block, t.height)
                bc0, bc1 = bx * t.block, min((bx + 1) * t.block, t.width)
                cc0, cc1 = max(bc0, c0 + col_off), min(bc1, c1 + col_off)
                rr0, rr1 = max(br0, tro[0]), min(br1, tro[1] + 1)
                if cc0 >= cc1 or rr0 >= rr1:
                    continue
                # AOI rows those tile rows map to
                if flip:
                    a_lo, a_hi = base - 1 - (rr1 - 1), base - 1 - rr0 + 1
                else:
                    a_lo, a_hi = rr0 - base, rr1 - base
                out.append(BlockRead(
                    tile=t, bx=bx, by=by,
                    src=(slice(rr0 - br0, rr1 - br0), slice(cc0 - bc0, cc1 - bc0)),
                    dst=(slice(a_lo - wr0, a_hi - wr0),
                         slice(cc0 - col_off - wc0, cc1 - col_off - wc0)),
                    flip=flip))
        return out

    # Window boundaries: every year's block edges, in AOI pixels. Cutting on
    # the reference year alone left an area only the other year covers as one
    # unbounded window (review, Neon). Identical when the years share a grid.
    row_cuts, col_cuts = {0, H}, {0, W}
    ordered = [ref_year] + [y for y in tiles_by_year if y != ref_year]
    for t in (t for y in ordered for t in tiles_by_year[y]):
        col_off = round((x0 - t.c) / res)
        base = round((y0 - t.f) / t.e)
        for k in [*range(0, t.width, t.block), t.width]:
            v = k - col_off
            if 0 < v < W:
                col_cuts.add(v)
        for k in [*range(0, t.height, t.block), t.height]:
            v = (base - k) if t.e > 0 else (k - base)
            if 0 < v < H:
                row_cuts.add(v)
    rows, cols = sorted(row_cuts), sorted(col_cuts)

    windows = []
    for r0, r1 in zip(rows[:-1], rows[1:]):
        for c0, c1 in zip(cols[:-1], cols[1:]):
            w = Window(r0, c0, r1 - r0, c1 - c0)
            for year, tiles in tiles_by_year.items():
                w.reads[year] = [br for t in tiles
                                 for br in block_reads(t, r0, r1, c0, c1)]
            # A pixel needs BOTH years; a window one year cannot reach is all
            # nodata, and the writer leaves unwritten tiles as nodata already.
            if all(w.reads.get(y) for y in tiles_by_year):
                windows.append(w)
    return windows


def n_blocks(windows: list[Window]) -> int:
    return len({(br.tile.path, br.bx, br.by)
                for w in windows for rs in w.reads.values() for br in rs})
