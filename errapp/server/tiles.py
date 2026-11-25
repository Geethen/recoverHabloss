"""Tile geometry (pure; no network, no torch).

A tile is one 1024 x 1024 block of an AlphaEarth source COG (8192^2 px, 10 m, one
UTM zone, **south-up**: pixel row r spans y = f + r*10 .. f + (r+1)*10).

Tile id  = ``<epsg>_<c>_<f>_r<by>_c<bx>`` where ``c``/``f`` are the COG's origin
(x of its west edge, y of its *south* edge, metres) -- the COG id -- and ``by``,
``bx`` the block row/col in source (south-up) order. The two years' COGs have
different object keys but the same origin, which is why the id is built from the
geometry and not from a key.

The served raster is north-up: output row i is source row ``by*1024 + 1023 - i``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

BLOCK = 1024
RES = 10.0
COG_PX = 8192
NBLK = COG_PX // BLOCK

_ID = re.compile(r"^(\d+)_(-?\d+)_(-?\d+)_r(\d+)_c(\d+)$")


@dataclass(frozen=True)
class Cog:
    epsg: int
    c: float          # x of west edge
    f: float          # y of south edge (south-up origin)

    @property
    def id(self) -> str:
        return f"{self.epsg}_{int(self.c)}_{int(self.f)}"

    @property
    def extent(self):
        s = COG_PX * RES
        return (self.c, self.f, self.c + s, self.f + s)


@dataclass(frozen=True)
class Tile:
    cog: Cog
    by: int
    bx: int

    @property
    def id(self) -> str:
        return f"{self.cog.id}_r{self.by}_c{self.bx}"

    @property
    def zone(self) -> int:
        return self.cog.epsg % 100

    @property
    def bounds_utm(self):
        """(xmin, ymin, xmax, ymax) in the COG's UTM CRS."""
        s = BLOCK * RES
        x0 = self.cog.c + self.bx * s
        y0 = self.cog.f + self.by * s
        return (x0, y0, x0 + s, y0 + s)

    @property
    def transform(self):
        """North-up affine of the served raster (a, b, c, d, e, f)."""
        x0, _, _, y1 = self.bounds_utm
        return (RES, 0.0, x0, 0.0, -RES, y1)


def parse_tile_id(tid: str) -> Tile:
    m = _ID.match(tid)
    if not m:
        raise ValueError(f"bad tile id {tid!r}")
    epsg, c, f, by, bx = (int(g) for g in m.groups())
    if not (0 <= by < NBLK and 0 <= bx < NBLK):
        raise ValueError(f"block ({by},{bx}) outside the COG")
    return Tile(Cog(epsg, float(c), float(f)), by, bx)


def tile_containing(cog: Cog, x: float, y: float) -> Tile | None:
    """The block of ``cog`` holding UTM point (x, y), or None outside the COG."""
    s = BLOCK * RES
    bx = int((x - cog.c) // s)
    by = int((y - cog.f) // s)
    if not (0 <= bx < NBLK and 0 <= by < NBLK):
        return None
    return Tile(cog, by, bx)


OFFSETS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]


def neighbours(tile: Tile):
    """The 8 surrounding tiles as ``[(dy, dx, Tile | None)]``; ``None`` where the
    neighbour is in another COG (resolve it from its centre point). ``dy`` is in
    *source* (south-up) rows: dy=+1 is the tile to the north."""
    out = []
    for dy, dx in OFFSETS:
        by, bx = tile.by + dy, tile.bx + dx
        ok = 0 <= by < NBLK and 0 <= bx < NBLK
        out.append((dy, dx, Tile(tile.cog, by, bx) if ok else None))
    return out


def neighbour_centre(tile: Tile, dy: int, dx: int):
    """UTM (x, y) of the centre of the (possibly out-of-COG) neighbour block."""
    x0, y0, x1, y1 = tile.bounds_utm
    s = BLOCK * RES
    return ((x0 + x1) / 2 + dx * s, (y0 + y1) / 2 + dy * s)
