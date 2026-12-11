"""2018 -> 2024 tile pairing, read once from the AEF index's own UTM columns.

The per-tile WGS84 index query this replaces fails for whole classes of tile
on a global run (measured on the Source Cooperative index, 33,291 x 2018):

* **320 equatorial tiles** -- the index stores their WGS84 footprint with zero
  height (``wgs84_south == wgs84_north == 0``). A 52S tile at northing
  10,000,000-10,081,920 m queried by its inset lon/lat box returns only 52N
  tiles, which the same-zone filter drops: "no 2024 tile", every time.
* **56 tiles in zones 1/60** -- their corners straddle +/-180 deg, so the
  min/max lon box is ~354 deg wide and the query touches hundreds of tiles.
* **every tile** opened 2-3 neighbouring 2024 headers only to discard them.

Pairing on ``(crs, utm_west, utm_south, utm_east, utm_north)`` is exact and
needs no geometry: 33,286 tiles pair one-to-one, and the 5 that do not
overlap ANY 2024 tile in their zone (checked), so they are genuinely
``empty_no_2024``. A 2018 tile without an exact match falls back to every
2024 tile of the same CRS whose UTM rectangle overlaps it, which is what the
query path did on the cases where it worked. Building the table: ~0.3 s.
"""
from __future__ import annotations

from pathlib import Path

RECT = ["crs", "utm_west", "utm_south", "utm_east", "utm_north"]


class TilePairs:
    def __init__(self, index_path: Path, years=(2018, 2024)):
        import pyarrow.parquet as pq
        self.index_path = Path(index_path)
        self.years = tuple(years)
        df = pq.read_table(self.index_path, columns=["path", "year", *RECT]).to_pandas()
        y0, y1 = self.years
        a = df[df.year == y0]
        b = df[df.year == y1]
        self.keys: list[str] = sorted(set(a.path))
        m = a.merge(b, on=RECT, how="left", suffixes=("", "_b"))
        self.pairs: dict[str, list[str]] = {}
        for path, grp in m.groupby("path"):
            self.pairs[path] = sorted(p for p in grp["path_b"] if isinstance(p, str))
        self.fallback = 0
        for r in a.itertuples(index=False):
            if self.pairs.get(r.path):
                continue
            ov = b[(b.crs == r.crs) & (b.utm_west < r.utm_east) & (b.utm_east > r.utm_west)
                   & (b.utm_south < r.utm_north) & (b.utm_north > r.utm_south)]
            self.pairs[r.path] = sorted(ov.path)
            self.fallback += bool(len(ov))
        self.zone = dict(zip(a.path, a.crs))

    def partners(self, key: str) -> list[str]:
        """2024 keys for a 2018 key (``[]``: no 2024 data in that zone)."""
        if key not in self.pairs:
            raise KeyError(f"{key} is not a {self.years[0]} tile in {self.index_path.name}")
        return self.pairs[key]

    def unpaired(self) -> list[str]:
        return [k for k, v in self.pairs.items() if not v]
