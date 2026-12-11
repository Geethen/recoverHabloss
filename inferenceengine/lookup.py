"""Tile lookup with an on-disk answer cache, so a warm run never loads the index.

``AEFIndex.load()`` reads the whole Source Cooperative GeoParquet through
geopandas (1.25 s, every run) to answer "which tiles cover this bbox": two
rows for Oslo. The answer is a pure function of (bbox, year, index file), so
it is cached as JSON keyed on the bbox, the year and the index file's size and
mtime -- a re-downloaded index is a different key, never a stale answer.

On a miss the index is loaded ONCE per process, in a worker thread, so the
event loop keeps fetching (and the model keeps loading) while geopandas runs.

``TileLookup.query`` returns objects with ``.path`` and ``.crs_epsg``, which is
all ``engine.resolve`` reads; it duck-types ``AEFIndex.query``.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace


class TileLookup:
    def __init__(self, cache_dir: Path | None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._index = None
        self._index_path: Path | None = None
        self._load_lock = asyncio.Lock()
        self.hits = 0
        self.misses = 0

    async def _index_file(self) -> Path:
        """Local index path; downloads it only if absent (aef_loader's own cache)."""
        if self._index_path is None:
            from aef_loader import AEFIndex, DataSource
            idx = AEFIndex(source=DataSource.SOURCE_COOP)
            self._index_path = Path(await idx.download())
            self._index = idx                      # not loaded yet
        return self._index_path

    async def _loaded(self):
        async with self._load_lock:
            await self._index_file()
            if not getattr(self._index, "_gdf_loaded", False):
                await asyncio.to_thread(self._index.load)
                self._index._gdf_loaded = True
        return self._index

    def _key(self, bbox, year, index_path: Path) -> Path:
        st = index_path.stat()
        raw = json.dumps([[round(float(v), 9) for v in bbox], int(year),
                          index_path.name, st.st_size, st.st_mtime_ns])
        return self.cache_dir / (hashlib.sha1(raw.encode()).hexdigest()[:20] + ".json")

    async def query(self, bbox, years):
        year = int(years)
        path = await self._index_file()
        f = self._key(bbox, year, path) if self.cache_dir else None
        if f is not None and f.exists():
            self.hits += 1
            return [SimpleNamespace(**h) for h in json.loads(f.read_text())]
        self.misses += 1
        idx = await self._loaded()
        hits = await idx.query(bbox=bbox, years=year)
        rows = [{"path": h.path, "crs_epsg": int(h.crs_epsg)} for h in hits]
        if f is not None and rows:
            tmp = f.with_suffix(".part")
            tmp.write_text(json.dumps(rows))
            tmp.rename(f)
        return [SimpleNamespace(**h) for h in rows]
