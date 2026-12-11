"""Download-first mode: fetch the AOI patch to local int8 GeoTIFFs, then infer.

The patch is written on the AOI grid, north-up, still **raw int8** with the
-128 sentinel (dequantisation stays on the GPU), 64 bands, each band stored on
its own with a horizontal predictor: 41 % smaller than the pixel-interleaved
layout used before 2026-12-11 and twice as fast to read (README, v7 and v13).
Patches written before still work; delete them to get the new layout. A second run on the same AOI skips
the network entirely, which is the case this mode exists for: iterating on a
model over a fixed study area.
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import rasterio
from rasterio.crs import CRS as RioCRS
from rasterio.windows import Window

from .engine import YEARS, SharedBlocks, fetch_window, resolve
from .readers import NODATA


def patch_paths(cache_dir: Path, stem: str) -> dict[int, Path]:
    return {y: cache_dir / f"{stem}_aef_{y}_int8.tif" for y in YEARS}


async def download_patch(bbox, reader, cache_dir: Path, stem: str, prefetch: int = 4,
                         block: int = 512, index=None, interleave: str = "band") -> dict:
    """Write ``patch_paths``; returns timing. Re-uses existing files, of either
    ``interleave`` ("pixel" is the old layout, kept for ``bench_rumi``)."""
    paths = patch_paths(cache_dir, stem)
    if all(p.exists() for p in paths.values()):
        return {"t_download": 0.0, "cached": True, "paths": {y: str(p) for y, p in paths.items()}}
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    geobox, _, windows = await resolve(bbox, reader, index)
    prof = dict(driver="GTiff", height=geobox.shape.y, width=geobox.shape.x, count=64,
                dtype="int8", crs=RioCRS.from_epsg(geobox.crs.epsg),
                transform=geobox.transform, nodata=NODATA, tiled=True,
                blockxsize=block, blockysize=block, interleave=interleave,
                compress="zstd", zstd_level=1, BIGTIFF="IF_SAFER",
                predictor=2 if interleave == "band" else 1)
    tmp = {y: p.with_suffix(".part.tif") for y, p in paths.items()}
    dst = {y: rasterio.open(p, "w", **prof) for y, p in tmp.items()}
    sem = asyncio.Semaphore(prefetch)
    # One rasterio handle is not thread-safe, and a window can straddle an
    # output block (read-modify-write): every write goes through ONE lock.
    # The write stays inside `sem` so memory is bounded if disk lags network.
    wlock = asyncio.Lock()
    shared = SharedBlocks(reader, windows)

    async def one(w):
        async with sem:
            arrs = await fetch_window(reader, w, shared)
            win = Window(w.col0, w.row0, w.width, w.height)
            async with wlock:
                for y in YEARS:
                    await asyncio.to_thread(dst[y].write, arrs[y], window=win)

    ok = False
    try:
        await asyncio.gather(*(one(w) for w in windows))
        ok = True
    finally:
        for d in dst.values():
            d.close()
        if not ok:
            for p in tmp.values():
                p.unlink(missing_ok=True)
    for y in YEARS:            # new name, then rename: never rewrite a path in place
        tmp[y].rename(paths[y])
    return {"t_download": time.perf_counter() - t0, "cached": False,
            "bytes_on_disk": sum(p.stat().st_size for p in paths.values()),
            "paths": {y: str(p) for y, p in paths.items()}}


class _LocalIndex:
    """Duck-types ``AEFIndex.query`` over the downloaded patch."""

    def __init__(self, paths: dict[int, Path]):
        self.paths = paths

    async def query(self, bbox, years):
        with rasterio.open(self.paths[years]) as d:
            epsg = d.crs.to_epsg()
        return [type("Hit", (), {"path": str(self.paths[years]), "crs_epsg": epsg})()]
