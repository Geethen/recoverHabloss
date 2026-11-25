"""EXPERIMENT: rumi (asterisk-labs, ``rumi-eo``) as the local patch format.

rumi cannot read the source AlphaEarth COGs (it decodes only its own OpenZL
frames), so this replaces ``download.py``'s local int8 GeoTIFF, not the stream:
the patch is converted once, then read either

* on the CPU, as a drop-in engine reader (``RumiPatchReader``), or
* decoded straight into CUDA memory (``run_gpu_patch``), skipping the host
  array and the engine's host-to-device copy.

The bytes are lossless, so maps must be pixel-identical to the deployed path.

``rumi`` is not in the geo env (GPL-3.0, pre-1.0 file format). Install it beside
the env, not into it (a venv breaks the env's PROJ lookup):

    python -m pip install --no-deps --target ~/.cache/inferenceengine/rumi_pkg rumi-eo==0.32.0
    export PYTHONPATH=~/.cache/inferenceengine/rumi_pkg
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .engine import YEARS, Stats, WriteBehind, resolve
from .grid import SourceTile
from .readers import NODATA

RECIPE = "planar>zigzag>lanes"       # lossless; ends in a GPU-decodable stage
TILE = 512                           # download.py's GeoTIFF block, same windows
PATTERN = "b (row h) (col w) -> row col b (h w)"   # one frame per band per cell


def header_path(path: Path) -> Path:
    return Path(path).with_suffix(".rumi.hdr")


def rumi_paths(root: Path, stem: str) -> dict[int, Path]:
    return {y: Path(root) / f"{stem}_aef_{y}_int8.rumi" for y in YEARS}


def use_threads(n: int = 8) -> None:
    """Size rumi's process-wide pool (default 1). Must precede the first read:
    afterwards the size is fixed, and asking for another one is an error."""
    import rumi
    if rumi.get_num_threads() != n:
        rumi.set_num_threads(n)          # raises RumiError("state") if too late


def encode(arr: np.ndarray, path: Path, transform, epsg: int, year: int,
           tile: int = TILE, recipe: str = RECIPE, threads: int = 8) -> bytes:
    """Write ``(bands, H, W)`` to ``path`` + header sidecar; returns the header.

    Both are written under temporary names and renamed, header last, so a
    present header means a complete file.
    """
    import rumi
    path = Path(path)
    frames = rumi.frames(arr, PATTERN, tile_size=tile)
    todo = [frames[i] for i in range(frames.tiles_across * frames.tiles_down
                                     * arr.shape[0])]

    def compress(f):
        d = f.data
        # a graph holds a native context and its calls take turns: one per frame
        g = rumi.geozl.graph(d, recipe, width=d.shape[-1], planes=1)
        f.compressed = rumi.geozl.compress(d, g)

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(compress, todo))
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.part.rumi")
    tmp_h = tmp.with_suffix(".hdr.part")
    try:
        hdr = rumi.write(str(tmp), frames,
                         bands=[f"A{i:02d}" for i in range(arr.shape[0])],
                         time=[f"{year}-01-01"], transform=tuple(transform)[:6],
                         crs=epsg)
        tmp_h.write_bytes(hdr)
        header_path(path).unlink(missing_ok=True)
        tmp.rename(path)
        tmp_h.rename(header_path(path))
    finally:
        tmp.unlink(missing_ok=True)
        tmp_h.unlink(missing_ok=True)
    return hdr


def convert_patch(tif_paths: dict[int, Path], root: Path, stem: str,
                  tile: int = TILE, recipe: str = RECIPE) -> dict:
    """``download.py`` GeoTIFF patch -> rumi patch. Verifies every sample."""
    import rasterio
    import rumi
    use_threads()                    # before the round-trip read fixes the pool
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    out = rumi_paths(root, stem)
    rec = {"tile": tile, "recipe": recipe, "years": {}}
    for y, src in tif_paths.items():
        with rasterio.open(src) as d:
            arr, transform, epsg = d.read(), d.transform, d.crs.to_epsg()
        t = time.perf_counter()
        hdr = encode(arr, out[y], transform, epsg, y, tile, recipe)
        t_enc = time.perf_counter() - t
        if not np.array_equal(rumi.read(str(out[y]), hdr), arr):
            raise RuntimeError(f"{out[y]}: round trip is not lossless")
        rec["years"][y] = {"t_encode": t_enc, "raw_bytes": int(arr.nbytes),
                           "gtiff_bytes": Path(src).stat().st_size,
                           "rumi_bytes": out[y].stat().st_size,
                           "header_bytes": len(hdr)}
    rec["paths"] = {y: str(p) for y, p in out.items()}
    return rec


class RumiIndex:
    """Duck-types ``AEFIndex.query`` over a rumi patch."""

    def __init__(self, paths: dict[int, Path]):
        self.paths = paths

    async def query(self, bbox, years):
        import rumi
        p = self.paths[years]
        # transform/CRS live in the file, not in the external header
        epsg = rumi.info(str(p), header=header_path(p).read_bytes()).crs
        return [type("Hit", (), {"path": str(p), "crs_epsg": epsg})()]


class RumiPatchReader:
    """Engine reader over a rumi patch, decoding on rumi's CPU thread pool."""

    name = "rumi_cpu"

    def __init__(self, calls_in_flight: int = 4, decode_threads: int = 8):
        use_threads(decode_threads)
        self.pool = ThreadPoolExecutor(calls_in_flight)
        self._meta: dict[str, tuple] = {}

    def meta(self, path: str):
        if path not in self._meta:
            import rumi
            hdr = header_path(path).read_bytes()
            self._meta[path] = (hdr, rumi.info(path, header=hdr))
        return self._meta[path]

    async def describe(self, path: str, year: int) -> SourceTile:
        _, m = self.meta(path)
        _, h, w = m.shape[-3:]
        a, _, c, _, e, f = m.transform
        return SourceTile(path=path, year=year, epsg=m.crs, width=w, height=h,
                          block=m.tile[0], a=a, c=c, e=e, f=f)

    def _read(self, tile: SourceTile, bx: int, by: int) -> np.ndarray:
        import rumi
        hdr, _ = self.meta(tile.path)
        b = tile.block
        out = rumi.read(tile.path, hdr, window=(
            by * b, bx * b, min(b, tile.height - by * b), min(b, tile.width - bx * b)))
        if out.dtype != np.int8 or NODATA != -128:
            raise ValueError(f"{tile.path}: expected int8 with -128 nodata, got {out.dtype}")
        return out

    async def read_block(self, tile, bx, by):
        return await asyncio.get_running_loop().run_in_executor(
            self.pool, self._read, tile, bx, by)


def patch_window(w, year: int, path: str) -> tuple[int, int, int, int]:
    """``(row, col, height, width)`` in the FILE's pixels for window ``w``.

    A window's ``row0``/``col0`` are AOI coordinates; the file offset comes from
    the plan's reads, which also holds when the AOI is smaller than the patch.
    The GPU path does no stitching, so anything else (flip, partial coverage,
    several files) is refused rather than read wrongly.
    """
    reads = w.reads[year]
    if not reads or any(r.flip or r.tile.path != path for r in reads):
        raise ValueError("GPU patch path needs one north-up patch per year")
    offs = {(r.by * r.tile.block + r.src[0].start - r.dst[0].start,
             r.bx * r.tile.block + r.src[1].start - r.dst[1].start) for r in reads}
    covered = sum((r.dst[0].stop - r.dst[0].start) * (r.dst[1].stop - r.dst[1].start)
                  for r in reads)
    if len(offs) != 1 or covered != w.npix:
        raise ValueError("GPU patch path needs the patch to cover the whole window")
    (row, col), = offs
    return row, col, w.height, w.width


def gpu_windows(windows, paths: dict[int, Path], reader: RumiPatchReader,
                device: str = "cuda:0", ahead: int = 2):
    """Yield ``(window, {year: int8 cuda tensor (64, h, w)})``, ``ahead`` reads early.

    The read runs on a background thread and returns a DLPack producer; the
    torch import happens on the consumer thread, which is what makes *its*
    stream wait for the decode (rumi's contract).
    """
    import rumi
    import torch

    def read(w):
        return {y: rumi.read(str(paths[y]), reader.meta(str(paths[y]))[0],
                             window=patch_window(w, y, str(paths[y])),
                             framework="dlpack", device=device) for y in YEARS}

    with ThreadPoolExecutor(1) as pool:
        queue: list = []
        it = iter(windows)
        while True:
            while len(queue) < max(ahead, 1):
                w = next(it, None)
                if w is None:
                    break
                queue.append((w, pool.submit(read, w)))
            if not queue:
                return
            w, fut = queue.pop(0)
            yield w, {y: torch.from_dlpack(a) for y, a in fut.result().items()}


async def run_gpu_patch(bbox, paths: dict[int, Path], ensemble, out_dir: Path,
                        stem: str, ahead: int = 2, overviews: bool = True) -> dict:
    """``engine.run_stream`` for a rumi patch decoded on the GPU."""
    import torch
    from .writer import ClassMapWriter
    stats = Stats()
    t0 = time.perf_counter()
    reader = RumiPatchReader()
    geobox, _, windows = await resolve(bbox, reader, RumiIndex(paths))
    stats.t_plan = time.perf_counter() - t0
    writer = ClassMapWriter(out_dir, stem, geobox, ensemble.merged_classes,
                            ensemble.fine_classes, group=ensemble.group)
    behind = WriteBehind(stats)
    try:
        t_wait = time.perf_counter()
        for w, q in gpu_windows(windows, paths, reader, str(ensemble.device), ahead):
            t1 = time.perf_counter()
            stats.t_wait += t1 - t_wait
            outs = [x.cpu().numpy() for x in
                    ensemble(q[YEARS[0]].reshape(64, -1), q[YEARS[1]].reshape(64, -1))]
            stats.t_gpu += time.perf_counter() - t1
            behind.submit(writer, w, outs)
            stats.windows += 1
            stats.pixels += w.npix
            t_wait = time.perf_counter()
        behind.drain()
    finally:
        behind.shutdown()
        writer.close(overviews)
    stats.t_wall = time.perf_counter() - t0
    rec = {"stem": stem, "reader": "rumi_gpu", "ahead": ahead,
           "stats": stats.as_dict(), "counts": writer.summary(),
           "paths": {k: str(p) for k, p in writer.paths.items()}}
    (Path(out_dir) / f"{stem}.json").write_text(json.dumps(rec, indent=2, default=str))
    return rec
