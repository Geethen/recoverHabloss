"""EXPERIMENT: the Zarr mosaic (``tge-labs/aef-mosaic``) as a fewer-requests source.

    $PY -m inferenceengine.bench_mosaic --aoi oslo oslo_x6 --repeats 5

The mosaic is a Zarr v3 re-projection of the same embeddings to EPSG:4326:
``embeddings (time, 64, y, x)`` int8, 4096^2 shards of 256^2 inner chunks, each
inner chunk all 64 bands, zstd. This reads it with plain obstore range requests
(shard index, then one range per inner chunk), resamples to the deployed UTM
grid by nearest neighbour at each pixel centre, and measures against the COG
path (``RangeReader``, no block cache):

* ``fetch``: requests, bytes and seconds to hold both years of the AOI in host
  RAM on the UTM grid. Arms are interleaved and their order rotates.
  ``mosaic_merged`` joins byte-adjacent inner chunks into one request.
* ``data``: how often the int8 values agree, including at +-1 pixel shifts of
  the mosaic lookup (a registration check).
* ``maps``: the model on both inputs, compared pixel for pixel.

The resampled mosaic is NOT the deployed input: nothing here is a deployed map.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .__main__ import aoi_bbox
from .engine import YEARS, SharedBlocks, fetch_window, resolve
from .lookup import TileLookup
from .readers import BUCKET, NODATA, REGION, RangeReader

LOCAL = Path.home() / ".cache" / "inferenceengine"
PREFIX = "tge-labs/aef-mosaic/embeddings"
RES = 0.00008983111749910169
X0, Y0 = -180.0, 83.68570533713473
FIRST_YEAR = 2017
SHARD, INNER = 4096, 256
PER_SHARD = SHARD // INNER                      # inner chunks along one shard edge
INDEX_BYTES = PER_SHARD ** 2 * 16 + 4           # (offset, nbytes) u64 pairs + crc32c
MISSING = np.uint64(2**64 - 1)
MAX_MERGE = 32 * 2**20


def mosaic_pixels(geobox, w, shift=(0, 0)):
    """``(rows, cols)`` of the mosaic pixel containing each UTM pixel centre."""
    from pyproj import Transformer
    a = geobox.transform
    xs = a.c + a.a * (w.col0 + np.arange(w.width) + 0.5)
    ys = a.f + a.e * (w.row0 + np.arange(w.height) + 0.5)
    X, Y = np.meshgrid(xs, ys)
    tr = Transformer.from_crs(geobox.crs.epsg, 4326, always_xy=True)
    lon, lat = tr.transform(X.ravel(), Y.ravel())
    rows = np.floor((Y0 - lat) / RES + shift[0]).astype(np.int64)
    cols = np.floor((lon - X0) / RES + shift[1]).astype(np.int64)
    return rows, cols


def needed_chunks(lookups):
    """Sorted inner chunks ``(cy, cx)`` touched by any window."""
    keys = [np.unique((r // INNER) * 10**7 + c // INNER) for r, c in lookups]
    return [(int(k // 10**7), int(k % 10**7)) for k in np.unique(np.concatenate(keys))]


def merge_ranges(entries, max_bytes=MAX_MERGE):
    """``[(offset, length, key)]`` -> runs of byte-adjacent entries, each <= max."""
    runs: list = []
    for off, ln, key in sorted(entries):
        run = runs[-1] if runs else None
        if run and off == run[0] + run[1] and run[1] + ln <= max_bytes:
            run[1] += ln
            run[2].append((off - run[0], ln, key))
        else:
            runs.append([off, ln, [(0, ln, key)]])
    return runs


class Mosaic:
    def __init__(self, concurrency=128, decode_threads=8, merged=False):
        from obstore.store import S3Store
        self.store = S3Store(BUCKET, region=REGION, skip_signature=True)
        self.sem = asyncio.Semaphore(concurrency)
        self.pool = ThreadPoolExecutor(decode_threads)
        self.merged = merged
        self.requests = 0
        self.bytes = 0

    async def _range(self, path, **kw):
        import obstore
        async with self.sem:
            self.requests += 1
            buf = await obstore.get_range_async(self.store, path, **kw)
        self.bytes += len(buf)
        return buf

    async def _index(self, path):
        import obstore
        async with self.sem:
            self.requests += 1
            res = await obstore.get_async(
                self.store, path, options={"range": {"suffix": INDEX_BYTES}})
            buf = bytes(await res.bytes_async())
        self.bytes += len(buf)
        if len(buf) != INDEX_BYTES:
            raise ValueError(f"{path}: shard index is {len(buf)} bytes")
        return np.frombuffer(buf, "<u8", PER_SHARD ** 2 * 2).reshape(-1, 2)

    async def crop(self, year, chunks):
        """``(64, H, W)`` int8 covering ``chunks`` + its origin ``(row0, col0)``."""
        import imagecodecs
        loop = asyncio.get_running_loop()
        cy0, cx0 = min(c[0] for c in chunks), min(c[1] for c in chunks)
        ny = max(c[0] for c in chunks) - cy0 + 1
        nx = max(c[1] for c in chunks) - cx0 + 1
        # not prefilled: every chunk the lookup can touch is decoded or, if the
        # store has none, filled with nodata below. The rest is never read.
        out = np.empty((64, ny * INNER, nx * INNER), np.int8)
        shards: dict = {}
        for cy, cx in chunks:
            shards.setdefault((cy // PER_SHARD, cx // PER_SHARD), []).append((cy, cx))

        def decode(buf, cy, cx):
            raw = imagecodecs.zstd_decode(buf)
            a = np.frombuffer(raw, np.int8).reshape(64, INNER, INNER)
            r, c = (cy - cy0) * INNER, (cx - cx0) * INNER
            out[:, r:r + INNER, c:c + INNER] = a

        async def run(path, off, ln, members):
            buf = memoryview(await self._range(path, start=off, length=ln))
            await asyncio.gather(*(loop.run_in_executor(
                self.pool, decode, buf[o:o + n], *key) for o, n, key in members))

        async def shard(sy, sx, wanted):
            path = f"{PREFIX}/c/{year - FIRST_YEAR}/0/{sy}/{sx}"
            # a wholly empty shard has no object: obstore raises (not handled --
            # none of the benchmark AOIs touches one)
            index = await self._index(path)
            entries = []
            for cy, cx in wanted:
                off, ln = index[(cy % PER_SHARD) * PER_SHARD + cx % PER_SHARD]
                if off != MISSING:
                    entries.append((int(off), int(ln), (cy, cx)))
                else:
                    r, c = (cy - cy0) * INNER, (cx - cx0) * INNER
                    out[:, r:r + INNER, c:c + INNER] = NODATA
            runs = (merge_ranges(entries) if self.merged
                    else [[o, n, [(0, n, k)]] for o, n, k in entries])
            await asyncio.gather(*(run(path, *r) for r in runs))

        await asyncio.gather(*(shard(sy, sx, v) for (sy, sx), v in shards.items()))
        return out, (cy0 * INNER, cx0 * INNER)


def resample(pool, crop, origin, rows, cols, h, w):
    """Nearest-neighbour gather of ``crop`` onto one UTM window."""
    H, W = crop.shape[1:]
    r, c = rows - origin[0], cols - origin[1]
    if r.min() < 0 or c.min() < 0 or r.max() >= H or c.max() >= W:
        raise ValueError("lookup outside the fetched crop")
    idx = r * W + c
    out = np.empty((64, h * w), np.int8)

    def band(b):
        np.take(crop[b].reshape(-1), idx, out=out[b], mode="clip")

    list(pool.map(band, range(64)))
    return out.reshape(64, h, w)


async def fetch_mosaic(geobox, windows, merged, concurrency=128):
    """-> (``[{year: (64, h, w)}]`` per window, stats)."""
    m = Mosaic(concurrency, merged=merged)
    t0 = time.perf_counter()
    lookups = [mosaic_pixels(geobox, w) for w in windows]
    chunks = needed_chunks(lookups)
    t_lookup = time.perf_counter() - t0
    crops = await asyncio.gather(*(m.crop(y, chunks) for y in YEARS))
    t_fetch = time.perf_counter() - t0 - t_lookup
    out = [{y: resample(m.pool, crop, origin, r, c, w.height, w.width)
            for y, (crop, origin) in zip(YEARS, crops)}
           for w, (r, c) in zip(windows, lookups)]
    wall = time.perf_counter() - t0
    m.pool.shutdown()
    return out, {"wall_s": wall, "fetch_decode_s": t_fetch, "lookup_s": t_lookup,
                 "resample_s": wall - t_fetch - t_lookup, "requests": m.requests,
                 "network_bytes": m.bytes, "chunks_per_year": len(chunks)}


async def fetch_cog(reader_args, windows_plan, concurrency=128, prefetch=16):
    """The engine's stream byte path, collected into host RAM (no block cache)."""
    bbox, lookup = reader_args
    reader = RangeReader(concurrency, layout_cache=LOCAL / "cog_layout")
    _, _, windows = await resolve(bbox, reader, lookup)    # headers from the cache
    assert len(windows) == len(windows_plan)
    sem = asyncio.Semaphore(prefetch)
    shared = SharedBlocks(reader, windows)
    t0 = time.perf_counter()

    async def one(w):
        async with sem:
            return await fetch_window(reader, w, shared)

    out = await asyncio.gather(*(one(w) for w in windows))
    wall = time.perf_counter() - t0
    reader.pool.shutdown()
    return out, {"wall_s": wall, "requests": reader.requests,
                 "network_bytes": reader.bytes}


def data_agreement(cog, mos):
    same = full = n = valid_mismatch = 0
    abs_sum = 0
    for a, b in zip(cog, mos):
        for y in YEARS:
            x, z = a[y], b[y]
            va, vb = (x != NODATA).all(0), (z != NODATA).all(0)
            valid_mismatch += int((va != vb).sum())
            both = va & vb
            eq = x[:, both] == z[:, both]
            same += int(eq.sum())
            full += int(eq.all(0).sum())
            n += int(both.sum())
            abs_sum += int(np.abs(x[:, both].astype(np.int16) - z[:, both]).sum())
    return {"pixel_years": n, "values_equal": same / max(64 * n, 1),
            "pixels_all_64_equal": full / max(n, 1),
            "mean_abs_diff_int8": abs_sum / max(64 * n, 1),
            "valid_mask_mismatch": valid_mismatch}


async def shift_check(geobox, w, cog_w):
    """All-band pixel agreement with the mosaic lookup moved by (dr, dc) pixels."""
    m = Mosaic()
    lookups = {(dr, dc): mosaic_pixels(geobox, w, (dr, dc))
               for dr in (-1, -.5, 0, .5, 1) for dc in (-1, -.5, 0, .5, 1)}
    chunks = needed_chunks(list(lookups.values()))
    crop, origin = await m.crop(YEARS[0], chunks)
    out = {}
    for k, (r, c) in lookups.items():
        z = resample(m.pool, crop, origin, r, c, w.height, w.width)
        out[f"{k[0]:+g},{k[1]:+g}"] = float((z == cog_w[YEARS[0]]).all(0).mean())
    m.pool.shutdown()
    return out


def write_maps(ens, geobox, windows, arrays, out_dir, stem):
    from .engine import Stats, gpu_sink
    from .writer import ClassMapWriter
    wr = ClassMapWriter(out_dir, stem, geobox, ens.merged_classes, ens.fine_classes,
                        group=ens.group)
    sink = gpu_sink(ens, wr, Stats())
    for w, a in zip(windows, arrays):
        sink(w, a)
    wr.close(overviews=False)
    return wr.summary()


async def run(args):
    from .__main__ import _load_ensemble
    from .compare import compare
    ens = None if args.no_maps else _load_ensemble(5, 262_144, False)
    lookup = TileLookup(LOCAL / "tile_lookup")
    results = {}
    for aoi in args.aoi:
        bbox = aoi_bbox(aoi)
        stem = aoi if "," not in aoi else "bbox"
        geobox, _, windows = await resolve(
            bbox, RangeReader(128, layout_cache=LOCAL / "cog_layout"), lookup)
        arms = {"cog": lambda bbox=bbox, windows=windows: fetch_cog((bbox, lookup), windows),
                "mosaic": lambda geobox=geobox, windows=windows: fetch_mosaic(geobox, windows, False),
                "mosaic_merged": lambda geobox=geobox, windows=windows: fetch_mosaic(geobox, windows, True)}
        names = list(arms)
        runs = {a: [] for a in names}
        keep: dict = {}
        for rep in range(args.repeats):
            k = rep % len(names)
            for arm in names[k:] + names[:k]:
                out, stats = await arms[arm]()
                runs[arm].append(stats)
                if arm in keep:
                    for x, z in zip(keep[arm], out):
                        assert all(np.array_equal(x[y], z[y]) for y in YEARS)
                else:
                    keep[arm] = out
        for x, z in zip(keep["mosaic"], keep["mosaic_merged"]):
            assert all(np.array_equal(x[y], z[y]) for y in YEARS), "merge changed data"
        rec = {"pixels": geobox.shape.y * geobox.shape.x, "epsg": geobox.crs.epsg,
               "windows": len(windows), "fetch": {a: {
                   "median_wall_s": float(np.median([r["wall_s"] for r in rs])),
                   "min_s": min(r["wall_s"] for r in rs),
                   "max_s": max(r["wall_s"] for r in rs),
                   "requests": rs[0]["requests"],
                   "network_MB": rs[0]["network_bytes"] / 1e6,
                   **({k_: float(np.median([r[k_] for r in rs]))
                       for k_ in ("fetch_decode_s", "lookup_s", "resample_s")}
                      if a != "cog" else {}),
               } for a, rs in runs.items()}}
        rec["data"] = data_agreement(keep["cog"], keep["mosaic"])
        big = max(range(len(windows)), key=lambda i: windows[i].npix)
        rec["shift_check"] = await shift_check(geobox, windows[big], keep["cog"][big])
        if ens is not None:
            dirs = {}
            for arm in ("cog", "mosaic"):
                dirs[arm] = args.work / f"{stem}_{arm}_{time.time_ns()}"
                rec.setdefault("counts", {})[arm] = write_maps(
                    ens, geobox, windows, keep[arm], dirs[arm], stem)
            rec["maps_cog_vs_mosaic"] = compare(dirs["cog"], dirs["mosaic"], stem)
            ref = LOCAL / "refs" / f"{aoi}_ref"
            if ref.exists():          # the COG arm must BE the deployed map
                c = compare(ref, dirs["cog"], aoi)
                rec["cog_vs_reference_differ"] = {k_: v["differ"] for k_, v in c.items()}
            rec["map_dirs"] = {a: str(d) for a, d in dirs.items()}
        results[aoi] = rec
        print(json.dumps({aoi: rec}, indent=1, default=str), flush=True)
        if args.json:
            args.json.write_text(json.dumps(results, indent=1, default=str))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--aoi", nargs="+", default=["oslo"])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--no-maps", action="store_true")
    p.add_argument("--work", type=Path, default=LOCAL / "mosaic_out")
    p.add_argument("--json", type=Path, default=None)
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
