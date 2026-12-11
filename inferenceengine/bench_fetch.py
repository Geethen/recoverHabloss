"""Fetch-layer microbenchmark: the same Oslo blocks through each strategy.

    python -m inferenceengine.bench_fetch [--repeats 2]

Strategies (all decode to the same int8 bytes; checked against async_tiff):

* ``async_tiff``       -- ``TIFF.fetch_tile`` per block, N blocks in flight.
* ``ranges_tile``      -- obstore ``get_ranges_async``: one range per (band, block),
                          no coalescing beyond obstore's own; zstd via imagecodecs.
* ``ranges_row``       -- one range per (band, block-row): in this planar COG a
                          band's blocks are contiguous row-major (8-byte leaders),
                          so the blocks of a window row are ONE request per band.
* ``ranges_row_sync``  -- the same requests through sync ``obstore.get_range`` in
                          a thread pool (the ~1 MB-payload crossover: threads beat
                          one event loop on large reads, measured on sentinel-cogs).
* ``gdal``             -- rasterio windowed read of each block over /vsis3/.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .readers import BUCKET, REGION

KEY = "tge-labs/aef/v1/annual/2018/32N/xpa7jldu105rhe9q6-0000008192-0000008192.tiff"


async def oslo_blocks():
    from .__main__ import make_reader  # noqa: I001  (puts src/ on sys.path, so first)
    from .engine import resolve
    from infer_cities import CITY_AOIS

    _, _, wins = await resolve(CITY_AOIS["oslo"], make_reader("async_tiff", 16))
    return sorted({(br.by, br.bx) for w in wins for br in w.reads[2018]})


def zstd_planes(buf: bytes | memoryview, lengths, offsets_rel, block=1024):
    import imagecodecs
    return [np.frombuffer(imagecodecs.zstd_decode(buf[o:o + n]), np.int8)
            .reshape(block, block) for o, n in zip(offsets_rel, lengths)]


async def run(strategy, blocks, conc, ifd_off, ifd_len, tif, store, nbx=8, nb=64):
    import obstore
    t0 = time.perf_counter()
    nbytes = 0
    out = {}
    # network concurrency (sem) and decode threads are separate knobs, except
    # for the arms whose threads ARE the requests
    pool = ThreadPoolExecutor(conc if strategy in ("gdal", "ranges_row_sync") else 8)
    loop = asyncio.get_running_loop()
    sem = asyncio.Semaphore(conc)

    if strategy == "async_tiff":
        async def one(by, bx):
            async with sem:
                t = await tif.fetch_tile(bx, by, 0)
            out[(by, bx)] = np.asarray(await t.decode())
        await asyncio.gather(*(one(*b) for b in blocks))
    elif strategy == "gdal":
        import os

        import rasterio
        from rasterio.windows import Window
        os.environ.update(AWS_NO_SIGN_REQUEST="YES", AWS_REGION=REGION,
                          GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR")
        import threading
        tl = threading.local()

        def rd(by, bx):
            if not hasattr(tl, "ds"):
                tl.ds = rasterio.open(f"/vsis3/{BUCKET}/{KEY}")
            return tl.ds.read(window=Window(bx * 1024, by * 1024, 1024, 1024))
        res = await asyncio.gather(*(loop.run_in_executor(pool, rd, *b) for b in blocks))
        out = dict(zip(blocks, res))
    else:
        # group requests
        if strategy == "ranges_tile":
            groups = [(b, [blk]) for b in range(nb) for blk in blocks]
        else:
            rows = {}
            for by, bx in blocks:
                rows.setdefault(by, []).append(bx)
            groups = []
            for b in range(nb):
                for by, bxs in rows.items():
                    bxs = sorted(bxs)
                    # split into contiguous runs
                    run_ = [bxs[0]]
                    for x in bxs[1:]:
                        if x == run_[-1] + 1:
                            run_.append(x)
                        else:
                            groups.append((b, [(by, v) for v in run_])); run_ = [x]
                    groups.append((b, [(by, v) for v in run_]))
        planes = {}

        def span(b, blks):
            idx = [b * nbx * nbx + by * nbx + bx for by, bx in blks]
            s = int(ifd_off[idx[0]]); e = int(ifd_off[idx[-1]] + ifd_len[idx[-1]])
            return s, e, [int(ifd_off[i]) - s for i in idx], [int(ifd_len[i]) for i in idx]

        def decode_into(b, blks, buf, rel, lens):
            for blk, p in zip(blks, zstd_planes(memoryview(buf), lens, rel)):
                planes[(blk, b)] = p

        if strategy == "ranges_row_sync":
            def get(b, blks):
                s, e, rel, lens = span(b, blks)
                buf = obstore.get_range(store, KEY, start=s, end=e)
                decode_into(b, blks, buf, rel, lens)
                return e - s
            nbytes = sum(await asyncio.gather(*(loop.run_in_executor(pool, get, b, g)
                                                for b, g in groups)))
        else:
            async def get(b, blks):
                s, e, rel, lens = span(b, blks)
                async with sem:
                    buf = await obstore.get_range_async(store, KEY, start=s, end=e)
                await loop.run_in_executor(pool, decode_into, b, blks, buf, rel, lens)
                return e - s
            nbytes = sum(await asyncio.gather(*(get(b, g) for b, g in groups)))
        for blk in blocks:
            out[blk] = np.stack([planes[(blk, b)] for b in range(nb)])
    pool.shutdown()
    return time.perf_counter() - t0, nbytes, out


async def main_async(args):
    from async_tiff import TIFF
    from obstore.store import S3Store
    blocks = await oslo_blocks()
    print('blocks', blocks)
    store = S3Store(BUCKET, region=REGION, skip_signature=True)
    tif = await TIFF.open(KEY, store=store)
    ifd = tif.ifds[0]
    off, ln = np.array(ifd.tile_offsets), np.array(ifd.tile_byte_counts)
    ref = None
    rows = []
    for rep in range(args.repeats):
        for strat, conc in args.arms:
            dt, nbytes, out = await run(strat, blocks, conc, off, ln, tif, store)
            if ref is None:
                ref = out
            same = all(np.array_equal(ref[b], out[b]) for b in blocks)
            nbytes = nbytes or int(sum(ln[[b * 64 + by * 8 + bx for b in range(64)
                                            for by, bx in blocks]]))
            rows.append({"strategy": strat, "conc": conc, "rep": rep, "s": round(dt, 2),
                         "MB": round(nbytes / 1e6, 1), "MBps": round(nbytes / 1e6 / dt, 1),
                         "identical": same})
            print(json.dumps(rows[-1]), flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--arms", default="async_tiff:6,ranges_tile:64,ranges_row:32,"
                   "ranges_row:128,ranges_row_sync:32,gdal:6")
    a = p.parse_args()
    a.arms = [(s.split(":")[0], int(s.split(":")[1])) for s in a.arms.split(",")]
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
