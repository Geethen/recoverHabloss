"""Benchmark rumi against the engine's existing local read paths.

    export PYTHONPATH=~/.cache/inferenceengine/rumi_pkg   # see rumi_io.py
    V=/home/geethen.singh/.pixi/envs/geo/bin/python
    $V -m inferenceengine.bench_rumi codec                  # sizes on real source blocks
    $V -m inferenceengine.bench_rumi prepare --aoi oslo_x6  # GeoTIFF patch -> rumi
    $V -m inferenceengine.bench_rumi read --aoi oslo_x6     # AOI -> int8 on the GPU
    $V -m inferenceengine.bench_rumi e2e --aoi oslo_x6      # full maps + pixel identity

Arms (read, e2e):
  stream_cache  stream mode, warm compressed-block cache (the source's zstd planes)
  gtiff         download mode: local int8 GeoTIFF patch, GDAL
  gtiff_planar  control: the same patch, band-interleaved, predictor 2, zstd-1
  rumi_cpu      rumi patch, CPU decode, drop-in reader
  rumi_gpu      rumi patch, decoded into CUDA memory

``read`` times every window of both years from disk to an int8 tensor on the
GPU, synchronised, no model. ``--cold`` drops the arm's files from the page
cache (posix_fadvise) before each repeat. Arms are interleaved and their order
rotates between repeats.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import numpy as np

from . import rumi_io
from .__main__ import aoi_bbox
from .download import _LocalIndex, download_patch, patch_paths
from .engine import YEARS, SharedBlocks, fetch_window, resolve, run_stream
from .lookup import TileLookup
from .readers import LocalReader, RangeReader

LOCAL = Path.home() / ".cache" / "inferenceengine"
ARMS = ("stream_cache", "gtiff", "gtiff_planar", "rumi_cpu", "rumi_gpu")


def range_reader():
    return RangeReader(128, layout_cache=LOCAL / "cog_layout", block_cache=LOCAL / "blocks")


def lookup():
    return TileLookup(LOCAL / "tile_lookup")


def paths_for(args, stem):
    tif = patch_paths(args.work / "gtiff", stem)
    rum = rumi_io.rumi_paths(args.work / f"rumi_t{args.tile}", stem)
    return tif, rum


def local_tifs(arm, args, stem):
    root = "gtiff_planar" if arm == "gtiff_planar" else "gtiff"
    return patch_paths(args.work / root, stem)


def write_planar(src: Path, dst: Path) -> float:
    """Band-interleaved, predictor-2 copy of a download-mode patch (verified)."""
    import rasterio
    dst.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(src) as d:
        arr, prof = d.read(), d.profile
    prof.update(interleave="band", predictor=2, compress="zstd", zstd_level=1,
                num_threads="all_cpus")
    tmp = dst.with_suffix(".part.tif")
    t = time.perf_counter()
    with rasterio.open(tmp, "w", **prof) as d:
        d.write(arr)
    t = time.perf_counter() - t
    with rasterio.open(tmp) as d:
        if not np.array_equal(d.read(), arr):
            raise RuntimeError(f"{dst}: round trip is not lossless")
    tmp.rename(dst)
    return t


def drop_cache(paths):
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


# ------------------------------------------------------------------ codec
def codec(args):
    """Compressed size of real source blocks under each codec."""
    import imagecodecs
    import rumi
    files = sorted((LOCAL / "blocks").glob("*.zst64"))
    rng = np.random.default_rng(0)
    pick = rng.choice(len(files), min(args.blocks, len(files)), replace=False)
    recipes = ("planar>zigzag>lanes", "planar>zigzag>pfor", "planar>zigzag>entropy")
    tot: dict[str, int] = {}
    used = 0
    for i in pick:
        raw = files[i].read_bytes()
        magic = b"\x28\xb5\x2f\xfd"
        starts, j = [], raw.find(magic)
        while j >= 0:
            starts.append(j)
            j = raw.find(magic, j + 4)
        if len(starts) != 64:        # magic bytes inside a payload: skip the block
            continue
        x = np.stack([np.frombuffer(imagecodecs.zstd_decode(raw[a:b]), np.int8)
                      .reshape(1024, 1024) for a, b in zip(starts, starts[1:] + [len(raw)])])
        used += 1
        add = lambda k, n: tot.__setitem__(k, tot.get(k, 0) + n)   # noqa: E731
        add("raw", x.nbytes)
        add("source (zstd, as published)", len(raw))
        add("zstd-19, no predictor",
            sum(len(imagecodecs.zstd_encode(p.tobytes(), level=19)) for p in x))
        # control: the same planar predictor + zigzag in front of plain zstd,
        # to separate what the predictor buys from what the container buys
        u = x.astype(np.uint8)
        r = u.copy()
        r[:, :, 1:] -= u[:, :, :-1]
        r[:, 1:, :] -= r[:, :-1, :].copy()
        s = r.view(np.int8)
        zz = ((s << 1) ^ (s >> 7)).view(np.uint8)
        t = args.tile
        for lvl in (1, 9, 19):       # predictor restarts per plane, frames per tile
            add(f"planar+zigzag+zstd-{lvl}", sum(
                len(imagecodecs.zstd_encode(p[r0:r0 + t, c0:c0 + t].tobytes(), level=lvl))
                for p in zz for r0 in range(0, 1024, t) for c0 in range(0, 1024, t)))
        for m in recipes:
            n = 0
            for p in x:
                for r0 in range(0, 1024, args.tile):
                    for c0 in range(0, 1024, args.tile):
                        d = np.ascontiguousarray(p[r0:r0 + args.tile, c0:c0 + args.tile])
                        g = rumi.geozl.graph(d, m, width=d.shape[1], planes=1)
                        n += len(rumi.geozl.compress(d, g))
            add(f"rumi {m}", n)
    src = tot["source (zstd, as published)"]
    rows = {k: {"MB_per_block": v / used / 1e6, "vs_source": v / src} for k, v in tot.items()}
    return {"blocks": used, "tile": args.tile, "rows": rows}


# ------------------------------------------------------------------ prepare
async def prepare(args):
    out = {}
    for aoi in args.aoi:
        bbox = aoi_bbox(aoi)
        tif, _ = paths_for(args, aoi)
        dl = await download_patch(bbox, range_reader(), args.work / "gtiff", aoi,
                                  prefetch=16, index=lookup(), interleave="pixel")
        rec = rumi_io.convert_patch(tif, args.work / f"rumi_t{args.tile}", aoi,
                                    tile=args.tile)
        planar = {}
        for y, dst in local_tifs("gtiff_planar", args, aoi).items():
            t = None if dst.exists() else write_planar(tif[y], dst)
            planar[y] = {"t_encode": t, "bytes": dst.stat().st_size}
        out[aoi] = {"download": dl, "convert": rec, "gtiff_planar": planar}
    return out


# ------------------------------------------------------------------ read
async def _read_once(arm, aoi, args):
    """All windows, both years, into int8 CUDA tensors. -> (seconds, checksum, px)."""
    import torch
    bbox = aoi_bbox(aoi)
    tif, rum = paths_for(args, aoi)
    if arm == "stream_cache":
        reader, index = range_reader(), lookup()
    elif arm.startswith("gtiff"):
        reader, index = LocalReader(args.gdal_threads), _LocalIndex(local_tifs(arm, args, aoi))
    else:
        reader, index = rumi_io.RumiPatchReader(), rumi_io.RumiIndex(rum)
    t0 = time.perf_counter()
    _, _, windows = await resolve(bbox, reader, index)
    sums, px = [], 0

    def eat(q):
        # one cheap on-device reduction per window; synchronised at the end
        for y in YEARS:
            sums.append(q[y].sum(dtype=torch.int64))

    if arm == "rumi_gpu":
        for w, q in rumi_io.gpu_windows(windows, rum, reader, ahead=args.ahead):
            eat(q)
            px += w.npix
    else:
        shared = SharedBlocks(reader, windows)
        sem = asyncio.Semaphore(args.prefetch)
        q: asyncio.Queue = asyncio.Queue(args.prefetch)

        async def producer():
            for w in windows:
                await sem.acquire()
                await q.put((w, asyncio.create_task(fetch_window(reader, w, shared))))
            await q.put(None)

        prod = asyncio.create_task(producer())
        while (item := await q.get()) is not None:
            w, task = item
            arrs = await task

            def to_dev(arrs=arrs):
                eat({y: torch.from_numpy(a).pin_memory().to("cuda", non_blocking=True)
                     for y, a in arrs.items()})
            await asyncio.to_thread(to_dev)
            sem.release()
            px += w.npix
        await prod
    torch.cuda.synchronize()
    total = int(torch.stack(sums).sum())
    dt = time.perf_counter() - t0
    if arm == "stream_cache" and reader.bytes:
        raise RuntimeError(f"stream_cache went to the network ({reader.bytes} bytes): "
                           "run it once to warm the block cache")
    return dt, total, px


def _cold_files(arm, aoi, args):
    """The arm's data files (small headers and lookup caches stay warm)."""
    tif, rum = paths_for(args, aoi)
    if arm == "stream_cache":
        return list((LOCAL / "blocks").glob("*.zst64"))
    return list((local_tifs(arm, args, aoi) if arm.startswith("gtiff") else rum).values())


async def read(args):
    import torch
    torch.zeros(1, device="cuda")
    out = {}
    for aoi in args.aoi:
        if "stream_cache" in args.arms:      # warm the block cache (may use network)
            r = range_reader()
            _, _, windows = await resolve(aoi_bbox(aoi), r, lookup())
            shared = SharedBlocks(r, windows)
            for w in windows:
                await fetch_window(r, w, shared)
        for arm in args.arms:                # warm-up: imports, pools, CUDA contexts
            await _read_once(arm, aoi, args)
        times = {a: [] for a in args.arms}
        sums = {}
        for rep in range(args.repeats):
            k = rep % len(args.arms)
            for arm in args.arms[k:] + args.arms[:k]:
                if args.cold:
                    drop_cache(_cold_files(arm, aoi, args))
                dt, total, px = await _read_once(arm, aoi, args)
                times[arm].append(dt)
                sums[arm] = (total, px)
        if len(set(sums.values())) != 1:
            raise RuntimeError(f"{aoi}: arms disagree on the data: {sums}")
        px = next(iter(sums.values()))[1]
        out[aoi] = {"cold": args.cold, "pixels": px, "arms": {
            a: {"median_s": float(np.median(t)), "min_s": min(t), "max_s": max(t),
                "mpix_per_s": px / 1e6 / float(np.median(t)),
                "disk_bytes": _disk_bytes(a, aoi, args)} for a, t in times.items()}}
    return out


def _disk_bytes(arm, aoi, args):
    if arm == "stream_cache":
        return None
    return sum(p.stat().st_size for p in _cold_files(arm, aoi, args))


# ------------------------------------------------------------------ e2e
async def e2e(args):
    from .__main__ import _load_ensemble
    from .compare import compare
    ens = _load_ensemble(5, 262_144, False, fp16=args.fp16)
    out = {}
    for aoi in args.aoi:
        bbox = aoi_bbox(aoi)
        _, rum = paths_for(args, aoi)
        stem = f"{aoi}_s2off_centre_m3s3_bf"
        ref = LOCAL / "refs" / f"{aoi}_ref"

        async def one(arm, d, aoi=aoi, bbox=bbox, rum=rum, stem=stem):
            if arm == "stream_cache":
                return await run_stream(bbox, range_reader(), ens, d, stem,
                                        prefetch=args.prefetch, index=lookup())
            if arm.startswith("gtiff"):
                return await run_stream(bbox, LocalReader(args.gdal_threads), ens, d, stem,
                                        prefetch=args.prefetch,
                                        index=_LocalIndex(local_tifs(arm, args, aoi)))
            if arm == "rumi_cpu":
                return await run_stream(bbox, rumi_io.RumiPatchReader(), ens, d, stem,
                                        prefetch=args.prefetch, index=rumi_io.RumiIndex(rum))
            return await rumi_io.run_gpu_patch(bbox, rum, ens, d, stem, ahead=args.ahead)

        for arm in args.arms:
            await one(arm, args.work / "out" / "warmup" / arm)
        runs = {a: [] for a in args.arms}
        first = None
        for rep in range(args.repeats):
            k = rep % len(args.arms)
            for arm in args.arms[k:] + args.arms[:k]:
                if args.cold:
                    drop_cache(_cold_files(arm, aoi, args))
                d = args.work / "out" / f"{aoi}_{arm}_{rep}_{time.time_ns()}"
                rec = await one(arm, d)
                s = rec["stats"]
                run = {k_: s[k_] for k_ in ("t_wall", "t_gpu", "t_wait", "t_write",
                                            "windows", "pixels")}
                if ref.exists():
                    c = compare(ref, d, aoi)
                    run["differ_px"] = {layer: v["differ"] for layer, v in c.items()}
                    if not args.fp16 and any(run["differ_px"].values()):
                        raise RuntimeError(f"{aoi} {arm}: differs from {ref}: {run}")
                first = first or d
                if first != d:               # every run against the first one
                    c = compare(first, d, aoi)
                    run["differ_from_first"] = {k_: v["differ"] for k_, v in c.items()}
                    # fp32 must agree exactly. fp16 is recorded, not gated: it
                    # is approximate and stream mode cuts 1024-px windows where
                    # the patches cut 512.
                    if not args.fp16 and any(run["differ_from_first"].values()):
                        raise RuntimeError(f"{aoi} {arm}: arms disagree: {c}")
                runs[arm].append(run)
                if d != first:                   # identity is checked; keep disk flat
                    for f in d.glob("*.tif"):
                        f.unlink()
        for f in first.glob("*.tif"):
            f.unlink()
        out[aoi] = {"gdal_threads": args.gdal_threads, "prefetch": args.prefetch,
                    "cold": args.cold, "fp16": args.fp16, "reference": str(ref) if ref.exists() else None,
                    "arms": {a: {"median_wall_s": float(np.median([r["t_wall"] for r in rs])),
                                 "median_gpu_s": float(np.median([r["t_gpu"] for r in rs])),
                                 "median_wait_s": float(np.median([r["t_wait"] for r in rs])),
                                 "runs": rs} for a, rs in runs.items()}}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["codec", "prepare", "read", "e2e"])
    p.add_argument("--aoi", nargs="+", default=["oslo"])
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--prefetch", type=int, default=16)
    p.add_argument("--ahead", type=int, default=2, help="rumi_gpu windows read early")
    p.add_argument("--fp16", action="store_true",
                   help="e2e: the engine's approximate fp16 path (maps differ from "
                        "the reference, but must differ equally in every arm)")
    p.add_argument("--gdal-threads", type=int, default=8,
                   help="LocalReader threads for the gtiff arms (the engine's own "
                        "download mode passes --concurrency, default 128)")
    p.add_argument("--tile", type=int, default=rumi_io.TILE)
    p.add_argument("--blocks", type=int, default=24, help="codec: source blocks sampled")
    p.add_argument("--cold", action="store_true", help="drop page cache before each run")
    p.add_argument("--work", type=Path, default=LOCAL / "rumi")
    p.add_argument("--json", type=Path, default=None)
    args = p.parse_args()
    res = codec(args) if args.stage == "codec" else \
        asyncio.run({"prepare": prepare, "read": read, "e2e": e2e}[args.stage](args))
    text = json.dumps(res, indent=1, default=str)
    print(text)
    if args.json:
        args.json.write_text(text)


if __name__ == "__main__":
    main()
