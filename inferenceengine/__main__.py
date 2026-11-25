"""CLI: map an AOI with the deployed model, streaming or download-first.

    /home/geethen.singh/.pixi/envs/geo/bin/python -m inferenceengine \
        --aoi oslo [more AOIs ...] [--mode download]

Global / many-tile runs (``--tiles``; see ``global_run.sh`` for GNU parallel):

    python -m inferenceengine --tiles all --list-tiles > keys.txt
    python -m inferenceengine --tiles @chunk_0001.txt --output-dir OUT
    python -m inferenceengine --status --tiles @keys.txt --output-dir OUT
    python -m inferenceengine --retry-failed --output-dir OUT

Exit codes (tile mode): 0 every tile ended ok/empty; 3 some tiles still
failed after ``--tile-retries`` passes (their failure lines are in
``OUT/_failures/``); 4 the circuit opened (``--max-consecutive-failures``).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

from .model import REPO, DeployedEnsemble, load_deployed

# Local disk, never the CIFS share: caches there ran 36x slower (S2 extraction)
# and a rewritten large file at one path there went permanently unreadable.
LOCAL_CACHE = Path.home() / ".cache" / "inferenceengine"


def aoi_bbox(name_or_bbox: str):
    from .aois import register
    register()
    from infer_cities import CITY_AOIS
    if name_or_bbox in CITY_AOIS:
        return CITY_AOIS[name_or_bbox]
    v = tuple(float(x) for x in name_or_bbox.split(","))
    if len(v) != 4:
        raise SystemExit("--aoi is a CITY_AOIS name or 'west,south,east,north'")
    return v


def make_reader(name: str, concurrency: int, layout_cache=None, block_cache=None):
    from .readers import AsyncTiffReader, GdalReader, RangeReader
    if name == "ranges":
        return RangeReader(concurrency, layout_cache=layout_cache or None,
                           block_cache=block_cache or None)
    return {"async_tiff": AsyncTiffReader, "gdal": GdalReader}[name](concurrency)


def aoi_stem(aoi: str, bbox) -> str:
    """A named AOI is its own stem; a raw bbox gets a content hash, or every
    custom bbox would share (and silently reuse) one cached patch."""
    import hashlib
    return aoi if "," not in aoi else \
        "aoi_" + hashlib.sha1(repr(tuple(bbox)).encode()).hexdigest()[:10]


def _load_ensemble(seeds: int, sub_batch: int, tf32: bool, probs: bool = False,
                   fp16: bool = False, require_cache: bool = False):
    """Runs in a worker thread, concurrently with planning and the first fetches."""
    t = time.perf_counter()
    entry, aef_cols = load_deployed(seeds, require_cache=require_cache)
    ens = DeployedEnsemble(entry, aef_cols, sub_batch=sub_batch, probs=probs, fp16=fp16)
    if tf32:
        # Approximate: TF32 matmuls change fp32 bits. Off by default; a run with
        # it on must be read against the ~0.84 seed self-IoU floor, never as
        # "the deployed map".
        import torch
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    ens.t_load = time.perf_counter() - t
    return ens


def _read_keys(path: Path) -> list[str]:
    pre = "s3://us-west-2.opendata.source.coop/"
    keys = [ln.strip() for ln in Path(path).read_text().splitlines()
            if ln.strip() and not ln.startswith("#")]
    # sorted and de-duplicated BEFORE partitioning: a key listed twice could
    # otherwise land in two --shard-part workers and race on one output
    return sorted({k if k.startswith("s3://") else pre + k for k in keys})


def _sweep_staging(staging: Path, log) -> None:
    """Remove staging folders left by workers that no longer exist (a SIGKILL,
    a node crash): each is ``<stem>.<pid>.<rand>``, so a dead pid's folder is
    garbage. Live workers' folders are left alone."""
    import shutil
    for d in staging.iterdir():
        parts = d.name.rsplit(".", 2)
        if len(parts) != 3 or not parts[1].isdigit():
            continue
        if not Path(f"/proc/{parts[1]}").exists():
            shutil.rmtree(d, ignore_errors=True)
            log.info("removed stale staging %s", d.name)


def _setup_logging(part: str | None):
    tag = f"part {part}" if part else f"pid {os.getpid()}"
    # stderr: stdout is data (``--list-tiles``, ``--status``)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, force=True,
                        format=f"%(asctime)s {socket.gethostname()} {tag} %(levelname)s "
                               "%(message)s", datefmt="%Y-%m-%dT%H:%M:%S")


async def run_tile_worker(args):
    """``--tiles``: the persistent, resumable, tile-sharded worker (tiles.py).

    One process, one model load, every shard through one pipeline. A tile that
    fails is logged to ``OUT/_failures/`` and the others go on; after the pass
    the failed tiles get ``--tile-retries`` more passes (with backoff, model
    not reloaded). The exit code tells a driver (GNU parallel) whether any
    tile is still failed."""
    from .lookup import TileLookup
    from .pairing import TilePairs
    from .provenance import worker_provenance
    from .tiles import (CircuitOpen, FailureLog, failed_keys, list_tiles, partition,
                        run_tiles, status_report)

    _setup_logging(args.shard_part)
    log = logging.getLogger("inferenceengine")
    out = args.output_dir
    lookup = TileLookup(args.lookup_cache or None)
    index_path = args.index or await lookup._index_file()
    pairs = TilePairs(index_path)
    config = {"recipe": "s2off_centre_m3s3_bf", "seeds": args.seeds, "years": [2018, 2024],
              "fp16": bool(args.fp16), "tf32": bool(args.tf32), "probs": args.probs}

    src = args.tiles
    if args.retry_failed:
        keys = failed_keys(out, config, args.layout)
        log.info("--retry-failed: %d tiles in %s/_failures still lack a record", len(keys), out)
    elif src == "all":
        keys = list(pairs.keys)
    elif src.startswith("@"):
        keys = _read_keys(Path(src[1:]))
    else:
        keys = await list_tiles(aoi_bbox(src), lookup)
    pre = "s3://us-west-2.opendata.source.coop/"
    keys = sorted({k if k.startswith("s3://") else pre + k for k in keys})
    keys = partition(keys, args.shard_part)
    if args.list_tiles:
        print("\n".join(keys))
        return 0
    if args.status:
        print(json.dumps(status_report(out, keys, config, args.layout), indent=1))
        return 0
    if not keys:
        log.info("nothing to do")
        return 0

    ens = await asyncio.to_thread(
        _load_ensemble, args.seeds, args.sub_batch, args.tf32, bool(args.probs),
        args.fp16, not args.allow_model_fit)
    prov = worker_provenance(ens, index_path, args.shard_part, config)
    reader = make_reader(args.reader, args.concurrency, args.layout_cache,
                         args.block_cache)
    staging = args.staging_dir
    if staging:
        import shutil
        staging.mkdir(parents=True, exist_ok=True)
        _sweep_staging(staging, log)
        free = shutil.disk_usage(staging).free / 2**30
        if free < 5:
            log.warning("staging %s has %.1f GB free: a tile with --probs stages "
                        "~0.5 GB and up to 4 closes are pending", staging, free)
    flog = FailureLog(out, args.shard_part)
    log.info("%d tiles -> %s (layout %s, staging %s, model %s)", len(keys), out,
             args.layout, staging or "off", (prov.get("model") or {}).get("cache_sha256", "?")[:12])

    # SIGTERM (GNU parallel --timeout, a scheduler) cancels the run instead of
    # killing the interpreter, so the finally blocks abort open writers and
    # delete staged files; tiles in flight simply have no record yet.
    import signal
    me = asyncio.current_task()
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, me.cancel)

    summaries, todo, code = [], keys, 0
    for attempt in range(1, args.tile_retries + 2):
        try:
            if attempt > 1:
                wait = args.retry_backoff * 2 ** (attempt - 2)
                log.info("retrying %d failed tile(s) in %.0f s (pass %d)", len(todo), wait,
                         attempt)
                await asyncio.sleep(wait)
            summary = await run_tiles(
                todo, reader, ens, out, lookup, prefetch=args.prefetch,
                prob_compress=args.probs, resume=not args.no_resume or attempt > 1,
                pairs=pairs, staging_dir=staging, layout=args.layout, config=config,
                provenance=prov, failure_log=flog, attempt=attempt,
                max_consecutive_failures=args.max_consecutive_failures)
        except CircuitOpen as exc:
            log.error("circuit open: %s", exc)
            summaries.append({"attempt": attempt, "circuit_open": str(exc)})
            code = 4
            break
        except asyncio.CancelledError:
            log.error("terminated (SIGTERM) during pass %d; unfinished tiles stay pending",
                      attempt)
            summaries.append({"attempt": attempt, "terminated": True})
            code = 143
            me.uncancel()
            break
        summary["attempt"] = attempt
        summaries.append(summary)
        todo = summary["failed"]
        if not todo:
            break
    else:
        code = 3
    loop.remove_signal_handler(signal.SIGTERM)
    if code == 0 and todo:
        code = 3

    rec = {"passes": summaries, "still_failed": todo if code else [],
           "exit_code": code, "t_model_load": ens.t_load,
           "fp16": bool(args.fp16), "tf32": bool(args.tf32), "provenance": prov,
           "failure_log": str(flog.path)}
    if hasattr(reader, "decode_s"):
        rec["reader"] = {"decode_s": reader.decode_s, "requests": reader.requests,
                         "network_bytes": reader.bytes,
                         "cache_read_bytes": reader.cache_read_bytes,
                         "block_retries": reader.block_retries,
                         "cache_corrupt": reader.cache_corrupt,
                         "transport": getattr(reader, "transport", None)}
    rec["model_recoveries"] = {"oom_backoffs": ens.oom_backoffs,
                               "fp16_fallbacks": ens.fp16_fallbacks}
    part = (args.shard_part or "all").replace("/", "of")
    wdir = out / "_workers"
    wdir.mkdir(parents=True, exist_ok=True)
    from .tiles import write_json_atomic
    write_json_atomic(wdir / f"worker_{datetime.now():%Y%m%d_%H%M%S}_{socket.gethostname()}"
                             f"_{os.getpid()}_{part}.json", rec)
    log.info("exit %d: %s", code, {k: v for k, v in (summaries[-1] if summaries else {}).items()
                                   if k.startswith("shards_")})
    return code


async def run(args):
    if args.tiles or args.list_tiles or args.retry_failed or args.status:
        if not (args.tiles or args.retry_failed):
            raise SystemExit("--list-tiles/--status need --tiles")
        if args.block_cache is _UNSET:
            # A global run reads each block once: a cache only burns local disk
            # (~160 TB for the planet) and is never pruned mid-run.
            args.block_cache = None
        return await run_tile_worker(args)
    if args.block_cache is _UNSET:
        args.block_cache = LOCAL_CACHE / "blocks"
    from .download import _LocalIndex, download_patch
    from .engine import run_stream
    from .lookup import TileLookup
    from .readers import LocalReader, prune_block_cache

    t_start = time.perf_counter()
    # The model loads in a thread from the first instant: torch import, the
    # src/ imports and the cache read (~4.5 s together) overlap the index
    # lookup, the header opens and the first range requests instead of
    # preceding them. Loaded once, it serves every AOI in this process.
    ens_task = asyncio.ensure_future(asyncio.to_thread(
        _load_ensemble, args.seeds, args.sub_batch, args.tf32, bool(args.probs),
        args.fp16))
    lookup = TileLookup(args.lookup_cache or None)
    reader = make_reader(args.reader, args.concurrency, args.layout_cache,
                         args.block_cache if args.mode == "stream" else None)
    out = args.output_dir / f"engine_{datetime.now():%Y%m%d_%H%M%S}"
    recs = []
    try:
        for aoi in args.aoi:
            bbox = aoi_bbox(aoi)
            stem = aoi_stem(aoi, bbox)
            t_aoi = time.perf_counter()
            if args.mode == "stream":
                rec = await run_stream(bbox, reader, ens_task, out,
                                       f"{stem}_s2off_centre_m3s3_bf",
                                       prefetch=args.prefetch, index=lookup,
                                       prob_compress=args.probs)
            else:
                dl = await download_patch(bbox, reader, args.patch_dir, stem,
                                          prefetch=args.prefetch, index=lookup)
                paths = {int(y): Path(p) for y, p in dl["paths"].items()}
                rec = await run_stream(bbox, LocalReader(args.concurrency), ens_task, out,
                                       f"{stem}_s2off_centre_m3s3_bf",
                                       prefetch=args.prefetch, index=_LocalIndex(paths),
                                       prob_compress=args.probs)
                rec["download"] = dl
            ens = await ens_task
            rec["t_model_load"] = ens.t_load
            rec["t_aoi"] = time.perf_counter() - t_aoi
            rec["t_since_start"] = time.perf_counter() - t_start
            rec["tf32"] = bool(args.tf32)
            rec["fp16"] = bool(args.fp16)
            rec["lookup"] = {"hits": lookup.hits, "misses": lookup.misses}
            if hasattr(reader, "cache_hits"):
                rec["block_cache"] = {"hits": reader.cache_hits,
                                      "misses": reader.cache_misses,
                                      "network_mb": reader.bytes / 1e6}
            if hasattr(reader, "decode_s"):
                rec["reader"] = {"decode_s": reader.decode_s,
                                 "decoded_bytes": reader.decoded_bytes,
                                 "requests": reader.requests,
                                 "network_bytes": reader.bytes,
                                 "cache_read_bytes": reader.cache_read_bytes}
            (out / f"{rec['stem']}.json").write_text(json.dumps(rec, indent=2, default=str))
            print(json.dumps({"aoi": aoi, **{k: rec[k] for k in ("stats", "counts")}},
                             indent=1))
            recs.append(rec)
    finally:
        if not ens_task.done():
            ens_task.cancel()
    if args.mode == "stream" and args.block_cache and args.block_cache_gb > 0:
        print("block cache:", prune_block_cache(args.block_cache, args.block_cache_gb))
    print(f"-> {out}")
    return recs


_UNSET = object()


def _opt_path(v: str):
    """'' disables a cache. (Path('') is '.', which is truthy.)"""
    return Path(v) if v else None


def main():
    from project_paths import project_data_dir
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--aoi", nargs="+", default=["oslo"],
                   help="one or more CITY_AOIS names or 'west,south,east,north'; "
                        "several share one process, model, reader and caches")
    p.add_argument("--mode", choices=["stream", "download"], default="stream")
    p.add_argument("--reader", choices=["ranges", "async_tiff", "gdal"], default="ranges")
    # Defaults from the oslo_x6 sweep (16.8 Mpx, 50 blocks): 16 x 128 won both
    # repeats, 11.4/11.9 s streaming vs 16.1/16.1 s at 8 x 64, for 4.0 vs 3.9 GB
    # peak RSS. Oslo (6 windows) is too small to tell the settings apart.
    p.add_argument("--prefetch", type=int, default=16, help="windows in flight")
    p.add_argument("--concurrency", type=int, default=128,
                   help="requests in flight (ranges: per band-plane; others: per block)")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--sub-batch", type=int, default=262_144)
    p.add_argument("--output-dir", type=Path, default=project_data_dir("inference"))
    p.add_argument("--layout-cache", type=_opt_path,
                   default=LOCAL_CACHE / "cog_layout",
                   help="on-disk COG header cache for the ranges reader ('' to disable)")
    p.add_argument("--lookup-cache", type=_opt_path, default=LOCAL_CACHE / "tile_lookup",
                   help="cached bbox->tile answers, so warm runs skip the 1.25 s "
                        "index load ('' to disable)")
    p.add_argument("--block-cache", type=_opt_path, default=_UNSET,
                   help="stream mode: compressed source blocks on local disk, shared "
                        "across runs and AOIs ('' to disable). Default "
                        f"{LOCAL_CACHE / 'blocks'} for --aoi, OFF for --tiles")
    p.add_argument("--block-cache-gb", type=float, default=20.0,
                   help="evict least-recently-used blocks beyond this size (0 = never)")
    p.add_argument("--tf32", action="store_true",
                   help="APPROXIMATE: TF32 matmuls in the towers. Not the deployed "
                        "map; read against the seed self-IoU floor")
    p.add_argument("--fp16", action="store_true",
                   help="APPROXIMATE: BatchNorm folded, fp16 GEMMs (3.7x GPU, "
                        "change-IoU 0.9996 on oslo_x6). Not the deployed map")
    p.add_argument("--probs", nargs="?", const="zstd", default=None,
                   choices=["zstd", "deflate", "lerc_zstd", "jxl"],
                   help="also write per-class probabilities: *_coarse3_prob.tif (9 bands, "
                        "uint8 percent) + *_merged2_prob.vrt (4 bands, derived). zstd "
                        "is the default codec; jxl is ~35%% smaller and ~13x slower to read")
    g = p.add_argument_group("tile worker (global runs)")
    g.add_argument("--tiles", default=None,
                   help="tile-sharded persistent worker instead of --aoi: 'all' (every "
                        "2018 tile in the index), a CITY_AOIS "
                        "name or 'w,s,e,n' (every 2018 source tile it touches, all "
                        "zones), or @FILE of tile keys. One raster set per 8192^2 "
                        "tile on the tile's own grid, written into --output-dir "
                        "directly; finished tiles are skipped on restart")
    g.add_argument("--shard-part", default=None, metavar="I/N",
                   help="this node's share: every N-th tile starting at I (0-based)")
    g.add_argument("--list-tiles", action="store_true",
                   help="print the (partitioned) tile keys and exit")
    g.add_argument("--no-resume", action="store_true",
                   help="recompute tiles whose run record already exists")
    g.add_argument("--tile-retries", "--retries", dest="tile_retries", type=int, default=2,
                   help="extra passes over the tiles that failed (model not reloaded)")
    g.add_argument("--retry-backoff", type=float, default=30.0,
                   help="seconds before the first retry pass, doubling per pass")
    g.add_argument("--max-consecutive-failures", type=int, default=10,
                   help="stop the worker (exit 4) after this many tile failures in a "
                        "row -- an outage, not a bad tile (0 = never)")
    g.add_argument("--retry-failed", action="store_true",
                   help="run only the tiles in OUTPUT_DIR/_failures/*.jsonl that still "
                        "have no finished record")
    g.add_argument("--status", action="store_true",
                   help="print ok/empty/failed/pending counts for --tiles from the "
                        "records in --output-dir, and exit")
    g.add_argument("--index", type=Path, default=None,
                   help="AEF index GeoParquet to plan from (pin one copy for a whole "
                        "run; default: aef_loader's cached download)")
    g.add_argument("--layout", choices=["zone", "flat"], default="zone",
                   help="output files in OUTPUT_DIR/<utm zone>/ (default) or flat")
    g.add_argument("--staging-dir", type=_opt_path, default=LOCAL_CACHE / "staging",
                   help="write and close each tile here (local disk), then copy it "
                        "into --output-dir and rename; '' writes in place")
    g.add_argument("--allow-model-fit", action="store_true",
                   help="let a worker train the model when its cache is missing "
                        "(default: refuse -- every worker must serve the same network)")
    p.add_argument("--patch-dir", type=Path, default=LOCAL_CACHE / "aef_patches",
                   help="download mode's local patches. Keep OFF /data (CIFS): a large "
                        "file rewritten at the same path there has gone permanently EIO")
    res = asyncio.run(run(p.parse_args()))
    if isinstance(res, int) and res:
        sys.exit(res)


if __name__ == "__main__":
    main()
