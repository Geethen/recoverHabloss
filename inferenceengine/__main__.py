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

from .model import DeployedEnsemble, load_deployed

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


def make_reader(name: str, concurrency: int, layout_cache=None, block_cache=None,
                coalesce: bool = True):
    from .readers import AsyncTiffReader, GdalReader, RangeReader
    if name == "ranges":
        rd = RangeReader(concurrency, layout_cache=layout_cache or None,
                         block_cache=block_cache or None)
        rd.coalesce = coalesce
        return rd
    return {"async_tiff": AsyncTiffReader, "gdal": GdalReader}[name](concurrency)


def aoi_stem(aoi: str, bbox) -> str:
    """A named AOI is its own stem; a raw bbox gets a content hash, or every
    custom bbox would share (and silently reuse) one cached patch."""
    import hashlib
    return aoi if "," not in aoi else \
        "aoi_" + hashlib.sha1(repr(tuple(bbox)).encode()).hexdigest()[:10]


#: which backend serves (set from --model in main(); read by the loader thread)
MODEL = {"kind": "deployed", "dir": None, "sharpen": None, "suffix": "s2off_centre_m3s3_bf",
         "seeds": None, "sha256": None}


def _load_ensemble(seeds: int, sub_batch: int, tf32: bool, probs: bool = False,
                   fp16: bool = False, require_cache: bool = False):
    """Runs in a worker thread, concurrently with planning and the first fetches."""
    t = time.perf_counter()
    if MODEL["kind"] == "nature4":
        from .nature4 import load_nature4
        ens = load_nature4(MODEL["dir"], sub_batch, tf32, MODEL["sharpen"], fp16=fp16)
        ens.probs = bool(probs)
        if MODEL.get("conformal"):
            ens.set_conformal(MODEL["conformal"])
        ens.t_load = time.perf_counter() - t
        return ens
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
    from .tiles import (
        CircuitOpen,
        FailureLog,
        failed_keys,
        is_region_file,
        list_tiles,
        load_polygons,
        partition,
        region_tiles,
        run_tiles,
        status_report,
    )

    _setup_logging(args.shard_part)
    log = logging.getLogger("inferenceengine")
    out = args.output_dir
    lookup = TileLookup(args.lookup_cache or None)
    index_path = args.index or await lookup._index_file()
    pairs = TilePairs(index_path)
    config = {"recipe": MODEL["suffix"], "seeds": args.seeds, "years": [2018, 2024],
              "fp16": bool(args.fp16), "tf32": bool(args.tf32), "probs": args.probs}
    clip = _clip(args)
    if clip is not None:
        config.update(clip.identity())
    if args.compile and _fast_by_options(args):
        # not bit-identical to the plain forward: a resume must not mix the two
        config["compile"] = True
    if MODEL["kind"] == "nature4":
        # the persisted ensemble IS the model: its own seeds and payload hash,
        # and the sharpen alpha (changes the *_sharp pixels), decide "done"
        config.update(seeds=MODEL["seeds"], sharpen=MODEL["sharpen"],
                      model_sha256=MODEL["sha256"])
        if MODEL.get("conformal_sha256"):
            config["conformal"] = MODEL["conformal_sha256"]

    src = args.tiles
    if args.retry_failed:
        keys = failed_keys(out, config, args.layout)
        log.info("--retry-failed: %d tiles in %s/_failures still lack a record", len(keys), out)
    elif src == "all":
        keys = list(pairs.keys)
    elif src.startswith("@"):
        keys = _read_keys(Path(src[1:]))
    elif is_region_file(src):
        wide = args.clip_buffer if clip is not None and args.clip_buffer > 30 else 0.0
        keys = region_tiles(index_path, load_polygons(src, args.region_layer), buffer_m=wide)
        log.info("--tiles %s: %d tiles intersect the region", src, len(keys))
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
    if args.mosaic_only:
        return _mosaic(args, keys, log, config)

    ens = await asyncio.to_thread(
        _load_ensemble, args.seeds, args.sub_batch, args.tf32, bool(args.probs),
        args.fp16, not args.allow_model_fit)
    from .fasttiles import why_not
    slow = why_not(ens, args.probs, not args.no_cog)
    log.info("engine: %s", f"standard ({slow})" if slow else "fast")
    if slow and clip is not None:
        raise SystemExit(f"--clip/--own-zone need the fast engine, but: {slow}")
    prov = worker_provenance(ens, index_path, args.shard_part, config)
    reader = make_reader(args.reader, args.concurrency, args.layout_cache,
                         args.block_cache, coalesce=not args.no_coalesce)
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
                prob_compress=args.probs, cog=not args.no_cog,
                resume=not args.no_resume or attempt > 1,
                pairs=pairs, staging_dir=staging, layout=args.layout, config=config,
                provenance=prov, failure_log=flog, attempt=attempt, fast=not slow, clip=clip, compile=bool(config.get("compile")),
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
           "fp16": bool(args.fp16), "tf32": bool(args.tf32), "compile": bool(config.get("compile")) and not slow,
           "provenance": prov,
           "failure_log": str(flog.path)}
    if hasattr(reader, "decode_s"):
        rec["reader"] = {"decode_s": reader.decode_s, "requests": reader.requests,
                         "coalesced_rows": getattr(reader, "coalesced_rows", 0),
                         "network_bytes": reader.bytes,
                         "cache_read_bytes": reader.cache_read_bytes,
                         "block_retries": reader.block_retries,
                         "cache_corrupt": reader.cache_corrupt,
                         "heads": reader.heads, "layout_stale": reader.layout_stale,
                         "source_changed": reader.source_changed,
                         "transport": getattr(reader, "transport", None)}
    lean = getattr(ens, "_lean", None)
    rec["engine"] = "standard" if slow else "fast"
    rec["model_recoveries"] = {"oom_backoffs": ens.oom_backoffs + getattr(lean, "oom_backoffs", 0),
                               "fp16_fallbacks": ens.fp16_fallbacks + getattr(lean, "fallbacks", 0)}
    part = (args.shard_part or "all").replace("/", "of")
    wdir = out / "_workers"
    wdir.mkdir(parents=True, exist_ok=True)
    from .tiles import write_json_atomic
    write_json_atomic(wdir / f"worker_{datetime.now():%Y%m%d_%H%M%S}_{socket.gethostname()}"
                             f"_{os.getpid()}_{part}.json", rec)
    log.info("exit %d: %s", code, {k: v for k, v in (summaries[-1] if summaries else {}).items()
                                   if k.startswith("shards_")})
    if args.mosaic and not args.shard_part:
        if code == 0:
            _mosaic(args, keys, log, config)
        else:
            log.error("--mosaic skipped: %d tile(s) still failed; run --retry-failed, "
                      "then --mosaic-only", len(todo))
    return code


def _fast_by_options(args) -> bool:
    """The fast engine will run (``fasttiles.why_not`` from the options alone)."""
    return MODEL["kind"] == "nature4" and bool(args.fp16) and not MODEL["sharpen"] \
        and args.probs in (None, "zstd") and not args.no_cog


def _clip(args):
    """The ``fasttiles.Clip`` these options ask for, or None. ``--clip auto``: the
    --tiles boundary file, when the options allow the fast engine (decided from the
    options alone, so --status and --mosaic-only compare the same config)."""
    from .tiles import is_region_file
    plain = _fast_by_options(args)
    path = args.clip
    if path == "auto":
        path = args.tiles if plain and args.tiles and is_region_file(args.tiles) else None
        if args.retry_failed and not path:
            ran = [json.loads(f.read_text()) for f in sorted((args.output_dir / "_workers").glob("worker_*.json"))[-1:]]
            if ran and ((ran[0].get("provenance") or {}).get("config") or {}).get("clip"):
                raise SystemExit("--retry-failed: this run was clipped to a boundary; give the same "
                                 "--tiles FILE or --clip FILE (or --clip none)")
    elif path in ("none", ""):
        path = None
    if path is None and not args.own_zone:
        return None
    if not plain:
        raise SystemExit("--clip/--own-zone need the fast engine: --model nature4 with fp16, "
                         "no --sharpen, no --no-cog, --probs zstd or none")
    from .fasttiles import Clip
    return Clip(path, args.region_layer if path == args.tiles else None, pad=args.clip_buffer,
                own_zone=args.own_zone)


def _mosaic(args, keys, log, config):
    """``--mosaic NAME``: join this run's tiles (mosaic.py), clipped to what --tiles asked for.

    Refuses unless every requested tile has a finished record under this run's
    config: a mosaic with silent holes is worse than none."""
    from .mosaic import build_mosaic
    from .tiles import STEM_SUFFIX, is_region_file, status_report, tile_stem
    if not args.mosaic:
        raise SystemExit("--mosaic-only needs --mosaic NAME")
    if args.shard_part:
        raise SystemExit("--mosaic joins the whole run: not with --shard-part")
    st = status_report(args.output_dir, keys, config, args.layout)
    unfinished = {k: v for k, v in st.items()
                  if k not in ("total", "ok") and not k.startswith("empty")}
    if unfinished:
        raise SystemExit(f"--mosaic: not every tile is finished ({st}); run the tiles "
                         "(or --retry-failed) first")
    src = args.tiles or ""
    clip = bbox = None
    if is_region_file(src):
        clip = Path(src)
    elif src and src != "all" and not src.startswith("@"):
        bbox = aoi_bbox(src)
    rec = build_mosaic(args.output_dir, args.mosaic, suffix=STEM_SUFFIX,
                       stems={tile_stem(k) for k in keys}, crs=args.mosaic_crs,
                       clip=clip, clip_layer=args.region_layer, bbox=bbox,
                       dest=args.mosaic_dir)
    log.info("mosaic %s: EPSG:%d, %s, %.0f s -> %s", args.mosaic, rec["epsg"], rec["tiles"],
             rec["seconds"], args.mosaic_dir or args.output_dir / "mosaic")
    return 0


async def run(args):
    if args.mosaic_only and not args.tiles:
        raise SystemExit("--mosaic-only needs --tiles (the run whose tiles to join)")
    if args.mosaic and args.shard_part:
        raise SystemExit("--mosaic joins the whole run: not with --shard-part (run it once "
                         "after every shard with --mosaic-only)")
    if args.mosaic and args.retry_failed:
        raise SystemExit("--mosaic with --retry-failed would join only the retried tiles: "
                         "retry first, then --tiles ... --mosaic NAME --mosaic-only")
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
                         args.block_cache if args.mode == "stream" else None,
                         coalesce=not args.no_coalesce)
    out = args.output_dir / f"engine_{datetime.now():%Y%m%d_%H%M%S}"
    recs = []
    try:
        for aoi in args.aoi:
            bbox = aoi_bbox(aoi)
            stem = aoi_stem(aoi, bbox)
            t_aoi = time.perf_counter()
            if args.mode == "stream":
                rec = await run_stream(bbox, reader, ens_task, out,
                                       f"{stem}_{MODEL['suffix']}",
                                       prefetch=args.prefetch, index=lookup,
                                       prob_compress=args.probs, cog=not args.no_cog)
            else:
                dl = await download_patch(bbox, reader, args.patch_dir, stem,
                                          prefetch=args.prefetch, index=lookup)
                paths = {int(y): Path(p) for y, p in dl["paths"].items()}
                rec = await run_stream(bbox, LocalReader(), ens_task, out,
                                       f"{stem}_{MODEL['suffix']}",
                                       prefetch=args.prefetch, index=_LocalIndex(paths),
                                       prob_compress=args.probs, cog=not args.no_cog)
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
                                 "coalesced_rows": getattr(reader, "coalesced_rows", 0),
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
    p.add_argument("--model", choices=["deployed", "nature4"], default="deployed",
                   help="deployed = s2off_centre_m3s3_bf; nature4 = an infer_nature4 ensemble "
                        "persisted with --save-ensemble (needs --ensemble-dir)")
    p.add_argument("--ensemble-dir", type=Path, default=None)
    p.add_argument("--sharpen", type=float, default=0.0,
                   help="nature4 only: stable-only unsharp decode alpha (default 0 = off; it "
                        "also turns the fast --tiles engine off)")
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
    p.add_argument("--no-coalesce", action="store_true",
                   help="ranges reader: one request per block plane (the pre-2026-12-09 "
                        "pattern) instead of merging a sparse block row's planes into "
                        "<= 2 MiB ranges. Changes no pixel")
    p.add_argument("--block-cache-gb", type=float, default=20.0,
                   help="evict least-recently-used blocks beyond this size (0 = never)")
    p.add_argument("--tf32", action="store_true",
                   help="APPROXIMATE: TF32 matmuls in the towers. Not the deployed "
                        "map; read against the seed self-IoU floor")
    p.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=None,
                   help="half-precision forward. Default: on for --model nature4 (< 4 class "
                        "codes per million differ from fp32), off for the deployed model "
                        "(change-IoU 0.9996 on oslo_x6: approximate, not the deployed map)")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                   help="--model nature4 --tiles fast path (default ON): fold standardisation and "
                        "the diff block into the first layers and torch.compile the forward "
                        "(~1.16x a tile, same fp16 rounding level, not bit-identical; ~25 s "
                        "compiling). A resume refuses to mix the two: give --no-compile to "
                        "continue an output made without it")
    p.add_argument("--no-cog", action="store_true",
                   help="write plain tiled GTiffs with appended overviews (the v10 "
                        "layout) instead of Cloud-Optimised GeoTIFFs. Not a resume "
                        "setting: layouts may mix in one output directory.")
    p.add_argument("--probs", nargs="?", const="zstd", default=None,
                   choices=["zstd", "deflate", "lerc_zstd", "jxl"],
                   help="also write per-class probabilities: *_coarse3_prob.tif (9 bands, "
                        "uint8 percent) + *_merged2_prob.vrt (4 bands, derived). zstd "
                        "is the default codec; jxl is ~35%% smaller and ~13x slower to read")
    p.add_argument("--conformal", type=Path, default=None,
                   help="nature4 only: calibrated conformal set constructors "
                        "(src/conformal_pyconf.py deploy). Adds *_cp_<level>_<method>_size.tif "
                        "(paletted set size) and *_mask.tif (uint16 class bitmask) per entry")
    g = p.add_argument_group("tile worker (global runs)")
    g.add_argument("--tiles", default=None,
                   help="tile-sharded persistent worker instead of --aoi: 'all' (every "
                        "2018 tile in the index), a CITY_AOIS "
                        "name or 'w,s,e,n' (every 2018 source tile it touches, all "
                        "zones), a boundary file (.gpkg/.geojson/.shp/.fgb/.parquet: every "
                        "tile whose footprint intersects its polygons), or @FILE of tile "
                        "keys. One raster set per 8192^2 "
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
    g.add_argument("--region-layer", default=None,
                   help="layer of a multi-layer --tiles boundary file")
    g.add_argument("--clip", default="auto", metavar="FILE",
                   help="nature4 fast engine: run the model only inside these polygons (+30 m). "
                        "'auto' (default): the --tiles boundary file; 'none': whole tiles. For a "
                        "global run, pass land polygons and --clip-buffer 500")
    g.add_argument("--clip-buffer", type=float, default=30.0, metavar="M",
                   help="metres added around --clip (default 30: a later exact cut loses nothing). "
                        "500 with OSM land polygons keeps the shoreline")
    g.add_argument("--own-zone", action="store_true",
                   help="nature4 fast engine: run each tile only in the 6 degrees of its own UTM "
                        "zone (+30 m), so zone overlaps are not inferred twice. For a global run")
    g.add_argument("--mosaic", default=None, metavar="NAME",
                   help="after the run, join its tiles into one Cloud-Optimised GeoTIFF per "
                        "product (NAME_4class.tif, NAME_9class.tif, ...; mosaic.py), "
                        "clipped to the --tiles boundary file or bbox, sharpen seams repaired")
    g.add_argument("--mosaic-only", action="store_true",
                   help="only build --mosaic from the finished tiles (no model, no inference)")
    g.add_argument("--mosaic-crs", default=None,
                   help="EPSG:xxxx of the mosaic (default: the UTM zone with the most tiles)")
    g.add_argument("--mosaic-dir", type=Path, default=None,
                   help="where the mosaic goes (default OUTPUT_DIR/mosaic)")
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
    args = p.parse_args()
    if args.fp16 is None:
        args.fp16 = args.model == "nature4"
    if args.model == "nature4":
        if not args.ensemble_dir:
            raise SystemExit("--model nature4 needs --ensemble-dir (infer_nature4.py --save-ensemble)")
        import json as _json

        from . import tiles as _tiles
        man = _json.loads((args.ensemble_dir / "manifest.json").read_text())
        MODEL.update(kind="nature4", dir=args.ensemble_dir, sharpen=args.sharpen or None,
                     suffix=f"nature4_{man.get('model')}_{man['sha256'][:8]}",
                     seeds=man.get("seeds"), sha256=man["sha256"])
        if args.conformal:
            import hashlib
            h = hashlib.sha256(args.conformal.read_bytes()).hexdigest()
            MODEL.update(conformal=args.conformal, conformal_sha256=h,
                         suffix=f"{MODEL['suffix']}_cp{h[:8]}")
        _tiles.STEM_SUFFIX = MODEL["suffix"]
    elif args.conformal:
        raise SystemExit("--conformal is implemented for --model nature4 only")
    res = asyncio.run(run(args))
    if isinstance(res, int) and res:
        sys.exit(res)


if __name__ == "__main__":
    main()
