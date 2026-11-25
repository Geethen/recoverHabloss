"""Tile-sharded, persistent inference: the global-run path.

A shard is one 8192^2 AlphaEarth source tile (2018), written on **that tile's
own grid** (its UTM zone, 10 m, north-up). Why per tile and not per AOI:

* **No overfetch.** An AOI window is the AOI cut by a 1024^2 block, so a
  small or ragged AOI fetches whole blocks for partial use (oslo_x6 1.39x,
  Oslo 2.1x). A tile is exactly 64 blocks per year, each used whole -- 1.0x.
  Cutting a region inside a tile (the GNU-parallel test) refetches the blocks
  on each cut: +44%.
* **No seams.** Each tile is served in its own CRS, so a region across a UTM
  boundary is just tiles of two zones; the AOI fast path refuses those
  (``NotAligned``) and falls back to the reprojecting ``infer_s2.py``.
* **Same pixels.** The tile grid is on the same 10 m lattice as the deployed
  AOI grid (tile corners are multiples of 10 m), the model is pixel-wise, so
  a tile's map equals an AOI map wherever they overlap.

The worker is **persistent**: one process loads the model once (~4 s: torch,
CUDA, ``infer_s2`` imports, the verified cache read) and streams every shard
through ONE prefetch queue, so shard i+1 is planned and fetched while shard i
is on the GPU, and a finished shard's overview build runs on a background
pool instead of draining the pipeline. It is **resumable** (a shard whose run
record exists is skipped) and **partitionable** across nodes
(``--shard-part i/n``: every n-th shard, in a fixed order).

Failure handling (a global run is ~33k tiles over days):

* **A tile fails alone.** A planning, fetch, GPU, write or close error marks
  that shard failed, aborts its writer (handles closed, staged files
  deleted), appends one line to ``_failures/failures_<host>_<pid>.jsonl`` and
  the stream goes on. Only ``max_consecutive_failures`` in a row -- an
  outage, a lost mount, a dead GPU -- stops the worker (``CircuitOpen``).
* **Every tile ends in a record with a status.** ``ok``,
  ``empty_all_nodata``, ``empty_no_overlap`` or ``empty_no_2024`` are
  terminal and skipped on resume; a failed tile has NO record (only failure
  lines), so a rerun -- this worker's next pass, ``--retry-failed``, or GNU
  parallel's ``--resume-failed`` -- picks up exactly the failures.
* **Resume checks the record**, not only that it exists: it must parse, be
  terminal, have been made with this run's settings (``CONFIG_KEYS``; a
  mismatch is refused, never silently skipped or overwritten) and, for
  ``ok``, still have its rasters.
* **Nothing is written in place on the share.** With ``staging_dir`` a
  shard is written and closed (overviews, .qml, VRT) on local disk, then
  copied to the output under unique temp names and renamed in, the record
  last. Rewriting a large file at its path on the CIFS share has left that
  path permanently unreadable (EIO) twice.

Pixels a tile does not cover (its own -128 collar, which a neighbour tile may
cover) are nodata in that shard and are mapped by the neighbour's shard.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import socket
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .engine import (YEARS, SharedBlocks, Stats, WriteBehind, gpu_sink,
                     stream_items)
from .grid import SourceTile, n_blocks, plan_windows

log = logging.getLogger("inferenceengine")

STEM_SUFFIX = "s2off_centre_m3s3_bf"
TERMINAL = ("ok", "empty_all_nodata", "empty_no_overlap", "empty_no_2024")
# Settings that change pixels. A record made under different values is not
# "done" for this run. (sub_batch, prefetch, concurrency change no pixel.)
CONFIG_KEYS = ("recipe", "seeds", "years", "fp16", "tf32", "probs")


class NoPartner(RuntimeError):
    """The pairing table has no 2024 tile for this 2018 tile: a terminal
    ``empty_no_2024``, not a failure. Only raised from the exact UTM pairing;
    the WGS84 query path cannot tell 'none' from 'missed' (the equator)."""


class CircuitOpen(RuntimeError):
    """Too many consecutive tile failures: something systemic is wrong."""


class ConfigMismatch(SystemExit):
    pass


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def tile_geobox(t: SourceTile):
    """North-up 10 m GeoBox covering exactly tile ``t``."""
    from affine import Affine
    from odc.geo.geobox import GeoBox
    top = t.f + t.e * t.height if t.e > 0 else t.f
    return GeoBox((t.height, t.width), Affine(abs(t.a), 0, t.c, 0, -abs(t.e), top),
                  f"EPSG:{t.epsg}")


def tile_bbox_wgs84(t: SourceTile, inset_px: float = 1.0):
    """Lon/lat bbox of the tile, inset a pixel so edge-touching neighbours are
    not returned by the index query."""
    from pyproj import Transformer
    tr = Transformer.from_crs(t.epsg, 4326, always_xy=True)
    x0, x1 = sorted((t.c, t.c + t.a * t.width))
    y0, y1 = sorted((t.f, t.f + t.e * t.height))
    d = inset_px * abs(t.a)
    xs = [x0 + d, x1 - d]
    ys = [y0 + d, y1 - d]
    pts = [tr.transform(x, y) for x in xs for y in ys]
    lon, lat = zip(*pts)
    return min(lon), min(lat), max(lon), max(lat)


BUCKET_URL = "s3://us-west-2.opendata.source.coop/"


def tile_stem(key: str) -> str:
    """``.../2018/32N/<hash>-<x>-<y>.tiff`` -> ``32N_<hash>-<x>-<y>``."""
    parts = key.split("/")
    return f"{parts[-2]}_{parts[-1].rsplit('.', 1)[0]}"


async def list_tiles(bbox, index, year: int = YEARS[0]) -> list[str]:
    """2018 tile keys intersecting a lon/lat bbox, every zone, sorted."""
    hits = await index.query(bbox=bbox, years=year)
    return sorted({h.path for h in hits})


def partition(keys: list[str], part: str | None) -> list[str]:
    """``'i/n'`` -> every n-th key starting at i (0-based)."""
    if not part:
        return keys
    i, n = (int(v) for v in part.split("/"))
    if not 0 <= i < n:
        raise SystemExit(f"--shard-part {part}: need 0 <= i < n")
    return keys[i::n]


def tile_zone(key: str) -> str:
    return key.rstrip("/").split("/")[-2]


def tile_dir(out_dir: Path, key: str, layout: str = "flat") -> Path:
    """Where a tile's files live: ``out_dir`` or ``out_dir/<zone>`` (a global
    run is ~250k files; one flat directory on an SMB share is slow to list)."""
    return out_dir / tile_zone(key) if layout == "zone" else out_dir


def record_path(out_dir: Path, key: str, layout: str = "flat") -> Path:
    return tile_dir(out_dir, key, layout) / f"{tile_stem(key)}_{STEM_SUFFIX}.json"


def read_record(path: Path) -> dict | None:
    try:
        rec = json.loads(path.read_text())
        return rec if isinstance(rec, dict) else None
    except (FileNotFoundError, ValueError, OSError):
        return None


def config_diff(rec: dict, config: dict) -> dict:
    have = rec.get("config") or {}
    return {k: (have.get(k), config[k]) for k in CONFIG_KEYS
            if k in config and _norm(have.get(k)) != _norm(config[k])}


def _norm(v):
    return list(v) if isinstance(v, tuple) else v


def tile_state(out_dir: Path, key: str, config: dict, layout: str = "flat"):
    """``("done" | "todo" | "mismatch", record)`` for one tile."""
    rec = read_record(record_path(out_dir, key, layout))
    if rec is None or rec.get("status") not in TERMINAL:
        return "todo", rec
    if config_diff(rec, config):
        return "mismatch", rec
    if rec["status"] in ("ok", "empty_all_nodata"):
        for p in (rec.get("paths") or {}).values():
            try:
                if Path(p).stat().st_size == 0:
                    return "todo", rec
            except OSError:
                return "todo", rec
    return "done", rec


def write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
    with open(tmp, "w") as fh:
        fh.write(json.dumps(obj, indent=2, default=str))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def publish(files, dest: Path) -> dict[str, str]:
    """Copy finished files into ``dest``: unique temp name, then rename.

    The destination is unlinked first rather than replaced over: a rename
    onto an existing name is not guaranteed on every SMB mount, and a file is
    never opened for writing at its final path on the share."""
    dest.mkdir(parents=True, exist_ok=True)
    out = {}
    for f in files:
        f = Path(f)
        if not f.exists():
            continue
        final = dest / f.name
        tmp = dest / f".{f.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part"
        shutil.copyfile(f, tmp)
        if final.exists():
            final.unlink()
        os.replace(tmp, final)
        out[f.name] = str(final)
    return out


class FailureLog:
    """Append-only JSONL, one file per worker process (no cross-process
    appends to one file on SMB). A line per failed ATTEMPT; whether a tile is
    still failed is decided by its record, not by this log."""

    def __init__(self, out_dir: Path, part: str | None = None):
        d = out_dir / "_failures"
        d.mkdir(parents=True, exist_ok=True)
        self.path = d / (f"failures_{socket.gethostname()}_{os.getpid()}_"
                         f"{datetime.now():%Y%m%d_%H%M%S}.jsonl")
        self.part = part
        self._lock = threading.Lock()

    def add(self, **row):
        row = {"utc": utcnow(), "host": socket.gethostname(), "pid": os.getpid(),
               "shard_part": self.part, **row}
        line = json.dumps(row, default=str) + "\n"
        with self._lock, open(self.path, "a") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())


def failed_keys(out_dir: Path, config: dict | None = None, layout: str = "flat") -> list[str]:
    """Keys in any failure log under ``out_dir`` that still lack a terminal
    record: the input of ``--retry-failed``."""
    keys = set()
    for f in (out_dir / "_failures").glob("failures_*.jsonl"):
        for ln in f.read_text().splitlines():
            try:
                keys.add(json.loads(ln)["key"])
            except (ValueError, KeyError):
                continue
    return sorted(k for k in keys
                  if tile_state(out_dir, k, config or {}, layout)[0] != "done")


def status_report(out_dir: Path, keys: list[str], config: dict | None = None,
                  layout: str = "flat") -> dict:
    """Counts of tile states over ``keys`` from the records alone."""
    from collections import Counter
    failed = set(failed_keys(out_dir, config, layout))
    c = Counter()
    for k in keys:
        state, rec = tile_state(out_dir, k, config or {}, layout)
        if state == "done":
            c[rec["status"]] += 1
        elif state == "mismatch":
            c["config_mismatch"] += 1
        else:
            c["failed" if k in failed else "pending"] += 1
    return {"total": len(keys), **dict(sorted(c.items()))}


async def plan_tile(key: str, reader, index, pairs=None):
    """(stem, geobox, windows, tiles) for one 2018 tile key.

    With ``pairs`` (a ``pairing.TilePairs``) the 2024 partner comes from the
    exact UTM pairing; without it, from a WGS84 index query (the original
    path, kept for AOI-scale tests -- it misses the equatorial tiles)."""
    if not key.startswith("s3://"):
        key = BUCKET_URL + key           # reader.describe takes the index's s3 URL
    t18 = await reader.describe(key, YEARS[0])
    gb = tile_geobox(t18)
    if pairs is not None:
        partners = pairs.partners(key)
        if not partners:
            raise NoPartner(f"{key}: no {YEARS[1]} tile overlaps it in its zone")
        descs = await asyncio.gather(*(reader.describe(p, YEARS[1]) for p in partners))
        descs = [t for t in descs if t.epsg == t18.epsg]
    else:
        hits = await index.query(bbox=tile_bbox_wgs84(t18), years=YEARS[1])
        descs = await asyncio.gather(*(reader.describe(h.path, YEARS[1]) for h in hits
                                       if int(h.crs_epsg) == t18.epsg))
    same = [t for t in descs if (t.c, t.f, t.width, t.height, t.e) ==
            (t18.c, t18.f, t18.width, t18.height, t18.e)]
    t24 = same or list(descs)
    if not t24:
        raise RuntimeError(f"{key}: no {YEARS[1]} tile in EPSG:{t18.epsg}")
    tiles = {YEARS[0]: [t18], YEARS[1]: t24}
    windows = plan_windows(gb, tiles, YEARS[0])
    return tile_stem(key), gb, windows, tiles


class _Shard:
    def __init__(self, idx, key, stem, geobox, windows, tiles, dest, stage):
        self.idx, self.key, self.stem, self.geobox = idx, key, stem, geobox
        self.n = len(windows)
        self.done = 0
        self.blocks = n_blocks(windows)
        self.npix = sum(w.npix for w in windows)
        self.writer = None
        self.dest, self.stage = dest, stage
        self.sources = {y: [t.path for t in ts] for y, ts in tiles.items()}
        self.failed = None
        self.finalised = False
        self.t0 = time.perf_counter()
        self.t_plan = 0.0
        self.t_gpu = 0.0
        self.t_first = None
        self.t_close_start = None


class _Router:
    """``window -> writer`` for a multi-shard stream."""

    def __init__(self, ens, prob_compress, tags):
        self.ens, self.prob, self.tags = ens, prob_compress, tags
        self.shards: dict[int, _Shard] = {}

    def __call__(self, w):
        from .writer import ClassMapWriter
        sh = self.shards[w.shard]
        if sh.writer is None:
            sh.writer = ClassMapWriter(sh.stage, f"{sh.stem}_{STEM_SUFFIX}",
                                       sh.geobox, self.ens.merged_classes,
                                       self.ens.fine_classes, prob_compress=self.prob,
                                       group=self.ens.group, tags=self.tags(sh))
        return sh.writer


async def run_tiles(keys: list[str], reader, ensemble, out_dir: Path, index,
                    prefetch: int = 16, plan_ahead: int = 2, pin: bool = True,
                    overviews: bool = True, prob_compress: str | None = None,
                    resume: bool = True, pairs=None, staging_dir: Path | None = None,
                    layout: str = "flat", config: dict | None = None,
                    provenance: dict | None = None, failure_log: FailureLog | None = None,
                    max_consecutive_failures: int = 0, attempt: int = 1,
                    stall_warn_s: float = 300.0) -> dict:
    """Stream every tile in ``keys`` through one pipeline. Returns a summary
    with ``failed`` (keys that failed this pass) -- failures do not raise,
    except ``CircuitOpen`` after ``max_consecutive_failures`` in a row."""
    out_dir.mkdir(parents=True, exist_ok=True)
    config = dict(config or {})
    flog = failure_log or FailureLog(out_dir, (provenance or {}).get("shard_part"))
    stats = Stats()
    t0 = time.perf_counter()

    todo, skipped, mismatched = [], 0, []
    for k in keys:
        state, rec = (tile_state(out_dir, k, config, layout) if resume else ("todo", None))
        if state == "done":
            skipped += 1
        elif state == "mismatch":
            mismatched.append((k, config_diff(rec, config)))
        else:
            todo.append(k)
    if mismatched:
        k, d = mismatched[0]
        raise ConfigMismatch(
            f"{len(mismatched)} tile record(s) in {out_dir} were made with other settings "
            f"(first: {tile_stem(k)}: {d}). Use another --output-dir; mixing settings "
            "in one mosaic is refused, and overwriting finished tiles is not a resume.")

    behind = WriteBehind(stats)
    held: dict = {}
    lock = threading.Lock()
    tally = {"ok": 0, "empty": 0, "failed": 0, "consecutive": 0}
    failed: list[str] = []
    done_recs: list[dict] = []
    shards: dict[int, _Shard] = {}
    circuit = {"open": False}
    last_activity = {"t": time.perf_counter()}

    def progress():
        n_end = tally["ok"] + tally["empty"] + tally["failed"]
        el = time.perf_counter() - t0
        rate = n_end / el * 3600 if el > 0 else 0.0
        eta = (len(todo) - n_end) / (n_end / el) if n_end else float("nan")
        log.info("[%d/%d] ok=%d empty=%d failed=%d | %.0f tiles/h | ETA %s",
                 n_end, len(todo), tally["ok"], tally["empty"], tally["failed"], rate,
                 "?" if eta != eta else f"{eta / 3600:.1f} h")

    def base_record(key, status, **extra):
        return {"status": status, "stem": f"{tile_stem(key)}_{STEM_SUFFIX}", "key": key,
                "config": config, "attempt": attempt, "finished_utc": utcnow(),
                "fp16": bool(getattr(held.get("ens"), "fp16", False)),
                "provenance": provenance, **extra}

    def terminal(key, rec, empty: bool):
        write_json_atomic(record_path(out_dir, key, layout), rec)
        with lock:
            tally["empty" if empty else "ok"] += 1
            tally["consecutive"] = 0
            done_recs.append({k: rec[k] for k in ("stem", "status")})
        progress()

    def fail(sh_or_key, exc, stage, window=None):
        """Mark a tile failed (any thread). The first error wins; later ones
        from the same tile (queued windows, the abort itself) are dropped."""
        sh = sh_or_key if isinstance(sh_or_key, _Shard) else None
        key = sh.key if sh else sh_or_key
        with lock:
            if sh is not None:
                if sh.failed is not None or sh.finalised:
                    return
                sh.failed = exc
            tally["failed"] += 1
            tally["consecutive"] += 1
            failed.append(key)
            if max_consecutive_failures and tally["consecutive"] >= max_consecutive_failures:
                circuit["open"] = True
        flog.add(key=key, stem=tile_stem(key), stage=stage, attempt=attempt,
                 window=None if window is None else [window.row0, window.col0,
                                                     window.height, window.width],
                 exc_type=type(exc).__name__, exc=str(exc)[:2000],
                 traceback="".join(traceback.format_exception(exc))[-8000:])
        log.error("tile %s FAILED at %s: %r", tile_stem(key), stage, exc)
        if sh is not None:
            def cleanup(sh=sh):
                if sh.stage != sh.dest:
                    shutil.rmtree(sh.stage, ignore_errors=True)
                _forget(sh)
            if sh.writer is not None:
                behind.abort_async(sh.writer, then=cleanup)
            else:
                cleanup()
        progress()

    def _forget(sh):
        f = getattr(reader, "forget", None)
        if f is not None:
            for ks in sh.sources.values():
                for k in ks:
                    f(k)

    def finalise(sh: _Shard):
        """Closer thread, after the shard's rasters are closed."""
        counts = sh.writer.summary()
        valid = int(sum(counts["merged2"].values()))
        if sh.stage != sh.dest:
            paths = publish(sh.writer.files(), sh.dest)
            shutil.rmtree(sh.stage, ignore_errors=True)
        else:
            paths = {Path(p).name: str(p) for p in sh.writer.files() if Path(p).exists()}
        ens = held.get("ens")
        rec = base_record(
            sh.key, "ok" if valid else "empty_all_nodata",
            sources=sh.sources, geobox=[sh.geobox.shape.y, sh.geobox.shape.x],
            epsg=sh.geobox.crs.epsg, windows=sh.n, blocks=sh.blocks, pixels=sh.npix,
            valid_pixels=valid,
            timing={"t_plan": sh.t_plan, "t_gpu": sh.t_gpu,
                    # queued close -> published: last writes, overviews, .qml,
                    # copy to the share
                    "t_close": time.perf_counter() - sh.t_close_start,
                    "t_shard": time.perf_counter() - sh.t0},
            recoveries={"oom_backoffs": getattr(ens, "oom_backoffs", 0),
                        "fp16_fallbacks": getattr(ens, "fp16_fallbacks", 0),
                        "block_retries": getattr(reader, "block_retries", 0),
                        "cache_corrupt": getattr(reader, "cache_corrupt", 0)},
            counts=counts, paths=paths)
        with lock:
            if sh.failed is not None:
                return
            sh.finalised = True
        terminal(sh.key, rec, empty=not valid)
        shards.pop(sh.idx, None)
        _forget(sh)
        log.info("done %s: %.1f Mpx (%.0f%% valid), %d blocks, %.1f s", sh.stem,
                 sh.npix / 1e6, 100 * valid / max(sh.npix, 1), sh.blocks,
                 rec["timing"]["t_shard"])

    async def items():
        # plan up to `plan_ahead` tiles concurrently, consume in order
        pending: list = []
        it = iter(enumerate(todo))

        def launch():
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, time.perf_counter(),
                                asyncio.ensure_future(plan_tile(nxt[1], reader, index, pairs))))
        try:
            for _ in range(plan_ahead):
                launch()
            while pending and not circuit["open"]:
                (i, key), t_start, task = pending.pop(0)
                launch()
                try:
                    stem, gb, windows, tiles = await task
                except asyncio.CancelledError:
                    raise
                except NoPartner as exc:
                    terminal(key, base_record(key, "empty_no_2024", reason=str(exc)), True)
                    continue
                except Exception as exc:                # noqa: BLE001
                    fail(key, exc, "plan")
                    continue
                if not windows:
                    terminal(key, base_record(
                        key, "empty_no_overlap",
                        sources={y: [t.path for t in ts] for y, ts in tiles.items()}), True)
                    continue
                dest = tile_dir(out_dir, key, layout)
                stage = (Path(staging_dir) / f"{stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
                         if staging_dir else dest)
                sh = shards[i] = _Shard(i, key, stem, gb, windows, tiles, dest, stage)
                sh.t_plan = time.perf_counter() - t_start
                shared = SharedBlocks(reader, windows)
                for w in windows:
                    if sh.failed is not None or circuit["open"]:
                        break
                    w.shard = i
                    yield w, shared
        finally:
            for _, _, task in pending:
                task.cancel()
            await asyncio.gather(*(t for _, _, t in pending), return_exceptions=True)

    def tags_for(sh):
        from .provenance import raster_tags
        return raster_tags(provenance, sh.sources) if provenance else {}

    async def make_sink():
        ens = await ensemble if asyncio.isfuture(ensemble) or asyncio.iscoroutine(ensemble) \
            else ensemble
        import torch
        held["ens"] = ens
        router = _Router(ens, prob_compress, tags_for)
        router.shards = shards        # shared dict, filled by the planner
        base = gpu_sink(ens, router, stats, pin, behind,
                        on_write_error=lambda w, exc: on_window_error(w, exc, "write"))

        def sink(w, arrs):
            sh = shards.get(w.shard)
            if sh is None or sh.failed is not None:
                return
            t = time.perf_counter()
            if sh.t_first is None:
                sh.t_first = t
            base(w, arrs)
            sh.t_gpu += time.perf_counter() - t
            last_activity["t"] = time.perf_counter()
            sh.done += 1
            if sh.done == sh.n:
                sh.t_close_start = time.perf_counter()
                if sh.stage != sh.dest:
                    sh.stage.mkdir(parents=True, exist_ok=True)
                behind.close_async(sh.writer, overviews, then=lambda sh=sh: finalise(sh),
                                   on_error=lambda exc, sh=sh: fail(sh, exc, "close"))
        if ens.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        return sink

    def on_window_error(w, exc, stage):
        sh = shards.get(w.shard)
        if sh is not None:
            fail(sh, exc, stage, w)

    def skip(w):
        sh = shards.get(w.shard)
        return sh is None or sh.failed is not None

    async def watchdog():
        while True:
            await asyncio.sleep(min(60.0, stall_warn_s))
            idle = time.perf_counter() - last_activity["t"]
            if idle > stall_warn_s:
                live = [s.stem for s in shards.values() if s.failed is None]
                log.warning("no window finished for %.0f s; in flight: %s", idle, live[:4])

    if staging_dir:
        Path(staging_dir).mkdir(parents=True, exist_ok=True)
    log.info("pass %d: %d tiles to run, %d already done (%d listed)", attempt, len(todo),
             skipped, len(keys))
    dog = asyncio.ensure_future(watchdog())
    try:
        await stream_items(items(), reader, make_sink(), prefetch, stats,
                           skip=skip, on_window_error=on_window_error)
        await asyncio.to_thread(behind.drain)
    finally:
        dog.cancel()
        await asyncio.to_thread(behind.shutdown)
        # anything still open (a crash, the circuit) must not be left half-written
        for sh in list(shards.values()):
            if sh.writer is not None and not sh.finalised and not sh.writer.closed:
                sh.writer.abort()
            if sh.stage != sh.dest and not sh.finalised:
                shutil.rmtree(sh.stage, ignore_errors=True)
    # Tiles planned but never finished (the circuit opened) are neither done
    # nor failed: they are simply pending for the next run.
    stats.t_wall = time.perf_counter() - t0
    if "ens" in held and held["ens"].device.type == "cuda":
        import torch
        stats.peak_gpu_mb = torch.cuda.max_memory_allocated() / 2**20
    summary = {"shards_total": len(keys), "shards_skipped": skipped,
               "shards_done": tally["ok"] + tally["empty"], "shards_ok": tally["ok"],
               "shards_empty": tally["empty"], "shards_failed": len(failed),
               "failed": sorted(set(failed)), "failure_log": str(flog.path),
               "stats": stats.as_dict(), "network_mb": getattr(reader, "bytes", 0) / 1e6}
    if circuit["open"]:
        raise CircuitOpen(f"{max_consecutive_failures} consecutive tile failures; "
                          f"last: {failed[-1] if failed else '?'} (see {flog.path})")
    return summary
