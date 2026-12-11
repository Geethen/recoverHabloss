"""Streaming inference over an AOI: fetch -> GPU -> write, window by window.

Pipeline (the shape every cloud-to-GPU study converges on -- block-aligned
reads, bounded concurrency, a prefetch queue so the accelerator never waits on
the network; Zaytar et al. 2025, arXiv 2506.06235):

    event loop:  [fetch w+1 .. w+P] ---queue(P)--->  worker thread: GPU + write w

* Work unit = the AOI's intersection with one native 1024^2 block (``grid.py``),
  so every byte fetched is used and nothing is fetched twice.
* At most ``prefetch`` windows are in flight; memory is bounded by
  ``prefetch x 2 years x 64 MB`` of int8, independent of AOI size.
* The GPU stage runs in a worker thread (torch releases the GIL), so the event
  loop keeps issuing range requests while the GPU computes.
* Everything that crosses a boundary is int8 or uint8.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time

T_PROC0 = time.perf_counter()   # module import ~ process start; for first-window timing
from dataclasses import asdict, dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from .grid import Window, n_blocks, plan_windows  # noqa: E402
from .model import REPO  # noqa: E402, F401
from .readers import NODATA as RAW_NODATA  # noqa: E402
from .readers import SourceChangedError  # noqa: E402

YEARS = (2018, 2024)
log = logging.getLogger("inferenceengine")


@dataclass
class Stats:
    windows: int = 0
    blocks: int = 0
    pixels: int = 0
    t_plan: float = 0.0
    t_wall: float = 0.0
    t_fetch_sum: float = 0.0        # summed per-window fetch latency (overlapping)
    t_gpu: float = 0.0              # GPU stage, serial
    t_write: float = 0.0
    t_wait: float = 0.0             # consumer starved, waiting on the network
    peak_gpu_mb: float = 0.0
    extra: dict = field(default_factory=dict)

    def as_dict(self):
        d = asdict(self)
        d["mpix_per_s"] = self.pixels / 1e6 / max(self.t_wall, 1e-9)
        d["gpu_busy_frac"] = self.t_gpu / max(self.t_wall, 1e-9)
        return d


async def resolve(bbox, reader, index=None, resolution=10.0, years=YEARS):
    """AOI geobox + per-year SourceTiles + window plan."""
    from aef_loader import aoi_geobox
    if index is None:
        from .lookup import TileLookup
        index = TileLookup(None)     # no answer cache, but loads off the event loop
    hits = await asyncio.gather(*(index.query(bbox=bbox, years=y) for y in years))
    for y, h in zip(years, hits):
        if not h:
            raise RuntimeError(f"no AEF tiles for {bbox} in {y}")
    # The AOI's zone is the first hit's, as in infer_s2.run_aoi -- the grid
    # must be the deployed one or the maps do not overlay.
    epsg = hits[0][0].crs_epsg
    geobox = aoi_geobox(bbox, crs=f"EPSG:{epsg}", resolution=resolution,
                        bbox_crs="EPSG:4326")
    # WGS84 tile envelopes overlap at UTM seams, so the query can return a
    # neighbouring zone's tile that the AOI only grazes (review, Argon). Keep
    # own-zone tiles; a neighbour is only a problem if the AOI NEEDS it, which
    # coverage() below decides, and then this fast path refuses the AOI.
    descs = await asyncio.gather(*(reader.describe(h.path, y)
                                   for y, hs in zip(years, hits) for h in hs
                                   if h.crs_epsg == epsg))
    tiles = {y: [t for t in descs if t.year == y] for y in years}
    windows = plan_windows(geobox, tiles, years[0])
    covered = sum(w.npix for w in windows)
    foreign = any(h.crs_epsg != epsg for hs in hits for h in hs)
    if foreign and covered < geobox.shape.y * geobox.shape.x:
        from .grid import NotAligned
        raise NotAligned(
            f"AOI needs tiles outside EPSG:{epsg} ({covered:,} of "
            f"{geobox.shape.y * geobox.shape.x:,} px covered in-zone); "
            "use src/infer_s2.py, which reprojects")
    return geobox, tiles, windows


class RowGroups:
    """Planned blocks of one (object, block row), fetched together once.

    With a reader that has ``row_group`` (``RangeReader``), a sparse row's planes
    come as merged ranges and each block decodes its planes from them. The row's
    compressed bytes live until the last of its blocks is read or dropped (at
    most ``COALESCE_ROW_MAX``; dense rows are declined by the reader and keep
    the per-plane path). A failed row fetch is not an error: its blocks fall
    back to their own reads, which raise as before if the source is really
    broken.

    ``keys``: the ``(path, bx, by)`` expected to be read. A block outside them
    is read on its own.
    """

    def __init__(self, reader, keys):
        self.reader = reader
        self.row_bxs: dict = {}         # (path, by) -> sorted planned bx
        for (path, bx, by) in keys:
            self.row_bxs.setdefault((path, by), set()).add(bx)
        self.row_bxs = {k: sorted(v) for k, v in self.row_bxs.items()}
        # blocks of the row not yet read: ``_read`` runs once per block, however
        # many windows share it, so this (not window uses) frees the row
        self.row_uses = {k: len(v) for k, v in self.row_bxs.items()}
        self.row_live: dict = {}
        self.row_failures = 0
        self.grouped = hasattr(reader, "row_group")
        self._settled: set = set()      # planned blocks already read or dropped

    def _settle(self, path, bx, by):
        """``(path, bx, by)`` needs its row no more (idempotent)."""
        rk, k = (path, by), (path, bx, by)
        if bx not in self.row_bxs.get(rk, ()) or k in self._settled:
            return
        self._settled.add(k)
        self.row_uses[rk] -= 1
        if self.row_uses[rk] <= 0:
            self.row_live.pop(rk, None)

    async def _planes(self, tile, bx, by):
        """The row group holding this block's planes, or None (per-plane reads)."""
        rk = (tile.path, by)
        bxs = self.row_bxs.get(rk, ())
        # a second read of a block is a retry: its own planes, not the row again
        if not self.grouped or len(bxs) < 2 or bx not in bxs \
                or (tile.path, bx, by) in self._settled:
            return None
        task = self.row_live.get(rk)
        if task is None:
            task = self.row_live[rk] = asyncio.ensure_future(
                self.reader.row_group(tile, by, bxs))
            # every waiter may be cancelled first (a failed shard): retrieve
            # the exception anyway, so asyncio does not report it as lost
            task.add_done_callback(lambda t: t.cancelled() or t.exception())
        try:
            return await asyncio.shield(task)
        except (asyncio.CancelledError, SourceChangedError):
            raise                       # a republished object fails the tile
        except Exception as exc:                        # noqa: BLE001
            if not getattr(task, "_ie_logged", False):
                task._ie_logged = True
                self.row_failures += 1
                log.warning("row group %s row %d failed (%r): per-plane reads",
                            tile.path, by, exc)
            return None

    async def _read_planned(self, tile, bx, by):
        try:
            planes = await self._planes(tile, bx, by)
            if planes is None:
                return await self.reader.read_block(tile, bx, by)
            return await self.reader.read_block(tile, bx, by, planes=planes)
        finally:
            self._settle(tile.path, bx, by)


class SharedBlocks(RowGroups):
    """Fetch each source block once per run, however many windows use it.

    Windows are cut on every year's block grid, so when the years' grids
    disagree a block of one year is split across several windows. The plan
    says exactly how many, so each block is a shared task with a reference
    count: fetched on first use, dropped after its last. A block used by one
    window (the aligned case, every block on Oslo) bypasses the table. Memory:
    a shared block lives from its first window to its last, so the worst case
    is one block row of a tile per year (8 x 64 MB) beyond the prefetch bound.
    Sparse block rows are fetched as one (``RowGroups``).
    """

    def __init__(self, reader, windows):
        from collections import Counter
        self.uses = Counter(self.key(br) for w in windows
                            for rs in w.reads.values() for br in rs)
        self.total = dict(self.uses)    # planned uses; never decremented
        self.live: dict = {}
        self.fetches = 0
        super().__init__(reader, self.total)

    async def _read(self, br):
        return await self._read_planned(br.tile, br.bx, br.by)

    @staticmethod
    def key(br):
        return br.tile.path, br.bx, br.by

    async def get(self, br):
        k = self.key(br)
        try:
            # Branch on the PLANNED count. Branching on the remaining one let a
            # later window take the bypass and refetch a block still cached
            # (found by tests/test_inferenceengine_engine.py, mismatched grids).
            if self.total.get(k, 0) <= 1:
                self.fetches += 1
                return await self._read(br)
            task = self.live.get(k)
            if task is None:
                self.fetches += 1
                task = self.live[k] = asyncio.ensure_future(self._read(br))
                task.add_done_callback(lambda t: t.cancelled() or t.exception())
            # shield: one cancelled window must not cancel a block others await
            return await asyncio.shield(task)
        finally:
            self.uses[k] -= 1
            if self.uses[k] <= 0:
                self.live.pop(k, None)


async def fetch_window(reader, w: Window, blocks: SharedBlocks | None = None
                       ) -> dict[int, np.ndarray]:
    """``{year: (64, h, w) int8}`` on the AOI grid (north-up), -128 where absent."""
    # Both years' blocks in one gather: awaiting 2018 before starting 2024
    # halved the requests in flight for a window (review, Neon).
    flat = [(year, br) for year, reads in w.reads.items() for br in reads]
    get = blocks.get if blocks is not None else (
        lambda br: reader.read_block(br.tile, br.bx, br.by))
    blocks = await asyncio.gather(*(get(br) for _, br in flat))
    out = {y: np.full((64, w.height, w.width), RAW_NODATA, np.int8) for y in w.reads}
    for (year, br), blk in zip(flat, blocks):
        src = blk[:, br.src[0], br.src[1]]
        src = src[:, ::-1] if br.flip else src
        dst = out[year][:, br.dst[0], br.dst[1]]
        if len(w.reads[year]) == 1:
            dst[...] = src
        else:
            # Several reads into one window: tiles can overlap with -128
            # collars, so a later tile must not overwrite earlier valid data.
            np.copyto(dst, src, where=dst == RAW_NODATA)
    return out


async def stream(windows, reader, sink, prefetch: int = 4, stats: Stats | None = None):
    """Run ``sink(window, arrays)`` (sync, in a thread) over every window.

    ``sink`` is the GPU+write stage, or an awaitable that produces it: the
    producer starts fetching FIRST and the sink is awaited only before the
    first window is consumed, so a model still loading in another thread costs
    nothing while the network is busy. The producer keeps up to ``prefetch``
    window fetches in flight ahead of the consumer.
    """
    shared = SharedBlocks(reader, windows)

    async def items():
        for w in windows:
            yield w, shared

    stats = await stream_items(items(), reader, sink, prefetch, stats)
    stats.extra["block_fetches"] = shared.fetches
    return stats


async def stream_items(items, reader, sink, prefetch: int = 4, stats: Stats | None = None,
                       skip=None, on_window_error=None, fetch=None):
    """``stream`` over an async iterator of ``(window, SharedBlocks)``.

    The source may be lazy -- the tile worker plans shard i+1 while shard i
    is on the GPU -- and windows of different shards flow through one queue,
    so the GPU never drains between shards.

    Failure isolation (the tile worker): with ``on_window_error(w, exc, stage)``
    a window whose fetch or sink raises is reported there and the stream goes
    on; without it the error propagates (the AOI path). ``skip(w)`` -> True
    drops a queued window unprocessed and cancels its fetch (a shard that has
    already failed). ``fetch(reader, w, shared)`` replaces ``fetch_window``; what
    it returns goes to the sink as it is."""
    stats = stats or Stats()
    q: asyncio.Queue = asyncio.Queue(maxsize=max(prefetch, 1))
    fetch = fetch or fetch_window

    async def timed(w, shared):
        t = time.perf_counter()
        arrs = await fetch(reader, w, shared)
        stats.extra.setdefault("t_first_window_ready", time.perf_counter() - T_PROC0)
        return arrs, time.perf_counter() - t

    async def producer():
        # A lazy source can fail (a tile that will not plan). Hand the error to
        # the consumer through the queue: a producer that just died left the
        # consumer blocked on q.get() forever, idle, with no traceback.
        try:
            async for w, shared in items:
                await q.put((w, asyncio.create_task(timed(w, shared))))
        except asyncio.CancelledError:
            raise
        except BaseException as exc:            # noqa: BLE001
            await q.put(exc)
            return
        await q.put(None)

    prod = asyncio.create_task(producer())
    try:
        if inspect.isawaitable(sink):
            t = time.perf_counter()
            sink = await sink
            stats.extra["t_sink_wait"] = time.perf_counter() - t
        while (item := await q.get()) is not None:
            if isinstance(item, BaseException):
                raise item
            w, task = item
            if skip is not None and skip(w):
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                continue
            t = time.perf_counter()
            if on_window_error is None:
                arrs, t_fetch = await task
            else:
                try:
                    arrs, t_fetch = await task
                except asyncio.CancelledError:
                    raise
                except Exception as exc:                # noqa: BLE001
                    on_window_error(w, exc, "fetch")
                    continue
            stats.t_wait += time.perf_counter() - t
            stats.t_fetch_sum += t_fetch
            if skip is not None and skip(w):        # failed while we waited
                continue
            if on_window_error is None:
                await asyncio.to_thread(sink, w, arrs)
            else:
                try:
                    await asyncio.to_thread(sink, w, arrs)
                except Exception as exc:                # noqa: BLE001
                    on_window_error(w, exc, "gpu")
                    continue
            stats.windows += 1
            stats.pixels += w.npix
        await prod
    except BaseException:
        # Without this a sink error left the producer blocked on q.put and
        # every queued fetch running to completion with its error unretrieved.
        prod.cancel()
        if inspect.iscoroutine(sink):
            sink.close()                 # never awaited: say so quietly
        while not q.empty():
            item = q.get_nowait()
            if isinstance(item, tuple):
                item[1].cancel()
        await asyncio.gather(prod, return_exceptions=True)
        raise
    return stats


class WriteBehind:
    """Window writes on one background thread, so the GPU thread moves on.

    ``writer.write`` (bincounts, nodata fill, deflate) used to run on the GPU
    thread between one window's D2H and the next window's H2D. Writes stay
    strictly ordered and single-threaded per process (a rasterio handle is not
    thread-safe), and at most ``depth`` windows of output are pending, which
    bounds memory at depth x ~13 MB per 1024^2 window.

    ``close_async(writer)`` queues a writer's close (overviews, .qml) on a
    second pool AFTER every write already submitted, so a finished shard's
    overview build overlaps the next shard instead of draining the pipeline.
    At most ``close_depth`` closes are pending: past that ``close_async``
    blocks (backpressure -- a slow output share must slow the GPU, not queue
    a day of finished shards in RAM).

    Errors: by default a failed write surfaces on the next ``submit`` and a
    failed close on the next ``close_async`` or ``drain``. A caller that
    isolates failures (the tile worker) passes ``on_error(exc)`` per job
    instead, and the error goes there and nowhere else.
    """

    def __init__(self, stats: Stats, depth: int = 2, close_depth: int = 4):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        self.stats = stats
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="ie-write")
        self.closer = ThreadPoolExecutor(2, thread_name_prefix="ie-close")
        self.slots = threading.BoundedSemaphore(depth)
        self.close_slots = threading.BoundedSemaphore(close_depth)
        self.futs: list = []
        self.closes: list = []

    def _job(self, writer, w, outs, on_error=None):
        try:
            t = time.perf_counter()
            writer.write(w, *outs)
            self.stats.t_write += time.perf_counter() - t
        except Exception as exc:                        # noqa: BLE001
            if on_error is None:
                raise
            on_error(exc)
        finally:
            self.slots.release()

    def submit(self, writer, w, outs, on_error=None):
        self.slots.acquire()
        for f in self.futs:
            if f.done():
                f.result()              # surface a failed write here, in order
        self.futs = [f for f in self.futs if not f.done()]
        self.futs.append(self.pool.submit(self._job, writer, w, outs, on_error))

    def _prune_closes(self):
        for f in self.closes:
            if f.done():
                f.result()              # surface a failed close promptly
        self.closes = [f for f in self.closes if not f.done()]

    def close_async(self, writer, overviews: bool = True, then=None, on_error=None):
        """Close ``writer`` after its queued writes, off the write thread;
        ``then()`` runs after the close (e.g. the shard's run record)."""
        self.close_slots.acquire()
        try:
            self._prune_closes()
        except BaseException:
            self.close_slots.release()
            raise
        # pool is FIFO and single-threaded: the barrier completes after every
        # write submitted so far, i.e. after this shard's last window
        barrier = self.pool.submit(lambda: None)

        def job():
            try:
                barrier.result()
                writer.close(overviews)
                if then is not None:
                    then()
            except Exception as exc:                    # noqa: BLE001
                if on_error is None:
                    raise
                on_error(exc)
            finally:
                self.close_slots.release()
        self.closes.append(self.closer.submit(job))

    def abort_async(self, writer, then=None):
        """Abort ``writer`` on the write thread, after every write already
        queued for it (a rasterio handle must not be closed under a write)."""
        def job():
            try:
                writer.abort()
            except Exception as exc:                    # noqa: BLE001
                # the tile has failed already; its leftovers must not fail others
                log.warning("cleaning up a failed tile: %r", exc)
            finally:
                if then is not None:
                    then()
        self.futs = [f for f in self.futs if not f.done() or f.exception()]
        self.futs.append(self.pool.submit(job))

    def drain(self):
        """Wait for every write and close; re-raise the first error."""
        for f in self.futs + self.closes:
            f.result()
        self.futs, self.closes = [], []

    def shutdown(self):
        self.pool.shutdown(wait=True)
        self.closer.shutdown(wait=True)


def gpu_sink(ensemble, writer, stats: Stats, pin: bool = True,
             behind: WriteBehind | None = None, on_write_error=None):
    """The consumer: int8 to device, model, uint8 back; the write is handed to
    ``behind`` (a background thread) when given, else done inline.

    ``writer`` is a ClassMapWriter, or a callable ``window -> ClassMapWriter``
    for a stream that spans several output rasters (tile shards)."""
    import torch
    dev = ensemble.device

    def to_dev(a):
        t = torch.from_numpy(a.reshape(64, -1))
        if pin and dev.type == "cuda":
            t = t.pin_memory()
        return t.to(dev, non_blocking=True)

    def sink(w, arrs):
        t0 = time.perf_counter()
        q18, q24 = to_dev(arrs[YEARS[0]]), to_dev(arrs[YEARS[1]])
        outs = [x.cpu().numpy() for x in ensemble(q18, q24)]
        t1 = time.perf_counter()
        stats.t_gpu += t1 - t0
        wr = writer(w) if callable(writer) and not hasattr(writer, "write") else writer
        if behind is not None:
            behind.submit(wr, w, outs,
                          None if on_write_error is None
                          else (lambda exc, w=w: on_write_error(w, exc)))
            stats.extra["t_write_submit"] = stats.extra.get("t_write_submit", 0.0) \
                + time.perf_counter() - t1
        else:
            wr.write(w, *outs)
            stats.t_write += time.perf_counter() - t1
        if hasattr(wr, "on_window"):
            wr.on_window(w)
    return sink


async def run_stream(bbox, reader, ensemble, out_dir: Path, stem: str,
                     prefetch: int = 4, pin: bool = True, overviews: bool = True,
                     index=None, prob_compress: str | None = None,
                     cog: bool = True) -> dict:
    """End-to-end streaming map for one AOI. Returns the run record.

    ``ensemble`` may be a ``DeployedEnsemble`` or an awaitable of one (e.g. a
    task loading it in a thread): planning and fetching start immediately and
    only the GPU stage waits for it. The writer needs the class lists, so it is
    opened then too.

    Nothing heavy is imported before the first fetch: ``torch`` and the writer
    (which pulls in ``infer_s2``, pandas, sklearn) are imported inside
    ``make_sink``, after the ensemble is ready -- by then the loader thread has
    imported them and the import is a dict lookup. Importing them up here held
    the event loop on the import lock while that thread imported the same
    modules, so the first range request went out ~1.5 s late.
    """
    stats = Stats()
    t0 = time.perf_counter()
    geobox, tiles, windows = await resolve(bbox, reader, index)
    stats.t_plan = time.perf_counter() - t0
    stats.blocks = n_blocks(windows)
    held: dict = {}

    async def make_sink():
        ens = await ensemble if inspect.isawaitable(ensemble) else ensemble
        import torch

        from .writer import ClassMapWriter
        held["ens"] = ens
        if hasattr(ens, "make_writer"):           # a backend with its own layers (nature4)
            held["writer"] = ens.make_writer(out_dir, stem, geobox, prob_compress=prob_compress,
                                             cog=cog)
        else:
            held["writer"] = ClassMapWriter(out_dir, stem, geobox, ens.merged_classes,
                                            ens.fine_classes, prob_compress=prob_compress,
                                            group=ens.group, cog=cog)
        if ens.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        return gpu_sink(ens, held["writer"], stats, pin, behind)

    behind = WriteBehind(stats)
    ok = False
    try:
        await stream(windows, reader, make_sink(), prefetch, stats)
        await asyncio.to_thread(behind.drain)
        ok = True
    finally:
        await asyncio.to_thread(behind.shutdown)
        if "writer" in held:
            # never finalise (colormap, overviews, .qml) a half-written raster
            if ok:
                try:
                    held["writer"].close(overviews)
                except BaseException:
                    held["writer"].abort()
                    raise
            else:
                held["writer"].abort()
    stats.t_wall = time.perf_counter() - t0
    ens, writer = held["ens"], held["writer"]
    if ens.device.type == "cuda":
        import torch
        stats.peak_gpu_mb = torch.cuda.max_memory_allocated() / 2**20
    rec = {"stem": stem, "reader": reader.name, "prefetch": prefetch,
           # every source object this AOI read, at the version it was read at
           "source_etags": dict(getattr(reader, "_etag", {})),
           "geobox": [geobox.shape.y, geobox.shape.x], "epsg": geobox.crs.epsg,
           "stats": stats.as_dict(), "counts": writer.summary(),
           "paths": {k: str(p) for k, p in writer.paths.items()}}
    (out_dir / f"{stem}.json").write_text(json.dumps(rec, indent=2, default=str))
    return rec
