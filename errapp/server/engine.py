"""The tile engine: resolve -> fetch both years -> nature4 forward -> COG -> cache.

Reuses, not re-implements:
  * ``inferenceengine.readers.RangeReader`` / ``lookup.TileLookup`` for the fetch;
  * ``infer_nature4.predict_members`` / ``compose_nine`` for the model maths
    (four-class ensemble posterior, chain-rule nine-class composition,
    ``Nature -> Logged`` folded to ``N->N``);
  * ``infer_s2.stack_aef_bands`` for the 2018/2024/diff column layout.

One persistent process: the model is loaded once, GPU work runs on a single
thread, and requests are ordered ahead of prefetch in one priority queue.
"""
from __future__ import annotations

import asyncio
import itertools
import json
import os
import shutil
import sys
import threading
import uuid
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault("NATURE4_DEF", "crib")

from . import tiles as T  # noqa: E402

PRIO_REQUEST, PRIO_PREFETCH = 0, 10
#: pixels per forward; 200_000 is infer_nature4's default, which the reference maps used
BATCH = int(os.environ.get("ERRAPP_BATCH", 200_000))
PRECISION = os.environ.get("ERRAPP_PRECISION", "fp16")        # fp32 | fp16 (members only)
_STALE_S = 30.0          # never evict a cache file touched in the last 30 s


def _uniq() -> str:
    return f"{os.getpid()}.{uuid.uuid4().hex[:8]}"


def prune_dir(d: Path, pattern: str, cap_gb: float, sidecar: str | None = None) -> dict:
    """Evict least-recently-used files matching ``pattern`` until ``d`` fits ``cap_gb``.
    Tolerates files vanishing underneath it; never touches files used in the last 30 s."""
    files = []
    for p in Path(d).glob(pattern):
        try:
            st_ = p.stat()
            files.append((st_.st_mtime, st_.st_size, p))
        except FileNotFoundError:
            continue
    files.sort()
    total, cap, freed, now = sum(f[1] for f in files), cap_gb * 2**30, 0, time.time()
    for mt, size, p in files:
        if total - freed <= cap:
            break
        if now - mt < _STALE_S:
            continue
        for q in (p, p.with_suffix(sidecar) if sidecar else None):
            if q is not None:
                try:
                    q.unlink()
                except FileNotFoundError:
                    pass
        freed += size
    return {"cache_gb": (total - freed) / 2**30, "freed_gb": freed / 2**30}


def sweep_orphans(*dirs: Path) -> int:
    """Delete half-written files (``*.tmp.tif`` / ``*.tmp`` / ``*.part``) left by a crashed writer."""
    n = 0
    for d in dirs:
        for pat in ("*.tmp.tif", "*.tmp", "*.part", "*.part.npz"):
            for p in Path(d).glob(pat):
                try:
                    p.unlink()
                    n += 1
                except FileNotFoundError:
                    pass
    return n
YEARS = (2018, 2024)


def local_root() -> Path:
    return Path(os.environ.get("ERRAPP_LOCAL", "/var/tmp/errapp"))


@dataclass
class Job:
    tile: T.Tile
    prio: int
    fut: asyncio.Future
    state: str = "queued"           # queued | running | done | error
    timings: dict = field(default_factory=dict)
    error: str | None = None


def torch_half():
    import torch
    return torch.float16


def _free_activations(m):
    """Trunks keep their last forward's activations (``last_h`` is ~5 GB for one
    siamese member at a 200k-pixel batch); drop them so the GPU holds one member's
    worth, not fifteen. They are written by every forward before they are read."""
    import torch
    for mod in getattr(m, "_modules_", ()):
        for sub in mod.modules():
            for k, v in list(vars(sub).items()):
                if k.startswith("last_") and isinstance(v, (torch.Tensor, list, tuple)):
                    setattr(sub, k, None)
    torch.cuda.empty_cache()


class Engine:
    def __init__(self, model_dir: Path | None = None, raw_cache_gb: float | None = None,
                 workers: int = 2, prefetch_enabled: bool = True, root: Path | None = None,
                 precision: str | None = None, tile_cache_gb: float | None = None):
        self.root = Path(root) if root else local_root()
        self.precision = precision or PRECISION
        if self.precision not in ("fp32", "fp16"):
            raise ValueError("ERRAPP_PRECISION must be fp32 or fp16")
        self.tile_cache_gb = float(tile_cache_gb if tile_cache_gb is not None
                                   else os.environ.get("ERRAPP_TILE_CACHE_GB", 1.0))
        self.model_dir = Path(model_dir or os.environ.get("ERRAPP_MODEL_DIR")
                              or self.root / "models" / "W1ac25_s0")
        self.raw_cache_gb = float(raw_cache_gb if raw_cache_gb is not None
                                  else os.environ.get("ERRAPP_RAW_CACHE_GB", 0.25))
        self.n_workers = workers
        self.prefetch_enabled = prefetch_enabled
        self.cogs: dict[str, tuple] = {}            # cog id -> (SourceTile 2018, 2024)
        self.jobs: dict[str, Job] = {}
        self.timings_load: dict = {}
        self._seq = itertools.count()
        self._gpu = ThreadPoolExecutor(1, thread_name_prefix="errapp-gpu")
        self._prune_lock = threading.Lock()
        self._keylocks: dict = {}
        self._bg: set = set()

    # ---------------------------------------------------------------- startup
    def load_model(self):
        """Load the persisted ensemble (fits and persists it first if absent)."""
        sys.path.insert(0, str(REPO))
        import infer_nature4 as N
        from . import model_store
        t0 = time.time()
        if not (self.model_dir / "manifest.json").exists():
            t = time.time()
            model_store.fit_and_save(self.model_dir)
            self.timings_load["fit_s"] = time.time() - t
        t = time.time()
        fitted, W, cols, eq, fit, man = N.load_ensemble(self.model_dir)
        self.timings_load["load_s"] = time.time() - t
        self.N = N
        self.fitted, self.W, self.aef_cols, self.manifest = fitted, W, list(cols), man
        self.siam = [k for k, (_, sp) in N.MEMBERS.items() if sp["kind"] != "flat4"]
        self.model_hash = man["sha256"][:12]
        # codes -> labels, from the code itself (never the palette order)
        self.level = list(N.LEVEL)
        self.names4 = [N.NAMES[g] for g in self.level]
        dummy_q = np.full((1, 4), 0.25, "float32")
        n_fine = {k: (np.full((1, len(self.fitted[k][1][0].fine_classes_)), 1.0, "float32"),
                      list(self.fitted[k][1][0].fine_classes_)) for k in self.siam}
        _, self.names9 = N.compose_nine(dummy_q, n_fine)
        self.colors4 = {n: list(N.COLORS[n]) for n in self.names4}
        from infer_cities import CLASS_COLORS
        self.colors9 = {n: list(CLASS_COLORS.get(n, (120, 120, 120))) for n in self.names9}
        import torch
        from aef_loader.utils import _build_dequant_lut
        self.lut = np.asarray(_build_dequant_lut(), dtype="float32")
        self.timings_load["total_s"] = time.time() - t0
        self.timings_load["torch"] = torch.__version__
        self.tiles_dir = self.root / "tiles" / f"{self.model_hash}-{self.precision}"
        self.tiles_dir.mkdir(parents=True, exist_ok=True)
        self.timings_load["orphans_swept"] = sweep_orphans(self.tiles_dir)

    def warmup(self) -> float:
        """One tiny forward so CUDA init / cuBLAS handles are not billed to the first tile."""
        t = time.perf_counter()
        q = np.zeros((64, 32, 32), np.int8)
        self.infer_arrays(q, q)
        self.timings_load["warmup_s"] = time.perf_counter() - t
        return self.timings_load["warmup_s"]

    def open_io(self):
        """Reader + lookup. Call from inside the event loop that will use them."""
        from inferenceengine.lookup import TileLookup
        from inferenceengine.readers import RangeReader
        self.raw_dir = self.root / "rawcache"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        sweep_orphans(self.raw_dir, self.root / "lookup", self.root / "layout")
        self.lookup = TileLookup(self.root / "lookup")
        self.reader = RangeReader(max_concurrency=128, layout_cache=self.root / "layout",
                                  block_cache=self.raw_dir if self.raw_cache_gb > 0 else None)
        # Two lanes, one GPU. Worker 0 takes requests first, then prefetch; the others take
        # requests only, so a request never waits behind a second in-flight prefetch.
        self.q_req: asyncio.Queue = asyncio.Queue()
        self.q_pf: asyncio.Queue = asyncio.Queue()
        self._work = asyncio.Event()
        self._workers = [asyncio.create_task(self._worker(prefetch_lane=(i == 0)))
                         for i in range(self.n_workers)]

    async def close(self):
        for w in self._workers:
            w.cancel()

    # --------------------------------------------------------------- resolve
    def _keylock(self, key) -> asyncio.Lock:
        return self._keylocks.setdefault(key, asyncio.Lock())

    async def _describe(self, path: str, year: int):
        """``reader.describe`` serialised per object: it writes ``<key>.part.npz`` and two
        concurrent first calls collide on that name (inferenceengine is not edited)."""
        async with self._keylock(("d", path)):
            return await self.reader.describe(path, year)

    async def _query(self, bbox, year: int):
        """``lookup.query`` serialised per (bbox, year): same ``.part`` collision."""
        async with self._keylock(("q", tuple(round(v, 9) for v in bbox), year)):
            return await self.lookup.query(bbox=bbox, years=year)

    async def _register(self, hits18, hits24, epsg):
        d18 = [await self._describe(h.path, 2018) for h in hits18 if h.crs_epsg == epsg]
        d24 = [await self._describe(h.path, 2024) for h in hits24 if h.crs_epsg == epsg]
        for a in d18:
            for b in d24:
                if (a.c, a.f) != (b.c, b.f):
                    continue
                for nm in ("width", "height", "block", "a", "e", "epsg"):
                    if getattr(a, nm) != getattr(b, nm):
                        raise ValueError(f"AEF 2018/2024 COGs at ({a.c}, {a.f}) disagree on {nm}: "
                                         f"{getattr(a, nm)} vs {getattr(b, nm)}")
                if not (a.width == a.height == T.COG_PX and a.block == T.BLOCK
                        and a.a == T.RES and a.e == T.RES):
                    raise ValueError(f"unexpected AEF COG layout at ({a.c}, {a.f}): "
                                     f"{a.width}x{a.height}, block {a.block}, res ({a.a}, {a.e}); "
                                     f"errapp assumes {T.COG_PX}^2, {T.BLOCK} blocks, {T.RES} m south-up")
                cog = T.Cog(epsg, a.c, a.f)
                self.cogs[cog.id] = (a, b)

    async def tile_at(self, lon: float, lat: float) -> T.Tile:
        from pyproj import Transformer
        from label_cell import utm_epsg
        eps = 1e-6
        bbox = (lon - eps, lat - eps, lon + eps, lat + eps)
        h18, h24 = await asyncio.gather(self._query(bbox, 2018), self._query(bbox, 2024))
        canon = utm_epsg(lon, lat)                      # MGRS zone incl. 32V and Svalbard
        best = None
        for epsg in sorted({h.crs_epsg for h in h18}):
            await self._register(h18, h24, epsg)
            x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
            for cid, (a, _) in list(self.cogs.items()):
                cog = T.Cog(a.epsg, a.c, a.f)
                if cog.epsg != epsg:
                    continue
                t = T.tile_containing(cog, x, y)
                if t is None:
                    continue
                x0, y0, x1, y1 = cog.extent
                d = (x - (x0 + x1) / 2) ** 2 + (y - (y0 + y1) / 2) ** 2
                key = (epsg != canon, d)                # canonical zone first, then nearest
                if best is None or key < best[0]:
                    best = (key, t)
        if best is None:
            raise LookupError(f"no AlphaEarth coverage at ({lon}, {lat})")
        return best[1]

    async def ensure_cog(self, cog: T.Cog):
        if cog.id in self.cogs:
            return
        from pyproj import Transformer
        x0, y0, x1, y1 = cog.extent
        lon, lat = Transformer.from_crs(cog.epsg, 4326, always_xy=True).transform(
            (x0 + x1) / 2, (y0 + y1) / 2)
        eps = 1e-4
        bbox = (lon - eps, lat - eps, lon + eps, lat + eps)
        h18, h24 = await asyncio.gather(self._query(bbox, 2018), self._query(bbox, 2024))
        await self._register(h18, h24, cog.epsg)
        if cog.id not in self.cogs:
            raise LookupError(f"COG {cog.id} not found in the index")

    def bounds_lonlat(self, tile: T.Tile):
        from pyproj import Transformer
        x0, y0, x1, y1 = tile.bounds_utm
        tr = Transformer.from_crs(tile.cog.epsg, 4326, always_xy=True)
        xs, ys = zip(*(tr.transform(x, y) for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))))
        return [min(xs), min(ys), max(xs), max(ys)]

    async def tiles_for_bbox(self, bbox) -> list:
        """Every tile whose 10.24 km block has a positive-area overlap with the lon/lat rectangle
        ``bbox`` (west, south, east, north): the rectangle's outline is densified, projected to the
        COG's EPSG and intersected with the 1024-block grid, so a patch that only clips a tile corner
        still lists that tile. Only the canonical UTM zone of the bbox centre is used when it has
        coverage (otherwise every zone found). Sorted by zone, then north to south, west to east."""
        from pyproj import Transformer
        from shapely.geometry import Polygon, box
        from label_cell import utm_epsg
        w, s, e, n = (float(v) for v in bbox)
        h18, h24 = await asyncio.gather(self._query((w, s, e, n), 2018), self._query((w, s, e, n), 2024))
        epsgs = sorted({h.crs_epsg for h in h18})
        if not epsgs:
            return []
        canon = utm_epsg((w + e) / 2, (s + n) / 2)
        use = [canon] if canon in epsgs else epsgs
        k = 40
        ring = ([(w + (e - w) * i / k, s) for i in range(k)] + [(e, s + (n - s) * i / k) for i in range(k)]
                + [(e - (e - w) * i / k, n) for i in range(k)] + [(w, n - (n - s) * i / k) for i in range(k)])
        step = T.BLOCK * T.RES
        found = {}
        for epsg in use:
            await self._register(h18, h24, epsg)
            tr = Transformer.from_crs(4326, epsg, always_xy=True)
            poly = Polygon([tr.transform(lo, la) for lo, la in ring])
            px0, py0, px1, py1 = poly.bounds
            for a, _ in list(self.cogs.values()):
                if a.epsg != epsg:
                    continue
                cog = T.Cog(a.epsg, a.c, a.f)
                for by in range(max(0, int((py0 - cog.f) // step)), min(T.NBLK - 1, int((py1 - cog.f) // step)) + 1):
                    for bx in range(max(0, int((px0 - cog.c) // step)), min(T.NBLK - 1, int((px1 - cog.c) // step)) + 1):
                        t = T.Tile(cog, by, bx)
                        if poly.intersection(box(*t.bounds_utm)).area > 0:
                            found.setdefault(t.id, t)
        return sorted(found.values(), key=lambda t: (t.cog.epsg, -t.bounds_utm[3], t.bounds_utm[0]))

    def corners_lonlat(self, tile: T.Tile):
        """SW, NW, NE, SE corners as [lon, lat]."""
        from pyproj import Transformer
        x0, y0, x1, y1 = tile.bounds_utm
        tr = Transformer.from_crs(tile.cog.epsg, 4326, always_xy=True)
        return [list(tr.transform(x, y)) for x, y in ((x0, y0), (x0, y1), (x1, y1), (x1, y0))]

    # ------------------------------------------------------------------ cache
    def path_of(self, tile: T.Tile) -> Path:
        return self.tiles_dir / f"{tile.id}.tif"

    def is_cached(self, tile: T.Tile) -> bool:
        return self.path_of(tile).exists()

    def status(self, tile: T.Tile) -> str:
        if self.is_cached(tile):
            return "cached"
        j = self.jobs.get(tile.id)
        if j is None:
            return "absent"
        return {"done": "cached", "error": "error"}.get(j.state, j.state)

    # ------------------------------------------------------------------ queue
    def submit(self, tile: T.Tile, prio: int) -> asyncio.Future:
        loop = asyncio.get_running_loop()
        j = self.jobs.get(tile.id)
        if self.is_cached(tile):
            f = loop.create_future()
            f.set_result(self.path_of(tile))
            return f
        return self._submit_job(tile, prio, loop)

    def _submit_job(self, tile, prio, loop):
        j = self.jobs.get(tile.id)
        if j is not None and j.state in ("queued", "running"):
            if prio < j.prio and j.state == "queued":      # a request outranks its own prefetch
                j.prio = prio
                self._enqueue(prio, tile.id)
            return asyncio.shield(j.fut)         # each awaiter gets its own future
        j = Job(tile, prio, loop.create_future())
        self.jobs[tile.id] = j
        self._enqueue(prio, tile.id)
        return asyncio.shield(j.fut)

    def _enqueue(self, prio: int, tid: str):
        (self.q_req if prio < PRIO_PREFETCH else self.q_pf).put_nowait((prio, next(self._seq), tid))
        self._work.set()

    @property
    def queue_size(self) -> int:
        return self.q_req.qsize() + self.q_pf.qsize()

    async def _worker(self, prefetch_lane: bool):
        while True:
            item = None
            for q in ((self.q_req, self.q_pf) if prefetch_lane else (self.q_req,)):
                if not q.empty():
                    item = q.get_nowait()
                    break
            if item is None:
                self._work.clear()
                if self.q_req.empty() and (not prefetch_lane or self.q_pf.empty()):
                    await self._work.wait()
                continue
            prio, _, tid = item
            j = self.jobs.get(tid)
            if j is None or j.state != "queued" or prio > j.prio:
                continue                                    # stale entry (re-queued higher)
            j.state = "running"
            try:
                path = await self._process(j)
                j.state = "done"
                if not j.fut.done():
                    j.fut.set_result(path)
            except Exception as exc:                        # noqa: BLE001
                j.state, j.error = "error", f"{type(exc).__name__}: {exc}"
                if not j.fut.done():
                    j.fut.set_exception(exc)
                    j.fut.exception()                       # mark retrieved (prefetch has no awaiter)

    # ------------------------------------------------------------------ work
    async def fetch(self, tile: T.Tile):
        """(q18, q24) int8 ``(64, 1024, 1024)``, north-up, -128 = nodata."""
        await self.ensure_cog(tile.cog)
        s18, s24 = self.cogs[tile.cog.id]
        a, b = await asyncio.gather(self.reader.read_block(s18, tile.bx, tile.by),
                                    self.reader.read_block(s24, tile.bx, tile.by))
        return a[:, ::-1], b[:, ::-1]                       # south-up -> north-up

    async def _process(self, j: Job) -> Path:
        tile = j.tile
        t0 = time.perf_counter()
        q18, q24 = await self.fetch(tile)
        j.timings["fetch_s"] = time.perf_counter() - t0
        loop = asyncio.get_running_loop()
        path = await loop.run_in_executor(self._gpu, self._infer_write, tile, q18, q24, j.timings)
        j.timings["total_s"] = time.perf_counter() - t0
        await loop.run_in_executor(None, self._prune)
        return path

    def _prune(self):
        with self._prune_lock:                              # one pruner at a time
            if self.raw_cache_gb > 0:
                prune_dir(self.raw_dir, "*.zst64", self.raw_cache_gb)
            prune_dir(self.tiles_dir, "*.tif", self.tile_cache_gb, sidecar=".json")

    def infer_arrays(self, q18, q24):
        """The nature4 forward on two int8 ``(64, h, w)`` blocks.

        Returns ``codes4, codes9, p9`` flat (n,), (n,), (n, 9) and the validity mask."""
        N = self.N
        from infer_s2 import stack_aef_bands
        t = time.perf_counter()
        h, w = q18.shape[1:]
        e18 = self.lut[q18.astype(np.int16) + 128]          # -128 -> NaN, as aef_loader
        e24 = self.lut[q24.astype(np.int16) + 128]
        aef_bands = stack_aef_bands(e18, e24, self.aef_cols)
        del e18, e24
        valid = np.isfinite(aef_bands).all(0)
        t_prep = time.perf_counter() - t
        t = time.perf_counter()
        n = h * w
        if not valid.any():
            codes4 = np.full(n, N.NODATA, "uint8")
            return codes4, codes4.copy(), np.full((n, len(self.names9)), 255, "uint8"), valid, \
                {"prep_s": t_prep, "gpu_s": 0.0}
        P, fine = N.predict_members(self.fitted, aef_bands, self.aef_cols, valid, BATCH,
                                    fine_for=self.siam,
                                    after_model=_free_activations,
                                    autocast=torch_half() if self.precision == "fp16" else None)
        q = (P * self.W[:, None, :]).sum(0)
        q = q / np.clip(q.sum(1, keepdims=True), 1e-12, None)
        codes4 = q.argmax(1).astype("uint8")
        codes4[~valid] = N.NODATA
        p9, _ = N.compose_nine(q, fine)
        codes9 = p9.argmax(1).astype("uint8")
        codes9[~valid] = N.NODATA
        pr9 = np.round(p9 * 250).clip(0, 250).astype("uint8")
        pr9[~valid] = 255
        return codes4, codes9, pr9, valid, {"prep_s": t_prep, "gpu_s": time.perf_counter() - t}

    def _infer_write(self, tile, q18, q24, timings):
        h, w = q18.shape[1:]
        codes4, codes9, pr9, valid, tm = self.infer_arrays(q18, q24)
        timings.update(tm)
        t = time.perf_counter()
        path = self.write_tile(tile, codes4.reshape(h, w), codes9.reshape(h, w),
                               pr9.reshape(h, w, -1), float(valid.mean()), timings)
        timings["write_s"] = time.perf_counter() - t
        return path

    def write_tile(self, tile, codes4, codes9, pr9, valid_frac, timings):
        """Write a real COG (IFD first, 256 px blocks, deflate, band-interleaved, overviews)
        atomically: unique tmp names per writer, then ``os.replace``."""
        import rasterio
        import rasterio.shutil
        from rasterio.crs import CRS
        from rasterio.transform import Affine
        h, w = codes4.shape
        final = self.path_of(tile)
        u = _uniq()
        tmp = final.with_name(f"{final.stem}.{u}.src.tmp.tif")
        tmp_cog = final.with_name(f"{final.stem}.{u}.tmp.tif")
        names = ["nine-class code", "four-class code"] + [f"P({c}) x 250" for c in self.names9]
        try:
            with rasterio.open(tmp, "w", driver="GTiff", height=h, width=w, count=2 + pr9.shape[2],
                               dtype="uint8", crs=CRS.from_epsg(tile.cog.epsg),
                               transform=Affine(*tile.transform), nodata=255, tiled=True,
                               blockxsize=256, blockysize=256) as dst:
                dst.write(codes9, 1)
                dst.write(codes4, 2)
                for b in range(pr9.shape[2]):
                    dst.write(pr9[:, :, b], 3 + b)
                for i, nme in enumerate(names):
                    dst.set_band_description(i + 1, nme)
                dst.update_tags(tile_id=tile.id, model=self.manifest.get("model", "W1ac25"),
                                model_sha256=self.manifest["sha256"], precision=self.precision,
                                valid_fraction=f"{valid_frac:.6f}",
                                classes9=json.dumps(self.names9), classes4=json.dumps(self.names4))
            rasterio.shutil.copy(tmp, tmp_cog, driver="COG", BLOCKSIZE=256, COMPRESS="DEFLATE",
                                 INTERLEAVE="BAND", RESAMPLING="NEAREST", OVERVIEW_RESAMPLING="NEAREST")
            os.replace(tmp_cog, final)
        finally:
            for p in (tmp, tmp_cog):
                try:
                    p.unlink()
                except FileNotFoundError:
                    pass
        side = final.with_suffix(".json")
        tmp_j = side.with_name(f"{side.stem}.{_uniq()}.tmp")
        tmp_j.write_text(json.dumps(
            {"tile": tile.id, "timings": timings, "model_sha256": self.manifest["sha256"],
             "precision": self.precision, "valid_fraction": valid_frac}))
        os.replace(tmp_j, side)
        return final

    # ----------------------------------------------------------- prefetch
    async def neighbour_tiles(self, tile: T.Tile):
        """The 8 surrounding tiles; those across a COG edge are resolved by their
        centre point (they may sit in another COG or zone), and are skipped if
        there is no coverage."""
        from pyproj import Transformer
        out, seen = [], {tile.id}
        for dy, dx, nb in T.neighbours(tile):
            if nb is None:
                x, y = T.neighbour_centre(tile, dy, dx)
                lon, lat = Transformer.from_crs(tile.cog.epsg, 4326, always_xy=True).transform(x, y)
                try:
                    nb = await self.tile_at(lon, lat)
                except LookupError:
                    continue
            if nb.id in seen:                       # a corner can resolve to the same tile twice
                continue
            seen.add(nb.id)
            out.append(nb)
        return out

    async def prefetch_neighbours(self, tile: T.Tile):
        if not self.prefetch_enabled:
            return []
        nbs = await self.neighbour_tiles(tile)
        for nb in nbs:
            self.submit(nb, PRIO_PREFETCH)
        return nbs
