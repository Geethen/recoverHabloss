"""The fast path of the tile worker (``--tiles`` with a nature4 ensemble).

``tiles.run_tiles`` keeps everything that makes a long run safe -- planning,
failure isolation, records, resume, staging -- and hands its windows to the three
pieces here instead of ``engine.gpu_sink`` + ``nature4.Nature4Writer``:

* **``FastSink``**: pixels are picked, sent to the GPU and written on separate
  threads, so the GPU never waits for a tile to be compressed. It runs the same
  code as ``country``: ``fastnature4`` behind ``country.Gpu`` (out-of-memory
  back-off and fp32 fallback included) and ``country``'s pixel gathering.
* **``TileWriter``**: ``cogpack`` instead of scratch GTiffs, overviews and a COG
  conversion. Same file names, bands, palettes and tags as ``Nature4Writer``.
* **``Clip``**: the model runs only on pixels inside a boundary, and optionally
  only in the tile's own UTM zone, so overlapping zones are not inferred twice.

Not here: sharpening, fp32, the deployed model, plain GTiffs. Those keep the old
path (``why_not``).
"""
from __future__ import annotations

import logging
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba
import numpy as np

from .cogpack import TILE, WIN, Raster, assemble
from .country import NOD, YEARS, Gpu, _pick, _valid, layer_specs

log = logging.getLogger("inferenceengine.fasttiles")


def why_not(ens, prob_compress=None, cog=True) -> str | None:
    """Why this ensemble and these options need the old path, or None."""
    if not hasattr(ens, "level") or not hasattr(ens, "members"):
        return "not a nature4 ensemble"
    if not getattr(ens, "fp16", False):
        return "fp32 was asked for (--no-fp16)"
    if ens.sharpen:
        return "--sharpen needs each pixel's neighbours"
    if prob_compress not in (None, "zstd"):
        return f"--probs {prob_compress}"
    if not cog:
        return "--no-cog"
    bad = [e["tag"] for e in getattr(ens, "cp", None) or []
           if e["method"] not in ("lac|marginal", "lac|class", "lac|clustered")]
    if bad:
        return f"conformal sets that are not plain LAC: {bad}"
    return None


# --------------------------------------------------------------------- output
class TileWriter:
    """One tile's products, one ``cogpack.Raster`` per band. Windows arrive in any
    order and from several threads; one that does not sit on the 1024 px grid (the
    years' tiles are offset) waits until its 1024 px cell is complete."""

    def __init__(self, folder: Path, stem: str, geobox, specs, tags=None, cp=()):
        self.folder, self.stem, self.geobox = Path(folder), stem, geobox
        self.H, self.W = geobox.shape.y, geobox.shape.x
        self.strip = WIN
        while self.strip < self.H:
            self.strip *= 2
        self.specs, self.tags = specs, {k: str(v) for k, v in (tags or {}).items()}
        self.cp = {e["tag"]: e for e in cp or ()}
        self.keys = list(dict.fromkeys(s["key"] for s in specs))
        self.paths = {k: self.folder / f"{stem}_{k}.tif" for k in self.keys}
        self.layers = {s["key"]: (s["classes"], s["colors"]) for s in specs if s.get("classes")}
        self.counts = {k: np.zeros(256, np.int64) for k in self.layers}
        self.in_set = Counter()
        self.rasters, self.cells, self.lock = {}, {}, threading.Lock()
        self.closed = self.empty = False
        self.idle, self.active = threading.Condition(), 0

    def _raster(self, j):
        with self.lock:
            if self.closed:
                raise RuntimeError(f"{self.stem}: writer is closed")
            if not self.rasters:
                self.folder.mkdir(parents=True, exist_ok=True)
            if j not in self.rasters:
                s = self.specs[j]
                self.rasters[j] = Raster(self.folder / f".{self.stem}.{j:02d}", self.strip, self.W, s["dtype"],
                                         s["nodata"], s["predictor"], bool(s.get("stack")))
            return self.rasters[j]

    def write(self, w, flat, out):
        """``out[key]`` (GPU products, (n,) or (K, n)) at positions ``flat`` of ``w``."""
        with self.idle:
            if self.closed:
                raise RuntimeError(f"{self.stem}: writer is closed")
            self.active += 1
        try:
            self._write(w, flat, out)
        finally:
            with self.idle:
                self.active -= 1
                self.idle.notify_all()

    def _write(self, w, flat, out):
        h, wd = w.height, w.width
        on_grid = not (w.row0 % WIN or w.col0 % WIN) and (h == WIN or w.row0 + h == self.H) \
            and (wd == WIN or w.col0 + wd == self.W)
        n = len(self.specs)
        first = (w.row0 + w.col0) // WIN % n                    # threads start on different layers
        for j in [*range(first, n), *range(first)]:
            s = self.specs[j]
            v = out[s["key"]] if s["row"] is None else out[s["key"]][s["row"]]
            a = np.full(h * wd, s["nodata"], s["dtype"])
            a[flat] = v
            a = a.reshape(h, wd)
            if on_grid:
                self._raster(j).add(w.row0, w.col0, a)
            else:
                self._cell(j, w, a)
            if s["key"] in self.counts:
                cnt = np.bincount(v, minlength=256)
                with self.lock:
                    self.counts[s["key"]] += cnt
        for tag, e in self.cp.items():
            lab = out[{"bin": "change", "four": "merged2", "nine": "coarse3"}[e["level"]]]
            k = int(((out[f"{tag}_mask"] >> lab.astype(np.uint16)) & 1).sum())
            with self.lock:
                self.in_set[tag] += k

    def _cell(self, j, w, a):
        s = self.specs[j]
        for R in range(w.row0 // WIN * WIN, w.row0 + w.height, WIN):
            for C in range(w.col0 // WIN * WIN, w.col0 + w.width, WIN):
                h, wd = min(WIN, self.H - R), min(WIN, self.W - C)
                r0, r1 = max(R, w.row0), min(R + h, w.row0 + w.height)
                c0, c1 = max(C, w.col0), min(C + wd, w.col0 + w.width)
                with self.lock:
                    cell = self.cells.setdefault((j, R, C), [np.full((h, wd), s["nodata"], s["dtype"]), 0])
                    cell[0][r0 - R:r1 - R, c0 - C:c1 - C] = a[r0 - w.row0:r1 - w.row0, c0 - w.col0:c1 - w.col0]
                    cell[1] += (r1 - r0) * (c1 - c0)
                    full = cell[1] == h * wd
                    if full:
                        del self.cells[j, R, C]
                if full:
                    self._raster(j).add(R, C, cell[0])

    def files(self) -> list[Path]:
        return [*self.paths.values(), *(self.paths[k].with_suffix(".qml") for k in self.layers)]

    def close(self, overviews: bool = True):
        """``overviews`` is the old writers' switch; they are always written here."""
        from .writer import _write_qml
        for (j, R, C), (a, _) in sorted(self.cells.items()):      # cells one year never completed
            self._raster(j).add(R, C, a)
        self.cells = {}
        self.empty = not int(self.counts["merged2"].sum())
        try:
            if not self.empty:
                for key in self.keys:
                    js = [j for j, s in enumerate(self.specs) if s["key"] == key]
                    s = self.specs[js[0]]
                    many = s["row"] is not None
                    strips = [self._raster(j).close() for j in js]
                    tags = {**self.tags, **(s.get("tags") or {})}
                    if many:
                        tags.update(nodata="255", **{f"band{i}": self.specs[j]["description"] for i, j in enumerate(js, 1)})
                    assemble(self.paths[key], strips if many else strips[0], self.strip, self.H, self.W, dtype=s["dtype"],
                             nodata=s["nodata"], predictor=s["predictor"], mean=bool(s.get("stack")),
                             epsg=self.geobox.crs.epsg, T=self.geobox.transform, tmp=self.folder,
                             colormap=s.get("colormap"), tags=tags, scale=s.get("scale"),
                             description=[self.specs[j]["description"] for j in js] if many else None)
                    if key in self.layers:
                        names, colors = self.layers[key]
                        _write_qml(self.paths[key].with_suffix(".qml"), {c: i for i, c in enumerate(names)}, colors)
        finally:
            with self.lock:
                self.closed = True
            for ra in self.rasters.values():
                ra.delete()

    def abort(self):
        with self.idle:                       # no new write starts, and no file goes while a thread writes to it
            self.closed = True
            self.idle.wait_for(lambda: not self.active, timeout=120)
        self.cells = {}
        for ra in self.rasters.values():
            ra.delete()
        for f in self.files():
            f.unlink(missing_ok=True)

    def summary(self) -> dict:
        out = {k: {c: int(self.counts[k][i]) for i, c in enumerate(names)} for k, (names, _) in self.layers.items()}
        if self.cp:
            n = int(self.counts["merged2"].sum())
            out["conformal"] = {t: dict(level=e["level"], method=e["method"], alpha=e["alpha"], n=n,
                                        label_in_set=self.in_set[t]) for t, e in self.cp.items()}
        return out


def tile_specs(fast, ens, probs: bool) -> list[dict]:
    """``country``'s layers, which carry the key the tile files are named by."""
    return layer_specs(fast, ens, probs)


# --------------------------------------------------------------------- pixels
@numba.njit(nogil=True, cache=True)
def _where(r0, r1, c0, c1, w, flip, sr, sc, pos, rr, cc, at):
    """Pixels of window rows r0:r1, cols c0:c1 that are wanted (``pos`` >= 0: their
    place in the compact arrays), with their row and column in the source block."""
    n = 0
    for r in range(r0, r1):
        q = sr + (r1 - 1 - r if flip else r - r0)
        for c in range(c0, c1):
            p = pos[r * w + c]
            if p >= 0:
                rr[n], cc[n], at[n] = q, sc + c - c0, p
                n += 1
    return n


async def fetch_blocks(reader, w, shared):
    """The window's source blocks as they are: [(year, read, block)]."""
    import asyncio
    flat = [(y, br) for y, reads in w.reads.items() for br in reads]
    get = shared.get if shared is not None else (lambda br: reader.read_block(br.tile, br.bx, br.by))
    return [(y, br, b) for (y, br), b in zip(flat, await asyncio.gather(*(get(br) for _, br in flat)))]


def pixels(w, got, region=None, transform=None):
    """(flat positions, {year: (64, n) int8}) of the window's pixels that lie in
    ``region`` and have every band in both years, or None."""
    h, wd = w.height, w.width
    if region is None:
        flat = np.arange(h * wd, dtype=np.int32)
        pos = flat
    else:
        flat = inside(region, transform, w)
        if not len(flat):
            return None
        pos = np.full(h * wd, -1, np.int32)
        pos[flat] = np.arange(len(flat), dtype=np.int32)
    E = {y: np.full((64, len(flat)), NOD, np.int8) for y in YEARS}
    rr, cc, at = (np.empty(len(flat), np.int32) for _ in range(3))
    for y, br, blk in got:
        (r0, r1), (c0, c1) = ((s.start, s.stop) for s in br.dst)
        n = _where(r0, r1, c0, c1, wd, br.flip, br.src[0].start, br.src[1].start, pos, rr, cc, at)
        _pick(blk, rr[:n], cc[:n], at[:n], E[y])
    ok = np.empty(len(flat), np.bool_)
    _valid(E[YEARS[0]], E[YEARS[1]], np.arange(len(flat), dtype=np.int32), ok)
    if ok.all():
        return flat, E
    if not ok.any():
        return None
    return flat[ok], {y: a[:, ok] for y, a in E.items()}


# ------------------------------------------------------------------- boundary
def inside(region, transform, w) -> np.ndarray:
    """Flat positions of ``w``'s pixels whose centre is in ``region``."""
    import shapely
    from affine import Affine
    from rasterio.features import rasterize
    h, wd = w.height, w.width
    T = transform @ Affine.translation(w.col0, w.row0)
    b = T.c - 20, T.f - (h + 2) * 10, T.c + (wd + 2) * 10, T.f + 20
    polys = [g for g in shapely.get_parts(shapely.intersection(region, shapely.box(*b))) if g.geom_type == "Polygon"]
    if not polys:
        return np.empty(0, np.int32)
    m = rasterize(polys, out_shape=(h, wd), transform=T, fill=0, default_value=1, dtype="uint8")
    return np.flatnonzero(m).astype(np.int32)


class Clip:
    """Where the model runs. ``path``: polygons (a country, or land); ``pad`` metres
    are added around them. ``own_zone``: only the 6 degrees the tile's UTM zone is
    for (+30 m), because neighbouring zones' tiles overlap and each pixel is needed
    from one zone only."""

    def __init__(self, path=None, layer=None, pad: float = 30.0, own_zone: bool = False):
        self.path, self.layer, self.pad, self.own_zone, self.bands = path, layer, pad, own_zone, {}
        self.geoms = None
        if path:
            import shapely

            from .tiles import load_polygons
            self.geoms = load_polygons(path, layer)
            self.tree = shapely.STRtree(self.geoms)
        self.lock = threading.Lock()

    def identity(self) -> dict:
        """What a tile record must agree on for a resume."""
        import hashlib
        out = {}
        if self.path:
            h = hashlib.sha256(Path(self.path).read_bytes()).hexdigest()
            out["clip"] = f"{h[:16]}{':' + self.layer if self.layer else ''}+{self.pad:g}m"
        if self.own_zone:
            out["own_zone"] = True
        return out

    def _band(self, zone, crs):
        from .globe import zone_band
        with self.lock:
            if zone not in self.bands:
                self.bands[zone] = zone_band(zone, crs)
            return self.bands[zone]

    def tile(self, geobox, zone: str):
        """The part of a tile to run, in its own CRS: a geometry, ``None`` for all
        of it, or an empty geometry for none of it."""
        import shapely
        from pyproj import Transformer
        T, epsg = geobox.transform, geobox.crs.epsg
        H, W = geobox.shape.y, geobox.shape.x
        box = region = shapely.box(T.c, T.f - 10 * H, T.c + 10 * W, T.f)
        if self.own_zone:
            region = region.intersection(self._band(zone, f"EPSG:{epsg}"))
        if self.geoms is not None and not region.is_empty:
            # lon/lat limits with longitudes run on past 180, so a tile on the
            # antimeridian is one interval and is asked for twice
            mid = -183.0 + 6 * int(zone[:-1])
            to_ll = Transformer.from_crs(epsg, 4326, always_xy=True)
            ring = shapely.segmentize(shapely.box(*region.buffer(self.pad + 1000).bounds), 5000)
            x, y = to_ll.transform(*shapely.get_coordinates(ring).T)
            x = (x - mid + 180) % 360 - 180 + mid
            x0, y0, x1, y1 = x.min(), y.min(), x.max(), y.max()
            found = []
            for shift in (-360.0, 0.0, 360.0):
                q = shapely.box(x0 + shift, y0, x1 + shift, y1)
                hit = self.geoms[self.tree.query(q, predicate="intersects")]
                if len(hit):
                    g = shapely.clip_by_rect(hit, x0 + shift, y0, x1 + shift, y1)
                    found.append(shapely.segmentize(g[~shapely.is_empty(g)], 0.02))
            if not found:
                return shapely.Polygon()
            to_xy = Transformer.from_crs(4326, epsg, always_xy=True)
            g = shapely.transform(np.concatenate(found), lambda p: np.column_stack(to_xy.transform(p[:, 0], p[:, 1])))
            land = shapely.union_all(shapely.buffer(shapely.make_valid(g), self.pad, quad_segs=4))
            region = region.intersection(land)
        if region.is_empty or not region.area:
            return shapely.Polygon()
        if shapely.covers(region, box):
            return None
        region = shapely.multipolygons([p for p in shapely.get_parts(region) if p.geom_type == "Polygon"])
        shapely.prepare(region)
        return region

    @staticmethod
    def windows(windows, region, geobox):
        """Only the windows the region touches."""
        import shapely
        if region is None:
            return windows
        T = geobox.transform
        b = np.array([(w.col0, w.row0, w.width, w.height) for w in windows], float).reshape(-1, 4) * 10
        x0, y1 = T.c + b[:, 0], T.f - b[:, 1]
        hit = shapely.intersects(region, shapely.box(x0, y1 - b[:, 3], x0 + b[:, 2], y1))
        return [w for w, k in zip(windows, hit) if k]


# ------------------------------------------------------------------- pipeline
class FastSink:
    """``sink(w, blocks)`` returns at once; the window then passes through
    pick -> GPU -> collect -> write, each on its own threads. At most ``depth``
    windows are inside, which bounds memory and pushes back on the fetching.

    ``on_done(w, gpu_seconds)`` after a window is written (or had no valid pixel),
    ``on_error(w, exc, stage)`` if any stage raised. ``skip(w)``: drop it quietly."""

    def __init__(self, fast, writer_of, region_of, probs, on_done, on_error, skip, depth=10, writers=5):
        self.gpu = Gpu(fast, probs)
        self.fast, self.writer_of, self.region_of = fast, writer_of, region_of
        self.on_done, self.on_error, self.skip = on_done, on_error, skip
        self.depth, self.slots, self.flight = depth, threading.BoundedSemaphore(depth), threading.BoundedSemaphore(4)
        self.pools = [ThreadPoolExecutor(n, thread_name_prefix=f"ie-{name}") for n, name in
                      ((4, "pick"), (1, "gpu"), (4, "collect"), (writers, "write"))]
        self.checked = 0                         # pixels the fast forward was proved on

    def __call__(self, w, got):
        self.slots.acquire()
        self._go(0, "fetch", self._pick_pixels, w, got)

    def _go(self, pool, stage, fn, w, *a):
        def job():
            try:
                if self.skip(w):
                    self.slots.release()
                    return
                fn(w, *a)
            except BaseException as exc:                            # noqa: BLE001
                self._report(w, exc, stage)
                self.slots.release()
        self.pools[pool].submit(job)

    def _end(self, w, seconds=0.0):
        """The window's one release; never raises, so ``_go`` does not release again."""
        try:
            self.on_done(w, seconds)
        except BaseException as exc:                                # noqa: BLE001
            self._report(w, exc, "write")
        finally:
            self.slots.release()

    def _report(self, w, exc, stage):
        try:
            self.on_error(w, exc, stage)
        except BaseException:                                       # noqa: BLE001
            log.exception("reporting a failed window")

    def _pick_pixels(self, w, got):
        region, transform = self.region_of(w)
        px = pixels(w, got, region, transform)
        if px is None:
            return self._end(w)
        flat, E = px
        self._go(1, "gpu", self._dispatch, w, flat, *(self.gpu._pin(E[y]) for y in YEARS))

    def _dispatch(self, w, flat, a, b):
        if self.checked < 4096 and (not self.checked or len(flat) >= 4096):
            # prove the fast forward against the fp32 ensemble on real pixels: the first
            # window, and the first large one. A SystemExit from here stops the run.
            from .fastnature4 import with_backoff
            with self.gpu.lock:                  # the fp32 fallback uses the same ensemble
                d = with_backoff(self.fast, lambda *q: self.fast.check(
                    *(t[:, :16384].to(self.fast.dev) for t in q)), a, b)
            self.checked = min(len(flat), 16384)
            log.info("fast forward within %.5f of the fp32 ensemble (%d px)", d, self.checked)
        self.flight.acquire()
        t = time.perf_counter()
        try:
            res = self.gpu.dispatch(a, b)
        except BaseException:
            self.flight.release()
            raise
        self._go_collect(w, flat, res, a, b, time.perf_counter() - t)

    def _go_collect(self, w, flat, res, a, b, seconds):
        def job():
            try:
                try:
                    out = self.gpu.collect(res, a, b)
                finally:
                    self.flight.release()
                if self.skip(w):
                    self.slots.release()
                    return
            except BaseException as exc:                            # noqa: BLE001
                self._report(w, exc, "gpu")
                self.slots.release()
                return
            self._go(3, "write", self._write, w, flat, out, seconds)
        self.pools[2].submit(job)

    def _write(self, w, flat, out, seconds):
        self.writer_of(w).write(w, flat, out)
        self._end(w, seconds)

    def drain(self):
        """Wait until no window is inside (call it when nothing more is fed in)."""
        for _ in range(self.depth):
            self.slots.acquire()
        for _ in range(self.depth):
            self.slots.release()

    def shutdown(self):
        for p in self.pools:
            p.shutdown()


assert WIN == 2 * TILE
