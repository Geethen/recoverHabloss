"""Infer a region straight into its final mosaic: no tile files, no join.

``--tiles ... --mosaic`` infers whole source tiles on their own UTM grids, writes
them, then joins and clips. This walks the OUTPUT grid instead. For each
``WIN`` px window inside the boundary it finds the source pixel nearest to every
output pixel centre (``blockmosaic``'s geometry), reads the AlphaEarth blocks
that hold them, runs the network once on those pixels and writes every layer in
place. The network reads one pixel at a time, so sampling before it gives the
same map as sampling after it; what goes away is the work outside the boundary,
double inference where UTM zones overlap, and every intermediate raster.

* **Zones.** The zone owning the output CRS is read first; another zone fills
  only pixels it leaves at nodata, and is fetched only if there are any. A pixel
  counts as present in a zone only with BOTH years there.
* **Blocks.** Each 1024^2 x 64 source block is fetched once: the plan counts the
  windows that may touch it and it is dropped after the last.
* **Strips.** Every window is compressed once, straight into the final COG's tiles
  and overviews (``cogpack``). Strips of ``STRIP`` rows are closed and journalled;
  a killed run continues after its last finished strip. At the end each product is
  put together by copying those tiles -- nothing is decoded or compressed again --
  and only then are its strips deleted.

    NATURE4_DEF=crib python -m inferenceengine.country --region norway.gpkg \\
        --crs EPSG:32633 --ensemble-dir ENS --conformal CP.pkl --probs \\
        --name norway_X --output-dir OUT

nature4 ensembles only, half precision, no ``--sharpen`` (use ``--tiles --mosaic``).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import shutil
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba
import numpy as np

from .blockmosaic import NODE, _index, grid_of
from .cogpack import WIN, Pack, assemble
from .engine import RowGroups
from .grid import SourceTile

log = logging.getLogger("inferenceengine.country")

STRIP = 8192                 # rows per strip
NOD = -128                   # AlphaEarth's int8 nodata
YEARS = (2018, 2024)


# ------------------------------------------------------------------- geometry
@numba.njit(nogil=True, cache=True)
def _pick(blk, r, c, at, dst):
    """dst[:, at[i]] = blk[:, r[i], c[i]] where dst is still nodata."""
    for b in range(dst.shape[0]):
        s, d = blk[b], dst[b]
        for i in range(at.shape[0]):
            if d[at[i]] == NOD:
                d[at[i]] = s[r[i], c[i]]


@numba.njit(nogil=True, cache=True)
def _valid(a, b, rem, ok):
    """ok[k]: pixel rem[k] has every band in both years; else blank it again."""
    ok[:] = True
    for x in (a, b):
        for j in range(x.shape[0]):
            for k in range(rem.shape[0]):
                if x[j, rem[k]] == NOD:
                    ok[k] = False
    if ok.all():
        return
    for x in (a, b):
        for j in range(x.shape[0]):
            for k in range(rem.shape[0]):
                if not ok[k]:
                    x[j, rem[k]] = NOD


class Zone:
    """One UTM zone's source tiles, addressed by global 10 m cell numbers:
    ``gx = floor(X / 10)``, ``gy = floor(Y / 10)``."""

    def __init__(self, epsg: int, tiles: dict[int, list[SourceTile]], out_epsg: int):
        self.epsg, self.tiles, self.out_epsg = epsg, tiles, out_epsg
        self.same = epsg == out_epsg
        self.ext = {}
        for ts in tiles.values():
            for t in ts:
                if abs(t.a) != 10 or abs(t.e) != 10 or t.a < 0 or t.c % 10 or t.f % 10:
                    raise SystemExit(f"{t.path}: not on the 10 m grid")
                x0 = round(t.c / 10)
                y0 = round(t.f / 10) - (0 if t.e > 0 else t.height)
                self.ext[t.path] = (x0, y0, x0 + t.width, y0 + t.height)
        e = np.array(list(self.ext.values()))
        self.box = (e[:, 0].min(), e[:, 1].min(), e[:, 2].max(), e[:, 3].max())

    def nodes(self, T, r0, c0, h, w, tf):
        """Lattice of fractional cell numbers (gy, gx) for a window, plus bbox."""
        gy = np.arange(0, (h - 1) // NODE + 2) * NODE
        gx = np.arange(0, (w - 1) // NODE + 2) * NODE
        X, Y = np.meshgrid(T.c + (c0 + gx + 0.5) * 10.0, T.f - (r0 + gy + 0.5) * 10.0)
        if not self.same:
            X, Y = tf.transform(X, Y)
        return Y / 10.0, X / 10.0

    def blocks(self, year, box):
        """[(tile, bx, by)] of ``year`` touching cell box (x0, y0, x1, y1)."""
        out = []
        for t in self.tiles[year]:
            a, b, c, d = self.ext[t.path]
            x0, y0, x1, y1 = max(box[0], a), max(box[1], b), min(box[2], c), min(box[3], d)
            if x0 >= x1 or y0 >= y1:
                continue
            ra, rb = (y0 - b, y1 - 1 - b) if t.e > 0 else (d - y1, d - 1 - y0)
            for by in range(int(ra) // t.block, int(rb) // t.block + 1):
                for bx in range(int(x0 - a) // t.block, int(x1 - 1 - a) // t.block + 1):
                    out.append((t, bx, by))
        return out

    def rowcol(self, t, gy, gx):
        a, b, c, d = self.ext[t.path]
        return (gy - b if t.e > 0 else d - 1 - gy), gx - a


def _sure(planned) -> set:
    """Blocks of some window's FIRST zone: read unless the window turns out empty.
    Those that only back up another zone may never be, so no row fetch carries them."""
    return {(t.path, bx, by) for _, _, cand in planned for b in cand[0][1].values() for t, bx, by in b}


class Blocks(RowGroups):
    """Decoded source blocks, each read once and dropped after its last window.
    ``grouped``: blocks whose sparse rows are fetched as merged ranges."""

    def __init__(self, reader, uses: Counter, grouped=()):
        super().__init__(reader, grouped)
        self.uses, self.live = uses, {}
        self.fetched = self.peak = 0

    async def get(self, t, bx, by):
        k = (t.path, bx, by)
        task = self.live.get(k)
        if task is None or (task.done() and not task.cancelled() and task.exception()):
            self.fetched += 1
            task = self.live[k] = asyncio.ensure_future(self._read_planned(t, bx, by))
            task.add_done_callback(lambda f: f.cancelled() or f.exception())
            self.peak = max(self.peak, len(self.live))
        return await asyncio.shield(task)

    def release(self, keys):
        for k in keys:
            self.uses[k] -= 1
            if self.uses[k] <= 0:
                self.live.pop(k, None)
                self._settle(*k)            # planned but never read: free its row


# --------------------------------------------------------------------- output
class Strip:
    """The layers of rows [r0, r0 + STRIP): one ``cogpack.Pack`` each."""

    def __init__(self, i, specs, W, folder: Path, n_windows, tmp: Path | None = None):
        self.i, self.specs, self.W, self.r0 = i, specs, W, i * STRIP
        self.folder, self.tmp, self.left = folder, tmp or folder, n_windows
        self.packs, self.lock, self.tail = {}, threading.Lock(), threading.Lock()
        self.counts = {s["name"]: np.zeros(256, np.int64) for s in specs if s.get("classes")}

    def _pack(self, s):
        with self.lock:
            if s["name"] not in self.packs:
                self.packs[s["name"]] = Pack(self.tmp / f"{self.i:04d}_{s['name']}.pack", STRIP, self.W, s["dtype"],
                                             s["nodata"], s["predictor"], bool(s.get("stack")))
            return self.packs[s["name"]]

    def write(self, win, flat, values):
        """``values[name]`` at flat positions ``flat`` of window (r, c, h, w)."""
        r, c, h, w = win
        for s in self.specs:
            n, v = s["name"], values[s["name"]]
            a = np.full(h * w, s["nodata"], s["dtype"])
            a[flat] = v
            self._pack(s).add(r - self.r0, c, a.reshape(h, w))
            if n in self.counts:
                cnt = np.bincount(v, minlength=256)
                with self.lock:
                    self.counts[n] += cnt

    def close(self, pool):
        """Finish every pack, then the journal entry makes the strip final."""
        from .tiles import write_json_atomic

        def one(item):
            n, p = item
            index, arr = p.close()
            with open(self.tmp / f"{self.i:04d}_{n}.npz", "wb") as f:
                np.savez(f, arr=arr, **{f"i{k}": x for k, x in enumerate(index)})
                f.flush()
                os.fsync(f.fileno())
            size = {e: (self.tmp / f"{self.i:04d}_{n}.{e}").stat().st_size for e in ("pack", "npz")}
            if self.tmp != self.folder:                   # strips kept on the output drive
                for ext in ("pack", "npz"):
                    f = self.tmp / f"{self.i:04d}_{n}.{ext}"
                    part = self.folder / f".{f.name}.{uuid.uuid4().hex[:8]}.part"
                    shutil.copyfile(f, part)
                    os.replace(part, self.folder / f.name)
                    f.unlink()
            return n, size
        sizes = dict(pool.map(one, self.packs.items()))
        write_json_atomic(self.folder / f"{self.i:04d}.json",
                          {"layers": sorted(self.packs), "sizes": sizes, "counts": {k: v.tolist() for k, v in self.counts.items()}})
        self.packs = {}

    def abort(self):
        for p in self.packs.values():
            p.abort()


def layer_specs(fast, ens, probs: bool) -> list[dict]:
    """Every product: name in the mosaic, key in ``fast``'s output, file profile."""
    from infer_nature4 import COLORS

    from .mosaic import CP_MASK_NODATA, NODATA, _slug
    from .nature4 import cp_size_colors
    from .writer import _I
    from .writer import CLASS_COLORS as C9

    def cmap(names, colors):
        m = {i: (*colors.get(c, (120, 120, 120)), 255) for i, c in enumerate(names)}
        m[NODATA] = (0, 0, 0, 0)
        return m
    base = dict(dtype="uint8", nodata=NODATA, predictor=1)
    nine, four = list(ens.fine_classes), list(ens.merged_classes)
    out = []

    def classes(name, key, names, colors):
        out.append({**base, "name": name, "key": key, "row": None, "classes": names,
                    "colors": colors, "colormap": cmap(names, colors)})
    classes("4class", "merged2", four, COLORS)
    classes("9class", "coarse3", nine, C9)
    classes("change_gate", "change", ["stable", "change"], _I.CHANGE_COLORS)
    for e in ens.cp or []:
        K = len(e["classes"])
        classes(f"{e['tag']}_size", f"{e['tag']}_size", [str(i) for i in range(K + 1)], cp_size_colors(K))
        out.append(dict(name=f"{e['tag']}_mask", key=f"{e['tag']}_mask", row=None, dtype="uint16",
                        nodata=CP_MASK_NODATA, predictor=2,
                        tags={**{f"bit{i}": c for i, c in enumerate(e["classes"])}, "cp_level": e["level"],
                              "cp_method": e["method"], "cp_alpha": str(e["alpha"])}))
    if probs:
        for stack, key, names in (("9class_prob", "coarse3_prob", nine), ("4class_prob", "merged2_prob", four)):
            for i, c in enumerate(names):
                out.append({**base, "predictor": 2, "name": f"{stack}_{_slug(c)}", "key": key, "row": i,
                            "stack": stack, "description": c, "scale": 0.01, "tags": {"units": "percent"}})
    return out


def drop_damaged(folder: Path, dest: Path, name) -> list[int]:
    """Un-journal every strip with a missing or short file, so it is inferred again
    now instead of failing the assembly at the end. Returns their numbers.

    A product already assembled needs no strip files (``finish`` deletes them).
    Journals from before sizes were recorded are checked for presence only."""
    built = {p.stem[5:] for p in folder.glob("done_*.json") if (dest / f"{name}_{p.stem[5:]}.tif").exists()}
    bad = []
    for j in sorted(folder.glob("[0-9]*.json")):
        try:
            d = json.loads(j.read_text())
            want = {(n, e): d.get("sizes", {}).get(n, {}).get(e)
                    for n in d["layers"] if n not in built for e in ("pack", "npz")}
        except (ValueError, KeyError):
            why = "unreadable journal"
        else:
            why = None
            for (n, e), size in want.items():
                try:
                    got = (folder / f"{j.stem}_{n}.{e}").stat().st_size
                except FileNotFoundError:
                    why = f"{n}.{e} is missing"
                    break
                if got != size if size is not None else e == "npz" and not got:
                    why = f"{n}.{e} has {got} bytes, expected {size or 'more'}"
                    break
        if why:
            log.warning("strip %d is damaged (%s): it will be inferred again", int(j.stem), why)
            j.unlink()
            bad.append(int(j.stem))
    return bad


def finish(specs, folder: Path, dest: Path, name, T, epsg, H, W, jobs=4, tmp: Path | None = None) -> list[dict]:
    """Strips -> one COG per product in ``dest`` (+ .qml, probability stacks)."""
    from .mosaic import _stack_vrt
    from .tiles import write_json_atomic
    from .writer import _write_qml
    done = {int(p.stem): json.loads(p.read_text()) for p in folder.glob("[0-9]*.json")}
    dest.mkdir(parents=True, exist_ok=True)

    def files(s):
        return [f for e in ("pack", "npz") for f in folder.glob(f"[0-9]*_{s['name']}.{e}")]

    def cog(s):
        t = time.perf_counter()
        dst, ready = dest / f"{name}_{s['name']}.tif", folder / f"done_{s['name']}.json"
        if ready.exists() and dst.exists():               # an earlier, interrupted finish
            rec = json.loads(ready.read_text())
        else:
            strips = {}
            for i, d in done.items():
                if s["name"] in d["layers"]:
                    with np.load(folder / f"{i:04d}_{s['name']}.npz") as z:
                        strips[i] = (folder / f"{i:04d}_{s['name']}.pack",
                                     [z[f"i{k}"] for k in range(len(z.files) - 1)], z["arr"])
            part = dest / f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part"
            try:
                size = assemble(part, strips, STRIP, H, W, dtype=s["dtype"], nodata=s["nodata"],
                                predictor=s["predictor"], mean=bool(s.get("stack")), epsg=epsg, T=T, tmp=tmp or folder,
                                colormap=s.get("colormap"), tags=s.get("tags"), description=s.get("description"),
                                scale=s.get("scale"))
                dst.unlink(missing_ok=True)
                os.replace(part, dst)
            finally:
                part.unlink(missing_ok=True)
            if s.get("classes"):
                _write_qml(dst.with_suffix(".qml"), {c: i for i, c in enumerate(s["classes"])}, s["colors"])
            rec = {"file": dst.name, "bytes": size, "seconds": round(time.perf_counter() - t, 1)}
            if s.get("classes"):
                tot = np.sum([d["counts"][s["name"]] for d in done.values()], 0)
                rec["pixels"] = {c: int(tot[i]) for i, c in enumerate(s["classes"])}
            write_json_atomic(ready, rec)
            log.info("  %s (%.0f MB, %.0f s)", dst.name, size / 2**20, rec["seconds"])
        for f in files(s):
            f.unlink(missing_ok=True)
        return rec
    with ThreadPoolExecutor(jobs, thread_name_prefix="ie-cog") as ex:
        recs = list(ex.map(cog, specs))
    for st in dict.fromkeys(s["stack"] for s in specs if s.get("stack")):
        _stack_vrt([(dest / f"{name}_{s['name']}.tif", s["description"]) for s in specs if s.get("stack") == st],
                   dest / f"{name}_{st}.vrt")
    return recs


# ------------------------------------------------------------------------ run
def plan(region, zones: list[Zone], T, H, W):
    """[(window, inside?, [(zone index, planned block keys)])] in run order
    (strip by strip, column-major inside one, so few blocks are live at once)."""
    import shapely
    from pyproj import Transformer
    wins = [(r, c, min(WIN, H - r), min(WIN, W - c)) for s in range(0, H, STRIP) for c in range(0, W, WIN)
            for r in range(s, min(s + STRIP, H), WIN)]
    a = np.array(wins)
    x0, y1 = T.c + a[:, 1] * 10.0, T.f - a[:, 0] * 10.0
    boxes = shapely.box(x0, y1 - a[:, 2] * 10.0, x0 + a[:, 3] * 10.0, y1)
    shapely.prepare(region)
    hit, full = shapely.intersects(region, boxes), shapely.contains(region, boxes)
    tfs = [None if z.same else Transformer.from_crs(z.out_epsg, z.epsg, always_xy=True) for z in zones]
    out, uses = [], Counter()
    for i in np.flatnonzero(hit):
        r, c, h, w = wins[i]
        cand = []
        for k, z in enumerate(zones):
            ny, nx = z.nodes(T, r, c, h, w, tfs[k])
            if not (np.isfinite(nx).all() and np.isfinite(ny).all()):
                continue
            box = (int(np.floor(nx.min())) - 1, int(np.floor(ny.min())) - 1,
                   int(np.floor(nx.max())) + 2, int(np.floor(ny.max())) + 2)
            if box[0] >= z.box[2] or box[2] <= z.box[0] or box[1] >= z.box[3] or box[3] <= z.box[1]:
                continue
            bl = {y: z.blocks(y, box) for y in YEARS}
            if all(bl.values()):
                cand.append((k, bl))
                uses.update({(t.path, bx, by) for b in bl.values() for t, bx, by in b})
        if cand:
            out.append((wins[i], bool(full[i]), cand))
    return out, uses


class Prep:
    """Window -> (flat output positions, int8 (64, n) for each year)."""

    def __init__(self, region, zones, T, blocks: Blocks, pool):
        self.region, self.zones, self.T, self.blocks, self.pool = region, zones, T, blocks, pool
        import shapely
        self.parts = shapely.get_parts(region)
        self.tree = shapely.STRtree(self.parts)
        self.local = threading.local()

    def _tf(self, z):
        from pyproj import Transformer
        if z.same:
            return None
        d = self.local.__dict__.setdefault("tf", {})
        if z.epsg not in d:
            d[z.epsg] = Transformer.from_crs(z.out_epsg, z.epsg, always_xy=True)
        return d[z.epsg]

    def mask(self, win, full):
        import shapely
        from affine import Affine
        from rasterio.features import rasterize
        r, c, h, w = win
        if full:
            return np.arange(h * w, dtype=np.int32)
        BT = self.T * Affine.translation(c, r)
        b = BT.c - 20, BT.f - (h + 2) * 10, BT.c + (w + 2) * 10, BT.f + 20
        polys = [g for p in self.parts[self.tree.query(shapely.box(*b))]
                 for g in shapely.get_parts(shapely.intersection(p, shapely.box(*b)))
                 if g.geom_type.endswith("Polygon")]
        if not polys:
            return np.empty(0, np.int32)
        m = rasterize(polys, out_shape=(h, w), transform=BT, fill=0, default_value=1, dtype="uint8")
        return np.flatnonzero(m).astype(np.int32)

    def cells(self, z, win, flat, rem, planned):
        """Global cells of the remaining pixels and, per planned block, which of
        them it holds: [(year, tile, bx, by, row, col, position)]."""
        r, c, h, w = win
        ny, nx = z.nodes(self.T, r, c, h, w, self._tf(z))
        gy, gx = np.empty((h, w), np.int32), np.empty((h, w), np.int32)
        _index(ny, nx, NODE, h, w, gy, gx)
        f = flat[rem]
        gy, gx = gy.reshape(-1)[f], gx.reshape(-1)[f]
        jobs = []
        for y, bl in planned.items():
            for t in {t.path: t for t, _, _ in bl}.values():
                rr, cc = z.rowcol(t, gy, gx)
                inside = (rr >= 0) & (rr < t.height) & (cc >= 0) & (cc < t.width)
                key = np.where(inside, (rr // t.block) * 1000 + cc // t.block, -1)
                for tt, bx, by in bl:
                    if tt.path != t.path:
                        continue
                    s = np.flatnonzero(key == by * 1000 + bx)
                    if len(s):
                        jobs.append((y, t, bx, by, (rr[s] - by * t.block).astype(np.int32),
                                     (cc[s] - bx * t.block).astype(np.int32), rem[s]))
        return jobs

    async def __call__(self, win, full, cand):
        loop = asyncio.get_running_loop()
        run = lambda f, *a: loop.run_in_executor(self.pool, f, *a)     # noqa: E731
        flat = await run(self.mask, win, full)
        if not len(flat):
            return None
        E = {y: np.full((64, len(flat)), NOD, np.int8) for y in YEARS}
        rem = np.arange(len(flat), dtype=np.int32)
        for k, planned in cand:
            jobs = await run(self.cells, self.zones[k], win, flat, rem, planned)
            if {j[0] for j in jobs} != set(YEARS):
                continue
            data = await asyncio.gather(*(self.blocks.get(t, bx, by) for _, t, bx, by, *_ in jobs))

            def fill(jobs, data, rem):
                for (y, _, _, _, r, c, at), blk in zip(jobs, data):
                    _pick(blk, r, c, at, E[y])
                ok = np.empty(len(rem), np.bool_)
                _valid(E[YEARS[0]], E[YEARS[1]], rem, ok)
                return rem[~ok]
            rem = await run(fill, jobs, data, rem)
            if not len(rem):
                break
        if len(rem) == len(flat):
            return None
        if len(rem):
            keep = np.ones(len(flat), bool)
            keep[rem] = False

            def compact():
                return flat[keep], E[YEARS[0]][:, keep], E[YEARS[1]][:, keep]
            return await run(compact)
        return flat, E[YEARS[0]], E[YEARS[1]]


class Gpu:
    """Dispatch on one thread; results come back through pinned memory and an
    event, so the dispatcher never waits for the device."""

    def __init__(self, fast, probs):
        self.fast, self.probs, self.lock = fast, probs, threading.Lock()
        self.busy = 0.0

    @staticmethod
    def _pin(a):
        import torch
        t = torch.empty(a.shape, dtype=torch.int8, pin_memory=True)
        t.numpy()[...] = a
        return t

    def dispatch(self, a, b):
        from .fastnature4 import with_backoff
        t0 = time.perf_counter()
        with self.lock:
            res = with_backoff(self.fast, self._dispatch, a, b)
        self.busy += time.perf_counter() - t0
        return res

    def _dispatch(self, a, b):
        import torch
        dev = self.fast.dev
        q18, q24 = a.to(dev, non_blocking=True), b.to(dev, non_blocking=True)
        out, ok = self.fast.dispatch(q18, q24, self.probs)
        host = {k: torch.empty(v.shape, dtype=v.dtype, pin_memory=True) for k, v in out.items()}
        for k, v in out.items():
            host[k].copy_(v, non_blocking=True)
        okh = torch.empty((), dtype=torch.bool, pin_memory=True)
        okh.copy_(ok, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        return host, okh, ev

    def collect(self, res, a, b):
        from .fastnature4 import with_backoff
        host, ok, ev = res
        ev.synchronize()
        if not bool(ok):
            with self.lock:
                host = with_backoff(self.fast, self._slow, a, b)
        return {k: v.numpy() for k, v in host.items()}

    def _slow(self, a, b):
        dev = self.fast.dev
        return {k: v.cpu() for k, v in self.fast.slow(a.to(dev), b.to(dev), self.probs).items()}


async def infer(planned, uses, specs, reader, fast, region, zones, T, epsg, H, W, folder: Path, probs,
                prefetch=24, writers=5, retries=3, tmp=None):
    """Fetch, infer and write every window of every unfinished strip."""
    from .readers import SourceChangedError
    done = {int(p.stem) for p in folder.glob("[0-9]*.json")}
    n_of = Counter(w[0] // STRIP for w, _, _ in planned)
    todo = [p for p in planned if p[0][0] // STRIP not in done]
    if len(todo) < len(planned):                # recount: finished windows release nothing
        uses = Counter()
        for _, _, cand in todo:
            for _, bl in cand:
                uses.update({(t.path, bx, by) for b in bl.values() for t, bx, by in b})
        log.info("resuming: %d of %d strips are finished", len(done & set(n_of)), len(n_of))
    strips = {i: Strip(i, specs, W, folder, n, tmp) for i, n in n_of.items() if i not in done}
    blocks = Blocks(reader, uses, _sure(todo))
    cpu = ThreadPoolExecutor(6, thread_name_prefix="ie-prep")
    disp = ThreadPoolExecutor(1, thread_name_prefix="ie-gpu")
    coll = ThreadPoolExecutor(4, thread_name_prefix="ie-collect")
    packers = ThreadPoolExecutor(3, thread_name_prefix="ie-pack")
    wr = ThreadPoolExecutor(writers, thread_name_prefix="ie-write")
    prep, gpu = Prep(region, zones, T, blocks, cpu), Gpu(fast, probs)
    loop = asyncio.get_running_loop()
    ahead, inflight = asyncio.Semaphore(prefetch), asyncio.Semaphore(4)
    writing = asyncio.Semaphore(writers + 3)
    t0, stat = time.perf_counter(), Counter()

    def store(win, flat, values):
        strips[win[0] // STRIP].write(win, flat, {
            s["name"]: values[s["key"]] if s["row"] is None else values[s["key"]][s["row"]] for s in specs})

    def finish_window(win):
        st = strips[win[0] // STRIP]
        with st.tail:
            st.left -= 1
            last = st.left == 0
        if last:
            st.close(packers)
            el = time.perf_counter() - t0
            log.info("strip %d closed | %.0f of %.0f windows | %.2f Gpx | %.2f Mpx/s | %.0f MB/s | %d blocks live",
                     st.i, stat["win"] + 1, len(todo), stat["px"] / 1e9, stat["px"] / el / 1e6,
                     getattr(reader, "bytes", 0) / el / 1e6, len(blocks.live))

    async def one(win, full, cand):
        try:
            for k in range(retries + 1):
                try:
                    got = await prep(win, full, cand)
                    break
                except (asyncio.CancelledError, SourceChangedError):
                    raise
                except Exception as exc:                            # noqa: BLE001
                    if k == retries:
                        raise
                    log.warning("window %s: %r; retry %d", win[:2], exc, k + 1)
                    await asyncio.sleep(5 * 4 ** k)
            for _, bl in cand:
                blocks.release({(t.path, bx, by) for b in bl.values() for t, bx, by in b})
            if got is not None:
                flat, a, b = got
                del got
                a, b = await asyncio.gather(loop.run_in_executor(cpu, gpu._pin, a),
                                            loop.run_in_executor(cpu, gpu._pin, b))
                async with writing:
                    async with inflight:
                        res = await loop.run_in_executor(disp, gpu.dispatch, a, b)
                        values = await loop.run_in_executor(coll, gpu.collect, res, a, b)
                    del a, b, res
                    await loop.run_in_executor(wr, store, win, flat, values)
                    del values
                stat["px"] += len(flat)
            await loop.run_in_executor(wr, finish_window, win)
            stat["win"] += 1
        finally:
            ahead.release()

    tasks: set = set()
    try:
        for p in todo:
            await ahead.acquire()
            for t in [t for t in tasks if t.done()]:
                tasks.discard(t)
                t.result()                                          # the first failure ends the run
            tasks.add(asyncio.create_task(one(*p)))
        await asyncio.gather(*tasks)
    except BaseException:
        for t in tasks:
            t.cancel()
        for f in blocks.live.values():
            f.cancel()
        await asyncio.gather(*tasks, *blocks.live.values(), return_exceptions=True)
        raise
    finally:
        for ex in (disp, coll, wr, packers, cpu):
            await asyncio.to_thread(ex.shutdown)
        for st in strips.values():
            st.abort()
    el = time.perf_counter() - t0
    return {"seconds": round(el, 1), "windows": len(todo), "pixels": stat["px"],
            "mpx_s": round(stat["px"] / el / 1e6, 2), "blocks_fetched": blocks.fetched, "blocks_peak": blocks.peak,
            "network_gb": round(getattr(reader, "bytes", 0) / 1e9, 1),
            "requests": getattr(reader, "requests", 0), "coalesced_rows": getattr(reader, "coalesced_rows", 0),
            "row_failures": blocks.row_failures, "dispatch_s": round(gpu.busy, 1),
            "fp32_fallbacks": fast.fallbacks, "oom_backoffs": fast.oom_backoffs,
            "compile": getattr(fast, "compiled", None) is not None}


def align_grid(T, H, W, zone: Zone, block=WIN, tile=STRIP):
    """Grow the grid outward onto the source lattice: windows become whole source
    blocks and strips whole tile rows, so no block is needed by two of either."""
    x0, y0 = next(iter(zone.ext.values()))[:2]
    left, top = round(T.c / 10), round(T.f / 10)
    west = x0 + (left - x0) // block * block
    north = y0 + -(-(top - y0) // tile) * tile
    east = x0 + -(-(left + W - x0) // block) * block
    south = y0 + (top - H - y0) // block * block
    return type(T)(10.0, 0, west * 10.0, 0, -10.0, north * 10.0), north - south, east - west


async def source_tiles(region_file, layer, reader, index_path, bbox=None, keys=None):
    """``{epsg: {year: [SourceTile]}}`` for the tiles touching the region, or for
    the 2018 ``keys`` given."""
    from .pairing import TilePairs
    from .tiles import read_region, region_tiles
    pairs = TilePairs(index_path)
    if keys is None:
        keys = region_tiles(index_path, bbox if bbox is not None else read_region(region_file, layer))
    out: dict = {}

    async def one(k):
        a = await reader.describe(k, YEARS[0])
        bs = [t for t in await asyncio.gather(*(reader.describe(p, YEARS[1]) for p in pairs.partners(k)))
              if t.epsg == a.epsg]
        same = [t for t in bs if (t.c, t.f, t.width, t.height, t.e) == (a.c, a.f, a.width, a.height, a.e)]
        return a, same or bs
    for a, bs in await asyncio.gather(*(one(k) for k in keys)):
        if not bs:
            log.warning("%s has no %d partner: left at nodata", a.path, YEARS[1])
            continue
        z = out.setdefault(a.epsg, {y: {} for y in YEARS})
        z[YEARS[0]][a.path] = a
        z[YEARS[1]].update({b.path: b for b in bs})
    return {e: {y: list(d.values()) for y, d in z.items()} for e, z in out.items()}


async def run(args) -> dict:
    import torch

    from .__main__ import make_reader
    from .lookup import TileLookup
    from .mosaic import _check_crs, _region
    from .nature4 import load_nature4
    from .tiles import write_json_atomic

    t0 = time.perf_counter()

    def load():
        ens = load_nature4(args.ensemble_dir, 262_144, fp16=True, sharpen=0)
        if args.conformal:
            ens.set_conformal(args.conformal)
        from .fastnature4 import FastNature4
        if args.compile:
            return ens, FastNature4(ens, sub_batch=args.sub_batch, compile=True)
        return ens, FastNature4(ens, sub_batch=args.sub_batch)
    loading = asyncio.ensure_future(asyncio.to_thread(load))
    reader = make_reader("ranges", args.concurrency, args.layout_cache, None,
                         coalesce=not args.no_coalesce)
    index = args.index or await TileLookup(None)._index_file()
    src = await source_tiles(args.region, args.region_layer, reader, index,
                             keys=args.tiles.read_text().split() if args.tiles else None)
    if not src:
        raise SystemExit(f"no source tiles with both years for {args.region}")
    n = {e: len(z[YEARS[0]]) for e, z in src.items()}
    epsg = int(args.crs.upper().replace("EPSG:", "")) if args.crs else max(n, key=n.get)
    _check_crs(epsg)
    region = _region(Path(args.region), args.region_layer, epsg, args.simplify)
    T, H, W = grid_of(region.bounds)
    # priority: the zone that owns the CRS, then mosaic.py's order
    zones = [Zone(e, src[e], epsg) for e in sorted(src, key=lambda e: (e != epsg, -e))]
    if args.align:
        if len(zones) > 1 or not zones[0].same:
            raise SystemExit("--align: the source tiles must all be in the output's UTM zone")
        T, H, W = align_grid(T, H, W, zones[0])
    planned, uses = await asyncio.to_thread(plan, region, zones, T, H, W)
    log.info("%d tiles in %s -> EPSG:%d %d x %d; %d windows, up to %d source blocks (%.0f s)",
             sum(n.values()), n, epsg, W, H, len(planned), len(uses), time.perf_counter() - t0)
    ens, fast = await loading
    cfg = {"model": ens.manifest["sha256"], "recipe": ens.recipe, "probs": bool(args.probs), "epsg": epsg,
           "grid": [T.c, T.f, H, W], "region": hashlib.sha256(region.wkb).hexdigest(),
           "sources": sorted((t.path, reader._etag.get(t.path)) for s in src.values() for y in YEARS for t in s[y])}
    if getattr(fast, "compiled", None) is not None:
        cfg["compile"] = True        # not bit-identical: never resume the other path's strips
    run_id = f"{args.name}.{hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]}"
    tmp = args.work_dir / run_id
    tmp.mkdir(parents=True, exist_ok=True)
    # strips stay local if they fit, else move to the output drive as each one closes
    need = (3.2 if args.probs else 0.5) * region.area / 100 / 1e9       # GB per Gpx, measured on Norway
    free = shutil.disk_usage(tmp).free / 1e9
    remote = args.output_dir / f".strips_{run_id}"
    folder = remote if remote.exists() or (free < 1.5 * need + 5 and not any(tmp.glob("[0-9]*.json"))) else tmp
    folder.mkdir(parents=True, exist_ok=True)
    log.info("about %.0f GB of strips, %.0f GB free here: keeping them in %s", need, free, folder)
    if folder == tmp and free < 0.2 * need + 2 or free < 3:
        raise SystemExit(f"only {free:.0f} GB free in {tmp}: free some, or point --work-dir elsewhere")
    specs = layer_specs(fast, ens, args.probs)
    # prove the fast forward against the ensemble on this region's own pixels
    pool = ThreadPoolExecutor(2)
    prep = Prep(region, zones, T, Blocks(reader, Counter()), pool)
    for win, full, cand in planned[len(planned) // 2:]:
        got = await prep(win, full, cand)
        if got is not None and len(got[0]) >= 4096:
            d = fast.check(*(torch.from_numpy(x[:, :16384].copy()).to(fast.dev) for x in got[1:]))
            log.info("fast forward within %.5f of the fp32 ensemble", d)
            break
    pool.shutdown()
    del prep
    drop_damaged(folder, args.output_dir, args.name)
    stats = await infer(planned, uses, specs, reader, fast, region, zones, T, epsg, H, W, folder, args.probs,
                        prefetch=args.prefetch, writers=args.writers, tmp=tmp)
    t1 = time.perf_counter()
    log.info("inference done: %s", stats)
    recs = await asyncio.to_thread(finish, specs, folder, args.output_dir, args.name, T, epsg, H, W, args.jobs, tmp)
    from .provenance import worker_provenance
    rec = {"name": args.name, "config": cfg, "infer": stats, "finish_seconds": round(time.perf_counter() - t1, 1),
           "seconds": round(time.perf_counter() - t0, 1), "products": recs,
           "provenance": worker_provenance(ens, index, None, cfg)}
    write_json_atomic(args.output_dir / f"{args.name}_run.json", rec)
    for d in {folder, tmp}:
        shutil.rmtree(d, ignore_errors=True)
    log.info("finished in %.0f s (inference %.0f, files %.0f) -> %s", rec["seconds"], stats["seconds"],
             rec["finish_seconds"], args.output_dir)
    return rec


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--region", required=True, help="boundary file (.gpkg/.geojson/.shp/.fgb/.parquet)")
    p.add_argument("--region-layer", default=None)
    p.add_argument("--tiles", type=Path, default=None,
                   help="file of 2018 tile keys to read, instead of every tile touching the region")
    p.add_argument("--simplify", type=float, default=5.0, help="metres the boundary is simplified by (0: exact)")
    p.add_argument("--align", action="store_true", help="put the output grid on the source tiles' block lattice")
    p.add_argument("--index", type=Path, default=None, help="pinned AlphaEarth index (default: the shared copy)")
    p.add_argument("--layout-cache", default=str(Path.home() / ".cache" / "inferenceengine" / "cog_layout"),
                   help="COG header cache, ~100 KB a tile ('' = none)")
    p.add_argument("--crs", default=None, help="EPSG:xxxx (default: the UTM zone with the most tiles)")
    p.add_argument("--ensemble-dir", type=Path, required=True)
    p.add_argument("--conformal", type=Path, default=None, help="LAC sets (src/conformal_pyconf.py deploy)")
    p.add_argument("--probs", action="store_true", help="also one whole-percent raster per class")
    p.add_argument("--name", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, default=Path.home() / ".cache" / "inferenceengine" / "country",
                   help="LOCAL disk for work files; strips too when they fit, else those move to the output folder")
    p.add_argument("--prefetch", type=int, default=24)
    p.add_argument("--concurrency", type=int, default=128)
    p.add_argument("--no-coalesce", action="store_true",
                   help="one request per block plane, also on sparse block rows. Changes no pixel")
    p.add_argument("--sub-batch", type=int, default=65_536)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                   help="default ON: fold standardisation and the diff block into the first "
                        "layers and torch.compile the forward: ~1.16x a tile, same fp16 rounding "
                        "level (not bit-identical; a compiled run never resumes plain strips); "
                        "~25 s of compiling at start")
    p.add_argument("--writers", type=int, default=5)
    p.add_argument("--jobs", type=int, default=4, help="products converted to COG at once")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%Y-%m-%dT%H:%M:%S")
    asyncio.run(run(a))


if __name__ == "__main__":
    main()
