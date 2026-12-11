"""Join every layer of a tile run in ONE pass of windowed reads and writes.

``mosaic.py`` used to run one ``gdalwarp -cutline`` per product. Each of those
re-densified the boundary to 1 px and rasterised it on one thread, in every
zone's pixel space: ~1,100 s per product for Norway whatever its size, ~3 h for
22 products. The geometry is the same for all of them, so here it is computed
once per output block and every layer is gathered through it:

* the output grid is cut into ``BLOCK`` px blocks; a block the boundary does not
  touch is never visited, one wholly inside needs no mask, and only the rest
  rasterise the boundary (pixel centre in polygon, GDAL's own scanline rule);
* for each zone the source row/col of every pixel centre is ``floor`` of the
  exact projection, evaluated on a ``NODE`` px lattice and interpolated (error
  < 0.001 px; gdalwarp's default transformer allows 0.125 px). The zone that
  owns the output CRS is a plain integer offset, so its pixels are copies;
* zones fill in priority order, and a later zone only fills pixels every earlier
  one left at nodata -- gdalwarp's "last source wins, nodata never overwrites".

Worker threads own their read handles. Each output is a ``cogpack.Raster``: a
window is compressed once, in its worker thread, into the final file's own tiles
and overviews, so there is no raster to convert to a COG afterwards (that
conversion was most of a country mosaic's time) -- ``write`` only copies tiles.
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numba
import numpy as np

BLOCK = 2048                 # output block: a multiple of cogpack's 1024 px windows
STRIP = 8192                 # rows packed in one scratch file: a multiple of BLOCK
NODE = 64                    # projection lattice


@dataclass
class Out:
    """One output raster: band ``band`` of the zone VRTs of ``layer``."""
    name: str
    layer: str
    band: int
    path: Path
    nodata: int
    dtype: str = "uint8"
    colormap: dict | None = None
    description: str | None = None
    scale: float | None = None
    tags: dict | None = None
    predictor: int = 1
    mean: bool = False           # overviews: mean of the valid pixels, else one of them
    raster: object = None        # cogpack.Raster, set by join


@numba.njit(nogil=True, cache=True)
def _index(ny, nx, node, h, w, rr, cc):
    """floor of the bilinear interpolation of the node arrays, per pixel."""
    for i in range(h):
        a = i // node
        u = (i - a * node) / node
        for j in range(w):
            b = j // node
            v = (j - b * node) / node
            w00, w01, w10, w11 = (1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v
            rr[i, j] = int(np.floor(w00 * ny[a, b] + w01 * ny[a, b + 1]
                                    + w10 * ny[a + 1, b] + w11 * ny[a + 1, b + 1]))
            cc[i, j] = int(np.floor(w00 * nx[a, b] + w01 * nx[a, b + 1]
                                    + w10 * nx[a + 1, b] + w11 * nx[a + 1, b + 1]))


@numba.njit(nogil=True, cache=True)
def _gather(dst, mask, src, rr, cc, r0, c0, nodata):
    """Fill still-empty in-region pixels of ``dst`` from ``src``; returns how many
    in-region pixels are still empty."""
    left = 0
    H, W = src.shape
    for i in range(dst.shape[0]):
        for j in range(dst.shape[1]):
            if mask[i, j] and dst[i, j] == nodata:
                r, c = rr[i, j] - r0, cc[i, j] - c0
                if 0 <= r < H and 0 <= c < W:
                    dst[i, j] = src[r, c]
                if dst[i, j] == nodata:
                    left += 1
    return left


class _Zone:
    """Projection from the output grid to one zone's VRT grid."""

    def __init__(self, vrts, epsg, out_epsg, T):
        import rasterio
        self.vrts = vrts                         # {layer: path}, all on one grid
        self.same = epsg == out_epsg
        self.epsg, self.out_epsg, self.T = epsg, out_epsg, T
        grids = set()
        for p in vrts.values():
            with rasterio.open(p) as d:
                grids.add((d.transform, d.height, d.width))
        if len(grids) != 1:
            raise SystemExit(f"mosaic: the layers of EPSG:{epsg} are on different grids")
        self.S, self.h, self.w = grids.pop()

    def index(self, r0, c0, h, w, tf):
        """(rr, cc) int32 source indices of the pixel centres, or None if the
        block misses the zone."""
        gy = np.arange(0, (h - 1) // NODE + 2) * NODE
        gx = np.arange(0, (w - 1) // NODE + 2) * NODE
        X = self.T.c + (c0 + gx + 0.5) * self.T.a
        Y = self.T.f + (r0 + gy + 0.5) * self.T.e
        X, Y = np.meshgrid(X, Y)
        if tf is not None:
            X, Y = tf.transform(X, Y)
        nx = (X - self.S.c) / self.S.a
        ny = (Y - self.S.f) / self.S.e
        if not (np.isfinite(nx).all() and np.isfinite(ny).all()):
            return None
        if nx.max() < 0 or ny.max() < 0 or nx.min() >= self.w or ny.min() >= self.h:
            return None
        rr, cc = np.empty((h, w), np.int32), np.empty((h, w), np.int32)
        _index(ny, nx, NODE, h, w, rr, cc)
        return rr, cc


def grid_of(bounds, res=10.0):
    """(transform, height, width): ``bounds`` snapped outward to the ``res`` grid."""
    from affine import Affine
    w, s, e, n = bounds
    w, s = np.floor(w / res) * res, np.floor(s / res) * res
    e, n = np.ceil(e / res) * res, np.ceil(n / res) * res
    return Affine(res, 0, w, 0, -res, n), int(round((n - s) / res)), int(round((e - w) / res))


def join(outs: list[Out], zones: list[tuple[dict, int]], epsg: int, T, H: int, W: int,
         region=None, workers: int = 8, finish: bool = True, tmp: Path | None = None) -> dict[str, np.ndarray]:
    """Write ``outs`` (COGs at their ``path``; with ``finish=False`` only their packed
    strips, in ``tmp``, for the caller to ``write``). ``zones`` is ``[({layer: vrt}, epsg), ...]`` in PRIORITY
    order (first wins). ``region`` is a shapely geometry in the output CRS (None
    = everything). Returns ``{name: value counts}`` (uint8 outputs)."""
    from collections import Counter

    import rasterio
    import shapely
    from pyproj import Transformer
    from rasterio.features import rasterize
    from rasterio.windows import Window

    from .cogpack import WIN, Raster

    if BLOCK % WIN or STRIP % BLOCK:
        raise ValueError(f"BLOCK must be a multiple of {WIN} and divide STRIP")
    layers: dict[str, list[Out]] = {}
    for o in outs:
        layers.setdefault(o.layer, []).append(o)
    for o in outs:
        if len({x.nodata for x in layers[o.layer]}) != 1:
            raise ValueError(f"{o.layer}: one nodata per layer")
    Z = [_Zone({k: v[k] for k in layers}, e, epsg, T) for v, e in zones]

    blocks = []
    for r in range(0, H, BLOCK):
        for c in range(0, W, BLOCK):
            h, w = min(BLOCK, H - r), min(BLOCK, W - c)
            blocks.append((r, c, h, w))
    inside = np.ones(len(blocks), bool)
    if region is not None:
        x0 = np.array([T.c + c * T.a for _, c, _, _ in blocks])
        y1 = np.array([T.f + r * T.e for r, _, _, _ in blocks])
        boxes = shapely.box(x0, y1 + np.array([b[2] for b in blocks]) * T.e,
                            x0 + np.array([b[3] for b in blocks]) * T.a, y1)
        shapely.prepare(region)
        hit = shapely.intersects(region, boxes)
        inside = shapely.contains(region, boxes)
        blocks = [b for b, k in zip(blocks, hit) if k]
        inside = inside[hit]

    local, opened, olock = threading.local(), [], threading.Lock()

    def handle(path):
        d = getattr(local, "ds", None)
        if d is None:
            d = local.ds = {}
        if path not in d:
            d[path] = rasterio.open(path)
            with olock:
                opened.append(d[path])
        return d[path]

    def transformer(z):
        if z.same:
            return None
        t = getattr(local, "tf", None)
        if t is None:
            t = local.tf = {}
        if z.epsg not in t:                      # pyproj transformers are per thread
            t[z.epsg] = Transformer.from_crs(z.out_epsg, z.epsg, always_xy=True)
        return t[z.epsg]

    left_in = Counter(r // STRIP for r, *_ in blocks)
    counts = {o.name: np.zeros(256, np.int64) for o in outs if o.dtype == "uint8"}
    locks = {o.name: threading.Lock() for o in outs}

    def block(job):
        fill(*job)
        i = job[0][0] // STRIP
        with olock:
            left_in[i] -= 1
            last = not left_in[i]
        if last:
            for o in outs:
                o.raster.close_strip(i)

    def fill(at, full):
        r, c, h, w = at
        if full:
            mask = np.ones((h, w), np.uint8)
        else:
            BT = T * T.translation(c, r)
            piece = shapely.intersection(region, shapely.box(
                BT.c - 20, BT.f + (h + 2) * T.e, BT.c + (w + 2) * T.a, BT.f + 20))
            polys = [g for g in shapely.get_parts(piece) if g.geom_type.endswith("Polygon")]
            if not polys:
                return
            mask = rasterize(polys, out_shape=(h, w), transform=BT, fill=0,
                             default_value=1, dtype="uint8")
            if not mask.any():
                return
        geo: list = [None] * len(Z)              # filled lazily: most blocks need one zone
        for lay, group in layers.items():
            nd = group[0].nodata
            arr = np.full((len(group), h, w), nd, group[0].dtype)
            for k, z in enumerate(Z):
                if geo[k] is None:
                    ix = z.index(r, c, h, w, transformer(z))
                    if ix is not None:
                        m = mask.astype(bool)
                        rr, cc = ix[0][m], ix[1][m]
                        a0, a1 = max(int(rr.min()), 0), min(int(rr.max()) + 1, z.h)
                        b0, b1 = max(int(cc.min()), 0), min(int(cc.max()) + 1, z.w)
                        ix = (*ix, a0, b0, a1, b1) if a1 > a0 and b1 > b0 else None
                    geo[k] = ix or False
                if not geo[k]:
                    continue
                rr, cc, a0, b0, a1, b1 = geo[k]
                src = handle(z.vrts[lay]).read([o.band for o in group],
                                               window=Window(b0, a0, b1 - b0, a1 - a0))
                left = sum(_gather(arr[g], mask, src[g], rr, cc, a0, b0, nd)
                           for g in range(len(group)))
                if not left:
                    break
            for g, o in enumerate(group):
                if (arr[g] == nd).all():
                    continue                     # stays a hole in the sparse file
                n = np.bincount(arr[g].ravel(), minlength=256) if o.name in counts else None
                for a in range(0, h, WIN):
                    for b in range(0, w, WIN):
                        part = arr[g][a:a + WIN, b:b + WIN]
                        if (part != nd).any():
                            o.raster.add(r + a, c + b, part)
                if n is not None:
                    with locks[o.name]:
                        counts[o.name] += n

    try:
        for o in outs:
            o.raster = Raster(Path(tmp or o.path.parent) / f".{o.path.stem}", STRIP, W, o.dtype, o.nodata,
                              o.predictor, o.mean)
        with ThreadPoolExecutor(max(1, workers), thread_name_prefix="ie-mosaic") as ex:
            futs = [ex.submit(block, j) for j in zip(blocks, inside)]
            try:
                for f in futs:
                    f.result()
            except BaseException:
                for f in futs:
                    f.cancel()
                raise
        if finish:
            for o in outs:
                write(o, o.path, epsg, T, H, W)
    except BaseException:
        for o in outs:
            if o.raster is not None:
                o.raster.delete()
        raise
    finally:
        for d in opened:
            d.close()
    return counts


def write(o: Out, path: Path, epsg: int, T, H: int, W: int):
    """Assemble ``o``'s packed strips into the COG ``path`` (written front to back,
    once, so it may be on the share) and drop them."""
    from .cogpack import assemble
    o.raster.close()
    assemble(path, o.raster.strips, STRIP, H, W, dtype=o.dtype, nodata=o.nodata, predictor=o.predictor,
             mean=o.mean, epsg=epsg, T=T, tmp=o.raster.stem.parent, colormap=o.colormap, tags=o.tags,
             description=o.description, scale=o.scale)
    o.raster.delete()
