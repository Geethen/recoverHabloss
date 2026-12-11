"""Cloud-optimised GeoTIFFs built WHILE a raster is produced, assembled by copying.

GDAL's COG driver needs a finished raster: it reads every pixel again, twice, and
compresses it again. For Norway's 23 layers that was as long as the inference.
Here each ``WIN`` px window is compressed once, straight into the COG's own 512 px
tiles, and its overviews are reduced at the same moment. A strip of ``strip`` rows
becomes one pack file per layer (compressed tiles back to back, any order) plus an
index; ``assemble`` then writes the header and copies tiles in COG order. No pixel
is decoded again, except the few MB of the coarsest overviews.

The header tags (CRS, transform, colours, nodata, descriptions) come from an empty
file GDAL itself writes, so nothing about georeferencing is hand-made.

Overviews: class layers take one pixel of each 2x2 (GDAL's NEAREST, up to which
corner), percentages the mean of the valid ones (AVERAGE).
"""
from __future__ import annotations

import os
import struct
import threading
import uuid
from pathlib import Path

import numba
import numpy as np

TILE = 512
WIN = 2 * TILE
LEVEL = 6                    # zstd: 8-10 % smaller than 1-3, ~100 MB/s a core


def _ghost(bands: int) -> bytes:
    """GDAL's note that the file is a COG, in front of the first IFD."""
    b = (b"LAYOUT=IFDS_BEFORE_DATA\nBLOCK_ORDER=ROW_MAJOR\nBLOCK_LEADER=SIZE_AS_UINT4\n"
         b"BLOCK_TRAILER=LAST_4_BYTES_REPEATED\n" + (b"INTERLEAVE=BAND\n" if bands > 1 else b"")
         + b"KNOWN_INCOMPATIBLE_EDITION=NO\n ")
    return b"GDAL_STRUCTURAL_METADATA_SIZE=%06d bytes\n" % len(b) + b


def levels(H: int, W: int) -> int:
    """Number of overviews: halve until both sides fit one tile (GDAL's rule)."""
    k = 0
    while max(-(-H >> k), -(-W >> k)) > TILE:
        k += 1
    return k


def _dim(n, k):
    return -(-n // 2 ** k)


@numba.njit(nogil=True, cache=True)
def _mean2(a, nd):
    h, w = a.shape[0] // 2, a.shape[1] // 2
    out = np.empty((h, w), a.dtype)
    for r in range(h):
        for c in range(w):
            s = n = 0
            for i in (2 * r, 2 * r + 1):
                for j in (2 * c, 2 * c + 1):
                    v = a[i, j]
                    if v != nd:
                        s += v
                        n += 1
            out[r, c] = nd if n == 0 else (2 * s + n) // (2 * n)
    return out


def half(a, nodata, mean: bool):
    return _mean2(a, a.dtype.type(nodata)) if mean else a[::2, ::2]


def encode(t, nodata, predictor) -> bytes | None:
    """One compressed tile, or None for a tile of nodata (left out: sparse)."""
    import imagecodecs
    if (t == nodata).all():
        return None
    if predictor == 2:
        d = t.copy()
        d[:, 1:] -= t[:, :-1]
        t = d
    return imagecodecs.zstd_encode(t.tobytes(), level=LEVEL)


class Pack:
    """The tiles of one layer in rows ``[0, strip)`` of a strip ``W`` px wide.

    ``add`` takes whole ``WIN`` px windows in any order from any thread. Levels 0
    and 1 are written from the window itself; level 2 is collected in memory and
    ``close`` writes it, the coarser levels that still tile inside the strip, and
    returns (index, array): tiles per level, and the first level that does not."""

    def __init__(self, path, strip, W, dtype, nodata, predictor, mean):
        self.kin = (strip // TILE).bit_length() - 1        # last level tiling in a strip
        if strip != TILE << self.kin or self.kin < 1:
            raise ValueError("strip must be 1024 * 2^n rows")
        self.path, self.nodata, self.predictor, self.mean = Path(path), nodata, predictor, mean
        wpad = -(-W // strip) * strip
        self.two = np.full((strip // 4, wpad // 4), nodata, dtype)
        self.index = [np.zeros((strip >> k) // TILE * (wpad >> k) // TILE * 2, np.int64).reshape(
            (strip >> k) // TILE, (wpad >> k) // TILE, 2) for k in range(self.kin + 1)]
        self.f, self.at, self.lock = open(self.path, "wb"), 0, threading.Lock()

    def _put(self, items):
        items = [(k, r, c, b) for k, r, c, b in items if b is not None]
        with self.lock:
            for k, r, c, b in items:
                self.index[k][r, c] = self.at, len(b)
                self.at += len(b)
            self.f.write(b"".join(b for *_, b in items))

    def _enc(self, k, r, c, t):
        return k, r, c, encode(t, self.nodata, self.predictor)

    def add(self, r, c, a):
        """Window ``a`` (smaller only at the raster's right and bottom edge)."""
        if r % WIN or c % WIN:
            raise ValueError("windows must sit on the 1024 px grid")
        if a.shape != (WIN, WIN):
            b = np.full((WIN, WIN), self.nodata, a.dtype)
            b[:a.shape[0], :a.shape[1]] = a
            a = b
        one = half(a, self.nodata, self.mean)
        two = half(one, self.nodata, self.mean)
        tr, tc = r // TILE, c // TILE
        items = [self._enc(0, tr + i, tc + j, a[i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE])
                 for i in (0, 1) for j in (0, 1)]
        items.append(self._enc(1, tr // 2, tc // 2, one))
        self._put(items)
        self.two[r // 4:r // 4 + two.shape[0], c // 4:c // 4 + two.shape[1]] = two

    def close(self):
        a = self.two
        for k in range(2, self.kin + 1):
            R, C = self.index[k].shape[:2]
            for r in range(R):
                self._put([self._enc(k, r, c, a[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE]) for c in range(C)])
            a = half(a, self.nodata, self.mean)
        self.f.flush()
        os.fsync(self.f.fileno())
        self.f.close()
        self.two = None
        return self.index, np.ascontiguousarray(a)

    def abort(self):
        self.f.close()


# ------------------------------------------------------------------- assembly
_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4, 16: 8, 17: 8, 18: 8}


def _tags(path) -> dict:
    """First IFD of a little-endian BigTIFF: {tag: (type, count, value bytes)}."""
    with open(path, "rb") as f:
        d = f.read(16)
        if d[:4] != b"II\x2b\x00":
            raise ValueError("not a little-endian BigTIFF")
        f.seek(struct.unpack("<Q", d[8:])[0])
        n, = struct.unpack("<Q", f.read(8))
        ents = [struct.unpack("<HHQ8s", f.read(20)) for _ in range(n)]
        out = {}
        for tag, typ, cnt, val in ents:
            size = _SIZE[typ] * cnt
            if size > 8:
                f.seek(struct.unpack("<Q", val)[0])
                val = f.read(size)
            out[tag] = typ, cnt, val[:size]
        return out


def _template(tmp, H, W, dtype, nodata, predictor, epsg, T, colormap, tags, descriptions, scale):
    import rasterio
    p = Path(tmp) / f".template.{uuid.uuid4().hex}.tif"
    try:
        n = len(descriptions)
        # several byte bands default to RGB(A); band-separate, as the tiles are
        many = dict(photometric="MINISBLACK", alpha="NO", interleave="band") if n > 1 else {}
        with rasterio.open(p, "w", driver="GTiff", height=H, width=W, count=n, dtype=dtype, nodata=nodata,
                           crs=f"EPSG:{epsg}", transform=T, tiled=True, blockxsize=TILE, blockysize=TILE,
                           compress="ZSTD", predictor=predictor, SPARSE_OK=True, BIGTIFF="YES", **many) as d:
            if colormap:
                d.write_colormap(1, colormap)
            if tags:
                d.update_tags(**tags)
            for i, text in enumerate(descriptions, 1):
                if text:
                    d.set_band_description(i, text)
            if scale:
                d.scales = (scale,) * n
        return _tags(p)
    finally:
        p.unlink(missing_ok=True)


def _ifd(tags: dict, at: int, nxt: bool) -> bytes:
    """IFD + its out-of-line values, laid out from file offset ``at``."""
    ents, extra = [], b""
    base = at + 8 + 20 * len(tags) + 8
    for tag in sorted(tags):
        typ, cnt, val = tags[tag]
        if len(val) > 8:
            extra += b"\0" * (-(base + len(extra)) % 8)
            ents.append(struct.pack("<HHQQ", tag, typ, cnt, base + len(extra)))
            extra += val
        else:
            ents.append(struct.pack("<HHQ8s", tag, typ, cnt, val.ljust(8, b"\0")))
    extra += b"\0" * (-(base + len(extra)) % 8)
    end = base + len(extra)
    return struct.pack("<Q", len(tags)) + b"".join(ents) + struct.pack("<Q", end if nxt else 0) + extra


def _layout(strips, strip, H, W, grid, kin, K, dtype, nodata, predictor, mean):
    """Where one band's tiles are: per level an array (strip + 1, offset, size),
    plus the encoded tiles of the levels too coarse to tile inside a strip."""
    n = -(-H // strip)
    loc = [np.zeros((*g, 3), np.int64) for g in grid]
    for i, (_, index, _) in strips.items():
        for k in range(min(kin, K) + 1):
            r0 = i * (strip >> k) // TILE
            v = index[k][:grid[k][0] - r0, :grid[k][1]]
            t = loc[k][r0:r0 + v.shape[0], :v.shape[1]]
            t[..., 1:] = v
            t[..., 0] = np.where(v[..., 1] > 0, i + 1, 0)
    coarse = {}
    if K > kin and strips:
        step = strip >> (kin + 1)
        wide = next(iter(strips.values()))[2].shape[1]
        side = 2 ** max(0, int(np.ceil(np.log2(max(n * step, wide) / TILE)))) * TILE
        a = np.full((side, side), nodata, dtype)
        for i, (_, _, arr) in strips.items():
            a[i * step:(i + 1) * step, :wide] = arr
        for k in range(kin + 1, K + 1):
            for r in range(grid[k][0]):
                for c in range(grid[k][1]):
                    t = np.full((TILE, TILE), nodata, dtype)
                    s = a[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE]
                    t[:s.shape[0], :s.shape[1]] = s
                    b = encode(t, nodata, predictor)
                    if b is not None:
                        coarse[k, r, c] = b
                        loc[k][r, c] = -1, 0, len(b)
            if k < K:
                a = half(a, nodata, mean)
    return loc, coarse


def assemble(dst, strips, strip, H, W, *, dtype, nodata, predictor, mean, epsg, T, tmp,
             colormap=None, tags=None, description=None, scale=None) -> int:
    """Write the COG ``dst`` from ``strips`` = {i: (pack path, index, array)}, or a
    list of such dicts for a band-separate raster of several bands (``description``
    is then a list too). Returns its size. ``dst`` is written front to back, once."""
    bands = strips if isinstance(strips, list) else [strips]
    texts = description if isinstance(description, list) else [description] * len(bands)
    B, K, kin = len(bands), levels(H, W), (strip // TILE).bit_length() - 1
    grid = [(-(-_dim(H, k) // TILE), -(-_dim(W, k) // TILE)) for k in range(K + 1)]
    plan = [_layout(b, strip, H, W, grid, kin, K, dtype, nodata, predictor, mean) for b in bands]

    main = _template(tmp, H, W, dtype, nodata, predictor, epsg, T, colormap, tags, texts, scale)
    ifds = []
    for k in range(K + 1):
        t = {g: v for g, v in main.items() if k == 0 or g in (
            256, 257, 258, 259, 262, 277, 284, 317, 320, 322, 323, 338, 339, 42113)}
        nt = grid[k][0] * grid[k][1] * B
        t[256], t[257] = ((4, 1, struct.pack("<I", _dim(x, k))) for x in (W, H))
        if k:
            t[254] = 4, 1, struct.pack("<I", 1)
        t[324], t[325] = (16, nt, b"\0" * (8 * nt)), (4, nt, b"\0" * (4 * nt))
        ifds.append(t)
    ghost = _ghost(B)
    start = 16 + len(ghost)
    start += -start % 16

    def header():
        out, at = b"", start
        for k, t in enumerate(ifds):
            b = _ifd(t, at, k < K)
            out, at = out + b, at + len(b)
        return out, at
    _, at = header()
    for k in range(K, -1, -1):                                         # coarsest first, as GDAL does
        size = np.concatenate([loc[k][..., 2].reshape(-1) for loc, _ in plan])    # band after band
        full = np.where(size > 0, size + 8, 0)                         # leader and trailer
        off = at + np.concatenate([[0], np.cumsum(full)[:-1]]) + 4
        at += int(full.sum())
        ifds[k][324] = 16, len(size), np.where(size > 0, off, 0).astype("<u8").tobytes()
        ifds[k][325] = 4, len(size), size.astype("<u4").tobytes()
    head, _ = header()
    with open(dst, "wb", buffering=8 << 20) as f:
        f.write((b"II\x2b\x00\x08\x00\x00\x00" + struct.pack("<Q", start) + ghost).ljust(start, b"\0"))
        f.write(head)

        def put(b):
            f.write(struct.pack("<I", len(b)))
            f.write(b)
            f.write(b[-4:])
        for k in range(K, -1, -1):
            for st, (loc, coarse) in zip(bands, plan):
                if k > kin:
                    for key in sorted(x for x in coarse if x[0] == k):
                        put(coarse[key])
                    continue
                rows = (strip >> k) // TILE
                for i in sorted(st):
                    L = loc[k][i * rows:(i + 1) * rows].reshape(-1, 3)
                    L = L[L[:, 2] > 0]
                    if not len(L):
                        continue
                    with open(st[i][0], "rb") as p:
                        lo, hi = int(L[:, 1].min()), int((L[:, 1] + L[:, 2]).max())
                        p.seek(lo)
                        buf = p.read(hi - lo)
                    if len(buf) != hi - lo:
                        raise OSError(f"{st[i][0]} is truncated")
                    for _, o, n in L.tolist():
                        put(buf[o - lo:o - lo + n])
        f.flush()
        os.fsync(f.fileno())
        size = f.tell()
    if size != at or os.path.getsize(dst) != at:
        raise OSError(f"{dst}: wrote {size} bytes, expected {at}")
    return at


class Raster:
    """One band of a raster of any height, as a row of packs: ``add`` windows from
    any thread, ``close_strip(i)`` once nothing more lands in strip ``i``, then
    ``assemble(..., raster.strips, ...)``. Strips never touched stay nodata."""

    def __init__(self, stem, strip, W, dtype, nodata, predictor, mean):
        self.stem, self.strip = Path(stem), strip
        self.args = W, dtype, nodata, predictor, mean
        self.packs, self.strips, self.lock, self.dead = {}, {}, threading.Lock(), False

    def add(self, r, c, a):
        i = r // self.strip
        with self.lock:
            if self.dead:
                raise RuntimeError(f"{self.stem.name}: aborted")
            p = self.packs.get(i)
            if p is None:
                p = self.packs[i] = Pack(self.stem.with_name(f"{self.stem.name}.{i:04d}.pack"), self.strip, *self.args)
        p.add(r - i * self.strip, c, a)

    def close_strip(self, i):
        with self.lock:
            p = self.packs.pop(i, None)
        if p is not None:
            self.strips[i] = (p.path, *p.close())

    def close(self):
        for i in sorted(self.packs):
            self.close_strip(i)
        return self.strips

    def delete(self):
        """Drop the pack files (after ``assemble``, or to give up)."""
        with self.lock:
            self.dead = True
            packs, self.packs = self.packs, {}
        for p in packs.values():
            p.abort()
            p.path.unlink(missing_ok=True)
        for path, *_ in self.strips.values():
            path.unlink(missing_ok=True)
        self.strips = {}
