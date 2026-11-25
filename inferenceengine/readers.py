"""Block readers: one source block -> ``(64, h, w)`` int8, raw (not dequantised).

Raw int8 is the transport format end to end: it is 1/4 of float32 over the
network, through the queue and across the PCIe bus, and dequantisation is a
256-entry gather the GPU does for free (``model.py``).

Three backends, all existing libraries -- nothing here decodes TIFF itself:

* ``AsyncTiffReader`` -- ``async_tiff`` (Development Seed's Rust COG reader,
  the core of ``async-geotiff``) over an ``obstore`` S3 store. One
  ``fetch_tile`` returns all 64 planes of a planar-separate block; decoding runs
  on async_tiff's Rust thread pool, off the GIL and off the event loop.
* ``GdalReader`` -- rasterio windowed reads on ``/vsis3/``, in a thread pool.
  The reference implementation everyone already trusts.
* ``LocalReader`` -- rasterio on a local int8 GeoTIFF written by
  ``download.py``; the "download the patch first" mode.
"""
from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
import uuid
from datetime import timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .grid import SourceTile

BUCKET = "us-west-2.opendata.source.coop"
REGION = "us-west-2"
NODATA = -128

log = logging.getLogger("inferenceengine")

# Transport settings, pinned rather than inherited (obstore's defaults are 10
# retries, 30 s per request, 3 min retry budget). obstore retries HTTP errors
# and connection resets itself; everything after the HTTP layer -- a short
# body, a frame that will not decode -- is retried by ``read_block`` below.
# Recorded in every tile record (``RangeReader.transport``).
CLIENT_OPTIONS = {"connect_timeout": "10s", "timeout": "60s", "pool_idle_timeout": "60s"}
RETRY_CONFIG = {"max_retries": 8, "retry_timeout": timedelta(seconds=180),
                "backoff": {"init_backoff": timedelta(milliseconds=200),
                            "max_backoff": timedelta(seconds=20), "base": 2.0}}
BLOCK_ATTEMPTS = 3          # read_block attempts on a short read / decode error


class BlockReadError(IOError):
    """A source block could not be read intact after ``BLOCK_ATTEMPTS``."""


def _tmp_name(path: Path) -> Path:
    """Unique sibling temp name: pid + thread + random, so concurrent writers
    (other workers, other threads, plan-ahead tasks) never share one."""
    return path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}."
                          f"{uuid.uuid4().hex[:8]}.part")


def _split_s3(path: str) -> str:
    """``s3://bucket/key`` -> ``key`` (the bucket is fixed: Source Cooperative)."""
    p = path.removeprefix("s3://")
    bucket, _, key = p.partition("/")
    if bucket != BUCKET:
        raise ValueError(f"unexpected bucket {bucket!r}")
    return key


class AsyncTiffReader:
    """async_tiff + obstore. Headers are opened once per tile and kept."""

    name = "async_tiff"

    def __init__(self, max_concurrency: int = 16):
        from obstore.store import S3Store
        self.store = S3Store(BUCKET, region=REGION, skip_signature=True,
                             client_options=CLIENT_OPTIONS, retry_config=RETRY_CONFIG)
        self.transport = {"client_options": CLIENT_OPTIONS,
                          "retry_config": {k: str(v) for k, v in RETRY_CONFIG.items()},
                          "block_attempts": BLOCK_ATTEMPTS}
        self._tiffs: dict[str, object] = {}
        self._open_lock: dict[str, asyncio.Lock] = {}
        self.sem = asyncio.Semaphore(max_concurrency)
        self.bytes = 0

    async def _tiff(self, key: str):
        from async_tiff import TIFF
        if key not in self._tiffs:
            lock = self._open_lock.setdefault(key, asyncio.Lock())
            async with lock:
                if key not in self._tiffs:
                    # One GET for the header: AEF's is ~88 KB (4096 offsets +
                    # counts per IFD, 14 IFDs); the default 32 KB prefetch took
                    # several sequential round trips to reach it (review, Argon).
                    self._tiffs[key] = await TIFF.open(key, store=self.store,
                                                       prefetch=262_144)
        return self._tiffs[key]

    def forget(self, key: str) -> None:
        """Drop everything held for one object (a finished shard's tiles): a
        global run opens ~67k COGs and these tables would otherwise only grow."""
        key = key.removeprefix("s3://").partition("/")[2] if key.startswith("s3://") else key
        for d in ("_tiffs", "_open_lock", "_layout", "_desc", "_desc_lock"):
            getattr(self, d, {}).pop(key, None)

    async def describe(self, s3_path: str, year: int) -> SourceTile:
        key = _split_s3(s3_path)
        tif = await self._tiff(key)
        ifd = tif.ifds[0]
        epsg = _epsg_from_geokeys(ifd.geo_key_directory)
        mt = ifd.model_transformation
        if mt is not None:
            # 4x4 row-major ModelTransformation; AEF uses this, with m[5] = +10
            # (south-up). Rotation terms must be zero for a pure pixel shift.
            if mt[1] or mt[4]:
                raise ValueError(f"{key}: rotated ModelTransformation")
            a, c, e, f = mt[0], mt[3], mt[5], mt[7]
        else:
            sx, sy, _ = ifd.model_pixel_scale
            I, J, _, X, Y, _ = ifd.model_tiepoint[:6]
            # GDAL's reading of tiepoint + scale: e = -sy
            a, c, e, f = sx, X - I * sx, -sy, Y + J * sy
        return SourceTile(path=key, year=year, epsg=epsg, width=ifd.image_width,
                          height=ifd.image_height, block=ifd.tile_width,
                          a=a, c=c, e=e, f=f)

    async def read_block(self, tile: SourceTile, bx: int, by: int) -> np.ndarray:
        tif = await self._tiff(tile.path)
        async with self.sem:
            t = await tif.fetch_tile(bx, by, 0)
        cb = getattr(t, "compressed_bytes", None)    # one buffer per plane
        self.bytes += sum(len(b) for b in cb) if isinstance(cb, list) else len(cb or b"")
        arr = np.asarray(await t.decode())
        if arr.ndim == 3 and arr.shape[0] != 64 and arr.shape[-1] == 64:
            arr = np.moveaxis(arr, -1, 0)    # pixel-interleaved -> band-major
        return arr  # (64, block, block) int8


class RangeReader(AsyncTiffReader):
    """async_tiff for the header, obstore for the bytes, imagecodecs for zstd.

    ``TIFF.fetch_tile`` serialises a planar block's 64 planes behind one
    awaitable, so N blocks in flight is only N x (its internal fan-out) range
    requests. Issuing the 64 ranges ourselves, under ONE limiter shared by every
    in-flight window, is what keeps the link full: measured on Oslo's 6 x 2018
    blocks (247 MB), 26 MB/s through ``fetch_tile`` against 82-104 MB/s here at
    64 concurrent ranges, 16 starved (``bench_fetch.py``). With many windows in
    flight the knee moves up: 128 is the CLI default (sweep in __main__.py). Coalescing a block row into one range per band LOST
    (38-41 MB/s) -- fewer, larger requests is less parallelism, and the tiles
    are already ~0.6 MB each.

    Exact by construction: zstd with no predictor (checked per tile, else it
    falls back to async_tiff's own decode), decoded in place into the block.
    """

    name = "ranges"

    def __init__(self, max_concurrency: int = 64, decode_threads: int = 8,
                 layout_cache: str | os.PathLike | None = None,
                 block_cache: str | os.PathLike | None = None):
        super().__init__(max_concurrency)
        # Compressed-byte cache: one file per (object, block) holding its 64
        # zstd planes back to back, exactly as fetched. Keyed on the object key
        # (a content id) and the block, with the planes' lengths from the
        # header, so a hit is verified by size and is the same bytes the
        # network would return. Unlike download mode's patch it is shared by
        # every AOI that touches the block, and needs no separate step.
        self.block_cache = Path(block_cache) if block_cache else None
        if self.block_cache:
            self.block_cache.mkdir(parents=True, exist_ok=True)
        self.cache_hits = 0
        self.cache_misses = 0
        # Instrumentation only (does not touch outputs): summed thread-seconds
        # inside zstd decode, decoded bytes, range requests issued, and
        # compressed bytes served from the block cache.
        self.decode_s = 0.0
        self.decoded_bytes = 0
        self.requests = 0
        self.cache_read_bytes = 0
        self._ctr_lock = threading.Lock()
        self.pool = ThreadPoolExecutor(decode_threads)
        self._layout: dict[str, tuple] = {}
        self._desc: dict[str, SourceTile] = {}
        self._desc_lock: dict[str, asyncio.Lock] = {}
        self.block_retries = 0          # attempts beyond the first, all blocks
        self.cache_corrupt = 0          # cache files found bad and removed
        # Header cache. Opening a COG costs ~1.8 s from here (async_tiff reads
        # all 14 IFDs -- one per overview -- at transatlantic RTT), every run,
        # for bytes that never change: AEF object keys are content ids. This is
        # the same idea as aef_loader_plus's manifest cache, for this reader.
        self.layout_cache = Path(layout_cache) if layout_cache else None
        if self.layout_cache:
            self.layout_cache.mkdir(parents=True, exist_ok=True)

    def _cache_file(self, key: str) -> Path:
        import hashlib
        return self.layout_cache / (hashlib.sha1(key.encode()).hexdigest()[:20] + ".npz")

    def _load_cached(self, key: str, year: int) -> bool:
        if not self.layout_cache or not self._cache_file(key).exists():
            return False
        try:
            with np.load(self._cache_file(key), allow_pickle=False) as z:
                if str(z["key"]) != key:
                    return False
                tx, ty, nb, fast = (int(v) for v in z["ints"])
                off, ln = z["off"], z["len"]
                w, h, blk, epsg = (int(v) for v in z["geo_i"])
                a, c, e, f = (float(v) for v in z["geo_f"])
            if len(off) != len(ln) or len(off) != tx * ty * nb:
                raise ValueError("offset table does not match the tile layout")
        except Exception as exc:                        # noqa: BLE001
            # A truncated or corrupt cache file must cost one header read, not
            # fail this tile on every run forever.
            log.warning("layout cache %s unreadable (%r): removed, refetching",
                        self._cache_file(key).name, exc)
            self.cache_corrupt += 1
            self._cache_file(key).unlink(missing_ok=True)
            return False
        self._layout[key] = (off, ln, tx, ty, nb, bool(fast))
        self._desc[key] = SourceTile(key, year, epsg, w, h, blk, a, c, e, f)
        return True

    async def describe(self, s3_path: str, year: int) -> SourceTile:
        key = _split_s3(s3_path)
        # One describe per key at a time: plan-ahead tasks can ask for the same
        # tile concurrently, and both used to write the same cache temp file.
        async with self._desc_lock.setdefault(key, asyncio.Lock()):
            if key in self._desc or self._load_cached(key, year):
                t = self._desc[key]
                return t if t.year == year else SourceTile(**{**t.__dict__, "year": year})
            t = await super().describe(s3_path, year)
            off, ln, tx, ty, nb, fast = await self._layout_of(key)
            self._desc[key] = t
            if self.layout_cache:
                final = self._cache_file(key)
                tmp = _tmp_name(final).with_suffix(".npz")   # savez appends .npz otherwise
                np.savez(tmp, key=np.array(key), off=off, len=ln,
                         ints=np.array([tx, ty, nb, int(fast)]),
                         geo_i=np.array([t.width, t.height, t.block, t.epsg]),
                         geo_f=np.array([t.a, t.c, t.e, t.f]))
                os.replace(tmp, final)
            return t

    async def _layout_of(self, key):
        if key not in self._layout:
            ifd = (await self._tiff(key)).ifds[0]
            fast = ifd.compression == 50000 and ifd.predictor in (None, 1) \
                and ifd.bits_per_sample[0] == 8 and ifd.planar_configuration == 2
            tx, ty = ifd.tile_count
            self._layout[key] = (np.asarray(ifd.tile_offsets, np.int64),
                                 np.asarray(ifd.tile_byte_counts, np.int64),
                                 tx, ty, ifd.samples_per_pixel, fast)
        return self._layout[key]

    async def read_block(self, tile: SourceTile, bx: int, by: int) -> np.ndarray:
        """One block, verified: every plane's body is the length the header
        says and decodes to exactly ``block^2`` bytes. A short read or a bad
        frame is retried (``BLOCK_ATTEMPTS``, backoff) and then raised as
        ``BlockReadError`` -- never handed to the model as garbage.
        ``imagecodecs.zstd_decode`` does NOT raise on an empty or short frame:
        it returns the shorter slice and leaves the rest of ``out`` as it was."""
        off, ln, tx, ty, nb, fast = await self._layout_of(tile.path)
        if not fast:
            return await super().read_block(tile, bx, by)
        last = None
        for attempt in range(BLOCK_ATTEMPTS):
            if attempt:
                self.block_retries += 1
                await asyncio.sleep(min(0.5 * 4 ** (attempt - 1), 10.0))
            try:
                return await self._read_block_once(tile, bx, by, off, ln, tx, ty, nb,
                                                   use_cache=attempt == 0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:                    # noqa: BLE001
                last = exc
                log.warning("block %s (%d,%d) attempt %d/%d: %r", tile.path, bx, by,
                            attempt + 1, BLOCK_ATTEMPTS, exc)
        raise BlockReadError(f"{tile.path} block ({bx},{by}): {last!r}") from last

    async def _read_block_once(self, tile, bx, by, off, ln, tx, ty, nb, use_cache=True):
        import obstore
        import imagecodecs
        b = tile.block
        out = np.empty((nb, b, b), np.int8)
        loop = asyncio.get_running_loop()
        idx = [band * tx * ty + by * tx + bx for band in range(nb)]
        lens = [int(ln[i]) for i in idx]

        def dec(buf, band):
            t = time.perf_counter()
            if len(buf) == 0:
                # TIFF sparse block (byte count 0): no data written, i.e. nodata
                out[band].fill(NODATA)
            else:
                got = imagecodecs.zstd_decode(buf, out=out[band].reshape(-1).view(np.uint8))
                if len(got) != b * b:
                    raise ValueError(f"plane {band} decoded to {len(got)} of {b * b} bytes")
            dt = time.perf_counter() - t
            with self._ctr_lock:
                self.decode_s += dt
                self.decoded_bytes += b * b

        cfile = (self.block_cache / f"{self._cache_file_stem(tile.path)}_{bx}_{by}.zst64"
                 if self.block_cache else None)
        if cfile is not None and use_cache:
            data = await loop.run_in_executor(self.pool, _read_if_size, cfile, sum(lens))
            if data is not None:
                mv, pos = memoryview(data), 0
                futs = []
                for band, n in enumerate(lens):
                    futs.append(loop.run_in_executor(self.pool, dec, mv[pos:pos + n], band))
                    pos += n
                try:
                    await asyncio.gather(*futs)
                except Exception as exc:                # noqa: BLE001
                    # right size, wrong bytes: drop it and fall through to the network
                    log.warning("block cache %s corrupt (%r): removed", cfile.name, exc)
                    self.cache_corrupt += 1
                    cfile.unlink(missing_ok=True)
                else:
                    self.cache_hits += 1
                    self.cache_read_bytes += len(data)
                    return out
            self.cache_misses += 1

        bufs: list = [None] * nb

        async def plane(band):
            i = idx[band]
            n = int(ln[i])
            if n == 0:
                bufs[band] = b""
                await loop.run_in_executor(self.pool, dec, b"", band)
                return
            async with self.sem:
                self.requests += 1
                buf = await obstore.get_range_async(
                    self.store, tile.path, start=int(off[i]), length=n)
            if len(buf) != n:
                raise IOError(f"plane {band}: short read {len(buf)} of {n} bytes")
            self.bytes += n
            if cfile is not None:
                bufs[band] = buf
            await loop.run_in_executor(self.pool, dec, buf, band)

        await asyncio.gather(*(plane(k) for k in range(nb)))
        if cfile is not None:
            await loop.run_in_executor(self.pool, _write_atomic, cfile, bufs)
        return out

    def _cache_file_stem(self, key: str) -> str:
        import hashlib
        return hashlib.sha1(key.encode()).hexdigest()[:20]


def _read_if_size(path: Path, size: int):
    """Bytes of ``path`` if it exists at exactly ``size`` bytes, else None.

    A hit also refreshes the mtime, which is what ``prune_block_cache``
    evicts by -- least recently USED, not least recently written.
    """
    try:
        if path.stat().st_size != size:
            return None
        data = path.read_bytes()
        os.utime(path)
        return data
    except FileNotFoundError:
        return None


def _write_atomic(path: Path, bufs) -> None:
    tmp = _tmp_name(path)
    with open(tmp, "wb") as fh:
        for b in bufs:
            fh.write(memoryview(b))
    os.replace(tmp, path)


def prune_block_cache(cache_dir: Path, max_gb: float) -> dict:
    """Evict least-recently-used block files until the cache fits ``max_gb``."""
    # Another worker may evict (or this one rewrite) a file between the listing
    # and the stat: a vanished file is simply not counted.
    st = []
    for p in Path(cache_dir).glob("*.zst64"):
        try:
            s = p.stat()
        except FileNotFoundError:
            continue
        st.append((s.st_mtime, s.st_size, p))
    st.sort(key=lambda r: r[0])
    total = sum(r[1] for r in st)
    cap, freed = max_gb * 2**30, 0
    for _, size, p in st:
        if total - freed <= cap:
            break
        freed += size
        p.unlink(missing_ok=True)
    return {"cache_gb": (total - freed) / 2**30, "freed_gb": freed / 2**30}


def _epsg_from_geokeys(gk) -> int:
    for attr in ("projected_type", "geographic_type"):
        v = getattr(gk, attr, None)
        if v:
            return int(v)
    raise ValueError("no EPSG in GeoKeyDirectory")


class GdalReader:
    """rasterio windowed reads over /vsis3/, run in a thread pool."""

    name = "gdal"

    def __init__(self, max_concurrency: int = 16):
        import threading
        # GDAL options go through a per-call rasterio.Env, never os.environ:
        # src/extract_s2_points.py sets CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"
        # process-wide at import, and AEF objects end in ".tiff" -- so once the
        # model had been loaded, every open failed as "does not exist" without
        # a single HTTP request. Unsigned access, no directory listing.
        self.gdal_opts = dict(AWS_NO_SIGN_REQUEST="YES", AWS_REGION=REGION,
                              GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                              CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tiff,.tif")
        self.pool = ThreadPoolExecutor(max_concurrency)
        self.sem = asyncio.Semaphore(max_concurrency)
        self._local = threading.local()   # GDAL handles are not thread-safe
        self.bytes = 0

    def _key(self, path: str) -> str:
        return _split_s3(path)

    def _uri(self, key: str) -> str:
        return f"/vsis3/{BUCKET}/{key}"

    def _ds(self, key):
        import rasterio
        cache = getattr(self._local, "ds", None)
        if cache is None:
            cache = self._local.ds = {}
        if key not in cache:
            with rasterio.Env(**self.gdal_opts):
                cache[key] = rasterio.open(self._uri(key))
        return cache[key]

    async def describe(self, path: str, year: int) -> SourceTile:
        key = self._key(path)
        ds = await asyncio.get_running_loop().run_in_executor(self.pool, self._ds, key)
        t = ds.transform
        return SourceTile(path=key, year=year, epsg=ds.crs.to_epsg(), width=ds.width,
                          height=ds.height, block=ds.block_shapes[0][0],
                          a=t.a, c=t.c, e=t.e, f=t.f)

    def _read(self, tile, bx, by):
        import rasterio
        from rasterio.windows import Window
        ds = self._ds(tile.path)
        b = tile.block
        with rasterio.Env(**self.gdal_opts):
            return ds.read(window=Window(bx * b, by * b, min(b, tile.width - bx * b),
                                         min(b, tile.height - by * b)))

    async def read_block(self, tile, bx, by):
        async with self.sem:
            return await asyncio.get_running_loop().run_in_executor(
                self.pool, self._read, tile, bx, by)


class LocalReader(GdalReader):
    """GdalReader on local files (``download.py`` output); paths are used as-is."""

    name = "local"

    def _key(self, path: str) -> str:
        return path

    def _uri(self, key: str) -> str:
        return key
