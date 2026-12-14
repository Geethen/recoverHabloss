"""Draw a pool of "became built-up" 10 m cells from the WSF Tracker (MindEarth/DLR).

Source: ``s3://us-west-2.opendata.source.coop/mindearth/wsf/World_WSF_20160701-20260101.zarr``
(Zarr v3, EPSG:4326, 8.98e-5 deg pixels, one int8 band). Each pixel holds the
**first** biannual epoch at which it was detected as built-up -- 1 = already
built in 2016-07, 2 = 2017-01, ..., 16 = 2024-01, ..., 20 = 2026-01, 0 = never.
Nothing records a pixel *leaving* built-up, so this pool can only supply
``* -> Artificial``; it is silent on ``Artificial -> *`` by construction.

Epoch windows against our 2018/2024 annual embeddings (a full year of margin
either side, because at high latitude detections pile onto the January epochs
-- Oslo has 2-4x more onsets on even values than odd ones):

    1-4    built by 2018-01                 -> old (stable built-up)
    5-6    first seen during 2018           -> ambiguous, the 2018 year is mixed
    7-16   first seen 2019-07 .. 2024-01    -> NEW: became built-up
    17-20  first seen 2024-07 or later      -> ambiguous / construction in 2024

Unit: the snapped Sentinel-2 10 m pixel (``label_cell``, UTM of the MGRS zone,
floored to 10 m), the same cell the labelling campaign judges. Every WSF pixel
is assigned to the cell containing its centre (~1 per cell at the equator, ~2 at
60 N where WSF pixels are 5 m wide). A cell is accepted when

* the cell itself is majority NEW and holds no OLD pixel, and
* its 3x3-cell (30 m) neighbourhood is majority NEW with <= 25% ambiguous,

the neighbourhood rule absorbing the ~1 px registration between WSF and S2.

Stages
------
``index``  read the shard index of all 188 x 490 shards (16 KB each, the tail
           of every shard file) -> per 256x256 chunk compressed size. Absent
           shards are ocean. Compressed size tracks built-up content, so this
           is a global map of where built-up exists without reading any data.
``draw``   allocate cells across 20 deg blocks (the leakage unit of every fold
           in this repo) in proportion to sqrt(built-up bytes), sample chunks
           within a block with probability proportional to bytes, read those
           chunks at native resolution and keep <= ``--per-chunk`` accepted
           cells per chunk, >= ``--min-sep`` m apart.

Usage::

    P=/home/geethen.singh/.pixi/envs/geo/bin/python
    $P src/wsf_pool.py index
    $P src/wsf_pool.py draw --cells 1400
"""
from __future__ import annotations

import argparse
import asyncio
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from project_paths import project_data_dir

BUCKET = "us-west-2.opendata.source.coop"
PREFIX = "mindearth/wsf/World_WSF_20160701-20260101.zarr/0/wsf_tracker"
X0, Y0 = -180.00001488697754, 78.0100585990529
DEG = 8.983152841195216e-05
SHAPE = (1536433, 4007502)
SHARD, CHUNK = 8192, 256
PER = SHARD // CHUNK                     # 32 chunks per shard side
N_SR, N_SC = math.ceil(SHAPE[0] / SHARD), math.ceil(SHAPE[1] / SHARD)
IDX_BYTES = PER * PER * 16 + 4           # (offset, nbytes) uint64 pairs + crc32c
ABSENT = np.iinfo(np.uint64).max

OLD, NEW = (1, 4), (7, 16)
AMBIG = (5, 6, 17, 18, 19, 20)
BLOCK_DEG = 20.0

OUT_DIR = project_data_dir("wsf")
INDEX_PATH = OUT_DIR / "wsf_chunk_index.parquet"


def store():
    from obstore.store import S3Store
    return S3Store(BUCKET, prefix=PREFIX, region="us-west-2", skip_signature=True)


def block_id(lon: float, lat: float, size: float = BLOCK_DEG) -> str:
    """Same string as ``extract_embeddings_gee.block_id``."""
    return f"x{math.floor(lon / size) * size:+07.1f}_y{math.floor(lat / size) * size:+06.1f}"


# --------------------------------------------------------------------- index
async def _read_index(st, sr, sc, sem):
    import obstore
    async with sem:
        try:
            res = await obstore.get_async(st, f"c/{sr}/{sc}",
                                          options={"range": {"suffix": IDX_BYTES}})
            buf = bytes(await res.bytes_async())
        except FileNotFoundError:
            return sr, sc, None
    idx = np.frombuffer(buf[:-4], dtype="<u8").reshape(PER * PER, 2)
    return sr, sc, idx


async def build_index(concurrency: int) -> pd.DataFrame:
    st = store()
    sem = asyncio.Semaphore(concurrency)
    jobs = [_read_index(st, r, c, sem) for r in range(N_SR) for c in range(N_SC)]
    rows, t0, done = [], time.time(), 0
    for fut in asyncio.as_completed(jobs):
        sr, sc, idx = await fut
        done += 1
        if done % 5000 == 0:
            print(f"  {done}/{len(jobs)} shards, {time.time() - t0:.0f}s", flush=True)
        if idx is None:
            continue
        present = idx[:, 0] != ABSENT
        k = np.flatnonzero(present)
        rows.append(pd.DataFrame({
            "sr": np.int16(sr), "sc": np.int16(sc),
            "ci": (k // PER).astype("int8"), "cj": (k % PER).astype("int8"),
            "offset": idx[k, 0].astype("int64"), "nbytes": idx[k, 1].astype("int32")}))
    df = pd.concat(rows, ignore_index=True)
    # chunk centre, for allocation
    r = df.sr.astype(int) * SHARD + df.ci.astype(int) * CHUNK + CHUNK / 2
    c = df.sc.astype(int) * SHARD + df.cj.astype(int) * CHUNK + CHUNK / 2
    df["lat"] = (Y0 - r * DEG).astype("float32")
    df["lon"] = (X0 + c * DEG).astype("float32")
    print(f"index: {len(df):,} chunks present in "
          f"{df.groupby(['sr', 'sc']).ngroups:,} shards, {time.time() - t0:.0f}s")
    return df


# ---------------------------------------------------------------------- draw
async def _read_chunk(st, row, sem):
    import numcodecs
    import obstore
    async with sem:
        res = await obstore.get_range_async(st, f"c/{int(row.sr)}/{int(row.sc)}",
                                            start=int(row.offset),
                                            end=int(row.offset) + int(row.nbytes))
    raw = numcodecs.Blosc().decode(bytes(res))
    return np.frombuffer(raw, dtype="int8").reshape(CHUNK, CHUNK)


def cells_in_chunk(a: np.ndarray, row, margin: int = 6, kind: str = "new",
                   min_box_new: float = 0.5, max_box_old: float = 1.0) -> pd.DataFrame:
    """Score every S2 cell inside one chunk; return the accepted cells.

    ``kind="new"``: became built-up (the onset pool). ``kind="old"``: built by
    2018-01 -- read as stable built-up, since WSF cannot record removal -- with
    the mirror-image rule: the cell majority OLD with no NEW pixel, the 30 m
    neighbourhood majority OLD with <= 25% NEW or ambiguous.

    WSF pixels within ``margin`` of the chunk edge only contribute to their
    neighbours' statistics; cells are emitted from the interior so every
    accepted cell has its full 30 m neighbourhood inside the chunk.
    """
    from pyproj import Transformer
    from label_cell import CELL_M, utm_epsg

    r0 = int(row.sr) * SHARD + int(row.ci) * CHUNK
    c0 = int(row.sc) * SHARD + int(row.cj) * CHUNK
    rr, cc = np.mgrid[0:CHUNK, 0:CHUNK]
    lat = Y0 - (r0 + rr + 0.5) * DEG
    lon = X0 + (c0 + cc + 0.5) * DEG
    epsg = utm_epsg(float(row.lon), float(row.lat))
    x, y = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform(
        lon.ravel(), lat.ravel())
    ix = np.floor(x / CELL_M).astype("int64")
    iy = np.floor(y / CELL_M).astype("int64")
    v = a.ravel().astype("int16")
    interior = ((rr >= margin) & (rr < CHUNK - margin)
                & (cc >= margin) & (cc < CHUNK - margin)).ravel()
    df = pd.DataFrame({"ix": ix, "iy": iy, "n": 1,
                       "old": (v >= OLD[0]) & (v <= OLD[1]),
                       "new": (v >= NEW[0]) & (v <= NEW[1]),
                       "amb": np.isin(v, AMBIG),
                       "v": np.where((v >= NEW[0]) & (v <= NEW[1]), v, np.nan),
                       "interior": interior})
    g = df.groupby(["ix", "iy"]).agg(n=("n", "sum"), old=("old", "sum"), new=("new", "sum"),
                                     amb=("amb", "sum"), v=("v", "median"),
                                     interior=("interior", "all"))
    if kind == "new":
        cand = g[(g.new / g.n > 0.5) & (g.old == 0) & g.interior]
    else:
        cand = g[(g.old / g.n > 0.5) & (g.new == 0) & g.interior]
    if cand.empty:
        return cand.reset_index()
    # 3x3-cell neighbourhood sums
    sums = g[["n", "new", "amb", "old"]]
    box = sum(sums.reindex(pd.MultiIndex.from_arrays(
        [cand.index.get_level_values(0) + dx, cand.index.get_level_values(1) + dy])
    ).fillna(0).to_numpy() for dx in (-1, 0, 1) for dy in (-1, 0, 1))
    cand = cand.assign(box_n=box[:, 0], box_new=box[:, 1] / box[:, 0],
                       box_amb=box[:, 2] / box[:, 0], box_old=box[:, 3] / box[:, 0])
    if kind == "new":
        # max_box_old: W6 -- old built-up in the 30 m halo predicts WSF "catching up"
        # on an existing edge (31% read as built in 2018 at 0, 46-71% above).
        cand = cand[(cand.box_new > min_box_new) & (cand.box_amb <= 0.25)
                    & (cand.box_old <= max_box_old)].reset_index()
    else:
        cand = cand[(cand.box_old > 0.5)
                    & (cand.box_new + cand.box_amb <= 0.25)].reset_index()
    if cand.empty:
        return cand
    inv = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    clon, clat = inv.transform((cand.ix + 0.5) * CELL_M, (cand.iy + 0.5) * CELL_M)
    # a chunk straddling a zone edge: keep only cells whose own zone is `epsg`
    own = np.array([utm_epsg(lo, la) == epsg for lo, la in zip(clon, clat)])
    built = (v > 0).mean()
    return cand.assign(lon=clon, lat=clat, epsg=epsg, x0=cand.ix * CELL_M,
                       y0=cand.iy * CELL_M, onset=cand.v, chunk_built=built,
                       chunk_old=(df.old.mean()), chunk_new=df.new.mean())[own]


def thin(cells: pd.DataFrame, k: int, min_sep: float, rng) -> pd.DataFrame:
    """Up to ``k`` cells, greedily, >= ``min_sep`` metres apart (same UTM zone)."""
    order = rng.permutation(len(cells))
    keep = []
    for i in order:
        xy = cells.iloc[i][["x0", "y0"]].to_numpy(dtype=float)
        if all(np.hypot(*(xy - cells.iloc[j][["x0", "y0"]].to_numpy(dtype=float))) >= min_sep
               for j in keep):
            keep.append(i)
            if len(keep) == k:
                break
    return cells.iloc[keep]


async def draw(n_cells: int, per_chunk: int, min_sep: float, min_bytes: int,
               seed: int, concurrency: int, kind: str = "new",
               min_box_new: float = 0.5, max_box_old: float = 1.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.read_parquet(INDEX_PATH)
    idx = idx[(idx.nbytes >= min_bytes) & (idx.lat < 78) & (idx.lat > -60)].copy()
    idx["block_id"] = [block_id(lo, la) for lo, la in zip(idx.lon, idx.lat)]
    w = np.sqrt(idx.groupby("block_id").nbytes.sum().astype(float))
    quota = (w / w.sum() * n_cells).round().astype(int)
    quota = quota[quota > 0]
    print(f"{len(idx):,} candidate chunks in {len(quota)} blocks; "
          f"quota max {quota.max()}, median {int(quota.median())}", flush=True)

    st, sem = store(), asyncio.Semaphore(concurrency)
    out, tried = [], 0
    for b, q in quota.sort_values(ascending=False).items():
        pool = idx[idx.block_id == b]
        p = pool.nbytes.to_numpy(dtype=float)
        order = rng.choice(len(pool), size=len(pool), replace=False, p=p / p.sum())
        got, pos = [], 0
        # read in waves sized to the remaining need; stop at the quota or after
        # 6x the chunks the quota would need at full yield
        cap = min(len(pool), max(6 * math.ceil(q / per_chunk), 12))
        while sum(len(g) for g in got) < q and pos < cap:
            need = q - sum(len(g) for g in got)
            wave = order[pos:min(cap, pos + max(2 * math.ceil(need / per_chunk), 4))]
            pos += len(wave)
            # itertuples, not iloc: a mixed-dtype row Series upcasts the byte
            # offsets to float and the range read lands mid-chunk
            rows = list(pool.iloc[wave].itertuples())
            arrs = await asyncio.gather(*[_read_chunk(st, r, sem) for r in rows])
            tried += len(rows)
            for r, a in zip(rows, arrs):
                c = cells_in_chunk(a, r, kind=kind, min_box_new=min_box_new,
                                   max_box_old=max_box_old)
                if len(c):
                    c = thin(c, per_chunk, min_sep, rng)
                    got.append(c.assign(block_id=b, chunk=f"{r.sr}_{r.sc}_{r.ci}_{r.cj}",
                                        chunk_nbytes=int(r.nbytes)))
        cells = pd.concat(got, ignore_index=True).head(q) if got else pd.DataFrame()
        out.append(cells)
        print(f"  {b}: {len(cells)}/{q} cells from {pos} chunks", flush=True)
    res = pd.concat(out, ignore_index=True)
    # seed in the id from s1 on, so two draws can share a frame without colliding
    stem = f"wsf{'' if kind == 'new' else 'old'}" + (f"_s{seed}" if seed else "")
    res["pid"] = [f"{stem}_{i:05d}" for i in range(len(res))]
    res["kind"] = kind
    print(f"drew {len(res)} cells from {tried} chunks read")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["index", "draw"])
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--cells", type=int, default=1400)
    ap.add_argument("--per-chunk", type=int, default=4)
    ap.add_argument("--min-sep", type=float, default=200.0)
    ap.add_argument("--min-bytes", type=int, default=400,
                    help="skip chunks whose compressed size says there is next to no built-up")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-box-new", type=float, default=0.5,
                    help="onset: min NEW share of the 30 m neighbourhood (W6 pure: 0.678)")
    ap.add_argument("--max-box-old", type=float, default=1.0,
                    help="onset: max OLD share of the 30 m neighbourhood (W6: 0.0)")
    ap.add_argument("--kind", choices=["new", "old"], default="new",
                    help="new = became built-up 2019-24; old = built by 2018, read as stable")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage == "index":
        df = asyncio.run(build_index(args.concurrency))
        assert not INDEX_PATH.exists(), f"{INDEX_PATH} exists; write a new name (CIFS)"
        df.to_parquet(INDEX_PATH)
        print(f"wrote {INDEX_PATH}")
    else:
        tag = f"s{args.seed}" if args.kind == "new" else f"old_s{args.seed}"
        out = args.output or OUT_DIR / f"wsf_pool_cells_{tag}.parquet"
        assert not out.exists(), f"{out} exists; write a new name (CIFS)"
        res = asyncio.run(draw(args.cells, args.per_chunk, args.min_sep, args.min_bytes,
                               args.seed, min(args.concurrency, 32), args.kind,
                               args.min_box_new, args.max_box_old))
        res.to_parquet(out)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
