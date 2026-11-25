"""AlphaEarth embeddings at scattered points, read from Source Cooperative with aef_loader_plus.

The base table (`embeddings_habloss_recover.parquet`) was pulled from Earth
Engine with ``Reducer.first()`` at 10 m, i.e. the single pixel that contains the
point. This module reads the same pixel out of the same product as it is
published on Source Cooperative (``tge-labs/aef``, int8 COGs), so a pool can be
built without Earth Engine. ``--check`` re-reads base plots and compares them to
the table; nothing built here should be trusted until that comes back exact.

Cost model: the COGs are band-separate with 1024x1024 blocks, so one pixel
costs 64 block reads. Points are therefore grouped by tile and read
concurrently, and a sampler that keeps several points per ~10 km block pays
for the block once. aef_loader_plus does the async I/O (obstore) and the
native-block chunking; the dequantisation is its LUT.

Output columns match the base table: ``A00_2018 .. A63_2024`` and ``Axx_diff``
(2024 - 2018), plus whatever id columns the input carried.
"""
from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from aef_loader import AEFIndex, DataSource, VirtualTiffReader
from aef_loader.utils import dequantize_aef

YEARS = (2018, 2024)
MANIFEST_CACHE = Path.home() / ".cache" / "aef_manifests"


def _tile_for_points(index_gdf: pd.DataFrame, pts: pd.DataFrame, year: int) -> pd.Series:
    """Index row (by position) of the tile containing each point, per year.

    Tiles overlap at UTM zone seams; the tile whose zone matches the point's own
    UTM zone is preferred, which is how Earth Engine's mosaic resolves it too
    (each tile is valid only inside its zone).
    """
    import geopandas as gpd

    g = index_gdf[index_gdf.year == year]
    pt = gpd.GeoDataFrame(pts[["pid"]], geometry=gpd.points_from_xy(pts.lon, pts.lat),
                          crs="EPSG:4326")
    hit = gpd.sjoin(pt, g[["geom", "crs", "path"]].set_geometry("geom"),
                    predicate="within", how="left")
    from label_cell import utm_epsg      # MGRS zones: 32V and Svalbard exceptions
    p_ = pts.set_index("pid")
    zone = pd.Series([utm_epsg(lo, la) % 100 for lo, la in zip(p_.lon, p_.lat)], index=p_.index)
    hit["own_zone"] = [
        isinstance(c, str) and int(c[-2:]) == zone[p] for p, c in zip(hit["pid"], hit["crs"])]
    hit = hit.sort_values(["pid", "own_zone"], ascending=[True, False])
    return hit.drop_duplicates("pid").set_index("pid")["index_right"]


async def _read_tile(reader, tile_row, lons, lats, sem, window: int = 1):
    """One tile: open lazily at native blocks, gather the points' pixels."""
    from aef_loader.types import AEFTileInfo

    async with sem:
        info = AEFTileInfo(
            id=Path(tile_row.path).stem, path=tile_row.path, year=int(tile_row.year),
            bbox=(tile_row.wgs84_west, tile_row.wgs84_south,
                  tile_row.wgs84_east, tile_row.wgs84_north),
            crs_epsg=int(tile_row["crs"].split(":")[1]), utm_zone=tile_row.utm_zone,
            utm_bounds=(tile_row.utm_west, tile_row.utm_south,
                        tile_row.utm_east, tile_row.utm_north),
            source=DataSource.SOURCE_COOP)
        tree = await reader.open_tiles_by_zone([info], chunks=None)
        ds = next(iter(n.ds for n in tree.subtree if "embeddings" in n.ds))
        da = ds["embeddings"].isel(time=0) if "time" in ds["embeddings"].dims else ds["embeddings"]
        tf = Transformer.from_crs("EPSG:4326", tile_row["crs"], always_xy=True)
        x, y = tf.transform(np.asarray(lons), np.asarray(lats))
        xs, ys = da.x.values, da.y.values
        # containing pixel: coords are pixel centres on a regular grid
        dx, dy = xs[1] - xs[0], ys[1] - ys[0]
        ci = np.floor((x - (xs[0] - dx / 2)) / dx).astype(int)
        ri = np.floor((y - (ys[0] - dy / 2)) / dy).astype(int)
        if window > 1:
            # Spatial context: the k x k neighbourhood around the containing
            # pixel, summarised per band as (mean, std). Same native blocks as
            # the single pixel, so the I/O is nearly unchanged.
            import xarray as xr
            h = window // 2
            offs = [(a, b) for a in range(-h, h + 1) for b in range(-h, h + 1)]
            ci_ = np.clip(ci[:, None] + np.array([o[1] for o in offs])[None], 0, xs.size - 1)
            ri_ = np.clip(ri[:, None] + np.array([o[0] for o in offs])[None], 0, ys.size - 1)
            okw = (ci >= 0) & (ci < xs.size) & (ri >= 0) & (ri < ys.size)
            out = np.full((len(x), 2 * da.sizes["band"]), np.nan, dtype="float32")
            if okw.any():
                sel = da.isel(x=xr.DataArray(ci_[okw].ravel(), dims="p"),
                              y=xr.DataArray(ri_[okw].ravel(), dims="p"))
                raw = await asyncio.to_thread(lambda: sel.transpose("p", "band").values)
                v = dequantize_aef(raw).reshape(okw.sum(), len(offs), -1)
                out[okw] = np.concatenate([np.nanmean(v, 1), np.nanstd(v, 1)], axis=1)
            return out
        ok = (ci >= 0) & (ci < xs.size) & (ri >= 0) & (ri < ys.size)
        out = np.full((len(x), da.sizes["band"]), np.nan, dtype="float32")
        if ok.any():
            import xarray as xr
            sel = da.isel(x=xr.DataArray(ci[ok], dims="p"), y=xr.DataArray(ri[ok], dims="p"))
            raw = await asyncio.to_thread(lambda: sel.transpose("p", "band").values)
            out[ok] = dequantize_aef(raw)
        return out


async def extract(points: pd.DataFrame, years=YEARS, concurrency: int = 16,
                  window: int = 1) -> pd.DataFrame:
    """``points``: columns ``pid, lon, lat``. Returns pid + A##_<year> + A##_diff."""
    idx = AEFIndex(source=DataSource.SOURCE_COOP)
    await idx.download()
    gdf = idx.load()
    pts = points[["pid", "lon", "lat"]].reset_index(drop=True)
    sem = asyncio.Semaphore(concurrency)
    MANIFEST_CACHE.mkdir(parents=True, exist_ok=True)
    blocks = {}
    async with VirtualTiffReader(manifest_cache_dir=MANIFEST_CACHE) as reader:
        for year in years:
            tile_of = _tile_for_points(gdf, pts, year)
            vals = np.full((len(pts), 64 if window == 1 else 128), np.nan, dtype="float32")
            pos = pts.reset_index().set_index("pid")["index"]
            jobs, members = [], []
            for t, grp in tile_of.dropna().groupby(tile_of.dropna()):
                pids = grp.index.to_numpy()
                rows = pos[pids].to_numpy()
                jobs.append(_read_tile(reader, gdf.loc[int(t)], pts.lon.to_numpy()[rows],
                                       pts.lat.to_numpy()[rows], sem, window))
                members.append(rows)
            t0 = time.time()
            res = await asyncio.gather(*jobs)
            for rows, v in zip(members, res):
                vals[rows] = v
            print(f"{year}: {len(jobs)} tiles, {len(pts)} points, {time.time() - t0:.0f}s",
                  flush=True)
            blocks[year] = vals
    cols = {}
    if window > 1:
        # AM##_<year> neighbourhood mean, AS##_<year> std, AM##_diff mean change
        for b in range(64):
            for year in years:
                cols[f"AM{b:02d}_{year}"] = blocks[year][:, b]
                cols[f"AS{b:02d}_{year}"] = blocks[year][:, 64 + b]
            cols[f"AM{b:02d}_diff"] = blocks[years[1]][:, b] - blocks[years[0]][:, b]
        return pd.concat([pts, pd.DataFrame(cols)], axis=1)
    for b in range(64):
        for year in years:
            cols[f"A{b:02d}_{year}"] = blocks[year][:, b]
        cols[f"A{b:02d}_diff"] = blocks[years[1]][:, b] - blocks[years[0]][:, b]
    return pd.concat([pts, pd.DataFrame(cols)], axis=1)


def check(n: int, seed: int) -> None:
    """Re-read ``n`` base plots and compare with the Earth Engine table."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from model_zoo import DEFAULT_INPUT

    base = pd.read_parquet(DEFAULT_INPUT).sample(n, random_state=seed)
    got = asyncio.run(extract(base.rename(columns={"PLOTID": "pid"})[["pid", "lon", "lat"]]))
    cols = [c for c in got.columns if c.startswith("A") and not c.endswith("diff")]
    a = base.set_index("PLOTID")[cols].astype("float64")
    b = got.set_index("pid")[cols].astype("float64").loc[a.index]
    err = (a - b).abs().max(axis=1)
    print(f"max |EE - source.coop| per plot: exact {int((err < 1e-6).sum())}/{n}, "
          f"median {err.median():.4g}, worst {err.max():.4g}")
    print(err.sort_values().tail(5).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--points", type=Path, help="CSV/parquet with pid, lon, lat")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--check", type=int, default=0, help="parity test on N base plots")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=int, default=1,
                    help="k > 1: write k x k neighbourhood mean/std instead of the pixel")
    args = ap.parse_args()
    if args.check:
        check(args.check, args.seed)
        return
    pts = (pd.read_parquet(args.points) if args.points.suffix == ".parquet"
           else pd.read_csv(args.points))
    out = asyncio.run(extract(pts, concurrency=args.concurrency, window=args.window))
    out.to_parquet(args.output)
    print(f"wrote {args.output} ({len(out)} rows, "
          f"{int(out.filter(like='_2018').isna().any(axis=1).sum())} missing 2018)")


if __name__ == "__main__":
    main()
