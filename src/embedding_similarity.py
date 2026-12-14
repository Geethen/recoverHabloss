"""How much does each pixel of a target AOI look like a set of reference pixels?

User, 2026-11-19: the p0007 river-bed pixels (bare ground exposed by a moving
channel, read as Other) are a known error; does p0011's Other look like them?
A water layer cannot say -- JRC GSW holds 0-2% of either patch's problem pixels.

Reference = the pixels of ``--ref-map`` whose four-class code is in
``--ref-codes`` (default 0,1,3: everything not stable Nature). Each pixel is
represented in AlphaEarth, which is unit-norm per year, so a dot product is a
cosine similarity. Three representations, one band each:

  1 ``cat``  -- [2018 | 2024] / sqrt(2): the pixel's whole two-date state
  2 ``y18``  -- 2018 alone
  3 ``y24``  -- 2024 alone

and for each, two scores: the cosine to the reference **centroid** and the
**max** cosine to any single reference pixel (nearest neighbour; the centroid
blurs a mixed reference set). Written as a 6-band float32 GeoTIFF on exactly the
grid of ``infer_nature4.py`` (same ``aoi_geobox``), so it overlays the maps:

  <target>_sim_<ref>.tif   bands: cat_centroid, cat_max, y18_centroid, y18_max,
                                  y24_centroid, y24_max

To put a number on "close", it prints the same scores for the reference
patch's own **stable** pixels, i.e. what an unrelated pixel of the same scene
scores, alongside the target's per-class distribution.

    $G src/embedding_similarity.py --ref p0007 --ref-map <dir>/p0007_nature4.tif \
        --target p0011 --target-map <dir>/p0011_nature4.tif
"""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from aef_loader import AEFIndex, DataSource, VirtualTiffReader, aoi_geobox
from infer_cities import CITY_AOIS, load_year_embeddings
from infer_s2 import YEARS
from project_paths import project_data_dir

PATCHES = project_data_dir("patches") / "patches.parquet"


def bbox_of(name: str):
    if name in CITY_AOIS:
        return CITY_AOIS[name]
    from infer_nature4 import EXTRA_AOIS
    if name in EXTRA_AOIS:
        return EXTRA_AOIS[name]
    p = pd.read_parquet(PATCHES).set_index("patch_id")
    r = p.loc[name]
    return [float(r.west), float(r.south), float(r.east), float(r.north)]


async def embeddings(index, reader, name):
    bbox = bbox_of(name)
    probe = await index.query(bbox=bbox, years=YEARS[0])
    geobox = aoi_geobox(bbox, crs=f"EPSG:{probe[0].crs_epsg}", resolution=10.0,
                        bbox_crs="EPSG:4326")
    e = {y: await load_year_embeddings(index, reader, bbox, y, geobox) for y in YEARS}
    # (64, h, w) per year -> (n, 64)
    a, b = (e[y].reshape(e[y].shape[0], -1).T.astype("float32") for y in YEARS)
    return a, b, (geobox.shape.y, geobox.shape.x)


def reps(a, b):
    return {"cat": np.hstack([a, b]) / np.sqrt(2.0), "y18": a, "y24": b}


def scores(X, R, chunk=20000):
    """(centroid cosine, max cosine) of each row of X against reference rows R."""
    c = R.mean(0)
    c /= np.linalg.norm(c)
    cen = X @ c
    mx = np.full(len(X), np.nan, "float32")
    for i in range(0, len(X), chunk):
        mx[i:i + chunk] = (X[i:i + chunk] @ R.T).max(1)
    return cen, mx


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ref-map", type=Path, required=True)
    ap.add_argument("--ref-codes", default="0,1,3")
    ap.add_argument("--target", required=True)
    ap.add_argument("--target-map", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path)
    args = ap.parse_args()
    codes = [int(c) for c in args.ref_codes.split(",")]

    async def load():
        index = AEFIndex(source=DataSource.SOURCE_COOP)
        await index.download()
        index.load()
        async with VirtualTiffReader() as reader:
            return (await embeddings(index, reader, args.ref),
                    await embeddings(index, reader, args.target))
    (ra, rb, rshape), (ta, tb, tshape) = asyncio.run(load())

    rmap = rasterio.open(args.ref_map).read(1)
    assert rmap.shape == rshape, f"ref map {rmap.shape} is not the AEF grid {rshape}"
    with rasterio.open(args.target_map) as src:
        tmap = src.read(1)
        prof = src.profile
    assert tmap.shape == tshape, f"target map {tmap.shape} is not the AEF grid {tshape}"
    rm, tm = rmap.reshape(-1), tmap.reshape(-1)
    rvalid = np.isfinite(ra).all(1) & np.isfinite(rb).all(1)
    tvalid = np.isfinite(ta).all(1) & np.isfinite(tb).all(1)
    is_ref = rvalid & np.isin(rm, codes)
    ctrl = np.flatnonzero(rvalid & (rm == 2))
    ctrl = np.random.default_rng(0).choice(ctrl, min(len(ctrl), 50000), replace=False)
    print(f"reference: {is_ref.sum()} {args.ref} pixels with codes {codes}")

    R, T, C = reps(ra, rb), reps(np.nan_to_num(ta), np.nan_to_num(tb)), reps(ra, rb)
    names = {0: "loss", 1: "gain", 2: "stable", 3: "other"}
    bands, desc = [], []
    for k in ("cat", "y18", "y24"):
        Rk = R[k][is_ref]
        cen, mx = scores(T[k], Rk)
        cen[~tvalid] = np.nan
        mx[~tvalid] = np.nan
        ccen, cmx = scores(C[k][ctrl], Rk)
        bands += [cen, mx]
        desc += [f"{k}_centroid", f"{k}_max"]
        q = lambda v: " ".join(f"{np.nanpercentile(v, p):.3f}" for p in (10, 50, 90))  # noqa: E731
        print(f"\n[{k}] cosine, percentiles 10/50/90   (centroid | max)")
        print(f"  {args.ref} stable (control)   {q(ccen)} | {q(cmx)}")
        for c, n in names.items():
            sel = tvalid & (tm == c)
            if sel.sum():
                print(f"  {args.target} {n:7s} n={sel.sum():7d}  {q(cen[sel])} | {q(mx[sel])}")

    out_dir = args.out_dir or args.target_map.parent
    out = out_dir / f"{args.target}_sim_{args.ref}.tif"
    prof.update(count=len(bands), dtype="float32", nodata=np.nan, compress="deflate",
                tiled=True, photometric=None)
    prof.pop("photometric", None)
    with rasterio.open(out, "w", **prof) as dst:
        for i, (b, d) in enumerate(zip(bands, desc), 1):
            dst.write(b.reshape(tshape).astype("float32"), i)
            dst.set_band_description(i, d)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
