"""Europe's land take reference sample (Venter et al., NINA; Zenodo 17713897) as a pool.

The record ships two things. The ``land_take_vector`` polygons are a Dynamic
World product (2018 -> 2023 built-probability slope above a threshold, user's
accuracy 59%) with no pre-change class, the same family as the WSF onsets that
are closed negative. What is new is the **reference sample** in ``data.zip``:
9,786 stratified 10 m pixels interpreted on VHR imagery, each carrying the 2018
baseline cover (``baseline_land_use``), whether land take happened 2018-2023
(``r``) and its driver. Coordinates are encoded in ``PLOTID``
(``a8-188_47-551`` = lon 8.188, lat 47.551).

Mapping to the RECOVER legend (LUCAS typology; bare and grassland are Nature):

    r = nature loss,   baseline in NATURE_BASE        -> Nature -> Artificial
    r = cropland loss, baseline cropland              -> Cropland -> Artificial
    r = (buffer) nature stable, baseline in NATURE_BASE -> Nature -> Nature
    r = (buffer) crop/built stable, baseline cropland -> Cropland -> Cropland
                                       baseline built -> Artificial -> Artificial

Rows whose baseline disagrees with ``r`` (cropland loss on a "built" baseline,
uncertain, water) are dropped. "Stable" here means only *no land take*: logging
and Nature -> Cropland were never asked, so the stable rows are a weaker label
than the change rows and are kept as separate pool sources.

Stages (all write under ``data/external/eu_landtake/pool/``)::

    points  reference table -> points.parquet (snapped to the S2 10 m cell)
    aef     AlphaEarth 2018/2024 at the points (source.coop)
    score   deployed model read per group + AlphaEarth |diff| visibility
    pool    aef_eu_landtake.parquet, the nature4_pool input

    P=/home/geethen.singh/.pixi/envs/geo/bin/python
    $P src/probe_eu_landtake.py points aef score pool
"""
from __future__ import annotations

import argparse
import asyncio
import re
from pathlib import Path

import numpy as np
import pandas as pd

from project_paths import project_data_dir

D = project_data_dir() / "external" / "eu_landtake"
RAW = D / "unz_data" / "data"
OUT = D / "pool"
NATURE_BASE = {"bareland", "forest", "grassland/wetland", "shrubland"}
_PID = re.compile(r"^a(-?\d+)-(\d+)_(-?\d+)-(\d+)$")


def _lonlat(pid: str) -> tuple[float, float]:
    m = _PID.match(pid)
    return float(f"{m[1]}.{m[2]}"), float(f"{m[3]}.{m[4]}")


def group_of(r: str, base: str) -> str | None:
    if r == "nature loss" and base in NATURE_BASE:
        return "N->A"
    if r == "cropland loss" and base == "cropland":
        return "C->A"
    if r.endswith("nature stable") and base in NATURE_BASE:
        return "N->N"
    if r.endswith("crop/built stable") and base == "cropland":
        return "C->C"
    if r.endswith("crop/built stable") and base == "built":
        return "A->A"
    return None


TRANS = {"N->A": ("Nature", "Artificial"), "C->A": ("Cropland", "Artificial"),
         "N->N": ("Nature", "Nature"), "C->C": ("Cropland", "Cropland"),
         "A->A": ("Artificial", "Artificial")}


def points() -> pd.DataFrame:
    """One row per reference pixel, at the centre of its snapped S2 10 m cell.

    Repeat readings (314 PLOTIDs read 2-5 times) take the last reading, which
    is the expert recheck where one happened; ``r`` itself is the cleaned
    published label and wins over any single reading."""
    from pyproj import Transformer
    from label_cell import cell
    from wsf_pool import block_id
    r = pd.read_csv(RAW / "samples_labelled_countries.csv")
    f = pd.read_csv(RAW / "From_samplers" / "reference_samples_clean.csv")
    f = f.drop_duplicates("PLOTID", keep="last")
    df = r.merge(f[["PLOTID", "baseline_land_use", "change_type", "confidence"]],
                 on="PLOTID", how="left")
    df["group"] = [group_of(a, b) for a, b in zip(df.r, df.baseline_land_use.fillna(""))]
    print(f"{len(df):,} reference pixels; dropped {df.group.isna().sum()} whose "
          f"baseline disagrees with r")
    df = df[df.group.notna()].reset_index(drop=True)
    lon, lat = [], []
    for pid in df.PLOTID:
        lo, la = _lonlat(pid)
        c = cell(lo, la)
        inv = Transformer.from_crs(f"EPSG:{c['epsg']}", "EPSG:4326", always_xy=True)
        x, y = inv.transform(c["x0"] + 5.0, c["y0"] + 5.0)
        lon.append(x)
        lat.append(y)
    df["lon"], df["lat"] = lon, lat
    df["pid"] = [f"lt{i:05d}" for i in range(len(df))]
    df["block_id"] = [block_id(lo, la) for lo, la in zip(df.lon, df.lat)]
    df["lc_2018"] = [TRANS[g][0] for g in df.group]
    df["lc_2024"] = [TRANS[g][1] for g in df.group]
    df = df.rename(columns={"PLOTID": "ref_plotid"})
    return df


def score(pts: pd.DataFrame, aef: pd.DataFrame, recipe: str, seeds: int) -> pd.DataFrame:
    from probe_tyukavina import score as ty_score
    return ty_score(pts, aef, recipe, seeds)


def report(df: pd.DataFrame) -> None:
    """What the deployed model already says at each group, and whether the
    change is visible in AlphaEarth at all (the LUCAS-panel lesson: median
    |diff| at RECOVER change plots is 0.54-0.62, at stable plots ~0.29)."""
    pd.set_option("display.width", 200)
    want = {g: f"{a} -> {b}" for g, (a, b) in TRANS.items()}
    dcols = [c for c in df.columns if re.fullmatch(r"A\d\d_diff", c)]
    df = df.assign(absdiff=np.linalg.norm(df[dcols].astype("float64").to_numpy(), axis=1),
                   from_=df.coarse3.str.split(" -> ").str[0],
                   to_=df.coarse3.str.split(" -> ").str[1])
    rows = []
    for g, s in df.groupby("group"):
        a, b = TRANS[g]
        rows.append(dict(group=g, cells=len(s), read_as_label=(s.coarse3 == want[g]).mean(),
                         read_as_change=(s.from_ != s.to_).mean(),
                         start_ok=(s.from_ == a).mean(), end_ok=(s.to_ == b).mean(),
                         absdiff_med=s.absdiff.median()))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\ncoarse3 reads, shares within group:")
    print(pd.crosstab(df.group, df.coarse3, normalize="index").round(3).to_string())
    ch = df[df.group.isin(["N->A", "C->A"])]
    print("\nN->A / C->A by driver (read as label, |diff| median):")
    print(ch.assign(hit=ch.coarse3 == ch.group.map(want)).groupby(["group", "change_type"])
          .agg(cells=("pid", "size"), hit=("hit", "mean"), absdiff=("absdiff", "median"))
          .round(3).to_string())


def build_pool(pts: pd.DataFrame, aef: pd.DataFrame) -> pd.DataFrame:
    acols = [c for c in aef.columns if re.fullmatch(r"A\d\d_(2018|2024|diff)", c)]
    df = pts.merge(aef[["pid"] + acols], on="pid", how="inner")
    ok = np.isfinite(df[acols].astype("float64").to_numpy()).all(1)
    df = df[ok].reset_index(drop=True)
    df["PLOTID"] = "lt_" + df.pid
    df["source"] = "eulandtake_" + df.group.str.replace("->", "", regex=False)
    df["conf_high"] = df.confidence.eq("very certain")
    return df[["PLOTID", "lon", "lat", "lc_2018", "lc_2024", "source", "block_id",
               "group", "country", "change_type", "confidence", "conf_high",
               "ref_plotid"] + acols]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+", choices=["points", "aef", "score", "pool"])
    ap.add_argument("--recipe", default="s2off_centre_m3s3_bf")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--concurrency", type=int, default=16)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pts_p, aef_p = OUT / "points.parquet", OUT / "points_aef.parquet"
    if "points" in a.stages:
        pts = points()
        pts.to_parquet(pts_p)
        print(pts.groupby("group").agg(cells=("pid", "size"),
                                       blocks=("block_id", "nunique")).to_string())
    if "aef" in a.stages:
        from aef_points_sourcecoop import extract
        pts = pd.read_parquet(pts_p)
        aef = asyncio.run(extract(pts[["pid", "lon", "lat"]], concurrency=a.concurrency))
        aef.to_parquet(aef_p)
        print(f"AlphaEarth for {len(aef):,} / {len(pts):,} cells")
    if "score" in a.stages:
        df = score(pd.read_parquet(pts_p), pd.read_parquet(aef_p), a.recipe, a.seeds)
        df.to_parquet(OUT / f"points_scored__{a.recipe}.parquet")
        report(df)
    if "pool" in a.stages:
        pool = build_pool(pd.read_parquet(pts_p), pd.read_parquet(aef_p))
        pool.to_parquet(OUT / "aef_eu_landtake.parquet")
        print(pool.source.value_counts().to_string())


if __name__ == "__main__":
    main()
