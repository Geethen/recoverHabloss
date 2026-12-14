"""Does the deployed model already see Tyukavina et al. (2026) 2018 loss as change?

Zenodo 17652509 (Science 10.1126/science.adz9042): 439 5 km blocks with 2018
tree-cover loss mapped at ~2.8 m (EPSG:4326, 2.5e-5 deg) and attributed to a
driver judged on three years of post-loss imagery. Pixel values 1-6 are a
*per-block* index into the Drivers sheet (InitialTreeCoverX /
DisturbanceTypeX / DriverX), not a global code.

The cheap test before costing a pool (the WSF W3 read, done first this time):
sample ~10 m cells that one driver covers, read AlphaEarth 2018/2024 at them
from source.coop, and ask the deployed ensemble what it calls them. If the
onset drivers (settlement, cropland, ...) come back mostly as stable classes --
in particular as already Artificial/Cropland in 2018 -- the 2018 endpoint is
contaminated (loss happens *during* 2018, inside the annual embedding) and an
automatic onset pool teaches the wrong thing, as WSF's did. The hard-negative
drivers (clearcut, fire, windthrow) are read the other way: how often does the
deployed model call a loss that is NOT land-cover change "change"?

Stages (each caches to --dir, so the network step runs once):
  sample  -> points.parquet   cells, one row per sampled ~10 m cell
  aef     -> points_aef.parquet
  score   -> points_scored.parquet + printed tables

Needs openpyxl for the xlsx (not in the geo env; put it on PYTHONPATH).
"""
from __future__ import annotations

import argparse
import asyncio
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))

DEFAULT_DIR = (Path(__file__).resolve().parents[1] / "data" / "external"
               / "tyukavina2025_drivers")
XLSX = "Sampling_design_info_and_block-level_driver_proportions_and_labels.xlsx"

#: Driver -> what a RECOVER labeller would call 2018 -> 2024 under the LUCAS
#: typology we follow: pasture is grassland (LUCAS E) and so Nature, which makes
#: forest -> pasture a stable `Nature -> Nature` (kept as its own group);
#: oil palm and other non-timber tree crops are permanent crops (LUCAS B) and so
#: Cropland; timber plantations are woodland (LUCAS C). Shifting agriculture
#: etc. are outcome-unknown by 2024 and not sampled.
GROUP = {
    "Settlement": "N->A", "Commercial construction": "N->A", "Road": "N->A",
    "Mining": "N->A", "Energy infrastructure": "N->A",
    "Cropland": "N->C", "Palm plantation": "N->C tree crop",
    "Non-timber tree plantation": "N->C tree crop",
    "Pasture": "N->N pasture",
    "Forestry/Clearcut": "N->N hard neg", "Timber tree plantation": "N->N hard neg",
    "Selective logging": "N->N hard neg", "Fire": "N->N hard neg",
    "Insects": "N->N hard neg", "Hurricanes/Windfalls": "N->N hard neg",
    "Flood natural incl. river meandering": "N->N hard neg",
}
#: Cells per (block, driver index), by group. The onset groups are the question,
#: so they are sampled harder; blocks, not cells, are the independent unit.
PER_BLOCK = {"N->A": 40, "N->C": 15, "N->C tree crop": 15, "N->N pasture": 15,
             "N->N hard neg": 10}


def drivers_sheet(d: Path) -> pd.DataFrame:
    return pd.read_excel(d / XLSX, sheet_name="Drivers")


def sample(d: Path, seed: int) -> pd.DataFrame:
    """Pure ~10 m cells: a 4 x kx window of 2.8 m pixels all one driver index.

    kx widens with latitude so the window stays ~10-11 m on the ground. Purity
    1.0 is deliberate: a mixed cell's AlphaEarth pixel is a mixture, and the
    question is what the model calls an unambiguous one.
    """
    rng = np.random.default_rng(seed)
    sheet = drivers_sheet(d).set_index("BlockID")
    rows = []
    for f in sorted((d / "tifs").rglob("*.tif")):
        bid = int(f.stem)
        meta = sheet.loc[bid]
        with rasterio.open(f) as r:
            a = r.read(1)
            tr = r.transform
            lat0 = (r.bounds.top + r.bounds.bottom) / 2
        a = np.where((a > 6) | ~np.isfinite(a), 0, a).astype(np.int8)
        ky, kx = 4, max(1, round(4 / math.cos(math.radians(lat0))))
        H, W = a.shape[0] // ky * ky, a.shape[1] // kx * kx
        win = a[:H, :W].reshape(H // ky, ky, W // kx, kx)
        lo, hi = win.min(axis=(1, 3)), win.max(axis=(1, 3))
        for x in range(1, 7):
            drv = meta.get(f"Driver{x}")
            grp = GROUP.get(drv) if isinstance(drv, str) else None
            if grp is None:
                continue
            ii, jj = np.nonzero((lo == x) & (hi == x))
            if len(ii) == 0:
                continue
            k = min(PER_BLOCK[grp], len(ii))
            pick = rng.choice(len(ii), k, replace=False)
            for i, j in zip(ii[pick], jj[pick]):
                # Window centre in pixel space -> lon/lat via the affine.
                lon, lat = tr * ((j + 0.5) * kx, (i + 0.5) * ky)
                rows.append(dict(
                    block=bid, idx=x, driver=drv, group=grp,
                    cover=meta.get(f"InitialTreeCover{x}"),
                    disturbance=meta.get(f"DisturbanceType{x}"),
                    conf=meta.get(f"Driver{x}conf"),
                    region=meta["Region"], country=meta["Country"],
                    map_conf=meta["Map_confidence"], lon=lon, lat=lat))
    pts = pd.DataFrame(rows)
    pts.insert(0, "pid", [f"ty{i:06d}" for i in range(len(pts))])
    return pts


def score(pts: pd.DataFrame, aef: pd.DataFrame, recipe: str, seeds: int) -> pd.DataFrame:
    import infer_s2
    from infer_s2 import fit_models, predict

    s2_path = infer_s2.project_data_dir("embeddings",
                                        "s2_features_habloss_recover_10m.parquet")
    models, aef_cols, *_ = fit_models(
        s2_path, 0, [recipe], seeds,
        infer_s2.project_data_dir("models", "s2_ensembles"), True)
    entry = models[recipe]
    cols = list(entry["models"][0].aef_columns)
    df = pts.merge(aef, on="pid", how="inner")
    X = df[cols].astype("float64").to_numpy()
    ok = np.isfinite(X).all(1)
    df, X = df[ok].reset_index(drop=True), X[ok]
    views, classes, fine_classes = predict(
        entry, np.ascontiguousarray(X.T.astype("float32")),
        np.zeros((len(df), 0), "float32"), np.zeros(len(df), bool),
        200_000, 0)
    merged, fine = views["on"]
    df["merged2"] = np.asarray(classes)[merged.argmax(1)]
    df["coarse3"] = np.asarray(fine_classes)[fine.argmax(1)]
    for k, c in enumerate(fine_classes):
        df[f"p_{c}"] = fine[:, k]
    print(f"scored {len(df):,} cells ({(~ok).sum()} without AlphaEarth) "
          f"with {recipe} x{seeds}")
    return df


def report(df: pd.DataFrame) -> None:
    pd.set_option("display.width", 200)
    df = df.assign(from_=df.coarse3.str.split(" -> ").str[0],
                   to_=df.coarse3.str.split(" -> ").str[1],
                   change=df.coarse3.str.split(" -> ").str[0]
                   != df.coarse3.str.split(" -> ").str[1])
    # Shares are taken per block, then averaged over blocks: cells in one block
    # are not independent, and a cell-weighted mean is one big mine's opinion.
    out = []
    for grp, g in df.groupby("group"):
        tgt = {"N->A": "Artificial", "N->C": "Cropland",
               "N->C tree crop": "Cropland", "N->N pasture": "Nature",
               "N->N hard neg": "Nature"}[grp]
        want = {"N->A": "Nature -> Artificial", "N->C": "Nature -> Cropland",
                "N->C tree crop": "Nature -> Cropland",
                "N->N pasture": "Nature -> Nature",
                "N->N hard neg": "Nature -> Nature"}[grp]
        bb = g.groupby("block").agg(
            hit=("coarse3", lambda s: (s == want).mean()),
            change=("change", "mean"),
            start_as_target=("from_", lambda s: (s == tgt).mean()
                             if tgt != "Nature" else np.nan),
            end_as_target=("to_", lambda s: (s == tgt).mean()))
        out.append(dict(group=grp, cells=len(g), blocks=g.block.nunique(),
                        read_as_label=bb.hit.mean(), read_as_change=bb.change.mean(),
                        **{"2018_already_target": bb.start_as_target.mean(),
                           "2024_is_target": bb.end_as_target.mean()}))
    print("\nBlock-averaged shares (each block weighted equally):")
    print(pd.DataFrame(out).round(3).to_string(index=False))
    print("\ncoarse3 reads, cell shares within group:")
    print(pd.crosstab(df.group, df.coarse3, normalize="index").round(3).to_string())
    print("\nonset drivers, by driver:")
    on = df[df.group.isin(["N->A", "N->C", "N->C tree crop"])]
    print(pd.crosstab([on.group, on.driver], on.coarse3, normalize="index")
          .round(2).to_string())
    print("\nhard negatives, read-as-change by driver (cell share, blocks):")
    hn = df[df.group == "N->N hard neg"]
    print(hn.groupby("driver").agg(cells=("pid", "size"), blocks=("block", "nunique"),
                                   change=("change", "mean")).round(3).to_string())
    eu = hn[hn.region == "EUR"]
    if len(eu):
        print(f"\nEurope hard negatives: {len(eu)} cells / {eu.block.nunique()} "
              f"blocks, read as change {eu.change.mean():.3f}")
        print(eu.groupby("country").agg(cells=("pid", "size"),
                                        change=("change", "mean")).round(3).to_string())


async def wsf_at(pts: pd.DataFrame, concurrency: int = 32) -> pd.DataFrame:
    """WSF Tracker first-built epoch at each cell and its 3x3 WSF neighbourhood.

    WSF pixels are 8.98e-5 deg (~10 m at the equator, ~5 m wide at 60 N), so
    the 3x3 window spans the ~10 m cell plus the ~1 px registration slack
    WSF_POOL uses. Epochs (`wsf_pool`): 1-4 built by 2018-01, 5-6 first seen
    in 2018, 7-17 first seen 2019-01 .. 2024-07, 0 never. A chunk absent from
    the shard index holds no built-up at all.
    """
    import wsf_pool as W
    # Plain ints out of itertuples: a row Series upcasts the byte offsets to
    # float (wsf_pool.draw's note), and the range read lands mid-chunk.
    idx = {(int(t.sr), int(t.sc), int(t.ci), int(t.cj)): (int(t.offset), int(t.nbytes))
           for t in pd.read_parquet(W.INDEX_PATH, columns=["sr", "sc", "ci", "cj", "offset",
                                                            "nbytes"]).itertuples()}
    r = np.floor((W.Y0 - pts.lat.to_numpy()) / W.DEG).astype(int)
    c = np.floor((pts.lon.to_numpy() - W.X0) / W.DEG).astype(int)
    keys = {}
    for k, (rr, cc) in enumerate(zip(r, c)):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                R, C = rr + dr, cc + dc
                key = (R // W.SHARD, C // W.SHARD, (R % W.SHARD) // W.CHUNK,
                       (C % W.SHARD) // W.CHUNK)
                keys.setdefault(key, None)
    st, sem = W.store(), asyncio.Semaphore(concurrency)

    async def one(key):
        if key not in idx:
            return key, None
        from types import SimpleNamespace
        row = SimpleNamespace(sr=key[0], sc=key[1], offset=idx[key][0], nbytes=idx[key][1])
        return key, await W._read_chunk(st, row, sem)

    for key, arr in await asyncio.gather(*(one(k) for k in keys)):
        keys[key] = arr

    def val(R, C):
        a = keys[(R // W.SHARD, C // W.SHARD, (R % W.SHARD) // W.CHUNK,
                  (C % W.SHARD) // W.CHUNK)]
        return 0 if a is None else int(a[(R % W.SHARD) % W.CHUNK, (C % W.SHARD) % W.CHUNK])

    out = []
    for rr, cc in zip(r, c):
        win = np.array([val(rr + dr, cc + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)])
        out.append(dict(wsf_centre=win[4],
                        wsf_old=float(((win >= 1) & (win <= 4)).mean()),
                        wsf_y2018=float(((win >= 5) & (win <= 6)).mean()),
                        wsf_new=float(((win >= 7) & (win <= 17)).mean()),
                        wsf_built24=float(((win >= 1) & (win <= 17)).mean())))
    w = pd.DataFrame(out, index=pts.index)
    # One verdict per cell, majority of the window: OLD wins if any third of
    # the window was built before 2018 (WSF catch-up at an existing edge reads
    # exactly like an onset otherwise).
    w["wsf_verdict"] = np.select(
        [w.wsf_old >= 1 / 3, w.wsf_new + w.wsf_y2018 >= 0.5, w.wsf_built24 > 0],
        ["built_by_2018", "became_built", "partly_built"], "not_built_2024")
    print(f"WSF: {len(keys)} chunks for {len(pts)} cells "
          f"({sum(v is None for v in keys.values())} absent = no built-up)")
    return pd.concat([pts, w], axis=1)


def build_pool(scored: pd.DataFrame) -> pd.DataFrame:
    """The training pool, one row per cell, labelled under the LUCAS typology.

    * ``Nature -> Artificial``: settlement / commercial-construction cells that
      the WSF Tracker independently sees become built 2019-01 .. 2024-07
      (``wsf_verdict == "became_built"``). Roads, mining and energy are not in
      WSF's remit (it maps settlement), so WSF cannot confirm them and they are
      left out rather than taken on the driver label alone.
    * ``Nature -> Nature``: forest -> pasture (pasture is LUCAS E grassland).

    Points are moved to the centre of their snapped Sentinel-2 10 m cell
    (`label_cell`), the unit every other pool and the campaign use, so the
    AlphaEarth pixel and the S2 window are the same cell.
    """
    from pyproj import Transformer
    from label_cell import cell
    from wsf_pool import block_id
    na = scored[(scored.group == "N->A") & (scored.wsf_verdict == "became_built")
                & scored.driver.isin(["Settlement", "Commercial construction"])]
    pa = scored[scored.group == "N->N pasture"]
    pool = pd.concat([na.assign(lc_2018="Nature", lc_2024="Artificial",
                                source="tyukavina_na_wsf"),
                      pa.assign(lc_2018="Nature", lc_2024="Nature",
                                source="tyukavina_pasture")], ignore_index=True)
    lon, lat = [], []
    for lo, la in zip(pool.lon, pool.lat):
        c = cell(lo, la)
        inv = Transformer.from_crs(f"EPSG:{c['epsg']}", "EPSG:4326", always_xy=True)
        x, y = inv.transform(c["x0"] + 5.0, c["y0"] + 5.0)
        lon.append(x)
        lat.append(y)
    pool["lon"], pool["lat"] = lon, lat
    pool["PLOTID"] = "ty_" + pool.pid
    pool["block_id"] = [block_id(lo, la) for lo, la in zip(pool.lon, pool.lat)]
    return pool[["PLOTID", "lon", "lat", "lc_2018", "lc_2024", "source", "block_id",
                 "block", "driver", "region"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["sample", "aef", "score", "all"])
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--recipe", default="s2off_centre_m3s3_bf")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--concurrency", type=int, default=16)
    a = ap.parse_args()
    pts_p, aef_p = a.dir / "points.parquet", a.dir / "points_aef.parquet"
    if a.stage in ("sample", "all"):
        pts = sample(a.dir, a.seed)
        pts.to_parquet(pts_p)
        print(pts.groupby("group").agg(cells=("pid", "size"),
                                       blocks=("block", "nunique")).to_string())
    if a.stage in ("aef", "all"):
        from aef_points_sourcecoop import extract
        pts = pd.read_parquet(pts_p)
        aef = asyncio.run(extract(pts[["pid", "lon", "lat"]], concurrency=a.concurrency))
        aef.to_parquet(aef_p)
        print(f"AlphaEarth for {len(aef):,} / {len(pts):,} cells")
    if a.stage in ("score", "all"):
        df = score(pd.read_parquet(pts_p), pd.read_parquet(aef_p), a.recipe, a.seeds)
        df.to_parquet(a.dir / f"points_scored__{a.recipe}.parquet")
        report(df)


if __name__ == "__main__":
    main()
