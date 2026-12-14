"""River-bed hard negatives from the agreement of two public datasets (XP10).

The deployed model reads exposed river beds and bars as stable Artificial or
Other. Hard negatives marked on one landscape fix only that landscape (AlphaEarth
cosine across rivers ~0.2), so this samples *many* reaches, globally.

Agreement mask (30 m), all of:
  * Global Channel Belt Map (Nyberg et al. 2023) ``Env`` in {2 channel belt,
    3 36-year migration zone}; NOT 4/6 (wetted river) or 5 (lake/wetland);
  * Surface Water Transitions 1984-2022 (Nagel et al. 2025): ``b1`` or ``b2``
    unmasked -- the pixel changed wet/dry state at least once, i.e. it is an
    active bed/bar, not a stable floodplain terrace;
  * NOT built-up: ESA WorldCover 2021 class 50 within 30 m, or Dynamic World
    built probability (2018 or 2024 annual mean) > 0.2;
  * NOT cropland (WorldCover 40): a channel-belt field is Cropland -> Cropland and
    would be a wrong ``Nature -> Nature`` row.
Label ``Nature -> Nature``. SWT years falling in 2018-2024 are KEPT and flagged
(``recent``): water and bare are both Nature in the crib legend, so a wet/dry flip
is N->N whichever way it goes, and those are exactly the pixels that look like
change in AlphaEarth. They are the hardest negatives.

Reaches: ~3 km discs centred on agreement pixels, spread over 30 deg lon/lat
blocks (round-robin, <= 2 per block first), a fixed share braided (GRMM Braided
>= 50). ``split``: every reach >= --min-sep-km from any other reach of the other
split and >= --patch-sep-km from every evaluation patch is eligible; holdout
reaches are drawn from blocks distinct from training reaches where possible.

    $G src/build_river_bed_pool.py --stage candidates|reaches|points|aef
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from project_paths import project_data_dir

OUT = project_data_dir("external") / "river_beds"
EVAL_PATCHES = ["p0000", "p0002", "p0004", "p0007", "p0008", "p0011", "p0013", "p0018", "p0027",
                "p0030", "p0053", "p0066", "p0088", "p0096"]
EVAL_POINTS = {"oslo": (10.75, 59.91), "cov_p0026": (-111.123, 33.998)}   # patch centres added below
WC_KEEP = [10, 20, 30, 60, 70, 80, 90, 95, 100]    # not 40 cropland, not 50 built


def _ee():
    import ee
    ee.Initialize(project="ee-gsingh", opt_url="https://earthengine-highvolume.googleapis.com")
    return ee


def agreement_image(ee):
    env = ee.Image("users/bjornburrnyberg/Env").select("constant").rename("env")
    braided = ee.Image("users/bjornburrnyberg/GRMM").select("Braided").rename("braided")
    swt = ee.ImageCollection("projects/sat-io/open-datasets/SURFACE_WATER_TRANSITIONS").mosaic()
    b1, b2 = swt.select("b1").rename("b1"), swt.select("b2").rename("b2")
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    built_wc = wc.eq(50).focalMax(30, "circle", "meters")          # WorldCover built within 30 m
    keep_wc = wc.remap(WC_KEEP, [1] * len(WC_KEEP), 0)
    dw = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
    dw18 = dw.filterDate("2018-01-01", "2019-01-01").select("built").mean()
    dw24 = dw.filterDate("2024-01-01", "2025-01-01").select("built").mean()
    dwb = dw18.max(dw24).rename("dw_built").focalMax(10, "circle", "meters")
    bare = (dw.filterDate("2018-01-01", "2019-01-01").select("bare").mean()
            .max(dw.filterDate("2024-01-01", "2025-01-01").select("bare").mean()))
    mask = (env.gte(2).And(env.lte(3)).And(b1.mask().Or(b2.mask()))
            .And(built_wc.Not()).And(keep_wc.eq(1)).And(dwb.lt(0.2)))
    # property bands carry a -1 sentinel where their source is masked: ``sample`` /
    # ``stratifiedSample`` drop a pixel if ANY band is masked, and b1/b2 are each masked
    # on one side of every transition, so without this the mask kept almost nothing.
    img = (env.addBands(braided.unmask(-1, False)).addBands(b1.unmask(-1, False))
           .addBands(b2.unmask(-1, False)).addBands(wc.rename("wc").unmask(-1, False))
           .addBands(dwb.rename("dw_built").unmask(-1, False))
           .addBands(bare.rename("dw_bare").unmask(-1, False)))
    return img.updateMask(mask), mask


def blocks(step=30):
    return [(lo, la) for lo in range(-180, 180, step) for la in range(-60, 90, step)]


def stage_candidates(args):
    ee = _ee()
    img, mask = agreement_image(ee)
    img = img.addBands(mask.unmask(0, False).rename("m").toInt())

    def one(b):
        lo, la = b
        reg = ee.Geometry.Rectangle([lo, la, lo + 30, la + 30], proj="EPSG:4326", geodesic=False)
        for attempt in range(3):
            try:
                # `sample` draws numPixels locations FIRST and drops the masked ones: on a
                # mask this sparse it returned nothing. stratifiedSample draws from the mask.
                fc = img.stratifiedSample(numPoints=0, classBand="m", region=reg,
                                          scale=args.cand_scale, classValues=[1],
                                          classPoints=[args.cand_n], seed=args.seed,
                                          geometries=True, tileScale=8)
                f = fc.getInfo()["features"]
                return b, f
            except Exception as e:                                    # noqa: BLE001
                err = str(e)[:120]
                time.sleep(5)
        print("  block", b, "failed:", err, flush=True)
        return b, []

    rows = []
    with ThreadPoolExecutor(args.workers) as ex:
        for b, f in ex.map(one, blocks()):
            for ft in f:
                p = ft["properties"]
                lon, lat = ft["geometry"]["coordinates"]
                rows.append({"block": f"{b[0]:+04d}_{b[1]:+03d}", "lon": lon, "lat": lat, **p})
            print(f"block {b}: {len(f)} candidates", flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / args.cand_file, index=False)          # XP11: --cand-file keeps candidates.csv
    print(len(df), "candidates ->", OUT / args.cand_file)


def hav(lon1, lat1, lon2, lat2):
    p = np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def patch_centres():
    p = pd.read_parquet(project_data_dir("patches") / "patches.parquet").set_index("patch_id")
    pts = [(p.loc[i, "lon"], p.loc[i, "lat"]) for i in EVAL_PATCHES]
    pts += list(EVAL_POINTS.values())
    return np.array(pts)


def stage_reaches(args):
    """Choose reach seeds from the candidates: block round-robin, braided share,
    patch-disjoint, then a spatially disjoint holdout."""
    c = pd.read_csv(OUT / "candidates.csv")
    c = c[(c.env.isin([2, 3]))].copy()
    pc = patch_centres()
    d = np.min([hav(c.lon.values, c.lat.values, lo, la) for lo, la in pc], axis=0)
    c = c[d >= args.patch_sep_km].copy()
    rng = np.random.default_rng(args.seed)
    c = c.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    c["is_braided"] = c.braided.fillna(0) >= 50
    n_total = args.n_reaches
    n_braid = int(round(args.braided_share * n_total))  # of the non-bare remainder, see below
    chosen: list[int] = []

    def far(i):
        return all(hav(c.lon[i], c.lat[i], c.lon[j], c.lat[j]) >= args.min_sep_km for j in chosen)

    def pick(pool_mask, n):
        # round-robin over blocks, least-represented block first
        cnt = {}
        got = 0
        order_blocks = list(c[pool_mask].block.value_counts().index)
        rng.shuffle(order_blocks)
        while got < n:
            progressed = False
            for b in sorted(order_blocks, key=lambda b: cnt.get(b, 0)):
                if got >= n:
                    break
                for i in c.index[pool_mask & (c.block == b)]:
                    if i not in chosen and far(i):
                        chosen.append(i); cnt[b] = cnt.get(b, 0) + 1; got += 1
                        progressed = True
                        break
            if not progressed:
                break
        return got

    # strata: bare-seeded reaches first (WorldCover bare, 2.7% of candidates -- a uniform draw
    # would be forest and water, which the model already reads as N->N), then braided, then any
    n_bare = int(round(args.bare_share * n_total))
    pick((c.wc == 60).values, n_bare)
    pick(c.is_braided.values & ~(c.wc == 60).values, n_braid)
    pick(np.ones(len(c), bool), n_total - len(chosen))
    r = c.loc[chosen].copy().reset_index(drop=True)
    r.insert(0, "reach_id", [f"rv{i:03d}" for i in range(len(r))])
    # holdout: a quarter, drawn so that no holdout reach is within --min-sep-km*2 of a train one
    nh = int(round(args.holdout_share * len(r)))
    order = rng.permutation(len(r))
    hold: list[int] = []
    for i in order:
        if len(hold) >= nh:
            break
        others_h = [j for j in hold]
        # holdout in a block not already holding another holdout reach (spread them)
        if all(r.block[i] != r.block[j] for j in others_h):
            hold.append(i)
    r["split"] = "train"
    r.loc[hold, "split"] = "holdout"
    # enforce holdout/train separation: demote train reaches too close to a holdout reach
    H = r[r.split == "holdout"]
    for i in r.index[r.split == "train"]:
        if min(hav(r.lon[i], r.lat[i], H.lon.values, H.lat.values)) < 2 * args.min_sep_km:
            r.loc[i, "split"] = "dropped"
    r.to_csv(OUT / "reaches.csv", index=False)
    print(r.split.value_counts().to_dict(), "braided:", int(r.is_braided.sum()),
          "blocks:", r.block.nunique())
    print(r.groupby("split").block.nunique())


def stage_extend(args):
    """R5: ``--n-reaches`` MORE training reaches. The existing reaches (train and holdout) are
    kept as they are; a new seed is >= --min-sep-km from every existing reach, >= twice that
    from every holdout reach, and >= --patch-sep-km from the evaluation patches. Writes
    ``reaches_<tag>.csv`` (new reaches only, split = train); run ``--stage points --tag <tag>
    --reaches-file reaches_<tag>.csv`` then filter / aef as before."""
    c = pd.read_csv(OUT / "candidates.csv")
    c = c[c.env.isin([2, 3])].copy()
    old = pd.read_csv(OUT / "reaches.csv")
    old = old[old.split != "dropped"]
    ho = old[old.split == "holdout"]
    pc = patch_centres()
    ok = np.min([hav(c.lon.values, c.lat.values, lo, la) for lo, la in pc], axis=0) >= args.patch_sep_km
    ok &= np.min([hav(c.lon.values[:, None], c.lat.values[:, None], old.lon.values[None], old.lat.values[None])],
                 axis=(0, 2)) >= args.min_sep_km
    ok &= np.min([hav(c.lon.values[:, None], c.lat.values[:, None], ho.lon.values[None], ho.lat.values[None])],
                 axis=(0, 2)) >= 2 * args.min_sep_km
    c = c[ok].sample(frac=1.0, random_state=args.seed + 1).reset_index(drop=True)
    chosen: list[int] = []
    cnt: dict = {}
    far = lambda i: all(hav(c.lon[i], c.lat[i], c.lon[j], c.lat[j]) >= args.min_sep_km for j in chosen)  # noqa: E731
    def fill(pool, target):
        """round-robin over 30-degree blocks, least-used first, until ``target`` chosen in pool"""
        while sum(pool[i] for i in chosen) < target if pool is not None else len(chosen) < target:
            progressed = False
            for b in sorted(c[pool].block.unique() if pool is not None else c.block.unique(),
                            key=lambda b: cnt.get(b, 0)):
                for i in c.index[(pool if pool is not None else np.ones(len(c), bool)) & (c.block == b).values]:
                    if i not in chosen and far(i):
                        chosen.append(i); cnt[b] = cnt.get(b, 0) + 1; progressed = True
                        break
                if (sum(pool[i] for i in chosen) >= target) if pool is not None else len(chosen) >= target:
                    return
            if not progressed:
                return
    fill((c.wc == 60).values, int(round(args.bare_share * args.n_reaches)))
    fill(None, args.n_reaches)
    r = c.loc[chosen].copy().reset_index(drop=True)
    r.insert(0, "reach_id", [f"rx{args.tag}{i:03d}" for i in range(len(r))])
    r["is_braided"] = r.braided.fillna(0) >= 50
    r["split"] = "train"
    r.to_csv(OUT / f"reaches_{args.tag}.csv", index=False)
    print(len(r), "new train reaches in", r.block.nunique(), "blocks;", int((r.wc == 60).sum()), "bare-seeded")


def stage_big(args):
    """XP11: MANY more reaches, with a hard reach-level holdout.

    Seeds come from ``--cand-file``. Existing reaches (``reaches.csv`` and ``reaches_r80n.csv``)
    keep their split. A new reach is >= --min-sep-km from every other reach, >= --patch-sep-km
    from the evaluation patches. Holdout = reaches within --hold-radius-km of a few random
    centres (clusters, so the 200 km buffer costs little); a new TRAIN reach must be
    >= --hold-buffer-km from every holdout reach (old and new), and a new HOLDOUT reach
    >= --hold-buffer-km from every train reach (old and new). Round-robin over 30-degree
    blocks so no region dominates. Writes ``reaches_<tag>.csv`` (new reaches only)."""
    c = pd.read_csv(OUT / args.cand_file)
    c = c[c.env.isin([2, 3])].copy()
    known = ["reaches.csv", "reaches_r80n.csv", *args.known_reaches]
    old = pd.concat([pd.read_csv(OUT / f) for f in known])
    old = old[old.split != "dropped"].reset_index(drop=True)
    pc = patch_centres()
    ok = np.min([hav(c.lon.values, c.lat.values, lo, la) for lo, la in pc], axis=0) >= args.patch_sep_km
    D = lambda a, b: hav(a.lon.values[:, None], a.lat.values[:, None], b.lon.values[None], b.lat.values[None])  # noqa: E731
    ok &= D(c, old).min(1) >= args.min_sep_km
    c = c[ok].sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    c["is_braided"] = c.braided.fillna(0) >= 50
    rng = np.random.default_rng(args.seed)
    oh, ot = old[old.split == "holdout"], old[old.split == "train"]
    # holdout centres: random candidates >= buffer from every old train reach
    far_t = D(c, ot).min(1) >= args.hold_buffer_km
    cen_pool = np.flatnonzero(far_t)
    # agy review 1: with --holdout-share 0 no holdout may be drawn, or its buffer would still
    # punch holes in the train candidates (it did for r12; no leakage, only lost coverage)
    n_cen = 0 if args.holdout_share <= 0 else args.n_hold_centres
    centres = rng.permutation(cen_pool)[:n_cen]
    split = np.array(["train"] * len(c), dtype=object)
    for i in centres:
        near = hav(c.lon.values, c.lat.values, c.lon[i], c.lat[i]) <= args.hold_radius_km
        split[near & far_t] = "holdout"
    ch = c[split == "holdout"]
    # train must be buffer km from every holdout (old + new); too close -> dropped
    hh = pd.concat([oh[["lon", "lat"]], ch[["lon", "lat"]]])
    dh = D(c, hh).min(1)
    split[(split == "train") & (dh < args.hold_buffer_km)] = "dropped"
    c["split"] = split
    c = c[c.split != "dropped"].reset_index(drop=True)
    chosen: list[int] = []
    cnt: dict = {}
    # greedy, <= min-sep apart; bare and braided first so the pool is not all forest/water
    def far(i):
        return not chosen or hav(c.lon[i], c.lat[i], c.lon.values[chosen], c.lat.values[chosen]).min() >= args.min_sep_km
    n_hold = int(round(args.holdout_share * args.n_reaches))
    for sp, tot in (("holdout", n_hold), ("train", args.n_reaches - n_hold)):
        inside = (c.split == sp).values
        stages = [(inside & (c.wc == 60).values, int(args.bare_share * tot)),
                  (inside & c.is_braided.values, int(args.braided_share * tot)),
                  (inside, tot)]
        for pool, target in stages:
            # per-stratum target: the stratum's own count, not the running split total
            # (agy review 1: the cumulative count shrank the braided stratum to 5%)
            stratum = lambda: sum(c.split[i] == sp and pool[i] for i in chosen)  # noqa: E731
            while (stratum() if pool is not inside else sum(c.split[i] == sp for i in chosen)) < target:
                progressed = False
                for b in sorted(c[pool].block.unique(), key=lambda b: cnt.get(b, 0)):
                    for i in c.index[pool & (c.block == b).values]:
                        if i not in chosen and far(i):
                            chosen.append(i); cnt[b] = cnt.get(b, 0) + 1; progressed = True
                            break
                    if (stratum() if pool is not inside else sum(c.split[i] == sp for i in chosen)) >= target:
                        break
                if not progressed:
                    break
    r = c.loc[chosen].copy().reset_index(drop=True)
    r.insert(0, "reach_id", [f"rb{args.tag}{i:04d}" for i in range(len(r))])
    r.to_csv(OUT / f"reaches_{args.tag}.csv", index=False)
    # self-check of the geometry, printed (and tested in tests/test_river_bed_pool.py)
    ht, tt = r[r.split == "holdout"], r[r.split == "train"]
    allh = pd.concat([oh, ht]); allt = pd.concat([ot, tt])
    print(len(r), "new reaches:", r.split.value_counts().to_dict(), "blocks", r.block.nunique(),
          "bare-seeded", int((r.wc == 60).sum()), "braided", int(r.is_braided.sum()))
    print("min holdout-train distance (km):", float(D(allh, allt).min()))


def sample_reach(ee, img, row, radius, cell, per_reach, seed):
    pt = ee.Geometry.Point([row.lon, row.lat])
    reg = pt.buffer(radius)
    # stratifiedSample for the same reason as the candidates: `sample` loses most of a sparse mask
    fc = img.stratifiedSample(numPoints=0, classBand="m", region=reg, scale=30, classValues=[1],
                              classPoints=[3000], seed=seed, geometries=True, tileScale=4)
    f = fc.getInfo()["features"]
    return f


def thin(lons, lats, min_m, rng, n):
    """Greedy random thinning to >= min_m apart (local equirectangular)."""
    k = rng.permutation(len(lons))
    lons = np.asarray(lons, float)
    lons = (lons - lons[0] + 180.0) % 360.0 - 180.0      # unwrap round the first point (antimeridian)
    x = np.radians(lons) * 6371000 * np.cos(np.radians(np.mean(lats)))
    y = np.radians(np.asarray(lats)) * 6371000
    keep: list[int] = []
    for i in k:
        if all((x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2 >= min_m ** 2 for j in keep):
            keep.append(i)
            if len(keep) >= n:
                break
    return keep


def stage_points(args):
    ee = _ee()
    img, mask = agreement_image(ee)
    img = img.addBands(mask.unmask(0, False).rename("m").toInt())
    r = pd.read_csv(OUT / args.reaches_file)
    r = r[r.split != "dropped"].reset_index(drop=True)
    rng = np.random.default_rng(args.seed)

    def one(i):
        row = r.iloc[i]
        for a in range(3):
            try:
                return i, sample_reach(ee, img, row, args.radius, 30, args.per_reach, args.seed + i)
            except Exception as e:                                    # noqa: BLE001
                err = str(e)[:100]; time.sleep(5)
        print("  reach", row.reach_id, "failed", err, flush=True)
        return i, []

    rows = []
    with ThreadPoolExecutor(args.workers) as ex:
        for i, f in ex.map(one, range(len(r))):
            row = r.iloc[i]
            if not f:
                print(row.reach_id, "no points"); continue
            lo = [ft["geometry"]["coordinates"][0] for ft in f]
            la = [ft["geometry"]["coordinates"][1] for ft in f]
            kept = thin(lo, la, args.min_dist_m, rng, args.per_reach)
            for k in kept:
                p = f[k]["properties"]
                rows.append({"reach_id": row.reach_id, "split": row.split, "block": row.block,
                             "lon": lo[k], "lat": la[k], "env": p.get("env"), "swt_b1": p.get("b1"),
                             "swt_b2": p.get("b2"), "braided": p.get("braided"), "wc": p.get("wc"),
                             "dw_built": p.get("dw_built"), "dw_bare": p.get("dw_bare")})
            print(f"{row.reach_id} {row.split}: {len(f)} sampled -> {len(kept)} kept", flush=True)
    d = pd.DataFrame(rows)
    d["recent"] = ((d.swt_b1.fillna(0) >= 2018) | (d.swt_b2.fillna(0) >= 2018))
    d.insert(0, "pid", [f"rv_{args.tag}_{i:05d}" for i in range(len(d))])
    n = d.groupby("reach_id").size()
    good = n[n >= args.min_points].index
    print("reaches with >=", args.min_points, "points:", len(good), "of", len(n))
    d = d[d.reach_id.isin(good)].copy()
    out = OUT / f"points_{args.tag}.csv"
    d.to_csv(out, index=False)
    print(len(d), "points ->", out, d.groupby("split").reach_id.nunique().to_dict())


def stage_filter(args):
    """agy review 1 (verified): the base model reads 9.9% of the first pool as Cropland ->
    Cropland and WorldCover 2021 alone does not keep floodplain fields out. Adds Dynamic
    World ``crops`` (max of the 2018 / 2024 annual means, within 10 m) and writes
    ``points_<tag>c.csv`` without: crops >= --crops-max, ``recent`` (an SWT flip in 2018+
    can be a real 2018->2024 change: forest -> bare/water is ``Nature -> Logged`` = loss in
    the crib legend), and reaches left with < --min-points points."""
    ee = _ee()
    d = pd.read_csv(OUT / f"points_{args.tag}.csv")
    dw = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").select("crops")
    cr = (dw.filterDate("2018-01-01", "2019-01-01").mean()
          .max(dw.filterDate("2024-01-01", "2025-01-01").mean())).unmask(0, False).rename("dw_crops")
    out = []
    for lo in range(0, len(d), 400):
        ch = d.iloc[lo:lo + 400]
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"pid": r.pid})
                                   for r in ch.itertuples()])
        res = cr.reduceRegions(fc, ee.Reducer.first(), 30).getInfo()["features"]
        out += [(f["properties"]["pid"], f["properties"].get("first")) for f in res]
    d["dw_crops"] = d.pid.map(dict(out))
    keep = (d.dw_crops < args.crops_max) & (~d.recent)
    print(f"crops >= {args.crops_max}: {int((d.dw_crops >= args.crops_max).sum())}, recent: "
          f"{int(d.recent.sum())}, dw_crops missing: {int(d.dw_crops.isna().sum())}")
    k = d[keep]
    n = k.groupby("reach_id").size()
    k = k[k.reach_id.isin(n[n >= args.min_points].index)].copy()
    # PLOTIDs must be unique across every pool in the combined frame (extra_inputs asserts it)
    k["pid"] = k.pid.str.replace(f"rv_{args.tag}_", f"rv_{args.tag}c_", regex=False)
    k.to_csv(OUT / f"points_{args.tag}c.csv", index=False)
    d.to_csv(OUT / f"points_{args.tag}_annotated.csv", index=False)
    print(len(d), "->", len(k), "points;", k.groupby("split").reach_id.nunique().to_dict(), "reaches")


def block_id(lon, lat):
    x, y = math.floor(lon / 20) * 20, math.floor(lat / 20) * 20
    return f"x{x:+07.1f}_y{y:+06.1f}"


def stage_aef(args):
    pcsv = OUT / f"points_{args.tag}.csv"
    raw = OUT / f"aef_raw_{args.tag}.parquet"
    if not raw.exists():
        subprocess.run([sys.executable, str(Path(__file__).with_name("aef_points_sourcecoop.py")),
                        "--points", str(pcsv), "--output", str(raw)], check=True)
    pts = pd.read_csv(pcsv)
    e = pd.read_parquet(raw).rename(columns={"pid": "PLOTID"})
    meta = pts.set_index("pid")
    for c in ("reach_id", "split", "braided", "recent", "env"):
        e[c] = meta[c].reindex(e["PLOTID"]).to_numpy()
    e["label"] = "Nature -> Nature"
    e["lc_2018"] = "Nature - other"
    e["lc_2024"] = "Nature - other"
    e["source"] = f"riverbed_{args.tag}"
    e["block_id"] = [block_id(lo, la) for lo, la in zip(e["lon"], e["lat"])]
    for t in ("tier_all", "tier_insitu", "tier_strict", "tier_cop"):
        e[t] = False
    acols = [c for c in e.columns if c[:1] == "A" and c[1:3].isdigit()]
    n0 = len(e)
    e = e.dropna(subset=acols)
    for sp in ("train", "holdout"):
        s = e[e.split == sp]
        if not len(s):
            continue
        out = OUT.parent / "hard_negatives" / f"aef_hardneg_river_{args.tag}_{sp}.parquet"
        s.to_parquet(out)
        print(f"wrote {out}: {len(s)} rows, {s.reach_id.nunique()} reaches")
    print(n0 - len(e), "rows without AlphaEarth")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["candidates", "reaches", "extend", "big", "points", "filter", "aef"])
    ap.add_argument("--tag", default="r40")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cand-scale", type=float, default=1000)
    ap.add_argument("--cand-file", default="candidates.csv")
    ap.add_argument("--known-reaches", nargs="*", default=[],
                    help="XP11 big: further reach files (e.g. reaches_r11.csv) whose split is kept")
    ap.add_argument("--hold-buffer-km", type=float, default=200)
    ap.add_argument("--hold-radius-km", type=float, default=120)
    ap.add_argument("--n-hold-centres", type=int, default=10)
    ap.add_argument("--cand-n", type=int, default=80)
    ap.add_argument("--n-reaches", type=int, default=48,
                    help="seeds drawn; reaches without >= --min-points points are dropped")
    ap.add_argument("--braided-share", type=float, default=0.3)
    ap.add_argument("--bare-share", type=float, default=0.25)
    ap.add_argument("--holdout-share", type=float, default=0.25)
    ap.add_argument("--min-sep-km", type=float, default=50)
    ap.add_argument("--patch-sep-km", type=float, default=50)
    ap.add_argument("--radius", type=float, default=3000)
    ap.add_argument("--per-reach", type=int, default=30)
    ap.add_argument("--reaches-file", default="reaches.csv")
    ap.add_argument("--min-points", type=int, default=20)
    ap.add_argument("--crops-max", type=float, default=0.3)
    ap.add_argument("--min-dist-m", type=float, default=50)
    args = ap.parse_args()
    {"candidates": stage_candidates, "reaches": stage_reaches, "extend": stage_extend, "big": stage_big,
     "points": stage_points, "filter": stage_filter, "aef": stage_aef}[args.stage](args)


if __name__ == "__main__":
    main()
