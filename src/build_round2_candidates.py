"""Candidates for labelling round two: a stratified draw over the change classes.

Strata are the six coarse3 *change* classes as the model maps them on the
100-patch equal-area global sample (`data/patches/patches.parquet`), mapped by
the deployed recipe refitted with round one's labels (`round1_patch_map.py
--patch all --labels dina --arms B_round1`).

Allocation
----------
Points per class are proportional to ``1 - F1`` of that class, read out of fold
from the same refit (`round1_refit_dina`, arm ``B_plus_round1``, 5 seeds), with
a floor so no stratum is too small to estimate a confirm rate from. Classes
the model reads worst get the most points. This is the opposite of
`build_rare_class_candidates.py`'s hand-written mix, and it is arithmetic on
purpose: the weights come from a file and can be re-run after round two.

The class written on a point is the *model's* call -- a stratum, not a truth.
OOF precision is carried as ``exp_precision`` so the expected confirms per
class are visible before anyone spends an afternoon on them.

Where each stratum is drawn from
--------------------------------
* four classes: the refit's ``coarse3`` arg-max;
* ``Cropland -> Nature``: its ``topchange`` layer (arg-max over change classes
  only), because arg-max all but never calls it (OOF recall 0.005);
* ``Artificial -> Cropland``: ``siam_s2off_state_pre``'s ``coarse3_gated``
  (`patches_20260804_114321`), because the deployed recipe returns no labellable
  hectare of it anywhere. A candidate generator, not the product -- CLAUDE.md.

Spread
------
At most ``--max-per-patch`` points per class per patch, one per ``MIN_SEP_M``
cell, and patches are visited round-robin (every patch's first point before any
patch's second) so a class is spread over as many patches as hold it.

Run
---
    /home/geethen.singh/.pixi/envs/geo/bin/python src/build_round2_candidates.py \\
        --run-dir data/analysis_results/round1_patch_map/B_round1_dina/patches_<stamp> \\
        --n 300
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from build_rare_class_candidates import (MIN_PX, MIN_SEP_M, SIAM_LAYER, SIAM_RUN,
                                         class_codes)
from project_paths import project_data_dir

CHANGE = ("Artificial -> Cropland", "Cropland -> Nature", "Artificial -> Nature",
          "Nature -> Cropland", "Cropland -> Artificial", "Nature -> Artificial")
METRICS = project_data_dir("analysis_results", "round2_plan", "oof_class_metrics.csv")
OUT = project_data_dir("analysis_results", "round2_plan", "round2_candidates.csv")
#: Round one's candidate files. Their points were drawn from these same 100
#: patches, so a fresh draw lands on them unless they are excluded.
PRIOR = (project_data_dir("analysis_results", "coverage_candidates.csv"),
         project_data_dir("analysis_results", "rare_class_candidates.csv"))
#: (run, layer) per class; None = the refit's run dir, given on the command line.
SOURCE = {c: (None, "coarse3") for c in CHANGE}
SOURCE["Cropland -> Nature"] = (None, "topchange")
SOURCE["Artificial -> Cropland"] = (project_data_dir("patches", SIAM_RUN), SIAM_LAYER)


def allocation(metrics: pd.DataFrame, n: int, floor: int) -> pd.DataFrame:
    """Points per class, proportional to 1 - F1 above a per-class floor."""
    m = metrics[(metrics["arm"].str.startswith("B")) & metrics["cls"].isin(CHANGE)]
    m = m.set_index("cls").reindex(list(CHANGE))
    w = (1.0 - m["f1_mean"]).clip(lower=0.0)
    spare = n - floor * len(CHANGE)
    if spare < 0:
        raise SystemExit(f"--n {n} is below the floor {floor} x {len(CHANGE)}")
    raw = floor + spare * w / w.sum()
    k = np.floor(raw).astype(int)
    # Largest remainders take the leftover points, so the total is exactly n.
    k[(raw - k).sort_values(ascending=False).index[: n - k.sum()]] += 1
    return pd.DataFrame({"f1": m["f1_mean"], "weight": w / w.sum(), "n": k,
                         "exp_precision": m["precision_mean"]})


def candidates(run_dir: Path, layer: str, cls: str, max_per_patch: int,
               rng) -> pd.DataFrame:
    """Every eligible point of one class: one per MIN_SEP cell, capped per patch."""
    import rasterio
    from pyproj import Transformer
    from rasterio.transform import xy

    code = class_codes(run_dir, layer).get(cls)
    if code is None:
        return pd.DataFrame()
    rows = []
    for path in sorted(run_dir.glob(f"*_{layer}.tif")):
        pid = path.name.split("_")[0]
        with rasterio.open(path) as src:
            arr, transform, crs = src.read(1), src.transform, src.crs
        rr, cc = np.nonzero(arr == code)
        if len(rr) == 0:
            continue
        cell = max(int(round(MIN_SEP_M / abs(transform.a))), 1)
        _, first = np.unique((rr // cell) * 10_000 + (cc // cell), return_index=True)
        pick = rng.permutation(first)[:max_per_patch]
        to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        for slot, i in enumerate(pick):
            x, y = xy(transform, int(rr[i]), int(cc[i]))
            lon, lat = to_wgs.transform(x, y)
            rows.append(dict(patch_id=pid, pred_class=cls, lon=lon, lat=lat,
                             class_px_in_patch=int(len(rr)),
                             fragment=bool(len(rr) < MIN_PX), slot=slot,
                             source=run_dir.name, layer=layer))
    return pd.DataFrame(rows)


def near_prior(pool: pd.DataFrame, prior: pd.DataFrame, radius_m: float) -> np.ndarray:
    """True where a candidate is within ``radius_m`` of a round-one point."""
    if prior.empty or pool.empty:
        return np.zeros(len(pool), dtype=bool)
    la1, lo1 = np.radians(pool.lat.values)[:, None], np.radians(pool.lon.values)[:, None]
    la2, lo2 = np.radians(prior.lat.values)[None], np.radians(prior.lon.values)[None]
    h = (np.sin((la2 - la1) / 2) ** 2
         + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2)
    return (2 * 6_371_000 * np.arcsin(np.sqrt(h))).min(axis=1) < radius_m


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, default=METRICS)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--floor", type=int, default=20)
    ap.add_argument("--max-per-patch", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-radius-m", type=float, default=MIN_SEP_M,
                    help="drop candidates this close to a round-one point")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    alloc = allocation(pd.read_csv(args.metrics), args.n, args.floor)
    prior = pd.concat([pd.read_csv(p)[["lon", "lat"]] for p in PRIOR if p.exists()],
                      ignore_index=True)
    rng = np.random.default_rng(args.seed)
    chosen = []
    for cls, row in alloc.iterrows():
        run, layer = SOURCE[cls]
        pool = candidates(run or args.run_dir, layer, cls, args.max_per_patch, rng)
        if pool.empty:
            print(f"  !! {cls}: no candidates, {row.n} unfilled")
            continue
        near = near_prior(pool, prior, args.exclude_radius_m)
        alloc.loc[cls, "excluded"] = int(near.sum())
        pool = pool[~near].copy()
        if pool.empty:
            print(f"  !! {cls}: every candidate is a round-one point")
            continue
        # Whole hectares first; fragments only if a class cannot fill otherwise.
        pool["r"] = rng.random(len(pool))
        pool = pool.sort_values(["fragment", "slot", "r"])
        take = pool.head(int(row.n))
        if len(take) < row.n:
            print(f"  !  {cls}: {len(take)} of {row.n} available")
        chosen.append(take.drop(columns=["r"]))
        alloc.loc[cls, "drawn"] = len(take)
        alloc.loc[cls, "patches"] = take["patch_id"].nunique()
        alloc.loc[cls, "fragments"] = int(take["fragment"].sum())
        alloc.loc[cls, "pool"] = len(pool)

    out = pd.concat(chosen, ignore_index=True)
    out = out.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    out["id"] = [f"s{i:04d}" for i in range(len(out))]
    out["channel"] = "stratified"
    out["rank"] = np.arange(1, len(out) + 1)
    out["cell_km"] = 5.0
    out["exp_precision"] = out["pred_class"].map(alloc["exp_precision"])
    keep = ["id", "lon", "lat", "channel", "rank", "cell_km", "pred_class",
            "exp_precision", "class_px_in_patch", "fragment", "source", "layer",
            "patch_id"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out[keep].to_csv(args.out, index=False)
    alloc["exp_confirmed"] = alloc["drawn"] * alloc["exp_precision"].fillna(0)
    alloc.to_csv(args.out.with_name(args.out.stem + "_allocation.csv"))
    print(alloc.round(3).to_string())
    print(f"\n-> {args.out}  ({len(out)} points, {out.patch_id.nunique()} patches)")


if __name__ == "__main__":
    main()
