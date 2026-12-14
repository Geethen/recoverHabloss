"""How much of the world's AlphaEarth distribution does the training set reach?

The tracked scores are all measured on RECOVER's own plots, so a dataset that
fills a hole in the prediction distribution and one that does not score alike.
This measures the hole directly (user's hypothesis, 2026-11-18).

* **Global sample**: 500 uniform 10 m cells in each of 100 equal-area 5 x 5 km
  patches (``global_patches.py``), AlphaEarth 2018 + 2024 read from source.coop
  (``aef_points_sourcecoop.py``); equal points per equal-area patch = an
  equal-area sample of AEF-covered land (ocean cells drop out as no-data).
  **Use ``--sample s1``** (``data/coverage/patches_s1.parquet``). ``s0`` is the
  patch pilot's draw, and round one's candidates were drawn inside those very
  patches (69 of 144 points), so s0 scores round one at its own locations.
* **Space**: the 2018 and 2024 blocks concatenated (128-D; ``diff`` is a linear
  function of them and would only re-weight).
* **Distance**: Euclidean to the nearest training row.
* **Reach** ``tau``: the 95th percentile of the base plots' distance to their
  nearest OTHER base plot -- how far a labelled plot normally is from labelled
  data. A global pixel is **uncovered** if it is farther than ``tau`` from every
  training row. ``tau`` is fixed by the base set, so adding rows can only lower
  the uncovered share; the question is by how much, and where.
* Broken down by the nine-class read of the candidate model itself (the nature4
  ensemble on W1ac25's labels, one seed, fitted on every row) and by latitude.

    $G src/coverage_metric.py --sample s1
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("NATURE4_DEF", "crib")

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from sklearn.neighbors import NearestNeighbors

import label_policy_lab as L
from project_paths import project_data_dir

COV = project_data_dir("coverage")
PATCH_MAPS = project_data_dir("patches") / "patches_20260728_150523"


def emb_cols(df):
    return [f"A{i:02d}_{y}" for y in ("2018", "2024") for i in range(64)
            if f"A{i:02d}_{y}" in df.columns]


def model_class(g: pd.DataFrame, tag="20261118b", arm="W1ac25") -> np.ndarray:
    """Nine-class read of the nature4 ensemble (one seed) at each sample pixel."""
    import infer_nature4 as N
    fitted = N.fit_members_policy(tag, arm, [0])
    W, _, _ = N.classwise_weights_policy(tag, arm, [0])
    aef_cols = next(iter(fitted.values()))[0]
    aef_cols = [c for c in aef_cols if c in g.columns]
    bands = g[aef_cols].to_numpy("float32").T
    P, fine = N.predict_members(fitted, bands, aef_cols, np.ones(len(g), bool), 40_000,
                                fine_for=[k for k, (_, sp) in N.MEMBERS.items()
                                          if sp["kind"] != "flat4"])
    q = (P * W[:, None, :]).sum(0)
    q = q / np.clip(q.sum(1, keepdims=True), 1e-12, None)
    p9, names = N.compose_nine(q, fine)
    return np.array(names, dtype=object)[p9.argmax(1)]


def map_class(pts: pd.DataFrame) -> np.ndarray:
    """Deployed nine-class read at each point (pilot patch rasters, .qml names)."""
    import re
    out = np.full(len(pts), "nodata", dtype=object)
    for pid, g in pts.groupby("patch_id"):
        tif = PATCH_MAPS / f"{pid}_coarse3.tif"
        qml = PATCH_MAPS / f"{pid}_coarse3.qml"
        if not tif.exists():
            continue
        names = dict((int(v), lab) for v, lab in re.findall(
            r'value="(\d+)"[^>]*label="([^"]+)"', qml.read_text()))
        with rasterio.open(tif) as src:
            x, y = Transformer.from_crs(4326, src.crs, always_xy=True).transform(
                g["lon"].to_numpy(), g["lat"].to_numpy())
            v = np.array([s[0] for s in src.sample(zip(x, y))])
        out[g.index.to_numpy()] = [names.get(int(c), "nodata") for c in v]
    return out


def nn_dist(train: np.ndarray, query: np.ndarray, exclude_self=False) -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=2 if exclude_self else 1).fit(train)
    d, _ = nn.kneighbors(query)
    return d[:, 1] if exclude_self else d[:, 0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", default="s1", help="s1 (independent) or s0 (pilot)")
    ap.add_argument("--q", type=float, default=0.95)
    args = ap.parse_args()

    g = pd.read_parquet(COV / f"aef_global_points_{args.sample}.parquet")
    pts = pd.read_csv(COV / f"global_points_{args.sample}.csv")
    g = pts.merge(g.drop(columns=[c for c in ("lon", "lat", "patch_id") if c in g]),
                  on="pid", how="inner")
    cols = emb_cols(g)
    assert len(cols) == 128, len(cols)
    g = g.dropna(subset=cols).reset_index(drop=True)
    G = g[cols].to_numpy("float32")

    F = L.Frames(extra=True)
    fr = F.frame
    patches = pd.read_parquet(COV / "patches_s1.parquet" if args.sample == "s1"
                              else project_data_dir("patches") / "patches.parquet")
    inside = np.zeros(len(fr), bool)
    for p in patches.itertuples():
        inside |= (fr["lon"].between(p.west, p.east)
                   & fr["lat"].between(p.south, p.north)).to_numpy()
    print(f"training rows inside a sample patch: {inside.sum()} "
          f"({fr.loc[inside, 'PLOTID'].map(F.pool_of).fillna('base/round1').value_counts().to_dict()})")
    g["map_class"] = model_class(g)
    is_base = fr["PLOTID"].isin(set(F.base.frame["PLOTID"])).to_numpy()
    pool = fr["PLOTID"].map(F.pool_of).fillna("base").to_numpy()
    pool[(pool == "base") & ~is_base] = "round1"
    X = fr[cols].to_numpy("float32")
    base = X[is_base]
    tau = np.quantile(nn_dist(base, base, exclude_self=True), args.q)
    print(f"global sample {len(G):,} px; base plots {len(base):,}; tau (q{args.q}) = {tau:.3f}")

    sets = {"base": is_base, "base+round1": np.isin(pool, ["base", "round1"])}
    for p in L.EXTRA_POOLS:
        sets[f"base+{p}"] = np.isin(pool, ["base", p])
    sets["base+all"] = np.ones(len(fr), bool)
    lat_band = pd.cut(g["lat"], [-60, -23.5, 23.5, 50, 90],
                      labels=["south", "tropics", "north-temperate", "boreal/arctic"])
    rows, dist = [], {}
    for name, m in sets.items():
        d = nn_dist(X[m], G)
        dist[name] = d
        unc = d > tau
        rec = {"train_set": name, "rows": int(m.sum()), "uncovered": unc.mean(),
               "median_d": float(np.median(d))}
        for b in lat_band.cat.categories:
            rec[f"unc_{b}"] = unc[lat_band == b].mean()
        rows.append(rec)
    t = pd.DataFrame(rows)
    by_cls = pd.DataFrame({k: pd.Series(v > tau).groupby(g["map_class"]).mean()
                           for k, v in dist.items()})
    by_cls.insert(0, "share_of_globe", g["map_class"].value_counts(normalize=True))
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(t.to_string(index=False))
        print("\nuncovered share by the deployed map's class at the pixel:")
        print(by_cls.sort_values("share_of_globe", ascending=False).to_string())
    sfx = args.sample
    t.to_csv(COV / f"coverage_by_set_{sfx}.csv", index=False)
    by_cls.to_csv(COV / f"coverage_by_class_{sfx}.csv")
    pd.DataFrame({"pid": g["pid"], "lon": g["lon"], "lat": g["lat"],
                  "model_class": g["map_class"],
                  **{f"d_{k}": v for k, v in dist.items()}}).to_parquet(
        COV / f"coverage_distances_{sfx}.parquet")
    print(f"\nwrote {COV}/coverage_by_set_{sfx}.csv, coverage_by_class_{sfx}.csv")


if __name__ == "__main__":
    main()
