"""XP11: river-bed rows selected by what the deployed base model does with them.

XP10 added every river-bed point (929 rows, 33 reaches) as ``Nature -> Nature`` and found the
gain tracked total added weight, not reach count. The question here is whether the rows the
BASE already reads as ``Artificial -> Artificial`` (rivers read as built-up) carry the
gain at a fraction of the dose, and so of the cost to Cropland and built-up elsewhere.

Inputs: the per-point nine-class read of the base (``score_aef_points.py --save-rows``, one
parquet per pool file) and the training pools (``rvt_*``; holdout ``rvh_*`` rows are never
selected -- asserted). Outputs: arm tables ``<arms dir>/<name>.parquet`` = the base arm +
selected rows as N->N at ``known = 2``, and a manifest.

Arms (``--base-arm H_a10_W1ac25``; ``R3`` total weight = n(r40c train) x 0.05):
  H_aa05       A->A misreads at 0.05 per row                  (T1)
  H_aaq25/50/100  A->A misreads, total weight = 25/50/100% of R3's   (T1)
  H_rd05 / H_rdq25 / H_rdq50 / H_rdq100   SAME row count and SAME per-row weight, rows drawn
               at random from the unfiltered training pool  (T2, dose-matched control)
  H_acq<k>     A->A + C->C misreads, total weight = k% of R3's (T3; ``--t3-q``)

    $G src/build_misread_arms.py --scores data/external/river_beds/xp11_scores_base.parquet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

AA, CC = "Artificial -> Artificial", "Cropland -> Cropland"
R3_ROWS_WEIGHT = 0.05


def eligible_reaches(reaches: pd.DataFrame, buffer_km: float = 200.0) -> set:  # agy: centre-to-centre; discs add ~6 km
    """Training reaches (split == train) at least ``buffer_km`` from EVERY holdout reach.
    XP10's own old-train / old-holdout minimum was 112 km (the r80n extension only enforced
    100), so a pool that mixes all reaches would train within 112 km of a holdout reach."""
    from build_river_bed_pool import hav
    h = reaches[reaches.split == "holdout"]
    t = reaches[reaches.split == "train"]
    d = hav(t.lon.values[:, None], t.lat.values[:, None], h.lon.values[None], h.lat.values[None]).min(1)
    return set(t.reach_id[d >= buffer_km])


def select_misreads(scores: pd.DataFrame, classes, pool_of: dict) -> pd.DataFrame:
    """Training-pool rows (never holdout) whose base nine-class read is in ``classes``."""
    s = scores[scores["valid"].fillna(True)].copy()
    s["pool"] = s["PLOTID"].map(pool_of)
    assert s["pool"].notna().all(), "scored rows outside the training/holdout pools"
    s = s[s["pool"].str.startswith("rvt_")]
    assert (s["split"] == "train").all(), "a holdout row reached the selection"
    return s[s["c9"].isin(list(classes))]


def row_weight(total: float, n: int, cap: float = 1.0) -> float:
    """Per-row weight giving ``total`` added weight over ``n`` rows (capped at ``cap``)."""
    assert n > 0
    return min(cap, total / n)


def matched_control(train_ids, n: int, seed: int, exclude=()) -> np.ndarray:
    """``n`` rows drawn uniformly without replacement from the unfiltered training pool."""
    ids = np.array(sorted(set(train_ids) - set(exclude)))
    assert n <= len(ids)
    return np.random.default_rng(seed).choice(ids, n, replace=False)


def stratified_control(ann: pd.DataFrame, aa_ids, pool_ids, seed: int) -> np.ndarray:
    """agy review 1 (3): same land-cover mix as the A->A rows -- (WorldCover class, Dynamic World
    bare > 0.3) -- drawn from pool rows that are NOT themselves A->A reads, so the control has
    no misreads and the contrast is "mining misreads" vs "sampling the same kind of land"."""
    a = ann.loc[list(aa_ids)]
    key = lambda d: list(zip(d["wc"].astype(int), (d["dw_bare"] > 0.3)))  # noqa: E731
    pool = ann.loc[[p for p in pool_ids if p not in set(aa_ids)]]
    pk = pd.Series(key(pool), index=pool.index)
    rng = np.random.default_rng(seed)
    out = []
    for k, n in pd.Series(key(a)).value_counts().items():
        cand = np.array([p for p in pk.index[pk == k] if p not in set(out)])
        take = min(n, len(cand))
        out += list(rng.choice(cand, take, replace=False))
        if take < n:                                   # stratum exhausted: top up from the rest
            rest = np.array([p for p in pool.index if p not in set(out)])
            out += list(rng.choice(rest, n - take, replace=False))
    return np.array(out)


def reach_matched_control(reach_of: pd.Series, aa_ids, pool_ids, seed: int) -> np.ndarray:
    """agy review 1 (4): the A->A rows sit in few reaches (217, top 10 hold 20%). Same
    multiplicity profile: for each A->A reach with k rows draw k non-A->A rows from a random
    reach that has >= k of them (else the largest available). NOTE (agy review 2): the pool is
    every non-A->A row, so ~25% of the chosen reaches are themselves A->A reaches (their
    N->N-read rows); it matches the multiplicity, not the geography."""
    aa = set(aa_ids)
    prof = reach_of.loc[list(aa)].value_counts().sort_values(ascending=False).to_numpy()
    pool = reach_of.loc[[p for p in pool_ids if p not in aa]]
    by = {r: g.index.to_numpy() for r, g in pool.groupby(pool)}
    rng = np.random.default_rng(seed)
    left = set(by)
    out = []
    for k in prof:
        ok = [r for r in left if len(by[r]) >= k] or sorted(left, key=lambda r: -len(by[r]))[:1]
        r = ok[rng.integers(len(ok))]
        left.discard(r)
        take = min(k, len(by[r]))
        out += list(rng.choice(by[r], take, replace=False))
    return np.array(out)


def load_annotations(O: Path) -> pd.DataFrame:
    """PLOTID -> wc, dw_bare, dw_built for every pool (the *_annotated.csv written by ``filter``)."""
    parts = []
    for f, a, b in (("points_r40_annotated.csv", "rv_r40_", "rv_r40c_"), ("points_r80n_annotated.csv", "rv_r80n_", "rv_r80nc_"),
                    ("points_r11_annotated.csv", "rv_r11_", "rv_r11c_"), ("points_r12_annotated.csv", "rv_r12_", "rv_r12c_")):
        d = pd.read_csv(O / f)
        d["PLOTID"] = d.pid.str.replace(a, b, regex=False)
        parts.append(d[["PLOTID", "wc", "dw_bare", "dw_built"]])
    return pd.concat(parts).drop_duplicates("PLOTID").set_index("PLOTID")


def add_rows(base: pd.DataFrame, ids, weight: float) -> pd.DataFrame:
    assert not set(ids) & set(base["PLOTID"]), "selected rows already in the base table"
    assert len(set(ids)) == len(ids)
    add = pd.DataFrame({"PLOTID": list(ids), "label": "Nature -> Nature", "weight": weight, "known": 2})
    return pd.concat([base, add], ignore_index=True)


def plan(scores, pool_of, r3_total, qs=(0.25, 0.5, 1.0), t3_q=0.5, seed=0, per_row=0.05, eligible=None,
         ann=None):
    """{arm: (ids, weight, kind)} -- pure, so the dose arithmetic is testable.
    ``eligible``: set of reach ids allowed (the >= 200 km rule); None = all."""
    if eligible is not None:
        scores = scores[scores["reach_id"].isin(eligible)]
        keep = set(scores["PLOTID"])
        pool_of = {p: q for p, q in pool_of.items() if p in keep or q.startswith("rvh_")}
    train_ids = [p for p, q in pool_of.items() if q.startswith("rvt_")]
    aa = select_misreads(scores, [AA], pool_of)["PLOTID"].to_numpy()
    acc = select_misreads(scores, [AA, CC], pool_of)["PLOTID"].to_numpy()
    out = {}
    out["H_aa05"] = (aa, per_row, "T1")
    for q in qs:
        out[f"H_aaq{int(q * 100)}"] = (aa, row_weight(q * r3_total, len(aa)), "T1")
    out["H_rd05"] = (matched_control(train_ids, len(aa), seed), per_row, "T2")
    for q in qs:
        w = row_weight(q * r3_total, len(aa))
        out[f"H_rdq{int(q * 100)}"] = (matched_control(train_ids, len(aa), seed + 1), w, "T2")
    out[f"H_acq{int(t3_q * 100)}"] = (acc, row_weight(t3_q * r3_total, len(acc)), "T3")
    out[f"H_rdc{int(t3_q * 100)}"] = (matched_control(train_ids, len(acc), seed + 2),
                                      row_weight(t3_q * r3_total, len(acc)), "T3ctl")
    if ann is not None:                                # agy-review controls, all at R3's total weight
        w = row_weight(r3_total, len(aa))
        out["H_rds100"] = (stratified_control(ann, aa, train_ids, seed + 3), w, "T2s")
        reach_of = scores.set_index("PLOTID")["reach_id"]
        out["H_rdr100"] = (reach_matched_control(reach_of, aa, train_ids, seed + 4), w, "T2r")
        nb = np.array([p for p in aa if ann.loc[p, "dw_built"] <= 0.10])
        out["H_aanb100"] = (nb, row_weight(r3_total, len(nb)), "T1nb")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="20261118b")
    ap.add_argument("--base-arm", default="H_a10_W1ac25")
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--r3-pool", default="rvt_r40c")
    ap.add_argument("--reach-files", nargs="+",
                    default=["reaches.csv", "reaches_r80n.csv", "reaches_r11.csv", "reaches_r12.csv"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--t3-q", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--manifest", type=Path, required=True)
    a = ap.parse_args()
    import os
    os.environ.setdefault("NATURE4_DEF", "crib")
    import label_policy_lab as L
    pool_of = {}
    for name, (f, _, _) in L.EXTRA_POOLS.items():
        if name.startswith(("rvt_", "rvh_")) and name.split("_", 1)[1] != "r40":   # r40 = unfiltered (agy)
            pool_of.update({p: name for p in pd.read_parquet(f, columns=["PLOTID"])["PLOTID"]})
    scores = pd.read_parquet(a.scores)
    n_r3 = sum(1 for q in pool_of.values() if q == a.r3_pool)
    r3_total = n_r3 * R3_ROWS_WEIGHT
    O = Path(L.D) / "external" / "river_beds"
    reaches = pd.concat([pd.read_csv(O / f) for f in a.reach_files])
    elig = eligible_reaches(reaches[["reach_id", "lon", "lat", "split"]])
    pl = plan(scores, pool_of, r3_total, t3_q=a.t3_q, seed=a.seed, eligible=elig, ann=load_annotations(O))
    base = L.load_arm_table(a.tag, a.base_arm)
    man = {"r3_rows": n_r3, "r3_total_weight": r3_total, "arms": {}}
    for name, (ids, w, kind) in pl.items():
        if a.only and name not in a.only:
            continue
        path = L.POOL / f"arms_{a.tag}" / f"{name}.parquet"
        man["arms"][name] = dict(kind=kind, n=int(len(ids)), row_w=round(float(w), 5),
                                 total_w=round(float(w) * len(ids), 3),
                                 n_reaches=int(scores.set_index("PLOTID").loc[list(ids), "reach_id"].nunique()))
        if path.exists():
            print(name, "exists"); continue
        add_rows(base, ids, w).to_parquet(path)
        print(name, man["arms"][name])
    a.manifest.write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
