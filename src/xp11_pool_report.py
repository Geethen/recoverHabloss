"""XP11 step 2: the misread table of the base model over every river-bed point.

Merges the per-point scores (``score_aef_points.py --save-rows``) of every pool file, labels
the pool (r40c / r80nc / r11c / r12c), and tabulates the nine-class read by pool x split
and the A->A misread counts, reaches and eligibility (>= 200 km from every holdout reach).

    $G src/xp11_pool_report.py --scores a.parquet b.parquet ... --out data/external/river_beds/xp11_pool.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import build_misread_arms as M

ABBR = {"Nature -> Nature": "NN", "Artificial -> Artificial": "AA", "Cropland -> Cropland": "CC"}


def pool_name(pid: str) -> str:
    for t in ("r40c", "r80nc", "r11c", "r12c"):
        if pid.startswith(f"rv_{t}_"):
            return t
    raise ValueError(pid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--merged", type=Path, help="write the merged score table here")
    ap.add_argument("--reach-files", nargs="+",
                    default=["reaches.csv", "reaches_r80n.csv", "reaches_r11.csv", "reaches_r12.csv"])
    a = ap.parse_args()
    O = Path(__file__).resolve().parents[1] / "data" / "external" / "river_beds"
    d = pd.concat([pd.read_parquet(p) for p in a.scores], ignore_index=True)
    d["pool"] = d.PLOTID.map(pool_name)
    d["read"] = d.c9.map(ABBR).fillna("other")
    reaches = pd.concat([pd.read_csv(O / f) for f in a.reach_files])
    elig = M.eligible_reaches(reaches[["reach_id", "lon", "lat", "split"]])
    d["eligible"] = d.reach_id.isin(elig) | (d.split == "holdout")
    res = {"n_points": len(d), "n_reaches": int(d.reach_id.nunique()), "tables": {}}
    for key, g in (("by_pool_split", d.groupby(["pool", "split"])), ("by_split", d.groupby("split"))):
        t = {}
        for k, x in g:
            k = "/".join(k) if isinstance(k, tuple) else k
            c = x.read.value_counts()
            t[k] = {"n": len(x), "reaches": int(x.reach_id.nunique()),
                    **{r: int(c.get(r, 0)) for r in ("NN", "AA", "CC", "other")},
                    **{f"{r}_rate": round(float(c.get(r, 0) / len(x)), 4) for r in ("NN", "AA", "CC", "other")}}
        res["tables"][key] = t
    tr = d[(d.split == "train")]
    te = tr[tr.eligible]
    ho = d[d.split == "holdout"]
    res["train_all"] = {"n": len(tr), "AA": int((tr.read == "AA").sum()), "AA_reaches": int(tr[tr.read == "AA"].reach_id.nunique())}
    res["train_eligible"] = {"n": len(te), "reaches": int(te.reach_id.nunique()),
                             "AA": int((te.read == "AA").sum()), "AA_reaches": int(te[te.read == "AA"].reach_id.nunique()),
                             "CC": int((te.read == "CC").sum()), "CC_reaches": int(te[te.read == "CC"].reach_id.nunique())}
    res["holdout"] = {"n": len(ho), "reaches": int(ho.reach_id.nunique()), "AA": int((ho.read == "AA").sum()),
                      "AA_reaches": int(ho[ho.read == "AA"].reach_id.nunique()), "CC": int((ho.read == "CC").sum()),
                      "NN_rate": round(float((ho.read == "NN").mean()), 4)}
    a.out.write_text(json.dumps(res, indent=1))
    if a.merged:
        d.to_parquet(a.merged)
    print(json.dumps({k: v for k, v in res.items() if k != "tables"}, indent=1))
    print(pd.DataFrame(res["tables"]["by_pool_split"]).T[["n", "reaches", "NN_rate", "AA_rate", "CC_rate", "other_rate"]])


if __name__ == "__main__":
    main()
