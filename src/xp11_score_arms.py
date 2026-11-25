"""XP11: OOF-score only the XP11 arms (``label_policy_lab --report`` re-scores every arm in the
cache, hours), then the harm rule against H_a10_W1ac25 on the merged table.

    $G src/xp11_score_arms.py --arms H_aaq100_wmb ... --verdict
Rows go to ``<RES>/<tag>/per_xp11.csv`` (arm, seed); base and the XP10 reference arm are read from
``per_seed.csv``.
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("NATURE4_DEF", "crib")

import pandas as pd

import external_screen_report as E
import label_policy_lab as L

BASE, REF = "H_a10_W1ac25", "H_rvr40c_05_wmb"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="20261118b")
    ap.add_argument("--arms", nargs="*", default=[])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(15)))
    ap.add_argument("--verdict", action="store_true")
    a = ap.parse_args()
    out = L.RES / a.tag / "per_xp11.csv"
    have = pd.read_csv(out) if out.exists() else pd.DataFrame()
    if a.arms:
        F = L.Frames(extra=True)
        pts = pd.read_parquet(L.POOL / f"label_points_{a.tag}.parquet")
        rows = []
        for arm in a.arms:
            for s in a.seeds:
                if len(have) and ((have.arm == arm) & (have.seed == s)).any():
                    continue
                if all(L.cache_path(a.tag, arm, m, s).exists() for m in L.N.MEMBERS):
                    rows.append(L.score_arm(F, pts, a.tag, arm, s))
            print(arm, "scored", sum(r["arm"] == arm for r in rows), flush=True)
        have = pd.concat([have, pd.DataFrame(rows)], ignore_index=True)
        have.to_csv(out, index=False)
    if a.verdict:
        old = pd.read_csv(L.RES / a.tag / "per_seed.csv")
        per = pd.concat([old[old.arm.isin([BASE, REF])], have], ignore_index=True).drop_duplicates(["arm", "seed"])
        small = E.small_classes(a.tag)
        v = E.verdicts(per, BASE, a.seeds, small)
        v.to_csv(L.RES / a.tag / "external_verdicts_xp11.csv", index=False)
        with pd.option_context("display.width", 250, "display.max_colwidth", 140,
                               "display.float_format", "{:+.4f}".format):
            print(v[["arm", "passes", "d_macro_f1", "up_macro_f1", "d_macro9_f1", "up_macro9_f1", "worst", "fails"]].to_string(index=False))


if __name__ == "__main__":
    main()
