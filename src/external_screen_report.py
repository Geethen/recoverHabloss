"""Apply the harm rule to the external-data arms (``build_external_arms.py``).

Reads ``label_policy_lab``'s ``per_seed.csv`` and pairs every ``X_*`` arm with
its base arm (W1ac25) seed by seed. A class FAILS if its F1 falls on average by
more than 0.01 (0.02 for classes with < 50 scored test plots) AND falls in at
least 11/15 of the seeds (the same share at other seed counts, e.g. 4/5), at
the four-class or the nine-class level. Agreed with the user 2026-11-18.

    $G src/external_screen_report.py [--seeds 0 1 2 3 4]
"""
from __future__ import annotations

import argparse
import math
import os

os.environ.setdefault("NATURE4_DEF", "crib")

import numpy as np
import pandas as pd

import label_policy_lab as L

FOUR = ["loss", "gain", "stable", "other"]


def small_classes(tag: str) -> set[str]:
    pts = pd.read_parquet(L.POOL / f"label_points_{tag}.parquet")
    t = pts["test_label"].dropna().replace({"Nature -> Logged": L.NN})
    n = t.value_counts()
    return set(n[n < 50].index)


def verdicts(per: pd.DataFrame, base_arm: str, seeds, small: set[str]) -> pd.DataFrame:
    g = per[per["seed"].isin(seeds)].set_index(["arm", "seed"])
    base = g.loc[base_arm]
    nine = sorted(c[3:] for c in per.columns
                  if c.startswith("f1_") and " -> " in c)
    classes = [("4", c, f"f1_{c}") for c in FOUR] + [("9", c, f"f1_{c}") for c in nine]
    need = math.ceil(11 / 15 * len(seeds))
    rows = []
    for arm in sorted(a for a in per["arm"].unique() if a.startswith(("X_", "C", "G_", "H_"))):
        if arm not in g.index.get_level_values(0):
            continue
        a = g.loc[arm]
        common = a.index.intersection(base.index)
        if len(common) < len(seeds):
            continue
        rec = {"arm": arm}
        fails = []
        for lvl, c, col in classes:
            d = a.loc[common, col] - base.loc[common, col]
            thr = 0.02 if (lvl == "9" and c in small) else 0.01
            down = int((d < 0).sum())
            if d.mean() < -thr and down >= need:
                fails.append(f"{c}[{lvl}] {d.mean():+.3f} ({down}/{len(d)})")
        for k in ("macro_f1", "macro9_f1", "f1_gain", "f1_loss", "clean_acc", "clean_acc9"):
            d = a.loc[common, k] - base.loc[common, k]
            rec[f"d_{k}"] = d.mean()
            rec[f"up_{k}"] = int((d > 0).sum())
        # the worst single class move, whether or not it crosses the rule
        worst = min(((a.loc[common, col] - base.loc[common, col]).mean(), f"{c}[{lvl}]")
                    for lvl, c, col in classes)
        rec["worst"] = f"{worst[1]} {worst[0]:+.3f}"
        rec["passes"] = not fails
        rec["fails"] = "; ".join(fails)
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="20261118b")
    ap.add_argument("--base-arm", default="W1ac25")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    per = pd.read_csv(L.RES / args.tag / "per_seed.csv")
    small = small_classes(args.tag)
    print("classes held to the 0.02 bound (< 50 test plots):", sorted(small))
    v = verdicts(per, args.base_arm, args.seeds, small)
    out = L.RES / args.tag / f"external_verdicts_s{len(args.seeds)}.csv"
    v.to_csv(out, index=False)
    with pd.option_context("display.width", 260, "display.max_colwidth", 120,
                           "display.float_format", "{:+.4f}".format):
        print(v[["arm", "passes", "d_macro_f1", "up_macro_f1", "d_macro9_f1",
                 "up_macro9_f1", "d_f1_gain", "worst", "fails"]].to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
