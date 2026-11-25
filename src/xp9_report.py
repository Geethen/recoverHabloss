"""XP9: score chosen arms paired against the base arm, 15 seeds, harm rule.

``label_policy_lab.py --report`` re-scores every arm in the tag and rewrites
``per_seed.csv``; this scores only the arms asked for (from the cached OOF),
optionally with the stable/other parity-constrained weight refit, leaves
``per_seed.csv`` alone, and pairs each against the base arm taken from it.

    $G src/xp9_report.py --arms H_w10p53 H_w10p53_wbn --seeds 0 1 ... 14 \
        [--parity] --out xp9_oof.json
"""
from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("NATURE4_DEF", "crib")

import pandas as pd

import external_screen_report as R
import label_policy_lab as L


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="20261118b")
    ap.add_argument("--base-arm", default="H_a10_W1ac25")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(15)))
    ap.add_argument("--parity", action="store_true",
                    help="refit the class-wise weights with equal stable/other sums")
    ap.add_argument("--base-parity", action="store_true",
                    help="also re-score the base arm under parity (default: base as cached)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    F = L.Frames(extra=True)
    pts = pd.read_parquet(L.POOL / f"label_points_{args.tag}.parquet")
    per = pd.read_csv(L.RES / args.tag / "per_seed.csv")
    base = per[per["arm"] == args.base_arm]
    rows = [base]
    suffix = "+parity" if args.parity else ""
    if args.parity and args.base_parity:
        rows = [pd.DataFrame([L.score_arm(F, pts, args.tag, args.base_arm, s, parity=True)
                              for s in args.seeds]).assign(arm=args.base_arm)]
    for arm in args.arms:
        r = pd.DataFrame([L.score_arm(F, pts, args.tag, arm, s, parity=args.parity)
                          for s in args.seeds])
        r["arm"] = arm + suffix
        rows.append(r)
    allp = pd.concat(rows, ignore_index=True)
    allp.to_csv(args.out.replace(".json", "_per_seed.csv"), index=False)
    v = R.verdicts(allp, args.base_arm, args.seeds, R.small_classes(args.tag))
    g = allp.set_index(["arm", "seed"])
    b = g.loc[args.base_arm]
    out = []
    for arm in [a + suffix for a in args.arms]:
        a = g.loc[arm]
        com = a.index.intersection(b.index)
        d = {}
        for c in [c for c in allp.columns if c.startswith("f1_")] + ["macro_f1", "macro9_f1",
                                                                      "change9_f1", "acc9"]:
            x = a.loc[com, c] - b.loc[com, c]
            d[c] = {"d": round(float(x.mean()), 4), "n_up": int((x > 0).sum())}
        rec = v[v["arm"] == arm].iloc[0].to_dict() if (v["arm"] == arm).any() else {}
        out.append({"arm": arm, "n_seeds": len(com), "macro4": round(float(a["macro_f1"].mean()), 4),
                    "macro9": round(float(a["macro9_f1"].mean()), 4), "deltas": d,
                    "harm_pass": bool(rec.get("passes", False)), "fails": rec.get("fails", "")})
    json.dump(out, open(args.out, "w"), indent=1, default=str)
    for o in out:
        print(o["arm"], "macro4", o["macro4"], "macro9", o["macro9"], "pass", o["harm_pass"], o["fails"])
        print("  ", {k: (x["d"], x["n_up"]) for k, x in o["deltas"].items()
                     if k in ("macro_f1", "macro9_f1", "f1_loss", "f1_gain", "f1_stable", "f1_other",
                              "f1_Cropland -> Cropland", "f1_Artificial -> Artificial",
                              "f1_Nature -> Nature", "f1_Cropland -> Nature", "f1_Artificial -> Cropland")})


if __name__ == "__main__":
    main()
