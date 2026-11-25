"""XP12 report: state-pair arms and S3 (nature4 pool) arms, paired per seed.

    $G src/semisup_report.py --seeds 0 1 2 3 4 [--s3]
Reads semisup/<tag>/per_seed.csv (state arms; ``semisup_lab.py --report``) and the
label_policy_lab OOF caches of the references H_a10_W1ac25 / H_a10_W1ac25_wmb /
H_s3* arms (``label_policy_lab.score_arm``).  Writes semisup/<tag>/paired.csv.
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("NATURE4_DEF", "crib")
import numpy as np
import pandas as pd

import label_policy_lab as L
import semisup_lab as S

REFS = ("H_a10_W1ac25", "H_a10_W1ac25_wmb")
KEYS = ["macro_f1", "macro9_f1", "f1_loss", "f1_gain", "f1_stable", "f1_other", "change9_f1",
        "f1_Artificial -> Cropland", "f1_Cropland -> Nature", "f1_Artificial -> Artificial",
        "f1_Cropland -> Cropland", "acc9", "clean_acc9", "cost_macro9_f1"]


def ens_rows(F, pts, tag, arms, seeds):
    rows = []
    for a in arms:
        for s in seeds:
            if all(L.cache_path(tag, a, m, s).exists() for m in ("M1", "M2", "M3")):
                rows.append(L.score_arm(F, pts, tag, a, s))
    return pd.DataFrame(rows)


def paired(per, arm, base, keys=KEYS):
    g, b = per[per.arm == arm].set_index("seed"), per[per.arm == base].set_index("seed")
    common = g.index.intersection(b.index)
    out = {"arm": arm, "vs": base, "n": len(common)}
    for k in keys:
        if k in g and len(common):
            d = g.loc[common, k] - b.loc[common, k]
            out[f"d_{k}"], out[f"up_{k}"] = d.mean(), f"{int((d > 0).sum())}/{len(d)}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="20261118b")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--s3", action="store_true")
    a = ap.parse_args()
    ctx = S.Ctx(a.tag, extra=a.s3)
    F, pts = ctx.F, ctx.pts.reset_index()
    seeds = a.seeds
    state = pd.read_csv(S.RES / a.tag / "per_seed.csv")
    state = state[state.seed.isin(seeds)]
    ens = ens_rows(F, pts, a.tag, list(REFS) + sorted(d.name for d in (L.RES / a.tag).iterdir()
                                                       if d.name.startswith("H_s3")), seeds)
    allp = pd.concat([state, ens], ignore_index=True)
    allp.to_csv(S.RES / a.tag / "all_scores.csv", index=False)
    lines = []
    sa = sorted(state.arm.unique())
    for arm in sa:
        for base in ("S0", "S1"):
            if arm != base and base in sa:
                lines.append(paired(allp, arm, base))
        if arm.startswith("S2"):
            ctl = arm.replace("S2", "C2")
            if ctl in sa:
                lines.append(paired(allp, arm, ctl))
        for ref in REFS:
            lines.append(paired(allp, arm, ref))
    for arm in sorted(set(ens.arm) - set(REFS)):
        for ref in REFS:
            lines.append(paired(allp, arm, ref))
        ctl = {"H_s3b_pseudo": "H_s3e_pseudo_ctl", "H_s3c_endopseudo": "H_s3d_endo_ctl"}.get(arm)
        if ctl and ctl in set(ens.arm):
            lines.append(paired(allp, arm, ctl))
    import external_screen_report as X
    if set(ens.arm) - set(REFS):
        for base in REFS:
            sub = allp[allp.arm.isin([base] + [x for x in ens.arm.unique() if x.startswith("H_s3")])]
            v = X.verdicts(sub, base, seeds, X.small_classes(a.tag))
            print(f"\nharm rule vs {base}, seeds {seeds}")
            print(v.to_string(index=False))
            v.to_csv(S.RES / a.tag / f"harm_vs_{base}.csv", index=False)
    df = pd.DataFrame(lines)
    df.to_csv(S.RES / a.tag / "paired.csv", index=False)
    means = allp.groupby("arm")[KEYS].mean()
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.4f}".format):
        print(means.to_string())
        show = ["arm", "vs", "n"] + [c for k in ("macro_f1", "macro9_f1", "f1_loss", "f1_gain", "change9_f1",
                                                  "f1_Artificial -> Cropland") for c in (f"d_{k}", f"up_{k}")]
        print(df[show].to_string(index=False))


if __name__ == "__main__":
    main()
