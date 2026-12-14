"""XP11: assemble xp11_results.json -- OOF harm rule, point reads, map ratios + target metrics.

    $G src/xp11_assemble.py --maps <scratch>/xp11/river_results.json --out data/external/river_beds/xp11_results.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("NATURE4_DEF", "crib")

RET = ["oslo", "p0000", "p0011", "p0096", "p0027", "p0002", "p0018", "p0066", "p0088", "p0030"]
CLEAN = ["p0004", "p0007", "p0013", "p0053", "cov_p0026"]
CHG = ["AA", "AC", "AN", "CA", "CC", "CN", "NA", "NC"]
O = Path(__file__).resolve().parents[1] / "data" / "external" / "river_beds"
BASE = "H_a10_W1ac25"


def ratio(a, b, k, min_base=2000):
    return round(a[k] / b[k], 3) if b.get(k, 0) >= min_base else None


def map_row(c: dict, ref: dict) -> dict:
    r = {}
    for k in ("CC", "AA"):
        v = {p: ratio(c[p], ref[p], k) for p in RET if p in c and p in ref}
        vals = [x for x in v.values() if x is not None]
        r[k] = {"by_aoi": v, "min": min(vals), "max": max(vals)}
    nn = lambda d: sum(d[k] for k in CHG)  # noqa: E731
    r["target"] = {p: {"AA": c[p]["AA"], "CC": c[p]["CC"], "nonNN": nn(c[p]), "ref_nonNN": nn(ref[p])}
                   for p in ("p0007", "p0008", "p0011", "p0096") if p in c and p in ref}
    r["clean_nonNN"] = {p: [nn(c[p]), nn(ref[p])] for p in CLEAN if p in c and p in ref}
    r["oslo_AA"] = [c["oslo"]["AA"], ref["oslo"]["AA"]]
    r["cov_p0026_four_loss"] = [c.get("cov_p0026", {}).get("four_loss"), ref.get("cov_p0026", {}).get("four_loss")]
    return r


def oof(per: pd.DataFrame, arms, seeds):
    cols = ["macro_f1", "macro9_f1", "f1_Cropland -> Cropland", "f1_Artificial -> Artificial",
            "f1_Artificial -> Cropland", "f1_Cropland -> Nature", "f1_Nature -> Nature",
            "f1_gain", "f1_loss", "clean_acc9"]
    g = per[per.seed.isin(seeds)].set_index(["arm", "seed"])
    b = g.loc[BASE]
    out = {}
    for a in arms:
        if a not in g.index.get_level_values(0):
            continue
        x = g.loc[a]
        com = x.index.intersection(b.index)
        out[a] = {"n_seeds": len(com)}
        for c in cols:
            if c in x:
                d = x.loc[com, c] - b.loc[com, c]
                out[a][c] = {"d": round(float(d.mean()), 4), "up": f"{int((d > 0).sum())}/{len(d)}"}
    return out


AGY = {
    "review_1_pool": {
        "fixed": ["stage_big drew phantom holdout centres when --holdout-share 0 (r12 lost coverage, no leakage)",
                  "braided/bare stratum targets were cumulative (now per stratum; reaches already drawn)",
                  "restrict_gate: also requires four-class arg-max == other, and valid pixels",
                  "--hardneg-mem-only-from without --hardneg-mem now errors",
                  "build_misread_arms no longer loads the unfiltered rvt_r40 pool",
                  "added controls: land-cover-stratified (H_rds100), reach-multiplicity-matched (H_rdr100), "
                  "built-up-clean A->A rows (H_aanb100), and an own-seed-block read of every arm (seeds 5-9)"],
        "unfixed_documented": ["holdout reaches cluster (22 clusters + 15 old reaches) and r11 holdout has 0 bare-seeded reaches (easier than train)",
                               "candidates.csv reused for r11/r12 (masked-band candidate bias; min separation 10 km in r12)",
                               "centre-to-centre 200 km ignores the 3 km discs: 25 eligible train points in 2 reaches sit at 197.7-200 km",
                               "84.9% of holdout A->A points have cosine >= 0.80 to an eligible train A->A point (interpolation, not novel river types)",
                               "A->A selection enriches Dynamic World built > 0.10 (11% vs 3.3%); H_aanb100 shows it is not what drives the results",
                               "same-seed (0-4) selection: base seeds 5-9 turn 19% of the selected holdout A->A reads into N->N unaided"]},
    "review_2_results": {
        "fixed": ["results file was stale/incomplete (acq50/rdc50 lacked p0030/p0096 after OOM) -> reran, reassembled",
                  "added H_a10_W1ac25_wmb (OOF, points, maps s0/s5): every _wmb arm shares a _wmb shift vs R0; contrasts now vs the wmb base",
                  "refit-weights maps added for the headline arm and its control",
                  "dead tautological test line; stratified_control top-up; reach-matched docstring"],
        "unfixed_documented": ["restrict_gate x sharpen_stable halo (agy: +567 Oslo / +1,388 p0066 NN->AA flips at t0.80, not independently verified); memory is negative on maps regardless",
                               "labelled-plot reads are in-sample (as XP10 mem_sweep)",
                               "H_rd05 and H_rdq* are different random draws; rd_train memory is H_rd05's rows",
                               "R3 reference keeps reach rv021 (22 rows, 125 km from a holdout reach)",
                               "5 seeds and refit class-weights differ between s0 and s5 blocks; raw counts are only comparable within a block",
                               "OOF per-fold dose differs between concentrated (A->A) and uniform (control) pools under 20-degree block exclusion"]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tag", default="20261118b")
    a = ap.parse_args()
    import label_policy_lab as L
    maps = json.loads(a.maps.read_text())["maps"]
    res = {"pool": json.loads((O / "xp11_pool.json").read_text()),
           "arms_manifest": json.loads((O / "xp11_arms_manifest.json").read_text())}
    floor = map_row(maps["R0s5"]["counts"], maps["R0"]["counts"])
    res["floor_R0s5_vs_R0"] = floor
    res["maps"] = {}
    for n, m in maps.items():
        if n in ("R0", "R0s5") or not (n.endswith(("_s0", "_s5", "_s0r")) or n.startswith("mem_") or n.startswith("R3")):
            continue
        ref = maps["R0s5" if n.endswith("_s5") else "R0"]["counts"]
        res["maps"][n] = map_row(m["counts"], ref)
    # agy review 2: every `_wmb` arm differs from R0 by the `_wmb` training itself; the clean
    # contrast is against H_a10_W1ac25_wmb (no extra rows), same seed block
    res["floor_base_wmb_s5_vs_s0"] = map_row(maps["base_wmb_s5"]["counts"], maps["base_wmb_s0"]["counts"])
    res["vs_base_wmb"] = {}
    for n, m in maps.items():
        # only `_wmb`-trained arms are comparable with the wmb base (R1/R2/R4 are plain, memory runs sit on R0)
        if n.startswith(("R0", "mem_", "base_wmb", "R1", "R2", "R4")):
            continue
        blk = "base_wmb_s5" if n.endswith("_s5") else "base_wmb_s0"
        res["vs_base_wmb"][n] = map_row(m["counts"], maps[blk]["counts"])
    res["wmb_alone_vs_R0"] = {"s0": map_row(maps["base_wmb_s0"]["counts"], maps["R0"]["counts"]),
                              "s5": map_row(maps["base_wmb_s5"]["counts"], maps["R0s5"]["counts"])}
    old = pd.read_csv(L.RES / a.tag / "per_seed.csv")
    per = pd.concat([old[old.arm == BASE], pd.read_csv(L.RES / a.tag / "per_xp11.csv")], ignore_index=True)
    arms = sorted(x for x in per.arm.unique() if x.startswith(("H_aa", "H_rd", "H_ac", "H_rvr40c_05_wmb")))
    res["oof_15"] = oof(per, arms, list(range(15)))
    vf = L.RES / a.tag / "external_verdicts_xp11.csv"
    if vf.exists():
        v = pd.read_csv(vf)
        res["harm_rule"] = {r.arm: {"passes": bool(r.passes), "fails": r.fails if isinstance(r.fails, str) else ""}
                            for r in v.itertuples() if r.arm in arms}
    for f, k in (("xp11_arm_points.json", "points"), ("xp11_memory_eval.json", "memory_points")):
        if (O / f).exists():
            res[k] = json.loads((O / f).read_text())
    res["agy_reviews"] = AGY
    a.out.write_text(json.dumps(res, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
