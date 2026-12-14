"""XP11: point-level read of trained arms on the HOLDOUT reaches and on the labelled plots.

For each arm: fit the 5-seed ensemble on all data (``fit_members_policy``), serve with the
frozen weights of ``--weights-arm`` (or the arm's own with ``--refit``), nine-class arg-max.
Reports, on the holdout river points (r40c = XP10's 15 reaches, r11c = 68 new reaches;
every holdout reach is >= 200 km from every eligible train reach): N->N rate, A->A rate, the
share of the BASE's own A->A holdout reads moved to N->N, and, on the labelled plots (in
sample, like XP10's mem_sweep), per-true-class share read as that class.

    $G src/xp11_arm_points.py --arms H_aaq100_wmb ... --out data/external/river_beds/xp11_arm_points.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("NATURE4_DEF", "crib")
import infer_nature4 as I  # noqa: E402
import label_policy_lab as L  # noqa: E402
from xp11_memory_eval import posteriors  # noqa: E402

TAG, BASE = "20261118b", "H_a10_W1ac25"


def read9(q, fine):
    p9, u9 = I.compose_nine(q, fine)
    return np.array(u9)[p9.argmax(1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=0,
                    help="agy review 1: 5 reads the arms on seeds DISJOINT from the 0-4 block the A->A rows were selected on")
    ap.add_argument("--refit", action="store_true", help="weights of the arm itself, not the base's")
    a = ap.parse_args()
    ctx = I.load_context()
    seeds = list(range(a.seed_start, a.seed_start + a.seeds))
    H = Path(L.D) / "external" / "hard_negatives"
    hold = pd.concat([pd.read_parquet(H / f"aef_hardneg_river_{t}_holdout.parquet").assign(pool=t)
                      for t in ("r40c", "r11c")], ignore_index=True)
    hb = np.ascontiguousarray(hold[ctx.aef_cols].astype("float64").to_numpy().T.astype("float32"))
    v = ctx.view("full")
    from nature4_crib import maybe_crib
    lab = np.array([("Nature -> Nature" if x == "Nature -> Logged" else x) for x in np.asarray(maybe_crib(v.frame, v.target))],
                   dtype=object)
    lb = np.ascontiguousarray(v.frame[ctx.aef_cols].astype("float64").to_numpy().T.astype("float32"))
    classes = [c for c in sorted(set(lab)) if (lab == c).sum() >= 30]
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    base_aa = None
    sel = pd.read_parquet(Path(L.D) / "external" / "river_beds" / "xp11_scores_base_all.parquet").set_index("PLOTID")
    sel_aa = (sel.reindex(hold["PLOTID"]).c9 == "Artificial -> Artificial").to_numpy()   # the 0-4 selection read
    for arm in [BASE] + [x for x in a.arms if x != BASE]:
        key = arm + ("|refit" if a.refit else "") + (f"|s{a.seed_start}" if a.seed_start else "")
        fitted = I.fit_members_policy(TAG, arm, seeds)
        W, _, _ = I.classwise_weights_policy(TAG, arm if a.refit else BASE, seeds)
        qh, fh, _ = posteriors(fitted, W, hb, ctx.aef_cols)
        ql, fl, vl = posteriors(fitted, W, lb, ctx.aef_cols)
        rh, rl = read9(qh, fh), read9(ql, fl)
        if arm == BASE and not a.refit:
            base_aa = rh == "Artificial -> Artificial"      # the base's own read on THIS seed block
        r = {"n_holdout": len(rh)}
        for name, m in (("all", np.ones(len(rh), bool)), ("old15", (hold.pool == "r40c").to_numpy()),
                        ("new68", (hold.pool == "r11c").to_numpy())):
            r[name] = {"NN": round(float((rh[m] == "Nature -> Nature").mean()), 4),
                       "AA": round(float((rh[m] == "Artificial -> Artificial").mean()), 4),
                       "CC": round(float((rh[m] == "Cropland -> Cropland").mean()), 4)}
        if base_aa is not None:
            r["baseAA_subset"] = {"n": int(base_aa.sum()), "now_NN": round(float((rh[base_aa] == "Nature -> Nature").mean()), 4),
                                  "still_AA": round(float((rh[base_aa] == "Artificial -> Artificial").mean()), 4)}
        r["selAA_subset"] = {"n": int(sel_aa.sum()), "now_NN": round(float((rh[sel_aa] == "Nature -> Nature").mean()), 4),
                             "still_AA": round(float((rh[sel_aa] == "Artificial -> Artificial").mean()), 4)}
        r["labelled_served_as_true"] = {c: round(float((rl[(lab == c) & vl] == c).mean()), 4) for c in classes}
        res[key] = r
        print(key, r["all"], r.get("baseAA_subset"), flush=True)
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
