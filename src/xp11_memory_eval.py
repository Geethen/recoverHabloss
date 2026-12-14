"""XP11 T4: point-level read of the hard-negative memory gate, unconditional vs restricted to
pixels the base decodes as Artificial -> Artificial.

One fit of ``H_a10_W1ac25`` (5 seeds, frozen weights); the members run once per point set and
every gate variant is applied to the same four-class / fine posteriors. Point sets:
  * holdout river points (``rvh_*``): N->N and A->A rates, and the base-A->A subset;
  * labelled base plots (cribsheet labels): per TRUE class, the share the gate touches (g > 0)
    and the share read as that class afterwards (in-sample like XP10's ``mem_sweep``).

    $G src/xp11_memory_eval.py --out data/external/river_beds/xp11_memory_eval.json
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
from infer_nature4 import LEVEL, MEMBERS  # noqa: E402

MEMDIR = Path(L.D) / "external" / "hard_negatives" / "memory_xp11"


def posteriors(fitted, W, bands, cols, batch=50_000):
    valid = np.isfinite(bands).all(0)
    siam = [k for k, (_, sp) in MEMBERS.items() if sp["kind"] != "flat4"]
    P, fine = I.predict_members(fitted, bands, cols, valid, batch, fine_for=siam)
    q = (P * W[:, None, :]).sum(0)
    q = q / np.clip(q.sum(1, keepdims=True), 1e-12, None)
    return q, fine, valid


def gated_read(q, fine, bands, cols, valid, mem, tau, width, only_from):
    g, _ = I.memory_gate(bands, cols, valid, mem, tau, width)
    if only_from:
        g = I.restrict_gate(g, q, fine, only_from, valid)
    e = np.zeros(4, "float32")
    e[LEVEL.index("stable")] = 1.0
    q2 = (1 - g[:, None]) * q + g[:, None] * e
    p9, u9 = I.compose_nine(q2, fine)
    return np.array(u9)[p9.argmax(1)], g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--taus", nargs="+", type=float, default=[0.80, 0.85, 0.90])
    ap.add_argument("--width", type=float, default=0.10)
    a = ap.parse_args()
    ctx = I.load_context()
    seeds = list(range(a.seeds))
    fitted = I.fit_members_policy("20261118b", "H_a10_W1ac25", seeds)
    W, _, _ = I.classwise_weights_policy("20261118b", "H_a10_W1ac25", seeds)
    H = Path(L.D) / "external" / "hard_negatives"
    hold = pd.concat([pd.read_parquet(H / f"aef_hardneg_river_{t}_holdout.parquet") for t in ("r40c", "r11c")],
                     ignore_index=True)
    hb = np.ascontiguousarray(hold[ctx.aef_cols].astype("float64").to_numpy().T.astype("float32"))
    v = ctx.view("full")
    from nature4_crib import maybe_crib
    lab = np.asarray(maybe_crib(v.frame, v.target))
    lab = np.array([("Nature -> Nature" if x == "Nature -> Logged" else x) for x in lab], dtype=object)
    lb = np.ascontiguousarray(v.frame[ctx.aef_cols].astype("float64").to_numpy().T.astype("float32"))
    qh, fh, vh = posteriors(fitted, W, hb, ctx.aef_cols)
    ql, fl, vl = posteriors(fitted, W, lb, ctx.aef_cols)
    base_h, _ = gated_read(qh, fh, hb, ctx.aef_cols, vh, np.zeros((1, 128), "float32") + 1e-3, 2.0, 0.1, None)
    base_l, _ = gated_read(ql, fl, lb, ctx.aef_cols, vl, np.zeros((1, 128), "float32") + 1e-3, 2.0, 0.1, None)
    aa_h = base_h == "Artificial -> Artificial"
    res = {"n_holdout": int(vh.sum()), "n_labelled": int(vl.sum()),
           "base": {"holdout_NN": float((base_h == "Nature -> Nature").mean()), "holdout_AA": float(aa_h.mean()),
                    "n_base_AA_holdout": int(aa_h.sum())}, "variants": {}}
    classes = [c for c in sorted(set(lab)) if (lab == c).sum() >= 30]
    for mname in ("aa_train", "rd_train", "aacc_train"):
        mem = I.load_memory([MEMDIR / f"{mname}.parquet"])
        for only in (None, "AA"):
            for tau in a.taus:
                key = f"{mname}|{'AAonly' if only else 'uncond'}|tau{tau:.2f}"
                rh, gh = gated_read(qh, fh, hb, ctx.aef_cols, vh, mem, tau, a.width, only)
                rl, gl = gated_read(ql, fl, lb, ctx.aef_cols, vl, mem, tau, a.width, only)
                r = {"holdout_NN": float((rh == "Nature -> Nature").mean()),
                     "holdout_AA": float((rh == "Artificial -> Artificial").mean()),
                     "holdout_g>0": float((gh > 0).mean()),
                     "fixed_of_baseAA": float((rh[aa_h] == "Nature -> Nature").mean()),
                     "touched_by_class": {}, "served_as_true": {}, "served_as_true_base": {}}
                for c in classes:
                    m = (lab == c) & vl
                    r["touched_by_class"][c] = round(float((gl[m] > 0).mean()), 4)
                    r["served_as_true"][c] = round(float((rl[m] == c).mean()), 4)
                    r["served_as_true_base"][c] = round(float((base_l[m] == c).mean()), 4)
                res["variants"][key] = r
                print(key, {k: round(x, 4) for k, x in r.items() if not isinstance(x, dict)},
                      "CC touched", r["touched_by_class"].get("Cropland -> Cropland"),
                      "AA touched", r["touched_by_class"].get("Artificial -> Artificial"), flush=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
