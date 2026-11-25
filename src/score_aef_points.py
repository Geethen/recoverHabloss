"""Score AlphaEarth rows (hard-negative / river-bed pools) with a fitted nature4 ensemble.

The served read of a *point*: fit the three members of a label-policy arm,
average seeds, apply the frozen class-wise weights, chain-rule to nine classes,
arg-max -- exactly ``infer_nature4`` minus the raster and minus ``--sharpen``
(which needs neighbours, so a point read is the *unsharpened* map. It is NOT a bound
either way: the sharpen decode treats a narrow bar in forest as a local ridge and can
swap N->N to A->A, so read maps as well; agy review 1, accepted).

    $G src/score_aef_points.py --arm 20261118b/H_a10_W1ac25 --weights-arm H_a10_W1ac25 \
        --seeds 5 --points data/external/hard_negatives/aef_hardneg_river_r40_train.parquet \
        --out data/external/river_beds/score_R0.json

``--hardneg-mem`` applies the cosine-gated memory exactly as the map does.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import infer_nature4 as I
from infer_nature4 import LEVEL, MEMBERS


def read_points(paths, ctx):
    """(aef_bands (n_cols, n), valid, frame) for parquets carrying the A columns."""
    d = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    a = d[ctx.aef_cols].astype("float64").to_numpy().T.astype("float32")
    return np.ascontiguousarray(a), np.isfinite(a).all(0), d


def read_rows(fitted, W, ctx, aef_bands, valid, mem=None, tau=0.8, width=0.1, batch=50_000,
              only_from=None):
    """(four-class q, nine-class p9, u9, mem gate g)."""
    siam = [k for k, (_, sp) in MEMBERS.items() if sp["kind"] != "flat4"]
    P, fine = I.predict_members(fitted, aef_bands, ctx.aef_cols, valid, batch, fine_for=siam)
    q = (P * W[:, None, :]).sum(0)
    q = q / np.clip(q.sum(1, keepdims=True), 1e-12, None)
    g = np.zeros(len(q), "float32")
    if mem is not None:
        g, _ = I.memory_gate(aef_bands, ctx.aef_cols, valid, mem, tau, width)
        if only_from:
            g = I.restrict_gate(g, q, fine, only_from, valid)
        e = np.zeros(4, "float32")
        e[LEVEL.index("stable")] = 1.0
        q = (1 - g[:, None]) * q + g[:, None] * e
    p9, u9 = I.compose_nine(q, fine)
    return q, p9, u9, g


def summarise(q, p9, u9, valid, mask=None):
    m = valid if mask is None else (valid & mask)
    c4 = np.array(LEVEL)[q.argmax(1)]
    c9 = np.array(u9)[p9.argmax(1)]
    out = {"n": int(m.sum()),
           "four": {k: round(float((c4[m] == k).mean()), 4) for k in LEVEL},
           "nine": {k: round(float((c9[m] == k).mean()), 4) for k in u9 if (c9[m] == k).any()},
           "nn_frac": round(float((c9[m] == "Nature -> Nature").mean()), 4),
           "aa_or_other_frac": round(float(((c9[m] == "Artificial -> Artificial")
                                            | (c4[m] == "other")).mean()), 4)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, help="TAG/ARM")
    ap.add_argument("--weights-arm")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--points", nargs="+", type=Path, required=True)
    ap.add_argument("--hardneg-mem", nargs="+", type=Path)
    ap.add_argument("--mem-tau", type=float, default=0.80)
    ap.add_argument("--mem-width", type=float, default=0.10)
    ap.add_argument("--mem-only-from", choices=sorted(I.ONLY_FROM))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--save-rows", type=Path, help="parquet: per-point four/nine class + probs")
    args = ap.parse_args()
    tag, arm = args.arm.split("/")
    seeds = list(range(args.seeds))
    ctx = I.load_context()
    fitted = I.fit_members_policy(tag, arm, seeds)
    W, _, _ = I.classwise_weights_policy(tag, args.weights_arm or arm, seeds)
    mem = I.load_memory(args.hardneg_mem) if args.hardneg_mem else None
    a, valid, d = read_points(args.points, ctx)
    q, p9, u9, g = read_rows(fitted, W, ctx, a, valid, mem, args.mem_tau, args.mem_width,
                             only_from=args.mem_only_from)
    res = {"arm": args.arm, "weights_arm": args.weights_arm, "seeds": args.seeds,
           "hardneg_mem": [str(p) for p in args.hardneg_mem or []],
           "all": summarise(q, p9, u9, valid)}
    if "split" in d:
        for sp in sorted(d["split"].dropna().unique()):
            res[str(sp)] = summarise(q, p9, u9, valid, (d["split"] == sp).to_numpy())
    if "reach_id" in d:
        per = {}
        for r, ix in d.groupby("reach_id").groups.items():
            m = np.zeros(len(d), bool); m[d.index.get_indexer(ix)] = True
            per[r] = summarise(q, p9, u9, valid, m)["nn_frac"]
        res["per_reach_nn_frac"] = per
    args.out.write_text(json.dumps(res, indent=1))
    if args.save_rows:
        o = d[[c for c in ("PLOTID", "reach_id", "split", "lon", "lat") if c in d]].copy()
        for i, k in enumerate(LEVEL):
            o[f"q_{k}"] = q[:, i]
        o["c9"] = np.array(u9)[p9.argmax(1)]
        for j, k in enumerate(u9):                       # XP11: the nine-class posterior too
            o[f"p9_{k}"] = p9[:, j].astype("float32")
        o["valid"] = valid
        o["mem_g"] = g
        o.to_parquet(args.save_rows)
    print(json.dumps({k: v for k, v in res.items() if k != "per_reach_nn_frac"}, indent=1))


if __name__ == "__main__":
    main()
