"""R4 (XP10): a learned river-bed gate -- a logistic probe on AlphaEarth.

Positives: river-bed rows (train reaches). Negatives: labelled base plots that the
served model reads as "other" for a good reason (``Artificial -> Artificial`` and
``Cropland -> Cropland``). The gate may only fire where the ensemble's arg-max is
the four-class ``other`` (``infer_nature4 --river-gate``). The threshold is the
score above which <= ``--fp`` of the labelled A->A plots score, **out of fold**
(base plots grouped by their 20-degree block, so a plot never scores itself).

    $G src/river_probe.py --train <river train parquet> --holdout <river holdout parquet> \
        --rows data/external/river_beds/rows_R0.parquet --out data/external/river_beds/probe_r40.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

YEARS = (2018, 2024)


def features(df: pd.DataFrame) -> np.ndarray:
    """Unit-norm 2018 and 2024 AlphaEarth vectors, concatenated (128-d)."""
    out = []
    for y in YEARS:
        a = df[[f"A{i:02d}_{y}" for i in range(64)]].astype("float64").to_numpy()
        out.append(a / np.linalg.norm(a, axis=1, keepdims=True))
    return np.hstack(out)


def fit_probe(X, y, C=1.0):
    from sklearn.linear_model import LogisticRegression
    mu, sd = X.mean(0), X.std(0) + 1e-6
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
    m.fit((X - mu) / sd, y)
    return {"w": m.coef_[0].astype("float32"), "b": float(m.intercept_[0]),
            "mu": mu.astype("float32"), "sd": sd.astype("float32")}


def score(p, X):
    return ((X - p["mu"]) / p["sd"]) @ p["w"] + p["b"]


def main():
    from sklearn.model_selection import GroupKFold
    import infer_nature4 as I
    from nature4_crib import crib_target
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--holdout", type=Path, required=True)
    ap.add_argument("--rows", type=Path, help="score_aef_points --save-rows output (the served read)")
    ap.add_argument("--fp", type=float, default=0.01, help="max share of labelled A->A plots that fire")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ctx = I.load_context()
    view = ctx.view("full")
    tgt = crib_target(view.frame, view.target).to_numpy()
    base = view.frame
    neg_lab = np.isin(tgt, ["Artificial -> Artificial", "Cropland -> Cropland"])
    Xb, groups = features(base)[neg_lab], base["block_id"].to_numpy()[neg_lab]
    lab_b = tgt[neg_lab]
    tr, ho = pd.read_parquet(args.train), pd.read_parquet(args.holdout)
    Xt, Xh = features(tr), features(ho)
    # out-of-fold negative scores: the probe never sees the plot it scores
    oof = np.zeros(len(Xb))
    for a, b in GroupKFold(5).split(Xb, groups=groups):
        p = fit_probe(np.vstack([Xt, Xb[a]]), np.r_[np.ones(len(Xt)), np.zeros(len(a))], args.C)
        oof[b] = score(p, Xb[b])
    aa = oof[lab_b == "Artificial -> Artificial"]
    thr = float(np.quantile(aa, 1 - args.fp))
    final = fit_probe(np.vstack([Xt, Xb]), np.r_[np.ones(len(Xt)), np.zeros(len(Xb))], args.C)
    sh = score(final, Xh)
    # the holdout reaches never touched the probe; their TPR is honest
    res = {"thr": thr, "fp_cap": args.fp, "n_train": len(Xt), "n_neg": len(Xb),
           "oof_fp_AA": float((aa > thr).mean()),
           "oof_fp_CC": float((oof[lab_b == "Cropland -> Cropland"] > thr).mean()),
           "holdout_fire": float((sh > thr).mean())}
    if args.rows is not None:
        r = pd.read_parquet(args.rows)
        r = r[r["split"] == "holdout"].reset_index(drop=True)
        assert (r["PLOTID"].to_numpy() == ho["PLOTID"].to_numpy()).all()
        other = (r["q_other"] > r[["q_loss", "q_gain", "q_stable"]].max(1)).to_numpy()
        res["holdout_read_as_other"] = float(other.mean())
        res["holdout_fire_given_other"] = float((sh[other] > thr).mean())
        res["holdout_fixed_share_of_errors"] = float(((sh > thr) & other).sum() / max(other.sum(), 1))
        by = pd.DataFrame({"reach": ho["reach_id"].to_numpy(), "fire": sh > thr, "other": other})
        res["per_holdout_reach_fire_given_other"] = {
            k: round(float(v.fire[v.other].mean()), 2) if v.other.any() else None
            for k, v in by.groupby("reach")}
    np.savez(args.out, **final, thr=thr)
    Path(args.out).with_suffix(".json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
