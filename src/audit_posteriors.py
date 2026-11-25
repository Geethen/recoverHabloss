"""Coarse3 / merged2 posteriors of the deployed recipe for a label-audit sampler.

Two pools, gate-off read of `s2off_centre_m3s3_bf` (see round1_refit.fit_predict):
  orig : base-frame out-of-fold posteriors (arm A of round1_refit, no round-one rows)
  b1   : the round-one "dina" points, predicted by a model fitted on every base row

Usage:  python src/audit_posteriors.py --seeds 5
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

RECIPE = "s2off_centre_m3s3_bf"


def entropy_mi(probs_by_seed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """probs_by_seed [seed, n, k] -> (entropy of the seed-mean, mutual info), natural log.

    mutual_info = H(mean_s p) - mean_s H(p_s): the seed-disagreement (epistemic) term.
    """
    p = np.asarray(probs_by_seed, dtype="float64")

    def _h(q):
        return -np.sum(np.where(q > 0, q * np.log(np.where(q > 0, q, 1.0)), 0.0), axis=-1)

    h_mean = _h(p.mean(axis=0))
    mi = h_mean - _h(p).mean(axis=0)
    return h_mean, np.maximum(mi, 0.0)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    pcols = [c for c in df.columns if c.startswith("p::")]
    mcols = [c for c in df.columns if c.startswith("pm::")]
    out = []
    for pool, g in df.groupby("pool", sort=False):
        g = g.sort_values(["PLOTID", "seed"])
        ids = g.PLOTID.unique()
        seeds = g.seed.unique()
        n, ns = len(ids), len(seeds)
        assert len(g) == n * ns, f"pool {pool}: ragged seeds"
        arr = g[pcols].to_numpy("float64").reshape(n, ns, -1).transpose(1, 0, 2)
        ent, mi = entropy_mi(arr)
        mean = arr.mean(axis=0)
        res = pd.DataFrame(mean, columns=pcols)
        res.insert(0, "PLOTID", ids)
        res.insert(1, "pool", pool)
        if mcols:
            marr = g[mcols].to_numpy("float64").reshape(n, ns, -1).mean(axis=1)
            res[mcols] = marr
        truth = g.groupby("PLOTID", sort=True).truth.first().reindex(ids).to_numpy()
        classes = [c[3:] for c in pcols]
        idx = {c: i for i, c in enumerate(classes)}
        res["truth"] = truth
        res["entropy"] = ent
        res["mutual_info"] = mi
        res["p_assigned"] = [mean[i, idx[t]] if t in idx else np.nan
                             for i, t in enumerate(truth)]
        res["pred"] = np.array(classes, dtype=object)[mean.argmax(1)]
        out.append(res)
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=f"data/label_audit/posteriors_coarse3_{datetime.now():%Y%m%d}.parquet")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    import round1_refit as r1
    from build_s2_features import CHANNELS_BASE
    from twotower_lab import S2_MASK, load_context, s2_channel_columns, s2off_deployed_kwargs

    t0 = time.time()
    r1.use_label_set("dina")
    base_ctx = load_context()
    base = base_ctx.view("full")
    with tempfile.TemporaryDirectory() as tmp:
        aef_p, s2_p = r1.combined_inputs(Path(tmp))
        ctx = load_context(input_path=aef_p, s2_path=s2_p)
    full = ctx.view("full")
    frame, target = full.frame, full.target
    new_ids = set(pd.read_parquet(r1.NEW_AEF).PLOTID)
    is_new = frame.PLOTID.isin(new_ids).to_numpy()
    base_pos, new_pos = np.flatnonzero(~is_new), np.flatnonzero(is_new)
    assert (frame.PLOTID.to_numpy()[base_pos] == base.frame.PLOTID.to_numpy()).all()
    assert (target.to_numpy()[base_pos] == base.target.to_numpy()).all()
    print(f"base {len(base_pos):,} | round one {len(new_pos)}", flush=True)

    _, kwargs = s2off_deployed_kwargs(ctx)
    detail = s2_channel_columns(ctx.s2_stat_cols, "centre_m3s3_bf", CHANNELS_BASE)
    assert len(detail) == 78, len(detail)
    kwargs["tess_columns"] = detail
    cols = ctx.aef_cols + detail

    fine_classes = sorted(set(base.truth_fine))
    merged_classes = list(base.merged_classes)
    pids = frame.PLOTID.to_numpy()
    tgt = target.to_numpy()

    def place(model, pf, pm):
        f = np.zeros((len(pf), len(fine_classes)))
        f[:, [fine_classes.index(c) for c in model.fine_classes_]] = pf
        m = np.zeros((len(pm), len(merged_classes)))
        m[:, [merged_classes.index(c) for c in model.merged_classes_]] = pm
        return f, m

    def frame_of(pool, seed, rows, pf, pm):
        d = pd.DataFrame({"PLOTID": pids[rows], "pool": pool, "seed": seed, "truth": tgt[rows]})
        return pd.concat([d,
                          pd.DataFrame(pf, columns=[f"p::{c}" for c in fine_classes]),
                          pd.DataFrame(pm, columns=[f"pm::{c}" for c in merged_classes])], axis=1)

    parts = []
    for seed in range(args.seeds):
        pf_o = np.zeros((len(base_pos), len(fine_classes)))
        pm_o = np.zeros((len(base_pos), len(merged_classes)))
        for tr, te in base.folds:
            model, pf, pm = r1.fit_predict(frame, target, cols, kwargs, seed, base_pos[tr], base_pos[te])
            f, m = place(model, pf, pm)
            pf_o[te], pm_o[te] = f, m
        parts.append(frame_of("orig", seed, base_pos, pf_o, pm_o))
        model, pf, pm = r1.fit_predict(frame, target, cols, kwargs, seed, base_pos, new_pos)
        f, m = place(model, pf, pm)
        parts.append(frame_of("b1", seed, new_pos, f, m))
        print(f"seed {seed} done ({time.time()-t0:.0f}s)", flush=True)

    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(out)
    summ = summarise(df)
    summ.to_parquet(out.with_name(out.stem + "_summary.parquet"))
    json.dump({"recipe": RECIPE, "coarse3_classes": fine_classes, "merged_classes": merged_classes,
               "seeds": args.seeds, "n_rows": int(len(df)),
               "n_rows_by_pool": df.groupby("pool").size().astype(int).to_dict(),
               "timestamp": datetime.now().isoformat(timespec="seconds"),
               "runtime_s": round(time.time() - t0, 1)},
              open(out.with_suffix(".json"), "w"), indent=2)
    print(summ.groupby("pool")[["entropy", "mutual_info"]].mean().to_string())
    print(f"wrote {out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
