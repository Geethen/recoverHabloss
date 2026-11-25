"""Audit-sampler posteriors from the best four-class Nature model, nine-class read.

The model is `infer_nature4.py`'s: a class-wise weighted ensemble of three
AlphaEarth-only networks (M1 and M3 siamese, state-pretrained; M2 the deployed
recipe on the flat four-class target), trained to the campaign cribsheet. Its
four-class posterior P(loss/gain/stable/other) is fixed by the ensemble, and the
nine coarse3 transitions are composed from it by the chain rule with the
siamese members' within-group split (`infer_nature4.compose_nine`) -- summed
back to groups, the nine-class posterior IS the four-class one.

Two pools, as in `audit_posteriors.py` (which this supersedes for the sampler):

* ``orig`` -- the base frame, from the members' CACHED out-of-fold posteriors
  (`nature4_lab/oof`, the lab's folds, 15 seeds). No refit: these are exactly
  the posteriors the class-wise weights are fitted on.
* ``b1``   -- the 144 round-one points, predicted by the members fitted on every
  base plot (`infer_nature4.fit_members`), so no point scores itself.

Per seed the ensemble and the composition are formed first, then entropy and
mutual information are taken over seeds -- so `mutual_info` is the seed
disagreement of the deployed ensemble, not of one member.

Usage::

    TMPDIR=... python src/audit_posteriors_nature4.py --fit-seeds 5
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
import warnings
from datetime import date
from pathlib import Path

os.environ.setdefault("NATURE4_DEF", "crib")

import numpy as np
import pandas as pd

import infer_nature4 as N
import round1_refit as r1
from audit_posteriors import entropy_mi
from nature4_lab import LEVEL, load_arm, to_level
from project_paths import project_data_dir
from twotower_lab import S2_MASK, load_context

OUT_DIR = project_data_dir("label_audit")
SIAMESE = [k for k, (_, sp) in N.MEMBERS.items() if sp["kind"] != "flat4"]


def ensemble_nine(P: np.ndarray, W: np.ndarray, fine: dict) -> tuple[np.ndarray, np.ndarray, list]:
    """One seed: member four-class posteriors P (m, n, 4) -> (q (n, 4), p9 (n, 9), names)."""
    q = (P * W[:, None, :]).sum(0)
    q = q / np.clip(q.sum(1, keepdims=True), 1e-12, None)
    classes = [f[1] for f in fine.values()]
    assert all(c == classes[0] for c in classes), "siamese members disagree on class order"
    p9, names = N.compose_nine(q, fine)
    return q, p9, names


def orig_from_cache(seeds, W):
    """Per seed (q, p9), from the cached OOF posteriors of the three members."""
    out = []
    for s in seeds:
        P, fine = [], {}
        for name, (arm, _) in N.MEMBERS.items():
            probs, classes = load_arm(arm, s)
            P.append(to_level(probs, classes))
            if name in SIAMESE:
                fine[name] = (np.asarray(probs, "float64"), list(classes))
        q, p9, names = ensemble_nine(np.stack(P), W, fine)
        out.append((q, p9))
    return out, names


def b1_from_fits(base_ctx, seeds, W, frame_b1):
    """Per seed (q, p9) for the round-one rows, members fitted on every base plot."""
    fitted = N.fit_members(base_ctx, seeds)
    fr = frame_b1.copy()
    fr[S2_MASK] = 0.0                       # the served read: detail gate off
    out = []
    for k, s in enumerate(seeds):
        P, fine = [], {}
        for name, (cols, models) in fitted.items():
            m = models[k]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p, _ = m._probs(fr)
            classes = list(m.fine_classes_)
            P.append(to_level(p, classes))
            if name in SIAMESE:
                fine[name] = (np.asarray(p, "float64"), classes)
        q, p9, names = ensemble_nine(np.stack(P), W, fine)
        out.append((q, p9))
    return out, names


def summarise(per_seed, names, ids, truth, pool):
    """One row per point: seed-mean nine- and four-class posteriors, entropy, MI."""
    Q = np.stack([q for q, _ in per_seed])            # (seed, n, 4)
    P9 = np.stack([p for _, p in per_seed])           # (seed, n, 9)
    ent9, mi9 = entropy_mi(P9)
    ent4, mi4 = entropy_mi(Q)
    mean9 = P9.mean(0)
    mean4 = Q.mean(0)
    col = {c: i for i, c in enumerate(names)}
    p_assigned = np.array([mean9[i, col[t]] if t in col else np.nan
                           for i, t in enumerate(truth)])
    df = pd.DataFrame({"PLOTID": ids, "pool": pool, "truth": truth,
                       "entropy": ent9, "mutual_info": mi9, "p_assigned": p_assigned,
                       "pred": np.array(names)[mean9.argmax(1)],
                       "entropy4": ent4, "mutual_info4": mi4,
                       "pred4": np.array(LEVEL)[mean4.argmax(1)]})
    for j, c in enumerate(names):
        df[f"p::{c}"] = mean9[:, j]
    for j, g in enumerate(LEVEL):
        df[f"q::{g}"] = mean4[:, j]
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oof-seeds", type=int, default=15,
                    help="cached OOF seeds for the original frame (and the weights)")
    ap.add_argument("--fit-seeds", type=int, default=5,
                    help="seeds fitted on all base plots to score round one")
    ap.add_argument("--out", type=Path,
                    default=OUT_DIR / f"posteriors_nature4_{date.today():%Y%m%d}.parquet")
    args = ap.parse_args()
    summary = args.out.with_name(args.out.stem + "_summary.parquet")
    for p in (args.out, summary):
        if p.exists():
            raise SystemExit(f"{p} exists; not overwriting (CIFS)")
    t0 = time.time()

    oof_seeds = list(range(args.oof_seeds))
    W, eq, fit = N.classwise_weights(oof_seeds)
    print(f"class-wise weights (rows {list(N.MEMBERS)}, cols {LEVEL}):\n{W}\n"
          f"OOF macro-F1 equal {eq['macro_f1']:.4f} -> weighted {fit['macro_f1']:.4f}",
          flush=True)

    base_ctx = load_context()
    base = base_ctx.view("full")
    orig, names = orig_from_cache(oof_seeds, W)
    assert orig[0][0].shape[0] == len(base.frame), "OOF cache rows != base frame rows"
    s_orig = summarise(orig, names, base.frame.PLOTID.astype(str).to_numpy(),
                       base.target.to_numpy(), "orig")
    acc = (s_orig.pred == s_orig.truth).mean()
    print(f"orig: {len(s_orig)} plots, nine-class OOF accuracy {acc:.3f}", flush=True)

    r1.use_label_set("dina")
    with tempfile.TemporaryDirectory() as tmp:
        aef_p, s2_p = r1.combined_inputs(Path(tmp))
        ctx = load_context(input_path=aef_p, s2_path=s2_p)
    full = ctx.view("full")
    new_ids = set(pd.read_parquet(r1.NEW_AEF).PLOTID.astype(str))
    is_new = full.frame.PLOTID.astype(str).isin(new_ids).to_numpy()
    frame_b1 = full.frame.loc[is_new]
    b1, names_b1 = b1_from_fits(base_ctx, list(range(args.fit_seeds)), W, frame_b1)
    assert names_b1 == names
    s_b1 = summarise(b1, names, frame_b1.PLOTID.astype(str).to_numpy(),
                     full.target.to_numpy()[is_new], "b1")
    print(f"b1: {len(s_b1)} plots, nine-class accuracy {(s_b1.pred == s_b1.truth).mean():.3f}",
          flush=True)

    out = pd.concat([s_orig, s_b1], ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(summary)
    # The long per-seed table is not kept: the summary is what the sampler reads,
    # and the cached OOF it came from is already on disk.
    meta = {"model": "infer_nature4 class-wise ensemble, nine-class chain-rule read",
            "members": {k: v[0] for k, v in N.MEMBERS.items()},
            "classwise_weights": {k: dict(zip(LEVEL, map(float, W[i])))
                                  for i, k in enumerate(N.MEMBERS)},
            "oof_seeds": oof_seeds, "fit_seeds": list(range(args.fit_seeds)),
            "nine_classes": names, "four_classes": list(LEVEL),
            "rows": {"orig": len(s_orig), "b1": len(s_b1)},
            "accuracy_nine": {"orig": float(acc),
                              "b1": float((s_b1.pred == s_b1.truth).mean())},
            "runtime_s": round(time.time() - t0, 1)}
    summary.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {summary} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
