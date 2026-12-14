"""Does LUCAS help predict LUCAS? A 2x2 transfer test under spatial CV.

R2 found that adding the LUCAS 2018->2022 panel to training lowers four-class
F1 on RECOVER's plots. That alone cannot separate "LUCAS labels are noisy" from
"LUCAS and RECOVER define change differently". This scores both directions:

    train on                    test on held-out LUCAS     test on held-out RECOVER
    RECOVER only                     (a)                         (c)  = nature4 base
    RECOVER + LUCAS                  (b)                         (d)  = R3 pool arm
    LUCAS only                       (e)                         (f)

If (b) >> (a) while (d) < (c), LUCAS is internally consistent and the problem is
the label definition, not the data.

Spatial CV on LUCAS: 20 deg blocks hold only ~8 European blocks, so LUCAS rows
are grouped on a 2 deg grid into 5 folds (GroupKFold). RECOVER rows keep the
lab's own 5 folds. In each of 5 rounds k, every model trains on RECOVER folds !=k
and/or LUCAS folds != k, minus any training row inside a 2 deg cell or 20 deg block
held out that round, and is scored on both held-out sets. Recipe: natother (the
deployed recipe with the Natural/Other middle level), gate-off read.

    python src/lucas_transfer.py --tier insitu --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from model_zoo import HierarchicalSoftmaxNN
from nature4_lab import LEVEL, score, to_level
from nature4_pool import merged_context
from nature_dir_lab import first_level
from project_paths import project_data_dir
from twotower_lab import S2_MASK, load_context, s2off_deployed_kwargs

OUT = project_data_dir("analysis_results") / "nature4_lab"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="insitu")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    base = load_context().view("full")
    with tempfile.TemporaryDirectory(prefix="lucas_transfer_") as scratch:
        ctx, member = merged_context(Path(scratch))
    full = ctx.view("full")
    from nature4_crib import maybe_crib
    frame, target = full.frame, maybe_crib(full.frame, full.target)
    pid = frame.PLOTID.to_numpy()
    rec_pos = np.flatnonzero(np.isin(pid, base.frame.PLOTID.to_numpy()))
    assert (pid[rec_pos] == base.frame.PLOTID.to_numpy()).all()
    luc_pos = np.flatnonzero(np.isin(pid, list(member[f"lucas_{a.tier}"])))
    lon = frame.lon.astype(float).to_numpy()
    lat = frame.lat.astype(float).to_numpy()
    cell = np.floor(lon / 2).astype(int) * 1000 + np.floor(lat / 2).astype(int)
    luc_folds = list(GroupKFold(5).split(luc_pos, groups=cell[luc_pos]))
    rec_folds = base.folds
    blocks = frame.block_id.to_numpy()
    truth = np.array([first_level(t) for t in target])
    detail, kw = s2off_deployed_kwargs(ctx)
    cols = ctx.aef_cols + detail
    kw = dict(kw, middle="natother")
    print(f"RECOVER {len(rec_pos):,} | LUCAS[{a.tier}] {len(luc_pos):,} "
          f"{pd.Series(truth[luc_pos]).value_counts().to_dict()}", flush=True)

    rows = []
    for seed in a.seeds:
        preds = {arm: {"lucas": np.empty(len(luc_pos), object),
                       "recover": np.empty(len(rec_pos), object)}
                 for arm in ("recover_only", "recover+lucas", "lucas_only")}
        for k in range(5):
            l_tr, l_te = luc_pos[luc_folds[k][0]], luc_pos[luc_folds[k][1]]
            r_tr, r_te = rec_pos[rec_folds[k][0]], rec_pos[rec_folds[k][1]]
            held_cells = set(cell[l_te])
            held_blocks = set(blocks[r_te])
            ok = lambda rows: rows[~np.isin(cell[rows], list(held_cells))  # noqa: E731
                                   & ~np.isin(blocks[rows], list(held_blocks))]
            train = {"recover_only": ok(r_tr),
                     "recover+lucas": np.concatenate([ok(r_tr), ok(l_tr)]),
                     "lucas_only": ok(l_tr)}
            for arm, tr_rows in train.items():
                m = HierarchicalSoftmaxNN(cols, seed=seed, **kw)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m.fit(frame.iloc[tr_rows], target.iloc[tr_rows].to_numpy())
                    for name, te_rows, idx in (("lucas", l_te, luc_folds[k][1]),
                                               ("recover", r_te, rec_folds[k][1])):
                        x = frame.iloc[te_rows].copy()
                        x[S2_MASK] = 0.0
                        p, _ = m._probs(x)
                        p4 = to_level(p, list(m.fine_classes_))
                        preds[arm][name][idx] = np.array(LEVEL)[p4.argmax(1)]
            print(f"seed {seed} fold {k} done", flush=True)
        for arm, d in preds.items():
            for name, pos in (("lucas", luc_pos), ("recover", rec_pos)):
                s = score(truth[pos], d[name].astype(str))
                rows.append(dict(seed=seed, train=arm, test=name, tier=a.tier, **s))
        df = pd.DataFrame(rows)
        import os
        lg = os.environ.get("LUCAS_LEGEND", "cover") + (
            "_critdef" if os.environ.get("NATURE4_DEF") == "crib" else "")
        df["legend"] = lg
        df.to_csv(OUT / f"lucas_transfer_{a.tier}_{lg}.csv", index=False)
    show = ["macro_f1", "f1_loss", "f1_gain", "f1_stable", "f1_other", "acc"]
    pd.set_option("display.width", 200)
    print(df.groupby(["test", "train"])[show].mean().round(3).to_string())


if __name__ == "__main__":
    main()
