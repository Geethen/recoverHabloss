"""Refit the deployed model with labelling round one added, and read what it bought.

The deployed recipe (`s2off_centre_m3s3_bf`, gate-off read) is trained twice per
fold and seed -- once on the base frame's training rows, once on those rows plus
the round-one plots -- and both are scored on the **same base test rows**. The
base folds are the lab's own (`twotower_lab._make_view` on the base frame), so
arm A is the ledger's incumbent and the difference is paired per seed.

Leakage rule: a round-one plot joins fold k's training set only if its 20 deg
``block_id`` is not one of fold k's test blocks. Round one is a global draw, so
most of its plots sit in blocks that already have base plots.

A second read scores the round-one plots themselves, which is the only test set
here drawn on purpose at the deployed map's known errors (cov001: stable-class
confusion strata; rar001: rare-class retrieval). Arm A is the model fitted on
every base row; arm B adds the round-one plots outside the held-out plot's own
block (5-fold group split over round one by block).

Usage::

    G=/home/geethen.singh/.pixi/envs/geo
    PROJ_DATA=$G/share/proj PROJ_LIB=$G/share/proj GDAL_DATA=$G/share/gdal \\
    /home/geethen.singh/.cache/phoenix-test/venv/bin/python src/round1_refit.py --seeds 5
"""
from __future__ import annotations

import argparse
import json
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from model_zoo import DEFAULT_INPUT, HierarchicalSoftmaxNN, is_change_label, to_merged_label
from project_paths import project_data_dir
from twotower_lab import (
    S2_FEATURES, S2_MASK, load_context, s2_channel_columns, s2off_deployed_kwargs,
    score_probs,
)
from build_s2_features import CHANNELS_BASE

ROUND_DIR = project_data_dir("labels_round1")
#: Label sets: "" is agreed-or-single-reader (123 points); "dina" drops every
#: reading flagged unsure and settles a disagreement with e1 (Dina), 144 points.
LABEL_SETS = {"": "", "dina": "_dina"}
NEW_AEF = ROUND_DIR / "aef_round1_20261005.parquet"
NEW_S2 = ROUND_DIR / "s2_features_round1_20261005.parquet"
OUT = project_data_dir("analysis_results") / "round1_refit"


def use_label_set(tag: str) -> None:
    """Point the module at one label set's feature tables and output dir."""
    global NEW_AEF, NEW_S2, OUT
    sfx = LABEL_SETS[tag]
    NEW_AEF = ROUND_DIR / f"aef_round1{sfx}_20261005.parquet"
    NEW_S2 = ROUND_DIR / f"s2_features_round1{sfx}_20261005.parquet"
    OUT = project_data_dir("analysis_results") / f"round1_refit{sfx}"


def combined_inputs(tmp: Path) -> tuple[Path, Path]:
    """Base + round-one tables, written to a scratch dir (never over /data)."""
    base = pd.read_parquet(DEFAULT_INPUT)
    new = pd.read_parquet(NEW_AEF)
    new = new[[c for c in base.columns if c in new.columns]]
    missing = set(base.columns) - set(new.columns)
    assert not missing - {"geo"}, f"round-one AEF table lacks {sorted(missing)[:5]}"
    assert not set(new.PLOTID) & set(base.PLOTID)
    aef = pd.concat([base, new], ignore_index=True)
    s2 = pd.concat([pd.read_parquet(project_data_dir("embeddings", S2_FEATURES)),
                    pd.read_parquet(NEW_S2)], ignore_index=True)
    for c in s2.columns:
        if c != "PLOTID" and s2[c].dtype == object:
            s2[c] = s2[c].astype("float64")
    paths = tmp / "aef.parquet", tmp / "s2.parquet"
    aef.to_parquet(paths[0])
    s2.to_parquet(paths[1])
    return paths


def fit_predict(frame, target, cols, kwargs, seed, tr, te):
    model = HierarchicalSoftmaxNN(cols, seed=seed, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(frame.iloc[tr], target.iloc[tr].to_numpy())
        te_frame = frame.iloc[te].copy()
        te_frame[S2_MASK] = 0.0                      # the deployed read
        p_fine, p_merged = model._probs(te_frame)
    return model, p_fine, p_merged


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--labels", default="", choices=list(LABEL_SETS))
    args = ap.parse_args()
    use_label_set(args.labels)
    OUT.mkdir(parents=True, exist_ok=True)

    base_ctx = load_context()
    base = base_ctx.view("full")
    with tempfile.TemporaryDirectory() as tmp:
        aef_p, s2_p = combined_inputs(Path(tmp))
        ctx = load_context(input_path=aef_p, s2_path=s2_p)
    full = ctx.view("full")
    frame, target = full.frame, full.target

    new_ids = set(pd.read_parquet(NEW_AEF).PLOTID)
    is_new = frame.PLOTID.isin(new_ids).to_numpy()
    base_pos = np.flatnonzero(~is_new)
    new_pos = np.flatnonzero(is_new)
    # the combined frame keeps the base rows, in order, with identical targets
    assert (frame.PLOTID.to_numpy()[base_pos] == base.frame.PLOTID.to_numpy()).all()
    assert (target.to_numpy()[base_pos] == base.target.to_numpy()).all(), \
        "round one moved a class across MIN_COUNT; targets differ"
    print(f"base {len(base_pos):,} plots | round one {len(new_pos)} plots", flush=True)
    print(target.iloc[new_pos].value_counts().to_string(), flush=True)

    # Pinned to the deployed 78 with the channel filter spelled out: the working
    # tree's `s2_subset_columns` has lost its default channel axis and returns 114.
    _, kwargs = s2off_deployed_kwargs(ctx)
    detail = s2_channel_columns(ctx.s2_stat_cols, "centre_m3s3_bf", CHANNELS_BASE)
    assert len(detail) == 78, len(detail)
    kwargs["tess_columns"] = detail
    cols = ctx.aef_cols + detail
    s2_cov = float(frame[S2_MASK].to_numpy()[new_pos].mean())
    print(f"S2 present on round one: {s2_cov:.3f}", flush=True)

    blocks = frame.block_id.to_numpy()
    merged_classes = base.merged_classes
    fine_classes = sorted(set(base.truth_fine))
    rows, new_rows = [], []
    for seed in range(args.seeds):
        # --- read 1: the base OOF, with and without round one in training --
        oof = {}
        for arm in ("A_base", "B_plus_round1"):
            probs = np.zeros((len(base_pos), len(merged_classes)))
            fine = np.empty(len(base_pos), dtype=object)
            for tr, te in base.folds:
                tr_rows = base_pos[tr]
                if arm == "B_plus_round1":
                    held = set(blocks[base_pos[te]])
                    tr_rows = np.concatenate(
                        [tr_rows, new_pos[~np.isin(blocks[new_pos], list(held))]])
                model, p_fine, p_merged = fit_predict(
                    frame, target, cols, kwargs, seed, tr_rows, base_pos[te])
                probs[np.ix_(te, [merged_classes.index(c)
                                  for c in model.merged_classes_])] = p_merged
                fine[te] = np.array(model.fine_classes_, dtype=object)[p_fine.argmax(1)]
            oof[arm] = (probs, fine)
            s = score_probs(base, probs, fine)
            s.update(seed=seed, arm=arm)
            rows.append(s)
            print(f"seed {seed} {arm:14s} change_f1={s['change_f1']:.4f} "
                  f"macro_f1={s.get('macro_f1', np.nan):.4f}", flush=True)
        np.savez_compressed(OUT / f"base_oof_seed{seed}.npz",
                            **{f"{k}_probs": v[0] for k, v in oof.items()},
                            **{f"{k}_fine": np.asarray(v[1], dtype=object)
                               for k, v in oof.items()})

        # --- read 2: the round-one plots as a test set ------------------------
        _, pf, pm = fit_predict(frame, target, cols, kwargs, seed, base_pos, new_pos)
        model_fine = _.fine_classes_
        pred_a = np.array(model_fine, dtype=object)[pf.argmax(1)]
        pred_b = np.empty(len(new_pos), dtype=object)
        gkf = GroupKFold(n_splits=5)
        for ntr, nte in gkf.split(new_pos, groups=blocks[new_pos]):
            m, pf_b, _pm = fit_predict(frame, target, cols, kwargs, seed,
                                       np.concatenate([base_pos, new_pos[ntr]]),
                                       new_pos[nte])
            pred_b[nte] = np.array(m.fine_classes_, dtype=object)[pf_b.argmax(1)]
        for arm, pred in (("A_base", pred_a), ("B_plus_round1", pred_b)):
            new_rows.append(pd.DataFrame({
                "seed": seed, "arm": arm, "PLOTID": frame.PLOTID.to_numpy()[new_pos],
                "truth": target.to_numpy()[new_pos], "pred": pred}))

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(OUT / "base_metrics_per_seed.csv", index=False)
    pd.concat(new_rows, ignore_index=True).to_csv(OUT / "round1_predictions.csv", index=False)
    summarise(per_seed, pd.concat(new_rows, ignore_index=True))


KEY_METRICS = ("change_f1", "change_recall", "change_precision", "change_f1_bestt",
               "macro_f1", "bal_acc", "fine_change_f1", "focus_macro_f1")


def summarise(per_seed: pd.DataFrame, new: pd.DataFrame) -> None:
    num = [c for c in per_seed.columns
           if c not in ("seed", "arm") and pd.api.types.is_numeric_dtype(per_seed[c])]
    a = per_seed[per_seed.arm == "A_base"].set_index("seed")[num]
    b = per_seed[per_seed.arm == "B_plus_round1"].set_index("seed")[num]
    d = b - a
    table = pd.DataFrame({"A_mean": a.mean(), "B_mean": b.mean(), "delta": d.mean(),
                          "delta_sd": d.std(ddof=1), "n_pos": (d > 0).sum(),
                          "n_neg": (d < 0).sum()})
    table.to_csv(OUT / "base_paired_deltas.csv")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print("\n=== base test rows, paired B - A ===")
        print(table.round(4).to_string())

    new = new.copy()
    new["merged_t"] = new.truth.map(to_merged_label)
    new["merged_p"] = new.pred.map(to_merged_label)
    new["ok_fine"] = new.truth == new.pred
    new["ok_merged"] = new.merged_t == new.merged_p
    new["chg_t"] = new.truth.map(is_change_label)
    new["chg_p"] = new.pred.map(is_change_label)
    acc = new.groupby(["arm", "seed"])[["ok_fine", "ok_merged"]].mean()
    print("\n=== round-one plots as a test set (mean over seeds) ===")
    print(acc.groupby("arm").agg(["mean", "std"]).round(4).to_string())
    print("\nper true class, coarse3 recall (mean over seeds):")
    print(new.groupby(["truth", "arm"]).ok_fine.mean().unstack().round(3).to_string())
    print("\nconfusion, truth -> pred, all seeds pooled:")
    print(pd.crosstab([new.arm, new.truth], new.pred).to_string())
    json.dump({"n_round1": int(new.PLOTID.nunique())}, open(OUT / "meta.json", "w"))


if __name__ == "__main__":
    main()
