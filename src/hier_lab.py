"""Which middle level, and which level weights, for the deployed hierarchy.

The deployed `s2off_centre_m3s3_bf` trains one coarse3 head and supervises two
coarser levels that are fixed group-sums of it: merged2 (Vegetation/Artificial,
Cropland and Nature merged) and the change gate read off merged2. This trains
the same recipe -- same folds, seeds, detail tower, gate-off read -- with the
middle level swapped (`model_zoo.MIDDLE_LEVELS`) or the level weights moved.

**Every arm is scored from its coarse3 probabilities under the same groupings**,
never from its own middle head: an arm trained with Natural/Other has no
merged2 head to read, and change-F1 means something different under each
middle level (Cropland <-> Nature is stable under merged2, change under
Natural/Other; Cropland <-> Artificial the reverse). So each arm reports
change-F1 under all three definitions, plus the coarse3 classes, plus the
Cropland/Nature confusion the user names as the biggest problem. The coarse3
cost gate (section O3) is applied post hoc to every arm's coarse3 probabilities.

Usage::

    S=<scratch with HEAD twotower_lab.py>
    python -c "import sys,runpy; sys.path[:0]=['$S/headlab','src']; \\
        sys.argv=['hier_lab.py','--seeds','5']; \\
        runpy.run_path('src/hier_lab.py', run_name='__main__')"
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from model_zoo import MIDDLE_LEVELS, HierarchicalSoftmaxNN, is_change_label
from project_paths import project_data_dir
from twotower_lab import (S2_MASK, coarse3_cost_gate, focus_metrics, load_context,
                          s2off_deployed_kwargs)

OUT = project_data_dir("analysis_results") / "hier_lab"

#: (middle level, level_weights = (gate, middle, fine))
ARMS = {
    "deployed":          ("vegart", (1.0, 1.0, 1.0)),
    "natother":          ("natother", (1.0, 1.0, 1.0)),
    "direction":         ("direction", (1.0, 1.0, 1.0)),
    "vegart_coarse2x":   ("vegart", (2.0, 2.0, 1.0)),
    "vegart_fine2x":     ("vegart", (1.0, 1.0, 2.0)),
    "natother_coarse2x": ("natother", (2.0, 2.0, 1.0)),
}


def oof_fine(view, cols, kwargs, seed):
    """Out-of-fold coarse3 probabilities under the deployed gate-off read."""
    classes = sorted(set(view.truth_fine))
    probs = np.zeros((len(view.truth_fine), len(classes)))
    for tr, te in view.folds:
        model = HierarchicalSoftmaxNN(cols, seed=seed, **kwargs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(view.frame.iloc[tr], view.target.iloc[tr].to_numpy())
            te_frame = view.frame.iloc[te].copy()
            te_frame[S2_MASK] = 0.0
            p_fine, _ = model._probs(te_frame)
        probs[np.ix_(te, [classes.index(c) for c in model.fine_classes_])] = p_fine
    return probs, classes


def grouped_pred(probs, classes, to_group):
    """Arg-max after summing coarse3 probabilities into a grouping."""
    groups = sorted({to_group(c) for c in classes})
    agg = np.zeros((len(classes), len(groups)))
    for i, c in enumerate(classes):
        agg[i, groups.index(to_group(c))] = 1
    return np.array(groups, dtype=object)[(probs @ agg).argmax(1)]


def change_f1(truth_g, pred_g):
    t = np.array([is_change_label(x) for x in truth_g])
    p = np.array([is_change_label(x) for x in pred_g])
    tp, fp, fn = (t & p).sum(), (~t & p).sum(), (t & ~p).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)


def cn_swap(truth: str, pred: str) -> bool:
    """True when ``pred`` differs from ``truth`` only by Cropland <-> Nature."""
    if truth == pred:
        return False
    cn = {"Cropland", "Nature"}
    return all(a == b or {a, b} == cn
               for a, b in zip(truth.split(" -> "), pred.split(" -> ")))


def score(truth, pred_fine, probs, classes):
    out = {}
    f1s = f1_score(truth, pred_fine, labels=classes, average=None, zero_division=0)
    for c, f in zip(classes, f1s):
        out[f"f1 {c}"] = f
    out["coarse3 macro-F1"] = f1s.mean()
    out["focus macro-F1"] = focus_metrics(truth, pred_fine)["focus_macro_f1"]
    for name, fn in MIDDLE_LEVELS.items():
        tg = np.array([fn(c) for c in truth], dtype=object)
        pg = grouped_pred(probs, classes, fn)
        out[f"change-F1 [{name}]"] = change_f1(tg, pg)
        out[f"{name} macro-F1"] = f1_score(tg, pg, average="macro", zero_division=0)
    # the Cropland/Nature boundary, on stable plots
    for a, b in (("Cropland -> Cropland", "Nature -> Nature"),
                 ("Nature -> Nature", "Cropland -> Cropland")):
        m = truth == a
        out[f"{a.split()[0]} stable read as {b.split()[0]} stable"] = (pred_fine[m] == b).mean()
    # wrong only by a Cropland/Nature swap at one or both dates, over all plots
    out["Cropland/Nature swap rate"] = np.mean(
        [cn_swap(t, p) for t, p in zip(truth, pred_fine)])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    ctx = load_context()
    view = ctx.view("full")
    detail, base_kwargs = s2off_deployed_kwargs(ctx)
    assert len(detail) == 78, len(detail)
    cols = ctx.aef_cols + detail
    truth = view.truth_fine

    rows = []
    for arm in args.arms:
        middle, weights = ARMS[arm]
        kwargs = dict(base_kwargs, middle=middle, level_weights=weights)
        for seed in range(args.seeds):
            path = OUT / f"{arm}_seed{seed}.npz"
            if path.exists():
                z = np.load(path, allow_pickle=True)
                probs, classes = z["probs"], list(z["classes"])
            else:
                probs, classes = oof_fine(view, cols, kwargs, seed)
                np.savez_compressed(path, probs=probs, classes=np.array(classes, dtype=object))
            arr = np.array(classes, dtype=object)
            for read, pred in (("argmax", arr[probs.argmax(1)]),
                               ("costgate", coarse3_cost_gate(view, probs, classes))):
                s = score(truth, pred, probs, classes)
                s.update(arm=arm, read=read, seed=seed)
                rows.append(s)
            print(f"{arm:18s} seed {seed}  coarse3 macro-F1 "
                  f"{rows[-2]['coarse3 macro-F1']:.4f}  change-F1[vegart] "
                  f"{rows[-2]['change-F1 [vegart]']:.4f}", flush=True)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(OUT / "per_seed.csv", index=False)
    summarise(per_seed)


def summarise(per_seed: pd.DataFrame) -> None:
    metrics = [c for c in per_seed.columns if c not in ("arm", "read", "seed")]
    base = per_seed[(per_seed.arm == "deployed") & (per_seed.read == "argmax")].set_index("seed")[metrics]
    out = {}
    for (arm, read), g in per_seed.groupby(["arm", "read"], sort=False):
        d = g.set_index("seed")[metrics] - base
        out[(arm, read, "mean")] = g[metrics].mean()
        out[(arm, read, "delta")] = d.mean()
        out[(arm, read, "n_up")] = (d > 0).sum()
    table = pd.DataFrame(out)
    table.to_csv(OUT / "summary.csv")
    json.dump({k: list(v) for k, v in ARMS.items()}, open(OUT / "arms.json", "w"))
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        for read in ("argmax", "costgate"):
            t = table.loc[:, [c for c in table.columns if c[1] == read and c[2] != "n_up"]]
            print(f"\n=== {read} read ===")
            print(t.round(3).to_string())


if __name__ == "__main__":
    main()
