"""The tail specialist's accuracy without a second network at inference.

The section-V specialist (`spec_tail4_deployed`) is the best measured read of
the deployed recipe, but it serves two networks. Two ways to fold it into one,
scored on the same folds and seeds as the incumbent and the two-network version
(both read from the `hier_lab` / `combo_lab` caches):

``blockhead``
    `HierarchicalSoftmaxNN(block_head=tail4)`: a small second head on the
    shared representation, trained on the tail block's rows only, that splits
    the fine head's tail mass at inference. One network, one forward pass, and
    the served `probs_aef_only_matrix` path composes it too.
``distill``
    A plain deployed network trained against the composed base+specialist
    posterior as fine-level soft targets (`distill_level="fine"`). The teacher
    is refitted on each training fold and scores only that fold's rows, so no
    held-out label reaches the student.

Usage::

    python -c "import sys,runpy; sys.path[:0]=['$S/headlab','src']; \\
        sys.argv=['single_model_lab.py','--seeds','5']; \\
        runpy.run_path('src/single_model_lab.py', run_name='__main__')"
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

from combo_lab import OUT as COMBO_OUT, TAIL
from hier_lab import OUT as HIER_OUT, score
from model_zoo import HierarchicalSoftmaxNN
from project_paths import project_data_dir
from twotower_lab import S2_MASK, load_context, s2off_deployed_kwargs

OUT = project_data_dir("analysis_results") / "single_model_lab"


def fit(frame, target, cols, kwargs, seed, rows, soft=None):
    model = HierarchicalSoftmaxNN(cols, seed=seed, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(frame.iloc[rows], target.iloc[rows].to_numpy(), soft_merged=soft)
    return model


def probs_on(model, frame, rows, classes):
    te = frame.iloc[rows].copy()
    te[S2_MASK] = 0.0
    p, _ = model._probs(te)
    out = np.zeros((len(rows), len(classes)))
    out[:, [classes.index(c) for c in model.fine_classes_]] = p
    return out


def oof(view, cols, kwargs, seed, classes):
    probs = np.zeros((len(view.target), len(classes)))
    for tr, te in view.folds:
        m = fit(view.frame, view.target, cols, kwargs, seed, tr)
        probs[te] = probs_on(m, view.frame, te, classes)
    return probs


def distill_oof(view, cols, kwargs, seed, classes, weight, temperature):
    truth = view.target.to_numpy()
    idx = [classes.index(c) for c in TAIL]
    probs = np.zeros((len(truth), len(classes)))
    for tr, te in view.folds:
        base = fit(view.frame, view.target, cols, kwargs, seed, tr)
        spec = fit(view.frame, view.target, cols, kwargs, seed, tr[np.isin(truth[tr], TAIL)])
        teacher = probs_on(base, view.frame, tr, classes)
        p_spec = np.zeros((len(tr), len(TAIL)))
        ps = probs_on(spec, view.frame, tr, classes)[:, idx]
        p_spec[:] = ps / np.clip(ps.sum(1, keepdims=True), 1e-12, None)
        teacher[:, idx] = teacher[:, idx].sum(1, keepdims=True) * p_spec
        soft = pd.DataFrame(teacher, columns=classes)
        student = fit(view.frame, view.target, cols,
                      dict(kwargs, distill_weight=weight, distill_level="fine",
                           distill_temperature=temperature), seed, tr, soft)
        probs[te] = probs_on(student, view.frame, te, classes)
    return probs


ARMS = {
    "blockhead":      lambda kw: ("oof", dict(kw, block_head=TAIL, block_weight=1.0)),
    "blockhead_w3":   lambda kw: ("oof", dict(kw, block_head=TAIL, block_weight=3.0)),
    "blockhead_detach": lambda kw: ("oof", dict(kw, block_head=TAIL, block_weight=1.0,
                                                 block_detach=True)),
    "distill":        lambda kw: ("distill", (1.0, 2.0)),
    "distill_w3":     lambda kw: ("distill", (3.0, 2.0)),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    ctx = load_context()
    view = ctx.view("full")
    detail, kwargs = s2off_deployed_kwargs(ctx)
    assert len(detail) == 78
    cols = ctx.aef_cols + detail
    classes = sorted(set(view.truth_fine))
    arr = np.array(classes, dtype=object)

    rows = []
    for seed in range(args.seeds):
        z = np.load(HIER_OUT / f"deployed_seed{seed}.npz", allow_pickle=True)
        assert list(z["classes"]) == classes
        p = {"deployed (1 net)": z["probs"],
             "specialist (2 nets)": np.load(COMBO_OUT / f"spec_seed{seed}.npy")}
        for arm in args.arms:
            path = OUT / f"{arm}_seed{seed}.npy"
            if path.exists():
                p[arm] = np.load(path)
                continue
            kind, cfg = ARMS[arm](kwargs)
            p[arm] = (oof(view, cols, cfg, seed, classes) if kind == "oof"
                      else distill_oof(view, cols, kwargs, seed, classes, *cfg))
            np.save(path, p[arm])
            print(f"seed {seed} {arm} done", flush=True)
        for name, probs in p.items():
            pred = arr[probs.argmax(1)]
            s = score(view.truth_fine, pred, probs, classes)
            art = view.truth_fine == "Artificial -> Artificial"
            s["Artificial stable recall"] = (pred[art] == "Artificial -> Artificial").mean()
            s.update(arm=name, seed=seed)
            rows.append(s)

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(OUT / "per_seed.csv", index=False)
    metrics = [c for c in per_seed.columns if c not in ("arm", "seed")]
    base = per_seed[per_seed.arm == "deployed (1 net)"].set_index("seed")[metrics]
    mean = per_seed.groupby("arm", sort=False)[metrics].mean()
    n_up = per_seed.groupby("arm", sort=False).apply(
        lambda g: (g.set_index("seed")[metrics] - base > 0).sum())
    mean.to_csv(OUT / "summary_mean.csv")
    n_up.to_csv(OUT / "summary_seeds_up.csv")
    keep = [m for m in metrics if m.startswith("f1 ")] + [
        "coarse3 macro-F1", "focus macro-F1", "change-F1 [vegart]",
        "Artificial stable recall", "Cropland/Nature swap rate"]
    with pd.option_context("display.width", 300, "display.max_columns", 30):
        print(mean[keep].round(3).to_string())
        print(n_up[keep[-5:]].to_string())


if __name__ == "__main__":
    main()
