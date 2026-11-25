"""Stack the ideas that worked on the deployed recipe and read them together.

Three levers measured one at a time on 2026-10-05, all on the deployed
`s2off_centre_m3s3_bf` with the gate-off read:

* the O3 **coarse3 cost gate** (post hoc, free)
* the V **tail specialist** over the four rare classes, composed by the chain
  rule with the base's block mass (`twotower_lab.specialist_cv`, reproduced
  here so it can take extra training rows)
* **round-one labels** under the Dina rule (`round1_refit`, 144 plots), added
  to the base and to the specialist's training rows under the same block
  leakage rule

Every combination is scored by `hier_lab.score` on the 6,414 base test plots,
paired by seed against the deployed arg-max. The base's coarse3 OOF for the
deployed and `vegart_fine2x` arms is read from `hier_lab`'s cache, so this
script writes nothing to the lab ledger or OOF cache.

Usage::

    python -c "import sys,runpy; sys.path[:0]=['$S/headlab','src']; \\
        sys.argv=['combo_lab.py','--seeds','5']; \\
        runpy.run_path('src/combo_lab.py', run_name='__main__')"
"""
from __future__ import annotations

import argparse
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import round1_refit
from hier_lab import OUT as HIER_OUT, score
from model_zoo import HierarchicalSoftmaxNN
from project_paths import project_data_dir
from twotower_lab import (FREQ_BLOCKS, S2_MASK, coarse3_cost_gate, load_context,
                          s2off_deployed_kwargs)

OUT = project_data_dir("analysis_results") / "combo_lab"
TAIL = FREQ_BLOCKS["tail4"]
#: The Cropland/Nature boundary as an expert block: every transition whose two
#: endpoints are both vegetation. Overlaps `tail4` on the two Cropland<->Nature
#: changes, so the two experts are composed one at a time, never together.
CN4 = ["Nature -> Nature", "Cropland -> Cropland", "Nature -> Cropland",
       "Cropland -> Nature"]


def fit_probs(frame, target, cols, kwargs, seed, tr_rows, te_rows):
    model = HierarchicalSoftmaxNN(cols, seed=seed, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(frame.iloc[tr_rows], target.iloc[tr_rows].to_numpy())
        te = frame.iloc[te_rows].copy()
        te[S2_MASK] = 0.0
        p_fine, _ = model._probs(te)
    return p_fine, list(model.fine_classes_)


class Data:
    """Base view plus, optionally, round-one rows held out by block."""

    def __init__(self, base_view, frame=None, target=None, new_pos=None, base_pos=None):
        self.view = base_view
        self.frame = base_view.frame if frame is None else frame
        self.target = base_view.target if target is None else target
        self.base_pos = np.arange(len(base_view.target)) if base_pos is None else base_pos
        self.new_pos = np.array([], dtype=int) if new_pos is None else new_pos

    def train_rows(self, tr, te, block=None):
        rows = self.base_pos[tr]
        if len(self.new_pos):
            held = set(self.frame.block_id.to_numpy()[self.base_pos[te]])
            ok = ~np.isin(self.frame.block_id.to_numpy()[self.new_pos], list(held))
            rows = np.concatenate([rows, self.new_pos[ok]])
        if block is not None:
            rows = rows[np.isin(self.target.to_numpy()[rows], block)]
        return rows


def base_oof(data, cols, kwargs, seed, classes):
    probs = np.zeros((len(data.view.target), len(classes)))
    for tr, te in data.view.folds:
        p, cls = fit_probs(data.frame, data.target, cols, kwargs, seed,
                           data.train_rows(tr, te), data.base_pos[te])
        probs[np.ix_(te, [classes.index(c) for c in cls])] = p
    return probs


def compose_tail(data, cols, kwargs, seed, p_base, classes, block=TAIL):
    """`specialist_cv` with the training rows supplied by ``data``."""
    p_spec = np.zeros((len(p_base), len(block)))
    for tr, te in data.view.folds:
        p, cls = fit_probs(data.frame, data.target, cols, kwargs, seed,
                           data.train_rows(tr, te, block), data.base_pos[te])
        p_spec[np.ix_(te, [block.index(c) for c in cls])] = p
    p_spec /= np.clip(p_spec.sum(1, keepdims=True), 1e-12, None)
    idx = [classes.index(c) for c in block]
    out = p_base.copy()
    out[:, idx] = p_base[:, idx].sum(1, keepdims=True) * p_spec
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    ctx = load_context()
    view = ctx.view("full")
    detail, kwargs = s2off_deployed_kwargs(ctx)
    assert len(detail) == 78
    cols = ctx.aef_cols + detail
    classes = sorted(set(view.truth_fine))
    plain = Data(view)

    round1_refit.use_label_set("dina")
    with tempfile.TemporaryDirectory() as tmp:
        aef_p, s2_p = round1_refit.combined_inputs(Path(tmp))
        cctx = load_context(input_path=aef_p, s2_path=s2_p)
    cview = cctx.view("full")
    is_new = cview.frame.PLOTID.isin(set(pd.read_parquet(round1_refit.NEW_AEF).PLOTID)).to_numpy()
    base_pos, new_pos = np.flatnonzero(~is_new), np.flatnonzero(is_new)
    assert (cview.frame.PLOTID.to_numpy()[base_pos] == view.frame.PLOTID.to_numpy()).all()
    plus = Data(view, cview.frame, cview.target, new_pos, base_pos)
    print(f"round one rows: {len(new_pos)}", flush=True)

    rows = []
    for seed in range(args.seeds):
        def cached(name):
            z = np.load(HIER_OUT / f"{name}_seed{seed}.npz", allow_pickle=True)
            assert list(z["classes"]) == classes
            return z["probs"]

        def memo(name, fn):
            path = OUT / f"{name}_seed{seed}.npy"
            if path.exists():
                return np.load(path)
            p = fn()
            np.save(path, p)
            return p

        p = {"deployed": cached("deployed"), "fine2x": cached("vegart_fine2x")}
        p["deployed+R1"] = memo("base_R1", lambda: base_oof(plus, cols, kwargs, seed, classes))
        p["deployed+spec"] = memo("spec", lambda: compose_tail(plain, cols, kwargs, seed, p["deployed"], classes))
        p["deployed+R1+spec(R1)"] = memo("R1_specR1", lambda: compose_tail(plus, cols, kwargs, seed, p["deployed+R1"], classes))
        p["deployed+cnexpert"] = memo("cn4", lambda: compose_tail(plain, cols, kwargs, seed, p["deployed"], classes, CN4))
        p["fine2x+spec"] = memo("fine2x_spec", lambda: compose_tail(plain, cols, kwargs, seed, p["fine2x"], classes))

        arr = np.array(classes, dtype=object)
        for name, probs in p.items():
            for read in ("argmax", "costgate"):
                pred = arr[probs.argmax(1)] if read == "argmax" else coarse3_cost_gate(view, probs, classes)
                s = score(view.truth_fine, pred, probs, classes)
                art = view.truth_fine == "Artificial -> Artificial"
                s["Artificial stable recall"] = (pred[art] == "Artificial -> Artificial").mean()
                s.update(arm=name, read=read, seed=seed)
                rows.append(s)
        print(f"seed {seed} done", flush=True)

    per_seed = pd.DataFrame(rows)
    per_seed["config"] = per_seed.arm + np.where(per_seed.read == "costgate", " + gate", "")
    per_seed.to_csv(OUT / "per_seed.csv", index=False)
    metrics = [c for c in per_seed.columns if c not in ("arm", "read", "seed", "config")]
    base = per_seed[per_seed.config == "deployed"].set_index("seed")[metrics]
    mean, delta, n_up = {}, {}, {}
    for cfg, g in per_seed.groupby("config", sort=False):
        d = g.set_index("seed")[metrics] - base
        mean[cfg], delta[cfg], n_up[cfg] = g[metrics].mean(), d.mean(), (d > 0).sum()
    for name, t in (("mean", mean), ("delta vs deployed", delta), ("seeds up", n_up)):
        t = pd.DataFrame(t)
        t.to_csv(OUT / f"summary_{name.split()[0]}.csv")
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(f"\n=== {name} ===")
            print(t.round(3).to_string())


if __name__ == "__main__":
    main()
