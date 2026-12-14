"""A LUCAS-only network as a separate expert for the four-class stack.

``lucas_transfer`` showed LUCAS and RECOVER are each learnable but define change
differently, so mixing their labels hurts. Here LUCAS trains its own network
(recipe ``natother``) and only its four-class posterior on RECOVER plots is
used, as a stack member whose trust is learned per class by
``nature4_cmp``'s ``classw:``. For RECOVER fold k the LUCAS network sees only
LUCAS rows outside fold k's 20 deg test blocks.

Writes ``nature4_lab/oof/lucasexp_<legend>_<tier>_seed<s>.npz``.

    LUCAS_LEGEND=lu python src/lucas_expert.py --tier all --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import os
import tempfile
import warnings
from pathlib import Path

import numpy as np

from model_zoo import HierarchicalSoftmaxNN
from nature4_lab import OOF
from nature4_pool import merged_context
from twotower_lab import S2_MASK, load_context, s2off_deployed_kwargs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="all")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    lg = os.environ.get("LUCAS_LEGEND", "cover")
    base = load_context().view("full")
    with tempfile.TemporaryDirectory(prefix="lucas_expert_") as scratch:
        ctx, member = merged_context(Path(scratch))
    full = ctx.view("full")
    frame, target = full.frame, full.target
    pid = frame.PLOTID.to_numpy()
    rec_pos = np.flatnonzero(np.isin(pid, base.frame.PLOTID.to_numpy()))
    assert (pid[rec_pos] == base.frame.PLOTID.to_numpy()).all()
    luc_pos = np.flatnonzero(np.isin(pid, list(member[f"lucas_{a.tier}"])))
    blocks = frame.block_id.to_numpy()
    detail, kw = s2off_deployed_kwargs(ctx)
    cols = ctx.aef_cols + detail
    kw = dict(kw, middle="natother")
    classes = sorted(set(target.iloc[rec_pos]) | set(target.iloc[luc_pos]))
    for s in a.seeds:
        path = OOF / f"lucasexp_{lg}_{a.tier}_seed{s}.npz"
        if path.exists():
            continue
        probs = np.zeros((len(rec_pos), len(classes)))
        for tr, te in base.folds:
            held = set(blocks[rec_pos[te]])
            rows = luc_pos[~np.isin(blocks[luc_pos], list(held))]
            m = HierarchicalSoftmaxNN(cols, seed=s, **kw)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(frame.iloc[rows], target.iloc[rows].to_numpy())
                x = frame.iloc[rec_pos[te]].copy()
                x[S2_MASK] = 0.0
                p, _ = m._probs(x)
            probs[np.ix_(te, [classes.index(c) for c in m.fine_classes_])] = p
        np.savez_compressed(path, probs=probs, classes=np.array(classes, dtype=object))
        print(f"lucasexp_{lg}_{a.tier} seed {s} done", flush=True)


if __name__ == "__main__":
    main()
