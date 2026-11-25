"""Paired comparison of any stacks of cached four-class arms.

    python src/nature4_cmp.py --ref natother+flat4 \\
        natother+flat4 "P_ty_na_natother+P_ty_na_flat4" "natother+flat4+tabpfn4"

Each combo is ``arm1+arm2+...`` (``w*arm`` weights a member, e.g. ``2*natother``);
its four-class posteriors are averaged per seed. Prints, per combo, the mean of
each class's F1/recall/precision and the paired delta vs ``--ref`` and vs
``base`` with seeds better/worse, under the arg-max read (and ``--cost`` adds
the nested cost read). ``--ens`` also scores one ensemble over all seeds.
``classw:a+b`` learns nested per-class member weights instead of averaging.
Appends every row to ``nature4_lab/cmp_log.csv`` for the report page.
"""
from __future__ import annotations

import argparse
from functools import lru_cache

import numpy as np
import pandas as pd

from nature4_lab import LEVEL, OUT, first_level, load_arm, nested_costs, score, to_level
from twotower_lab import load_context

VIEW = load_context().view("full")
from nature4_crib import maybe_crib  # noqa: E402
TRUTH = np.array([first_level(t) for t in maybe_crib(VIEW.frame, VIEW.target)])


@lru_cache(maxsize=None)
def p4(arm: str, seed: int) -> np.ndarray:
    return to_level(*load_arm(arm, seed))


def classwise(P: np.ndarray, grid=(0, 0.5, 1, 2, 3), passes=2) -> np.ndarray:
    """Per-(member, class) weights on the stacked posteriors, nested over folds.

    For each outer fold the weights maximising four-class macro-F1 on the other
    folds' rows are found by coordinate ascent and applied to the held-out fold.
    """
    lv = np.array(LEVEL)
    out = np.zeros(P.shape[1:])
    for tr, te in VIEW.folds:
        W = np.ones((P.shape[0], 4))

        def f(w):
            return score(TRUTH[tr], lv[(P[:, tr] * w[:, None, :]).sum(0).argmax(1)])["macro_f1"]
        best = f(W)
        for _ in range(passes):
            for m in range(P.shape[0]):
                for c in range(4):
                    for g in grid:
                        T = W.copy()
                        T[m, c] = g
                        if T[:, c].sum() == 0:
                            continue
                        v = f(T)
                        if v > best:
                            best, W = v, T
        out[te] = (P[:, te] * W[:, None, :]).sum(0)
    return out


def combo_probs(combo: str, seed: int) -> np.ndarray:
    if combo.startswith("classw:"):
        return classwise(np.stack([p4(a, seed) for a in combo[7:].split("+")]))
    parts, ws = [], []
    for term in combo.split("+"):
        w, _, a = term.rpartition("*")
        parts.append(p4(a, seed))
        ws.append(float(w) if w else 1.0)
    return np.average(parts, axis=0, weights=ws)


def rows_for(combo, seeds, cost):
    out = []
    for s in seeds:
        p = combo_probs(combo, s)
        out.append(dict(combo=combo, read="argmax", seed=s,
                        **score(TRUTH, np.array(LEVEL)[p.argmax(1)])))
        if cost:
            out.append(dict(combo=combo, read="cost", seed=s,
                            **score(TRUTH, nested_costs(p, TRUTH, VIEW.folds)[0])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("combos", nargs="+")
    ap.add_argument("--ref", default="natother+flat4")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--cost", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    combos = list(dict.fromkeys(["base", a.ref] + a.combos))
    df = pd.DataFrame([r for c in combos for r in rows_for(c, a.seeds, a.cost)])
    metrics = [c for c in df.columns if c not in ("combo", "read", "seed")]
    refs = {r: df[(df.combo == r) & (df.read == "argmax")].set_index("seed")[metrics]
            for r in ("base", a.ref)}
    log = []
    for (c, rd), g in df.groupby(["combo", "read"], sort=False):
        g = g.set_index("seed")[metrics]
        row = dict(tag=a.tag, combo=c, read=rd, n=len(g), ref=a.ref)
        for m in metrics:
            row[m] = g[m].mean()
            for rn, r in refs.items():
                d = g[m] - r[m]
                k = "base" if rn == "base" else "ref"
                row[f"d{k}_{m}"] = d.mean()
                row[f"up{k}_{m}"] = int((d > 0).sum())
                row[f"dn{k}_{m}"] = int((d < 0).sum())
        log.append(row)
    res = pd.DataFrame(log)
    path = OUT / "cmp_log.csv"
    res.to_csv(path, mode="a", header=not path.exists(), index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_colwidth", 48)
    show = ["combo", "read", "macro_f1", "f1_loss", "f1_gain", "f1_stable", "f1_other",
            "dbase_macro_f1", "dref_macro_f1", "upref_macro_f1", "dnref_macro_f1",
            "dref_f1_loss", "dref_f1_gain", "dref_f1_stable", "dref_f1_other"]
    print(res[show].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
