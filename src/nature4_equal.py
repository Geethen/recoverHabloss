"""Equal-network-count controls for the nature4_lab stacks.

A stack of two recipes is two networks; base is one. The fair control is two
networks of ONE recipe (seed s and seed s+100, the ``*_b`` arms). Every combo
here is a mean of four-class posteriors, compared per seed (paired) against
``base2`` = base + base_b, and also as 10-network ensemble blocks
(seeds 5b..5b+4 of each part). Reads: argmax and the nested cost read.

    python src/nature4_equal.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nature4_lab import LEVEL, OUT, first_level, load_arm, nested_costs, score, to_level
from twotower_lab import load_context

COMBOS = {
    "base1":              ["base"],
    "natother1":          ["natother"],
    "base_e45":           ["base_e45"],
    "natother_e45":       ["natother_e45"],
    "base2":              ["base", "base_b"],
    "natother2":          ["natother", "natother_b"],
    "flat4_2":            ["flat4", "flat4_b"],
    "natother+flat4":     ["natother", "flat4"],
    "base+flat4":         ["base", "flat4"],
    "base+natother":      ["base", "natother"],
    "natother_spec_lg4":  ["natother_spec_lg4"],          # itself two networks
    "natother2+flat4_2":  ["natother", "natother_b", "flat4", "flat4_b"],
    "natother_e60":       ["natother_e60"],
    "natother_e80":       ["natother_e80"],
    "natother_mid3x_e45": ["natother_mid3x_e45"],
    "flat4_e45":          ["flat4_e45"],
    "flat4_e60":          ["flat4_e60"],
    "natother_e45x2":     ["natother_e45", "natother_e45_b"],
    "natother_e60x2":     ["natother_e60", "natother_e60_b"],
    "flat4_e45x2":        ["flat4_e45", "flat4_e45_b"],
    "natother_e45+flat4_e45": ["natother_e45", "flat4_e45"],
    "natspec+flat4":      ["natother_spec_lg4", "flat4"],
    "natother+flat4+natother_e45": ["natother", "flat4", "natother_e45"],
    "natother_cbfine":    ["natother_cbfine"],
    "flat4_cbfine":       ["flat4_cbfine"],
    "natother_wce":       ["natother_wce"],
    "natother+flat4_cbfine": ["natother", "flat4_cbfine"],
    "natother_cbfine+flat4": ["natother_cbfine", "flat4"],
    "natother_e60+flat4_e45": ["natother_e60", "flat4_e45"],
}
SEEDS = list(range(15))


def main() -> None:
    view = load_context().view("full")
    truth = np.array([first_level(t) for t in view.truth_fine])
    arms = sorted({a for parts in COMBOS.values() for a in parts})
    p4 = {(a, s): to_level(*load_arm(a, s)) for a in arms for s in SEEDS}
    rows, ens = [], []
    for name, parts in COMBOS.items():
        for s in SEEDS:
            p = np.mean([p4[(a, s)] for a in parts], axis=0)
            rows.append(dict(combo=name, read="argmax", seed=s,
                             **score(truth, np.array(LEVEL)[p.argmax(1)])))
            rows.append(dict(combo=name, read="cost", seed=s,
                             **score(truth, nested_costs(p, truth, view.folds)[0])))
            rows.append(dict(combo=name, read="costguard", seed=s, **score(
                truth, nested_costs(p, truth, view.folds, guard=("other", "stable"))[0])))
        for b in range(3):
            blk = SEEDS[5 * b:5 * b + 5]
            p = np.mean([p4[(a, s)] for a in parts for s in blk], axis=0)
            ens.append(dict(combo=name, read="argmax", seed=b,
                            **score(truth, np.array(LEVEL)[p.argmax(1)])))
            ens.append(dict(combo=name, read="cost", seed=b,
                            **score(truth, nested_costs(p, truth, view.folds)[0])))
            ens.append(dict(combo=name, read="costguard", seed=b, **score(
                truth, nested_costs(p, truth, view.folds, guard=("other", "stable"))[0])))
        print("done", name, flush=True)
    out = {}
    for tag, df in (("seed", pd.DataFrame(rows)), ("ens", pd.DataFrame(ens))):
        df.to_csv(OUT / f"equal_{tag}.csv", index=False)
        metrics = [c for c in df.columns if c not in ("combo", "read", "seed")]
        res = []
        for ref in ("base1", "base2"):
            r = df[(df.combo == ref) & (df.read == "argmax")].set_index("seed")[metrics]
            for (c, rd), g in df.groupby(["combo", "read"], sort=False):
                d = g.set_index("seed")[metrics] - r
                row = dict(ref=ref, combo=c, read=rd, n=len(d))
                for m in metrics:
                    row[m] = g[m].mean()
                    row[f"d_{m}"] = d[m].mean()
                    row[f"up_{m}"] = int((d[m] > 0).sum())
                    row[f"dn_{m}"] = int((d[m] < 0).sum())
                res.append(row)
        res = pd.DataFrame(res)
        res.to_csv(OUT / f"equal_paired_{tag}.csv", index=False)
        out[tag] = res
        show = ["ref", "combo", "read", "n", "macro_f1", "d_macro_f1", "up_macro_f1",
                "dn_macro_f1", "d_f1_loss", "d_f1_gain", "d_f1_stable", "d_f1_other", "d_acc"]
        pd.set_option("display.width", 250)
        print(f"\n=== {tag} ===")
        print(res[res.ref == "base2"][show].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
