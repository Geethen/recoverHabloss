"""External datasets into the nature4 training table, one (dataset, class) cell at a time.

The question (user, 2026-11-18): add data from every tested dataset to the
model so long as no class-wise score falls significantly -- the hypothesis being
that RECOVER's labels do not cover the prediction distribution, so extra rows may
help where the tracked metrics cannot see it.

Each arm is the base arm (``W1ac25``: vote-share labels, ``Artificial ->
Cropland`` x2.5) plus ONE cell -- the rows of one pool (``label_policy_lab.
EXTRA_POOLS``) carrying one class -- at a dose ``f``: the cell's total weight is
``f`` x the base arm's total weight on that class, spread evenly over all its
rows (each row at most 1). A low dose keeps every location (coverage) while
bounding the mass (the definition conflicts that sank the full-weight tests).

    X_<pool>_<class code>_<dose x100>     e.g. X_lt_NN_10, X_wsfold_AA_50

Rows are fully known (``known = 2``). Harm rule (agreed 2026-11-18): a class
fails if its F1 falls by > 0.01 on average and in >= 11/15 seeds (> 0.02 for the
classes with < 50 test plots), at either level.

    NATURE4_DEF=crib $G src/build_external_arms.py --doses 0.1 0.5
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("NATURE4_DEF", "crib")

import numpy as np
import pandas as pd

import label_policy_lab as L

CODE = {"Artificial": "A", "Cropland": "C", "Nature": "N", "Logged": "L"}
MIN_ROWS = 30


def code(label: str) -> str:
    a, b = label.split(" -> ")
    return CODE[a] + CODE[b]


def cells(F: L.Frames) -> pd.DataFrame:
    t = pd.DataFrame({"PLOTID": F.extra_target.index, "label": F.extra_target.to_numpy()})
    t["pool"] = t["PLOTID"].map(F.pool_of)
    # XP10: the river pools (rvt_*, rvh_*) have their own builder; the holdout one must never
    # become a training arm (agy review 1, verified: this loop would have emitted X_rvh_*)
    return t[~t["pool"].str.startswith(("rvt_", "rvh_"))].reset_index(drop=True)


def build(F, base_arm: str, doses, tag: str, only=None):
    base = L.load_arm_table(tag, base_arm)
    tot = base.groupby("label")["weight"].sum()
    out_dir = L.POOL / f"arms_{tag}"
    ext = cells(F)
    rows = []
    for (pool, label), g in ext.groupby(["pool", "label"]):
        if len(g) < MIN_ROWS or label not in tot:
            continue
        for f in doses:
            arm = f"X_{pool}_{code(label)}_{round(f * 100)}"
            if only and arm not in only:
                continue
            w = min(1.0, f * tot[label] / len(g))
            add = pd.DataFrame({"PLOTID": g["PLOTID"], "label": label, "weight": w, "known": 2})
            path = out_dir / f"{arm}.parquet"
            rows.append(dict(arm=arm, pool=pool, label=label, n=len(g), row_w=round(w, 4),
                             cell_w=round(w * len(g), 1), base_w=round(tot[label], 1)))
            if path.exists():
                continue
            pd.concat([base, add], ignore_index=True).to_parquet(path)
    return pd.DataFrame(rows)


#: Passed the harm rule at 15 seeds (external_verdicts_s15.csv, 2026-11-19).
PASSED = ["X_lt_AA_10", "X_lt_CA_10", "X_lt_NA_10", "X_lucas_AA_10", "X_lucas_AC_10",
          "X_lucas_CA_10", "X_lucas_NA_10", "X_lucas_NL_10", "X_tyna_NA_10",
          "X_typast_NN_10", "X_wsfold_AA_10"]
STABLE_FAILED = ["X_lt_CC_10", "X_lt_NN_10", "X_lucas_CC_10", "X_lucas_NN_10"]


def mix_neutral(t: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Rescale every class to the base arm's total weight: the added rows then
    spread a class's existing mass over more locations instead of adding to it."""
    have = t.groupby("label")["weight"].sum()
    want = base.groupby("label")["weight"].sum().reindex(have.index).fillna(have)
    out = t.copy()
    out["weight"] = out["weight"] * out["label"].map(want / have)
    return out


def compose(tag: str, base_arm: str, arms: list[str], name: str, neutral: bool) -> None:
    """``base_arm`` + the added rows of each arm in ``arms`` (each X_ arm's table
    is the base followed by its cell), optionally mix-neutral."""
    path = L.POOL / f"arms_{tag}" / f"{name}.parquet"
    if path.exists():
        print(f"{path} exists -- left as it is")
        return
    base = L.load_arm_table(tag, base_arm)
    adds = [L.load_arm_table(tag, a).iloc[len(base):] for a in arms]
    added = pd.concat(adds, ignore_index=True)
    assert added["PLOTID"].is_unique and not set(added["PLOTID"]) & set(base["PLOTID"])
    t = pd.concat([base, added], ignore_index=True)
    if neutral:
        t = mix_neutral(t, base)
    t.to_parquet(path)
    s = t.groupby("label")["weight"].sum()
    print(name, len(t), "rows;", (s / s.sum()).round(4).to_dict())


def compose_per_class(tag: str, base_arm: str, arms: list[str], name: str, dose: float) -> None:
    """``base_arm`` + the added rows of ``arms``, with ONE budget per class: every
    added row of class c shares ``dose`` x the base arm's weight on c, however
    many sources supply it (the cost of stacking sources tracks the class's added
    mass, not the number of sources -- C_AA vs its three cells, 2026-11-19)."""
    path = L.POOL / f"arms_{tag}" / f"{name}.parquet"
    if path.exists():
        print(f"{path} exists -- left as it is")
        return
    base = L.load_arm_table(tag, base_arm)
    tot = base.groupby("label")["weight"].sum()
    added = pd.concat([L.load_arm_table(tag, a).iloc[len(base):] for a in arms],
                      ignore_index=True)
    assert added["PLOTID"].is_unique and not set(added["PLOTID"]) & set(base["PLOTID"])
    n = added["label"].map(added["label"].value_counts())
    added["weight"] = np.minimum(1.0, dose * added["label"].map(tot) / n)
    t = pd.concat([base, added], ignore_index=True)
    t.to_parquet(path)
    print(name, len(t), "rows; added per class:",
          added.groupby("label")["weight"].sum().round(1).to_dict())


def build_gate_only(tag: str, base_arm: str, doses) -> None:
    """The failed stable cells (STABLE_FAILED) at ``known = 0``: the row teaches
    the gate only -- "no Nature loss or gain" -- which holds whichever side of
    the Cropland/Nature boundary the pool's definition puts the land on. Stable
    Cropland is ``other`` and stable Nature ``stable`` at the four-class level,
    so ``known = 1`` would still carry the conflict. Named ``G_<pool>_<code>_<dose>``."""
    base = L.load_arm_table(tag, base_arm)
    tot = base.groupby("label")["weight"].sum()
    for a in STABLE_FAILED:
        added = L.load_arm_table(tag, a).iloc[len(base):]
        label = added["label"].iloc[0]
        for f in doses:
            name = a.replace("X_", "G_").replace("_10", f"_{round(f * 100)}")
            path = L.POOL / f"arms_{tag}" / f"{name}.parquet"
            if path.exists():
                continue
            g = added.assign(weight=min(1.0, f * tot[label] / len(added)), known=0)
            pd.concat([base, g], ignore_index=True).to_parquet(path)
            print(name, len(g), "rows at", round(g["weight"].iloc[0], 4))


def add_gate_rows(tag: str, base_arm: str, arm: str, gates: list[str], name: str) -> None:
    """``arm`` + the known = 0 rows of the ``gates`` arms at their own weights."""
    path = L.POOL / f"arms_{tag}" / f"{name}.parquet"
    if path.exists():
        print(f"{path} exists -- left as it is")
        return
    nb = len(L.load_arm_table(tag, base_arm))
    t = L.load_arm_table(tag, arm)
    g = pd.concat([L.load_arm_table(tag, a).iloc[nb:] for a in gates], ignore_index=True)
    assert (g["known"] == 0).all() and not set(g["PLOTID"]) & set(t["PLOTID"])
    pd.concat([t, g], ignore_index=True).to_parquet(path)
    print(name, len(t), "+", len(g), "gate-only rows")


def build_hard_neg(tag: str, F) -> None:
    """``H_<w|a>_<base>``: a base arm + the hard-negative rows (``hnw``/``hna``
    pools, user-judged false Nature loss) as ``Nature -> Nature`` at weight 1."""
    for pool, k in (("hnw", "w"), ("hna", "a")):
        ids = [p for p, q in F.pool_of.items() if q == pool]
        # weight 1 fails the harm rule (2026-11-19: one blob, +20% of stable
        # Nature's mass, loss F1 -0.016); the dosed arms are H_a<w x100>_<base>
        for w, sfx in ((1.0, ""), (0.25, "25"), (0.1, "10")):
          add = pd.DataFrame({"PLOTID": ids, "label": L.NN, "weight": w, "known": 2})
          for base_arm, short in (("W1ac25", "W1ac25"), ("Cq11_05", "Cq11_05"),
                                  ("Cq11_05G50", "G50")):
            if sfx and (k != "a" or short == "G50"):
                continue
            name = f"H_{k}{sfx}_{short}"
            path = L.POOL / f"arms_{tag}" / f"{name}.parquet"
            if path.exists():
                continue
            t = L.load_arm_table(tag, base_arm)
            assert not set(ids) & set(t["PLOTID"])
            pd.concat([t, add], ignore_index=True).to_parquet(path)
            print(name, len(t), "+", len(add), "at", w)


def build_hard_neg_patches(tag: str, F) -> None:
    """``H_p<w|a><dose>``: H_a10_W1ac25 + the p0003/p0004 false change (pools
    ``hpw``/``hpa``) as ``Nature -> Nature`` -- the user's 2026-11-19 read."""
    for pool, k in (("hpw", "w"), ("hpa", "a")):
        ids = [p for p, q in F.pool_of.items() if q == pool]
        for w, sfx in ((0.1, "10"), (0.05, "05")):
            if k == "w" and sfx != "10":
                continue
            name = f"H_p{k}{sfx}"
            path = L.POOL / f"arms_{tag}" / f"{name}.parquet"
            if path.exists():
                continue
            t = L.load_arm_table(tag, "H_a10_W1ac25")
            assert not set(ids) & set(t["PLOTID"])
            add = pd.DataFrame({"PLOTID": ids, "label": L.NN, "weight": w, "known": 2})
            pd.concat([t, add], ignore_index=True).to_parquet(path)
            print(name, len(t), "+", len(add), "at", w)
    # user, 2026-11-19: p0003's loss is real forest loss -- the model was right
    # there, so its 128 rows are wrong labels; H_p4a05 keeps p0004's alone
    ids = [p for p, q in F.pool_of.items() if q == "hpa" and p.startswith("hn_p0004_")]
    path = L.POOL / f"arms_{tag}" / "H_p4a05.parquet"
    if not path.exists():
        t = L.load_arm_table(tag, "H_a10_W1ac25")
        add = pd.DataFrame({"PLOTID": ids, "label": L.NN, "weight": 0.05, "known": 2})
        pd.concat([t, add], ignore_index=True).to_parquet(path)
        print("H_p4a05", len(t), "+", len(add), "at 0.05")
    # + p0007's bare river bed as stable Nature (w = west half only, the holdout)
    for pool, name in (("h7w", "H_p47w05"), ("h7a", "H_p47a05")):
        path = L.POOL / f"arms_{tag}" / f"{name}.parquet"
        if path.exists():
            continue
        t = L.load_arm_table(tag, "H_p4a05")
        ids = [p for p, q in F.pool_of.items() if q == pool]
        add = pd.DataFrame({"PLOTID": ids, "label": L.NN, "weight": 0.05, "known": 2})
        pd.concat([t, add], ignore_index=True).to_parquet(path)
        print(name, len(t), "+", len(add), "at 0.05")
    # + the 66 p0007 pixels H_p47a05 still reads as Other (user, 2026-11-19)
    path = L.POOL / f"arms_{tag}" / "H_p47ra05.parquet"
    if not path.exists():
        t = L.load_arm_table(tag, "H_p47a05")
        ids = [p for p, q in F.pool_of.items() if q == "h7r"]
        add = pd.DataFrame({"PLOTID": ids, "label": L.NN, "weight": 0.05, "known": 2})
        pd.concat([t, add], ignore_index=True).to_parquet(path)
        print("H_p47ra05", len(t), "+", len(add), "at 0.05")
    # + p0013's Other on the served sharpened map (user, 2026-11-19)
    path = L.POOL / f"arms_{tag}" / "H_p13a05.parquet"
    if not path.exists():
        t = L.load_arm_table(tag, "H_p47ra05")
        ids = [p for p, q in F.pool_of.items() if q == "h13"]
        add = pd.DataFrame({"PLOTID": ids, "label": L.NN, "weight": 0.05, "known": 2})
        pd.concat([t, add], ignore_index=True).to_parquet(path)
        print("H_p13a05", len(t), "+", len(add), "at 0.05")
    # H_w10: river-bed and Andean bare-ground rows (p0004, p0007, p0007r) at 0.10
    # + p0053's Other on H_w10's sharpened map at 0.10 (user, 2026-11-20)
    path = L.POOL / f"arms_{tag}" / "H_w10p53.parquet"
    if not path.exists():
        t = L.load_arm_table(tag, "H_w10")
        ids = [p for p, q in F.pool_of.items() if q == "h53"]
        add = pd.DataFrame({"PLOTID": ids, "label": L.NN, "weight": 0.10, "known": 2})
        pd.concat([t, add], ignore_index=True).to_parquet(path)
        print("H_w10p53", len(t), "+", len(add), "at 0.10")
    # XP9 E5: H_w10p53 made mix-neutral against W1ac25 -- every class rescaled to the
    # base arm's total weight, so the hard negatives spread N->N's mass over more places
    path = L.POOL / f"arms_{tag}" / "H_w10p53_mn.parquet"
    if not path.exists() and (L.POOL / f"arms_{tag}" / "H_w10p53.parquet").exists():
        mix_neutral(L.load_arm_table(tag, "H_w10p53"),
                    L.load_arm_table(tag, "W1ac25")).to_parquet(path)
        print("H_w10p53_mn")
    # XP9 E6: H_w10p53 with the known level split by what the user judged. The false
    # change (Arizona loss hna, p0004 loss/gain) teaches the gate only (known 0); the
    # false Other (p0007, p0007r, p0013, p0053) keeps the merged level (known 1)
    path = L.POOL / f"arms_{tag}" / "H_w10p53_k01.parquet"
    src = L.POOL / f"arms_{tag}" / "H_w10p53.parquet"
    if not path.exists() and src.exists():
        t = L.load_arm_table(tag, "H_w10p53").copy()
        gate_only = t["PLOTID"].str.startswith(("hn_cov_p0026", "hn_p0004_"))
        merged = t["PLOTID"].str.startswith(("hn_p0007", "hn_p0013", "hn_p0053"))
        t.loc[gate_only, "known"] = 0
        t.loc[merged, "known"] = 1
        t.to_parquet(path)
        print("H_w10p53_k01", int(gate_only.sum()), "gate-only,", int(merged.sum()), "merged-level")
    # + p0008's dried-up river beds read as Other
    path = L.POOL / f"arms_{tag}" / "H_p478a05.parquet"
    if not path.exists():
        t = L.load_arm_table(tag, "H_p47a05")
        ids = [p for p, q in F.pool_of.items() if q == "h8a"]
        add = pd.DataFrame({"PLOTID": ids, "label": L.NN, "weight": 0.05, "known": 2})
        pd.concat([t, add], ignore_index=True).to_parquet(path)
        print("H_p478a05", len(t), "+", len(add), "at 0.05")


def build_rivers(tag: str, F, rtags, weights, base_arm: str = "H_a10_W1ac25") -> None:
    """XP10 ``H_rv<rtag>_<w x100>``: ``base_arm`` + the training-reach river-bed rows
    (``rvt_<rtag>`` pool, ``Nature -> Nature``) at each weight, known = 2. Never
    overwrites an existing arm."""
    pools = [f"rvt_{t}" for t in rtags]
    ids = [p for p, q in F.pool_of.items() if q in pools]
    assert ids and all(any(q == pl for q in F.pool_of.values()) for pl in pools), \
        f"pool(s) {pools} empty -- run build_river_bed_pool.py --stage aef"
    for w in weights:
        name = f"H_rv{'_'.join(rtags)}_{int(round(w * 100)):02d}"
        path = L.POOL / f"arms_{tag}" / f"{name}.parquet"
        if path.exists():
            print(name, "exists"); continue
        t = L.load_arm_table(tag, base_arm)
        assert not set(ids) & set(t["PLOTID"])
        add = pd.DataFrame({"PLOTID": ids, "label": L.NN, "weight": w, "known": 2})
        pd.concat([t, add], ignore_index=True).to_parquet(path)
        print(name, len(t), "+", len(add), "at", w)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="20261118b")
    ap.add_argument("--base-arm", default="W1ac25")
    ap.add_argument("--doses", nargs="+", type=float, default=[0.1, 0.5])
    ap.add_argument("--hard-neg", action="store_true",
                    help="write the H_ arms: user-judged false loss as stable Nature")
    ap.add_argument("--gate-only", action="store_true",
                    help="write the G_ arms: failed stable cells at known = 0")
    ap.add_argument("--compose", action="store_true",
                    help="write the composition / mix-neutral arms from existing X_ arms")
    ap.add_argument("--rivers", nargs="+", help="XP10: river pool tag(s) (r40c, r80nc) -> H_rv<tags>_<dose> arms")
    ap.add_argument("--river-weights", nargs="+", type=float, default=[0.05])
    args = ap.parse_args()
    if args.rivers:
        build_rivers(args.tag, L.Frames(extra=True), args.rivers, args.river_weights)
        return
    if args.hard_neg:
        F = L.Frames(extra=True)
        build_hard_neg(args.tag, F)
        build_hard_neg_patches(args.tag, F)
        return
    if args.gate_only:
        build_gate_only(args.tag, args.base_arm, args.doses)
        # the passing gate-only cells (2026-11-19) on the passing composition
        add_gate_rows(args.tag, args.base_arm, "Cq11_05",
                      ["G_lt_NN_50", "G_lucas_NN_50"], "Cq11_05G50")
        add_gate_rows(args.tag, args.base_arm, "Cq11_05",
                      ["G_lt_NN_10", "G_lucas_NN_10"], "Cq11_05G10")
        return
    if args.compose:
        tag, b = args.tag, args.base_arm
        compose(tag, b, PASSED, "C11", neutral=False)
        compose(tag, b, PASSED, "C11m", neutral=True)
        for a in STABLE_FAILED:
            compose(tag, b, [a], a + "m", neutral=True)
            compose(tag, b, [a.replace("_10", "_50")], a.replace("_10", "_50m"), neutral=True)
        aa = ["X_lt_AA_10", "X_lucas_AA_10", "X_wsfold_AA_10"]
        c9 = [a for a in PASSED if a not in ("X_typast_NN_10", "X_lucas_NA_10")]
        compose(tag, b, aa, "C_AA", neutral=False)
        compose(tag, b, aa + ["X_lt_NA_10", "X_tyna_NA_10"], "C_AA_NA", neutral=False)
        compose(tag, b, c9, "C9", neutral=False)
        compose(tag, b, [a for a in c9 if a != "X_lt_CA_10"], "C8", neutral=False)
        compose_per_class(tag, b, PASSED, "Cq11_10", 0.1)
        compose_per_class(tag, b, PASSED, "Cq11_05", 0.05)
        compose_per_class(tag, b, c9, "Cq9_10", 0.1)
        allc = sorted(a.stem for a in (L.POOL / f"arms_{tag}").glob("X_*_10.parquet"))
        compose(tag, b, allc, "Call_m", neutral=True)
        return
    F = L.Frames(extra=True)
    t = build(F, args.base_arm, args.doses, args.tag)
    print(t.to_string(index=False))
    t.to_csv(L.RES / args.tag / "external_cells.csv", index=False)


if __name__ == "__main__":
    main()
