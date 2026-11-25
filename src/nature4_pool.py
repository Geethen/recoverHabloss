"""Extra training data for the four-class level: external pools and synthetic change.

Scored exactly like ``nature4_lab``: out-of-fold over the 6,414 base plots on
the lab's five spatial folds, gate-off read. Training rows for fold k are the
base rows of the other folds, plus

* **pool rows** whose 20 deg ``block_id`` is not a test block of fold k
  (round1_refit's leakage rule), and/or
* **synthetic transitions** built from fold k's *training* base rows only:
  the 2018 AlphaEarth block of one stable plot recombined with the 2024 block
  of the nearest stable plot of another class (great-circle, <= ``max_km``),
  ``diff`` recomputed (it is exactly 2024 - 2018 in the table), the detail
  gate off (``S2_MASK = 0``) since no Sentinel-2 pair exists for the pair.

Pools (all carry AlphaEarth + the full Sentinel-2 table)::

    wsf_onset   1,398 WSF first-detection cells, Nature -> Artificial (W s0)
    wsf_pure    1,398 filtered onsets (W pure_s1)
    wsf_old     2,792 WSF built-by-2018 cells, Artificial -> Artificial (W6)
    ty_na         200 Tyukavina settlement cells, WSF-confirmed N -> A
    ty_pasture  1,065 Tyukavina forest -> pasture, N -> N
    b1            144 round one, Dina-adjudicated

    python src/nature4_pool.py --arms ty_na b1 synth_gain --recipes natother flat4
"""
from __future__ import annotations

import argparse
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from combo_lab import Data
from infer_s2 import _with_extra_rows
from model_zoo import HierarchicalSoftmaxNN
from nature4_lab import OOF, natother4
from project_paths import project_data_dir
from twotower_lab import S2_FEATURES, S2_MASK, load_context, s2off_deployed_kwargs

D = project_data_dir()
TY = D / "external" / "tyukavina2025_drivers" / "pool"
FILES = {
    "wsf_onset": (D / "wsf" / "aef_wsf_s0.parquet", D / "wsf" / "s2_features_wsf_s0.parquet", None),
    "wsf_pure": (D / "wsf" / "aef_wsf_pure_s1.parquet", D / "wsf" / "s2_features_wsf_pure_s1.parquet", None),
    "wsf_old": (D / "wsf" / "aef_wsf_old_s1.parquet", D / "wsf" / "s2_features_wsf_old_s1_full.parquet", None),
    "ty_na": (TY / "aef_batch1_plus_ty.parquet", TY / "s2_features_batch1_plus_ty.parquet", "tyukavina_na_wsf"),
    "ty_pasture": (TY / "aef_batch1_plus_ty.parquet", TY / "s2_features_batch1_plus_ty.parquet", "tyukavina_pasture"),
    "b1": (TY / "aef_batch1_plus_ty.parquet", TY / "s2_features_batch1_plus_ty.parquet", "round1"),
}
#: Europe's land take reference sample (probe_eu_landtake.py; Zenodo 17713897):
#: VHR-interpreted 10 m pixels, no Sentinel-2 (detail gate 0), one pool per group.
LT = D / "external" / "eu_landtake" / "pool"
for _g in ("NA", "CA", "NN", "CC", "AA"):
    FILES[f"lt_{_g}"] = (LT / "aef_eu_landtake.parquet", D / "external" / "lucas_panel"
                         / "s2_empty.parquet", f"eulandtake_{_g}")
LP = D / "external" / "lucas_panel"
#: LUCAS_LEGEND=lu|lu2 selects lucas_panel.py's land-use legends (same points and
#: embeddings, relabelled); unset = the cover legend with the |diff| tiers.
import os
_LG = os.environ.get("LUCAS_LEGEND", "")
if _LG:
    for tier in ("all", "insitu", "strict", "cop"):
        FILES[f"lucas_{tier}"] = (LP / ("aef_lucas_panel_coverc.parquet" if _LG == "cover"
                                        else f"aef_lucas_panel_{_LG}.parquet"),
                                  LP / "s2_empty.parquet", f"lucas_{tier}")
elif (LP / "aef_lucas_panel_v2.parquet").exists():
    # LUCAS 2018 -> 2022 panel (lucas_panel.py); no Sentinel-2, so the detail gate
    # is 0 for these rows. One file per quality tier, cut by `source`.
    # v2 adds the embedding-agreement tiers: change rows kept only where the
    # AlphaEarth 2024-2018 difference is visible (|diff| >= 0.5), stable rows only
    # where it is not.
    for tier in ("all", "insitu", "strict", "visall", "visinsitu"):
        FILES[f"lucas_{tier}"] = (LP / "aef_lucas_panel_v2.parquet",
                                  LP / "s2_empty.parquet", f"lucas_{tier}")

#: arm -> (pools, {synthetic kind: rows per fold}, pool row cap per pool or None)
ARMS = {
    "nopool":           ([], {}, None),
    "ty_na":            (["ty_na"], {}, None),
    "b1":               (["b1"], {}, None),
    "ty_na_b1":         (["ty_na", "b1"], {}, None),
    "wsf_onset560":     (["wsf_onset"], {}, 560),
    "wsf_pure560":      (["wsf_pure"], {}, 560),
    "wsf_old560":       (["wsf_old"], {}, 560),
    "ty_all_b1":        (["ty_na", "ty_pasture", "b1"], {}, None),
    "all_pools":        (["ty_na", "b1", "wsf_pure", "wsf_old"], {}, 560),
    "synth_gain250":    ([], {"gain": 250}, None),
    "synth_gain1000":   ([], {"gain": 1000}, None),
    "synth_loss500":    ([], {"loss": 500}, None),
    "synth_both":       ([], {"gain": 500, "loss": 500}, None),
    "ty_na_b1_synth":   (["ty_na", "b1"], {"gain": 500}, None),
    "lucas_all":        (["lucas_all"], {}, None),
    "lucas_insitu":     (["lucas_insitu"], {}, None),
    "lucas_strict":     (["lucas_strict"], {}, None),
    "lucas_visall":     (["lucas_visall"], {}, None),
    "lucas_visinsitu":  (["lucas_visinsitu"], {}, None),
    "lucas_change_insitu": (["lucas_insitu"], {}, None),   # change rows only (filtered below)
    "lucas_insitu_ty_b1": (["lucas_insitu", "ty_na", "b1"], {}, None),
    "lucas_cop":        (["lucas_cop"], {}, None),
    "lucas_cop_nogain": (["lucas_cop"], {}, None),
    "lucas_insitu_nogain": (["lucas_insitu"], {}, None),
    "lucas_cop_lossonly": (["lucas_cop"], {}, None),
    # EU land take: human change rows, then with the "no land take" stable rows
    "lt_na":            (["lt_NA"], {}, None),
    "lt_change":        (["lt_NA", "lt_CA"], {}, None),
    "lt_na_nn":         (["lt_NA", "lt_NN"], {}, None),
    "lt_all":           (["lt_NA", "lt_CA", "lt_NN", "lt_CC", "lt_AA"], {}, None),
    "lt_ca":            (["lt_CA"], {}, None),
    "lt_ca160":         (["lt_CA"], {}, 160),
    "lt_na160":         (["lt_NA"], {}, 160),
    "lt_change160":     (["lt_NA", "lt_CA"], {}, 160),
    "lt_all400":        (["lt_NA", "lt_CA", "lt_NN", "lt_CC", "lt_AA"], {}, 400),
}
#: arms whose pool rows drop LUCAS gain (it does not transfer, R5) / keep loss only
NOGAIN = {"lucas_cop_nogain", "lucas_insitu_nogain"}
LOSSONLY = {"lucas_cop_lossonly"}
#: arms whose pool rows are restricted to loss/gain transitions
CHANGE_ONLY = {"lucas_change_insitu"}


def merged_context(tmp: Path):
    aefs, s2s, member = [], [], {}
    seen = set()
    for name, (a, s, src) in FILES.items():
        df = pd.read_parquet(a)
        if src is not None and src.startswith("lucas_"):
            df = df[df[f"tier_{src[6:]}"].astype(bool)]
        elif src is not None:
            df = df[df.source.astype(str).str.startswith(src)]
        ids = set(df.PLOTID)
        member[name] = ids
        new = df[~df.PLOTID.isin(seen)]
        seen |= ids
        aefs.append(new)
        s2 = pd.read_parquet(s)
        s2s.append(s2[s2.PLOTID.isin(set(new.PLOTID))])
    aef = pd.concat(aefs, ignore_index=True)
    s2 = pd.concat(s2s, ignore_index=True).drop_duplicates("PLOTID")
    ap, sp = tmp / "pool_aef.parquet", tmp / "pool_s2.parquet"
    aef.to_parquet(ap)
    s2.to_parquet(sp)
    a_path, s_path = _with_extra_rows(project_data_dir("embeddings", S2_FEATURES), (ap, sp), tmp)
    return load_context(input_path=a_path, s2_path=s_path), member


def _haversine_nn(src_ll, dst_ll):
    from sklearn.neighbors import BallTree
    tree = BallTree(np.radians(dst_ll[:, ::-1]), metric="haversine")  # (lat, lon)
    d, i = tree.query(np.radians(src_ll[:, ::-1]), k=1)
    return d[:, 0] * 6371.0, i[:, 0]


def synth_rows(frame, target, rows, kind, n, rng, aef_cols, max_km=50.0):
    """``n`` recombined transitions of ``kind`` ('gain' | 'loss') from ``rows``."""
    t = target.iloc[rows].to_numpy()
    nat = rows[t == "Nature -> Nature"]
    oth = rows[np.isin(t, ["Cropland -> Cropland", "Artificial -> Artificial"])]
    early, late = (oth, nat) if kind == "gain" else (nat, oth)
    pick = rng.choice(early, size=min(n * 3, len(early)), replace=len(early) < n * 3)
    ll = frame[["lon", "lat"]].astype("float64").to_numpy()
    km, j = _haversine_nn(ll[pick], ll[late])
    ok = km <= max_km
    pick, partner = pick[ok][:n], late[j[ok]][:n]
    y18 = [c.split(" -> ")[0] for c in target.iloc[pick]]
    y24 = [c.split(" -> ")[1] for c in target.iloc[partner]]
    out = frame.iloc[pick].copy()
    c24 = [c for c in aef_cols if c.endswith("_2024")]
    out[c24] = frame.iloc[partner][c24].to_numpy()
    for c in c24:
        stem = c[:-5]
        out[f"{stem}_diff"] = out[c].astype("float64") - out[f"{stem}_2018"].astype("float64")
    out[S2_MASK] = 0.0
    out["PLOTID"] = [f"synth_{kind}_{i}" for i in range(len(out))]
    labels = pd.Series([f"{a} -> {b}" for a, b in zip(y18, y24)], index=out.index)
    return out, labels


def recipe_kwargs(ctx, recipe, cols, kw):
    """(columns, kwargs) for a recipe name; siamese ones use the N8b encoder."""
    if recipe.startswith("siamcos"):
        from twotower_lab import siam_s2off_kwargs
        over = dict(siam_cos_weight=0.3, siam_cos_margin=0.3)
        if recipe == "siamcos_nat":
            over["middle"] = "natother"
        return siam_s2off_kwargs(ctx, **over)
    return cols, (dict(kw, middle="natother") if recipe == "natother" else kw)


def oof(data, cols, k, seed, recipe, synth, aef_cols):
    if recipe.startswith("statepre_"):
        # any nature4_lab state-pretrained arm (the best single network), with the
        # pool rows supplied through data.train_rows
        assert not synth, "synthetic rows are not wired into the state-pretrained arms"
        from nature4_lab import train_arm
        return train_arm(recipe, seed, data, cols, k)
    to4 = recipe in ("flat4", "siamcos_flat4")
    tgt = data.target.map(natother4) if to4 else data.target
    classes = sorted(set(tgt))
    probs = np.zeros((len(data.view.target), len(classes)))
    rng = np.random.default_rng(1000 + seed)
    for tr, te in data.view.folds:
        rows = data.train_rows(tr, te)
        X, y = data.frame.iloc[rows], tgt.iloc[rows]
        for kind, n in synth.items():
            sx, sy = synth_rows(data.frame, data.target, data.base_pos[tr], kind, n, rng, aef_cols)
            X = pd.concat([X, sx], ignore_index=True)
            y = pd.concat([y.reset_index(drop=True),
                           (sy.map(natother4) if to4 else sy).reset_index(drop=True)],
                          ignore_index=True)
        model = HierarchicalSoftmaxNN(cols, seed=seed, **k)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X, y.to_numpy())
            x = data.frame.iloc[data.base_pos[te]].copy()
            x[S2_MASK] = 0.0
            p, _ = model._probs(x)
        probs[np.ix_(te, [classes.index(c) for c in model.fine_classes_])] = p
    return probs, classes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--recipes", nargs="+", default=["natother", "flat4"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    base = load_context().view("full")
    # load_context reads the merged tables into memory, so the ~190 MB of temp
    # parquet can go as soon as it has loaded (/tmp is 3.7 GB here).
    with tempfile.TemporaryDirectory(prefix="nature4_pool_") as scratch:
        ctx, member = merged_context(Path(scratch))
    full = ctx.view("full")
    from nature4_crib import maybe_crib, prefix
    frame, target = full.frame, maybe_crib(full.frame, full.target)
    pid = frame.PLOTID.to_numpy()
    base_ids = set(base.frame.PLOTID)
    is_base = np.array([p in base_ids for p in pid])
    base_pos = np.flatnonzero(is_base)
    assert (pid[base_pos] == base.frame.PLOTID.to_numpy()).all()
    assert (target.to_numpy()[base_pos] == maybe_crib(base.frame, base.target).to_numpy()).all()
    import nature4_lab
    nature4_lab._CTX = ctx
    detail, kw = s2off_deployed_kwargs(ctx)
    assert len(detail) == 78, len(detail)
    cols = ctx.aef_cols + detail
    for arm in a.arms:
        pools, synth, cap = ARMS[arm]
        rng = np.random.default_rng(7)
        new = []
        for p in pools:
            pos = np.flatnonzero(np.isin(pid, list(member[p])) & ~is_base)
            if cap and len(pos) > cap * 5 // 4:
                # ~cap rows per fold after the block hold-out drops ~1/5
                pos = rng.choice(pos, size=cap * 5 // 4, replace=False)
            if arm in NOGAIN or arm in LOSSONLY:
                from nature_dir_lab import first_level as _fl
                lev = np.array([_fl(x) for x in target.to_numpy()[pos]])
                pos = pos[lev != "gain"] if arm in NOGAIN else pos[lev == "loss"]
            if arm in CHANGE_ONLY:
                t = target.to_numpy()[pos]
                pos = pos[np.array([a.split(" -> ")[0] != a.split(" -> ")[1] for a in t])]
            new.append(pos)
        new_pos = np.concatenate(new) if new else np.array([], dtype=int)
        data = Data(base, frame=frame, target=target, new_pos=new_pos, base_pos=base_pos)
        for recipe in a.recipes:
            for s in a.seeds:
                lg = f"_{_LG}" if arm.startswith("lucas") and _LG else ""
                path = OOF / f"{prefix()}P_{arm}{lg}_{recipe}_seed{s}.npz"
                if path.exists():
                    continue
                rc, rk = recipe_kwargs(ctx, recipe, cols, kw)
                probs, classes = oof(data, rc, rk, s, recipe, synth, ctx.aef_cols)
                np.savez_compressed(path, probs=probs, classes=np.array(classes, dtype=object))
                print(f"{arm} {recipe} seed {s} pool_rows={len(new_pos)} done", flush=True)


if __name__ == "__main__":
    main()
