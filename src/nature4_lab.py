"""Four-class Nature-direction level: training arms, post-hoc reads, paired report.

The level (``nature_dir_lab.first_level``)::

    loss     Nature -> Cropland | Artificial
    gain     Cropland | Artificial -> Nature
    stable   Nature -> Nature
    other    no Nature at either date

Every arm produces an out-of-fold posterior over the 6,414 base plots on the
lab's own five spatial folds (``load_context().view("full").folds``), under the
deployed gate-off read. Arms that emit the nine coarse3 classes are read by
summing within each group; arms trained on a four-class target emit the level
directly. Nothing here touches the deployed model or its map.

Arms come from two places:

* **cached** -- OOF coarse3 posteriors already on disk from ``hier_lab``,
  ``combo_lab`` and ``single_model_lab``, all on these folds and seeds (the
  cached ``deployed`` seed 0 reproduces ``nature_dir_lab``'s base to 4 d.p.);
* **trained** here, cached under ``analysis_results/nature4_lab/oof``.

Post-hoc reads applied to every arm (``READS``):

``argmax``   the summed four-class posterior, arg-max
``cost``     nested per-class multipliers on loss/gain/stable (other fixed at 1)
             chosen to maximise four-class macro-F1 on the OTHER four folds and
             applied to the held-out fold -- ``coarse3_cost_gate`` one level up
``costbal``  the same, maximising balanced accuracy (the recall-heavy end)

Usage::

    python src/nature4_lab.py --train cbfocal natother_cb --seeds 0 1 2 3 4
    python src/nature4_lab.py --report
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
import pandas as pd

from combo_lab import CN4, TAIL, Data, compose_tail
from model_zoo import HierarchicalSoftmaxNN
from nature_dir_lab import LEVEL, first_level
from project_paths import project_data_dir
from twotower_lab import COST_GRID, S2_MASK, load_context, s2off_deployed_kwargs

RES = project_data_dir("analysis_results")
OUT = RES / "nature4_lab"
OOF = OUT / "oof"

#: The four coarse3 transitions that ARE nature loss or gain.
LG4 = ["Nature -> Cropland", "Nature -> Artificial", "Cropland -> Nature",
       "Artificial -> Nature"]

#: Cached nine-class OOF posteriors, (directory, file stem).
CACHED = {
    "base":              ("hier_lab", "deployed"),
    "natother":          ("hier_lab", "natother"),
    "natother_coarse2x": ("hier_lab", "natother_coarse2x"),
    "direction":         ("hier_lab", "direction"),
    "vegart_coarse2x":   ("hier_lab", "vegart_coarse2x"),
    "vegart_fine2x":     ("hier_lab", "vegart_fine2x"),
    "spec_tail4":        ("combo_lab", "spec"),
    "cn_expert":         ("combo_lab", "cn4"),
    "fine2x_spec":       ("combo_lab", "fine2x_spec"),
    "blockhead":         ("single_model_lab", "blockhead"),
    "blockhead_w3":      ("single_model_lab", "blockhead_w3"),
    "blockhead_detach":  ("single_model_lab", "blockhead_detach"),
    "distill":           ("single_model_lab", "distill"),
}


def natother4(label: str) -> str:
    """Coarse3 label -> the level written as a transition, so the hierarchy's
    gate is still read off it (loss/gain are change, stable/other are not)."""
    return {"loss": "Natural -> Other", "gain": "Other -> Natural",
            "stable": "Natural -> Natural", "other": "Other -> Other"}[first_level(label)]


INVOLVES = {"loss": "Nature -> Other", "gain": "Nature -> Other",
            "stable": "Nature -> Other", "other": "Other -> Other"}


def to_level(probs: np.ndarray, classes: list[str]) -> np.ndarray:
    """(n, 4) posterior over LEVEL from any of the label spaces used here."""
    def grp(c):
        if c in ("Natural -> Other", "Other -> Natural", "Natural -> Natural",
                 "Other -> Other"):
            return {"Natural -> Other": "loss", "Other -> Natural": "gain",
                    "Natural -> Natural": "stable", "Other -> Other": "other"}[c]
        return first_level(c)
    g = np.array([grp(c) for c in classes])
    p = np.stack([probs[:, g == k].sum(1) for k in LEVEL], axis=1)
    return p / np.clip(p.sum(1, keepdims=True), 1e-12, None)


# --------------------------------------------------------------------------- arms
def _oof(data, cols, kwargs, seed, target=None):
    """OOF posterior and its class list; ``target`` relabels the training rows."""
    tgt = data.target if target is None else target
    classes = sorted(set(tgt))
    probs = np.zeros((len(data.view.target), len(classes)))
    for tr, te in data.view.folds:
        model = HierarchicalSoftmaxNN(cols, seed=seed, **kwargs)
        rows = data.train_rows(tr, te)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(data.frame.iloc[rows], tgt.iloc[rows].to_numpy())
            x = data.frame.iloc[data.base_pos[te]].copy()
            x[S2_MASK] = 0.0
            p, _ = model._probs(x)
        probs[np.ix_(te, [classes.index(c) for c in model.fine_classes_])] = p
    return probs, classes


_CTX = None


def _variant(arm: str, seed: int, data, cols, kw):
    """``<recipe>__key=val__key=val``: a recipe with its detail subset or model
    settings overridden. ``s2=<S2_SUBSETS key>`` swaps the privileged Sentinel-2
    tower's columns; any other key is passed to HierarchicalSoftmaxNN."""
    import ast
    from twotower_lab import s2_subset_columns, siam_s2off_kwargs
    recipe, *parts = arm.split("__")
    over = {}
    for p in parts:
        k, v = p.split("=", 1)
        try:
            over[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            over[k] = v
    subset = over.pop("s2", None)
    ctxk = over.pop("ctx", None)
    to4 = recipe == "flat4"
    if ctxk:
        # AlphaEarth k x k neighbourhood mean/std (aef_points_sourcecoop --window)
        cx = pd.read_parquet(project_data_dir("external", "aef_context")
                             / f"aef_ctx{ctxk}_base.parquet").rename(columns={"pid": "PLOTID"})
        ccols = [c for c in cx.columns if c[:2] in ("AM", "AS")]
        fr = data.frame.merge(cx[["PLOTID"] + ccols], on="PLOTID", how="left")
        fr.index = data.frame.index
        fr[ccols] = fr[ccols].astype("float64")
        from combo_lab import Data as _D
        data = _D(data.view, frame=fr, target=data.target)
    if recipe == "siamcos_nat":
        c, k = siam_s2off_kwargs(_CTX, siam_cos_weight=0.3, siam_cos_margin=0.3,
                                 middle="natother")
    else:
        c, k = cols, dict(kw, middle="natother") if recipe == "natother" else dict(kw)
    if subset:
        detail = s2_subset_columns(_CTX.s2_stat_cols, subset)
        c = [x for x in c if x not in k["tess_columns"]] + list(detail)
        k = dict(k, tess_columns=list(detail))
    if ctxk:
        c = list(c) + ccols
        k = dict(k, aef_columns=list(k["aef_columns"]) + ccols)
    k.update(over)
    return _oof(data, c, k, seed, data.target.map(natother4) if to4 else None)


STATE_POOLS = {
    "glance": "embeddings/state_labels_glance_strict_2018.parquet",
    "lucas": "external/lucas_panel/state_pool_lucas_crib2.parquet",
    "both": "external/lucas_panel/state_pool_glance_lucas_crib2.parquet",
    # RECOVER's own stable plots at 2019-2023 (the ledger's year augmentation),
    # alone and with GLanCE; GLanCE + 8,000 hcropland30 cropland positives;
    # GLanCE + SwissCrop25 with its grassland read as Nature (cribsheet:
    # permanent grassland) or dropped.
    "stableyears": "external/state_pools/stableyears.parquet",
    "glancesy": "external/state_pools/glance_stableyears.parquet",
    "glancehcrop": "external/state_pools/glance_hcrop.parquet",
    "glanceswissnat": "external/state_pools/glance_swissnat.parquet",
    "glanceswisscore": "external/state_pools/glance_swisscore.parquet",
}


def _with_years(data):
    """``data`` with the AlphaEarth 2019-2023 blocks merged on, and their names.

    The annual table carries 76 repeated PLOTIDs with identical values (checked:
    every frame row matches, none NaN, and its 2018/2024/diff columns equal the
    frame's exactly), so it is de-duplicated before the merge."""
    from combo_lab import Data as _D
    ann = pd.read_parquet(project_data_dir("embeddings")
                          / "embeddings_habloss_recover_annual.parquet")
    mid = [c for c in ann.columns if c[:1] == "A" and c[-4:] in
           ("2019", "2020", "2021", "2022", "2023")]
    ann = ann.drop_duplicates("PLOTID")[["PLOTID"] + mid]
    fr = data.frame.merge(ann, on="PLOTID", how="left")
    fr.index = data.frame.index
    fr[mid] = fr[mid].astype("float64")
    assert not fr[mid].isna().any().any()
    return _D(data.view, frame=fr, target=data.target), mid


def _oof_state(data, seed, pool_name, epochs=30, flat=False, extra=None):
    """Siamese encoder pretrained on single-date states, then fitted to the
    level (Natural/Other middle, or the flat four-class target). The pool is
    cut to each fold's training blocks, as in ``cv_probs_state_fine``."""
    from twotower_lab import SIAM_AUX, siam_s2off_kwargs
    pool = pd.read_parquet(project_data_dir() / STATE_POOLS[pool_name])
    pool = pool.astype({c: "float64" for c in pool.columns if c.startswith("A")})
    over = dict(siam_cos_weight=SIAM_AUX, siam_cos_margin=0.3, siam_state_weight=0.0,
                siam_state_source="external", siam_state_pretrain=epochs,
                siam_state_class_weight="balanced")
    if not flat:
        over["middle"] = "natother"
    else:   # the flat target's endpoints are Natural / Other
        pool = pool.assign(state=np.where(pool.state.str.lower() == "nature", "natural", "other"))
    extra = dict(extra or {})
    subset = extra.pop("s2", None)
    yrs = extra.pop("yrs", None)      # flat | cayley | fc | deepset
    cols, kw = siam_s2off_kwargs(_CTX, **over)
    if subset:
        from twotower_lab import s2_subset_columns
        detail = list(s2_subset_columns(_CTX.s2_stat_cols, subset))
        cols = [x for x in cols if x not in kw["tess_columns"]] + detail
        kw = dict(kw, tess_columns=detail)
    if yrs:
        data, mid = _with_years(data)
        cols = list(cols) + mid
        kw = dict(kw, aef_columns=list(kw["aef_columns"]) + mid)
        if yrs != "flat":
            kw["siam_years"] = yrs
    kw.update(extra)
    tgt = data.target.map(natother4) if flat else data.target
    classes = sorted(set(tgt))
    probs = np.zeros((len(data.view.target), len(classes)))
    for tr, te in data.view.folds:
        blocks = set(data.view.frame.iloc[tr]["block_id"].unique())
        model = HierarchicalSoftmaxNN(cols, seed=seed, **kw)
        rows = data.train_rows(tr, te)        # == tr unless a transition pool is attached
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(data.frame.iloc[rows], tgt.iloc[rows].to_numpy(),
                      state_frame=pool[pool["block_id"].isin(blocks)])
            x = data.frame.iloc[data.base_pos[te]].copy()
            x[S2_MASK] = 0.0
            p, _ = model._probs(x)
        probs[np.ix_(te, [classes.index(c) for c in model.fine_classes_])] = p
    return probs, classes


def train_arm(arm: str, seed: int, data, cols, kw) -> tuple[np.ndarray, list[str]]:
    if arm.startswith("statepre_"):           # statepre_<pool>[_flat][__key=val...]
        import ast
        head, *parts = arm.split("__")
        extra = {}
        for p in parts:
            k, v = p.split("=", 1)
            try:
                extra[k] = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                extra[k] = v
        name = head.split("_")[1]
        return _oof_state(data, seed, name, flat=head.endswith("_flat"), extra=extra)
    if "__" in arm:
        return _variant(arm, seed, data, cols, kw)
    t9 = data.target
    if arm == "base":                                     # cached seeds 0-4, trained beyond
        return _oof(data, cols, kw, seed)
    if arm == "natother":
        return _oof(data, cols, dict(kw, middle="natother"), seed)
    if arm == "base_b":                                   # self-floor block
        return _oof(data, cols, kw, seed + 100)
    if arm == "cbfocal":
        return _oof(data, cols, dict(kw, loss="cb_focal"), seed)
    if arm == "natother_cb":
        return _oof(data, cols, dict(kw, loss="cb_focal", middle="natother"), seed)
    if arm == "natother_mid2x":
        return _oof(data, cols, dict(kw, middle="natother", level_weights=(1.0, 2.0, 1.0)), seed)
    if arm == "natother_mid3x":
        return _oof(data, cols, dict(kw, middle="natother", level_weights=(1.0, 3.0, 1.0)), seed)
    if arm == "natother_b":                               # self-floor / 2-net control
        return _oof(data, cols, dict(kw, middle="natother"), seed + 100)
    if arm == "flat4_b":
        return _oof(data, cols, kw, seed + 100, t9.map(natother4))
    import re
    m = re.fullmatch(r"(natother|flat4|natother_mid3x)_e(\d+)(_b)?", arm)
    if m and not (m.group(1) == "natother" and m.group(2) == "45" and not m.group(3)):
        k = dict(kw, epochs=int(m.group(2)))
        if m.group(1).startswith("natother"):
            k["middle"] = "natother"
        if m.group(1) == "natother_mid3x":
            k["level_weights"] = (1.0, 3.0, 1.0)
        sd = seed + (100 if m.group(3) else 0)
        return _oof(data, cols, k, sd, t9.map(natother4) if m.group(1) == "flat4" else None)
    if arm in ("siamcos_flat4", "siamcos_flat4_b", "siamcos_nat_b"):
        from twotower_lab import siam_s2off_kwargs
        over = dict(siam_cos_weight=0.3, siam_cos_margin=0.3)
        if arm == "siamcos_nat_b":
            scols, skw = siam_s2off_kwargs(_CTX, middle="natother", **over)
            return _oof(data, scols, skw, seed + 100)
        scols, skw = siam_s2off_kwargs(_CTX, **over)
        return _oof(data, scols, skw, seed + (100 if arm.endswith("_b") else 0),
                    t9.map(natother4))
    if arm in ("siamcos_nat", "siamcos_base", "siam_nat"):
        from twotower_lab import siam_s2off_kwargs
        over = {} if arm == "siam_nat" else dict(siam_cos_weight=0.3, siam_cos_margin=0.3)
        if arm != "siamcos_base":
            over["middle"] = "natother"
        scols, skw = siam_s2off_kwargs(_CTX, **over)
        return _oof(data, scols, skw, seed)
    if arm in ("siamstate_nat", "siamstate_base"):
        from twotower_lab import state_pretrain_idea
        over = {"middle": "natother"} if arm == "siamstate_nat" else {}
        fn = state_pretrain_idea(f"_n4_{arm}_{seed}", "nature4 arm", base="s2off", **over)
        _, _, _, (fp, fc) = fn(_CTX, data.view, seed)
        return fp, list(fc)
    if arm == "natother_cbfine":
        return _oof(data, cols, dict(kw, middle="natother", loss="cb_focal", cb_levels="fine"), seed)
    if arm == "flat4_cbfine":
        return _oof(data, cols, dict(kw, loss="cb_focal", cb_levels="fine"), seed, t9.map(natother4))
    if arm == "natother_wce":
        return _oof(data, cols, dict(kw, middle="natother", loss="weighted_ce", cb_levels="fine"), seed)
    if arm == "base_e45":
        return _oof(data, cols, dict(kw, epochs=45), seed)
    if arm == "natother_e45":
        return _oof(data, cols, dict(kw, middle="natother", epochs=45), seed)
    if arm == "flat4":                                    # dedicated four-class target
        return _oof(data, cols, kw, seed, t9.map(natother4))
    if arm == "flat4_cb":
        return _oof(data, cols, dict(kw, loss="cb_focal"), seed, t9.map(natother4))
    if arm == "spec_lg4":                                 # loss/gain specialist
        base = load_arm("base", seed)
        return compose_tail(data, cols, kw, seed, base[0], base[1], LG4), base[1]
    if arm == "natother_spec_lg4":
        base = load_arm("natother", seed)
        return compose_tail(data, cols, kw, seed, base[0], base[1], LG4), base[1]
    if arm == "blockhead_lg4":
        return _oof(data, cols, dict(kw, block_head=LG4, block_weight=1.0), seed)
    if arm == "involves":                                 # binary "Nature at either date?"
        pb, cb = _oof(data, cols, kw, seed, t9.map(lambda c: INVOLVES[first_level(c)]))
        p_inv = pb[:, cb.index("Nature -> Other")]
        base = to_level(*load_arm("base", seed))
        nat = base[:, :3] / np.clip(base[:, :3].sum(1, keepdims=True), 1e-12, None)
        p = np.column_stack([nat * p_inv[:, None], 1 - p_inv])
        return p, ["Natural -> Other", "Other -> Natural", "Natural -> Natural",
                   "Other -> Other"]
    raise KeyError(arm)


def load_arm(arm: str, seed: int):
    if arm in CACHED and not (OOF / f"{arm}_seed{seed}.npz").exists():
        d, stem = CACHED[arm]
        if d == "hier_lab":
            z = np.load(RES / d / f"{stem}_seed{seed}.npz", allow_pickle=True)
            return z["probs"], list(z["classes"])
        z = np.load(RES / "hier_lab" / f"deployed_seed{seed}.npz", allow_pickle=True)
        return np.load(RES / d / f"{stem}_seed{seed}.npy"), list(z["classes"])
    z = np.load(OOF / f"{arm}_seed{seed}.npz", allow_pickle=True)
    return z["probs"], list(z["classes"])


def has_arm(arm: str, seed: int) -> bool:
    if (OOF / f"{arm}_seed{seed}.npz").exists():
        return True
    if arm in CACHED:
        d, stem = CACHED[arm]
        ext = "npz" if d == "hier_lab" else "npy"
        return (RES / d / f"{stem}_seed{seed}.{ext}").exists()
    return (OOF / f"{arm}_seed{seed}.npz").exists()


# -------------------------------------------------------------------------- reads
def score(truth: np.ndarray, pred: np.ndarray) -> dict:
    out = {"acc": float((truth == pred).mean())}
    f1s, recs = [], []
    for g in LEVEL:
        tp = float(((pred == g) & (truth == g)).sum())
        npred, ntrue = float((pred == g).sum()), float((truth == g).sum())
        pr = tp / npred if npred else 0.0
        rc = tp / ntrue if ntrue else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        out.update({f"rec_{g}": rc, f"prec_{g}": pr, f"f1_{g}": f1})
        f1s.append(f1)
        recs.append(rc)
    out["macro_f1"] = float(np.mean(f1s))
    out["bal_acc"] = float(np.mean(recs))
    out["change_f1"] = float(np.mean(f1s[:2]))          # mean F1 of loss and gain
    return out


def nested_costs(p4, truth, folds, objective="macro_f1", passes=2, guard=()):
    """Per-class multipliers (loss, gain, stable; other = 1), nested over folds.

    ``guard`` names classes whose training-fold F1 may not fall below its
    arg-max value: a multiplier set that buys macro-F1 by spending them is
    rejected rather than traded.
    """
    lv = np.array(LEVEL)
    pred = np.empty(len(truth), dtype=object)
    chosen = []
    for tr, te in folds:
        costs = np.ones(4)
        floor = score(truth[tr], lv[p4[tr].argmax(1)])

        def f(c):
            s = score(truth[tr], lv[(p4[tr] * c).argmax(1)])
            if any(s[f"f1_{g}"] < floor[f"f1_{g}"] for g in guard):
                return -1.0
            return s[objective]
        best = f(costs)
        for _ in range(passes):
            for j in range(3):
                for m in COST_GRID:
                    trial = costs.copy()
                    trial[j] = m
                    got = f(trial)
                    if got > best:
                        best, costs = got, trial
        pred[te] = lv[(p4[te] * costs).argmax(1)]
        chosen.append(costs.tolist())
    return pred.astype(str), chosen


def nested_lr(pfull, truth, folds):
    """Multinomial logistic recalibration of log p(full) -> the level, nested."""
    from sklearn.linear_model import LogisticRegression
    x = np.log(np.clip(pfull, 1e-6, 1.0))
    out = np.zeros((len(truth), 4))
    for tr, te in folds:
        m = LogisticRegression(C=1.0, max_iter=2000).fit(x[tr], truth[tr])
        pr = m.predict_proba(x[te])
        out[te] = pr[:, [list(m.classes_).index(g) for g in LEVEL]]
    return out


READS = {
    "argmax":  lambda p, pf, t, f: (np.array(LEVEL)[p.argmax(1)], None),
    "cost":    lambda p, pf, t, f: nested_costs(p, t, f, "macro_f1"),
    "costbal": lambda p, pf, t, f: nested_costs(p, t, f, "bal_acc"),
    "lr":      lambda p, pf, t, f: (np.array(LEVEL)[nested_lr(pf, t, f).argmax(1)], None),
    "lr_cost": lambda p, pf, t, f: nested_costs(nested_lr(pf, t, f), t, f, "macro_f1"),
}


def report(view, seeds, stacks, only=None):
    truth = np.array([first_level(t) for t in view.truth_fine])
    arms = [a for a in list(CACHED) + sorted({p.name.rsplit("_seed", 1)[0]
                                              for p in OOF.glob("*.npz")})
            if all(has_arm(a, s) for s in seeds)]
    arms = list(dict.fromkeys(arms))
    if only:
        arms = [a for a in arms if a in only or a == "base" or a == "base_b"]
    pf = {(a, s): load_arm(a, s) for a in arms for s in seeds}
    p4 = {k: to_level(*v) for k, v in pf.items()}
    pf = {k: v[0] for k, v in pf.items()}
    for name, parts in stacks.items():                   # posterior averages
        if all((a, s) in p4 for a in parts for s in seeds):
            arms.append(name)
            for s in seeds:
                p4[(name, s)] = np.mean([p4[(a, s)] for a in parts], axis=0)
                pf[(name, s)] = np.concatenate([np.log(np.clip(pf[(a, s)], 1e-6, 1))
                                                for a in parts], axis=1)
                pf[(name, s)] = np.exp(pf[(name, s)])
    # 5-seed ensembles in disjoint blocks: what the deployed --seeds 5 map serves.
    blocks = [seeds[i:i + 5] for i in range(0, len(seeds) - 4, 5)]
    rows, ens, costs_log = [], [], {}
    for a in arms:
        for s in seeds:
            for r, fn in READS.items():
                pred, c = fn(p4[(a, s)], pf[(a, s)], truth, view.folds)
                rows.append(dict(arm=a, read=r, seed=s, **score(truth, pred)))
                if c is not None:
                    costs_log[f"{a}|{r}|{s}"] = c
        for b, blk in enumerate(blocks):
            pe = np.mean([p4[(a, s)] for s in blk], axis=0)
            pfe = np.mean([pf[(a, s)] for s in blk], axis=0)
            for r, fn in READS.items():
                pred, _ = fn(pe, pfe, truth, view.folds)
                ens.append(dict(arm=a, read=r, seed=b, **score(truth, pred)))
        print(f"scored {a}", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(ens), costs_log


def paired(df: pd.DataFrame, ref=("base", "argmax")) -> pd.DataFrame:
    metrics = [c for c in df.columns if c not in ("arm", "read", "seed")]
    base = df[(df.arm == ref[0]) & (df.read == ref[1])].set_index("seed")[metrics]
    out = []
    for (a, r), g in df.groupby(["arm", "read"], sort=False):
        g = g.set_index("seed")[metrics]
        common = g.index.intersection(base.index)
        d = g.loc[common] - base.loc[common]
        row = {"arm": a, "read": r, "n_seeds": len(common)}
        for m in metrics:
            row[f"{m}"] = g[m].mean()
            row[f"d_{m}"] = d[m].mean()
            row[f"sd_{m}"] = d[m].std(ddof=1) if len(common) > 1 else np.nan
            row[f"up_{m}"] = int((d[m] > 0).sum())
            row[f"dn_{m}"] = int((d[m] < 0).sum())
        out.append(row)
    return pd.DataFrame(out)


STACKS = {
    "stack_base_natother": ["base", "natother"],
    "stack_base_flat4": ["base", "flat4"],
    "stack_base_spec_lg4": ["base", "spec_lg4"],
    "stack_natother_flat4": ["natother", "flat4"],
    "stack_base_natother_flat4": ["base", "natother", "flat4"],
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="*", default=[])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    OOF.mkdir(parents=True, exist_ok=True)
    ctx = load_context()
    view = ctx.view("full")
    global _CTX
    _CTX = ctx

    if a.train:
        detail, kw = s2off_deployed_kwargs(ctx)
        assert len(detail) == 78, len(detail)
        cols = ctx.aef_cols + detail
        from nature4_crib import maybe_crib, prefix
        data = Data(view, target=maybe_crib(view.frame, view.target))
        for arm in a.train:
            for s in a.seeds:
                path = OOF / f"{prefix()}{arm}_seed{s}.npz"
                if path.exists() or (not prefix() and has_arm(arm, s)):
                    continue
                probs, classes = train_arm(arm, s, data, cols, kw)
                np.savez_compressed(path, probs=probs, classes=np.array(classes, dtype=object))
                truth = np.array([first_level(t) for t in view.truth_fine])
                sc = score(truth, np.array(LEVEL)[to_level(probs, classes).argmax(1)])
                print(f"{arm:20s} seed {s}  macroF1={sc['macro_f1']:.4f} "
                      f"f1_loss={sc['f1_loss']:.3f} f1_gain={sc['f1_gain']:.3f} "
                      f"f1_stable={sc['f1_stable']:.3f} f1_other={sc['f1_other']:.3f}",
                      flush=True)

    if a.report:
        df, ens, costs = report(view, a.seeds, STACKS, a.only)
        tag = f"_s{len(a.seeds)}"
        df.to_csv(OUT / f"per_seed{tag}.csv", index=False)
        ens.to_csv(OUT / f"ensemble{tag}.csv", index=False)
        pr = paired(df)
        pr.to_csv(OUT / f"paired{tag}.csv", index=False)
        pe = paired(ens)
        pe.to_csv(OUT / f"paired_ens{tag}.csv", index=False)
        (OUT / "costs.json").write_text(json.dumps(costs))
        cols = ["arm", "read", "n_seeds", "macro_f1", "d_macro_f1", "up_macro_f1",
                "dn_macro_f1", "d_f1_loss", "d_f1_gain", "d_f1_stable", "d_f1_other",
                "d_acc"]
        pd.set_option("display.width", 250)
        print(pr[cols].round(4).to_string(index=False))
        print("\n=== 5-seed ensemble blocks, paired vs base argmax ensemble ===")
        print(pe[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
