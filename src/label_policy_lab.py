"""Refit the four-class Nature ensemble under each label policy, and score it.

The model is ``infer_nature4.py``'s, read at both of its levels: the class-wise
weighted ensemble of M1/M2/M3 gives P(loss/gain/stable/other), and the siamese
members' within-group split composes the nine transitions by the chain rule
(``infer_nature4.compose_nine``). Arms are the training tables written by
``src/build_label_policies.py`` (rows: PLOTID, label, weight, known).

Protocol (agreed 2026-11-18)
----------------------------
* **Folds**: the lab's five spatial folds over the 6,414 base plots
  (``load_context().view("full").folds``), exactly as ``nature4_lab``. A
  round-one row joins fold k's training set only if its 20 deg block is not one
  of fold k's test blocks (``combo_lab.Data.train_rows``'s rule).
* **Training**: a base row trains fold k iff its plot is in fold k's training
  plots. Each member gets the arm's labels, weights and ``known`` levels
  (``fit(sample_weight=, known=)``); M2's flat four-class target knows the
  four-class level whenever the row knows ``known >= 1``. The state-pretrain
  pool is cut to the fold's training blocks, as in ``nature4_lab._oof_state``.
* **Test labels are FIXED across arms** (``label_points_<tag>.test_label``):
  the agreed audit label where both readers agree, the file label elsewhere,
  and the 168 disputed plots are not scored in any arm. Nine-class truth reads
  ``Nature -> Logged`` as ``Nature -> Nature`` (as the nine-class map does);
  four-class truth reads it as loss (the cribsheet).
* **Class-wise member weights** are refitted per arm, seed and fold, on the
  other four folds' OOF posteriors against the fixed labels (coordinate ascent
  on ``infer_nature4.classwise_weights``'s grid), so no arm is scored with
  weights tuned to another arm's labels.
* **Reads**: four-class macro-F1 and per-class P/R/F1, accuracy, balanced
  accuracy; nine-class macro-F1, per-class F1, change-F1 (nine-class change vs
  stable), average precision on the two dead classes; and the same on the 138
  agreed points of the random audit set (``clean_test``), the only unbiased
  checked test points. All paired against S0, per seed.

Usage::

    G=/home/geethen.singh/.pixi/envs/geo/bin/python
    NATURE4_DEF=crib $G src/label_policy_lab.py --arms S0 --seeds 0 --check-cache
    NATURE4_DEF=crib $G src/label_policy_lab.py --arms S0 S2 S3 --seeds 0 1 2
    NATURE4_DEF=crib $G src/label_policy_lab.py --report --seeds 0 1 2

OOF posteriors are cached per (arm, member, seed) under
``data/analysis_results/label_policy_lab/<tag>/``; a cached cell is never refit.
"""
from __future__ import annotations

import argparse
import os
import tempfile
import time
import warnings
from pathlib import Path

os.environ.setdefault("NATURE4_DEF", "crib")

import numpy as np
import pandas as pd

import infer_nature4 as N
import round1_refit as r1
from model_zoo import HierarchicalSoftmaxNN
from nature4_crib import LOGGED
from nature4_lab import LEVEL, load_arm, natother4, score, to_level
from nature_dir_lab import first_level
from project_paths import project_data_dir
from twotower_lab import S2_MASK, load_context

POOL = project_data_dir("label_pool")
RES = project_data_dir("analysis_results") / "label_policy_lab"
SIAMESE = [k for k, (_, sp) in N.MEMBERS.items() if sp["kind"] != "flat4"]
GRID = (0, 0.5, 1, 2, 3)
DEAD = ("Artificial -> Cropland", "Cropland -> Nature")
NN = "Nature -> Nature"


# ------------------------------------------------------------------- data
D = project_data_dir()
_TY = D / "external" / "tyukavina2025_drivers" / "pool"
_LP = D / "external" / "lucas_panel"
_HN = D / "external" / "hard_negatives"
#: External transition pools (``--extra``): name -> (AlphaEarth table, Sentinel-2
#: table, ``source`` prefix or None). Pools without a Sentinel-2 pair read the
#: detail gate as 0, which is how the served model reads every pixel anyway.
EXTRA_POOLS = {
    "lt": (D / "external" / "eu_landtake" / "pool" / "aef_eu_landtake.parquet",
           _LP / "s2_empty.parquet", "eulandtake_"),
    "wsfold": (D / "wsf" / "aef_wsf_old_s1.parquet",
               D / "wsf" / "s2_features_wsf_old_s1_full.parquet", None),
    "tyna": (_TY / "aef_batch1_plus_ty.parquet", _TY / "s2_features_batch1_plus_ty.parquet",
             "tyukavina_na_wsf"),
    "typast": (_TY / "aef_batch1_plus_ty.parquet", _TY / "s2_features_batch1_plus_ty.parquet",
               "tyukavina_pasture"),
    "lucas": (_LP / "aef_lucas_panel_crib2.parquet", _LP / "s2_empty.parquet", None),
    # user-judged false Nature loss on coverage patch cov_p0026 (build_hard_negatives.py):
    # hnw = west of the loss blob's median column (the east scores it), hna = all of it
    "hnw": (_HN / "aef_hardneg_cov_p0026_west.parquet", _LP / "s2_empty.parquet", None),
    "hna": (_HN / "aef_hardneg_cov_p0026_all.parquet", _LP / "s2_empty.parquet", None),
    # user, 2026-11-19: random pilot patches p0003 and p0004 are stable Nature
    # throughout -- every non-stable pixel of the H_a10_W1ac25 map (codes 0,1,3)
    "hpw": (_HN / "aef_hardneg_p0003p0004_west_c013.parquet", _LP / "s2_empty.parquet", None),
    "hpa": (_HN / "aef_hardneg_p0003p0004_all_c013.parquet", _LP / "s2_empty.parquet", None),
    # user, 2026-11-19: p0007 is stable Nature throughout; its bare river bed
    # reads as Other (no Nature) -- the river-bank error, 50 m thinning
    "h7w": (_HN / "aef_hardneg_p0007_west_c013.parquet", _LP / "s2_empty.parquet", None),
    "h7a": (_HN / "aef_hardneg_p0007_all_c013.parquet", _LP / "s2_empty.parquet", None),
    # p0008: its Other (dried-up river beds, nine-class mostly C->C) is stable
    # Nature; 150 m thinning (50 m gave 3,186 rows, 4x any other source)
    # the 66 p0007 pixels H_p47a05 still reads as Other, unthinned
    "h7r": (_HN / "aef_hardneg_p0007r2_all_c013.parquet", _LP / "s2_empty.parquet", None),
    # p0013: Other on the served (sharpened) H_p47ra05 map is stable Nature, unthinned
    "h13": (_HN / "aef_hardneg_p0013sharp_all_c3.parquet", _LP / "s2_empty.parquet", None),
    # p0053 (Patagonia, user 2026-11-20): Other on H_w10's sharpened map is stable Nature
    "h53": (_HN / "aef_hardneg_p0053sharp_all_c3.parquet", _LP / "s2_empty.parquet", None),
    "h8a": (_HN / "aef_hardneg_p0008_all_c3.parquet", _LP / "s2_empty.parquet", None),
}
# XP10: river beds from the channel-belt x water-transition agreement
# (build_river_bed_pool.py). rvt* = training reaches, rvh* = holdout reaches (in the
# frame so they can be scored, never in an arm table). Only pools whose file exists.
for _t in ("r40", "r40c", "r80nc", "r11c", "r12c"):
    for _sp, _k in (("train", "rvt"), ("holdout", "rvh")):
        _f = _HN / f"aef_hardneg_river_{_t}_{_sp}.parquet"
        if _f.exists():
            EXTRA_POOLS[f"{_k}_{_t}"] = (_f, _LP / "s2_empty.parquet", None)


def extra_inputs(tmp: Path) -> tuple[Path, Path, dict]:
    """Base + round one + every EXTRA_POOLS row, written to ``tmp``.

    Returns the two table paths and {PLOTID: pool}. PLOTIDs must not collide
    with the base or round-one tables, nor between pools."""
    aef_p, s2_p = r1.combined_inputs(tmp)
    aef, s2 = pd.read_parquet(aef_p), pd.read_parquet(s2_p)
    have = set(aef["PLOTID"])
    pool_of, adds, s2adds = {}, [], []
    for name, (a, s, src) in EXTRA_POOLS.items():
        df = pd.read_parquet(a)
        if src is not None:
            df = df[df["source"].astype(str).str.startswith(src)]
        missing = set(aef.columns) - set(df.columns) - {"geo"}
        assert not missing, f"{name} lacks {sorted(missing)[:5]}"
        df = df[[c for c in aef.columns if c in df.columns]]
        assert not set(df["PLOTID"]) & have, f"{name} reuses PLOTIDs"
        have |= set(df["PLOTID"])
        pool_of.update({p: name for p in df["PLOTID"]})
        adds.append(df)
        t = pd.read_parquet(s)
        s2adds.append(t[t["PLOTID"].isin(set(df["PLOTID"]))])
    aef = pd.concat([aef, *adds], ignore_index=True)
    s2 = pd.concat([s2, *s2adds], ignore_index=True).drop_duplicates("PLOTID")
    for c in s2.columns:
        if c != "PLOTID" and s2[c].dtype == object:
            s2[c] = s2[c].astype("float64")
    paths = tmp / "aef_extra.parquet", tmp / "s2_extra.parquet"
    aef.to_parquet(paths[0])
    s2.to_parquet(paths[1])
    return *paths, pool_of


class Frames:
    """Base + round-one feature rows, the base folds, and PLOTID -> position.

    ``extra=True`` also carries the EXTRA_POOLS rows (``self.pool_of``,
    ``self.extra_target`` their cribsheet labels). Rows enter training only
    through an arm table, so the extra rows change no arm that does not list them
    (checked: S0 is bit-identical either way)."""

    def __init__(self, extra: bool = False):
        self.base_ctx = load_context()
        self.base = self.base_ctx.view("full")
        r1.use_label_set("dina")                      # the 144 round-one points
        self.pool_of = {}
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
            if extra:
                aef_p, s2_p, self.pool_of = extra_inputs(Path(tmp))
            else:
                aef_p, s2_p = r1.combined_inputs(Path(tmp))
            self.ctx = load_context(input_path=aef_p, s2_path=s2_p)
        full = self.ctx.view("full")
        self.frame = full.frame.reset_index(drop=True)
        if extra:
            from nature4_crib import maybe_crib
            t = maybe_crib(full.frame, full.target).reset_index(drop=True)
            keep = self.frame["PLOTID"].isin(set(self.pool_of)).to_numpy()
            self.extra_target = pd.Series(t.to_numpy()[keep],
                                          index=self.frame["PLOTID"].to_numpy()[keep])
        pids = self.frame["PLOTID"].to_numpy()
        assert len(set(pids)) == len(pids), "PLOTIDs not unique in the combined frame"
        self.pos = {p: i for i, p in enumerate(pids)}
        self.base_pos = np.array([self.pos[p] for p in self.base.frame["PLOTID"]])
        self.folds = self.base.folds
        self.blocks = self.frame["block_id"].to_numpy()


#: Arms that are another arm's table at an offset seed. ``S0b`` is the noise
#: floor: S0's labels, seeds 100+, paired against S0 seed by seed.
ALIASES = {"S0b": ("S0", 100), "W1ac25b": ("W1ac25", 100)}  # seed-block replicates


#: Whitening arms (user, 2026-11-19): another arm's table with the AlphaEarth
#: 64-D space ZCA-whitened before the fit. The transform is fitted inside each
#: training fold on the 2018 and 2024 vectors pooled ("all"), or on only the
#: base training rows the cached M2 OOF already calls right with above-median
#: confidence ("conf"), and applied to both endpoints, the diff block and the
#: state pool. The "conf" selection reads an OOF made by models that saw this
#: fold's test rows -- it selects training rows only, so the leak is into which
#: rows shape the covariance, never into a label.
WHITEN = {"H_zall": ("H_a10_W1ac25", "all"), "H_zconf": ("H_a10_W1ac25", "conf")}
ZCA_EPS = 1e-3            # ridge on the eigenvalues, as a share of their mean


def zca(X: np.ndarray):
    """(mu, W) with (X - mu) @ W white; eigenvalue ridge ``ZCA_EPS`` x mean."""
    X = X[np.isfinite(X).all(1)]
    mu = X.mean(0)
    lam, U = np.linalg.eigh(np.cov(X - mu, rowvar=False))
    lam = np.clip(lam, 0, None) + ZCA_EPS * lam.mean()
    return mu, (U / np.sqrt(lam)) @ U.T


def whiten_frame(df: pd.DataFrame, mu, W, diff: bool = True) -> pd.DataFrame:
    """Copy of ``df`` with ``A{i}_2018``/``A{i}_2024`` whitened, diff rebuilt."""
    df = df.copy()
    c = {y: [f"A{i:02d}_{y}" for i in range(64)] for y in (2018, 2024)}
    for y, cols in c.items():
        if cols[0] in df:
            df[cols] = (df[cols].to_numpy("float64") - mu) @ W
    if diff and f"A00_diff" in df:
        df[[f"A{i:02d}_diff" for i in range(64)]] = (
            df[c[2024]].to_numpy("float64") - df[c[2018]].to_numpy("float64"))
    return df


#: ``<arm>_wbn`` (XP9 E2): the parent arm's table, trained with ``fit(base_stats=)``
#: so only the base plots set the standardisation and BatchNorm statistics.
WBN = "_wbn"
WST = "_wst"          # ablation: base-only standardisation, BatchNorm untouched
WMB = "_wmb"          # base-only standardisation + masked training-mode BatchNorm
BASE_BN = {"wbn": True, "wst": False, "wmb": "masked"}


def split_wbn(arm: str) -> tuple[str, str | None]:
    """(parent arm, "wbn" | "wst" | "wmb" | None)."""
    for sfx in (WBN, WST, WMB):
        if arm.endswith(sfx):
            return arm[:-len(sfx)], sfx[1:]
    return arm, None


def load_arm_table(tag: str, arm: str) -> pd.DataFrame:
    arm = split_wbn(arm)[0]
    arm = WHITEN.get(arm, (arm,))[0]
    arm = ALIASES.get(arm, (arm, 0))[0]
    return pd.read_parquet(POOL / f"arms_{tag}" / f"{arm}.parquet")


def fold_rows(F: Frames, table: pd.DataFrame, tr, te):
    """Positions (into the arm table) of the rows that train this fold."""
    train_plots = set(F.base.frame["PLOTID"].to_numpy()[tr])
    test_blocks = set(F.blocks[F.base_pos[te]])
    is_base = table["PLOTID"].isin(set(F.base.frame["PLOTID"])).to_numpy()
    in_tr = table["PLOTID"].isin(train_plots).to_numpy()
    blk = F.blocks[table["PLOTID"].map(F.pos).to_numpy()]
    ok_new = ~is_base & ~np.isin(blk, list(test_blocks))
    return np.flatnonzero((is_base & in_tr) | ok_new)


# ------------------------------------------------------------------ train
def member_oof(F: Frames, table: pd.DataFrame, name: str, seed: int,
               whiten: str | None = None, conf=None, wbn: str | None = None):
    """(n_base, n_classes) OOF posterior and its class list for one member.

    ``whiten`` = "all" | "conf" (``WHITEN``); ``conf`` is then a boolean over
    the base rows marking the confident ones."""
    _, spec = N.MEMBERS[name]
    cols, kw, flat, pool = N.member_recipe(F.ctx, spec)
    labels = table["label"].to_numpy()
    known = table["known"].to_numpy()
    if flat:
        labels = np.array([natother4(l) for l in labels], dtype=object)
        known = np.where(known >= 1, 2, 0)
    weight = table["weight"].to_numpy()
    trivial = bool(np.all(weight == 1.0) and np.all(known == 2))
    classes = sorted(set(labels))
    probs = np.zeros((len(F.base_pos), len(classes)))
    pos = table["PLOTID"].map(F.pos).to_numpy()
    for tr, te in F.folds:
        rows = fold_rows(F, table, tr, te)
        model = HierarchicalSoftmaxNN(cols, seed=seed, **kw)
        fit_kw = {} if trivial else dict(sample_weight=weight[rows], known=known[rows])
        if pool is not None:
            blocks = set(F.base.frame.iloc[tr]["block_id"].unique())
            fit_kw["state_frame"] = pool[pool["block_id"].isin(blocks)]
        if wbn:
            fit_kw["base_stats"] = np.isin(table["PLOTID"].to_numpy()[rows],
                                           F.base.frame["PLOTID"].to_numpy())
            fit_kw["base_bn"] = BASE_BN[wbn]
        xtr = F.frame.iloc[pos[rows]]
        x = F.frame.iloc[F.base_pos[te]].copy()
        if whiten:
            sel = np.ones(len(rows), bool)
            if whiten == "conf":
                bidx = pd.Series(np.arange(len(F.base_pos)), index=F.base.frame["PLOTID"])
                b = bidx.reindex(table["PLOTID"].to_numpy()[rows]).to_numpy()
                sel = np.isfinite(b) & conf[np.nan_to_num(b, nan=0).astype(int)]
            c18 = [f"A{i:02d}_2018" for i in range(64)]
            c24 = [f"A{i:02d}_2024" for i in range(64)]
            mu, Wz = zca(np.vstack([xtr[c18].to_numpy("float64")[sel],
                                    xtr[c24].to_numpy("float64")[sel]]))
            xtr, x = whiten_frame(xtr, mu, Wz), whiten_frame(x, mu, Wz)
            if "state_frame" in fit_kw:
                fit_kw["state_frame"] = whiten_frame(fit_kw["state_frame"], mu, Wz)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(xtr, labels[rows], **fit_kw)
            x[S2_MASK] = 0.0                          # the served read: gate off
            p, _ = model._probs(x)
        probs[np.ix_(te, [classes.index(c) for c in model.fine_classes_])] = p
    return probs, classes


def confident(F, tag, arm, seed) -> np.ndarray:
    """Base rows the cached M2 OOF of ``arm`` calls right, above the median
    confidence of those it calls right."""
    z = np.load(cache_path(tag, arm, "M2", seed), allow_pickle=True)
    probs, classes = z["probs"], list(z["classes"])
    t = load_arm_table(tag, arm).drop_duplicates("PLOTID").set_index("PLOTID")["label"]  # double reads: first
    lab = t.reindex(F.base.frame["PLOTID"].to_numpy()).to_numpy()
    truth = np.array([classes.index(natother4(l)) if isinstance(l, str) else -1
                      for l in lab])
    right = probs.argmax(1) == truth
    pm = probs.max(1)
    out = right & (pm >= np.median(pm[right]))
    print(f"  conf rows: {out.sum()} of {len(out)}", flush=True)
    return out


def cache_path(tag, arm, name, seed) -> Path:
    return RES / tag / arm / f"{name}_seed{seed}.npz"


def train(F, tag, arms, seeds, members):
    for arm in arms:
        table = load_arm_table(tag, arm)
        for seed in seeds:
            for name in members:
                out = cache_path(tag, arm, name, seed)
                if out.exists():
                    continue
                t0 = time.time()
                wz = WHITEN.get(arm, (None, None))[1]
                probs, classes = member_oof(F, table, name,
                                            seed + ALIASES.get(arm, (arm, 0))[1],
                                            whiten=wz, wbn=split_wbn(arm)[1],
                                            conf=confident(F, tag, WHITEN[arm][0], seed)
                                            if wz == "conf" else None)
                out.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out, probs=probs, classes=np.array(classes, dtype=object))
                print(f"{arm} {name} seed {seed}: {time.time() - t0:.0f}s", flush=True)


def check_cache(tag, seed, members):
    """S0 must reproduce nature4_lab's cached OOF for every member, bit for bit."""
    ok = True
    for name in members:
        mine = np.load(cache_path(tag, "S0", name, seed), allow_pickle=True)
        ref_p, ref_c = load_arm(N.MEMBERS[name][0], seed)
        same_c = list(mine["classes"]) == list(ref_c)
        d = np.abs(mine["probs"] - ref_p).max() if same_c else np.inf
        print(f"  {name} seed {seed}: classes match {same_c}, max |dp| = {d:.2e}")
        ok &= same_c and d == 0.0
    print("S0 reproduces the cached members exactly" if ok else
          "S0 does NOT reproduce the cached members -- do not trust the arms")
    return ok


# ------------------------------------------------------------------ score
def ensemble(P, W):
    q = (P * W[:, None, :]).sum(0)
    return q / np.clip(q.sum(1, keepdims=True), 1e-12, None)


def fit_weights(P, truth4, rows, passes=2, parity=False):
    """infer_nature4.classwise_weights, on the given rows only.

    ``parity`` (XP9 E3, opt-in): the stable and other columns must keep equal
    sums, so the refit cannot shift the stable-vs-other prior. A single-weight
    move there always breaks the equality, so those two columns move as a pair
    (one entry of each); loss and gain move one entry at a time as before."""
    lv = np.array(LEVEL)
    W = np.ones((P.shape[0], 4))
    f = lambda w: score(truth4[rows], lv[ensemble(P[:, rows], w).argmax(1)])["macro_f1"]  # noqa: E731
    best = f(W)
    for _ in range(passes):
        for m in range(P.shape[0]):
            for c in range(4):
                for g in GRID:
                    T = W.copy()
                    T[m, c] = g
                    if T[:, c].sum() == 0:
                        continue
                    if parity and c in (2, 3):
                        continue
                    v = f(T)
                    if v > best:
                        best, W = v, T
            if parity:
                for g in GRID:
                    for m2 in range(P.shape[0]):
                        for g2 in GRID:
                            T = W.copy()
                            T[m, 2], T[m2, 3] = g, g2
                            if T[:, 2].sum() == 0 or abs(T[:, 2].sum() - T[:, 3].sum()) > 1e-9:
                                continue
                            v = f(T)
                            if v > best:
                                best, W = v, T
    return W


def nine_scores(truth9, p9, names, prefix=""):
    from sklearn.metrics import average_precision_score
    pred = np.array(names, dtype=object)[p9.argmax(1)]
    out, f1s = {}, []
    for j, c in enumerate(names):
        tp = float(((pred == c) & (truth9 == c)).sum())
        npred, ntrue = float((pred == c).sum()), float((truth9 == c).sum())
        pr = tp / npred if npred else 0.0
        rc = tp / ntrue if ntrue else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        out[f"{prefix}f1_{c}"] = f1
        if ntrue:
            f1s.append(f1)
        if c in DEAD and ntrue:
            out[f"{prefix}ap_{c}"] = float(average_precision_score(truth9 == c, p9[:, j]))
            out[f"{prefix}prec_{c}"], out[f"{prefix}rec_{c}"] = pr, rc
    out[f"{prefix}macro9_f1"] = float(np.mean(f1s))
    out[f"{prefix}acc9"] = float((pred == truth9).mean())
    ch_t = np.array([a != b for a, b in (t.split(" -> ") for t in truth9)])
    ch_p = np.array([a != b for a, b in (t.split(" -> ") for t in pred)])
    tp = float((ch_t & ch_p).sum())
    pr, rc = tp / max(ch_p.sum(), 1), tp / max(ch_t.sum(), 1)
    out[f"{prefix}change9_f1"] = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return out


def nested_cost9(p9, names, truth9, test, folds, passes=2):
    """The O3 coarse3 cost gate (``twotower_lab.coarse3_cost_gate``) on the
    composed nine-class posterior: per outer fold, multipliers on the four
    commissioned transitions chosen to maximise nine-class macro-F1 on the other
    folds' scored rows, applied to the held-out fold. A decision rule only -- it
    cannot change any class's ranking, so it cannot move AP."""
    from twotower_lab import COST_GRID, FOCUS_TRANSITIONS
    targets = [j for j, c in enumerate(names) if c in FOCUS_TRANSITIONS]
    idx = np.arange(len(truth9))
    gated = p9.copy()
    for tr, te in folds:
        rows = idx[tr][test[tr]]
        f = lambda c: nine_scores(truth9[rows], p9[rows] * c, names)["macro9_f1"]  # noqa: E731
        costs = np.ones(len(names))
        best = f(costs)
        for _ in range(passes):
            for j in targets:
                for m in COST_GRID:
                    trial = costs.copy()
                    trial[j] = m
                    v = f(trial)
                    if v > best:
                        best, costs = v, trial
        gated[te] = p9[te] * costs
    return gated


def score_arm(F, pts, tag, arm, seed, parity=False):
    base_ids = F.base.frame["PLOTID"].to_numpy()
    p = pts.set_index("PLOTID").reindex(base_ids)
    test = p["test_label"].notna().to_numpy()
    lab = p["test_label"].fillna(NN).to_numpy()
    truth4 = np.array([first_level(t) if t != LOGGED else "loss" for t in lab], dtype=object)
    truth9 = np.array([NN if t == LOGGED else t for t in lab], dtype=object)
    clean = p["clean_test"].fillna(False).to_numpy().astype(bool)

    P, fine = [], {}
    for name in N.MEMBERS:
        z = np.load(cache_path(tag, arm, name, seed), allow_pickle=True)
        probs, classes = z["probs"], list(z["classes"])
        P.append(to_level(probs, classes))
        if name in SIAMESE:
            fine[name] = (np.asarray(probs, "float64"), classes)
    P = np.stack(P)
    q = np.zeros((len(base_ids), 4))
    idx = np.arange(len(base_ids))
    for tr, te in F.folds:
        W = fit_weights(P, truth4, idx[tr][test[tr]], parity=parity)
        q[te] = ensemble(P[:, te], W)
    p9, names = N.compose_nine(q, fine)
    lv = np.array(LEVEL)
    pred4 = lv[q.argmax(1)]
    out = dict(arm=arm, seed=seed, n_test=int(test.sum()), n_clean=int(clean.sum()))
    out.update(score(truth4[test], pred4[test]))
    out.update(nine_scores(truth9[test], p9[test], names))
    g9 = nested_cost9(p9, names, truth9, test, F.folds)
    cg = nine_scores(truth9[test], g9[test], names, prefix="cost_")
    out.update({k: v for k, v in cg.items() if not k.startswith("cost_ap_")})
    c4 =score(truth4[clean], pred4[clean])
    out.update({f"clean_{k}": v for k, v in c4.items() if k in ("acc", "macro_f1", "bal_acc")})
    c9 = nine_scores(truth9[clean], p9[clean], names, prefix="clean_")
    out.update({k: v for k, v in c9.items() if k in ("clean_acc9", "clean_macro9_f1")})
    return out


KEY = ("macro_f1", "macro9_f1", "f1_loss", "f1_gain", "f1_stable", "f1_other",
       "change9_f1", "ap_Artificial -> Cropland", "ap_Cropland -> Nature",
       "acc", "acc9", "clean_acc", "clean_acc9", "clean_macro_f1",
       "prec_Artificial -> Cropland", "rec_Artificial -> Cropland",
       "cost_macro9_f1", "cost_f1_Artificial -> Cropland",
       "cost_prec_Artificial -> Cropland", "cost_rec_Artificial -> Cropland",
       "cost_f1_Cropland -> Nature")


def report(F, tag, seeds):
    pts = pd.read_parquet(POOL / f"label_points_{tag}.parquet")
    arms = sorted(d.name for d in (RES / tag).iterdir() if d.is_dir())
    rows = []
    for arm in arms:
        for s in seeds:
            if all(cache_path(tag, arm, m, s).exists() for m in N.MEMBERS):
                rows.append(score_arm(F, pts, tag, arm, s))
    per = pd.DataFrame(rows)
    out = RES / tag / "per_seed.csv"
    per.to_csv(out, index=False)
    base = per[per["arm"] == "S0"].set_index("seed")
    lines = []
    for arm, g in per.groupby("arm"):
        g = g.set_index("seed")
        common = g.index.intersection(base.index)
        rec = {"arm": arm, "seeds": len(common)}
        for k in KEY:
            if k not in g:
                continue
            rec[k] = g[k].mean()
            if arm != "S0" and len(common):
                d = (g.loc[common, k] - base.loc[common, k])
                rec[f"d_{k}"] = d.mean()
                rec[f"up_{k}"] = f"{int((d > 0).sum())}/{len(d)}"
        lines.append(rec)
    summ = pd.DataFrame(lines)
    summ.to_csv(RES / tag / "summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 80,
                           "display.float_format", "{:.4f}".format):
        show = ["arm", "seeds"] + [c for k in ("macro_f1", "macro9_f1", "f1_gain",
                                               "f1_loss", "change9_f1", "clean_acc9")
                                   for c in (k, f"d_{k}", f"up_{k}") if c in summ]
        print(summ[show].to_string(index=False))
    print(f"\nwrote {out} and {RES / tag / 'summary.csv'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="20261118b")
    ap.add_argument("--arms", nargs="*", default=[])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--members", nargs="*", default=list(N.MEMBERS))
    ap.add_argument("--check-cache", action="store_true",
                    help="after training S0, compare it with nature4_lab's cached OOF")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--extra", action="store_true",
                    help="carry the external pools (EXTRA_POOLS); implied by X_* arms")
    args = ap.parse_args()
    F = Frames(extra=args.extra or any(a.startswith(("X_", "C", "G_", "H_")) for a in args.arms))
    if args.arms:
        train(F, args.tag, args.arms, args.seeds, args.members)
    if args.check_cache:
        for s in args.seeds:
            check_cache(args.tag, s, args.members)
    if args.report:
        report(F, args.tag, args.seeds)


if __name__ == "__main__":
    main()
