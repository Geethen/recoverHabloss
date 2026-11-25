"""XP12 -- a semi-supervised single-date STATE model, paired into transitions.

User brief (2026-11-25): train on all *agreed* samples one time step at a time,
collapse stable Nature into Nature at 2018 and 2024, pseudo-label uncertain
pixels, keep only conformal singletons, and for stable plots with annual
AlphaEarth use every intermediate year.  Ledger: docs/research/SEMI_SUPERVISED_STATE.md.

Pieces (the pure ones carry no torch/lab import and are unit-tested in
tests/test_semisup_state.py):

* ``expand_state_rows``   X->Y  ->  (2018, X), (2024, Y);  Logged 2024 is dropped.
* ``stable_year_rows``    X->X  ->  (2019..2023, X) from the annual table.
* ``draw_epoch``          the year sampler: one row per location per epoch.
* ``mondrian_lac`` / ``prediction_sets`` / ``singleton_select`` / ``apply_quota``
                           class-conditional LAC conformal and pseudo-row choice.
* ``SemiMLP``             statepre's 64-512-256-128 encoder + linear head with row
                           weights, the sampler and ``predict_proba``.
* ``run_state_arm``       one arm, one seed, five folds -> OOF 2018/2024 posteriors.
* ``score_pairs``         the same scoring tail as label_policy_lab.score_arm.

Fold isolation: every label, calibration row and pseudo-label pool row that
trains fold k comes from plots in fold k's training set (round-one plots and
unlabelled pixels only outside fold k's test 20-degree blocks).  The conformal
calibration split is drawn *inside* the training plots.

    G=/home/geethen.singh/.pixi/envs/geo/bin/python
    $G src/semisup_lab.py --arms S0 S1 --seeds 0 1 2
    $G src/semisup_lab.py --report --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("NATURE4_DEF", "crib")

import numpy as np
import pandas as pd

STATES = ("Artificial", "Cropland", "Nature")
ENDPOINTS = (2018, 2024)
INTERMEDIATE = (2019, 2020, 2021, 2022, 2023)
LOGGED = "Nature -> Logged"
NINE = [f"{a} -> {b}" for a in STATES for b in STATES]          # sorted, as compose_nine


# ------------------------------------------------------------------ rows
def expand_state_rows(ids, labels) -> pd.DataFrame:
    """Two single-date rows per labelled plot: (2018, from) and (2024, to).

    ``Nature -> Logged``: 2018 is Nature, the 2024 state is not a state (cleared
    forest is neither of the three) so only the 2018 row is kept.  NaN labels
    (disputed / unresolved plots) give no rows.  'Stable Nature' needs no
    collapse: the label set only has Nature / Cropland / Artificial."""
    rows = []
    for pid, lab in zip(ids, labels):
        if not isinstance(lab, str) or " -> " not in lab:
            continue
        a, b = lab.split(" -> ")
        if a in STATES:
            rows.append((pid, 2018, a))
        if lab != LOGGED and b in STATES:
            rows.append((pid, 2024, b))
    return pd.DataFrame(rows, columns=["PLOTID", "year", "state"])


def stable_year_rows(ids, labels, have_annual) -> pd.DataFrame:
    """(PLOTID, year, state) for 2019..2023 of every stable plot X->X that has
    an annual-embedding row.  Changed plots get none (the endpoints cannot say
    when they changed)."""
    have = set(have_annual)
    rows = []
    for pid, lab in zip(ids, labels):
        if not isinstance(lab, str) or pid not in have:
            continue
        a, _, b = lab.partition(" -> ")
        if a == b and a in STATES:
            rows += [(pid, y, a) for y in INTERMEDIATE]
    return pd.DataFrame(rows, columns=["PLOTID", "year", "state"])


def draw_epoch(by_loc: list, rng: np.random.Generator) -> np.ndarray:
    """The year sampler: one row index per location (uniform among its rows)."""
    return np.array([g[rng.integers(len(g))] for g in by_loc], dtype=int)


def group_indices(codes: np.ndarray) -> list:
    order = np.argsort(codes, kind="stable")
    cuts = np.flatnonzero(np.diff(codes[order])) + 1
    return np.split(order, cuts)


# ------------------------------------------------------------ conformal
def mondrian_lac(p_cal: np.ndarray, y_cal: np.ndarray, alpha: float) -> np.ndarray:
    """Per-class LAC threshold: the ceil((n_c+1)(1-alpha))-th smallest value of
    1 - p[y] among the calibration rows of class c (inf if n_c is too small, so
    the class is always in the set -- never a singleton by luck)."""
    k = p_cal.shape[1]
    q = np.full(k, np.inf)
    for c in range(k):
        s = np.sort(1.0 - p_cal[y_cal == c, c])
        n = len(s)
        r = math.ceil((n + 1) * (1 - alpha))
        if n and r <= n:
            q[c] = s[r - 1]
    return q


def prediction_sets(p: np.ndarray, qhat: np.ndarray) -> np.ndarray:
    """(n, k) boolean: class c is in the set iff 1 - p_c <= qhat_c."""
    return (1.0 - p) <= qhat[None, :] + 1e-12


def singleton_select(sets: np.ndarray, p: np.ndarray, qhat: np.ndarray | None = None):
    """(row index, class) of rows whose set has exactly one member, that member
    being the arg-max (an uncalibrated class, qhat = inf, is never a singleton by luck)."""
    one = sets.sum(1) == 1
    idx = np.flatnonzero(one)
    cls = sets[idx].argmax(1)
    ok = (cls == p[idx].argmax(1)) & np.isfinite(p[idx]).all(1)
    if qhat is not None:
        ok &= np.isfinite(qhat[cls])      # the lone survivor must be the arg-max
    return idx[ok], cls[ok]


def apply_quota(idx, cls, conf, labelled_counts, mult, rng, mode="top"):
    """Cap pseudo rows per class at ``mult`` x the labelled rows of that class.

    ``top``  random subset of the class's singletons;
    ``hard`` the singletons with the *lowest* top-class probability first (the
             boundary-side of the singleton region -- 'uncertain, but still
             singleton');
    A per-class cap is what stops the pool collapsing to Nature (NOISY_LABEL
    section T: confidence ranks rarity, not noise)."""
    keep = []
    for c in np.unique(cls):
        m = np.flatnonzero(cls == c)
        cap = int(mult * labelled_counts[int(c)])
        if len(m) > cap:
            if mode == "hard":
                m = m[np.argsort(conf[m], kind="stable")][:cap]
            else:
                m = rng.choice(m, cap, replace=False)
        keep.append(m)
    keep = np.sort(np.concatenate(keep)) if keep else np.array([], int)
    return idx[keep], cls[keep]


def control_rows(teacher_argmax: np.ndarray, per_class_counts: dict, rng):
    """Density control: random pool rows (no conformal filter) whose teacher
    argmax is class c, ``per_class_counts[c]`` of them -- same count per class as
    the singleton arm."""
    out_i, out_c = [], []
    for c, n in per_class_counts.items():
        m = np.flatnonzero(teacher_argmax == c)
        n = min(int(n), len(m))
        out_i.append(rng.choice(m, n, replace=False) if n else np.array([], int))
        out_c.append(np.full(n, c))
    return np.concatenate(out_i), np.concatenate(out_c)


def split_cal(ids, strata, frac: float, rng):
    """Boolean mask over ``ids`` (unique plots) -> the calibration third, drawn
    per stratum so each transition keeps calibration plots."""
    ids = np.asarray(ids)
    cal = np.zeros(len(ids), bool)
    strata = np.asarray(strata)
    for s in np.unique(strata):
        m = np.flatnonzero(strata == s)
        k = max(1, int(round(frac * len(m)))) if len(m) > 1 else 0
        cal[rng.choice(m, k, replace=False)] = True
    return cal


# ------------------------------------------------------------- trainer
class SemiMLP:
    """statepre's ``mlp`` (64 -> 512 -> 256 -> 128, BN, GELU, dropout .4, linear
    head, AdamW 2e-3 OneCycle, 30 epochs) with row weights, the per-location year
    sampler (``sampler="loc"``) or all rows every epoch (``"rows"``), and
    ``predict_proba``.  Classes are always STATES in the fixed order."""

    def __init__(self, seed, epochs=30, batch=2048, sampler="loc", dropout=0.4):
        self.seed, self.epochs, self.batch = seed, epochs, batch
        self.sampler, self.dropout = sampler, dropout

    def fit(self, X, y, loc, weight=None):
        import torch
        import torch.nn.functional as Fn
        from statepre.models import _MLP

        X = np.asarray(X, "float64")
        assert np.isfinite(X).all(), "non-finite training rows"
        w = np.ones(len(X)) if weight is None else np.asarray(weight, "float64")
        self.net = _MLP(self.seed, epochs=self.epochs, batch=self.batch, dropout=self.dropout)
        _, code = np.unique(np.asarray(loc), return_inverse=True)
        by_loc = group_indices(code)
        size = np.bincount(code)[code].astype("float64")
        # per-epoch expected weight of a row: w / (rows of its location) under the
        # sampler, w under "rows".  Standardisation and the class balance use it, so
        # a stable plot's seven years count once, like a changed plot's two.
        eff = w / size if self.sampler == "loc" else w
        self.mu_ = (X * eff[:, None]).sum(0) / eff.sum()
        var = (((X - self.mu_) ** 2) * eff[:, None]).sum(0) / eff.sum()
        self.sd_ = np.where(var > 1e-16, np.sqrt(var), 1.0)
        self.net._build(X.shape[1], len(STATES))
        dev = self.net.device
        Xt = torch.tensor((X - self.mu_) / self.sd_, dtype=torch.float32, device=dev)
        yt = torch.tensor(np.asarray(y, int), dtype=torch.long, device=dev)
        wt = torch.tensor(w, dtype=torch.float32, device=dev)
        # balanced over the states actually present, folded into the row weight
        cnt = np.bincount(np.asarray(y, int), weights=eff, minlength=len(STATES))
        cw = np.where(cnt > 0, cnt.sum() / (np.maximum((cnt > 0).sum(), 1) * np.maximum(cnt, 1e-12)), 0)
        wt = wt * torch.tensor(cw, dtype=torch.float32, device=dev)[yt]
        rng = np.random.default_rng(self.seed + 1_000_003)
        n_ep = len(by_loc) if self.sampler == "loc" else len(X)
        steps = max(1, n_ep // self.batch + (1 if n_ep % self.batch >= 2 else 0))   # batches of < 2 rows are skipped
        opt = torch.optim.AdamW(self.net.params, lr=self.net.lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.net.lr,
                                                    total_steps=self.epochs * steps)
        for m in self.net.modules_:
            m.train()
        for _ in range(self.epochs):
            pool = draw_epoch(by_loc, rng) if self.sampler == "loc" else np.arange(len(X))
            order = rng.permutation(pool)
            for s in range(0, len(order), self.batch):
                ch = order[s:s + self.batch]
                if len(ch) < 2:
                    continue
                ix = torch.tensor(ch, dtype=torch.long, device=dev)
                opt.zero_grad()
                z = self.net.enc(Xt[ix])
                loss = (Fn.cross_entropy(self.net.head(z), yt[ix], reduction="none")
                        * wt[ix]).sum() / wt[ix].sum()
                loss.backward()
                opt.step()
                sched.step()
        return self

    def predict_proba(self, X):
        import torch
        net = self.net
        for m in net.modules_:
            m.eval()
        out = []
        with torch.no_grad():
            Xt = torch.tensor((np.asarray(X, "float64") - self.mu_) / self.sd_,
                              dtype=torch.float32, device=net.device)
            for s in range(0, len(Xt), 16384):
                out.append(torch.softmax(net.head(net.enc(Xt[s:s + 16384])), 1).cpu().numpy())
        return np.concatenate(out)


def ensemble_proba(models, X):
    return np.mean([m.predict_proba(X) for m in models], axis=0)


# --------------------------------------------------------- data context
D_COV = "coverage"
AEF = {y: [f"A{i:02d}_{y}" for i in range(64)] for y in (2018, 2019, 2020, 2021, 2022, 2023, 2024)}


def block_of(lon, lat, size=20.0):
    x, y = np.floor(np.asarray(lon) / size) * size, np.floor(np.asarray(lat) / size) * size
    return np.array([f"x{a:+07.1f}_y{b:+06.1f}" for a, b in zip(x, y)])


class Ctx:
    """Frames (labels + AlphaEarth 2018/2024 + folds), the annual table, the
    unlabelled pool, and the fixed test labels."""

    def __init__(self, tag="20261118b", pool_set="s0", extra=False):
        import label_policy_lab as L
        from project_paths import project_data_dir
        self.L, self.tag = L, tag
        self.F = L.Frames(extra=extra)
        self.pts = pd.read_parquet(L.POOL / f"label_points_{tag}.parquet").set_index("PLOTID")
        d = project_data_dir()
        ann = pd.read_parquet(d / "embeddings" / "embeddings_habloss_recover_annual.parquet")
        mid = [c for y in INTERMEDIATE for c in AEF[y]]
        self.ann = ann.drop_duplicates("PLOTID").set_index("PLOTID")[mid].astype("float64").dropna()
        fr = self.F.frame
        self.ids = fr["PLOTID"].to_numpy()
        self.lab = self.pts["consensus"].reindex(self.ids).to_numpy()   # == test_label on base; round one: agreed/resolved
        self.status = self.pts["status"].reindex(self.ids).to_numpy()
        self.is_base = np.isin(self.ids, self.F.base.frame["PLOTID"].to_numpy())
        self.X = {y: fr[AEF[y]].to_numpy("float64") for y in ENDPOINTS}
        self.blocks = self.F.blocks
        g = pd.read_parquet(d / D_COV / f"aef_global_points_{pool_set}.parquet")
        cols = AEF[2018] + AEF[2024]
        g = g[np.isfinite(g[cols].to_numpy("float64")).all(1)].reset_index(drop=True)   # 7,877 of 50,000 are NaN
        self.pool = {y: g[AEF[y]].to_numpy("float64") for y in ENDPOINTS}
        self.pool_blocks = block_of(g["lon"], g["lat"])
        self.pool_ll = g[["lon", "lat"]].to_numpy()
        self.d = d

    # per-fold training plots (positions into F.frame) --------------------
    def fold_train_pos(self, tr, te):
        """Base plots of fold-k training + round-one plots outside fold-k's test
        blocks (the label_policy_lab rule); never a test plot."""
        F = self.F
        test_blocks = set(self.blocks[F.base_pos[te]])
        base_tr = set(F.base_pos[tr])
        pos = [p for p in range(len(self.ids))
               if (p in base_tr) or ((not self.is_base[p]) and self.blocks[p] not in test_blocks)]
        return np.array(pos, int), test_blocks


def build_rows(ctx: Ctx, pos, use_inter=True, strict=False):
    """Training rows (X, y, loc, year, kind) for plots at ``pos``.  ``strict``
    keeps only multi-reader agreement (status confirmed / corrected / agreed)."""
    ids, lab = ctx.ids[pos], ctx.lab[pos]
    if strict:
        ok = np.isin(ctx.status[pos], ["confirmed", "corrected", "agreed"])
        lab = np.where(ok, lab, None)
    ep = expand_state_rows(ids, lab)
    p_of = {p: i for i, p in zip(pos, ids)}
    X = np.vstack([ctx.X[y][[p_of[p] for p in ep.PLOTID[ep.year == y]]] for y in ENDPOINTS])
    order = np.concatenate([np.flatnonzero(ep.year == y) for y in ENDPOINTS])
    ep = ep.iloc[order].reset_index(drop=True)
    parts, kind = [X], ["endpoint"] * len(ep)
    meta = [ep]
    if use_inter:
        si = stable_year_rows(ids, lab, ctx.ann.index)
        if len(si):
            Xi = np.vstack([ctx.ann.loc[si.PLOTID[si.year == y], AEF[y]].to_numpy()
                            for y in INTERMEDIATE])
            si = si.iloc[np.concatenate([np.flatnonzero(si.year == y) for y in INTERMEDIATE])
                         ].reset_index(drop=True)
            parts.append(Xi)
            meta.append(si)
            kind += ["inter"] * len(si)
    m = pd.concat(meta, ignore_index=True)
    m["kind"] = kind
    return np.vstack(parts), m["state"].map({s: i for i, s in enumerate(STATES)}).to_numpy(), m


# --------------------------------------------------------------- arms
#: name -> options.  inter: stable-plot intermediate years; sampler; pseudo cfg.
ARMS = {
    "S0": dict(inter=False, sampler="loc"),
    "S0r": dict(inter=False, sampler="rows"),
    "S0strict": dict(inter=False, sampler="loc", strict=True),
    "S1": dict(inter=True, sampler="loc"),
    "S1rows": dict(inter=True, sampler="rows"),
}
for _a in (0.05, 0.1, 0.2):
    for _w in (0.1, 0.3):
        _n = f"S2_a{int(_a * 100):02d}_w{int(_w * 10):02d}"
        ARMS[_n] = dict(inter=True, sampler="loc", pseudo=dict(alpha=_a, w=_w, mode="top", mult=1.0))
        ARMS[_n.replace("S2", "C2")] = dict(inter=True, sampler="loc",
                                            pseudo=dict(alpha=_a, w=_w, mode="top", mult=1.0, control=True))
ARMS["S2h_a10_w03"] = dict(inter=True, sampler="loc",
                           pseudo=dict(alpha=0.1, w=0.3, mode="hard", mult=1.0))
ARMS["S2c_a10_w03"] = dict(inter=True, sampler="loc",
                           pseudo=dict(alpha=0.1, w=0.3, mode="consist", mult=1.0))
ARMS["S2q_a10_w03"] = dict(inter=True, sampler="loc",
                           pseudo=dict(alpha=0.1, w=0.3, mode="top", mult=3.0))   # 3x quota: Nature-heavy


def pseudo_pool(ctx: Ctx, pos, test_blocks, cfg, seed, stats=None):
    """Pseudo rows for one fold: teacher on 2/3 of the training plots, Mondrian
    LAC calibrated on the other third, singletons of the unlabelled pool outside
    the fold's test blocks.  Returns (X, y, loc, weight)."""
    rng = np.random.default_rng(seed + 77)
    ids, lab = ctx.ids[pos], ctx.lab[pos]
    ok = np.array([isinstance(l, str) for l in lab])
    p_ok, l_ok = pos[ok], lab[ok]
    cal_m = split_cal(p_ok, l_ok, 1 / 3, rng)
    Xtr, ytr, mtr = build_rows(ctx, p_ok[~cal_m])
    Xcal, ycal, mcal = build_rows(ctx, p_ok[cal_m], use_inter=False)
    teachers = [SemiMLP(seed + 31 * k).fit(Xtr, ytr, mtr["PLOTID"].to_numpy()) for k in range(3)]
    qhat = mondrian_lac(ensemble_proba(teachers, Xcal), ycal, cfg["alpha"])
    avail = ~np.isin(ctx.pool_blocks, list(test_blocks))
    # pool rows are (pixel, year); evaluate each date on its own
    Xp = np.vstack([ctx.pool[y][avail] for y in ENDPOINTS])
    pid = np.concatenate([np.flatnonzero(avail)] * 2)
    yr = np.repeat(ENDPOINTS, avail.sum())
    P = ensemble_proba(teachers, Xp)
    # quota base: endpoint rows of the fold's labelled plots (not the 7x intermediate rows)
    lab_counts = np.bincount(ytr[(mtr.kind == "endpoint").to_numpy()], minlength=3) \
        + np.bincount(ycal, minlength=3)
    sets = prediction_sets(P, qhat)
    if cfg["mode"] == "consist":                 # same singleton at 2018 and 2024: quota at the PAIR level
        n = avail.sum()
        i1, c1 = singleton_select(sets[:n], P[:n], qhat)
        i2, c2 = singleton_select(sets[n:], P[n:], qhat)
        both, a1, a2 = np.intersect1d(i1, i2, return_indices=True)
        same_cls = c1[a1] == c2[a2]
        both, pc = both[same_cls], c1[a1][same_cls]
        conf = np.minimum(P[both, pc], P[both + n, pc])
        n_single = 2 * len(both)
        kp, kc = apply_quota(np.arange(len(both)), pc, conf, {c: lab_counts[c] // 2 for c in range(3)},
                             cfg["mult"], rng, "top")
        kept_i = np.concatenate([both[kp], both[kp] + n])
        kept_c = np.concatenate([kc, kc])
        single_cls = np.bincount(pc, minlength=3) * 2
        idx, cls = kept_i, kept_c
    else:
        idx, cls = singleton_select(sets, P, qhat)
        conf = P[idx, cls]
        n_single = len(idx)
        single_cls = np.bincount(cls, minlength=3)
        kept_i, kept_c = apply_quota(idx, cls, conf, lab_counts, cfg["mult"], rng, cfg["mode"])
    if cfg.get("control"):
        counts = {c: int((kept_c == c).sum()) for c in range(3)}
        kept_i, kept_c = control_rows(P.argmax(1), counts, rng)
    if stats is not None:
        stats.append(dict(n_pool=int(len(P)), n_single=int(n_single),
                          single_by_class=single_cls.tolist(),
                          kept_by_class=np.bincount(kept_c, minlength=3).tolist(),
                          qhat=[float(q) for q in qhat],
                          mean_conf=float(P[kept_i, kept_c].mean()) if len(kept_i) else None))
    return Xp[kept_i], kept_c, np.array([f"pseudo{int(j)}_{int(y)}" for j, y in zip(pid[kept_i], yr[kept_i])]), \
        np.full(len(kept_i), cfg["w"])


def run_state_arm(ctx: Ctx, arm: str, seed: int, stats=None):
    """OOF 2018 and 2024 state posteriors for every base plot, (n_base, 3) each."""
    cfg = ARMS[arm]
    F = ctx.F
    nb = len(F.base_pos)
    P18, P24 = np.zeros((nb, 3)), np.zeros((nb, 3))
    for tr, te in F.folds:
        pos, tb = ctx.fold_train_pos(tr, te)
        X, y, meta = build_rows(ctx, pos, use_inter=cfg["inter"], strict=cfg.get("strict", False))
        loc = meta["PLOTID"].to_numpy()
        w = np.ones(len(X))
        if "pseudo" in cfg:
            Xp, yp, lp, wp = pseudo_pool(ctx, pos, tb, cfg["pseudo"], seed, stats)
            X, y, loc, w = np.vstack([X, Xp]), np.concatenate([y, yp]), \
                np.concatenate([loc, lp]), np.concatenate([w, wp])
        # a plot's 2018/2024 are different rows of one location only for the sampler
        ms = [SemiMLP(seed, sampler=cfg["sampler"]).fit(X, y, loc, w)]
        tp = F.base_pos[te]
        P18[te] = ensemble_proba(ms, ctx.X[2018][tp])
        P24[te] = ensemble_proba(ms, ctx.X[2024][tp])
    return P18, P24


# -------------------------------------------------------------- scoring
def pair_posteriors(P18, P24):
    """(n, 9) joint posterior over NINE (independent-errors product)."""
    return (P18[:, :, None] * P24[:, None, :]).reshape(len(P18), 9)


def four_from_nine(p9):
    from nature_dir_lab import first_level
    from nature4_lab import LEVEL
    g = np.array([first_level(c) for c in NINE])
    return np.stack([p9[:, g == l].sum(1) for l in LEVEL], 1)


def score_pairs(ctx: Ctx, P18, P24, seed, arm):
    """Same fixed test labels and metrics as label_policy_lab.score_arm; the
    4-class class-wise weights are refitted on the other folds (one member)."""
    L = ctx.L
    from nature4_crib import LOGGED as LG
    from nature4_lab import LEVEL, score
    from nature_dir_lab import first_level
    F = ctx.F
    base_ids = F.base.frame["PLOTID"].to_numpy()
    p = ctx.pts.reindex(base_ids)
    test = p["test_label"].notna().to_numpy()
    lab = p["test_label"].fillna("Nature -> Nature").to_numpy()
    truth4 = np.array([first_level(t) if t != LG else "loss" for t in lab], dtype=object)
    truth9 = np.array(["Nature -> Nature" if t == LG else t for t in lab], dtype=object)
    clean = p["clean_test"].fillna(False).to_numpy().astype(bool)
    p9 = pair_posteriors(P18, P24).astype("float32")
    P = four_from_nine(p9)[None]
    g9 = np.array([first_level(c) for c in NINE])
    q = np.zeros((len(base_ids), 4))
    idx = np.arange(len(base_ids))
    for tr, te in F.folds:
        W = L.fit_weights(P, truth4, idx[tr][test[tr]])
        q[te] = L.ensemble(P[:, te], W)
    lv = np.array(LEVEL)
    # as compose_nine does: the nine-class read is the within-group split under the
    # weighted four-class posterior q, not under the raw product
    for gi, l in enumerate(LEVEL):
        m = g9 == l
        p9[:, m] = p9[:, m] / np.clip(p9[:, m].sum(1, keepdims=True), 1e-12, None) * q[:, [gi]]
    out = dict(arm=arm, seed=seed, n_test=int(test.sum()), n_clean=int(clean.sum()))
    out.update(L.score(truth4[test], lv[q.argmax(1)][test]))
    out.update(L.nine_scores(truth9[test], p9[test], NINE))
    gp9 = L.nested_cost9(p9, NINE, truth9, test, F.folds)
    cg = L.nine_scores(truth9[test], gp9[test], NINE, prefix="cost_")
    out.update({k: v for k, v in cg.items() if not k.startswith("cost_ap_")})
    c4 = L.score(truth4[clean], lv[q.argmax(1)][clean])
    out.update({f"clean_{k}": v for k, v in c4.items() if k in ("acc", "macro_f1", "bal_acc")})
    c9 = L.nine_scores(truth9[clean], p9[clean], NINE, prefix="clean_")
    out.update({k: v for k, v in c9.items() if k in ("clean_acc9", "clean_macro9_f1")})
    # state-level accuracy per year on the scored plots
    st = {y: np.array([l.split(" -> ")[i] if isinstance(l, str) else "" for l in lab], dtype=object)
          for i, y in enumerate(ENDPOINTS)}
    for y, P_ in zip(ENDPOINTS, (P18, P24)):
        m = test & np.isin(st[y], STATES)
        if y == 2024:
            m &= p["test_label"].to_numpy() != LG
        pred = np.array(STATES, dtype=object)[P_.argmax(1)]
        out[f"state_acc_{y}"] = float((pred[m] == st[y][m]).mean())
        for s in STATES:
            mm = m & (st[y] == s)
            out[f"state_rec_{s}_{y}"] = float((pred[mm] == s).mean()) if mm.any() else float("nan")
    return out


# --------------------------------------------------------------- S3
#: S3 arms: pretrain pool of the nature4 members (M1, M3) = their own external
#: pool + these rows.  endo: the fold's training plots' endpoint rows (+ one year
#: of each stable plot's 2019-2023); pseudo: conformal singletons (mult is the
#: per-class cap vs labelled rows; the pool is unweighted, so dose = row count).
S3_ARMS = {
    "H_s3a_endo": dict(endo=True),
    "H_s3b_pseudo": dict(endo=False, pseudo=dict(alpha=0.1, w=1.0, mode="top", mult=0.3)),
    "H_s3c_endopseudo": dict(endo=True, pseudo=dict(alpha=0.1, w=1.0, mode="top", mult=0.3)),
    "H_s3d_endo_ctl": dict(endo=True, pseudo=dict(alpha=0.1, w=1.0, mode="top", mult=0.3, control=True)),
    "H_s3e_pseudo_ctl": dict(endo=False, pseudo=dict(alpha=0.1, w=1.0, mode="top", mult=0.3, control=True)),
}
S3_BASE_ARM = "H_a10_W1ac25_wmb"          # table, recipe and M2 are this arm's


def s3_extra_pool(ctx: Ctx, pos, tb, cfg, seed, stats=None) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 5)
    parts = []
    if cfg.get("endo"):
        X, y, meta = build_rows(ctx, pos, use_inter=True)
        keep = (meta.kind == "endpoint").to_numpy().copy()
        # one random intermediate year per stable plot (the sampler, frozen at build time)
        inter = np.flatnonzero(~keep)
        if len(inter):
            g = meta.iloc[inter].groupby("PLOTID").indices
            keep[inter[[rng.choice(v) for v in g.values()]]] = True
        parts.append((X[keep], y[keep]))
    if "pseudo" in cfg:
        Xp, yp, _, _ = pseudo_pool(ctx, pos, tb, cfg["pseudo"], seed, stats)
        parts.append((Xp, yp))
    X = np.vstack([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    df = pd.DataFrame(X, columns=AEF[2018])
    df["state"] = np.array([s.lower() for s in STATES])[y]
    df["block_id"] = "semisup"
    return df


def member_oof_s3(ctx: Ctx, table, name, seed, cfg, stats=None):
    import warnings

    import infer_nature4 as N
    from model_zoo import HierarchicalSoftmaxNN
    L, F = ctx.L, ctx.F
    _, spec = N.MEMBERS[name]
    cols, kw, flat, pool = N.member_recipe(F.ctx, spec)
    assert not flat
    labels = table["label"].to_numpy()
    known, weight = table["known"].to_numpy(), table["weight"].to_numpy()
    classes = sorted(set(labels))
    probs = np.zeros((len(F.base_pos), len(classes)))
    pos_t = table["PLOTID"].map(F.pos).to_numpy()
    for tr, te in F.folds:
        rows = L.fold_rows(F, table, tr, te)
        model = HierarchicalSoftmaxNN(cols, seed=seed, **kw)
        blocks = set(F.base.frame.iloc[tr]["block_id"].unique())
        fpos, tb = ctx.fold_train_pos(tr, te)
        extra = s3_extra_pool(ctx, fpos, tb, cfg, seed, stats)
        base_pool = pool[pool["block_id"].isin(blocks)]
        sf = pd.concat([base_pool[AEF[2018] + ["state", "block_id"]], extra], ignore_index=True)
        fit_kw = dict(sample_weight=weight[rows], known=known[rows], state_frame=sf,
                      base_stats=np.isin(table["PLOTID"].to_numpy()[rows],
                                         F.base.frame["PLOTID"].to_numpy()),
                      base_bn=L.BASE_BN["wmb"])
        xtr = F.frame.iloc[pos_t[rows]]
        x = F.frame.iloc[F.base_pos[te]].copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(xtr, labels[rows], **fit_kw)
            x[L.S2_MASK] = 0.0
            p, _ = model._probs(x)
        probs[np.ix_(te, [classes.index(c) for c in model.fine_classes_])] = p
    return probs, classes


def build_pool(ctx: Ctx, arm: str, seed: int) -> Path:
    """The deployment pool for an S3 arm: every labelled plot, every unlabelled
    pixel (no fold, hence no test blocks).  Feeds ``infer_nature4.py --extra-state-pool``."""
    pos = np.arange(len(ctx.ids))
    st = []
    df = s3_extra_pool(ctx, pos, set(), S3_ARMS[arm], seed, st)
    out = ctx.d / "external" / "state_pools" / f"semisup_{arm}_s{seed}.parquet"
    assert not out.exists(), f"{out} exists: write a new name"
    df.to_parquet(out)
    print(out, len(df), df.state.value_counts().to_dict(), json.dumps(st))
    return out


def run_s3(ctx: Ctx, tag, arm, seeds):
    import shutil

    import infer_nature4 as N
    L = ctx.L
    table = L.load_arm_table(tag, S3_BASE_ARM)
    for s in seeds:
        d = L.RES / tag / arm
        d.mkdir(parents=True, exist_ok=True)
        m2 = L.cache_path(tag, arm, "M2", s)
        if not m2.exists():          # M2 has no state pool: identical to the reference's
            shutil.copy(L.cache_path(tag, S3_BASE_ARM, "M2", s), m2)
        for name in ("M1", "M3"):
            out = L.cache_path(tag, arm, name, s)
            if out.exists():
                continue
            t0, st = time.time(), []
            probs, classes = member_oof_s3(ctx, table, name, s, S3_ARMS[arm], st)
            np.savez_compressed(out, probs=probs, classes=np.array(classes, dtype=object))
            (d / f"pseudo_stats_{name}_seed{s}.json").write_text(json.dumps(st))
            print(f"{arm} {name} seed {s}: {time.time() - t0:.0f}s", flush=True)


RES = Path(__file__).resolve().parents[1] / "data" / "analysis_results" / "semisup"


def cache(tag, arm, seed) -> Path:
    return RES / tag / arm / f"state_seed{seed}.npz"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="20261118b")
    ap.add_argument("--arms", nargs="*", default=[])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--counts", action="store_true")
    ap.add_argument("--landscapes", action="store_true")
    ap.add_argument("--build-pool", nargs=2, metavar=("ARM", "SEED"), default=None)
    ap.add_argument("--s3", nargs="*", default=[], help="S3 arms (nature4 members, own cache under label_policy_lab)")
    a = ap.parse_args()
    if a.build_pool:
        return build_pool(Ctx(a.tag, extra=True), a.build_pool[0], int(a.build_pool[1]))
    if a.s3:
        ctx = Ctx(a.tag, extra=True)
        for arm in a.s3:
            run_s3(ctx, a.tag, arm, a.seeds)
        return
    ctx = Ctx(a.tag)
    if a.counts:
        return counts(ctx)
    if a.landscapes:
        return landscapes(ctx)
    for arm in a.arms:
        for s in a.seeds:
            out = cache(a.tag, arm, s)
            if out.exists():
                continue
            t0 = time.time()
            st = []
            P18, P24 = run_state_arm(ctx, arm, s, st)
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, P18=P18, P24=P24, stats=np.array([json.dumps(st)], dtype=object))
            print(f"{arm} seed {s}: {time.time() - t0:.0f}s", flush=True)
    if a.report:
        report(ctx, a.tag, a.seeds)


def landscapes(ctx: Ctx, seed=0):
    """Singleton behaviour on the hard landscapes.  One teacher (3 seeds) on 2/3 of
    ALL labelled plots, Mondrian LAC on the other third, alpha in {.05,.1,.2}; the
    pools are the global sample s0 (the pseudo-label pool), the independent global
    sample s1, and the river-bed AEF points.  Report-only: nothing here trains a model."""
    rng = np.random.default_rng(seed)
    pos = np.arange(len(ctx.ids))
    ok = np.array([isinstance(l, str) for l in ctx.lab])
    p_ok, l_ok = pos[ok], ctx.lab[ok]
    cal_m = split_cal(p_ok, l_ok, 1 / 3, rng)
    Xtr, ytr, mtr = build_rows(ctx, p_ok[~cal_m])
    Xcal, ycal, _ = build_rows(ctx, p_ok[cal_m], use_inter=False)
    teachers = [SemiMLP(seed + 31 * k).fit(Xtr, ytr, mtr["PLOTID"].to_numpy()) for k in range(3)]
    Pc = ensemble_proba(teachers, Xcal)
    d = ctx.d
    sets_ = {"global_s0": d / D_COV / "aef_global_points_s0.parquet",
             "global_s1": d / D_COV / "aef_global_points_s1.parquet"}
    for r in ("r40c", "r11c", "r12c", "r80nc"):
        sets_[f"river_{r}"] = d / "external" / "river_beds" / f"aef_raw_{r}.parquet"
    out = {"cal_state_acc": float((Pc.argmax(1) == ycal).mean())}
    for name, f in sets_.items():
        g = pd.read_parquet(f)
        cols = AEF[2018] + AEF[2024]
        g = g[np.isfinite(g[cols].to_numpy("float64")).all(1)]
        P = {y: ensemble_proba(teachers, g[AEF[y]].to_numpy("float64")) for y in ENDPOINTS}
        rec = {"n": int(len(g)), "argmax_share_2024": np.bincount(P[2024].argmax(1), minlength=3).tolist()}
        for alpha in (0.05, 0.1, 0.2):
            q = mondrian_lac(Pc, ycal, alpha)
            sg = {}
            for y in ENDPOINTS:
                sets = prediction_sets(P[y], q)
                i, c = singleton_select(sets, P[y], q)
                sg[y] = (i, c)
            n = len(g)
            ci = np.full(n, -1)
            ci[sg[2018][0]] = sg[2018][1]
            cj = np.full(n, -1)
            cj[sg[2024][0]] = sg[2024][1]
            rec[f"a{int(alpha * 100):02d}"] = dict(
                singleton_rate_2018=len(sg[2018][0]) / n, singleton_rate_2024=len(sg[2024][0]) / n,
                singleton_by_class_2024=np.bincount(sg[2024][1], minlength=3).tolist(),
                set_size_mean_2024=float(prediction_sets(P[2024], q).sum(1).mean()),
                empty_rate_2024=float((prediction_sets(P[2024], q).sum(1) == 0).mean()),
                consistent_pair_rate=float(((ci == cj) & (ci >= 0)).mean()),
                consistent_by_class=np.bincount(ci[(ci == cj) & (ci >= 0)], minlength=3).tolist())
        out[name] = rec
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "landscapes.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def counts(ctx: Ctx):
    pos = np.arange(len(ctx.ids))
    X, y, m = build_rows(ctx, pos)
    out = dict(plots_in_frame=int(len(pos)), plots_labelled=int(sum(isinstance(l, str) for l in ctx.lab)),
               status=pd.Series(ctx.status).value_counts().to_dict(),
               state_rows_endpoint=int((m.kind == "endpoint").sum()),
               state_rows_inter=int((m.kind == "inter").sum()),
               by_state_endpoint=m[m.kind == "endpoint"].state.value_counts().to_dict(),
               by_state_inter=m[m.kind == "inter"].state.value_counts().to_dict(),
               strict_plots=int(np.isin(ctx.status, ["confirmed", "corrected", "agreed"]).sum()),
               stable_with_annual=int(m[m.kind == "inter"].PLOTID.nunique()),
               unlabelled_pool=int(len(ctx.pool_blocks)))
    print(json.dumps(out, indent=1, default=str))
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "counts.json").write_text(json.dumps(out, indent=1, default=str))


def report(ctx, tag, seeds):
    rows = []
    for d in sorted((RES / tag).iterdir()):
        for s in seeds:
            f = cache(tag, d.name, s)
            if f.exists():
                z = np.load(f, allow_pickle=True)
                rows.append(score_pairs(ctx, z["P18"], z["P24"], s, d.name))
    per = pd.DataFrame(rows)
    per.to_csv(RES / tag / "per_seed.csv", index=False)
    print(f"wrote {RES / tag / 'per_seed.csv'}")


if __name__ == "__main__":
    main()
