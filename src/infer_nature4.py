"""Map the four-class Nature-direction level over an AOI with the best ensemble.

The model is the best macro-F1 read in ``docs/research/NATURE_DIR_HANDOFF.md``
(rounds 6-7): a class-wise weighted ensemble of three networks, all trained to
the labelling campaign's cribsheet definition (``nature4_crib``: logging is
loss), all with the Natural/Other middle level or the flat four-class target,
all served AlphaEarth-only (Sentinel-2 detail gate off, no S2 read):

    M1  siamese, GLanCE state-pretrained, head (1024,512), deep supervision,
        FIIM cross-interaction, Dice on the nine classes
    M2  flat4: the deployed two-tower recipe on the four-class target
    M3  siamese, GLanCE + SwissCrop25 (grassland dropped) pretrained, head
        (1024,512), deep supervision, FIIM cross-interaction

Each member is fitted on every labelled plot for ``--seeds`` seeds and its
four-class posteriors averaged over seeds. The class-wise member weights are
fitted once, on the members' cached out-of-fold posteriors (same seeds), to
maximise four-class macro-F1 -- the nested estimate of this read is 0.606
(15 seeds); the in-sample fit is reported alongside.

This is a research map of a NEW readout. It does not replace the deployed
``s2off_centre_m3s3_bf`` map or its merged2/coarse3 reads.

Outputs in ``<output-dir>/nature4_<stamp>/``::

    <aoi>_nature4.tif          uint8 class map (codes and names in the .qml)
    <aoi>_nature4_probs.tif    4-band uint8, posterior x 250 (loss, gain, stable, other)
    <aoi>_nature4.json         members, seeds, weights, class areas, scores

    NATURE4_DEF=crib python src/infer_nature4.py --aois oslo --seeds 5

``--nine`` also writes ``<aoi>_nature4_nine.tif`` (+ ``_nine_probs.tif``): the
nine coarse3 transitions, composed by the chain rule. The class-wise ensemble
fixes P(loss/gain/stable/other); the siamese members M1 and M3 (nine-class
hierarchies; M2 is flat four-class) supply, averaged, the split inside each
group. Summed back to groups the nine-class posterior is the four-class one to
float precision. ``Nature -> Logged`` (a loss class with no coarse3 equivalent)
is read as ``Nature -> Nature`` in this map, as coarse3 labels it.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import uuid
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.crs import CRS as RioCRS

os.environ.setdefault("NATURE4_DEF", "crib")

from aef_loader import AEFIndex, DataSource, VirtualTiffReader, aoi_geobox  # noqa: E402
from infer_cities import CITY_AOIS, CLASS_COLORS, load_year_embeddings  # noqa: E402
from infer_s2 import YEARS, stack_aef_bands  # noqa: E402
from infer_twotower import NODATA, write_class_raster  # noqa: E402
from model_zoo import HierarchicalSoftmaxNN  # noqa: E402
from nature4_crib import LOGGED, crib_target  # noqa: E402
from nature4_lab import LEVEL, STATE_POOLS, load_arm, natother4, score, to_level  # noqa: E402
from nature_dir_lab import first_level  # noqa: E402
from project_paths import project_data_dir  # noqa: E402
from twotower_lab import (S2_MASK, SIAM_AUX, load_context, s2off_deployed_kwargs,  # noqa: E402
                          siam_s2off_kwargs)

#: name -> (cached OOF arm, recipe spec)
MEMBERS = {
    "M1": ("crib_statepre_glance__siam_hidden=(1024,512)__deep_sup_weight=0.3"
           "__siam_fiim=cross__dice_weight=0.3__dice_level=fine",
           dict(kind="statepre", pool="glance",
                extra=dict(siam_hidden=(1024, 512), deep_sup_weight=0.3, siam_fiim="cross",
                           dice_weight=0.3, dice_level="fine"))),
    "M2": ("crib_flat4", dict(kind="flat4")),
    "M3": ("crib_statepre_glanceswisscore__siam_hidden=(1024,512)__deep_sup_weight=0.3"
           "__siam_fiim=cross",
           dict(kind="statepre", pool="glanceswisscore",
                extra=dict(siam_hidden=(1024, 512), deep_sup_weight=0.3, siam_fiim="cross"))),
}
#: AOIs mapped by this script that are not in ``infer_cities.CITY_AOIS``; the
#: bbox is the one recorded in ``nature4_20261012_120317/xian_slide4_nature4.json``.
EXTRA_AOIS = {"xian_slide4": [108.6628, 34.2475, 108.7172, 34.2925],
              # s1 coverage patches the training set does not reach (EXTERNAL_POOLS.md XP5)
              "cov_p0002": [-67.7842, -16.2547, -67.6972, -16.1692],   # Altiplano
              "cov_p0034": [57.6802, 35.3988, 57.7757, 35.4842],       # Turkmenistan
              "cov_p0070": [-104.7075, 38.2828, -104.6101, 38.3681],   # Colorado
              "cov_p0026": [-111.1704, 33.9560, -111.0762, 34.0411]}   # Arizona
NAMES = {"loss": "Nature loss", "gain": "Nature gain", "stable": "Stable Nature",
         "other": "Other (no Nature)"}
COLORS = {"Nature loss": (215, 48, 39), "Nature gain": (26, 152, 80),
          "Stable Nature": (166, 217, 106), "Other (no Nature)": (200, 200, 200)}


#: XP12 (opt-in, ``--extra-state-pool``): a parquet of extra single-date state rows
#: (A00_2018..A63_2018 + state) appended to the statepre members' pretrain pool.
EXTRA_STATE_POOL: Path | None = None


def member_recipe(ctx, spec):
    """(columns, kwargs, flat?, state pool or None) for one member."""
    if spec["kind"] == "flat4":
        detail, kw = s2off_deployed_kwargs(ctx)
        return ctx.aef_cols + detail, kw, True, None
    over = dict(siam_cos_weight=SIAM_AUX, siam_cos_margin=0.3, siam_state_weight=0.0,
                siam_state_source="external", siam_state_pretrain=30,
                siam_state_class_weight="balanced", middle="natother")
    cols, kw = siam_s2off_kwargs(ctx, **over)
    kw.update(spec["extra"])
    pool = pd.read_parquet(project_data_dir() / STATE_POOLS[spec["pool"]])
    pool = pool.astype({c: "float64" for c in pool.columns if c.startswith("A")})
    if EXTRA_STATE_POOL is not None:
        ex = pd.read_parquet(EXTRA_STATE_POOL)
        need = [c for c in pool.columns if c.startswith("A") or c == "state"]
        miss = [c for c in need if c not in ex.columns]
        assert not miss, f"--extra-state-pool lacks {len(miss)} columns, e.g. {miss[:3]}"
        keep = [c for c in pool.columns if c in ex.columns]
        pool = pd.concat([pool, ex[keep].astype({c: "float64" for c in keep if c.startswith("A")})],
                         ignore_index=True)
    return cols, kw, False, pool


def fit_members(ctx, seeds):
    view = ctx.view("full")
    target = crib_target(view.frame, view.target)
    fitted = {}
    for name, (_, spec) in MEMBERS.items():
        cols, kw, flat, pool = member_recipe(ctx, spec)
        tgt = target.map(natother4) if flat else target
        models = []
        for s in seeds:
            t0 = time.time()
            m = HierarchicalSoftmaxNN(cols, seed=s, **kw)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if pool is not None:
                    m.fit(view.frame, tgt.to_numpy(), state_frame=pool)
                else:
                    m.fit(view.frame, tgt.to_numpy())
            models.append(m)
            print(f"  {name} seed {s} fitted ({time.time() - t0:.0f}s)", flush=True)
        fitted[name] = (cols, models)
    return fitted


def fit_members_policy(tag, arm, seeds):
    """``fit_members`` on a label-policy arm (``src/build_label_policies.py``).

    Base + round-one rows, the arm's labels, row weights and known levels, the
    whole state pool -- ``label_policy_lab.member_oof`` without the folds."""
    import label_policy_lab as L
    table = L.load_arm_table(tag, arm)
    wbn = L.split_wbn(arm)[1]                 # XP9 E2: base-only standardisation / BN
    # an external-pool arm (build_external_arms.py) carries rows the base frame
    # lacks; the extra frame leaves the base rows bit-identical
    F = L.Frames()
    if not table["PLOTID"].isin(list(F.pos)).all():
        F = L.Frames(extra=True)
    pos = table["PLOTID"].map(F.pos).to_numpy()
    assert not pd.isna(pos).any(), "arm rows missing from the frame"
    x = F.frame.iloc[pos]
    fitted = {}
    for name, (_, spec) in MEMBERS.items():
        cols, kw, flat, pool = member_recipe(F.ctx, spec)
        labels = table["label"].to_numpy()
        known = table["known"].to_numpy()
        if flat:
            labels = np.array([natother4(lab) for lab in labels], dtype=object)
            known = np.where(known >= 1, 2, 0)
        weight = table["weight"].to_numpy()
        trivial = bool(np.all(weight == 1.0) and np.all(known == 2))
        fit_kw = {} if trivial else dict(sample_weight=weight, known=known)
        if pool is not None:
            fit_kw["state_frame"] = pool
        if wbn:
            fit_kw.update(sample_weight=weight, known=known,
                          base_stats=table["PLOTID"].isin(set(F.base.frame["PLOTID"])).to_numpy(),
                          base_bn=L.BASE_BN[wbn])
        models = []
        for s in seeds:
            t0 = time.time()
            m = HierarchicalSoftmaxNN(cols, seed=s, **kw)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(x, labels, **fit_kw)
            models.append(m)
            print(f"  {name} seed {s} fitted ({time.time() - t0:.0f}s)", flush=True)
        fitted[name] = (cols, models)
    return fitted


def classwise_weights_policy(tag, arm, seeds, parity=False):
    """The class-wise weights for a policy arm: ``label_policy_lab``'s cached OOF
    for that arm (seed-averaged), fitted on every scored plot against the fixed
    test labels. Returns (W, equal-weight score, weighted score)."""
    import label_policy_lab as L
    F = L.Frames()
    pts = pd.read_parquet(L.POOL / f"label_points_{tag}.parquet")
    p = pts.set_index("PLOTID").reindex(F.base.frame["PLOTID"].to_numpy())
    test = p["test_label"].notna().to_numpy()
    lab = p["test_label"].fillna(L.NN).to_numpy()
    truth = np.array([first_level(t) if t != LOGGED else "loss" for t in lab], dtype=object)
    P = []
    for name in MEMBERS:
        acc = []
        for s in seeds:
            z = np.load(L.cache_path(tag, arm, name, s), allow_pickle=True)
            acc.append(to_level(z["probs"], list(z["classes"])))
        P.append(np.mean(acc, axis=0))
    P = np.stack(P)
    rows = np.flatnonzero(test)
    W = L.fit_weights(P, truth, rows, parity=parity)
    lv = np.array(LEVEL)
    f = lambda w: score(truth[rows], lv[L.ensemble(P[:, rows], w).argmax(1)])  # noqa: E731
    return W, f(np.ones_like(W)), f(W)


def classwise_weights(seeds, grid=(0, 0.5, 1, 2, 3), passes=2):
    """One (member x class) weight set on the cached OOF posteriors, seed-averaged."""
    view = load_context().view("full")
    truth = np.array([first_level(t) for t in crib_target(view.frame, view.target)])
    P = np.stack([np.mean([to_level(*load_arm(arm, s)) for s in seeds], axis=0)
                  for arm, _ in MEMBERS.values()])
    lv = np.array(LEVEL)
    W = np.ones((P.shape[0], 4))
    f = lambda w: score(truth, lv[(P * w[:, None, :]).sum(0).argmax(1)])  # noqa: E731
    best = f(W)["macro_f1"]
    eq = f(W)
    for _ in range(passes):
        for m in range(P.shape[0]):
            for c in range(4):
                for g in grid:
                    T = W.copy()
                    T[m, c] = g
                    if T[:, c].sum() == 0:
                        continue
                    v = f(T)["macro_f1"]
                    if v > best:
                        best, W = v, T
    return W, eq, f(W)


def _fast_ok(m, cols, n_check, aef_bands, at, sel):
    """Is ``probs_aef_only_matrix`` exact for this fitted member? Checked on
    real pixels against the frame path, never assumed: the siamese members
    standardise inside their own ``_prepare``."""
    try:
        m._assert_aef_only_ok()
    except (ValueError, AttributeError):
        return False
    s = sel[:n_check]
    data = {c: (aef_bands[at[c], s] if c in at else np.zeros(len(s), "float32"))
            for c in cols}
    fr = pd.DataFrame(data)
    fr[S2_MASK] = 0.0
    fr["aef_present"] = 1.0
    ref, _ = m._probs(fr)
    got, _ = m.probs_aef_only_matrix(
        np.stack([aef_bands[at[c], s] for c in m.aef_columns], 1))
    return float(np.abs(ref - got).max()) < 1e-5


def predict_members(fitted, aef_bands, aef_cols, valid, batch, fine_for=(), after_model=None, autocast=None):
    """(n_members, n_pixels, 4) seed-averaged four-class posteriors, gate off.

    With ``fine_for`` (member names) also returns ``{name: (probs, classes)}``,
    the seed-averaged posterior over that member's own fine classes.

    Each fitted model is read through ``probs_aef_only_matrix`` (no pandas; the
    AlphaEarth block crosses to the GPU once per batch for all members) when a
    check on the first 4,096 valid pixels shows it equal to the frame path to
    1e-5; otherwise through the frame path, as before."""
    import torch
    n = aef_bands.shape[1]
    out = np.zeros((len(fitted), n, 4), "float32")
    fine = {}
    idx = np.flatnonzero(valid)
    at = {c: i for i, c in enumerate(aef_cols)}
    if not len(idx):
        return (out, fine) if fine_for else out
    fast = {}
    for name, (cols, models) in fitted.items():
        fast[name] = [_fast_ok(m, cols, 4096, aef_bands, at, idx) for m in models]
    print(f"  fast path: { {k: f'{sum(v)}/{len(v)}' for k, v in fast.items()} }", flush=True)
    dev = next(iter(fitted.values()))[1][0].device
    t0 = time.time()
    for lo in range(0, len(idx), batch):
        sel = idx[lo:lo + batch]
        block = torch.as_tensor(np.ascontiguousarray(aef_bands[:, sel].T), device=dev)
        for k, (name, (cols, models)) in enumerate(fitted.items()):
            acc = np.zeros((len(sel), 4), "float32")
            fr = None
            for m, ok in zip(models, fast[name]):
                if ok:
                    gather = torch.as_tensor([at[c] for c in m.aef_columns], device=dev)
                    if autocast is not None:        # errapp fp16 trial: members only, opt-in
                        with torch.autocast("cuda", dtype=autocast):
                            p, _ = m.probs_aef_only_matrix(block[:, gather])
                        p = p.astype("float32")
                    else:
                        p, _ = m.probs_aef_only_matrix(block[:, gather])
                else:
                    if fr is None:
                        fr = pd.DataFrame({c: (aef_bands[at[c], sel] if c in at
                                               else np.zeros(len(sel), "float32"))
                                           for c in cols})
                        fr[S2_MASK] = 0.0               # the deployed gate-off read
                        fr["aef_present"] = 1.0
                    p, _ = m._probs(fr)
                if after_model is not None:         # errapp: free the member's cached activations
                    after_model(m)
                acc += to_level(p, list(m.fine_classes_)).astype("float32")
                if name in fine_for:
                    if name not in fine:
                        fine[name] = (np.zeros((n, p.shape[1]), "float32"),
                                      list(m.fine_classes_))
                    fine[name][0][sel] += p.astype("float32") / len(models)
            out[k, sel] = acc / len(models)
    print(f"  members: {len(idx):,} pixels in {time.time() - t0:.0f}s", flush=True)
    return (out, fine) if fine_for else out


def sharpen_stable(c9, p9, u9, valid, shape, alpha, codes=None):
    """Stable-only unsharp decode (EXTERNAL_POOLS.md XP8; user's Oslo read,
    2026-11-19: alpha 1.0 is better).

    Only pixels the nine-class map calls ``Artificial -> Artificial`` or
    ``Nature -> Nature`` may swap between those two; every change pixel is left
    exactly as decoded. The decision is the A->A minus N->N margin plus
    ``alpha`` x its excess over the 5x5 local mean, so a road at P 0.35 inside
    forest at 0.05 is a local ridge and wins. With ``codes`` (the four-class
    map) also returns that map moved consistently (Other <-> Stable Nature)."""
    from scipy import ndimage as ndi
    ia, inn = u9.index("Artificial -> Artificial"), u9.index("Nature -> Nature")
    d = np.where(valid, p9[:, ia] - p9[:, inn], 0.0).reshape(shape)
    s = (d + alpha * (d - ndi.uniform_filter(d, 5))).reshape(-1)
    st = valid & np.isin(c9, [ia, inn])
    out = c9.copy()
    out[st] = np.where(s[st] > 0, ia, inn)
    if codes is None:
        return out
    c4 = codes.copy()
    other, stable = LEVEL.index("other"), LEVEL.index("stable")
    m4 = st & np.isin(codes, [other, stable])
    c4[m4] = np.where(out[m4] == ia, other, stable)
    return out, c4


def compose_nine(q, fine):
    """(n, 9) chain-rule posterior and the nine class names, sorted."""
    classes = next(iter(fine.values()))[1]
    within = np.mean([f[0] for f in fine.values()], axis=0)
    grp = np.array([first_level(c) for c in classes])
    p = np.zeros_like(within)
    for gi, g in enumerate(LEVEL):
        m = grp == g
        p[:, m] = within[:, m] / np.clip(within[:, m].sum(1, keepdims=True), 1e-12, None) \
            * q[:, [gi]]
    names = ["Nature -> Nature" if c == LOGGED else c for c in classes]
    u = sorted(set(names))
    p9 = np.zeros((len(p), len(u)), "float32")
    for j, c in enumerate(names):
        p9[:, u.index(c)] += p[:, j]
    return p9, u


def load_memory(paths):
    """(m, 128) unit-norm [2018 | 2024] AlphaEarth vectors of the hard-negative
    pools in ``paths`` (``data/external/hard_negatives/aef_hardneg_*.parquet``)."""
    rows = []
    for p in paths:
        d = pd.read_parquet(p)
        a = [d[[f"A{i:02d}_{y}" for i in range(64)]].to_numpy("float64") for y in YEARS]
        rows.append(np.hstack([x / np.linalg.norm(x, axis=1, keepdims=True) for x in a])
                    / np.sqrt(2.0))
    return np.vstack(rows).astype("float32")


def memory_gate(aef_bands, aef_cols, valid, mem, tau, width, chunk=16_384):
    """Local cosine-gated hard-negative memory (XP9 E4, opt-in).

    ``s`` = max cosine of each pixel's unit-norm [2018 | 2024]/sqrt(2) vector to
    any memory vector; ``g = clip((s - tau) / width, 0, 1)``. Returns (g, s)."""
    import torch
    at = {c: i for i, c in enumerate(aef_cols)}
    ix = [at[f"A{i:02d}_{y}"] for y in YEARS for i in range(64)]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    M = torch.as_tensor(mem, device=dev)
    s = np.zeros(aef_bands.shape[1], "float32")
    idx = np.flatnonzero(valid)
    bands = aef_bands[ix]  # once: re-slicing the full raster per chunk cost ~60 s on Oslo
    for lo in range(0, len(idx), chunk):
        sel = idx[lo:lo + chunk]
        x = torch.as_tensor(np.ascontiguousarray(bands[:, sel].T), device=dev)
        x = torch.cat([x[:, :64] / x[:, :64].norm(dim=1, keepdim=True),
                       x[:, 64:] / x[:, 64:].norm(dim=1, keepdim=True)], 1) / 2 ** 0.5
        s[sel] = (x @ M.T).max(1).values.cpu().numpy()
    if dev == "cuda":
        torch.cuda.empty_cache()
    return np.clip((s - tau) / width, 0.0, 1.0).astype("float32"), s


ONLY_FROM = {"AA": "Artificial -> Artificial", "NN": "Nature -> Nature", "CC": "Cropland -> Cropland"}


def restrict_gate(g, q, fine, only_from, valid=None):
    """XP11 T4 (opt-in): the memory gate may act only on pixels whose UNGATED nine-class
    arg-max is ``only_from`` ("AA" = Artificial -> Artificial). Everything else gets g = 0, so
    a memory built from river beds that the base reads as built-up cannot touch Cropland.
    Returns the restricted gate."""
    p9, u9 = compose_nine(q, fine)
    ok = p9.argmax(1) == u9.index(ONLY_FROM[only_from])
    # agy review 1: the four-class read must agree (a nine-class A->A can sit under a four-class
    # loss/gain arg-max), so the gate can never touch a pixel the four-class map calls change;
    # and invalid pixels (all-zero posterior, arg-max 0 = A->A) never count
    ok &= q.argmax(1) == LEVEL.index("other") if only_from in ("AA", "CC") else q.argmax(1) == LEVEL.index("stable")
    if valid is not None:
        ok &= valid
    return (g * ok).astype(g.dtype)


def river_gate(q, aef_bands, aef_cols, valid, probe):
    """XP10 R4 (opt-in): a logistic probe (``river_probe.py``) on the unit-norm
    [2018 | 2024] AlphaEarth vectors. Where it fires **and the ensemble's arg-max is
    ``other``** the four-class posterior is set to Stable Nature (so the nine-class
    map moves to N->N through the chain rule). Returns (q, fired mask)."""
    at = {c: i for i, c in enumerate(aef_cols)}
    ix = [at[f"A{i:02d}_{y}"] for y in YEARS for i in range(64)]
    cand = valid & (q.argmax(1) == LEVEL.index("other"))
    fired = np.zeros(len(q), bool)
    idx = np.flatnonzero(cand)
    if len(idx):
        x = aef_bands[ix][:, idx].T.astype("float64")
        x = np.hstack([x[:, :64] / np.linalg.norm(x[:, :64], axis=1, keepdims=True),
                       x[:, 64:] / np.linalg.norm(x[:, 64:], axis=1, keepdims=True)])
        sc = ((x - probe["mu"]) / probe["sd"]) @ probe["w"] + float(probe["b"])
        fired[idx] = sc > float(probe["thr"])
    q = q.copy()
    q[fired] = 0.0
    q[fired, LEVEL.index("stable")] = 1.0
    return q, fired


# --- errapp M0: persisted ensemble (additive; the CLI is unchanged unless the flags are used) ---
def _move_obj(v, device):
    import torch
    if isinstance(v, torch.Tensor):
        return v.to(device)
    if isinstance(v, dict):
        return {k: _move_obj(x, device) for k, x in v.items()}
    if isinstance(v, list):
        return [_move_obj(x, device) for x in v]
    if isinstance(v, tuple) and not hasattr(v, "_fields"):
        return tuple(_move_obj(x, device) for x in v)
    return v


def _models_to(fitted, device):
    """Move every fitted member (modules, tensor attributes, and tensors held in
    dicts/lists such as ``_policy``) to ``device``."""
    import torch
    for _, (_, models) in fitted.items():
        for m in models:
            m.device = device
            for mod in getattr(m, "_modules_", ()):
                mod.to(device)
            for attr, v in list(vars(m).items()):
                if isinstance(v, (torch.Tensor, dict, list, tuple)):
                    setattr(m, attr, _move_obj(v, device))


def _drop_forward_caches(fitted):
    """Trunks keep their last batch's activations (``last_ra`` ...), which are
    ~7 MB each and pickle with the model (a 2 GB ensemble instead of ~100 MB).
    They are written by every forward before they are read."""
    import torch
    for _, (_, models) in fitted.items():
        for m in models:
            for attr in ("_X_state", "_y_state", "_policy"):    # training only (fit's state pool / row weights)
                if hasattr(m, attr):
                    setattr(m, attr, None)
            for mod in getattr(m, "_modules_", ()):
                for sub in mod.modules():
                    for k, v in list(vars(sub).items()):
                        if k.startswith("last_") and isinstance(v, (torch.Tensor, list, tuple)):
                            setattr(sub, k, None)


def save_ensemble(dest, fitted, W, eq, fit, aef_cols, arm, seeds):
    """Persist a fitted ensemble: members (pickle, CPU tensors), class-wise weights,
    AlphaEarth column order, plus ``manifest.json`` carrying a sha256 of the payload."""
    import hashlib
    import cloudpickle as pickle
    import torch
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    dev = next(iter(fitted.values()))[1][0].device
    _drop_forward_caches(fitted)
    _models_to(fitted, "cpu")
    try:
        payload = dest / "ensemble.pkl"
        tmp_pkl = dest / f"ensemble.pkl.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        with open(tmp_pkl, "wb") as fh:
            pickle.dump({"fitted": fitted, "W": np.asarray(W), "aef_cols": list(aef_cols),
                         "eq": eq, "fit": fit}, fh, protocol=5)
        os.replace(tmp_pkl, payload)
    finally:
        _models_to(fitted, dev)
    h = hashlib.sha256(payload.read_bytes()).hexdigest()
    manifest = {
        "model": (arm or "cribsheet").split("/")[-1], "arm": arm, "seeds": list(seeds), "members": list(MEMBERS),
        "member_recipes": {k: v[0] for k, v in MEMBERS.items()},
        "classwise_weights": {k: dict(zip(LEVEL, map(float, np.asarray(W)[i])))
                              for i, k in enumerate(MEMBERS)},
        "level": list(LEVEL), "torch": torch.__version__, "sha256": h,
        "oof_macro_f1_in_sample": {"equal": float(eq["macro_f1"]), "weighted": float(fit["macro_f1"])},
        "oof_per_class_f1_weighted": {g: float(fit[f"f1_{g}"]) for g in LEVEL},
        "saved": datetime.now().isoformat(timespec="seconds"),
    }
    tmp_man = dest / f"manifest.json.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp_man.write_text(json.dumps(manifest, indent=2))
    os.replace(tmp_man, dest / "manifest.json")
    return manifest


def load_ensemble(dest, device=None):
    """``(fitted, W, aef_cols, eq, fit, manifest)`` from ``save_ensemble``'s directory.
    The payload hash is verified against the manifest."""
    import hashlib
    import cloudpickle as pickle
    import torch
    dest = Path(dest)
    manifest = json.loads((dest / "manifest.json").read_text())
    raw = (dest / "ensemble.pkl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["sha256"]:
        raise RuntimeError(f"{dest}: ensemble.pkl does not match its manifest hash")
    z = pickle.loads(raw)
    _models_to(z["fitted"], device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return z["fitted"], z["W"], z["aef_cols"], z["eq"], z["fit"], manifest


async def run(args):
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    if args.load_ensemble:
        fitted, W, _cols, eq, fit, _man = load_ensemble(args.load_ensemble)
        ctx = load_context()
        print(f"loaded persisted ensemble {args.load_ensemble} ({_man['sha256'][:12]})", flush=True)
        if _man.get("arm") != args.arm or _man.get("seeds") != seeds:
            warnings.warn(f"--load-ensemble was fitted with arm={_man.get('arm')!r} "
                          f"seeds={_man.get('seeds')} but this run asks for arm={args.arm!r} "
                          f"seeds={seeds}; the loaded model is used as is")
    elif args.arm:
        ctx = load_context()
        tag, arm = args.arm.split("/")
        print(f"fitting members on label-policy arm {tag}/{arm}", flush=True)
        fitted = fit_members_policy(tag, arm, seeds)
        W, eq, fit = classwise_weights_policy(tag, args.weights_arm or arm, seeds,
                                              parity=args.weights_parity)
    else:
        ctx = load_context()
        print("fitting members on all labelled plots (cribsheet target)", flush=True)
        fitted = fit_members(ctx, seeds)
        W, eq, fit = classwise_weights(seeds)
    if args.save_ensemble and not args.load_ensemble:
        save_ensemble(args.save_ensemble, fitted, W, eq, fit, ctx.aef_cols, args.arm, seeds)
    print(f"class-wise weights (rows {list(MEMBERS)}, cols {LEVEL}):\n{W}\n"
          f"in-sample macro-F1 on OOF posteriors: equal {eq['macro_f1']:.4f} -> "
          f"weighted {fit['macro_f1']:.4f}", flush=True)

    mem = load_memory(args.hardneg_mem) if args.hardneg_mem else None
    if mem is not None:
        print(f"hard-negative memory: {len(mem)} vectors, tau {args.mem_tau}, "
              f"width {args.mem_width}", flush=True)
    out_dir = args.output_dir / (f"nature4_{datetime.now():%Y%m%d_%H%M%S}"
                                 + (f"_{args.arm.replace('/', '_')}_s{seeds[0]}"
                                    if args.arm else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    index = AEFIndex(source=DataSource.SOURCE_COOP)
    await index.download()
    index.load()
    async with VirtualTiffReader(manifest_cache_dir=args.manifest_cache) as reader:
        failed = []
        for name in args.aois:
            try:
                bbox = {**CITY_AOIS, **EXTRA_AOIS}[name]
                probe = await index.query(bbox=bbox, years=YEARS[0])
                epsg = probe[0].crs_epsg
                geobox = aoi_geobox(bbox, crs=f"EPSG:{epsg}", resolution=10.0,
                                    bbox_crs="EPSG:4326")
                h, w = geobox.shape.y, geobox.shape.x
                print(f"[{name}] {h}x{w} @ 10 m (EPSG:{epsg})", flush=True)
                emb = {y: await load_year_embeddings(index, reader, bbox, y, geobox) for y in YEARS}
                aef_bands = stack_aef_bands(emb[YEARS[0]], emb[YEARS[1]], ctx.aef_cols)
                valid = np.isfinite(aef_bands).all(0)
                print(f"[{name}] AlphaEarth valid {valid.mean():.1%}", flush=True)
                if not valid.any():                 # open water: nothing to map
                    failed.append(name)
                    print(f"[{name}] skipped: no AlphaEarth pixels", flush=True)
                    continue
                siam = [k for k, (_, sp) in MEMBERS.items() if sp["kind"] != "flat4"]
                need_fine = args.nine or bool(args.mem_only_from)
                res = predict_members(fitted, aef_bands, ctx.aef_cols, valid, args.batch,
                                      fine_for=siam if need_fine else ())
                P, fine = res if need_fine else (res, None)
                q = (P * W[:, None, :]).sum(0)
                q = q / np.clip(q.sum(1, keepdims=True), 1e-12, None)
                mem_frac = None
                if mem is not None:
                    g, _ = memory_gate(aef_bands, ctx.aef_cols, valid, mem,
                                       args.mem_tau, args.mem_width)
                    if args.mem_only_from:
                        g = restrict_gate(g, q, fine, args.mem_only_from, valid)
                    e = np.zeros(4, "float32")
                    e[LEVEL.index("stable")] = 1.0
                    q = (1 - g[:, None]) * q + g[:, None] * e      # then the chain rule
                    mem_frac = {"g>0": float((g[valid] > 0).mean()),
                                "g>0.5": float((g[valid] > 0.5).mean()),
                                "g==1": float((g[valid] >= 1).mean())}
                    print(f"[{name}] memory gate fraction of valid px: {mem_frac}", flush=True)
                if args.river_gate:
                    q, fired = river_gate(q, aef_bands, ctx.aef_cols, valid, dict(np.load(args.river_gate)))
                    print(f"[{name}] river gate fired on {int(fired.sum()):,} px "
                          f"({fired[valid].mean():.4%} of valid)", flush=True)
                codes = q.argmax(1).astype("uint8")
                codes[~valid] = NODATA
                classes = [NAMES[g] for g in LEVEL]
                path = out_dir / f"{name}_nature4.tif"
                write_class_raster(path, codes.reshape(h, w), geobox, classes, COLORS)
                probs = np.round(q * 250).clip(0, 250).astype("uint8")
                probs[~valid] = 255
                with rasterio.open(out_dir / f"{name}_nature4_probs.tif", "w", driver="GTiff",
                                   height=h, width=w, count=4, dtype="uint8",
                                   crs=RioCRS.from_epsg(geobox.crs.epsg),
                                   transform=geobox.transform, nodata=255,
                                   compress="deflate", tiled=True) as dst:
                    for b, g in enumerate(LEVEL):
                        dst.write(probs[:, b].reshape(h, w), b + 1)
                        dst.set_band_description(b + 1, f"P({NAMES[g]}) x 250")
                if args.nine:
                    p9, u9 = compose_nine(q, fine)
                    c9 = p9.argmax(1).astype("uint8")
                    c9[~valid] = NODATA
                    path9 = out_dir / f"{name}_nature4_nine.tif"
                    write_class_raster(path9, c9.reshape(h, w), geobox, u9, CLASS_COLORS)
                    pr9 = np.round(p9 * 250).clip(0, 250).astype("uint8")
                    pr9[~valid] = 255
                    with rasterio.open(out_dir / f"{name}_nature4_nine_probs.tif", "w",
                                       driver="GTiff", height=h, width=w, count=len(u9),
                                       dtype="uint8", crs=RioCRS.from_epsg(geobox.crs.epsg),
                                       transform=geobox.transform, nodata=255,
                                       compress="deflate", tiled=True) as dst:
                        for b, c in enumerate(u9):
                            dst.write(pr9[:, b].reshape(h, w), b + 1)
                            dst.set_band_description(b + 1, f"P({c}) x 250")
                    if args.sharpen:
                        s9, s4 = sharpen_stable(c9, p9, u9, valid, (h, w), args.sharpen, codes)
                        write_class_raster(out_dir / f"{name}_nature4_nine_sharp.tif",
                                           s9.reshape(h, w), geobox, u9, CLASS_COLORS)
                        write_class_raster(out_dir / f"{name}_nature4_sharp.tif",
                                           s4.reshape(h, w), geobox, classes, COLORS)
                        print(f"[{name}] sharpened (alpha {args.sharpen}): "
                              f"{int((s9 != c9).sum())} stable px swapped", flush=True)
                    print(f"[{name}] wrote {path9}\n  "
                          f"{ {c: int((c9[valid] == i).sum()) for i, c in enumerate(u9)} }",
                          flush=True)
                area = {NAMES[g]: int((codes[valid] == i).sum()) for i, g in enumerate(LEVEL)}
                meta = {
                    "aoi": name, "bbox": bbox, "epsg": epsg, "shape": [h, w],
                    "valid_fraction": float(valid.mean()),
                    "definition": "cribsheet (nature4_crib): loss = Nature -> Cropland/Artificial "
                                  "or forest -> other nature (logging); gain = Cropland/"
                                  "Artificial -> Nature; stable = Nature -> Nature; other = no "
                                  "Nature at either date",
                    "class_codes": {str(i): NAMES[g] for i, g in enumerate(LEVEL)},
                    "pixels_per_class": area,
                    "members": {k: v[0] for k, v in MEMBERS.items()},
                    "seeds": seeds,
                    "label_policy_arm": args.arm,
                    "weights_arm": args.weights_arm, "weights_parity": args.weights_parity,
                    "hardneg_mem": [str(p) for p in args.hardneg_mem or []],
                    "extra_state_pool": str(args.extra_state_pool) if args.extra_state_pool else None,
                    "river_gate": str(args.river_gate) if args.river_gate else None,
                    "mem_only_from": args.mem_only_from, "mem_tau": args.mem_tau, "mem_width": args.mem_width,
                    "mem_gate_fraction": mem_frac,
                    "classwise_weights": {k: dict(zip(LEVEL, map(float, W[i])))
                                          for i, k in enumerate(MEMBERS)},
                    "oof_macro_f1_in_sample": {"equal": eq["macro_f1"], "weighted": fit["macro_f1"]},
                    "oof_per_class_f1_weighted": {g: fit[f"f1_{g}"] for g in LEVEL},
                    "nested_estimate": "macro-F1 0.606 (15 seeds, weights fitted per fold)",
                    "served": "AlphaEarth only; Sentinel-2 detail gate off, no S2 read",
                }
                (out_dir / f"{name}_nature4.json").write_text(json.dumps(meta, indent=2))
                print(f"[{name}] wrote {path}\n  {area}", flush=True)
            except Exception as exc:  # one bad patch must not stop a 100-patch run
                failed.append(name)
                print(f"[{name}] FAILED: {type(exc).__name__}: {exc}", flush=True)
    print(f"-> {out_dir}")
    if failed:
        print(f"failed AOIs ({len(failed)}): {failed}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aois", nargs="+", default=["oslo"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=0,
                    help="first seed (a disjoint block gives the map's self-floor)")
    ap.add_argument("--arm", help="TAG/ARM: train on a label-policy arm "
                    "(build_label_policies.py) instead of the cribsheet target")
    ap.add_argument("--weights-arm", help="arm whose cached OOF fits the class-wise "
                    "weights (default: --arm's)")
    ap.add_argument("--weights-parity", action="store_true",
                    help="XP9 E3: refit the class-wise weights with equal stable and "
                         "other column sums (label_policy_lab.fit_weights parity)")
    ap.add_argument("--hardneg-mem", nargs="+", type=Path,
                    help="XP9 E4: hard-negative pools (aef_hardneg_*.parquet) as a local "
                         "cosine-gated memory; gated pixels move toward Nature -> Nature")
    ap.add_argument("--hardneg-mem-only-from", dest="mem_only_from", choices=sorted(ONLY_FROM),
                    help="XP11 T4: the memory gate acts only where the ungated nine-class "
                         "arg-max is this class (AA = Artificial -> Artificial)")
    ap.add_argument("--river-gate", type=Path,
                    help="XP10 R4: probe .npz from river_probe.py; fires only where the "
                         "arg-max is Other, then sets Stable Nature (opt-in, default off)")
    ap.add_argument("--mem-tau", type=float, default=0.80)
    ap.add_argument("--mem-width", type=float, default=0.10)
    ap.add_argument("--extra-state-pool", type=Path, default=None,
                    help="XP12: parquet of extra state rows appended to M1/M3's pretrain pool "
                         "(semisup_lab.py --build-pool)")
    ap.add_argument("--save-ensemble", type=Path, help="errapp M0: after fitting, persist the "
                    "members, norm stats and class-wise weights to this directory")
    ap.add_argument("--load-ensemble", type=Path, help="errapp M0: skip fitting, load a "
                    "directory written by --save-ensemble")
    ap.add_argument("--batch", type=int, default=200_000)
    ap.add_argument("--patches", type=Path,
                    help="also map every patch of a global_patches.py table "
                         "(e.g. data/patches/patches.parquet), named by patch_id")
    ap.add_argument("--sharpen", type=float, default=0.0,
                    help="with --nine, also write *_sharp.tif: stable-only unsharp decode "
                         "at this alpha (1.0 = the user's Oslo read, XP8); 0 = off")
    ap.add_argument("--nine", action="store_true",
                    help="also write the nine-transition map (chain-rule composition)")
    ap.add_argument("--output-dir", type=Path, default=project_data_dir("inference"))
    ap.add_argument("--manifest-cache", type=Path,
                    default=project_data_dir("inference", "manifest_cache"))
    args = ap.parse_args()
    global EXTRA_STATE_POOL
    EXTRA_STATE_POOL = args.extra_state_pool
    if args.mem_only_from and not args.hardneg_mem:
        ap.error("--hardneg-mem-only-from needs --hardneg-mem")
    if args.patches:
        pt = pd.read_parquet(args.patches)
        for r in pt.itertuples():
            EXTRA_AOIS[r.patch_id] = [r.west, r.south, r.east, r.north]
        args.aois = list(args.aois) + pt["patch_id"].tolist()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
