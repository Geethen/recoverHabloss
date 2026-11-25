"""First level = nature loss / gain / stable Nature / other, by training set.

The deployed network is hierarchical; its first read is stable-vs-change. This
asks the same of a first level that is about *direction relative to Nature*:

    loss     Nature -> Cropland | Artificial
    gain     Cropland | Artificial -> Nature
    stable   Nature -> Nature
    other    no Nature at either date (stable Cropland / Artificial, Cropland
             <-> Artificial)

All base plots are scored. The level is read off the model's nine-class coarse3 posterior by summing the
classes in each group -- the same marginalisation the hierarchy does between
levels, so it is exactly what a first-level head over this network would emit,
without training a separate head. Scored on the **base** plots only, on the
lab's own spatial folds, so every arm is read on the same test rows; a pool row
joins fold k's training set only if its 20 deg block is not one of fold k's test
blocks (round1_refit's leakage rule).

Arms (training = base train rows plus):
    base         nothing
    b1           round one, the Dina-adjudicated 144 points
    b1_ty        b1 + the Tyukavina pool (200 WSF-confirmed N->A, 1,065 pasture N->N)
    b1_pasture   b1 + the pasture rows only
    b1_na        b1 + the WSF-confirmed N->A rows only

Usage::

    python src/nature_dir_lab.py --seeds 3
"""
from __future__ import annotations

import argparse
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from build_s2_features import CHANNELS_BASE
from infer_s2 import _with_extra_rows
from model_zoo import HierarchicalSoftmaxNN
from project_paths import project_data_dir
from twotower_lab import (S2_FEATURES, S2_MASK, load_context, s2_channel_columns,
                          s2off_deployed_kwargs)

POOL = project_data_dir("external", "tyukavina2025_drivers", "pool")
LEVEL = ["loss", "gain", "stable", "other"]


def first_level(label: str) -> str:
    """loss / gain / stable / other (Nature at neither date)."""
    a, b = label.split(" -> ")
    if a == "Nature" and b != "Nature":
        return "loss"
    if b == "Nature" and a != "Nature":
        return "gain"
    return "stable" if a == b == "Nature" else "other"


def fit_predict(frame, target, cols, kwargs, seed, tr, te):
    model = HierarchicalSoftmaxNN(cols, seed=seed, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(frame.iloc[tr], target.iloc[tr].to_numpy())
        te_frame = frame.iloc[te].copy()
        te_frame[S2_MASK] = 0.0                      # the deployed read
        p_fine, _ = model._probs(te_frame)
    return model, p_fine


def group_probs(p_fine: np.ndarray, classes: list[str]) -> np.ndarray:
    """(n, 4) posterior over loss / gain / stable / other from the fine posterior."""
    idx = {g: [i for i, c in enumerate(classes) if "->" in c and first_level(c) == g]
           for g in LEVEL}
    rare = [i for i, c in enumerate(classes) if "->" not in c]
    assert not rare, f"pooled rare class present: {[classes[i] for i in rare]}"
    p = np.stack([p_fine[:, idx[g]].sum(1) for g in LEVEL], axis=1)
    return p / np.clip(p.sum(1, keepdims=True), 1e-12, None)


def score(truth: np.ndarray, pred: np.ndarray, p: np.ndarray) -> dict:
    out = {"acc": float((truth == pred).mean())}
    rec = {}
    for g in LEVEL:
        m = truth == g
        rec[g] = float((pred[m] == g).mean()) if m.any() else np.nan
        pp = pred == g
        out[f"prec_{g}"] = float((truth[pp] == g).mean()) if pp.any() else np.nan
        out[f"rec_{g}"] = rec[g]
        out[f"n_{g}"] = int(m.sum())
    out["bal_acc"] = float(np.nanmean(list(rec.values())))
    # Direction among plots that really are loss or gain: the pure
    # "nature loss vs nature gain" question, with stable removed.
    lg = np.isin(truth, ["loss", "gain"])
    if lg.any():
        pl = np.where(p[lg, 0] >= p[lg, 1], "loss", "gain")
        out["dir_acc"] = float((pl == truth[lg]).mean())
        out["dir_n"] = int(lg.sum())
    f1s = []
    for g in LEVEL:
        tp = ((pred == g) & (truth == g)).sum()
        pr, rc = out[f"prec_{g}"], out[f"rec_{g}"]
        f1s.append(0.0 if not (pr and rc) or np.isnan(pr) or np.isnan(rc)
                   else 2 * pr * rc / (pr + rc))
    out["macro_f1"] = float(np.mean(f1s))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    out_dir = project_data_dir("analysis_results") / "nature_dir_lab"
    out_dir.mkdir(parents=True, exist_ok=True)

    extra_aef = POOL / "aef_batch1_plus_ty.parquet"
    extra_s2 = POOL / "s2_features_batch1_plus_ty.parquet"
    ex = pd.read_parquet(extra_aef, columns=["PLOTID", "source"])
    groups = {"b1": set(ex.PLOTID[ex.source.str.startswith("round1")]),
              "pasture": set(ex.PLOTID[ex.source == "tyukavina_pasture"]),
              "na": set(ex.PLOTID[ex.source == "tyukavina_na_wsf"])}
    arms = {"base": set(), "b1": groups["b1"],
            "b1_ty": groups["b1"] | groups["pasture"] | groups["na"],
            "b1_pasture": groups["b1"] | groups["pasture"],
            "b1_na": groups["b1"] | groups["na"]}

    base_ctx = load_context()
    base = base_ctx.view("full")
    with tempfile.TemporaryDirectory() as tmp:
        aef_p, s2_p = _with_extra_rows(
            project_data_dir("embeddings", S2_FEATURES), (extra_aef, extra_s2), Path(tmp))
        ctx = load_context(input_path=aef_p, s2_path=s2_p)
    full = ctx.view("full")
    frame, target = full.frame, full.target
    pid = frame.PLOTID.to_numpy()
    is_pool = np.isin(pid, list(ex.PLOTID))
    base_pos, pool_pos = np.flatnonzero(~is_pool), np.flatnonzero(is_pool)
    assert (pid[base_pos] == base.frame.PLOTID.to_numpy()).all()
    assert (target.to_numpy()[base_pos] == base.target.to_numpy()).all()

    _, kwargs = s2off_deployed_kwargs(ctx)
    detail = s2_channel_columns(ctx.s2_stat_cols, "centre_m3s3_bf", CHANNELS_BASE)
    assert len(detail) == 78, len(detail)
    kwargs["tess_columns"] = detail
    cols = ctx.aef_cols + detail
    blocks = frame.block_id.to_numpy()
    truth = np.array([first_level(t) for t in base.truth_fine])
    print(f"base {len(base_pos):,} | pool {len(pool_pos)} | truth "
          f"{pd.Series(truth).value_counts().to_dict()}", flush=True)

    rows = []
    for seed in range(a.seeds):
        for arm, ids in arms.items():
            sel = pool_pos[np.isin(pid[pool_pos], list(ids))]
            probs = np.zeros((len(base_pos), len(LEVEL)))
            for tr, te in base.folds:
                tr_rows = base_pos[tr]
                if len(sel):
                    held = list(set(blocks[base_pos[te]]))
                    tr_rows = np.concatenate([tr_rows, sel[~np.isin(blocks[sel], held)]])
                model, p_fine = fit_predict(frame, target, cols, kwargs, seed,
                                            tr_rows, base_pos[te])
                probs[te] = group_probs(p_fine, list(model.fine_classes_))
            pred = np.array(LEVEL)[probs.argmax(1)]
            s = score(truth, pred, probs)
            s.update(seed=seed, arm=arm, n_pool=len(sel))
            rows.append(s)
            print(f"seed {seed} {arm:11s} acc={s['acc']:.4f} bal={s['bal_acc']:.4f} "
                  f"dir={s.get('dir_acc', np.nan):.4f} "
                  f"rec_loss={s['rec_loss']:.3f} rec_gain={s['rec_gain']:.3f}", flush=True)
            pd.DataFrame(rows).to_csv(out_dir / "per_seed.csv", index=False)

    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c not in ("seed", "arm") and df[c].dtype != object]
    pd.set_option("display.width", 220)
    print("\n=== mean over seeds ===")
    print(df.groupby("arm", sort=False)[num].mean().round(4).T.to_string())
    d = df.set_index(["seed", "arm"])[num]
    print("\n=== paired delta vs base (mean, sd, seeds better/worse) ===")
    rep = {}
    for arm in list(arms)[1:]:
        dd = (d.xs(arm, level="arm") - d.xs("base", level="arm"))
        rep[arm] = {m: f"{dd[m].mean():+.4f} ±{dd[m].std(ddof=1):.4f} "
                       f"({(dd[m] > 0).sum()}/{(dd[m] < 0).sum()})"
                    for m in ("acc", "bal_acc", "dir_acc", "macro_f1", "rec_loss",
                              "rec_gain", "prec_loss", "prec_gain")}
    print(pd.DataFrame(rep).to_string())


if __name__ == "__main__":
    main()
