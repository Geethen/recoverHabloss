"""Refit the deployed model with a WSF Tracker onset pool added, and read what it bought.

The pool (``wsf_pool.py``) is a set of 10 m cells that WSF says became built-up
between 2019-07 and 2024-01 with no built-up there before. It knows
``Vegetation -> Artificial`` but not whether the land was Cropland or Nature, so
its rows enter `fit` with a placeholder coarse3 class and ``fine_known=False``:
they train the merged2 and gate levels and are invisible to the fine level
(`tests/test_fine_known_mask.py` holds the placeholder to that).

Arms, all on the base frame's own folds and scored on the **same base test rows**
(the round-one harness's footing, `round1_refit.py`), paired per seed:

``A_base``     the deployed recipe (`s2off_centre_m3s3_bf`, gate-off read).
``B_wsf``      + every WSF row outside the fold's test blocks.
``B_wsf_pure`` + only the purest third of the pool by 30 m neighbourhood purity
               (``box_new``). Fixed before any fit, on a model-free read: that
               tercile's AlphaEarth 2018->2024 change matches the labelled
               conversions (median cosine distance 0.20 vs 0.19/0.25), the lower
               two look nearer stable vegetation (0.11/0.12).
``B_wsf_rand`` + a random third of the pool, the same size as ``B_wsf_pure`` -- so
               pure-vs-rand is purity at equal N, and B_wsf-vs-rand is the dose.
``C_dup``      + the same number of rows per fold, drawn with replacement from the
               fold's own ``Vegetation -> Artificial`` training rows and masked at the
               fine level exactly like the pool. This is the no-new-data version:
               it moves the class prior and the merged-level weight identically,
               so ``B - C`` is what the new *locations* are worth.

With ``--old-tag`` (a ``wsf_pool.py draw --kind old`` pool: built by 2018-01, read
as stable built-up because WSF cannot record removal):

``D_old``      + the stable cells as ``Artificial -> Artificial``. That coarse3 class
               is fully known, so these rows are NOT masked.
``D_dup``      + the same number per fold of duplicated base ``Artificial -> Artificial``
               training rows -- D_old's density control.
``E_old_pure`` + the stable cells and the pure onset third together.

Leakage rule as in round one: a pool row joins fold k's training set only if its
20 deg ``block_id`` is not one of fold k's test blocks.

Usage::

    G=/home/geethen.singh/.pixi/envs/geo
    PROJ_DATA=$G/share/proj PROJ_LIB=$G/share/proj GDAL_DATA=$G/share/gdal \\
    /home/geethen.singh/.cache/phoenix-test/venv/bin/python src/wsf_refit.py --seeds 5
"""
from __future__ import annotations

import argparse
import json
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from build_s2_features import CHANNELS_BASE
from model_zoo import DEFAULT_INPUT, HierarchicalSoftmaxNN, to_merged_label
from project_paths import project_data_dir
from twotower_lab import (
    S2_FEATURES, S2_MASK, load_context, s2_channel_columns, s2off_deployed_kwargs,
    score_probs,
)

POOL_DIR = project_data_dir("wsf")
PLACEHOLDER = "Nature -> Artificial"        # merged2: Vegetation -> Artificial
ARMS = ("A_base", "B_wsf", "B_wsf_pure", "B_wsf_rand", "C_dup", "D_old", "D_dup", "E_old_pure")
OLD_LABEL = "Artificial -> Artificial"


def combined_inputs(tmp: Path, aef_path, s2_path) -> tuple[Path, Path]:
    """Base + pool tables, written to a scratch dir (never over /data).

    ``aef_path``/``s2_path`` may each be one path or a list (several pools)."""
    as_list = lambda p: list(p) if isinstance(p, (list, tuple)) else [p]  # noqa: E731
    base = pd.read_parquet(DEFAULT_INPUT)
    parts = [base]
    for path in as_list(aef_path):
        new = pd.read_parquet(path)
        new = new[[c for c in base.columns if c in new.columns]]
        missing = set(base.columns) - set(new.columns)
        assert not missing - {"geo"}, f"pool AEF table lacks {sorted(missing)[:5]}"
        assert not set(new.PLOTID) & set(pd.concat(parts).PLOTID)
        parts.append(new)
    aef = pd.concat(parts, ignore_index=True)
    s2 = pd.concat([pd.read_parquet(project_data_dir("embeddings", S2_FEATURES))]
                   + [pd.read_parquet(p) for p in as_list(s2_path)], ignore_index=True)
    for c in s2.columns:
        if c != "PLOTID" and s2[c].dtype == object:
            s2[c] = s2[c].astype("float64")
    paths = tmp / "aef.parquet", tmp / "s2.parquet"
    aef.to_parquet(paths[0])
    s2.to_parquet(paths[1])
    return paths


def fit_predict(frame, target, cols, kwargs, seed, tr, te, known):
    model = HierarchicalSoftmaxNN(cols, seed=seed, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(frame.iloc[tr], target.iloc[tr].to_numpy(), fine_known=known)
        te_frame = frame.iloc[te].copy()
        te_frame[S2_MASK] = 0.0                      # the deployed read
        p_fine, p_merged = model._probs(te_frame)
    return model, p_fine, p_merged


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tag", default="s0", help="pool tag: aef_wsf_<tag>.parquet etc.")
    ap.add_argument("--old-tag", default=None, help="stable pool tag, e.g. old_s0")
    ap.add_argument("--arms", nargs="+", default=None, choices=ARMS)
    args = ap.parse_args()
    if args.arms is None:
        args.arms = (["A_base", "D_old", "D_dup", "E_old_pure"] if args.old_tag
                     else list(ARMS[:5]))
    aef_path = POOL_DIR / f"aef_wsf_{args.tag}.parquet"
    s2_path = POOL_DIR / f"s2_features_wsf_{args.tag}.parquet"
    aef_paths, s2_paths = [aef_path], [s2_path]
    if args.old_tag:
        aef_paths.append(POOL_DIR / f"aef_wsf_{args.old_tag}.parquet")
        s2_paths.append(POOL_DIR / f"s2_features_wsf_{args.old_tag}.parquet")
    out_dir = project_data_dir("analysis_results") / (
        f"wsf_refit_{args.tag}" + (f"_{args.old_tag}" if args.old_tag else ""))
    out_dir.mkdir(parents=True, exist_ok=True)

    base_ctx = load_context()
    base = base_ctx.view("full")
    with tempfile.TemporaryDirectory() as tmp:
        aef_p, s2_p = combined_inputs(Path(tmp), aef_paths, s2_paths)
        ctx = load_context(input_path=aef_p, s2_path=s2_p)
    full = ctx.view("full")
    frame, target = full.frame, full.target

    pool_ids = set(pd.read_parquet(aef_path).PLOTID)
    old_ids = set(pd.read_parquet(aef_paths[1]).PLOTID) if args.old_tag else set()
    is_pool = frame.PLOTID.isin(pool_ids).to_numpy()
    is_old = frame.PLOTID.isin(old_ids).to_numpy()
    base_pos = np.flatnonzero(~is_pool & ~is_old)
    pool_pos, old_pos = np.flatnonzero(is_pool), np.flatnonzero(is_old)
    assert (frame.PLOTID.to_numpy()[base_pos] == base.frame.PLOTID.to_numpy()).all()
    assert (target.to_numpy()[base_pos] == base.target.to_numpy()).all(), \
        "the pool moved a class across MIN_COUNT; targets differ"
    assert (target.to_numpy()[pool_pos] == PLACEHOLDER).all()
    assert (target.to_numpy()[old_pos] == OLD_LABEL).all()
    if args.old_tag:
        print(f"stable WSF pool {len(old_pos):,} cells", flush=True)
    print(f"base {len(base_pos):,} plots | WSF pool {len(pool_pos):,} cells "
          f"in {frame.block_id.iloc[pool_pos].nunique()} blocks", flush=True)

    _, kwargs = s2off_deployed_kwargs(ctx)
    # Pinned to the deployed 78 with the channel axis spelled out (CLAUDE.md).
    detail = s2_channel_columns(ctx.s2_stat_cols, "centre_m3s3_bf", CHANNELS_BASE)
    assert len(detail) == 78, len(detail)
    kwargs["tess_columns"] = detail
    cols = ctx.aef_cols + detail
    print(f"S2 present on pool: {float(frame[S2_MASK].to_numpy()[pool_pos].mean()):.3f}",
          flush=True)

    blocks = frame.block_id.to_numpy()
    cells = pd.read_parquet(POOL_DIR / f"wsf_pool_cells_{args.tag}.parquet").set_index("pid")
    box_new = cells.loc[frame.PLOTID.to_numpy()[pool_pos], "box_new"].to_numpy()
    pure = pool_pos[box_new > np.quantile(box_new, 2 / 3)]
    print(f"pure third: {len(pure)} cells (box_new > {np.quantile(box_new, 2 / 3):.3f})",
          flush=True)
    veg_to_art = np.array([to_merged_label(t) == "Vegetation -> Artificial"
                           for t in target.to_numpy()])
    art_art = target.to_numpy() == OLD_LABEL
    fine_unknown = np.zeros(len(frame), bool)
    fine_unknown[pool_pos] = True                    # onset rows: Cropland or Nature?
    merged_classes = base.merged_classes
    rows = []
    for seed in range(args.seeds):
        rng = np.random.default_rng(1000 + seed)
        rand = rng.permutation(pool_pos)[: len(pure)]
        oof = {}
        for arm in args.arms:
            probs = np.zeros((len(base_pos), len(merged_classes)))
            fine = np.empty(len(base_pos), dtype=object)
            added = []
            for k, (tr, te) in enumerate(base.folds):
                tr_rows = base_pos[tr]
                held = list(set(blocks[base_pos[te]]))
                eligible = pool_pos[~np.isin(blocks[pool_pos], held)]
                if arm == "B_wsf":
                    extra = eligible
                elif arm == "B_wsf_pure":
                    extra = np.intersect1d(eligible, pure)
                elif arm == "B_wsf_rand":
                    extra = np.intersect1d(eligible, rand)
                elif arm == "C_dup":
                    donors = tr_rows[veg_to_art[tr_rows]]
                    fold_rng = np.random.default_rng(10_000 * seed + k)
                    extra = fold_rng.choice(donors, size=len(eligible), replace=True)
                elif arm in ("D_old", "D_dup", "E_old_pure"):
                    old_ok = old_pos[~np.isin(blocks[old_pos], held)]
                    if arm == "D_old":
                        extra = old_ok
                    elif arm == "E_old_pure":
                        extra = np.concatenate([old_ok, np.intersect1d(eligible, pure)])
                    else:
                        donors = tr_rows[art_art[tr_rows]]
                        fold_rng = np.random.default_rng(20_000 * seed + k)
                        extra = fold_rng.choice(donors, size=len(old_ok), replace=True)
                else:
                    extra = np.array([], dtype=int)
                added.append(len(extra))
                rows_k = np.concatenate([tr_rows, extra])
                # C_dup's duplicates are masked like the onset pool they control
                # for; D_dup's are Artificial -> Artificial and fully known.
                extra_unknown = (np.ones(len(extra), bool) if arm == "C_dup"
                                 else fine_unknown[extra])
                known = np.r_[np.ones(len(tr_rows), bool), ~extra_unknown]
                model, p_fine, p_merged = fit_predict(
                    frame, target, cols, kwargs, seed, rows_k, base_pos[te],
                    known if (~known).any() else None)
                probs[np.ix_(te, [merged_classes.index(c)
                                  for c in model.merged_classes_])] = p_merged
                fine[te] = np.array(model.fine_classes_, dtype=object)[p_fine.argmax(1)]
            oof[arm] = (probs, fine)
            s = score_probs(base, probs, fine)
            s.update(seed=seed, arm=arm, n_added_mean=float(np.mean(added)))
            rows.append(s)
            print(f"seed {seed} {arm:11s} +{np.mean(added):6.0f}/fold  "
                  f"change_f1={s['change_f1']:.4f} macro_f1={s.get('macro_f1', np.nan):.4f} "
                  f"N->A={s.get('fine_f1_nature_to_artificial', np.nan):.3f} "
                  f"C->A={s.get('fine_f1_cropland_to_artificial', np.nan):.3f}", flush=True)
        np.savez_compressed(out_dir / f"base_oof_seed{seed}.npz",
                            **{f"{k}_probs": v[0] for k, v in oof.items()},
                            **{f"{k}_fine": np.asarray(v[1], dtype=object)
                               for k, v in oof.items()})
        pd.DataFrame(rows).to_csv(out_dir / "base_metrics_per_seed.csv", index=False)

    per_seed = pd.DataFrame(rows)
    summarise(per_seed, out_dir)
    json.dump({"n_pool": int(len(pool_pos)), "tag": args.tag, "seeds": args.seeds},
              open(out_dir / "meta.json", "w"))


def summarise(per_seed: pd.DataFrame, out_dir: Path) -> None:
    num = [c for c in per_seed.columns
           if c not in ("seed", "arm") and pd.api.types.is_numeric_dtype(per_seed[c])]
    a = per_seed[per_seed.arm == "A_base"].set_index("seed")[num]
    tables = {}
    for arm in [x for x in ARMS if x != "A_base" and x in set(per_seed.arm)]:
        b = per_seed[per_seed.arm == arm].set_index("seed")[num]
        d = b - a
        tables[arm] = pd.DataFrame({"mean": b.mean(), "delta": d.mean(),
                                    "delta_sd": d.std(ddof=1), "n_pos": (d > 0).sum(),
                                    "n_neg": (d < 0).sum()})
    for b_arm, c_arm in (("D_old", "D_dup"),):
        if b_arm in tables and c_arm in tables:
            bw = per_seed[per_seed.arm == b_arm].set_index("seed")[num]
            cd = per_seed[per_seed.arm == c_arm].set_index("seed")[num]
            d = bw - cd
            tables[f"{b_arm}-{c_arm}"] = pd.DataFrame({
                "mean": bw.mean(), "delta": d.mean(), "delta_sd": d.std(ddof=1),
                "n_pos": (d > 0).sum(), "n_neg": (d < 0).sum()})
    if "B_wsf" in tables and "C_dup" in tables:
        bw = per_seed[per_seed.arm == "B_wsf"].set_index("seed")[num]
        cd = per_seed[per_seed.arm == "C_dup"].set_index("seed")[num]
        d = bw - cd
        tables["B_wsf-C_dup"] = pd.DataFrame({"mean": bw.mean(), "delta": d.mean(),
                                              "delta_sd": d.std(ddof=1),
                                              "n_pos": (d > 0).sum(), "n_neg": (d < 0).sum()})
    table = pd.concat(tables, axis=1)
    table.insert(0, "A_mean", a.mean())
    table.to_csv(out_dir / "base_paired_deltas.csv")
    with pd.option_context("display.width", 250, "display.max_rows", 200,
                           "display.max_columns", 50):
        print("\n=== base test rows, paired against A_base (and B_wsf against C_dup) ===")
        print(table.round(4).to_string())


if __name__ == "__main__":
    main()
