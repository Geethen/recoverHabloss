"""Dose sweep for a WSF pool against a size-matched duplicate control at every dose.

Follows the W2/W5 refits (`wsf_refit.py`) and the external review that came after
them: the pure-onset arm was never run against a control of its own size (W2), and
W5's "+0.018 over D_dup" compared 1,122 WSF rows with 1,122 duplicates of a class
that has ~783 training rows per fold. So here **every dose has its own control,
matched row-for-row per fold**:

``A_base``  the deployed recipe (`s2off_centre_m3s3_bf`, gate-off read).
``P{n}``    + the first ``n`` cells of a fixed random order of the pool (nested:
            P700 is inside P1400). The order is fixed across seeds, so seeds vary
            the network, not the cells.
``D{n}``    + as many duplicated base training rows of the pool's class as ``P{n}``
            added in that fold, supervised exactly like the pool rows.

Pools (``wsf_pool.py``): ``--label new`` is an onset pool, merged2-only rows
(``fine_known=False``, placeholder ``Nature -> Artificial``; the control duplicates
``Vegetation -> Artificial`` rows and masks them too). ``--label old`` is a
built-by-2018 pool read as ``Artificial -> Artificial`` (fully known; the control
duplicates base ``Artificial -> Artificial`` rows).

Scores the base test rows only, on the base folds, with the round-one block rule
(a pool row joins fold k only if its 20 deg block is not one of k's test blocks).
Adds every coarse3 class's F1 and the 9-class macro to the usual metrics.

Usage::

    G=/home/geethen.singh/.pixi/envs/geo
    PROJ_DATA=$G/share/proj PROJ_LIB=$G/share/proj GDAL_DATA=$G/share/gdal \\
    /home/geethen.singh/.cache/phoenix-test/venv/bin/python src/wsf_dose.py \\
        --pool old_s1 --label old --doses 350 700 1400 2795
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from build_s2_features import CHANNELS_BASE
from model_zoo import to_merged_label
from project_paths import project_data_dir
from twotower_lab import load_context, s2_channel_columns, s2off_deployed_kwargs, score_probs
from wsf_pool import block_id
from wsf_refit import POOL_DIR, combined_inputs, fit_predict

LABELS = {"new": ("Nature", "Artificial"), "old": ("Artificial", "Artificial")}


def pool_table(tag: str, label: str) -> Path:
    """``aef_wsf_<tag>.parquet`` from the raw extraction: labels + block, NaN rows dropped."""
    out = POOL_DIR / f"aef_wsf_{tag}.parquet"
    if out.exists():
        return out
    raw = pd.read_parquet(POOL_DIR / f"aef_raw_wsf_{tag}.parquet")
    emb = [c for c in raw.columns if c.startswith("A") and c[-5:] in ("_2018", "_2024")]
    t = raw.dropna(subset=emb).rename(columns={"pid": "PLOTID"})
    t["lc_2018"], t["lc_2024"] = LABELS[label]
    t["source"] = f"wsf_{label}"
    t["block_id"] = [block_id(lo, la) for lo, la in zip(t.lon, t.lat)]
    t.to_parquet(out)
    print(f"wrote {out} ({len(t)} of {len(raw)} rows)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--label", choices=list(LABELS), required=True)
    ap.add_argument("--doses", type=int, nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--s2-path", type=Path, default=None,
                    help="override s2_features_wsf_<pool>.parquet (CIFS: rebuilt tables get new names)")
    args = ap.parse_args()
    aef_path = pool_table(args.pool, args.label)
    s2_path = args.s2_path or POOL_DIR / f"s2_features_wsf_{args.pool}.parquet"
    out_dir = project_data_dir("analysis_results") / f"wsf_dose_{args.pool}"
    out_dir.mkdir(parents=True, exist_ok=True)

    base = load_context().view("full")
    with tempfile.TemporaryDirectory() as tmp:
        a, s = combined_inputs(Path(tmp), aef_path, s2_path)
        ctx = load_context(input_path=a, s2_path=s)
    full = ctx.view("full")
    frame, target = full.frame, full.target
    ids = pd.read_parquet(aef_path).PLOTID
    is_pool = frame.PLOTID.isin(set(ids)).to_numpy()
    base_pos, pool_pos = np.flatnonzero(~is_pool), np.flatnonzero(is_pool)
    assert (frame.PLOTID.to_numpy()[base_pos] == base.frame.PLOTID.to_numpy()).all()
    assert (target.to_numpy()[base_pos] == base.target.to_numpy()).all()
    pool_label = " -> ".join(LABELS[args.label])
    s2_ids = set(pd.read_parquet(s2_path, columns=["PLOTID"]).PLOTID)
    missing = set(ids) - s2_ids
    assert len(missing) <= 0.01 * len(ids), \
        f"{len(missing)} of {len(ids)} pool cells have no Sentinel-2 row in {s2_path.name}"
    assert (target.to_numpy()[pool_pos] == pool_label).all()

    # fixed nested order over the pool, independent of the model seed
    order = pool_pos[np.random.default_rng(12345).permutation(len(pool_pos))]
    doses = sorted(min(d, len(order)) for d in args.doses)
    masked = args.label == "new"
    if masked:
        donor_mask = np.array([to_merged_label(t) == "Vegetation -> Artificial"
                               for t in target.to_numpy()])
    else:
        donor_mask = target.to_numpy() == pool_label
    print(f"base {len(base_pos):,} | pool {args.pool} {len(pool_pos):,} cells ({pool_label}, "
          f"{'fine-masked' if masked else 'fine known'}) | doses {doses}", flush=True)

    _, kwargs = s2off_deployed_kwargs(ctx)
    detail = s2_channel_columns(ctx.s2_stat_cols, "centre_m3s3_bf", CHANNELS_BASE)
    assert len(detail) == 78, len(detail)
    kwargs["tess_columns"] = detail
    cols = ctx.aef_cols + detail
    blocks = frame.block_id.to_numpy()
    truth9 = np.asarray(base.truth_fine, dtype=object)
    classes9 = sorted(set(truth9))
    merged_classes = base.merged_classes
    arms = ["A_base"] + [f"{k}{d}" for d in doses for k in ("P", "D")]

    rows = []
    for seed in range(args.seeds):
        for arm in arms:
            probs = np.zeros((len(base_pos), len(merged_classes)))
            fine = np.empty(len(base_pos), dtype=object)
            added = []
            for k, (tr, te) in enumerate(base.folds):
                tr_rows = base_pos[tr]
                held = list(set(blocks[base_pos[te]]))
                if arm == "A_base":
                    extra = np.array([], dtype=int)
                else:
                    dose = int(arm[1:])
                    sub = order[:dose]
                    eligible = sub[~np.isin(blocks[sub], held)]
                    if arm[0] == "P":
                        extra = eligible
                    else:
                        donors = tr_rows[donor_mask[tr_rows]]
                        rng = np.random.default_rng(1_000_003 * seed + 1009 * k + dose)
                        extra = rng.choice(donors, size=len(eligible), replace=True)
                added.append(len(extra))
                known = np.r_[np.ones(len(tr_rows), bool),
                              np.full(len(extra), not masked)]
                model, p_fine, p_merged = fit_predict(
                    frame, target, cols, kwargs, seed, np.concatenate([tr_rows, extra]),
                    base_pos[te], known if (~known).any() else None)
                probs[np.ix_(te, [merged_classes.index(c)
                                  for c in model.merged_classes_])] = p_merged
                fine[te] = np.array(model.fine_classes_, dtype=object)[p_fine.argmax(1)]
            s = score_probs(base, probs, fine)
            f9 = f1_score(truth9, fine, labels=classes9, average=None, zero_division=0)
            s.update({f"f1_{c}": v for c, v in zip(classes9, f9)})
            s.update(macro9=float(f9.mean()), seed=seed, arm=arm,
                     n_added_mean=float(np.mean(added)))
            rows.append(s)
            print(f"seed {seed} {arm:7s} +{np.mean(added):6.0f}/fold  change_f1={s['change_f1']:.4f} "
                  f"macro9={s['macro9']:.4f} art_stable_recall={s.get('art_stable_recall', np.nan):.4f} "
                  f"N->A={s['f1_Nature -> Artificial']:.3f}", flush=True)
            pd.DataFrame(rows).to_csv(out_dir / "metrics_per_seed.csv", index=False)
    summarise(pd.DataFrame(rows), doses, out_dir)
    json.dump({"pool": args.pool, "label": args.label, "doses": doses, "seeds": args.seeds},
              open(out_dir / "meta.json", "w"))


KEY = ["change_f1", "change_recall", "change_precision", "macro9", "focus_macro_f1",
       "art_stable_recall", "art_stable_as_veg", "art_stable_as_change", "veg_stable_as_art"]


def summarise(df: pd.DataFrame, doses, out_dir: Path) -> None:
    f9 = [c for c in df.columns if c.startswith("f1_")]
    cols = [c for c in KEY if c in df.columns] + f9
    by = lambda arm: df[df.arm == arm].set_index("seed")[cols]  # noqa: E731
    a = by("A_base")
    blocks = {"A_base": a.mean().round(4).astype(str)}
    fmt = lambda d: d.mean().round(4).astype(str) + " (" + (d > 0).sum().astype(str) + "/" + \
        d.count().astype(str) + ")"  # noqa: E731
    for dose in doses:
        p, d = by(f"P{dose}"), by(f"D{dose}")
        blocks[f"P{dose}-A"] = fmt(p - a)
        blocks[f"D{dose}-A"] = fmt(d - a)
        blocks[f"P{dose}-D{dose}"] = fmt(p - d)
    table = pd.DataFrame(blocks)
    table.to_csv(out_dir / "paired_deltas.csv")
    with pd.option_context("display.width", 300, "display.max_rows", 100,
                           "display.max_columns", 40):
        print("\n=== paired deltas, mean (seeds > 0 / seeds) ===")
        print(table.to_string())


if __name__ == "__main__":
    main()
