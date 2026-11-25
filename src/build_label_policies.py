"""Turn every reading on record into one label table per point, and one training
table per label policy (arm), for the four-class Nature ensemble refit.

The model under test is ``infer_nature4.py``'s class-wise ensemble (M1/M3
siamese + M2 flat4), read at nine classes by the chain rule and at four by the
group sum. Its training target is the cribsheet nine-class transition plus
``Nature -> Logged`` (``nature4_crib``). This script only builds labels; it
trains nothing. ``src/label_policy_lab.py`` trains on what it writes.

Inputs
------
* the sheet export (``label_rounds.py --out``): round one (cov001/rar001, read
  by e1/e2) and the audit (aud_reg read by e1/e2, aud_sup read by e3/e4);
* ``audit_report.py``'s per-point result (nine-class verdict from the two
  audit readers' FINAL calls -- the latest reading of each expert);
* the training view (6,414 base plots) with its crib target;
* the round-one feature table's PLOTIDs (a point without features cannot train).

Per-point consensus (the rules agreed 2026-11-18)
-------------------------------------------------
* The latest consensus wins. An audit verdict of confirmed / corrected /
  resolved sets the label (``corrected`` -> the readers' new label). A point
  that was never audited keeps its file label (base) or, for round one, the
  label e1 and e2 agreed on.
* ``Nature -> Logged`` cannot be called in the app (there is no logging
  button), so a reader's ``Nature -> Nature`` on a logged plot is read as
  agreeing with the file and the plot stays logged. Any other agreed call
  replaces it.
* "cannot interpret" is a call for agreement purposes, never a training label.

Arms (each a table of rows: PLOTID, label, weight, known)
---------------------------------------------------------
``known`` is the finest level the label is trusted at: 2 = nine-class,
1 = four-class (Natural/Other middle), 0 = the gate only (Nature change, i.e.
loss or gain, vs not -- NOT the nine-class change flag; see ``nature_change``).

S0  file labels, base only                                  (the incumbent)
S1  S0 + round one as read: e1's call, e2's where e1 could not interpret
S2  consensus; disputed and uninterpretable points dropped
S3  S2's density control: the base disputed points kept at their file label,
    and as many random never-audited base rows dropped, matched on file class
S4  S2 + each disputed point at the finest level its two readers agree on
    (four-class or change/stable); dropped if they agree on neither
S5  consensus where it exists; disputed points keep the file label (round one:
    e1's call, the round-one "dina" rule's tie-break)
S6  S2 minus any point with an audit or round-one reading at confidence 1 or
    flagged unsure / mixed
W1  label shares by votes: the file label and every reader's final call count
    once ('cannot interpret' gets no share); one row per distinct label
W2  W1 with each vote scaled by its confidence (1-3); the file label, which
    has none, counts 2
U50 W1, with every point that has only ONE label on record weighted 0.5

Usage::

    G=/home/geethen.singh/.pixi/envs/geo/bin/python
    NATURE4_DEF=crib $G src/build_label_policies.py \\
        --sheet data/label_pool/sheet_20261118.csv \\
        --audit data/label_audit/audit_result_20261118.csv --tag 20261118

Writes ``data/label_pool/label_points_<tag>.parquet`` and
``data/label_pool/arms_<tag>/<arm>.parquet``; refuses to overwrite either
(CIFS: never rewrite a file in place -- use a new tag).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("NATURE4_DEF", "crib")

import numpy as np
import pandas as pd

from nature4_crib import LOGGED, crib_target
from nature_dir_lab import first_level
from project_paths import project_data_dir

POOL = project_data_dir("label_pool")
AUDIT_DIR = project_data_dir("label_audit")
ROUND1 = project_data_dir("labels_round1") / "round1_points_dina_20261005.csv"
SETS = AUDIT_DIR / "audit_sets_20261013_nature4.csv"
ROUND1_BATCHES = ("cov001", "rar001")
CANNOT = "cannot interpret"
NN = "Nature -> Nature"
ARMS = ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "W1", "W2", "U50")
CONTROL_SEED = 20261118
FILE_CONFIDENCE = 2.0
SINGLE_WEIGHT = 0.5
UNSURE_FLAGS = ("unsure", "mixed")


# --------------------------------------------------------------------- levels
def four(label: str) -> str:
    """Four-class group of a nine/ten-class label (Logged is loss)."""
    if label == LOGGED:
        return "loss"
    return first_level(label)


def nature_change(label: str) -> bool:
    """The ensemble's GATE: Nature loss or gain vs everything else.

    Not the nine-class change flag. With ``middle="natother"`` (M1/M3) and the
    flat four-class target (M2) the hierarchy's gate is read off the four-class
    group (``nature4_lab.natother4``), so ``Cropland -> Artificial`` sits on the
    *stable* side with ``Cropland -> Cropland`` -- both are "other".
    """
    return four(label) in ("loss", "gain")


def agree_level(a: str, b: str) -> int | None:
    """Finest level two calls agree at: 2 nine, 1 four, 0 the gate, None."""
    if CANNOT in (a, b):
        return None
    if a == b:
        return 2
    if four(a) == four(b):
        return 1
    if nature_change(a) == nature_change(b):
        return 0
    return None


def norm(call) -> str:
    if call is None or (isinstance(call, float) and np.isnan(call)):
        return CANNOT
    s = str(call).strip()
    return s if s and s.lower() != "nan" else CANNOT


def as_file(call: str, file_label: str | None) -> str:
    """A reader's call on a logged plot: Nature -> Nature agrees with Logged."""
    if file_label == LOGGED and call == NN:
        return LOGGED
    return call


# --------------------------------------------------------------- the readings
def readings_table(sheet: pd.DataFrame) -> pd.DataFrame:
    """One row per (point, expert, batch) reading: final call, confidence, flags."""
    rows = sheet[sheet["batch_id"].isin(ROUND1_BATCHES)
                 | sheet["batch_id"].astype(str).str.startswith("aud_")].copy()
    rows["call"] = rows["transition"].map(norm)
    rows["flags"] = rows["flags"].fillna("").astype(str)
    rows["unsure"] = rows["flags"].str.contains("|".join(UNSURE_FLAGS))
    rows["stage"] = np.where(rows["batch_id"].str.startswith("aud_"), "audit", "round1")
    return rows[["batch_id", "stage", "point_id", "expert_id", "call",
                 "confidence", "unsure", "labelled_at"]]


def build_points(sheet, audit, view_frame, view_target, round1_ids) -> pd.DataFrame:
    sets = pd.read_csv(SETS).set_index("id")
    audit = audit.copy()
    audit["plotid"] = audit["point_id"].map(sets["plotid"])
    audit["pool"] = audit["point_id"].map(sets["pool"])
    rd = readings_table(sheet)
    # audit rows carry the batch point id ("orig_<PLOTID>" / "b1_<PLOTID>")
    rd["plotid"] = np.where(rd["stage"] == "audit",
                            rd["point_id"].map(sets["plotid"]), rd["point_id"])
    assert rd["plotid"].notna().all(), "an audit reading has no PLOTID"
    file_of = dict(zip(view_frame["PLOTID"], crib_target(view_frame, view_target)))
    aud = audit.set_index("plotid")

    out = []
    base_ids = list(view_frame["PLOTID"])
    r1_ids = sorted(set(rd.loc[rd["stage"] == "round1", "plotid"]))
    for pid, source in [(p, "base") for p in base_ids] + [(p, "round1") for p in r1_ids]:
        file_label = file_of.get(pid) if source == "base" else None
        mine = rd[rd["plotid"] == pid]
        r1 = mine[mine["stage"] == "round1"].set_index("expert_id")
        au = mine[mine["stage"] == "audit"]
        rec = dict(PLOTID=pid, source=source, file_label=file_label,
                   audited=pid in aud.index, has_features=(source == "base"
                                                           or pid in round1_ids))
        # every reading on record, latest per expert per stage (dedupe upstream)
        votes = []
        if file_label is not None:
            votes.append(dict(who="file", stage="file", call=file_label,
                              conf=FILE_CONFIDENCE, unsure=False))
        for _, x in pd.concat([r1.reset_index(), au]).iterrows():
            votes.append(dict(who=x["expert_id"], stage=x["stage"],
                              call=as_file(x["call"], file_label),
                              conf=float(x["confidence"]) if pd.notna(x["confidence"]) else np.nan,
                              unsure=bool(x["unsure"])))
        rec["votes"] = json.dumps(votes)
        rec["n_labels"] = sum(v["call"] != CANNOT for v in votes)
        rec["min_conf"] = np.nanmin([v["conf"] for v in votes if v["who"] != "file"]
                                    or [np.nan]) if len(votes) > 1 else np.nan
        rec["any_unsure"] = any(v["unsure"] for v in votes)

        # ---- round one before any audit: agreed / one reader / disagreed ----
        r1_label, r1_status = None, None
        if source == "round1":
            c1 = r1["call"].get("e1", CANNOT)
            c2 = r1["call"].get("e2", CANNOT)
            rec["r1_e1"], rec["r1_e2"] = c1, c2
            rec["as_read"] = c1 if c1 != CANNOT else (c2 if c2 != CANNOT else None)
            if c1 == c2 and c1 != CANNOT:
                r1_label, r1_status = c1, "agreed"
            elif CANNOT in (c1, c2) and c1 != c2:
                r1_status = "one_reader"
            elif c1 == c2 == CANNOT:
                r1_status = "uninterpretable"
            else:
                r1_status = "disagreed"
            rec["r1_status"] = r1_status

        # ---- consensus: the audit verdict wins where there is one ----------
        if rec["audited"]:
            a = aud.loc[pid]
            f1 = as_file(norm(a["r1_final"]), file_label)
            f2 = as_file(norm(a["r2_final"]), file_label)
            rec["audit_set"], rec["audit_stratum"] = a["set"], a["stratum"]
            rec["aud_r1"], rec["aud_r2"] = f1, f2
            lvl = agree_level(f1, f2)
            rec["audit_agree_level"] = -1 if lvl is None else lvl
            if lvl == 2:
                rec["consensus"] = f1
                rec["status"] = ("confirmed" if f1 == (file_label or r1_label)
                                 else "corrected")
                if source == "round1" and r1_label is None:
                    rec["status"] = "resolved"
            elif f1 == f2 == CANNOT:
                rec["consensus"], rec["status"] = None, "uninterpretable"
            else:
                rec["consensus"], rec["status"] = None, "disputed"
        elif source == "base":
            rec["consensus"], rec["status"] = file_label, "single"
        else:
            # never audited: round one only, and only agreed points were not
            rec["consensus"] = r1_label
            rec["status"] = "agreed" if r1_label else (r1_status or "uninterpretable")
        out.append(rec)
    pts = pd.DataFrame(out)
    pts["test_label"] = np.where(pts["status"].isin(["confirmed", "corrected",
                                                     "resolved", "single"]),
                                 pts["consensus"], None)
    pts.loc[pts["source"] != "base", "test_label"] = None   # tests are base rows only
    pts["clean_test"] = (pts["audit_set"].eq("reg")
                         & pts["status"].isin(["confirmed", "corrected"]))
    return pts


# ------------------------------------------------------------------ the arms
def _row(pid, label, weight=1.0, known=2):
    return dict(PLOTID=pid, label=label, weight=float(weight), known=int(known))


def vote_rows(p, use_conf: bool):
    """One row per distinct label on record, weighted by its share of votes."""
    votes = [v for v in json.loads(p["votes"]) if v["call"] != CANNOT]
    if not votes:
        return []
    w = {}
    for v in votes:
        c = v["conf"] if use_conf else 1.0
        c = FILE_CONFIDENCE if (use_conf and (c is None or np.isnan(c))) else c
        w[v["call"]] = w.get(v["call"], 0.0) + c
    tot = sum(w.values())
    return [_row(p["PLOTID"], lab, s / tot) for lab, s in w.items()]


def build_arm(arm: str, pts: pd.DataFrame) -> pd.DataFrame:
    base = pts[pts["source"] == "base"]
    r1 = pts[(pts["source"] == "round1") & pts["has_features"]]
    rows = []
    if arm == "S0":
        rows = [_row(p, l) for p, l in zip(base["PLOTID"], base["file_label"])]
    elif arm == "S1":
        rows = [_row(p, l) for p, l in zip(base["PLOTID"], base["file_label"])]
        rows += [_row(p, l) for p, l in zip(r1["PLOTID"], r1["as_read"]) if l]
    elif arm in ("S2", "S4", "S6"):
        keep = pts[pts["has_features"] & pts["consensus"].notna()]
        if arm == "S6":
            keep = keep[~((keep["min_conf"] <= 1) | keep["any_unsure"])]
        rows = [_row(p, l) for p, l in zip(keep["PLOTID"], keep["consensus"])]
        if arm == "S4":
            disp = pts[pts["has_features"] & (pts["status"] == "disputed")
                       & (pts["audit_agree_level"] >= 0)]
            # placeholder label: reader one's call; only `known` levels train
            rows += [_row(p, a, 1.0, k) for p, a, k in
                     zip(disp["PLOTID"], disp["aud_r1"], disp["audit_agree_level"])]
    elif arm == "S3":
        keep = pts[pts["has_features"] & pts["consensus"].notna()]
        disp_base = base[base["status"] == "disputed"]
        rows = [_row(p, l) for p, l in zip(keep["PLOTID"], keep["consensus"])]
        rows += [_row(p, l) for p, l in zip(disp_base["PLOTID"], disp_base["file_label"])]
        # drop as many never-audited base rows, matched on the file class
        rng = np.random.default_rng(CONTROL_SEED)
        single = base[base["status"] == "single"]
        drop = set()
        for cls, n in disp_base["file_label"].value_counts().items():
            pool = single.loc[single["file_label"] == cls, "PLOTID"].to_numpy()
            drop |= set(rng.choice(pool, size=min(n, len(pool)), replace=False))
        rows = [r for r in rows if r["PLOTID"] not in drop]
    elif arm == "S5":
        keep = pts[pts["has_features"]]
        for _, p in keep.iterrows():
            if p["consensus"] is not None and pd.notna(p["consensus"]):
                rows.append(_row(p["PLOTID"], p["consensus"]))
            elif p["status"] == "disputed":
                fallback = p["file_label"] if p["source"] == "base" else p.get("as_read")
                if fallback:
                    rows.append(_row(p["PLOTID"], fallback))
    elif arm in ("W1", "W2", "U50"):
        keep = pts[pts["has_features"]]
        for _, p in keep.iterrows():
            vr = vote_rows(p, use_conf=(arm == "W2"))
            if arm == "U50" and p["n_labels"] == 1:
                for r in vr:
                    r["weight"] *= SINGLE_WEIGHT
            rows += vr
    else:
        raise ValueError(arm)
    out = pd.DataFrame(rows)
    assert out["label"].notna().all() and (out["label"] != CANNOT).all(), arm
    return out


#: The 2x2 that separates U50's two effects (added 2026-11-18, after U50 woke
#: Artificial -> Cropland): within-class weighting (single-label points at 0.5)
#: vs the class mix that weighting happens to produce.
#:   U50cm  U50's rows and within-class weights, each class rescaled to W1's total
#:   W1um   W1's rows (every point equal), each class rescaled to U50's total
CONTROLS = {"U50cm": ("U50", "W1"), "W1um": ("W1", "U50")}

#: The class-weight lever W1um exposed, isolated to the one class and dosed.
#: <arm>: (source arm, class, factor on that class's total weight). S0ac16 is the
#: no-new-data version: the original labels alone, the same weight.
AC = "Artificial -> Cropland"
CN = "Cropland -> Nature"
DOSES = {"W1ac16": ("W1", AC, 1.6), "W1ac25": ("W1", AC, 2.5),
         "W1ac40": ("W1", AC, 4.0), "S0ac16": ("S0", AC, 1.6),
         # the other dead class (added the same day, after W1ac25):
         "W1cn16": ("W1", CN, 1.6), "W1cn25": ("W1", CN, 2.5),
         "W1cn40": ("W1", CN, 4.0), "W1ac25cn25": ("W1ac25", CN, 2.5)}


def upweight(rows: pd.DataFrame, label: str, factor: float) -> pd.DataFrame:
    out = rows.copy()
    out.loc[out["label"] == label, "weight"] *= factor
    return out


def class_matched(rows: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """``rows`` with each label's total weight set to its share in ``ref``.

    Shares, not totals: the loss divides by the batch's total weight, so only
    the relative mass of each class (and of each row within it) can matter."""
    have = rows.groupby("label")["weight"].sum()
    want = ref.groupby("label")["weight"].sum()
    want = want / want.sum() * have.sum()
    assert set(have.index) == set(want.index), "the two arms carry different classes"
    out = rows.copy()
    out["weight"] = out["weight"] * out["label"].map(want / have)
    return out


def summary(arm: str, t: pd.DataFrame, pts: pd.DataFrame) -> dict:
    src = t["PLOTID"].map(pts.set_index("PLOTID")["source"])
    return dict(arm=arm, rows=len(t), points=t["PLOTID"].nunique(),
                weight=round(t["weight"].sum(), 1),
                base_points=int(t.loc[src == "base", "PLOTID"].nunique()),
                round1_points=int(t.loc[src == "round1", "PLOTID"].nunique()),
                partial=int((t["known"] < 2).sum()),
                relabelled=int(sum(
                    (pts.set_index("PLOTID")["file_label"].reindex(t["PLOTID"]).to_numpy()
                     != t["label"].to_numpy())[(src == "base").to_numpy()]
                    & (t["weight"] == 1).to_numpy()[(src == "base").to_numpy()])))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", type=Path, required=True)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--controls", action="store_true",
                    help="add the U50 class-mix controls (CONTROLS) to an existing "
                         "tag's arms; never touches an arm file that exists")
    args = ap.parse_args()

    out_pts = POOL / f"label_points_{args.tag}.parquet"
    out_dir = POOL / f"arms_{args.tag}"
    if args.controls:
        pts = pd.read_parquet(out_pts)
        for arm, (src, ref) in CONTROLS.items():
            path = out_dir / f"{arm}.parquet"
            if path.exists():
                print(f"{path} exists -- left as it is")
                continue
            t = class_matched(pd.read_parquet(out_dir / f"{src}.parquet"),
                              pd.read_parquet(out_dir / f"{ref}.parquet"))
            t.to_parquet(path)
            s = t.groupby("label")["weight"].sum()
            print(arm, summary(arm, t, pts),
                  "A->C share %.4f" % (s.get("Artificial -> Cropland", 0) / s.sum()))
        for arm, (src, label, factor) in DOSES.items():
            path = out_dir / f"{arm}.parquet"
            if path.exists():
                print(f"{path} exists -- left as it is")
                continue
            t = upweight(pd.read_parquet(out_dir / f"{src}.parquet"), label, factor)
            t.to_parquet(path)
            s = t.groupby("label")["weight"].sum()
            print(arm, f"A->C share {s.get(AC, 0) / s.sum():.4f}",
                  f"C->N share {s.get('Cropland -> Nature', 0) / s.sum():.4f}")
        return
    if out_pts.exists() or out_dir.exists():
        raise SystemExit(f"{out_pts} or {out_dir} exists -- use a new --tag")

    import label_rounds as lr
    from twotower_lab import load_context
    sheet = lr.dedupe(pd.read_csv(args.sheet))          # latest call per expert
    audit = pd.read_csv(args.audit)
    view = load_context().view("full")
    round1_ids = set(pd.read_csv(ROUND1)["PLOTID"])
    pts = build_points(sheet, audit, view.frame, view.target, round1_ids)

    print(pd.crosstab(pts["source"], pts["status"]).to_string())
    lost = pts[(pts["source"] == "round1") & ~pts["has_features"]]
    print(f"\nround-one points without features: {len(lost)}; of them with a "
          f"usable consensus: {int(lost['consensus'].notna().sum())}")
    if len(lost):
        print(lost[["PLOTID", "status", "consensus"]].to_string(index=False))
    print(f"fixed test rows: {int(pts['test_label'].notna().sum())} of "
          f"{int((pts['source'] == 'base').sum())} base plots; clean test "
          f"(reg, agreed): {int(pts['clean_test'].sum())}")

    POOL.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True)
    pts.to_parquet(out_pts)
    rows = []
    for arm in ARMS:
        t = build_arm(arm, pts)
        t.to_parquet(out_dir / f"{arm}.parquet")
        rows.append(summary(arm, t, pts))
    s = pd.DataFrame(rows)
    s.to_csv(out_dir / "summary.csv", index=False)
    print("\n" + s.to_string(index=False))
    print(f"\nwrote {out_pts} and {out_dir}/")


if __name__ == "__main__":
    main()
