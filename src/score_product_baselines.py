"""Score ESRI and Dynamic World (mode composite) differenced 2018 -> 2024 against
the labelled transitions, beside the four-class ensemble, on the same plots.

A product has no transition class: its 2018 and 2024 classes are mapped to
Nature / Cropland / Artificial and written as ``A -> B``. A missing read (no
Dynamic World scene, ESRI "clouds") is its own label and is always wrong.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.metrics import precision_recall_fscore_support as prf

os.environ.setdefault("NATURE4_DEF", "crib")
from infer_nature4 import MEMBERS  # noqa: E402
from nature4_crib import LOGGED, crib_target  # noqa: E402
from nature4_lab import LEVEL, load_arm, to_level  # noqa: E402
from nature_dir_lab import first_level  # noqa: E402
from project_paths import project_data_dir  # noqa: E402
from twotower_lab import load_context  # noqa: E402

D = project_data_dir("analysis_results") / "product_baselines"
MAP = {
    "esri": {1: "N", 2: "N", 4: "N", 8: "N", 9: "N", 11: "N", 5: "C", 7: "A"},
    "dw": {0: "N", 1: "N", 2: "N", 3: "N", 5: "N", 7: "N", 8: "N", 4: "C", 6: "A"},
}
FULL = {"N": "Nature", "C": "Cropland", "A": "Artificial"}


def transitions(df, prod):
    out = []
    for a, b in zip(df[f"{prod}_2018"], df[f"{prod}_2024"]):
        if pd.isna(a) or pd.isna(b) or int(a) not in MAP[prod] or int(b) not in MAP[prod]:
            out.append("missing")
        else:
            out.append(f"{FULL[MAP[prod][int(a)]]} -> {FULL[MAP[prod][int(b)]]}")
    return np.array(out)


def table(tr, pr, labs, title, out):
    P, R, F, N = prf(tr, pr, labels=labs, zero_division=0)
    out[title] = dict(acc=accuracy_score(tr, pr), bal=balanced_accuracy_score(tr, pr),
                      macro=F.mean(), P=dict(zip(labs, P)), R=dict(zip(labs, R)),
                      F=dict(zip(labs, F)), n=dict(zip(labs, N)))


def model_posteriors(seeds=range(5)):
    js = json.load(open(project_data_dir("inference") / "nature4_20261010_233304"
                        / "oslo_nature4.json"))["classwise_weights"]
    W = np.array([[js[m][g] for g in LEVEL] for m in MEMBERS])
    P4, M9 = {}, []
    for n, (arm, _) in MEMBERS.items():
        P4[n] = np.mean([to_level(*load_arm(arm, s)) for s in seeds], 0)
        if n != "M2":
            ps = [load_arm(arm, s) for s in seeds]
            cls = ps[0][1]
            M9.append(np.mean([p[0] for p in ps], 0))
    q = sum(P4[n] * W[i] for i, n in enumerate(MEMBERS))
    q /= q.sum(1, keepdims=True)
    within = np.mean(M9, 0)
    grp = np.array([first_level(c) for c in cls])
    p = np.zeros_like(within)
    for gi, g in enumerate(LEVEL):
        m = grp == g
        p[:, m] = within[:, m] / within[:, m].sum(1, keepdims=True) * q[:, [gi]]
    col9 = ["Nature -> Nature" if c == LOGGED else c for c in cls]
    u9 = sorted(set(col9))
    p9 = np.zeros((len(p), len(u9)))
    for j, c in enumerate(col9):
        p9[:, u9.index(c)] += p[:, j]
    return q, np.array(u9)[p9.argmax(1)], u9


def main():
    v = load_context().view("full")
    frame = v.frame.reset_index(drop=True)
    prod = pd.read_parquet(D / "product_labels.parquet")
    prod["PLOTID"] = prod["PLOTID"].astype(str)
    prod = prod.set_index("PLOTID").reindex(frame["PLOTID"].astype(str)).reset_index()
    assert prod["error"].isna().all() if "error" in prod else True
    t10 = crib_target(v.frame, v.target).to_numpy().astype(str)
    t9 = np.where(t10 == LOGGED, "Nature -> Nature", t10)
    t4 = np.array([first_level(t) for t in t10])
    labs9 = sorted(set(t9))
    q, m9, _ = model_posteriors()
    res = {}
    table(t4, np.array(LEVEL)[q.argmax(1)], LEVEL, "model 4-class", res)
    table(t9, m9, labs9, "model 9-class", res)
    for name in ("esri", "dw"):
        pr9 = transitions(prod, name)
        res[f"{name} missing"] = int((pr9 == "missing").sum())
        pr4 = np.array([first_level(p) if p != "missing" else "missing" for p in pr9])
        table(t4, pr4, LEVEL, f"{name} 4-class", res)
        table(t9, pr9, labs9, f"{name} 9-class", res)
        # change vs no-change on the labelled side, for a coarse sanity read
        chg_t = np.array([a.split(" -> ")[0] != a.split(" -> ")[1] for a in t9])
        chg_p = np.array([p != "missing" and p.split(" -> ")[0] != p.split(" -> ")[1]
                          for p in pr9])
        tp = (chg_t & chg_p).sum()
        res[f"{name} change"] = dict(P=tp / max(chg_p.sum(), 1), R=tp / chg_t.sum(),
                                     F=2 * tp / (chg_p.sum() + chg_t.sum()))
    chg_p = np.array([a.split(" -> ")[0] != a.split(" -> ")[1] for a in m9])
    tp = (chg_t & chg_p).sum()
    res["model change"] = dict(P=tp / chg_p.sum(), R=tp / chg_t.sum(),
                               F=2 * tp / (chg_p.sum() + chg_t.sum()))
    pd.to_pickle(res, D / "scores.pkl")
    for lvl, labs in (("4-class", LEVEL), ("9-class", labs9)):
        print(f"\n=== {lvl}  (F1; accuracy / macro-F1 in header rows)")
        keys = [f"{m} {lvl}" for m in ("model", "esri", "dw")]
        print(f"{'':28s}" + "".join(f"{k.split()[0]:>16s}" for k in keys))
        print(f"{'accuracy':28s}" + "".join(f"{res[k]['acc']:16.3f}" for k in keys))
        print(f"{'balanced acc':28s}" + "".join(f"{res[k]['bal']:16.3f}" for k in keys))
        print(f"{'macro-F1':28s}" + "".join(f"{res[k]['macro']:16.3f}" for k in keys))
        for l in labs:
            print(f"{l:28s}" + "".join(
                f"   {res[k]['P'][l]:.2f}/{res[k]['R'][l]:.2f}/{res[k]['F'][l]:.2f}" for k in keys)
                + f"   n={res[keys[0]]['n'][l]}")
    print("\nchange vs no-change (P/R/F1):")
    for m in ("model", "esri", "dw"):
        c = res[f"{m} change"]
        print(f"  {m:6s} {c['P']:.3f}/{c['R']:.3f}/{c['F']:.3f}")
    print("missing reads:", {m: res[f"{m} missing"] for m in ("esri", "dw")})


if __name__ == "__main__":
    main()
