"""Non-network members for the four-class level, cached like nature4_lab arms.

Each member writes an out-of-fold posterior over the 6,414 base plots on the
lab's five spatial folds to ``nature4_lab/oof/<member>_seed<s>.npz``, so
``nature4_equal`` stacks them exactly like the network arms. Inputs are the
192 AlphaEarth columns only (2018, 2024, diff): what the deployed model reads
at serving, so no member adds a Sentinel-2 fetch.

Members::

    tabpfn4    TabPFN (pretrained tabular transformer, in-context) on the level
    tabpfn9    TabPFN on the nine coarse3 classes, summed to the level
    catboost4  CatBoost on the level
    lgbm4      LightGBM on the level
    knn4       k-nearest neighbours (cosine, k=30, distance-weighted)

    python src/nature4_zoo.py --members tabpfn4 tabpfn9 --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np

from nature4_lab import OOF, natother4
from twotower_lab import load_context

N4 = ["Natural -> Other", "Other -> Natural", "Natural -> Natural", "Other -> Other"]


def make(member: str, seed: int):
    if member.startswith("tabpfn"):
        from tabpfn import TabPFNClassifier
        extra = {}
        if "_bal" in member:
            extra["balance_probabilities"] = True
        if "_n32" in member:
            extra["n_estimators"] = 32
        return TabPFNClassifier(device="cuda", random_state=seed,
                                ignore_pretraining_limits=True, **extra)
    if member == "catboost4":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=1500, learning_rate=0.05, depth=6,
                                  random_seed=seed, verbose=0, thread_count=16)
    if member == "lgbm4":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                              random_state=seed, verbose=-1)
    if member == "knn4":
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), KNeighborsClassifier(
            n_neighbors=30, weights="distance", metric="cosine"))
    raise KeyError(member)


def oof(member, seed, X, y, folds):
    classes = sorted(set(y))
    probs = np.zeros((len(y), len(classes)))
    for tr, te in folds:
        m = make(member, seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X[tr], y[tr])
            p = m.predict_proba(X[te])
        cls = list(m.classes_)
        probs[np.ix_(te, [classes.index(c) for c in cls])] = p
    return probs, classes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    ctx = load_context()
    view = ctx.view("full")
    X = view.frame[ctx.aef_cols].astype("float64").to_numpy()
    y9 = np.asarray(view.truth_fine, dtype=object)
    y4 = np.array([natother4(t) for t in y9], dtype=object)
    for member in a.members:
        for s in a.seeds:
            path = OOF / f"{member}_seed{s}.npz"
            if path.exists():
                continue
            y = y9 if member.split("_")[0].endswith("9") else y4
            probs, classes = oof(member, s, X, y, view.folds)
            np.savez_compressed(path, probs=probs, classes=np.array(classes, dtype=object))
            print(member, s, "done", flush=True)


if __name__ == "__main__":
    main()
