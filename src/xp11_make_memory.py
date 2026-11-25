"""XP11 T4: memory parquets for ``--hardneg-mem`` from the A->A-misread training rows (and the
dose-matched random control of the same size). Same selection code as the arms
(``build_misread_arms.plan``), so memory and rows are the same points.

    $G src/xp11_make_memory.py
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

os.environ.setdefault("NATURE4_DEF", "crib")
import build_misread_arms as M  # noqa: E402
import label_policy_lab as L  # noqa: E402

O = Path(L.D) / "external" / "river_beds"
MEM = Path(L.D) / "external" / "hard_negatives" / "memory_xp11"


def main():
    MEM.mkdir(exist_ok=True)
    pool_of, frames = {}, []
    for name, (f, _, _) in L.EXTRA_POOLS.items():
        if name.startswith(("rvt_", "rvh_")):
            d = pd.read_parquet(f)
            pool_of.update({p: name for p in d["PLOTID"]})
            if name.startswith("rvt_"):
                frames.append(d)
    allr = pd.concat(frames, ignore_index=True).set_index("PLOTID")
    scores = pd.read_parquet(O / "xp11_scores_base_all.parquet")
    reaches = pd.concat([pd.read_csv(O / f) for f in
                         ["reaches.csv", "reaches_r80n.csv", "reaches_r11.csv", "reaches_r12.csv"]])
    elig = M.eligible_reaches(reaches[["reach_id", "lon", "lat", "split"]])
    pl = M.plan(scores, pool_of, 46.45, eligible=elig)
    for arm, out in (("H_aa05", "aa_train"), ("H_rd05", "rd_train"), ("H_acq50", "aacc_train")):
        ids = pl[arm][0]
        allr.loc[ids].reset_index().to_parquet(MEM / f"{out}.parquet")
        print(out, len(ids))


if __name__ == "__main__":
    main()
