"""Compare label-policy nature4 maps (``infer_nature4.py --arm``) on one AOI.

Two seed blocks per arm give each arm its own self-agreement floor (CLAUDE.md:
compute it before reading any between-arm disagreement). Reads:

* pixels per nine-class transition and per four-class group, each block;
* per-class IoU within an arm (block 0 vs block 5) and between arms (same block);
* where the A->C pixels of the treated arm come from in the baseline map.

Class names come from the probs rasters' band descriptions, never the palette.

    G=/home/geethen.singh/.pixi/envs/geo/bin/python
    $G src/label_policy_maps.py --aoi xian_slide4 --base S0 --arm W1ac25
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from project_paths import project_data_dir

INF = project_data_dir("inference")


def find(arm: str, start: int, tag: str) -> Path:
    hits = sorted(INF.glob(f"nature4_*_{tag}_{arm}_s{start}"))
    if not hits:
        raise SystemExit(f"no map for {arm} seed block {start}")
    return hits[-1]


def read(d: Path, aoi: str, nine: bool):
    suf = "_nine" if nine else ""
    with rasterio.open(d / f"{aoi}_nature4{suf}_probs.tif") as src:
        names = [re.match(r"P\((.*)\) x 250", s).group(1) for s in src.descriptions]
    with rasterio.open(d / f"{aoi}_nature4{suf}.tif") as src:
        codes = src.read(1)
    return codes, names


def as_names(codes, names):
    lut = np.array(names + ["nodata"] * (256 - len(names)), dtype=object)
    return lut[codes.ravel()]


def iou(a, b, c):
    i = np.sum((a == c) & (b == c))
    u = np.sum((a == c) | (b == c))
    return i / u if u else np.nan


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aoi", required=True)
    ap.add_argument("--tag", default="20261118b")
    ap.add_argument("--base", default="S0")
    ap.add_argument("--arm", default="W1ac25")
    ap.add_argument("--blocks", nargs=2, type=int, default=[0, 5])
    args = ap.parse_args()

    for nine in (True, False):
        maps = {(a, s): as_names(*read(find(a, s, args.tag), args.aoi, nine))
                for a in (args.base, args.arm) for s in args.blocks}
        classes = sorted({c for m in maps.values() for c in set(m)} - {"nodata"})
        b0, b1 = args.blocks
        rows = []
        for c in classes:
            r = {"class": c}
            for (a, s), m in maps.items():
                r[f"{a}_s{s}"] = int((m == c).sum())
            r[f"self_{args.base}"] = iou(maps[(args.base, b0)], maps[(args.base, b1)], c)
            r[f"self_{args.arm}"] = iou(maps[(args.arm, b0)], maps[(args.arm, b1)], c)
            r["cross_s0"] = iou(maps[(args.base, b0)], maps[(args.arm, b0)], c)
            r["cross_s1"] = iou(maps[(args.base, b1)], maps[(args.arm, b1)], c)
            rows.append(r)
        t = pd.DataFrame(rows)
        with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
            print(f"\n== {args.aoi}, {'nine' if nine else 'four'}-class ==")
            print(t.to_string(index=False))
        if nine:
            ac = "Artificial -> Cropland"
            for s in args.blocks:
                m_arm, m_base = maps[(args.arm, s)], maps[(args.base, s)]
                src = pd.Series(m_base[m_arm == ac]).value_counts()
                print(f"\n{args.arm} s{s} {ac} pixels ({(m_arm == ac).sum():,}) read by "
                      f"{args.base} s{s} as:\n{src.to_string()}")


if __name__ == "__main__":
    main()
