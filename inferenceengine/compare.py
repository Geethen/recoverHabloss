"""Pixel-level agreement of two runs' class maps (same grid required).

    python -m inferenceengine.compare REF_DIR CANDIDATE_DIR [--stem oslo]

Exact equality is the bar for the fp32 engine against ``infer_s2.py``: it is the
same model on the same bytes. For any approximate variant, read the
change-class IoU against the ~0.84 5-seed self-IoU floor in CLAUDE.md -- a
number above the floor is not a different map.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio


def _find(d: Path, layer: str, stem: str) -> Path:
    hits = sorted(p for p in d.glob(f"{stem}*_{layer}.tif") if "_s2off_" not in p.name
                  or p.name.endswith(f"s2off_centre_m3s3_bf_{layer}.tif"))
    if not hits:
        raise FileNotFoundError(f"no {stem}*_{layer}.tif in {d}")
    return hits[0]


def compare(ref: Path, cand: Path, stem: str = "oslo") -> dict:
    out = {}
    for layer in ("merged2", "coarse3", "change"):
        with rasterio.open(_find(ref, layer, stem)) as a, \
                rasterio.open(_find(cand, layer, stem)) as b:
            if a.transform != b.transform or a.shape != b.shape or a.crs != b.crs:
                raise SystemExit(f"{layer}: grids differ ({a.shape} vs {b.shape})")
            x, y = a.read(1), b.read(1)
        rec = {"pixels": int(x.size), "differ": int((x != y).sum()),
               "identical": bool((x == y).all())}
        if layer == "change":
            ca, cb = x == 1, y == 1
            rec["change_iou"] = float((ca & cb).sum() / max((ca | cb).sum(), 1))
            rec["change_px"] = [int(ca.sum()), int(cb.sum())]
        out[layer] = rec
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ref", type=Path)
    p.add_argument("cand", type=Path)
    p.add_argument("--stem", default="oslo")
    print(json.dumps(compare(p.parse_args().ref, p.parse_args().cand,
                             p.parse_args().stem), indent=1))


if __name__ == "__main__":
    main()
