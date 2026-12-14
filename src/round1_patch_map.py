"""Map one global patch with and without labelling round one in training.

Runs `infer_patches.main_async` on a single patch three times -- the deployed
recipe (seeds 0-4), the same recipe on a disjoint seed block (the self-floor:
how much a refit disagrees with itself), and the recipe with the round-one
plots appended (seeds 0-4) -- so the round-one difference can be read against
the floor rather than on its own.

Both arms pin the detail tower to the deployed 78 columns explicitly: the
working tree's `s2_subset_columns` has lost its channel axis and returns 114.

Usage::

    G=/home/geethen.singh/.pixi/envs/geo
    PROJ_DATA=$G/share/proj PROJ_LIB=$G/share/proj GDAL_DATA=$G/share/gdal \\
    /home/geethen.singh/.cache/phoenix-test/venv/bin/python \\
        src/round1_patch_map.py --patch p0027
"""
from __future__ import annotations

import argparse
import asyncio
import tempfile
from pathlib import Path

import pandas as pd

import infer_patches
import infer_s2
from build_s2_features import CHANNELS_BASE
from model_zoo import DEFAULT_INPUT
from project_paths import project_data_dir
import round1_refit
from twotower_lab import S2_FEATURES, s2_channel_columns

OUT = project_data_dir("analysis_results") / "round1_patch_map"


def pin_78(stat, name):
    cols = s2_channel_columns(stat, name, CHANNELS_BASE)
    if name == "centre_m3s3_bf":
        assert len(cols) == 78, len(cols)
    return cols


def run(arm: str, patches: Path, input_path: Path, s2_path: Path, seed: int,
        rasters=("merged2", "coarse3")) -> Path:
    infer_s2.DEFAULT_INPUT = input_path
    ns = argparse.Namespace(
        patches=patches, limit=0, model=infer_patches.MODEL, s2=s2_path,
        seed=seed, seeds=5, batch=200_000, rasters=list(rasters),
        no_rasters=False, output_dir=OUT / arm, manifest_cache=None,
        model_cache_dir=None, no_model_cache=True)
    return asyncio.run(infer_patches.main_async(ns))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--patch", default="p0027",
                    help="one patch id, or 'all' for the whole global sample")
    ap.add_argument("--labels", default="", choices=list(round1_refit.LABEL_SETS))
    ap.add_argument("--arms", nargs="+", default=["A_base", "A_floor", "B_round1"])
    ap.add_argument("--rasters", nargs="+", default=["merged2", "coarse3"],
                    choices=infer_patches.RASTERS,
                    help="add `topchange` to reach the classes arg-max never calls")
    args = ap.parse_args()
    round1_refit.use_label_set(args.labels)
    b_arm = "B_round1" + round1_refit.LABEL_SETS[args.labels]
    OUT.mkdir(parents=True, exist_ok=True)
    infer_s2.s2_subset_columns = pin_78

    all_patches = pd.read_parquet(project_data_dir("patches", "patches.parquet"))
    one = OUT / f"{args.patch}.parquet"
    pick = (all_patches if args.patch == "all"
            else all_patches[all_patches.patch_id == args.patch])
    pick.to_parquet(one, index=False)

    base_s2 = project_data_dir("embeddings", S2_FEATURES)
    with tempfile.TemporaryDirectory() as tmp:
        aef_p, s2_p = round1_refit.combined_inputs(Path(tmp))
        plan = {"A_base": (DEFAULT_INPUT, base_s2, 0),
                "A_floor": (DEFAULT_INPUT, base_s2, 100),
                "B_round1": (aef_p, s2_p, 0)}
        dirs = {}
        for arm in args.arms:
            name = b_arm if arm == "B_round1" else arm
            dirs[name] = run(name, one, *plan[arm], rasters=args.rasters)
    for arm, d in dirs.items():
        print(f"{arm}: {d}")


if __name__ == "__main__":
    main()
