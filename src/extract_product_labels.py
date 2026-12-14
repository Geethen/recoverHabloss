"""Existing land-cover products read at the 6,414 labelled plots, 2018 and 2024.

ESRI 10 m annual land cover (the year's own layer) and Dynamic World, whose
``label`` band is composited to a per-pixel MODE over the calendar year. Both are
read at the plot point, 10 m. Output is one row per plot with the raw class code
per product and year; ``score_product_baselines.py`` maps and scores them.

    /home/geethen.singh/.pixi/envs/geo/bin/python src/extract_product_labels.py
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee
import pandas as pd

from project_paths import project_data_dir

PROJECT = "ee-gsingh"
ESRI = "projects/sat-io/open-datasets/landcover/ESRI_Global-LULC_10m_TS"
DW = "GOOGLE/DYNAMICWORLD/V1"
YEARS = (2018, 2024)
OUT = project_data_dir("analysis_results") / "product_baselines" / "product_labels.parquet"


def one_point(lon: float, lat: float, plotid: str) -> dict:
    pt = ee.Geometry.Point([lon, lat])
    bands = []
    for y in YEARS:
        a, b = f"{y}-01-01", f"{y + 1}-01-01"
        bands.append(ee.ImageCollection(ESRI).filterDate(a, b).mosaic().rename(f"esri_{y}"))
        bands.append(ee.ImageCollection(DW).filterDate(a, b).filterBounds(pt)
                     .select("label").mode().rename(f"dw_{y}"))
        bands.append(ee.ImageCollection(DW).filterDate(a, b).filterBounds(pt)
                     .select("label").count().rename(f"dw_n_{y}"))
    img = ee.Image.cat(bands)
    # a single-band output is named ``first``; this is multi-band so names hold
    d = img.reduceRegion(ee.Reducer.first(), pt, 10).getInfo()
    return {"PLOTID": plotid, **d}


def with_retry(row):
    for k in range(5):
        try:
            return one_point(*row)
        except Exception as exc:                       # noqa: BLE001
            if k == 4:
                return {"PLOTID": row[2], "error": str(exc)[:200]}
            time.sleep(3 * (k + 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    from twotower_lab import load_context
    f = load_context().view("full").frame[["PLOTID", "lon", "lat"]]
    rows = [(float(r.lon), float(r.lat), str(r.PLOTID)) for r in f.itertuples()]
    if a.limit:
        rows = rows[:a.limit]
    try:
        ee.Initialize(project=PROJECT, opt_url="https://earthengine-highvolume.googleapis.com")
    except Exception:
        ee.Initialize(project=PROJECT)
    out, t0 = [], time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(with_retry, rows), 1):
            out.append(r)
            if i % 200 == 0:
                print(f"  {i}/{len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"-> {a.out} {df.shape} in {time.time() - t0:.0f}s")
    print(df.isna().sum().to_string())


if __name__ == "__main__":
    main()
