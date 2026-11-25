"""Sentinel-2 L2A point patches from the Copernicus Data Space Ecosystem (CDSE).

The CDSE twin of ``extract_s2_points.py``: same seasonal scene pick
(`pick_seasonal`), same SCL mask, same per-pixel median, same shard format, so
``build_s2_features.py`` reads its output unchanged. What differs is where the
bytes come from and how the work is scheduled:

* **Search**: ``stac.dataspace.copernicus.eu/v1`` with a CQL2 cloud filter (its WAF
  answers the ``query`` extension with HTTP 429). Searches go through a small
  semaphore with back-off, and are cached per ~1 km cell like the original.
* **Reads**: band JP2s on ``s3://eodata`` (CDSE S3 keys in
  ``~/.config/cdse/credentials``, never on the project drive), a Europe-side
  endpoint rather than ``us-west-2``.
* **Harmonisation**: processing baseline >= 04.00 adds +1000 DN (``raster:offset
  -0.1``). It is subtracted here, so every scene is ``reflectance x 10000``.
* **Scheduling**: the original read each job's ~20 windows one after another.
  Here every (point, year, scene, band) window is its own task on one pool, so
  the concurrency is spent on reads, not on threads waiting in line. The pool is
  **14**: CDSE throughput peaks at ~14 concurrent connections and falls 2-3x past
  it (22.9 scenes/min at 14, 8.5-9.2 at 28-56; forest-monitoring reader). JP2
  decode is CPU-bound and this machine has 8 cores, so more threads also just
  queue on the CPU.

Before using this to extend a table built by the original, run ``--parity N``:
it re-extracts N base plots and compares their patches with the stored shards.

Usage::

    P=/home/geethen.singh/.pixi/envs/geo/bin/python
    $P src/extract_s2_points_cdse.py --parity 20
    $P src/extract_s2_points_cdse.py --points pts.parquet --out-dir data/wsf/s2_cdse_old_s0/shards
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from extract_s2_points import BANDS, CLOUD_STEPS, PATCH, SCL_CLEAR, YEARS, _to_crs, pick_seasonal

STAC = "https://stac.dataspace.copernicus.eu/v1/search"
COLLECTION = "sentinel-2-l2a"
ASSET = {"blue": "B02_10m", "green": "B03_10m", "red": "B04_10m", "nir": "B08_10m",
         "scl": "SCL_20m"}
CRED_FILE = Path.home() / ".config" / "cdse" / "credentials"
CACHE = Path.home() / ".cache" / "s2_cdse"       # local disk: not the CIFS drive
REPO_ROOT = Path(__file__).resolve().parents[1]


def configure_gdal() -> None:
    """CDSE S3 for GDAL's /vsis3. rasterio refuses AWS keys via Env(), so environ."""
    creds = {}
    for line in CRED_FILE.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            creds[k.strip()] = v.strip()
    os.environ.update({
        "AWS_ACCESS_KEY_ID": creds["CDSE_S3_ACCESS_KEY"],
        "AWS_SECRET_ACCESS_KEY": creds["CDSE_S3_SECRET_KEY"],
        "AWS_S3_ENDPOINT": creds.get("CDSE_S3_ENDPOINT", "eodata.dataspace.copernicus.eu"),
        "AWS_VIRTUAL_HOSTING": "FALSE", "AWS_HTTPS": "YES", "AWS_REGION": "default",
        # Transport settings measured in the forest-monitoring reader
        # (156004_08.../Geethen_forests/operational/config.py, 2026-08-19):
        # 2 decode threads beat 1 by 1.9x at exact parity, ALL_CPUS stalls;
        # forcing HTTP/2 or multiplexing was 22% slower, so both stay unset.
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".jp2,.xml", "VSI_CACHE": "TRUE",
        "VSI_CACHE_SIZE": "26214400",
        "GDAL_NUM_THREADS": "2", "GDAL_HTTP_MAX_RETRY": "5", "GDAL_HTTP_RETRY_DELAY": "2",
    })
    for k in ("GDAL_HTTP_MULTIPLEX", "GDAL_HTTP_VERSION"):   # set by extract_s2_points
        os.environ.pop(k, None)
    os.environ.pop("AWS_NO_SIGN_REQUEST", None)   # set by extract_s2_points on import


# ------------------------------------------------------------------- search
_SEARCH_SEM = threading.Semaphore(4)


def search_scenes(lon: float, lat: float, year: int) -> list:
    """CDSE items for one point-year, cloud filter relaxed in CLOUD_STEPS."""
    import requests
    from pystac import Item

    key = f"{round(lon, 2)}_{round(lat, 2)}_{year}"
    cached = CACHE / f"stac_{hashlib.sha256(key.encode()).hexdigest()[:24]}.json"
    if cached.exists():
        try:
            return dedupe([Item.from_dict(d) for d in json.loads(cached.read_text())])
        except Exception:
            pass
    feats = []
    for limit in CLOUD_STEPS:
        body = {"collections": [COLLECTION],
                "intersects": {"type": "Point", "coordinates": [float(lon), float(lat)]},
                "datetime": f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z",
                "filter-lang": "cql2-json",
                "filter": {"op": "<", "args": [{"property": "eo:cloud_cover"}, limit]},
                "limit": 200}
        for attempt in range(6):
            with _SEARCH_SEM:
                r = requests.post(STAC, json=body, timeout=90)
            if r.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            feats = r.json().get("features", [])
            break
        if feats:
            break
    if feats:
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_suffix(".tmp")
        tmp.write_text(json.dumps(feats))
        tmp.replace(cached)
    return dedupe([Item.from_dict(d) for d in feats])


def dedupe(items: list) -> list:
    """One item per (sensing time, tile), keeping the LOWEST processing baseline.

    CDSE serves 2018 scenes twice -- the original processing and the 2021+
    reprocessing (baseline 05.00) -- while Element 84, which the base table was
    built from, serves the original. Keeping both would let the seasonal pick
    choose the same overpass twice; keeping the newer one would put a
    radiometric difference between pool rows and base rows.
    """
    best = {}
    for it in items:
        tile = it.id.split("_T")[1][:5] if "_T" in it.id else it.id
        key = (str(it.datetime)[:19], tile)
        if key not in best or _baseline(it) < _baseline(best[key]):
            best[key] = it
    return list(best.values())


def _baseline(item) -> float:
    v = item.properties.get("processing:version") or item.id.split("_N")[1][:4]
    v = str(v)
    return float(v[:2] + "." + v[2:]) if "." not in v else float(v)


# -------------------------------------------------------------------- reads
def read_window(href: str, lon: float, lat: float, size: int):
    """``size x size`` window centred on the point's pixel; None if unreadable."""
    import rasterio
    from rasterio.windows import Window

    try:
        with rasterio.open(href.replace("s3://", "/vsis3/")) as src:
            x, y = _to_crs(src.crs.to_epsg(), lon, lat)
            row, col = src.index(x, y)
            half = size // 2
            return src.read(1, window=Window(int(col) - half, int(row) - half, size, size),
                            boundless=True, fill_value=0)
    except Exception:
        return None


def composite(scenes: list, lon: float, lat: float, windows: dict):
    """Median composite from already-read windows, exactly as the original."""
    stack = []
    for it in scenes:
        scl = windows.get((it.id, "scl"))
        if scl is None:
            continue
        clear = np.isin(scl, SCL_CLEAR)
        clear = np.repeat(np.repeat(clear, 2, axis=0), 2, axis=1)[:PATCH, :PATCH]
        if not clear.any():
            continue
        out = np.full((len(BANDS), PATCH, PATCH), np.nan, np.float32)
        ok = True
        off = 1000.0 if _baseline(it) >= 4.0 else 0.0
        for i, band in enumerate(BANDS):
            arr = windows.get((it.id, band))
            if arr is None:
                ok = False
                break
            v = arr.astype(np.float32) - off
            v[(~clear) | (arr == 0)] = np.nan          # 0 is L2A nodata
            out[i] = v
        if ok:
            stack.append(out)
    if not stack:
        return (np.full((len(BANDS), PATCH, PATCH), np.nan, np.float32),
                np.zeros((PATCH, PATCH), np.uint8), 0)
    cube = np.stack(stack)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        median = np.nanmedian(cube, axis=0).astype(np.float32)
    return median, np.isfinite(cube[:, 0]).sum(0).astype(np.uint8), len(stack)


def run_shard(frame: pd.DataFrame, years, per_year: int, workers: int):
    n = len(frame)
    patches = np.full((n, len(years), len(BANDS), PATCH, PATCH), np.nan, np.float32)
    depth = np.zeros((n, len(years), PATCH, PATCH), np.uint8)
    nscenes = np.zeros((n, len(years)), np.int16)
    pts = [(float(r.lon), float(r.lat)) for r in frame.itertuples(index=False)]
    jobs = [(i, yi, y) for i in range(n) for yi, y in enumerate(years)]

    t0 = time.time()
    with ThreadPoolExecutor(min(workers, 16)) as pool:
        picks = list(pool.map(lambda j: pick_seasonal(search_scenes(*pts[j[0]], j[2]),
                                                      per_year), jobs))
    t_search = time.time() - t0
    tasks = [(k, it, band) for k, sc in enumerate(picks) for it in sc
             for band in (*BANDS, "scl")]

    def one(t):
        k, it, band = t
        lon, lat = pts[jobs[k][0]]
        size = PATCH // 2 if band == "scl" else PATCH
        return k, it.id, band, read_window(it.assets[ASSET[band]].href, lon, lat, size)

    windows = [dict() for _ in jobs]
    t0 = time.time()
    with ThreadPoolExecutor(workers) as pool:
        for k, iid, band, arr in pool.map(one, tasks):
            windows[k][(iid, band)] = arr
    t_read = time.time() - t0
    print(f"    search {t_search:.0f}s for {len(jobs)} point-years | read {t_read:.0f}s for "
          f"{len(tasks)} windows ({t_read * workers / max(len(tasks), 1):.1f}s per window "
          f"at {workers} concurrent)", flush=True)
    for k, (i, yi, _) in enumerate(jobs):
        patches[i, yi], depth[i, yi], nscenes[i, yi] = composite(picks[k], *pts[i], windows[k])

    centre = PATCH // 2
    index = pd.DataFrame({"PLOTID": frame["PLOTID"].to_numpy(),
                          "lon": frame["lon"].to_numpy(), "lat": frame["lat"].to_numpy()})
    for yi, year in enumerate(years):
        index[f"s2_scenes_{year}"] = nscenes[:, yi]
        index[f"s2_depth_{year}"] = depth[:, yi, centre, centre]
        index[f"s2_present_{year}"] = np.isfinite(patches[:, yi, :, centre, centre]).all(1)
        index[f"s2_patch_frac_{year}"] = np.isfinite(patches[:, yi, 0]).mean((1, 2))
    return patches, depth, index


def write_shards(frame, out_dir: Path, years, per_year, workers, shard_size):
    out_dir.mkdir(parents=True, exist_ok=True)
    paths, t_all = [], time.time()
    for start in range(0, len(frame), shard_size):
        chunk = frame.iloc[start:start + shard_size]
        npz, idx = out_dir / f"shard_{start:06d}.npz", out_dir / f"shard_{start:06d}.parquet"
        paths.append(idx)
        if npz.exists() and idx.exists():
            print(f"  shard {start:06d} cached", flush=True)
            continue
        t0 = time.time()
        patches, depth, index = run_shard(chunk, years, per_year, workers)
        finite = np.isfinite(patches)
        # Harmonised dark pixels (water, shadow) can sit just below 0 after the
        # -1000; clip, or the uint16 cast wraps them to ~65,530.
        stored = np.clip(np.where(finite, patches, 0), 0, 65535).astype(np.uint16)
        np.savez_compressed(npz, patches=stored,
                            finite=finite, depth=depth,
                            plotid=index["PLOTID"].to_numpy().astype("U"), years=np.array(years))
        index.to_parquet(idx, index=False)
        cov = {y: round(float(index[f"s2_present_{y}"].mean()), 3) for y in years}
        print(f"  shard {start:06d} ({len(chunk)}) {time.time() - t0:.0f}s cov={cov}", flush=True)
    index = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    print(f"DONE {len(index):,} plots in {(time.time() - t_all) / 60:.1f} min")
    return index


def parity(n: int, workers: int, seed: int) -> None:
    """Re-extract n base plots from CDSE and compare with the stored (Element 84) shards."""
    base_dir = REPO_ROOT / "data" / "embeddings" / "s2_shards"
    idx = pd.concat([pd.read_parquet(p).assign(shard=p.stem)
                     for p in sorted(base_dir.glob("shard_*.parquet"))], ignore_index=True)
    pick = idx[idx.s2_present_2018 & idx.s2_present_2024].sample(n, random_state=seed)
    saved = CACHE / f"parity_{n}_s{seed}.npz"
    if saved.exists():
        patches = np.load(saved)["patches"]
    else:
        patches, _, _ = run_shard(pick[["PLOTID", "lon", "lat"]], YEARS, 4, workers)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(saved, patches=patches)
    c = PATCH // 2
    rows = []
    for i, r in enumerate(pick.itertuples()):
        z = np.load(base_dir / f"{r.shard}.npz")
        j = int(np.flatnonzero(z["plotid"] == r.PLOTID)[0])
        ref = np.where(z["finite"][j], z["patches"][j].astype(np.float32), np.nan)
        for yi, y in enumerate(YEARS):
            a, b = patches[i, yi, :, c - 2:c + 3, c - 2:c + 3], ref[yi, :, c - 2:c + 3, c - 2:c + 3]
            d = (a - b)[np.isfinite(a - b)]
            rows.append(dict(PLOTID=r.PLOTID, year=y, n=d.size,
                             median_diff=float(np.median(d)) if d.size else np.nan,
                             exact=float((np.abs(d) < 0.5).mean()) if d.size else np.nan))
    df = pd.DataFrame(rows)
    print(df.groupby("year")[["median_diff", "exact"]].describe().round(2).T.to_string())
    print("\nper plot-year median CDSE - E84 (DN):")
    print(df.pivot(index="PLOTID", columns="year", values="median_diff").round(0).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--years", type=int, nargs="+", default=list(YEARS))
    ap.add_argument("--scenes-per-year", type=int, default=4)
    ap.add_argument("--workers", type=int, default=14,
                    help="concurrent CDSE connections; ~14 is the measured optimum")
    ap.add_argument("--shard-size", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--parity", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    configure_gdal()
    if args.parity:
        parity(args.parity, args.workers, args.seed)
        return
    frame = pd.read_parquet(args.points, columns=["PLOTID", "lon", "lat"])
    frame = frame.drop_duplicates("PLOTID").reset_index(drop=True)
    if args.limit:
        frame = frame.iloc[: args.limit]
    index = write_shards(frame, args.out_dir, tuple(args.years), args.scenes_per_year,
                         args.workers, args.shard_size)
    for y in args.years:
        print(f"  {y} centre-pixel coverage: {100 * index[f's2_present_{y}'].mean():.1f}%")


if __name__ == "__main__":
    main()
