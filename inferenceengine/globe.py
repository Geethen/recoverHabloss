"""Global run: land mask -> blocks -> one ``inferenceengine.country`` process a block.

    python -m inferenceengine.globe plan  --land LAND.zip --index IDX --out PLAN.parquet
    python -m inferenceengine.globe run   PLAN.parquet --ensemble-dir ENS --index IDX --output-dir OUT [--part i/n]
    python -m inferenceengine.globe index PLAN.parquet --output-dir OUT       # one .gti.gpkg per layer

**Blocks.** A block is 8 tile rows of one UTM zone, full zone width. Its region is
land + 2 km, cut to the block's rows and to the zone's own 6 degree band, between 60 S
and 84 N. Rows are cut on the tile lattice, so two blocks of a zone share no pixel. The
band is padded 30 m, so zones overlap by a few pixels and never leave a gap. Only the
zone's own tiles are read: they cover all land in its band (checked on the 2018 index),
and no lon/lat lookup means nothing special happens at 180 degrees.

**Run.** One process a block: ~12 s of start-up each, ~2 % of a global run, and no
state, leak or crash crosses blocks. A block is done when its run record matches the
plan and the model; everything else is (re)run, and ``country`` resumes its own strips.
Run the same command again to continue or to retry failures.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("inferenceengine.globe")
TILE_M, ROWS = 81920.0, 8
BUFFER, PAD = 2000.0, 30.0      # 500 m cut real South African coast (2026-12-15)
SOUTH, NORTH = -60.0, 84.0
_LAND = None                         # shared with the forked planners


# --------------------------------------------------------------------- blocks
def zone_band(zone: str, crs):
    """The zone's 6 degree band in its hemisphere, in UTM, padded by ``PAD`` m."""
    import geopandas as gpd
    import shapely
    n, north = int(zone[:-1]), zone[-1] == "N"
    w = -180.0 + 6 * (n - 1)
    b = shapely.segmentize(shapely.box(w, 0 if north else SOUTH, w + 6, NORTH if north else 0), 0.02)
    return gpd.GeoSeries([b], crs=4326).to_crs(crs).iloc[0].buffer(PAD, join_style="mitre")


def _zone_blocks(args):
    """[block record] of one zone. ``tiles``: its 2018 index rows."""
    import geopandas as gpd
    import shapely
    zone, tiles = args
    crs = tiles["crs"].iloc[0]
    band = zone_band(zone, crs)
    lon0 = -180.0 + 6 * (int(zone[:-1]) - 1)
    out = []
    for row, t in tiles.groupby("row"):
        rects = shapely.box(t.utm_west, t.utm_south, t.utm_east, t.utm_north)
        cut = band.intersection(shapely.box(*shapely.total_bounds(rects)))
        if cut.is_empty:
            continue
        x0, s, x1, n = gpd.GeoSeries([shapely.segmentize(cut, 20_000)], crs=crs).to_crs(4326).total_bounds
        s, n = s - 0.01, n + 0.01
        pad = 0.01 / max(np.cos(np.radians(max(abs(s), abs(n)))), 0.05)
        lo, hi = max(lon0 - pad, -180.0), min(lon0 + 6 + pad, 180.0)
        near = _LAND.geometry.values[_LAND.sindex.query(shapely.box(lo, s, hi, n), predicate="intersects")]
        if not len(near):
            continue
        g = shapely.clip_by_rect(np.asarray(shapely.make_valid(np.asarray(near))), lo, s, hi, n)
        g = gpd.GeoSeries(g[~shapely.is_empty(g)], crs=4326).to_crs(crs)
        if not len(g):
            continue
        land = shapely.union_all(shapely.buffer(np.asarray(g.simplify(25).make_valid()), BUFFER + 25, quad_segs=4))
        tiles_u = shapely.union_all(rects)
        region = shapely.make_valid(land.simplify(20)).intersection(cut).intersection(tiles_u)
        parts = [p for p in shapely.get_parts(region) if p.geom_type == "Polygon" and p.area > 0]
        if not parts:
            continue
        region = shapely.multipolygons(parts)
        shapely.prepare(region)
        use = shapely.area(shapely.intersection(rects, region)) > 0
        _, s1, _, n1 = gpd.GeoSeries([region], crs=crs).to_crs(4326).total_bounds
        out.append({"block": f"{zone}_{row}", "zone": zone, "crs": crs, "gpx": region.area / 1e11,
                    "keys": sorted(t.path[use]), "south": s1, "north": n1, "west": lon0, "east": lon0 + 6,
                    "region": region.wkb})
    return out


def make_plan(land_path, index_path, out: Path, points=None, workers: int = 4):
    """Write the block list. ``points`` (lon, lat): only the single tiles holding
    them, one block each -- for a pilot."""
    import multiprocessing as mp

    import geopandas as gpd
    import pandas as pd
    import pyarrow.parquet as pq
    from pyproj import Transformer
    global _LAND
    t0 = time.perf_counter()
    idx = pq.read_table(index_path, columns=["path", "year", "crs", "utm_zone", "utm_west", "utm_south",
                                             "utm_east", "utm_north"]).to_pandas()
    idx = idx[idx.year == 2018].copy()
    off = idx.utm_south % TILE_M
    if (off.groupby(idx.utm_zone).nunique() > 1).any() or not (idx.utm_north - idx.utm_south == TILE_M).all():
        raise SystemExit("the index's tiles are not on one lattice per zone")
    r = (idx.utm_south // TILE_M).astype(int)
    idx["row"] = [f"r{v // ROWS:02d}" for v in r]
    if points is not None:
        keep = []
        for lon, lat in points:
            z = f"{int((lon + 180) // 6) + 1}{'N' if lat >= 0 else 'S'}"
            t = idx[idx.utm_zone == z]
            x, y = Transformer.from_crs(4326, t["crs"].iloc[0], always_xy=True).transform(lon, lat)
            t = t[(t.utm_west <= x) & (x < t.utm_east) & (t.utm_south <= y) & (y < t.utm_north)]
            if len(t) != 1:
                raise SystemExit(f"{lon},{lat}: {len(t)} tiles in {z}")
            keep.append(t.assign(row=f"t{int(t.utm_west.iloc[0] // TILE_M):02d}_{int(t.utm_south.iloc[0] // TILE_M):03d}"))
        idx = pd.concat(keep).drop_duplicates("path")
    if str(land_path).endswith(".zip"):
        import zipfile
        shp = next(n for n in zipfile.ZipFile(land_path).namelist() if n.endswith(".shp"))
        land_path = f"/vsizip/{Path(land_path).resolve()}/{shp}"
    _LAND = gpd.read_file(land_path, columns=[])
    _ = _LAND.sindex
    log.info("%d land polygons read (%.0f s)", len(_LAND), time.perf_counter() - t0)
    jobs = [(z, t) for z, t in idx.groupby("utm_zone")]
    with mp.get_context("fork").Pool(workers) as pool:
        recs = [b for bs in pool.imap(_zone_blocks, jobs) for b in bs]
    d = pd.DataFrame(recs).sort_values("block", ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(f".{out.name}.{os.getpid()}.part")
    d.to_parquet(part)
    os.replace(part, out)
    log.info("%d blocks, %.1f Gpx (largest %.2f, median %.2f), %d tiles of %d (%.0f s) -> %s", len(d), d.gpx.sum(),
             d.gpx.max(), d.gpx.median(), len({k for ks in d["keys"] for k in ks}), len(idx),
             time.perf_counter() - t0, out)
    return d


# ------------------------------------------------------------------------ run
def block_dir(out: Path, b) -> Path:
    return out / b.zone / b.block


def run_config(args) -> dict:
    """What decides the pixels, besides the block itself."""
    import hashlib
    man = json.loads((args.ensemble_dir / "manifest.json").read_text())
    cp = hashlib.sha256(args.conformal.read_bytes()).hexdigest() if args.conformal else None
    cfg = {"model": man["sha256"], "conformal": cp, "probs": bool(args.probs)}
    if args.compile:
        cfg["compile"] = True        # not bit-identical: never mix with plain blocks
    return cfg


def is_done(out: Path, b, cfg: dict) -> bool:
    """The block's marker matches the plan and the run, and its files are there."""
    import hashlib
    d = block_dir(out, b)
    try:
        m = json.loads((d / f"{b.block}_block.json").read_text())
    except (OSError, ValueError):
        return False
    want = {**cfg, "region": hashlib.sha256(b.region).hexdigest()}
    if m["config"] != want:
        raise SystemExit(f"{d} was made with other settings; use another --output-dir")
    for f, size in m["files"].items():
        try:
            if (d / f).stat().st_size != size:
                return False
        except FileNotFoundError:
            return False
    return True


def run_block(args, b, cfg, work: Path) -> dict:
    """One ``country`` process; raises RuntimeError with the log's tail."""
    import hashlib

    import geopandas as gpd
    import shapely

    from .tiles import write_json_atomic
    d = block_dir(args.output_dir, b)
    d.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame(geometry=[shapely.from_wkb(b.region)], crs=b.crs).to_parquet(work / "region.parquet")
    (work / "keys.txt").write_text("\n".join(b["keys"]))
    cmd = [sys.executable, "-m", "inferenceengine.country", "--region", work / "region.parquet",
           "--tiles", work / "keys.txt", "--crs", b.crs, "--simplify", 0, "--align", "--index", args.index,
           "--layout-cache", "", "--ensemble-dir", args.ensemble_dir, "--name", b.block, "--output-dir", d,
           "--work-dir", work]
    cmd += ["--conformal", args.conformal] if args.conformal else []
    cmd += ["--probs"] if args.probs else []
    cmd += ["--compile" if args.compile else "--no-compile"]
    logf = args.output_dir / "_logs" / f"{b.block}.log"
    logf.parent.mkdir(parents=True, exist_ok=True)
    with open(logf, "a") as f:
        p = subprocess.Popen([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT)
        try:
            rc = p.wait(timeout=600 + args.seconds_per_gpx * b.gpx)
        except BaseException as exc:
            p.terminate()
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            if not isinstance(exc, subprocess.TimeoutExpired):
                raise
            rc = "timeout"
    if rc:
        raise RuntimeError(f"exit {rc}: " + " | ".join(logf.read_text().strip().splitlines()[-3:]))
    rec = json.loads((d / f"{b.block}_run.json").read_text())
    files = {f.name: f.stat().st_size for f in d.glob(f"{b.block}_*.tif")}
    write_json_atomic(d / f"{b.block}_block.json", {
        "config": {**cfg, "region": hashlib.sha256(b.region).hexdigest()}, "files": files})
    shutil.rmtree(work, ignore_errors=True)
    return rec


def run(args) -> int:
    import pandas as pd
    blocks = pd.read_parquet(args.plan).sort_values("gpx", ascending=False, ignore_index=True)
    if args.part:
        i, n = (int(v) for v in args.part.split("/"))
        if not 0 <= i < n:
            raise SystemExit(f"--part {args.part}: need 0 <= i < n")
        blocks = blocks.iloc[i::n]                       # by size, so parts are even
    blocks = blocks.sort_values("block")
    cfg = run_config(args)
    todo = [b for _, b in blocks.iterrows() if not is_done(args.output_dir, b, cfg)]
    total, done = sum(b.gpx for b in todo), 0.0
    log.info("%d of %d blocks to do, %.1f Gpx", len(todo), len(blocks), total)
    t0, failed, row = time.perf_counter(), [], 0
    for k, b in enumerate(todo):
        if shutil.disk_usage(args.output_dir).free < args.min_free_gb * 1e9:
            raise SystemExit(f"under {args.min_free_gb} GB free in {args.output_dir}")
        for attempt in range(1 + args.retries):
            try:
                rec = run_block(args, b, cfg, args.work_dir / b.block)
            except Exception as exc:                                 # noqa: BLE001
                log.error("%s attempt %d: %s", b.block, attempt + 1, exc)
                time.sleep(min(args.retry_wait * 4 ** attempt, 600))
                continue
            row = 0
            el, done = time.perf_counter() - t0, done + b.gpx
            log.info("[%d/%d] %s %.3f Gpx in %.0f s | %.0f %% | %.1f h left", k + 1, len(todo), b.block, b.gpx,
                     rec["seconds"], 100 * done / total, el / done * (total - done) / 3600)
            break
        else:
            failed.append(b.block)
            row += 1
            if row >= args.max_consecutive_failures:
                log.error("%d blocks in a row failed: stopping", row)
                break
    log.info("%d blocks done, %d failed: %s", sum(is_done(args.output_dir, b, cfg) for b in todo), len(failed), failed)
    return 1 if failed else 0


# ---------------------------------------------------------------------- index
def make_index(plan: Path, out: Path) -> list[Path]:
    """One GDAL tile index (``.gti.gpkg``, lon/lat, 10 m) per layer over the finished
    blocks. Footprints come from the plan's own lon limits, so none wraps at 180."""
    import tempfile

    import geopandas as gpd
    import pandas as pd
    import rasterio
    import shapely
    blocks, layers = pd.read_parquet(plan), {}
    for _, b in blocks.iterrows():
        d = block_dir(out, b)
        m = d / f"{b.block}_block.json"
        if not m.exists():
            continue
        e = 0.0005
        box = shapely.box(max(b.west - e, -180), b.south, min(b.east + e, 180), b.north)
        for f in json.loads(m.read_text())["files"]:
            layers.setdefault(f[len(b.block) + 1:-4], []).append((str((d / f).resolve()), b.crs, box))
    made = []
    for layer, rows in layers.items():
        with rasterio.open(rows[0][0]) as s:
            meta = {"RESX": "0.00009", "RESY": "0.00009", "BAND_COUNT": "1", "DATA_TYPE": {
                "uint8": "Byte", "uint16": "UInt16"}[s.dtypes[0]], "NODATA": str(int(s.nodata)),
                "COLOR_INTERPRETATION": "palette" if s.colorinterp[0].name == "palette" else "gray",
                "RESAMPLING": "NEAREST", "LOCATION_FIELD": "location", "SRS": "EPSG:4326"}
        g = gpd.GeoDataFrame({"location": [r[0] for r in rows], "srs": [r[1] for r in rows]},
                             geometry=[r[2] for r in rows], crs=4326)
        dst = out / f"{layer}.gti.gpkg"
        with tempfile.TemporaryDirectory(dir=Path.home() / ".cache") as t:     # SQLite cannot lock on SMB
            g.to_file(Path(t) / "i.gpkg", layer=layer, driver="GPKG", layer_metadata=meta)
            part = out / f".{dst.name}.{os.getpid()}.part"
            shutil.copyfile(Path(t) / "i.gpkg", part)
            dst.unlink(missing_ok=True)
            os.replace(part, dst)
        made.append(dst)
    log.info("%d indexes over %d files each", len(made), len(next(iter(layers.values()), [])))
    return made


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plan")
    a.add_argument("--land", required=True, help="OSM land-polygons-split-4326 (.shp, or the .zip)")
    a.add_argument("--index", type=Path, required=True, help="pinned AlphaEarth index (parquet)")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--points", default=None, help="'lon,lat lon,lat ...': only those tiles (a pilot)")
    a.add_argument("--workers", type=int, default=4)
    r = sub.add_parser("run")
    r.add_argument("plan", type=Path)
    r.add_argument("--index", type=Path, required=True)
    r.add_argument("--ensemble-dir", type=Path, required=True)
    r.add_argument("--conformal", type=Path, default=None)
    r.add_argument("--probs", action="store_true")
    r.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                   help="country --compile (default ON, ~1.16x); --no-compile to continue "
                        "an output made before 2026-12-15")
    r.add_argument("--output-dir", type=Path, required=True)
    r.add_argument("--work-dir", type=Path, default=Path.home() / ".cache" / "inferenceengine" / "globe")
    r.add_argument("--part", default=None, help="i/n: every n-th block, one process per GPU")
    r.add_argument("--retries", type=int, default=2)
    r.add_argument("--retry-wait", type=float, default=30)
    r.add_argument("--max-consecutive-failures", type=int, default=5)
    r.add_argument("--seconds-per-gpx", type=float, default=2400, help="time limit (Norway: ~420)")
    r.add_argument("--min-free-gb", type=float, default=200)
    i = sub.add_parser("index")
    i.add_argument("plan", type=Path)
    i.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%dT%H:%M:%S")
    if a.cmd == "plan":
        pts = [tuple(float(v) for v in q.split(",")) for q in a.points.split()] if a.points else None
        make_plan(a.land, a.index, a.out, pts, a.workers)
    elif a.cmd == "run":
        raise SystemExit(run(a))
    else:
        make_index(a.plan, a.output_dir)


if __name__ == "__main__":
    main()
