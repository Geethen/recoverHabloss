"""One raster per product over a whole tile run, seams re-decoded.

A tile run (``--tiles``) writes one raster set per 8192^2 source tile on that
tile's own UTM grid. This joins them into one Cloud-Optimised GeoTIFF per
product on one grid, optionally clipped to the region the run was asked for:

    <name>_4class.tif               *_merged2_sharp  (or *_merged2 without --sharpen)
    <name>_9class.tif               *_coarse3_sharp  (or *_coarse3)
    <name>_4class_unsharpened.tif   *_merged2        (only when sharpened layers exist)
    <name>_9class_unsharpened.tif   *_coarse3
    <name>_change_gate.tif          *_change

each with its ``.qml`` (class names and colours) and ``<name>_mosaic.json`` (the
inputs, the grid, the seam repair and the class counts).

**Seams.** ``--sharpen`` is a 5x5 neighbourhood decode, and a tile is
sharpened alone, so its outer 2 px read a reflected neighbourhood instead of the
next tile's. Tiles in one zone abut exactly on the 10 m grid, and each tile
publishes its margin on its outer ``EDGE_BAND`` px (``*_margin_edge.tif``). Per
zone, the bands of all tiles are read as one raster and the outer 2 px of every
tile re-decoded with the true neighbourhood; the result goes into a sparse
patch raster stacked last in the zone's VRT. A pixel is re-decoded only where
its whole 5x5 neighbourhood is known, so a tile edge with no neighbour (the
edge of the run) keeps the per-tile decode. Across UTM zones nothing is
re-decoded: tiles of neighbouring zones overlap, the warp takes each zone's
pixels where it is the target zone or the only one, and every such pixel was
decoded inside its own zone with full context.

**Reprojection** is nearest-neighbour onto ``crs`` at 10 m, so class codes are
never blended, in one windowed pass over all layers (``blockmosaic.py``, which
also says why this is not ``gdalwarp -cutline``). The zone that owns ``crs`` wins
where zones overlap: its pixels are the model's own, not resampled.

    python -m inferenceengine.mosaic OUT_DIR --name norway \\
        [--clip norway.gpkg [--clip-layer L] | --bbox w,s,e,n] [--crs EPSG:32633]
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

log = logging.getLogger("inferenceengine.mosaic")

NODATA = 255
LAYERS = ("merged2", "coarse3", "change", "merged2_sharp", "coarse3_sharp")
PROB_LAYERS = {"coarse3_prob": "9class_prob", "merged2_prob": "4class_prob"}   # uint8 percent
CP_MASK_NODATA = 65535       # nature4.CP_MASK_NODATA (uint16 conformal set bitmask)
_ZONE = re.compile(r"^(\d{1,2})([NS])_")


def _gdal(tool: str) -> str:
    """A GDAL CLI from the running env (the geo pixi env has no osgeo module)."""
    p = Path(sys.executable).parent / tool
    if p.exists():
        return str(p)
    w = shutil.which(tool)
    if not w:
        raise SystemExit(f"mosaic: {tool} not found beside {sys.executable} or on PATH")
    return w


def _run(cmd: list[str]):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{Path(cmd[0]).name} failed ({r.returncode}): {r.stderr[-2000:]}")
    return r


def zone_epsg(zone: str) -> int:
    m = re.fullmatch(r"(\d{1,2})([NS])", zone)
    if not m:
        raise ValueError(f"not a UTM zone: {zone!r}")
    return (32600 if m.group(2) == "N" else 32700) + int(m.group(1))


def find_tiles(out_dir: Path, suffix: str | None = None,
               stems: set[str] | None = None) -> tuple[str, dict[str, list[str]]]:
    """``{zone: [tile base path]}``, base = path without ``_merged2.tif``.

    ``suffix`` is the run's ``STEM_SUFFIX`` (recipe); an output directory that
    holds two recipes must name one. ``stems`` (``tiles.tile_stem`` of the run's
    keys) restricts the join to one run's tiles."""
    found = defaultdict(list)
    sufs = set()
    seen = set()
    for f in sorted(out_dir.glob("*/*_merged2.tif")) + sorted(out_dir.glob("*_merged2.tif")):
        m = _ZONE.match(f.name)
        if not m:
            continue
        zone = f"{m.group(1)}{m.group(2)}"
        if f.parent != out_dir and f.parent.name != zone:
            continue                    # a backup or scratch subdirectory, not the run
        base = str(f)[: -len("_merged2.tif")]
        # <zone>_<hash>-<x>-<y>_<suffix>: tiles.tile_stem is the first two parts
        parts = Path(base).name.split("_", 2)
        stem, suf = "_".join(parts[:2]), (parts[2] if len(parts) > 2 else "")
        if suffix and suf != suffix:
            continue
        if stems is not None and stem not in stems:
            continue
        if (zone, stem, suf) in seen:
            raise SystemExit(f"mosaic: {stem} is in {out_dir} twice (flat and zone layout?)")
        seen.add((zone, stem, suf))
        sufs.add(suf)
        found[zone].append(base)
    if not suffix and len(sufs) > 1:
        raise SystemExit(f"mosaic: {out_dir} holds several recipes {sorted(sufs)}; "
                         "pass --suffix")
    if not found:
        raise SystemExit(f"mosaic: no *_merged2.tif tiles under {out_dir}")
    return (suffix or next(iter(sufs), "")), dict(found)


def _vrt(files: list[str], dst: Path, extra: list[str] = ()) -> Path:
    lst = dst.with_suffix(".txt")
    lst.write_text("\n".join(files) + "\n")
    _run([_gdal("gdalbuildvrt"), "-q", "-overwrite", *extra, "-input_file_list", str(lst), str(dst)])
    return dst


def _band_names(tif: str) -> list[str]:
    import rasterio
    with rasterio.open(tif) as d:
        return [c or f"band{i}" for i, c in enumerate(d.descriptions, 1)]


def _slug(c: str) -> str:
    """``Nature -> Artificial`` -> ``Nature-to-Artificial`` (a file name part)."""
    return re.sub(r"[^A-Za-z0-9-]+", "_", c.replace(" -> ", "-to-")).strip("_")


def _stack_vrt(files: list[tuple[Path, str]], dst: Path):
    """The per-class COGs as one multi-band VRT beside them, bands named."""
    import xml.etree.ElementTree as ET
    _run([_gdal("gdalbuildvrt"), "-q", "-overwrite", "-separate", str(dst),
          *[str(f) for f, _ in files]])
    t = ET.parse(dst)
    for b, (_, c) in zip(t.getroot().findall("VRTRasterBand"), files):
        for old in b.findall("Description"):
            b.remove(old)
        d = ET.Element("Description")
        d.text = c
        b.insert(0, d)
    t.write(dst)


def _read_padded(ds, row0, col0, h, w, fill):
    """Window (row0, col0, h, w) of ``ds``, padded with ``fill`` outside it."""
    from rasterio.windows import Window
    out = np.full((h, w), fill, dtype=ds.dtypes[0])
    r0, c0 = max(row0, 0), max(col0, 0)
    r1, c1 = min(row0 + h, ds.height), min(col0 + w, ds.width)
    if r1 > r0 and c1 > c0:
        out[r0 - row0:r1 - row0, c0 - col0:c1 - col0] = ds.read(
            1, window=Window(c0, r0, c1 - c0, r1 - r0))
    return out


def _edge_windows(row0, col0, h, w, k):
    """The outer ``k`` px of a tile at (row0, col0, h, w): top, bottom, left, right."""
    if h <= 2 * k or w <= 2 * k:                     # tiny tile: every pixel is edge
        return [(row0, col0, h, w)]
    return [(row0, col0, k, w), (row0 + h - k, col0, k, w),       # top, bottom: full width
            (row0 + k, col0, h - 2 * k, k),                       # left, right: corners
            (row0 + k, col0 + w - k, h - 2 * k, k)]               # already done once


def repair_seams(zone_dir: Path, bases: list[str], vrts: dict[str, Path]) -> dict:
    """Re-decode every tile's outer ``SHARP_HALO`` px from the joined edge bands.

    Writes ``<zone>_{merged2,coarse3}_sharp_patch.tif`` (sparse, palette of the
    tiles, NODATA where not re-decoded) and returns their paths and counts."""
    import rasterio
    from rasterio.windows import Window
    from scipy import ndimage as ndi

    from .nature4 import SHARP_HALO, sharpen_codes, sharpened_margin

    edges = [b for b in bases if Path(f"{b}_margin_edge.tif").exists()]
    info = {"tiles": len(bases), "tiles_with_edge_band": len(edges), "patched_px": 0,
            "changed_px_4class": 0, "changed_px_9class": 0}
    if not edges:
        return info
    alphas, codes, band = set(), set(), set()
    for b in edges:
        with rasterio.open(f"{b}_margin_edge.tif") as d:
            t = d.tags()
            alphas.add(float(t["sharpen_alpha"]))
            codes.add(t["codes_ia_inn_other_stable"])
            band.add(int(t["edge_band"]))
    if len(alphas) != 1 or len(codes) != 1:
        raise SystemExit(f"mosaic: tiles disagree on sharpen alpha {alphas} or codes {codes}")
    alpha = alphas.pop()
    code4 = tuple(int(v) for v in codes.pop().split(","))
    if min(band) < 2 * SHARP_HALO:
        raise SystemExit(f"mosaic: edge band {min(band)} px < {2 * SHARP_HALO}")
    zone = zone_dir.name
    mvrt = _vrt([f"{b}_margin_edge.tif" for b in edges], zone_dir / f"{zone}_margin_edge.vrt")
    k, halo = SHARP_HALO, SHARP_HALO
    patch = {lay: zone_dir / f"{zone}_{lay}_patch.tif" for lay in ("merged2_sharp", "coarse3_sharp")}
    with rasterio.open(mvrt) as dm, rasterio.open(vrts["coarse3"]) as d9, \
            rasterio.open(vrts["merged2"]) as d4, \
            rasterio.open(vrts["coarse3_sharp"]) as s9, rasterio.open(vrts["merged2_sharp"]) as s4:
        if (dm.transform, dm.shape) != (d9.transform, d9.shape):
            # edge files on a different extent (a tile missing its band at the
            # zone's corner): read the margin through the class grid's offsets
            off_c = round((d9.transform.c - dm.transform.c) / d9.transform.a)
            off_r = round((d9.transform.f - dm.transform.f) / d9.transform.e)
        else:
            off_c = off_r = 0
        prof = {**d9.profile, "driver": "GTiff", "nodata": NODATA, "compress": "deflate",
                "tiled": True, "blockxsize": 256, "blockysize": 256, "SPARSE_OK": True,
                "BIGTIFF": "IF_SAFER"}
        prof.pop("photometric", None)
        out = {}
        for lay, src in (("merged2_sharp", s4), ("coarse3_sharp", s9)):
            out[lay] = rasterio.open(patch[lay], "w+", **prof)
            out[lay].write_colormap(1, src.colormap(1))      # before any pixel
        try:
            T = d9.transform
            for b in edges:
                with rasterio.open(f"{b}_merged2.tif") as t:
                    col0 = round((t.transform.c - T.c) / T.a)
                    row0 = round((t.transform.f - T.f) / T.e)
                    h, w = t.height, t.width
                for (r, c, hh, ww) in _edge_windows(row0, col0, h, w, k):
                    d = _read_padded(dm, r - halo + off_r, c - halo + off_c,
                                     hh + 2 * halo, ww + 2 * halo, np.nan).astype("float64")
                    ok = np.isfinite(d)
                    # whole 5x5 known <=> min over the window of ok is 1
                    full = ndi.minimum_filter(ok.astype(np.uint8), 2 * halo + 1,
                                              mode="constant", cval=0).astype(bool)
                    s = sharpened_margin(np.where(ok, d, 0.0), alpha)
                    core = (slice(halo, halo + hh), slice(halo, halo + ww))
                    s, full = s[core], full[core]
                    win = Window(c, r, ww, hh)
                    c9, c4 = d9.read(1, window=win), d4.read(1, window=win)
                    o4, o9 = sharpen_codes(s.astype("float32"), c9, c4, code4, NODATA)
                    use = full & (c9 != NODATA)
                    if not use.any():
                        continue
                    old4, old9 = s4.read(1, window=win), s9.read(1, window=win)
                    info["patched_px"] += int(use.sum())
                    info["changed_px_4class"] += int((use & (o4 != old4)).sum())
                    info["changed_px_9class"] += int((use & (o9 != old9)).sum())
                    for lay, arr in (("merged2_sharp", o4), ("coarse3_sharp", o9)):
                        cur = out[lay].read(1, window=win)
                        out[lay].write(np.where(use, arr, cur).astype("uint8"), 1, window=win)
        finally:
            for ds in out.values():
                ds.close()
    info["patch"] = {k: str(v) for k, v in patch.items()}
    info["alpha"] = alpha
    return info


def _region(clip: Path, layer: str | None, epsg: int, simplify_m: float):
    """The boundary (``tiles.load_region``: same polygons as tile selection) in
    the mosaic CRS, simplified by ``simplify_m`` metres with topology kept."""
    from shapely import make_valid

    from .tiles import load_region
    geom = load_region(clip, layer, epsg)
    if simplify_m:
        geom = make_valid(geom.simplify(simplify_m, preserve_topology=True))
    return geom


def _raise_nofile():
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = 8192 if hard == resource.RLIM_INFINITY else min(8192, hard)
    if soft < want:
        resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))


def _check_crs(epsg: int):
    """The mosaic is written at 10 m: refuse a CRS whose unit is not the metre."""
    from pyproj import CRS
    c = CRS.from_epsg(epsg)
    units = {a.unit_name for a in c.axis_info}
    if not c.is_projected or not units <= {"metre", "meter"}:
        raise SystemExit(f"mosaic: EPSG:{epsg} is not a projected CRS in metres ({units})")


def _qml_labels(qml: Path) -> list[str]:
    return re.findall(r'label="([^"]*)"', qml.read_text())


def build_mosaic(out_dir: Path, name: str, *, suffix: str | None = None,
                 stems: set[str] | None = None, crs: str | None = None,
                 clip: Path | None = None, clip_layer: str | None = None,
                 bbox: tuple | None = None, dest: Path | None = None,
                 simplify_m: float = 5.0, jobs: int = 2, stats: bool = True,
                 keep_work: bool = False, work_root: Path | None = None) -> dict:
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    dest = Path(dest) if dest else out_dir / "mosaic"
    suffix, zones = find_tiles(out_dir, suffix, stems)
    n_tiles = Counter({z: len(b) for z, b in zones.items()})
    if crs:
        epsg = int(str(crs).upper().replace("EPSG:", ""))
    else:
        nums = sorted({int(z[:-1]) for z in zones})
        if len(nums) > 8:
            raise SystemExit(f"mosaic: tiles span {len(nums)} UTM zones; one UTM zone "
                             "distorts badly that far from its meridian -- pass --crs "
                             "(e.g. EPSG:3035 for Europe)")
        epsg = zone_epsg(n_tiles.most_common(1)[0][0])
    _check_crs(epsg)
    dest.mkdir(parents=True, exist_ok=True)
    # VRTs, seam patches (random block writes) and the warp's own staging go
    # on LOCAL disk, never on the CIFS share; only finished COGs are copied
    import os
    import uuid
    root = Path(work_root) if work_root else (Path.home() / ".cache" / "inferenceengine"
                                              / "mosaic_work")
    work = root / f"{name}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    work.mkdir(parents=True)
    try:
        return _build(out_dir, name, dest, work, suffix, zones, n_tiles, epsg, clip,
                      clip_layer, bbox, simplify_m, jobs, stats, t0)
    finally:
        if not keep_work:
            shutil.rmtree(work, ignore_errors=True)


def batches(items, cost, room: float) -> list[list]:
    """``items`` in order, cut so that each part costs at most ``room`` (or is one item)."""
    out, used = [], 0.0
    for it in items:
        c = cost(it)
        if not out or used + c > room:
            out.append([])
            used = 0.0
        out[-1].append(it)
        used += c
    return out


def _build(out_dir, name, dest, work, suffix, zones, n_tiles, epsg, clip, clip_layer, bbox,
           simplify_m, jobs, stats, t0) -> dict:
    import os
    import uuid

    import rasterio

    from .blockmosaic import Out, grid_of, join, write
    bases_all = [b for bs in zones.values() for b in bs]
    # conformal layers (``--conformal``): whatever the first tile carries, and
    # then every tile must carry it like any other layer
    b0 = bases_all[0]
    cp_layers = sorted(f.name[len(Path(b0).name) + 1: -4]
                       for f in Path(b0).parent.glob(f"{Path(b0).name}_cp_*.tif"))
    # nature4 ``--probs`` writes both as rasters; the deployed model's four-class
    # one is a derived VRT, which is not joined here
    prob_layers = [lay for lay in PROB_LAYERS if Path(f"{b0}_{lay}.tif").exists()]
    have = {}
    for lay in (*LAYERS, *cp_layers, *prob_layers):
        n = sum(Path(f"{b}_{lay}.tif").exists() for b in bases_all)
        if 0 < n < len(bases_all):
            # mixed runs (some tiles sharpened, some not; a half-published
            # tile) must not silently degrade or leave holes
            miss = [Path(b).name for b in bases_all if not Path(f"{b}_{lay}.tif").exists()]
            raise SystemExit(f"mosaic: {len(miss)} of {len(bases_all)} tiles lack *_{lay}.tif "
                             f"(e.g. {miss[:3]})")
        have[lay] = n == len(bases_all)
    for lay in ("merged2", "coarse3", "change"):
        if not have[lay]:
            raise SystemExit(f"mosaic: no *_{lay}.tif tiles")
    sharp = have["merged2_sharp"] and have["coarse3_sharp"]
    log.info("mosaic %s: %d tiles in %s -> EPSG:%d%s", name, sum(n_tiles.values()),
             dict(n_tiles), epsg, " (sharpened)" if sharp else "")

    zone_vrts: dict[str, dict[str, Path]] = {}
    seams = {}
    for z, bases in sorted(zones.items()):
        zd = work / z
        zd.mkdir()
        v = {lay: _vrt([f"{b}_{lay}.tif" for b in bases], zd / f"{z}_{lay}.vrt")
             for lay in (*LAYERS, *cp_layers, *prob_layers) if have[lay]}
        if sharp:
            seams[z] = repair_seams(zd, bases, v)
            for lay in ("merged2_sharp", "coarse3_sharp"):
                p = seams[z].get("patch", {}).get(lay)
                if p:                       # patch stacked LAST: it wins where set
                    v[lay] = _vrt([f"{b}_{lay}.tif" for b in bases] + [p],
                                  zd / f"{z}_{lay}.vrt")
            log.info("  %s: %d tiles, seams: %d px re-decoded, %d changed (4-class)%s", z,
                     len(bases), seams[z]["patched_px"], seams[z]["changed_px_4class"],
                     "" if seams[z]["tiles_with_edge_band"] == len(bases) else
                     f" -- {len(bases) - seams[z]['tiles_with_edge_band']} tiles have no "
                     "*_margin_edge.tif (run before the seam repair) and keep their seams")
        zone_vrts[z] = v

    if sharp:
        products = [("4class", "merged2_sharp"), ("9class", "coarse3_sharp"),
                    ("4class_unsharpened", "merged2"), ("9class_unsharpened", "coarse3"),
                    ("change_gate", "change")]
    else:
        products = [("4class", "merged2"), ("9class", "coarse3"), ("change_gate", "change")]
    products += [(lay, lay) for lay in cp_layers]
    # one COG per class: a nine-band country COG needs ~3x its size in local
    # scratch at once, and one class is what a reader opens. A VRT stacks them.
    bands = {}
    for lay in prob_layers:
        for i, c in enumerate(_band_names(f"{b0}_{lay}.tif"), 1):
            bands[f"{PROB_LAYERS[lay]}_{_slug(c)}"] = (lay, i, c)
    products += [(n, lay) for n, (lay, _, _) in bands.items()]

    target_zone = next((z for z in zones if zone_epsg(z) == epsg), None)
    order = sorted(zones, key=lambda z: (z == target_zone, z))     # target zone last = wins
    region, clip_rec = None, None
    if clip:
        region = _region(Path(clip), clip_layer, epsg, simplify_m)
        bounds = region.bounds
        clip_rec = {"file": str(clip), "layer": clip_layer, "simplify_m": simplify_m}
    else:
        from rasterio.warp import transform_bounds
        if bbox:
            bounds = transform_bounds("EPSG:4326", f"EPSG:{epsg}", *bbox, densify_pts=101)
            clip_rec = {"bbox": list(bbox)}
        else:
            bb = []
            for z in order:
                with rasterio.open(zone_vrts[z]["merged2"]) as d:
                    bb.append(d.bounds if z == target_zone else transform_bounds(
                        d.crs, f"EPSG:{epsg}", *d.bounds, densify_pts=101))
            bounds = (min(x[0] for x in bb), min(x[1] for x in bb),
                      max(x[2] for x in bb), max(x[3] for x in bb))
    T, H, W = grid_of(bounds)
    sources = [({lay: str(p) for lay, p in zone_vrts[z].items()}, zone_epsg(z))
               for z in reversed(order)]

    def spec(prod) -> Out:
        out_name, lay = prod
        band = bands.get(out_name)
        with rasterio.open(f"{b0}_{lay}.tif") as d:
            is_class = d.count == 1 and d.dtypes[0] == "uint8"
            tags = {k: v for k, v in d.tags().items()
                    if re.fullmatch(r"bit\d+|units|cp_(level|method|alpha)", k)}
            return Out(name=out_name, layer=lay, band=band[1] if band else 1,
                       path=work / f"{name}_{out_name}.tif", mean=lay in PROB_LAYERS,
                       nodata=CP_MASK_NODATA if lay.endswith("_mask") else NODATA,
                       dtype=d.dtypes[0], colormap=d.colormap(1) if is_class else None,
                       description=band[2] if band else None,
                       scale=0.01 if band else None, tags=tags, predictor=1 if is_class else 2)

    def finish(o: Out, counts) -> dict:
        dst = dest / f"{name}_{o.name}.tif"
        t = time.perf_counter()
        # unique temp beside the target, then rename (tiles.publish's rule:
        # never write a large file at its final name on the share)
        part = dest / f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part"
        try:
            write(o, part, epsg, T, H, W)
            dst.unlink(missing_ok=True)
            os.replace(part, dst)
        finally:
            part.unlink(missing_ok=True)
        qml_src = Path(f"{zones[order[-1]][0]}_{o.layer}.qml")
        if qml_src.exists():                       # a conformal *_mask has no palette
            shutil.copyfile(qml_src, dst.with_suffix(".qml"))
        rec = {"file": dst.name, "source_layer": o.layer,
               "seconds": round(time.perf_counter() - t, 1), "bytes": dst.stat().st_size}
        if stats and o.name in ("4class", "9class"):
            labels = _qml_labels(dst.with_suffix(".qml"))
            rec["pixels"] = dict(zip(labels, (int(v) for v in counts[o.name])))
            rec["hectares"] = {k: v * 0.01 for k, v in rec["pixels"].items()}
        log.info("  %s (%.0f MB, %.0f s)", dst.name, rec["bytes"] / 2**20, rec["seconds"])
        return rec

    # one streaming pass over every layer, or several when their packed strips
    # (about as large as the tiles' own files) would not fit on the local disk
    n_of = Counter(lay for _, lay in products)
    size = {lay: sum(Path(f"{b}_{lay}.tif").stat().st_size for b in bases_all) / n for lay, n in n_of.items()}
    groups = batches(products, lambda p: 1.3 * size[p[1]], 0.7 * shutil.disk_usage(work).free)
    recs = []
    # a VRT keeps its tiles open in one pool per process: the default 100 would
    # reopen headers on every block (layers x neighbouring tiles x threads)
    _raise_nofile()
    with rasterio.Env(GDAL_MAX_DATASET_POOL_SIZE=900, GDAL_CACHEMAX=2048):
        for g in groups:
            t = time.perf_counter()
            outs = [spec(p) for p in g]
            counts = join(outs, sources, epsg, T, H, W, region, workers=os.cpu_count() or 4, finish=False, tmp=work)
            log.info("  joined %d layers in %.0f s", len(outs), time.perf_counter() - t)
            with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
                recs += list(ex.map(lambda o, counts=counts: finish(o, counts), outs))
    for lay in prob_layers:
        files = [(dest / f"{name}_{n}.tif", c) for n, (la, _, c) in bands.items() if la == lay]
        _stack_vrt(files, dest / f"{name}_{PROB_LAYERS[lay]}.vrt")
    record = {"name": name, "out_dir": str(out_dir), "suffix": suffix, "epsg": epsg,
              "resolution_m": 10, "tiles": dict(n_tiles), "clip": clip_rec,
              "zone_order": order, "seams": seams, "products": recs,
              "seconds": round(time.perf_counter() - t0, 1)}
    from .tiles import write_json_atomic
    write_json_atomic(dest / f"{name}_mosaic.json", record)
    return record


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir", type=Path, help="a --tiles output directory")
    p.add_argument("--name", required=True, help="output file prefix")
    p.add_argument("--dest", type=Path, default=None, help="default OUT_DIR/mosaic")
    p.add_argument("--suffix", default=None,
                   help="the run's stem suffix (recipe), if OUT_DIR holds several")
    p.add_argument("--crs", default=None,
                   help="EPSG:xxxx (default: the UTM zone holding the most tiles)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--clip", type=Path, default=None, help="vector file to cut to (union of features)")
    g.add_argument("--bbox", default=None, help="w,s,e,n in lon/lat")
    p.add_argument("--clip-layer", default=None)
    p.add_argument("--simplify-m", type=float, default=5.0,
                   help="simplify the cutline by this many metres (half a pixel by default)")
    p.add_argument("--jobs", type=int, default=2, help="products written at once")
    p.add_argument("--no-stats", action="store_true")
    p.add_argument("--keep-work", action="store_true", help="keep the zone VRTs and seam patches")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%Y-%m-%dT%H:%M:%S")
    bbox = tuple(float(v) for v in a.bbox.split(",")) if a.bbox else None
    rec = build_mosaic(a.out_dir, a.name, suffix=a.suffix, crs=a.crs, clip=a.clip,
                       clip_layer=a.clip_layer, bbox=bbox, dest=a.dest,
                       simplify_m=a.simplify_m, jobs=a.jobs, stats=not a.no_stats,
                       keep_work=a.keep_work)
    print(json.dumps({k: rec[k] for k in ("epsg", "tiles", "seconds")}))


if __name__ == "__main__":
    main()
