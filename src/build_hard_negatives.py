"""Hard negatives: pixels a map calls change that the user has judged false.

User, 2026-11-19, on ``cov_p0026`` (Arizona, an s1 coverage patch the training
set does not reach): "the nature loss here is all false". Every Nature-loss
pixel of the named four-class map is a candidate stable-Nature row.

* **Thinning**: neighbouring pixels are near-copies, so one random loss pixel per
  ``--cell`` m grid cell (default 150 m) is kept.
* **Holdout**: ``--half west`` keeps only the loss pixels west of their own
  median column (on cov_p0026 the false loss is one blob in the south-west, so
  the patch's half-way line leaves nothing to score), so the eastern half can score whether the rows generalise beyond the pixels they
  came from. Mapping the patch a row was taken from proves nothing.
* Rows are labelled ``Nature - other`` in both years (crib -> ``Nature ->
  Nature``), ``source = hardneg_<aoi>_<half>``, ``block_id`` on the 20 degree
  rule, no Sentinel-2 (``s2_empty``), and AlphaEarth read from Source
  Cooperative at the pixel centre (``aef_points_sourcecoop.py``, parity-checked).

    $G src/build_hard_negatives.py --tif <map>_nature4.tif --aoi cov_p0026 --half west

**Polygons** (``--polygons file.gpkg``): areas the user has marked on a map,
each with a ``label`` column holding the nine-class transition the pixels really
are -- e.g. ``Nature -> Nature`` round a sand bank read as loss, or ``Nature ->
Artificial`` round a small change the map missed. Inside a polygon labelled
stable, only the pixels the four-class map gets wrong are sampled (for ``Nature
-> Nature``: change and Other; those are the errors);
inside one labelled change, every pixel is. Same thinning, cell ``--poly-cell``
(default 20 m: marked areas are small).

    $G src/build_hard_negatives.py --tif <map>_nature4.tif --aoi cov_p0070 \
        --polygons marks_p0070.gpkg

**Cells** (``--cells errapp_cells_*.csv``): the cells file the error-marking viewer
(``errapp/``) exports -- one row per marked 10 m cell, carrying the true nine-class
transition (``label``), the model's nine-class code at that cell and the cell's
``error_type`` (``error_types.py``). No ``--tif``: the model's read is in the file, and it
is judged at **nine** classes, so ``Artificial -> Artificial`` read as ``Cropland ->
Cropland`` is kept, which the four-class polygon path cannot see. By default only cells
whose type is not ``correct`` are kept (``--keep-correct`` keeps all); a mark whose
``mark_error_type_override`` is set is judged by the override instead. Thinning is the
polygon path's rule, per mark, on the cells' UTM x/y (``--poly-cell``, default 20 m).

    $G src/build_hard_negatives.py --cells errapp_cells_20261125.csv --aoi cov_p0026
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

from project_paths import project_data_dir

OUT = project_data_dir("external") / "hard_negatives"
LOSS = 0  # four-class code of "Nature loss" (sorted class list; .qml checked)


def block_id(lon: float, lat: float) -> str:
    x, y = math.floor(lon / 20) * 20, math.floor(lat / 20) * 20
    return f"x{x:+07.1f}_y{y:+06.1f}".replace("x+", "x+").replace("y+", "y+")


def sample(tif: Path, half: str, cell: float, seed: int, codes=(LOSS,)) -> pd.DataFrame:
    with rasterio.open(tif) as src:
        a = src.read(1)
        T, crs = src.transform, src.crs
    qml = tif.with_suffix(".qml").read_text()
    assert 'value="0"' in qml and "Nature loss" in qml.split('value="0"')[1][:200], \
        "code 0 is not Nature loss in this map's .qml"
    r, c = np.nonzero(np.isin(a, codes))
    if half != "all":
        mid = np.median(c)     # the loss pixels' own median column, not the patch's
        keep = c < mid if half == "west" else c >= mid
        r, c = r[keep], c[keep]
    x = T.c + (c + 0.5) * T.a
    y = T.f + (r + 0.5) * T.e
    rng = np.random.default_rng(seed)
    key = (np.floor(x / cell).astype(np.int64) * 1_000_003 + np.floor(y / cell).astype(np.int64))
    order = rng.permutation(len(key))
    _, first = np.unique(key[order], return_index=True)
    pick = order[first]
    lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(x[pick], y[pick])
    return pd.DataFrame({"lon": lon, "lat": lat, "row": r[pick], "col": c[pick]})


LC = {"Nature": "Nature - other", "Cropland": "Cropland", "Artificial": "Artificial"}


def sample_polygons(tif: Path, polys: Path, cell: float, seed: int) -> pd.DataFrame:
    import geopandas as gpd
    from rasterio.features import rasterize
    with rasterio.open(tif) as src:
        a = src.read(1)
        T, crs = src.transform, src.crs
    g = gpd.read_file(polys).to_crs(crs)
    assert "label" in g, "polygons need a `label` column (nine-class transition)"
    rng = np.random.default_rng(seed)
    out = []
    for i, row in g.reset_index(drop=True).iterrows():
        m = rasterize([(row.geometry, 1)], out_shape=a.shape, transform=T, fill=0).astype(bool)
        a0, b0 = row["label"].split(" -> ")
        if a0 == b0:
            # stable truth: sample only where the four-class map disagrees with it
            # -- for Nature -> Nature that is change AND Other (a river bed read as
            # no Nature is code 3, which ``a <= 1`` missed); for a stable
            # non-Nature label it is everything but Other
            m &= (a != 2) if a0 == "Nature" else (a != 3)
            m &= a != 255
        r, c = np.nonzero(m)
        x = T.c + (c + 0.5) * T.a
        y = T.f + (r + 0.5) * T.e
        key = np.floor(x / cell).astype(np.int64) * 1_000_003 + np.floor(y / cell).astype(np.int64)
        order = rng.permutation(len(key))
        _, first = np.unique(key[order], return_index=True)
        pick = order[first]
        lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(x[pick], y[pick])
        out.append(pd.DataFrame({"lon": lon, "lat": lat, "row": r[pick], "col": c[pick],
                                 "label": row["label"], "poly": i}))
        print(f"  polygon {i} ({row['label']}): {m.sum()} px -> {len(pick)} points")
    return pd.concat(out, ignore_index=True)


def sample_cells(cells: Path, cell: float, seed: int, keep_correct: bool = False) -> pd.DataFrame:
    """Rows from an errapp cells CSV; same keyed-random thinning as ``sample_polygons``, per mark.

    Returns the polygon path's columns (lon, lat, row, col, label, poly); ``row``/``col`` are the
    marked cell's index in its tile, ``poly`` the mark's position in the file."""
    from error_types import CORRECT
    df = pd.read_csv(cells, dtype={"mark_id": str, "tile_id": str, "mark_error_type_override": str})
    need = {"mark_id", "epsg", "col", "row", "x", "y", "label", "error_type"}
    assert need <= set(df.columns), f"not an errapp cells file: missing {sorted(need - set(df.columns))}"
    if "mark_error_type_override" in df:
        ovr = df["mark_error_type_override"].fillna("").to_numpy(dtype=object)
        eff = np.where(ovr != "", ovr, df["error_type"].to_numpy(dtype=object))
    else:
        eff = df["error_type"].to_numpy(dtype=object)
    keep = np.ones(len(df), bool) if keep_correct else (eff != CORRECT)
    rng = np.random.default_rng(seed)
    out = []
    for i, (mid, g) in enumerate(df.groupby("mark_id", sort=False)):
        assert g["epsg"].nunique() == 1 and g["label"].nunique() == 1, f"mark {mid}: one tile, one label"
        sel = g[keep[g.index]]
        x, y = sel["x"].to_numpy(float), sel["y"].to_numpy(float)
        key = np.floor(x / cell).astype(np.int64) * 1_000_003 + np.floor(y / cell).astype(np.int64)
        order = rng.permutation(len(key))
        _, first = np.unique(key[order], return_index=True)
        pick = order[first]
        lon, lat = Transformer.from_crs(int(g["epsg"].iloc[0]), 4326, always_xy=True).transform(x[pick], y[pick])
        out.append(pd.DataFrame({"lon": lon, "lat": lat, "row": sel["row"].to_numpy()[pick],
                                 "col": sel["col"].to_numpy()[pick], "label": g["label"].iloc[0], "poly": i}))
        print(f"  mark {mid} ({g['label'].iloc[0]}): {len(g)} cells, {len(sel)} kept -> {len(pick)} points")
    if not out:
        return pd.DataFrame({"lon": [], "lat": [], "row": [], "col": [], "label": [], "poly": []})
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tif", type=Path)
    ap.add_argument("--aoi")
    ap.add_argument("--half", choices=["west", "east", "all"], default="all")
    ap.add_argument("--cell", type=float, default=150.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--polygons", type=Path, help="marked areas with a `label` column")
    ap.add_argument("--poly-cell", type=float, default=20.0)
    ap.add_argument("--codes", default="0",
                    help="four-class codes judged false, comma-separated (0 loss, 1 gain, "
                         "3 other); 0,1,3 = the whole patch is stable Nature")
    ap.add_argument("--cells", type=Path, help="errapp cells CSV (marked 10 m cells, nine-class judged); "
                                               "needs no --tif")
    ap.add_argument("--keep-correct", action="store_true",
                    help="with --cells: also keep cells whose model read is already right")
    args = ap.parse_args()
    if args.cells is None:       # the existing paths keep their two required arguments (and argparse's message)
        missing = [f"--{n}" for n in ("tif", "aoi") if getattr(args, n) is None]
        if missing:
            ap.error("the following arguments are required: " + ", ".join(missing))
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cells:
        aoi = args.aoi or "errapp"
        tag = f"{aoi}_{args.cells.stem}"
        pts = sample_cells(args.cells, args.poly_cell, args.seed, args.keep_correct)
    elif args.polygons:
        tag = f"{args.aoi}_{args.polygons.stem}"
        pts = sample_polygons(args.tif, args.polygons, args.poly_cell, args.seed)
    else:
        codes = tuple(int(c) for c in args.codes.split(","))
        tag = f"{args.aoi}_{args.half}" + ("" if codes == (LOSS,) else "_c" + "".join(map(str, codes)))
        pts = sample(args.tif, args.half, args.cell, args.seed, codes)
        pts["label"] = "Nature -> Nature"
    pts.insert(0, "pid", [f"hn_{tag}_{i:05d}" for i in range(len(pts))])
    pcsv = OUT / f"points_{tag}.csv"
    pts.to_csv(pcsv, index=False)
    print(f"{len(pts)} points ({args.cell:.0f} m thinning) -> {pcsv}", flush=True)
    raw = OUT / f"aef_raw_{tag}.parquet"
    if not raw.exists():
        subprocess.run([sys.executable, str(Path(__file__).with_name("aef_points_sourcecoop.py")),
                        "--points", str(pcsv), "--output", str(raw)], check=True)
    e = pd.read_parquet(raw)
    e = e.rename(columns={"pid": "PLOTID"})
    lab = pts.set_index("pid")["label"].reindex(e["PLOTID"]).to_numpy()
    e["label"] = lab
    e["lc_2018"] = [LC[l.split(" -> ")[0]] for l in lab]
    e["lc_2024"] = [LC[l.split(" -> ")[1]] for l in lab]
    e["source"] = f"hardneg_{tag}"
    e["block_id"] = [block_id(lo, la) for lo, la in zip(e["lon"], e["lat"])]
    for t in ("tier_all", "tier_insitu", "tier_strict", "tier_cop"):
        e[t] = False
    acols = [c for c in e.columns if c[:1] == "A" and c[1:3].isdigit()]
    n0 = len(e)
    e = e.dropna(subset=acols)
    out = OUT / f"aef_hardneg_{tag}.parquet"
    e.to_parquet(out)
    print(f"wrote {out}: {len(e)} rows ({n0 - len(e)} without AlphaEarth)")


if __name__ == "__main__":
    main()
