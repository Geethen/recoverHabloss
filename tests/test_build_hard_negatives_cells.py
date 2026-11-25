"""``build_hard_negatives.py --cells``: the errapp cells path, and a guard that the old paths did not move.

* selection: only cells whose nine-class ``error_type`` is not ``correct`` (``--keep-correct`` keeps all);
  ``Artificial -> Artificial`` read as ``Cropland -> Cropland`` is kept (the four-class polygon path cannot see it);
  a mark's ``mark_error_type_override`` is judged instead of the per-cell type
* thinning: the polygon path's keyed-random rule on UTM x/y per mark, with the same seed handling -- so a mark that is a
  rectangle of cells gives exactly the rows ``sample_polygons`` gives for that rectangle
* ``--tif`` is not needed with ``--cells``; the old paths still need it (and say so the way argparse did)
* ``sample`` / ``sample_polygons`` return bit-identical output to the version before ``--cells`` existed
* (network, skipped offline) the AlphaEarth read at the cell centres and the parquet it ends in"""
from __future__ import annotations

import hashlib
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

rasterio = pytest.importorskip("rasterio")
gpd = pytest.importorskip("geopandas")
from pyproj import Transformer  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402
from shapely.geometry import box  # noqa: E402

import build_hard_negatives as B  # noqa: E402
from error_types import error_type  # noqa: E402

NAMES9 = ["Artificial -> Artificial", "Artificial -> Cropland", "Artificial -> Nature", "Cropland -> Artificial",
          "Cropland -> Cropland", "Cropland -> Nature", "Nature -> Artificial", "Nature -> Cropland", "Nature -> Nature"]
EPSG, X0, Y1 = 32612, 418080.0, 3768320.0            # a tile's NW corner (cov_p0026's neighbourhood)
CSV_COLS = ["mark_id", "tile_id", "patch_id", "epsg", "col", "row", "x", "y", "lon", "lat", "label", "model9", "model4"] + \
           [f"p9_{k}" for k in range(9)] + ["error_type", "mark_error_type", "mark_error_type_override", "tool", "created_at",
                                            "model", "model_sha256", "precision", "label_code", "model9_name", "model4_name"]


def _marks_csv(path: Path, specs) -> pd.DataFrame:
    """specs: (mark_id, label, [(col0,row0,col1,row1,model_name)], override). One row per cell, row-major."""
    rows = []
    for mid, label, rects, override in specs:
        cells = []
        for c0, r0, c1, r1, model in rects:
            cells += [(c, r, model) for r in range(r0, r1) for c in range(c0, c1)]
        cells.sort(key=lambda t: (t[1], t[0]))
        et = [error_type(m, label) for _, _, m in cells]
        for (c, r, m), e in zip(cells, et):
            rows.append({"mark_id": mid, "tile_id": "T", "patch_id": "p", "epsg": EPSG, "col": c, "row": r,
                         "x": X0 + 10 * (c + .5), "y": Y1 - 10 * (r + .5), "lon": 0.0, "lat": 0.0, "label": label,
                         "model9": NAMES9.index(m), "model4": 2, **{f"p9_{k}": 0 for k in range(9)}, "error_type": e,
                         "mark_error_type": "x", "mark_error_type_override": override, "tool": "polygon",
                         "created_at": "2026-11-25T12:00:00.000Z", "model": "W1ac25", "model_sha256": "abc", "precision": "fp16",
                         "label_code": NAMES9.index(label), "model9_name": m, "model4_name": "Stable Nature"})
    df = pd.DataFrame(rows, columns=CSV_COLS)
    df.to_csv(path, index=False)
    return df


@pytest.fixture()
def cells(tmp_path):
    p = tmp_path / "cells.csv"
    df = _marks_csv(p, [
        # A->A truth read as C->C: wrong_stable_class, must be kept (the 4-class path cannot see it)
        ("m_aa", "Artificial -> Artificial", [(100, 100, 140, 140, "Cropland -> Cropland")], None),
        # half right, half a false change
        ("m_nn", "Nature -> Nature", [(200, 200, 220, 220, "Nature -> Nature"), (220, 200, 240, 220, "Nature -> Artificial")], None),
        # missed change
        ("m_na", "Nature -> Artificial", [(300, 300, 330, 330, "Nature -> Nature")], None),
        # all correct per cell, but the user overrode the mark to missed_change: judged by the override
        ("m_ovr_keep", "Cropland -> Cropland", [(400, 400, 410, 410, "Cropland -> Cropland")], "missed_change"),
        # wrong per cell, but the user overrode the mark to correct: dropped
        ("m_ovr_drop", "Cropland -> Cropland", [(500, 500, 510, 510, "Nature -> Nature")], "correct"),
        # an entirely correct mark
        ("m_ok", "Nature -> Nature", [(600, 600, 610, 610, "Nature -> Nature")], None),
    ])
    return p, df


def test_selection_drops_correct_by_default_and_keeps_wrong_stable_class(cells, capsys):
    p, df = cells
    pts = B.sample_cells(p, 20.0, 0)
    marks = pts.groupby("poly").size()
    order = list(dict.fromkeys(df.mark_id))                                      # polygon index = order in the file
    got = {order[i]: n for i, n in marks.items()}
    assert "m_aa" in got and got["m_aa"] > 0, "A->A read as C->C must be kept"
    assert "m_na" in got and "m_ovr_keep" in got
    assert "m_ok" not in got and "m_ovr_drop" not in got, got
    # in m_nn only the 20 x 20 block of false change (cols 220-239) can be sampled
    nn = pts[pts.poly == order.index("m_nn")]
    assert len(nn) > 0 and nn.col.between(220, 239).all() and nn.row.between(200, 219).all()
    assert (pts[pts.poly == order.index("m_aa")].label == "Artificial -> Artificial").all()
    out = B.sample_cells(p, 20.0, 0, keep_correct=True)
    assert set(out.poly) == set(range(len(order)))
    nn2 = out[out.poly == order.index("m_nn")]
    assert nn2.col.min() < 220, "--keep-correct keeps the cells the model already read right"


def test_thinning_is_one_cell_per_grid_square_and_deterministic(cells):
    p, df = cells
    pts = B.sample_cells(p, 20.0, 0)
    order = list(dict.fromkeys(df.mark_id))
    for i, m in enumerate(order):
        sel = pts[pts.poly == i]
        if not len(sel):
            continue
        x, y = X0 + 10 * (sel.col + .5), Y1 - 10 * (sel.row + .5)
        key = (np.floor(x / 20).astype(np.int64), np.floor(y / 20).astype(np.int64))
        assert len(set(zip(*key))) == len(sel), f"{m}: two points in one 20 m square"
    # the m_na mark is 30 x 30 cells = 300 m: x/y fall in 16 x 16 squares at most
    na = pts[pts.poly == order.index("m_na")]
    assert 14 * 14 <= len(na) <= 16 * 16
    pd.testing.assert_frame_equal(pts, B.sample_cells(p, 20.0, 0))               # same seed, same rows
    other = B.sample_cells(p, 20.0, 1)
    assert not other[["row", "col"]].equals(pts[["row", "col"]]), "another seed picks other cells"
    # a coarser grid thins harder; lon/lat are the cell centres
    assert len(B.sample_cells(p, 100.0, 0)) < len(pts)
    tr = Transformer.from_crs(EPSG, 4326, always_xy=True)
    lon, lat = tr.transform(X0 + 10 * (pts.col + .5), Y1 - 10 * (pts.row + .5))
    assert np.allclose(pts.lon, lon, atol=1e-12) and np.allclose(pts.lat, lat, atol=1e-12)
    assert list(pts.columns) == ["lon", "lat", "row", "col", "label", "poly"]


def _synthetic_map(tmp: Path):
    rng = np.random.default_rng(7)
    a = rng.integers(0, 4, size=(60, 80)).astype("uint8")
    a[:5, :5] = 255
    tif = tmp / "map_nature4.tif"
    T = from_origin(418000.0, 3700000.0, 10.0, 10.0)
    with rasterio.open(tif, "w", driver="GTiff", height=60, width=80, count=1, dtype="uint8", crs="EPSG:32612", transform=T) as d:
        d.write(a, 1)
    tif.with_suffix(".qml").write_text('<qgis><item value="0" label="Nature loss"/></qgis>')
    g = gpd.GeoDataFrame({"label": ["Nature -> Nature", "Nature -> Artificial", "Cropland -> Cropland"]},
                         geometry=[box(418050, 3699500, 418400, 3699900), box(418400, 3699300, 418700, 3699700),
                                   box(418100, 3699100, 418500, 3699350)], crs="EPSG:32612")
    gp = tmp / "marks.gpkg"
    g.to_file(gp, driver="GPKG")
    return tif, gp


def test_cells_rows_equal_the_polygon_paths_rows_for_the_same_rectangle(tmp_path):
    """The rule is shared: a Nature -> Artificial polygon over a rectangle of a raster and a mark of exactly those cells
    (same row-major order) draw the same points with the same seed."""
    tif, gp = _synthetic_map(tmp_path)
    ref = B.sample_polygons(tif, gp, 20.0, 3)
    p = ref[ref.poly == 1]                                                         # the change-labelled rectangle: every pixel
    with rasterio.open(tif) as src:
        T = src.transform
    # rebuild that rectangle as a mark: the same pixels, a tile whose NW corner is the raster's
    r, c = p.row.to_numpy(), p.col.to_numpy()
    from rasterio.features import rasterize
    m = rasterize([(g, 1) for g in gpd.read_file(gp).to_crs("EPSG:32612").geometry[1:2]], out_shape=(60, 80), transform=T, fill=0).astype(bool)
    rr, cc = np.nonzero(m)
    x, y = T.c + (cc + .5) * 10, T.f - (rr + .5) * 10
    df = pd.DataFrame({"mark_id": "poly1", "tile_id": "T", "epsg": EPSG, "col": cc, "row": rr, "x": x, "y": y,
                       "label": "Nature -> Artificial", "error_type": "missed_change"})
    csv = tmp_path / "rect.csv"
    df.to_csv(csv, index=False)
    # the polygon path used one rng across polygons: polygon 1's draw follows polygon 0's permutation. Reproduce with a
    # preceding mark of the same size as polygon 0's sampled pixel set, so the generator state matches.
    first = ref[ref.poly == 0]
    assert len(first) > 0
    with rasterio.open(tif) as src:
        a = src.read(1)
    m0 = rasterize([(g, 1) for g in gpd.read_file(gp).to_crs("EPSG:32612").geometry[:1]], out_shape=(60, 80), transform=T, fill=0).astype(bool)
    m0 &= (a != 2) & (a != 255)
    r0, c0 = np.nonzero(m0)
    df0 = pd.DataFrame({"mark_id": "poly0", "tile_id": "T", "epsg": EPSG, "col": c0, "row": r0, "x": T.c + (c0 + .5) * 10,
                        "y": T.f - (r0 + .5) * 10, "label": "Nature -> Nature", "error_type": "false_change"})
    both = pd.concat([df0, df]).reset_index(drop=True)
    both.to_csv(csv, index=False)
    got = B.sample_cells(csv, 20.0, 3)
    pd.testing.assert_frame_equal(got.reset_index(drop=True), ref[ref.poly.isin([0, 1])].reset_index(drop=True), check_dtype=False)


GOLDEN_SAMPLE = "54dc7ca3b7e1449ae8fe204a1d75f0775c2c8cc0936b780022c22337edcfe50f"
GOLDEN_POLYGONS = "233dc3054455ad986f8372ee6f48fa6fe3f620e1f8e20808b160bd190f1653a6"


def test_existing_paths_are_unchanged(tmp_path):
    """Hashes of the rows ``sample`` (--tif) and ``sample_polygons`` (--polygons) returned before --cells existed."""
    tif, gp = _synthetic_map(tmp_path)
    s = B.sample(tif, "west", 150.0, 0)
    p = B.sample_polygons(tif, gp, 20.0, 0)
    assert (len(s), len(p)) == (20, 584)
    assert hashlib.sha256(s.to_csv(index=False).encode()).hexdigest() == GOLDEN_SAMPLE
    assert hashlib.sha256(p.to_csv(index=False).encode()).hexdigest() == GOLDEN_POLYGONS


def test_cli_cells_needs_no_tif_but_the_old_paths_still_do(cells, tmp_path, monkeypatch, capsys):
    p, _ = cells
    monkeypatch.setattr(B, "OUT", tmp_path / "out")
    seen = {}

    def fake_run(cmd, check):                           # stop where the network read starts
        seen["cmd"] = cmd
        raise RuntimeError("stop before the network")
    monkeypatch.setattr(B.subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["bhn", "--cells", str(p), "--aoi", "cov_p0026"])
    with pytest.raises(RuntimeError, match="stop before"):
        B.main()
    pcsv = tmp_path / "out" / "points_cov_p0026_cells.csv"
    pts = pd.read_csv(pcsv)
    assert list(pts.columns) == ["pid", "lon", "lat", "row", "col", "label", "poly"]
    assert pts.pid.iloc[0] == "hn_cov_p0026_cells_00000" and len(pts) > 0
    assert "--points" in seen["cmd"]
    # --aoi is optional with --cells
    monkeypatch.setattr(sys, "argv", ["bhn", "--cells", str(p)])
    with pytest.raises(RuntimeError, match="stop before"):
        B.main()
    assert (tmp_path / "out" / "points_errapp_cells.csv").exists()
    # the old paths: --tif and --aoi are still required, with argparse's own wording
    monkeypatch.setattr(sys, "argv", ["bhn"])
    with pytest.raises(SystemExit) as e:
        B.main()
    assert e.value.code == 2
    assert "the following arguments are required: --tif, --aoi" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["bhn", "--aoi", "x"])
    with pytest.raises(SystemExit):
        B.main()
    assert "the following arguments are required: --tif" in capsys.readouterr().err


def _online() -> bool:
    try:
        socket.create_connection(("data.source.coop", 443), 4).close()
        return True
    except OSError:
        return False


@pytest.mark.network
@pytest.mark.skipif(not _online(), reason="offline: the AlphaEarth read from Source Cooperative needs the network")
def test_network_end_to_end_rows_have_the_polygon_paths_format(cells, tmp_path, monkeypatch):
    """A few cells of the A->A-read-as-C->C mark go through the real AlphaEarth read and end in the same parquet format."""
    p, _ = cells
    monkeypatch.setattr(B, "OUT", tmp_path / "out")
    sub = tmp_path / "few.csv"
    df = pd.read_csv(p)
    df = df[df.mark_id == "m_aa"]
    df.to_csv(sub, index=False)
    monkeypatch.setattr(sys, "argv", ["bhn", "--cells", str(sub), "--aoi", "cov_p0026", "--poly-cell", "300"])
    B.main()
    out = pd.read_parquet(tmp_path / "out" / "aef_hardneg_cov_p0026_few.parquet")
    assert len(out) >= 1
    assert set(out["label"]) == {"Artificial -> Artificial"} and set(out["lc_2018"]) == {"Artificial"} == set(out["lc_2024"])
    assert (out["source"] == "hardneg_cov_p0026_few").all() and out["block_id"].str.startswith("x").all()
    assert not out["tier_all"].any()
    acols = [c for c in out.columns if c[:1] == "A" and c[1:3].isdigit()]
    assert len(acols) >= 64 and not out[acols].isna().any().any()
