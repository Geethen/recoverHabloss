"""mosaic.py: tiles -> one raster per product, with the sharpen seams repaired.

Six abutting tiles are written by the real nature4 writer (palette at creation,
the edge band of the margin); the joined ``*_sharp`` products must equal a
``--sharpen`` decode of the whole region as ONE raster, which is what a tile
run would give if it had no tile edges."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from affine import Affine
from odc.geo.geobox import GeoBox

from inferenceengine.grid import Window
from inferenceengine.mosaic import build_mosaic, find_tiles, zone_epsg
from inferenceengine.nature4 import (
    EDGE_BAND,
    Nature4Writer,
    sharpen_codes,
    sharpened_margin,
)

FINE = ["Artificial -> Artificial", "Artificial -> Cropland", "Artificial -> Nature",
        "Cropland -> Artificial", "Cropland -> Cropland", "Cropland -> Nature",
        "Nature -> Artificial", "Nature -> Cropland", "Nature -> Nature"]
LEVEL = ["loss", "gain", "stable", "other"]
MERGED = ["Nature loss", "Nature gain", "Stable Nature", "Other (no Nature)"]
IA, INN, STABLE, OTHER = 0, 8, 2, 3
CODES = (IA, INN, OTHER, STABLE)
TH, TW, NR, NC = 48, 56, 2, 3          # tile size (deliberately odd), tile grid
H, W = TH * NR, TW * NC
X0, Y0 = 500000, 6600000
SUFFIX = "nature4_TEST"


def ens(alpha=1.0):
    return SimpleNamespace(merged_classes=MERGED, fine_classes=FINE, sharpen=alpha,
                           ia=IA, inn=INN, level=LEVEL)


@pytest.fixture(scope="module")
def region():
    rng = np.random.default_rng(7)
    d = (rng.normal(0, 0.3, (H, W))).astype("float32")
    valid = rng.random((H, W)) > 0.05
    c9 = np.where(rng.random((H, W)) < 0.7, rng.choice([IA, INN], (H, W)),
                  rng.integers(1, 8, (H, W))).astype("uint8")
    c4 = np.where(c9 == IA, OTHER, np.where(c9 == INN, STABLE,
                                            rng.integers(0, 2, (H, W)))).astype("uint8")
    ch = rng.integers(0, 2, (H, W)).astype("uint8")
    return dict(d=d, valid=valid, c9=c9, c4=c4, ch=ch)


def write_tiles(out_dir, r, edge_margin=True):
    for i in range(NR):
        for j in range(NC):
            gb = GeoBox((TH, TW), Affine(10, 0, X0 + j * TW * 10, 0, -10, Y0 - i * TH * 10),
                        "EPSG:32632")
            w = Nature4Writer(out_dir / "32N", f"32N_t{i}{j}-0-0_{SUFFIX}", gb, ens(),
                              tags={"run": "test"}, cog=True, skip_empty=True,
                              edge_margin=edge_margin)
            sl = (slice(i * TH, (i + 1) * TH), slice(j * TW, (j + 1) * TW))
            # two windows per tile, so the margin scratch is written in pieces
            for r0, h in ((0, TH // 2), (TH // 2, TH - TH // 2)):
                ss = (slice(sl[0].start + r0, sl[0].start + r0 + h), sl[1])
                f = lambda a, ss=ss: a[ss].reshape(-1)
                w.write(Window(r0, 0, h, TW), f(r["c4"]), f(r["c9"]), f(r["ch"]),
                        f(r["valid"]), margin=f(r["d"]))
            w.close()


def reference(r, alpha=1.0):
    s = sharpened_margin(np.where(r["valid"], r["d"], 0.0), alpha)
    c9 = np.where(r["valid"], r["c9"], 255).astype("uint8")
    c4 = np.where(r["valid"], r["c4"], 255).astype("uint8")
    return sharpen_codes(s, c9, c4, CODES), c4, c9


def read_on_region(path):
    with rasterio.open(path) as ds:
        a = ds.read(1)
        c0 = round((X0 - ds.transform.c) / 10)
        r0 = round((ds.transform.f - Y0) / 10)
        assert (r0, c0) == (0, 0) and a.shape == (H, W), (r0, c0, a.shape)
        return a, ds.colormap(1)


def per_tile(out_dir, layer):
    a = np.zeros((H, W), "uint8")
    for i in range(NR):
        for j in range(NC):
            with rasterio.open(out_dir / "32N" / f"32N_t{i}{j}-0-0_{SUFFIX}_{layer}.tif") as ds:
                a[i * TH:(i + 1) * TH, j * TW:(j + 1) * TW] = ds.read(1)
    return a


@pytest.fixture(scope="module")
def built(tmp_path_factory, region):
    out = tmp_path_factory.mktemp("run")
    write_tiles(out, region)
    rec = build_mosaic(out, "t", crs="EPSG:32632", jobs=1)
    return out, rec


def test_writer_sets_palette_without_gdal_error(tmp_path, region, capfd):
    write_tiles(tmp_path, region)
    err = capfd.readouterr().err
    assert "PhotometricInterpretation" not in err, err
    for lay in ("merged2", "coarse3", "change", "merged2_sharp", "coarse3_sharp"):
        with rasterio.open(tmp_path / "32N" / f"32N_t00-0-0_{SUFFIX}_{lay}.tif") as ds:
            assert ds.colorinterp[0].name == "palette"
            assert ds.tags()["run"] == "test"


def test_edge_band_file(built, region):
    out, _ = built
    with rasterio.open(out / "32N" / f"32N_t01-0-0_{SUFFIX}_margin_edge.tif") as ds:
        e = ds.read(1)
        assert ds.tags()["edge_band"] == str(EDGE_BAND)
    d = np.where(region["valid"], region["d"], 0.0)[0:TH, TW:2 * TW]
    band = np.zeros((TH, TW), bool)
    band[:EDGE_BAND] = band[-EDGE_BAND:] = True
    band[:, :EDGE_BAND] = band[:, -EDGE_BAND:] = True
    np.testing.assert_array_equal(e[band], d[band])       # exact float32 copy
    assert np.isnan(e[~band]).all()


def test_per_tile_decode_has_seams(built, region):
    """The premise: without the repair the tiles disagree with the whole-region
    decode, and only within SHARP_HALO px of an inner tile edge."""
    out, _ = built
    (ref4, ref9), _, _ = reference(region)
    t9 = per_tile(out, "coarse3_sharp")
    bad = t9 != ref9
    assert bad.any()
    rows, cols = np.nonzero(bad)
    dr = np.minimum(rows % TH, TH - 1 - rows % TH)
    dc = np.minimum(cols % TW, TW - 1 - cols % TW)
    assert (np.minimum(dr, dc) < 2).all()


def test_mosaic_equals_whole_region_decode(built, region):
    out, rec = built
    (ref4, ref9), c4, c9 = reference(region)
    m4, cm4 = read_on_region(out / "mosaic" / "t_4class.tif")
    m9, _ = read_on_region(out / "mosaic" / "t_9class.tif")
    # pixels within 2 px of the REGION edge have no neighbour on one side: a
    # single raster reflects there, the repair leaves the per-tile decode
    inner = np.zeros((H, W), bool)
    inner[2:-2, 2:-2] = True
    np.testing.assert_array_equal(m9[inner], ref9[inner])
    np.testing.assert_array_equal(m4[inner], ref4[inner])
    # unsharpened and change layers are the tiles, untouched
    np.testing.assert_array_equal(read_on_region(out / "mosaic" / "t_9class_unsharpened.tif")[0], c9)
    np.testing.assert_array_equal(read_on_region(out / "mosaic" / "t_4class_unsharpened.tif")[0], c4)
    ch = np.where(region["valid"], region["ch"], 255)
    np.testing.assert_array_equal(read_on_region(out / "mosaic" / "t_change_gate.tif")[0], ch)
    assert cm4[STABLE][:3] != (120, 120, 120)              # nature4 palette carried
    z = rec["seams"]["32N"]
    assert z["tiles_with_edge_band"] == z["tiles"] == NR * NC
    assert z["changed_px_9class"] > 0
    assert (out / "mosaic" / "t_9class.qml").exists()
    j = json.loads((out / "mosaic" / "t_mosaic.json").read_text())
    px = next(p for p in j["products"] if p["file"] == "t_9class.tif")["pixels"]
    assert sum(px.values()) == int(region["valid"].sum())
    assert not (out / "mosaic" / "_work_t").exists()


def test_tiles_without_edge_band_keep_their_decode(tmp_path, region):
    """A run written before the repair still joins; its sharp layers are the tiles'."""
    write_tiles(tmp_path, region, edge_margin=False)
    rec = build_mosaic(tmp_path, "t", crs="EPSG:32632", jobs=1, stats=False)
    assert rec["seams"]["32N"]["tiles_with_edge_band"] == 0
    np.testing.assert_array_equal(read_on_region(tmp_path / "mosaic" / "t_9class.tif")[0],
                                  per_tile(tmp_path, "coarse3_sharp"))


def test_find_tiles_filters(built):
    out, _ = built
    suf, z = find_tiles(out)
    assert suf == SUFFIX and len(z["32N"]) == NR * NC
    _, z = find_tiles(out, stems={"32N_t00-0-0"})
    assert len(z["32N"]) == 1
    with pytest.raises(SystemExit):
        find_tiles(out, suffix="other")
    assert zone_epsg("33N") == 32633 and zone_epsg("19S") == 32719


def test_mixed_or_missing_layers_refused(tmp_path, region):
    """A tile without its sharp layer must stop the join, not degrade it."""
    write_tiles(tmp_path, region)
    (tmp_path / "32N" / f"32N_t11-0-0_{SUFFIX}_coarse3_sharp.tif").unlink()
    with pytest.raises(SystemExit, match="lack"):
        build_mosaic(tmp_path, "t", crs="EPSG:32632", jobs=1, stats=False)
    assert not list((tmp_path / "mosaic").glob("*.tif"))


def test_edge_windows_cover_the_ring_once():
    from inferenceengine.mosaic import _edge_windows
    a = np.zeros((40, 50), int)
    for r, c, h, w in _edge_windows(0, 0, 40, 50, 2):
        a[r:r + h, c:c + w] += 1
    ring = np.ones((40, 50), bool)
    ring[2:-2, 2:-2] = False
    assert (a[ring] == 1).all() and (a[~ring] == 0).all()


def test_crs_must_be_metric(built):
    out, _ = built
    with pytest.raises(SystemExit, match="metres"):
        build_mosaic(out, "geo", crs="EPSG:4326", jobs=1, stats=False)


def test_region_loader(tmp_path):
    import geopandas as gpd
    from shapely.geometry import LineString, box

    from inferenceengine.tiles import is_region_file, load_region
    poly = gpd.GeoDataFrame(geometry=[box(5, 60, 6, 61), box(5.5, 60.5, 7, 62)], crs=4326)
    poly.to_parquet(tmp_path / "r.parquet")
    g = load_region(tmp_path / "r.parquet")
    assert g.is_valid and abs(g.area - (1 + 1.5 * 1.5 - 0.25)) < 1e-9
    gpd.GeoDataFrame(geometry=[LineString([(5, 60), (6, 61)])], crs=4326).to_file(tmp_path / "l.gpkg")
    with pytest.raises(SystemExit, match="polygons"):
        load_region(tmp_path / "l.gpkg")
    assert is_region_file("typo.gpkg")
    with pytest.raises(SystemExit, match="not found"):
        load_region(tmp_path / "typo.gpkg")


def test_clip_to_boundary(built, tmp_path):
    """A cutline in another CRS: pixels outside it are nodata, inside untouched."""
    import geopandas as gpd
    from shapely.geometry import box
    out, _ = built
    half = box(X0, Y0 - H * 10, X0 + W * 5, Y0)          # western half of the region
    gpd.GeoDataFrame(geometry=[half], crs=32632).to_crs(4326).to_file(tmp_path / "c.gpkg")
    build_mosaic(out, "clip", crs="EPSG:32632", clip=tmp_path / "c.gpkg", jobs=1,
                 stats=False, simplify_m=0)
    with rasterio.open(out / "mosaic" / "clip_9class_unsharpened.tif") as ds:
        a = ds.read(1)
        assert abs(ds.transform.c - X0) < 1 and a.shape[1] <= W // 2 + 1


def test_batches_fit_the_scratch_disk():
    from inferenceengine.mosaic import batches
    assert batches("abcd", lambda _: 1, 10) == [list("abcd")]
    assert batches("abcd", lambda _: 4, 10) == [["a", "b"], ["c", "d"]]
    assert batches("ab", lambda _: 99, 10) == [["a"], ["b"]]          # never stuck
