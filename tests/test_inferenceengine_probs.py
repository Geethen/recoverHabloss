"""Offline tests for the probability layers of ``inferenceengine.writer.ClassMapWriter``."""
from __future__ import annotations

import numpy as np
import pytest
import rasterio
from affine import Affine
from odc.geo.geobox import GeoBox

from inferenceengine.grid import Window
from inferenceengine.writer import ClassMapWriter

H, W = 700, 900
FINE = ["Artificial -> Artificial", "Artificial -> Cropland", "Artificial -> Nature",
        "Cropland -> Artificial", "Cropland -> Cropland", "Cropland -> Nature",
        "Nature -> Artificial", "Nature -> Cropland", "Nature -> Nature"]
MERGED = ["Artificial -> Artificial", "Artificial -> Vegetation",
          "Vegetation -> Artificial", "Vegetation -> Vegetation"]
_g = {0: 0, 1: 1, 2: 1, 3: 2, 4: 3, 5: 3, 6: 2, 7: 3, 8: 3}
GROUP = np.zeros((9, 4), np.int64)
for _i, _j in _g.items():
    GROUP[_i, _j] = 1
# deliberately not 512-aligned
WINDOWS = [(0, 0, 300, 437), (0, 437, 300, 463), (300, 0, 400, 437), (300, 437, 400, 463)]


def geobox():
    return GeoBox((H, W), Affine(10, 0, 500000, 0, -10, 6600000), "EPSG:32632")


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(9), size=(H, W))            # (H, W, 9)
    q = np.rint(p * 100).astype(np.uint8).transpose(2, 0, 1).copy()  # (9, H, W)
    valid = rng.random((H, W)) > 0.1
    valid[:5, :5] = False
    q[:, ~valid] = 255
    fine = rng.integers(0, 9, (H, W)).astype(np.uint8)
    merged = rng.integers(0, 4, (H, W)).astype(np.uint8)
    change = rng.integers(0, 2, (H, W)).astype(np.uint8)
    return dict(q=q, valid=valid, fine=fine, merged=merged, change=change)


def run(out_dir, d, prob_compress="zstd", overviews=True):
    w = ClassMapWriter(out_dir, "t", geobox(), MERGED, FINE,
                       prob_compress=prob_compress,
                       group=GROUP if prob_compress else None)
    for r0, c0, h, wd in WINDOWS:
        sl = (slice(r0, r0 + h), slice(c0, c0 + wd))
        flat = lambda a, sl=sl: a[sl].reshape(-1)
        probs = d["q"][(slice(None),) + sl].reshape(9, -1) if prob_compress else None
        w.write(Window(r0, c0, h, wd), flat(d["merged"]), flat(d["fine"]),
                flat(d["change"]), flat(d["valid"]), probs=probs)
    w.close(overviews=overviews)
    return w


def test_round_trip(tmp_path, data):
    w = run(tmp_path, data)
    with rasterio.open(w.paths["coarse3_prob"]) as ds:
        assert (ds.count, ds.height, ds.width) == (9, H, W)
        assert set(ds.dtypes) == {"uint8"}
        assert ds.nodata == 255
        assert list(ds.descriptions) == FINE
        assert list(ds.scales) == [0.01] * 9
        assert ds.overviews(1)
        assert ds.crs.to_epsg() == 32632
        np.testing.assert_array_equal(ds.read(), data["q"])


def test_no_overviews_when_disabled(tmp_path, data):
    w = run(tmp_path, data, overviews=False)
    with rasterio.open(w.paths["coarse3_prob"]) as ds:
        assert ds.overviews(1) == []


def test_merged_vrt(tmp_path, data):
    w = run(tmp_path, data)
    with rasterio.open(w.paths["merged2_prob"]) as ds:
        assert ds.count == 4
        assert list(ds.descriptions) == MERGED
        got = ds.read()
    q = data["q"].astype(np.int64)
    valid = data["valid"]
    for j in range(4):
        exp = sum(q[i] for i in range(9) if GROUP[i, j])
        np.testing.assert_array_equal(got[j][valid], exp[valid])
        assert (got[j][~valid] == 255).all()


@pytest.mark.parametrize("codec", ["zstd", "deflate", "lerc_zstd", "jxl"])
def test_codecs_lossless(tmp_path, data, codec):
    try:
        w = run(tmp_path, data, prob_compress=codec, overviews=False)
    except Exception as e:  # noqa: BLE001
        if codec == "jxl":
            pytest.skip(f"GDAL lacks JXL: {e}")
        raise
    with rasterio.open(w.paths["coarse3_prob"]) as ds:
        np.testing.assert_array_equal(ds.read(), data["q"])


def test_mismatch_guard(tmp_path, data):
    sl = (slice(0, 10), slice(0, 10))
    flat = lambda a: a[sl].reshape(-1)
    args = [flat(data[k]) for k in ("merged", "fine", "change", "valid")]
    win = Window(0, 0, 10, 10)
    probs = data["q"][(slice(None),) + sl].reshape(9, -1)
    plain = ClassMapWriter(tmp_path / "a", "t", geobox(), MERGED, FINE)
    with pytest.raises(ValueError):
        plain.write(win, *args, probs=probs)
    with_p = ClassMapWriter(tmp_path / "b", "t", geobox(), MERGED, FINE,
                            prob_compress="zstd", group=GROUP)
    with pytest.raises(ValueError):
        with_p.write(win, *args)


def test_class_maps_unaffected(tmp_path, data):
    a = run(tmp_path / "off", data, prob_compress=None, overviews=False)
    b = run(tmp_path / "on", data, prob_compress="zstd", overviews=False)
    for k in ("merged2", "coarse3", "change"):
        with rasterio.open(a.paths[k]) as x, rasterio.open(b.paths[k]) as y:
            np.testing.assert_array_equal(x.read(), y.read())
    assert "coarse3_prob" not in a.paths


def test_group_required(tmp_path):
    with pytest.raises(ValueError):
        ClassMapWriter(tmp_path, "t", geobox(), MERGED, FINE,
                       prob_compress="zstd", group=None)
