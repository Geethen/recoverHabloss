"""``blockmosaic.join`` against ``gdalwarp -et 0``: same pixels, two zones, a clip."""
from __future__ import annotations

import subprocess

import numpy as np
import pytest
import rasterio
from affine import Affine
from pyproj import Transformer
from shapely.geometry import Polygon

import inferenceengine.blockmosaic as B
from inferenceengine.mosaic import _gdal


@pytest.fixture(scope="module")
def zones(tmp_path_factory):
    """32N and 33N rasters overlapping at 12 E, with nodata holes in both."""
    d = tmp_path_factory.mktemp("z")
    rng = np.random.default_rng(0)
    cx, cy = Transformer.from_crs(4326, 32632, always_xy=True).transform(12.0, 62.0)
    ex, ey = Transformer.from_crs(4326, 32633, always_xy=True).transform(12.0, 62.0)
    out = {}
    for zone, x, y in ((32, cx - 6000, cy + 5000), (33, ex - 1500, ey + 4000)):
        a = rng.integers(0, 9, (900, 1000)).astype("uint8")
        a[rng.random(a.shape) < 0.1] = 255
        a[200:300, 100:400] = 255
        T = Affine(10, 0, round(x, -1), 0, -10, round(y, -1))
        for lay, arr, nd in (("c", a, 255), ("m", np.where(a == 255, np.uint16(65535), a.astype("uint16") * 37), 65535)):
            p = d / f"{zone}_{lay}.tif"
            with rasterio.open(p, "w", driver="GTiff", height=900, width=1000, count=1, dtype=arr.dtype,
                               crs=f"EPSG:326{zone}", transform=T, nodata=nd) as f:
                f.write(arr, 1)
            out[zone, lay] = str(p)
    return d, out, (ex, ey)


@pytest.mark.parametrize("block", [1024, 2048])
def test_join_equals_exact_gdalwarp(zones, tmp_path, monkeypatch, block):
    monkeypatch.setattr(B, "BLOCK", block)
    d, f, (x, y) = zones
    T, H, W = B.grid_of((x - 8000, y - 6000, x + 10000, y + 6000))
    outs = [B.Out("c", "c", 1, tmp_path / "c.tif", 255),
            B.Out("m", "m", 1, tmp_path / "m.tif", 65535, dtype="uint16")]
    src = [({"c": f[z, "c"], "m": f[z, "m"]}, 32600 + z) for z in (33, 32)]       # 33 wins
    counts = B.join(outs, src, 32633, T, H, W, None, workers=3)
    for lay, nd in (("c", 255), ("m", 65535)):
        ref = tmp_path / f"ref_{lay}.tif"
        te = [T.c, T.f - 10 * H, T.c + 10 * W, T.f]
        subprocess.run([_gdal("gdalwarp"), "-q", "-et", "0", "-t_srs", "EPSG:32633", "-tr", "10", "10",
                        "-te", *map(str, te), "-srcnodata", str(nd), "-dstnodata", str(nd),
                        f[32, lay], f[33, lay], str(ref)], check=True)
        with rasterio.open(ref) as a, rasterio.open(tmp_path / f"{lay}.tif") as b:
            A, N = a.read(1), b.read(1)
        assert (A != nd).sum() > 1_000_000
        assert (A != N).mean() < 1e-5                        # exact rounding ties only
    assert counts["c"][:9].sum() == (N != 65535).sum()


def test_region_is_a_pixel_centre_clip(zones, tmp_path):
    from rasterio.features import rasterize
    d, f, (x, y) = zones
    T, H, W = B.grid_of((x - 8000, y - 6000, x + 10000, y + 6000))
    poly = Polygon([(x - 3000, y - 4500), (x + 5003, y - 2001), (x + 2222, y + 3333), (x - 5001, y + 1007)])
    src = [({"c": f[z, "c"]}, 32600 + z) for z in (33, 32)]
    for n, reg in (("a", None), ("b", poly)):
        B.join([B.Out(n, "c", 1, tmp_path / f"{n}.tif", 255)], src, 32633, T, H, W, reg, workers=2)
    with rasterio.open(tmp_path / "a.tif") as a, rasterio.open(tmp_path / "b.tif") as b:
        A, N = a.read(1), b.read(1)
    inside = rasterize([poly], out_shape=(H, W), transform=T, dtype="uint8").astype(bool)
    assert np.array_equal(N, np.where(inside, A, 255))
