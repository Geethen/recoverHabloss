"""``cogpack``: a COG assembled from tiles compressed window by window reads back
through GDAL as the raster it was made from, at every overview level."""
from __future__ import annotations

import struct

import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.shutil import copy as rio_copy

import inferenceengine.cogpack as K


def _raster(H, W, dtype, nodata, seed=0):
    rng = np.random.default_rng(seed)
    a = np.kron(rng.integers(0, 101, (H // 16 + 1, W // 16 + 1)), np.ones((16, 16), int))[:H, :W].astype(dtype)
    if dtype == "uint16":
        a *= 600
    a[rng.random((H, W)) < 0.1] = nodata
    a[:, W // 2:W // 2 + 1100] = nodata                       # whole tiles of nodata
    a[H // 3:H // 3 + 1100] = nodata
    return a


def _build(a, tmp, strip, **kw):
    H, W = a.shape
    strips = {}
    for i in range(0, -(-H // strip)):
        s = a[i * strip:(i + 1) * strip]
        if (s == kw["nodata"]).all():
            continue
        p = K.Pack(tmp / f"{i}.pack", strip, W, a.dtype, kw["nodata"], kw["predictor"], kw["mean"])
        wins = [(r, c) for r in range(0, s.shape[0], K.WIN) for c in range(0, W, K.WIN)]
        for r, c in np.random.default_rng(i).permutation(wins).tolist():
            w = s[r:r + K.WIN, c:c + K.WIN]
            if not (w == kw["nodata"]).all():
                p.add(r, c, w)
        strips[i] = (p.path, *p.close())
    T = Affine(10, 0, 5000, 0, -10, 7000000)
    n = K.assemble(tmp / "x.tif", strips, strip, H, W, dtype=a.dtype.name, epsg=32633, T=T, tmp=tmp, **kw)
    assert n == (tmp / "x.tif").stat().st_size
    return tmp / "x.tif", T


@pytest.mark.parametrize("H,W,strip", [(5000, 7300, 2048), (5000, 7300, 1024), (1500, 4097, 8192), (300, 400, 1024), (9000, 700, 4096), (4096, 6144, 2048)])
@pytest.mark.parametrize("dtype,nodata,predictor,mean", [("uint8", 255, 1, False), ("uint16", 65535, 2, False), ("uint8", 255, 2, True)])
def test_reads_back_at_every_level(tmp_path, H, W, strip, dtype, nodata, predictor, mean):
    a = _raster(H, W, dtype, nodata)
    cm = {0: (1, 2, 3, 255), 255: (0, 0, 0, 0)} if predictor == 1 else None
    p, T = _build(a, tmp_path, strip, nodata=nodata, predictor=predictor, mean=mean, colormap=cm,
                  tags={"units": "per<cent"}, description="one & two", scale=0.01 if mean else None)
    # GDAL's own COG of the same raster is the reference for structure and averages
    src = tmp_path / "s.tif"
    with rasterio.open(src, "w", driver="GTiff", height=H, width=W, count=1, dtype=dtype, nodata=nodata,
                       crs="EPSG:32633", transform=T) as d:
        d.write(a, 1)
    ref = tmp_path / "ref.tif"
    rio_copy(src, ref, driver="COG", BLOCKSIZE=512, COMPRESS="ZSTD", OVERVIEW_RESAMPLING="AVERAGE" if mean else "NEAREST")
    with rasterio.open(p) as d, rasterio.open(ref) as g:
        assert (d.shape, d.crs, d.transform, d.nodata, d.dtypes) == (g.shape, g.crs, g.transform, g.nodata, g.dtypes)
        assert len(d.overviews(1)) == K.levels(H, W) and (d.overviews(1) == g.overviews(1) or H % 512 or W % 512)
        assert d.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG" and d.tags()["units"] == "per<cent"
        assert d.descriptions == ("one & two",) and d.scales == ((0.01,) if mean else (1.0,))
        if cm:
            assert d.colormap(1)[0] == (1, 2, 3, 255)
        np.testing.assert_array_equal(d.read(1), a)
        n = len(d.overviews(1))
    lv = a
    for k in range(n):
        e = np.full((lv.shape[0] + lv.shape[0] % 2, lv.shape[1] + lv.shape[1] % 2), nodata, dtype)
        e[:lv.shape[0], :lv.shape[1]] = lv
        lv = K.half(e, nodata, mean)
        with rasterio.open(p, overview_level=k) as d:
            x = d.read(1)
        assert x.shape == (-(-H // 2 ** (k + 1)), -(-W // 2 ** (k + 1)))     # GDAL's COG driver floors; nothing lost here
        np.testing.assert_array_equal(x, lv)
        if mean and k == 0 and not (H % 2 or W % 2):
            with rasterio.open(ref, overview_level=k) as g:
                y = g.read(1)
            both = (x != nodata) & (y != nodata)
            assert ((x == nodata) == (y == nodata)).all()
            assert np.abs(x[both].astype(int) - y[both]).max() <= 1          # rounding only


def test_file_order_is_cog(tmp_path):
    """Header, IFDs, then tiles coarsest level first; each with GDAL's leader."""
    a = _raster(5000, 7300, "uint8", 255)
    p, _ = _build(a, tmp_path, 2048, nodata=255, predictor=1, mean=False)
    b = p.read_bytes()
    assert b[16:].startswith(b"GDAL_STRUCTURAL_METADATA_SIZE=000140 bytes\nLAYOUT=IFDS_BEFORE_DATA")
    at, spans, last = struct.unpack("<Q", b[8:16])[0], [], 0
    while at:
        n, = struct.unpack("<Q", b[at:at + 8])
        e = {t: (c, v) for t, _, c, v in (struct.unpack("<HHQQ", b[at + 8 + 20 * i:at + 28 + 20 * i]) for i in range(n))}
        (c, o), (_, s) = e[324], e[325]
        off = np.frombuffer(b, "<u8", c, o) if c > 1 else np.array([o], "u8")
        siz = np.frombuffer(b, "<u4", c, s) if c > 2 else np.frombuffer(struct.pack("<Q", s), "<u4", c)
        m = siz > 0
        assert ((off == 0) == ~m).all() and (np.diff(off[m].astype("i8")) > 0).all()
        for x, y in list(zip(off[m].tolist(), siz[m].tolist()))[:5]:
            assert struct.unpack("<I", b[x - 4:x])[0] == y and b[x + y:x + y + 4] == b[x + y - 4:x + y]
        spans.append((off[m].min(), off[m].max()))
        last = at
        at, = struct.unpack("<Q", b[at + 8 + 20 * n:at + 16 + 20 * n])
    assert all(x[0] > y[1] for x, y in zip(spans, spans[1:])) and spans[-1][0] > last


def test_a_truncated_pack_is_refused(tmp_path):
    a = _raster(1024, 2048, "uint8", 255)
    p = K.Pack(tmp_path / "0.pack", 1024, 2048, a.dtype, 255, 1, False)
    p.add(0, 0, np.full((1024, 1024), 3, "uint8") + (np.arange(1024) % 7).astype("uint8"))
    out = p.close()
    (tmp_path / "0.pack").write_bytes((tmp_path / "0.pack").read_bytes()[:50])
    with pytest.raises(OSError):
        K.assemble(tmp_path / "x.tif", {0: (p.path, *out)}, 1024, 1024, 2048, dtype="uint8", nodata=255, predictor=1,
                   mean=False, epsg=32633, T=Affine(10, 0, 0, 0, -10, 0), tmp=tmp_path)


@pytest.mark.parametrize("H,W", [(8192, 8192), (3000, 5000)])
def test_several_bands_read_back_like_gdals_own(tmp_path, H, W):
    """Band-separate, as the tile worker writes percentages: one Raster a band."""
    bands = [_raster(H, W, "uint8", 255, seed=i) for i in range(3)]
    bands[1][:] = 255                                         # a band with no tile at all
    ras = [K.Raster(tmp_path / f"b{i}", 2048, W, "uint8", 255, 2, True) for i in range(3)]
    for a, ra in zip(bands, ras):
        for r in range(0, H, K.WIN):
            for c in range(0, W, K.WIN):
                w = a[r:r + K.WIN, c:c + K.WIN]
                if not (w == 255).all():
                    ra.add(r, c, w)
            if (r // K.WIN) % 2:
                ra.close_strip(r // 2048)
    T = Affine(10, 0, 5000, 0, -10, 7000000)
    K.assemble(tmp_path / "x.tif", [ra.close() for ra in ras], 2048, H, W, dtype="uint8", nodata=255, predictor=2,
               mean=True, epsg=32633, T=T, tmp=tmp_path, description=["a", "b", "c"], scale=0.01, tags={"units": "percent"})
    for ra in ras:
        ra.delete()
    assert [f.name for f in tmp_path.iterdir()] == ["x.tif"]
    with rasterio.open(tmp_path / "x.tif") as d:
        assert d.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG" and d.interleaving.value == "BAND"
        assert d.descriptions == ("a", "b", "c") and d.scales == (0.01,) * 3 and d.nodata == 255
        assert [c.name for c in d.colorinterp] == ["gray", "undefined", "undefined"]
        assert len(d.overviews(1)) == K.levels(H, W)
        np.testing.assert_array_equal(d.read(), np.stack(bands))
    with rasterio.open(tmp_path / "x.tif", overview_level=0) as d:
        e = np.full((H + H % 2, W + W % 2), 255, "uint8")
        e[:H, :W] = bands[2]
        np.testing.assert_array_equal(d.read(3), K.half(e, 255, True))
