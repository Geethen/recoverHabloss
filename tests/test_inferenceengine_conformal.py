"""``--conformal``: the nature4 writer's set layers, and the mosaic that joins them.

The mask a tile writes must be exactly the set the calibrated pyconformal object
returns for the pixel's posterior (bit j = class code j, the map's own code
order), the size layer its bit count, nodata where the pixel is, and the mosaic
must carry the uint16 mask through with its own nodata (65535, not 255)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from affine import Affine
from odc.geo.geobox import GeoBox

pyconformal = pytest.importorskip("pyconformal")

from test_inferenceengine_mosaic import FINE, IA, INN, LEVEL, MERGED  # noqa: E402

from inferenceengine.grid import Window  # noqa: E402
from inferenceengine.mosaic import build_mosaic  # noqa: E402
from inferenceengine.nature4 import CP_MASK_NODATA, Nature4Writer  # noqa: E402
from inferenceengine.tiles import CONFIG_KEYS  # noqa: E402

TH, TW = 40, 52
SUFFIX = "nature4_TEST_cpdeadbeef"


def _entry(level, classes, cond, rng):
    from pyconformal import SplitConformalClassifier
    K = len(classes)
    P = rng.dirichlet(np.ones(K), 400)
    y = np.array([rng.choice(K, p=p) for p in P])
    cp = SplitConformalClassifier(alpha=0.1, score="lac", class_conditional=(cond == "class"))
    cp.calibrate(proba=P, y=y)
    return dict(tag=f"cp_{level}_lac-{cond}", level=level, method=f"lac|{cond}", alpha=0.1,
                classes=list(classes), fn=lambda Q, cp=cp: cp.predict_set(proba=Q))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    rng = np.random.default_rng(3)
    entries = [_entry("bin", ["no change", "change"], "class", rng),
               _entry("four", LEVEL, "class", rng),
               _entry("nine", FINE, "class", rng),
               _entry("nine", FINE, "marginal", rng)]
    ens = SimpleNamespace(merged_classes=MERGED, fine_classes=FINE, sharpen=1.0,
                          ia=IA, inn=INN, level=LEVEL, cp=entries)
    n = TH * TW
    q = rng.dirichlet(np.ones(4), n).astype("float32")
    p9 = rng.dirichlet(np.ones(9), n).astype("float32")
    valid = rng.random(n) > 0.1
    c4 = q.argmax(1).astype("uint8")
    c9 = p9.argmax(1).astype("uint8")
    ch = np.isin(c4, [0, 1]).astype("uint8")
    d = rng.normal(0, 0.3, n).astype("float32")
    out = tmp_path_factory.mktemp("cp")
    gb = GeoBox((TH, TW), Affine(10, 0, 500000, 0, -10, 6600000), "EPSG:32632")
    w = Nature4Writer(out / "32N", f"32N_t00-0-0_{SUFFIX}", gb, ens, tags={"run": "test"},
                      cog=True, skip_empty=True, edge_margin=True, prob_compress="zstd")
    half = TH // 2 * TW
    for r0, h, sl in ((0, TH // 2, slice(0, half)), (TH // 2, TH - TH // 2, slice(half, n))):
        w.write(Window(r0, 0, h, TW), c4[sl], c9[sl], ch[sl], valid[sl], margin=d[sl],
                q=q[sl], p9=p9[sl])
    w.close()
    return dict(out=out, ens=ens, q=q, p9=p9, valid=valid, c4=c4, c9=c9, ch=ch,
                summary=w.summary(), writer=w)


def _read(run, layer):
    with rasterio.open(run["out"] / "32N" / f"32N_t00-0-0_{SUFFIX}_{layer}.tif") as ds:
        meta = SimpleNamespace(dtypes=ds.dtypes, nodata=ds.nodata, colormap=ds.colormap(1)
                               if ds.dtypes[0] == "uint8" else None)
        return ds.read(1).reshape(-1), meta


def test_mask_is_the_calibrated_set(run):
    W = type(run["writer"])
    v = run["valid"]
    for e in run["ens"].cp:
        mask, ds = _read(run, f"{e['tag']}_mask")
        assert ds.dtypes[0] == "uint16" and ds.nodata == CP_MASK_NODATA
        S = e["fn"](W._level_proba(e["level"], run["q"][v], run["p9"][v]))
        K = S.shape[1]
        want = (S.astype(np.int64) * (1 << np.arange(K))).sum(1)
        assert np.array_equal(mask[v], want), e["tag"]
        assert (mask[~v] == CP_MASK_NODATA).all()
        size, sds = _read(run, f"{e['tag']}_size")
        assert np.array_equal(size[v], S.sum(1)) and (size[~v] == 255).all()
        assert sds.colormap[0][:3] == (215, 48, 39)                # empty set is red


def test_bits_follow_the_map_codes(run):
    """Bit j is class code j, so the map label is read straight off the mask."""
    v = run["valid"]
    st = run["summary"]["conformal"]
    for e in run["ens"].cp:
        mask, _ = _read(run, f"{e['tag']}_mask")
        lab = {"bin": run["ch"], "four": run["c4"], "nine": run["c9"]}[e["level"]][v]
        inset = ((mask[v].astype(np.int64) >> lab) & 1).sum()
        assert st[e["tag"]]["label_in_set"] == inset
        assert st[e["tag"]]["n"] == v.sum()
        if e["level"] != "bin":
            s = st[e["tag"]]
            assert s["sharp_moved_in_set"] <= s["sharp_moved"] <= s["n"]


def test_size_counts_in_summary(run):
    for e in run["ens"].cp:
        c = run["summary"][f"{e['tag']}_size"]
        assert sum(c.values()) == run["valid"].sum()


def test_mosaic_carries_cp_layers(run, tmp_path):
    rec = build_mosaic(run["out"], "t", crs="EPSG:32632", jobs=1)
    names = {p["file"] for p in rec["products"]}
    for e in run["ens"].cp:
        assert f"t_{e['tag']}_mask.tif" in names and f"t_{e['tag']}_size.tif" in names
        dst = run["out"] / "mosaic" / f"t_{e['tag']}_mask.tif"
        with rasterio.open(dst) as ds:
            a = ds.read(1)
            assert ds.nodata == CP_MASK_NODATA
        tile, _ = _read(run, f"{e['tag']}_mask")
        assert np.array_equal(np.sort(a.reshape(-1)), np.sort(tile))


def test_probability_layers_and_their_mosaic(run):
    """Band j+1 is class code j in whole percent, nodata where the map is, in
    the tile and in the mosaic -- and the band names survive the warp."""
    build_mosaic(run["out"], "p", crs="EPSG:32632", jobs=1)
    v = run["valid"]
    for lay, P, names, prod in (("coarse3_prob", run["p9"], FINE, "9class_prob"),
                                ("merged2_prob", run["q"], MERGED, "4class_prob")):
        with rasterio.open(run["out"] / "32N" / f"32N_t00-0-0_{SUFFIX}_{lay}.tif") as ds:
            a = ds.read().reshape(len(names), -1)
            assert list(ds.descriptions) == list(names) and ds.nodata == 255
        assert np.array_equal(a[:, v], np.rint(P[v] * 100).T.astype("uint8"))
        assert (a[:, ~v] == 255).all()
        with rasterio.open(run["out"] / "mosaic" / f"p_{prod}.vrt") as ds:
            assert list(ds.descriptions) == list(names) and ds.nodata == 255
            assert "alpha" not in {c.name for c in ds.colorinterp}
            m = ds.read().reshape(len(names), -1)
        assert np.array_equal(m, a)
    assert (run["out"] / "mosaic" / "p_9class_prob_Nature-to-Artificial.tif").exists()


def test_conformal_is_a_resume_key():
    assert "conformal" in CONFIG_KEYS
