"""The fast ``--tiles`` path with a stand-in network: same pixels as fetch_window +
a per-pixel function, failures stay with their tile, the clip, and resume. No GPU."""
from __future__ import annotations

import asyncio
import json
import zlib
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
import shapely
from pyproj import Transformer
from rasterio.features import rasterize

import inferenceengine.fastnature4 as FN
import inferenceengine.fasttiles as F
from inferenceengine import tiles as T
from inferenceengine.engine import fetch_window
from inferenceengine.grid import SourceTile

N, KEYS = 2048, [f"2018/32N/t{i}-0-0.tiff" for i in range(3)]
CFG = {"recipe": "r"}


def _cls(a, b):
    return ((a[:4].astype(np.int32).sum(0) * 3 + b[:4].astype(np.int32).sum(0) * 7) % 9).astype("uint8")


class Reader:
    """Three 32N tiles; tile 1's 2024 grid is 300 px off, tile 2 is south-up."""
    bytes = 0

    def __init__(self, bad=None):
        self.reg, self.blocks, self.bad = {}, {}, bad
        for i, k in enumerate(KEYS):
            for yr in (2018, 2024):
                dx = 3000 if (i, yr) == (1, 2024) else 0
                up = i == 2
                p = k.replace("2018", str(yr))
                self.reg[p] = self.reg[T.BUCKET_URL + p] = SourceTile(
                    p, yr, 32632, N, N, 1024, 10, 400000 + i * 10 * N + dx, 10 if up else -10, 6600000 - (10 * N if up else 0))

    async def describe(self, url, year):
        return self.reg[url]

    async def read_block(self, t, bx, by):
        await asyncio.sleep(0)
        if self.bad and self.bad in t.path:
            raise OSError("reset")
        k = t.path, bx, by
        if k not in self.blocks:
            rng = np.random.default_rng(zlib.crc32(repr(k).encode()))
            a = np.zeros((64, 1024, 1024), np.int8)
            a[:4] = rng.integers(-127, 127, (4, 1024, 1024), dtype=np.int8)
            a[:, rng.random((1024, 1024)) < 0.05] = -128
            a[3, 5:20, 50:90] = -128
            self.blocks[k] = a
        return self.blocks[k]


class Pairs:
    @staticmethod
    def partners(key):
        return [key.removeprefix(T.BUCKET_URL).replace("2018", "2024")]


class Fast:
    dev, fallbacks, oom_backoffs, fail = "cpu", 0, 0, None

    def __init__(self, ens):
        pass


class Gpu:
    _pin = staticmethod(lambda a: a)

    def __init__(self, fast, probs):
        self.fast = fast

    def dispatch(self, a, b):
        if self.fast.fail:
            raise RuntimeError("device")
        return _cls(a, b)

    def collect(self, c, a, b):
        return {"merged2": c % 4, "coarse3": c, "p": np.stack([c, c + 1])}


SPECS = [dict(name="4", key="merged2", row=None, dtype="uint8", nodata=255, predictor=1, classes=list("abcd"), colors={},
              colormap={0: (1, 2, 3, 255), 255: (0, 0, 0, 0)}),
         dict(name="9", key="coarse3", row=None, dtype="uint8", nodata=255, predictor=1, classes=list("abcdefghi"), colors={}),
         *(dict(name=f"p{i}", key="p", row=i, dtype="uint8", nodata=255, predictor=2, stack="p", scale=0.01,
                description=f"band {i}", tags={"units": "percent"}) for i in (0, 1))]


@pytest.fixture(autouse=True)
def stub(monkeypatch):
    monkeypatch.setattr(FN, "FastNature4", Fast)
    monkeypatch.setattr(Fast, "check", lambda *a: 0.0, raising=False)
    monkeypatch.setattr(Fast, "fail", None)
    monkeypatch.setattr(F, "Gpu", Gpu)
    monkeypatch.setattr(F, "tile_specs", lambda *a: SPECS)
    monkeypatch.setattr(F.FastSink, "_dispatch", _dispatch)


def _dispatch(self, w, flat, a, b, real=F.FastSink._dispatch):
    self.checked = 9999                      # the fp32 check needs tensors
    real(self, w, flat, a, b)


def ens():
    return SimpleNamespace(device=SimpleNamespace(type="cpu"), cp=[], oom_backoffs=0, fp16_fallbacks=0)


def go(out, keys=KEYS, reader=None, **kw):
    kw = {"config": CFG, "pairs": Pairs, "fast": True, "prefetch": 4, **kw}
    return asyncio.run(T.run_tiles(keys, reader or Reader(), ens(), out, None, **kw))


def files(out, key):
    return {k: out / f"{T.tile_stem(key)}_{T.STEM_SUFFIX}_{k}.tif" for k in ("merged2", "coarse3", "p")}


def reference(key):
    async def run():
        rd = Reader()
        _, gb, ws, _ = await T.plan_tile(T.BUCKET_URL + key, rd, None, Pairs)
        ref = np.full(gb.shape, 255, np.uint8)
        for w in ws:
            q = await fetch_window(rd, w)
            ok = (q[2018] != -128).all(0) & (q[2024] != -128).all(0)
            ref[w.row0:w.row0 + w.height, w.col0:w.col0 + w.width] = np.where(
                ok, _cls(q[2018], q[2024]), 255)
        return gb, ref
    return asyncio.run(run())


def test_same_pixels_as_fetch_window(tmp_path):
    out, stage = tmp_path / "o", tmp_path / "s"
    res = go(out, staging_dir=stage)
    assert (res["shards_ok"], res["shards_failed"]) == (3, 0)
    assert not list(stage.iterdir())
    for k in KEYS:
        gb, ref = reference(k)
        f = files(out, k)
        with rasterio.open(f["coarse3"]) as d:
            assert d.transform == gb.transform and d.shape == tuple(gb.shape)
            assert d.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG"
            np.testing.assert_array_equal(d.read(1), ref)
        with rasterio.open(f["p"]) as d:
            p = d.read()
            assert d.descriptions == ("band 0", "band 1") and d.tags()["units"] == "percent"
            np.testing.assert_array_equal(p[1], np.where(ref == 255, 255, ref + 1).astype("uint8"))
        rec = json.loads((out / f"{T.tile_stem(k)}_{T.STEM_SUFFIX}.json").read_text())
        assert rec["engine"] == "fast" and rec["valid_pixels"] == (ref != 255).sum()
        assert sum(rec["counts"]["merged2"].values()) == rec["valid_pixels"]
        assert f["merged2"].with_suffix(".qml").exists()


def test_a_failed_tile_stays_alone_and_is_retried(tmp_path):
    out, stage = tmp_path / "o", tmp_path / "s"
    res = go(out, reader=Reader(bad="t1-"), staging_dir=stage)
    assert (res["shards_ok"], res["failed"]) == (2, [KEYS[1]])
    assert not list(stage.iterdir()) and not list(out.glob(f"{T.tile_stem(KEYS[1])}*"))
    res = go(out)
    assert (res["shards_skipped"], res["shards_ok"]) == (2, 1)


@pytest.mark.parametrize("where", ["gpu", "write", "close"])
def test_errors_in_the_pipeline_fail_tiles_not_the_run(tmp_path, monkeypatch, where):
    def boom(*a, **k):
        raise RuntimeError("disk full")
    if where == "gpu":
        monkeypatch.setattr(Fast, "fail", True)
    elif where == "write":
        monkeypatch.setattr(F.Raster, "add", boom)
    else:
        monkeypatch.setattr(F, "assemble", boom)
    out, stage = tmp_path / "o", tmp_path / "s"
    res = go(out, staging_dir=stage)
    assert res["shards_failed"] == 3 and not list(stage.iterdir())
    logs = [json.loads(x) for f in (out / "_failures").glob("*.jsonl") for x in f.read_text().splitlines()]
    assert len(logs) == 3 and {r["stage"] for r in logs} == {where}


def test_a_failed_tile_leaves_nothing_behind(tmp_path, monkeypatch):
    """The record write, the failure log and the abort can all fail with the share."""
    real, left = T.write_json_atomic, [1]

    def flaky(path, obj):
        if "t0-" in path.name and left:
            left.pop()
            raise OSError("host is down")
        real(path, obj)
    monkeypatch.setattr(T, "write_json_atomic", flaky)
    monkeypatch.setattr(T.FailureLog, "add", lambda *a, **k: (_ for _ in ()).throw(OSError("host is down")))
    res = go(tmp_path / "o", staging_dir=tmp_path / "s")
    assert (res["shards_ok"], res["failed"]) == (2, [KEYS[0]])
    assert not list((tmp_path / "s").iterdir())
    assert go(tmp_path / "o")["shards_ok"] == 1


def test_a_wrong_fast_forward_stops_the_run(tmp_path, monkeypatch):
    def bad(self, *a):
        raise SystemExit("differs from the ensemble")
    monkeypatch.setattr(F.FastSink, "_dispatch", bad)
    with pytest.raises(T.CircuitOpen, match="differs from the ensemble"):
        go(tmp_path / "o")


def test_a_size_the_share_gets_wrong_at_first(tmp_path, monkeypatch):
    """One in 5,000 fresh files reads as 0 bytes for a moment: not an error, not recorded."""
    real, lies = T.Path.stat, {"n": 0}

    class Zero:
        st_size = 0

    def stat(self, **k):
        if self.parent.name == "o" and self.name.endswith("_coarse3.tif") and lies["n"] < 2:
            lies["n"] += 1
            return Zero
        return real(self, **k)
    src = tmp_path / "x_coarse3.tif"
    src.write_bytes(b"12345")
    (tmp_path / "o").mkdir()
    monkeypatch.setattr(T.Path, "stat", stat)
    assert T.publish([src], tmp_path / "o") and lies["n"] == 2
    monkeypatch.setattr(T.time, "sleep", lambda s: None)
    lies["n"] = -100
    with pytest.raises(OSError, match="0 bytes on the output drive"):
        T.publish([src], tmp_path / "o")


def test_an_outage_opens_the_circuit(tmp_path):
    with pytest.raises(T.CircuitOpen):
        go(tmp_path / "o", reader=Reader(bad="32N"), max_consecutive_failures=2)


def test_a_cut_off_raster_is_not_done(tmp_path):
    out = tmp_path / "o"
    go(out, KEYS[:1])
    assert go(out, KEYS[:1])["shards_skipped"] == 1
    f = files(out, KEYS[0])["coarse3"]
    f.write_bytes(f.read_bytes()[:-100])
    assert T.tile_state(out, KEYS[0], CFG)[0] == "todo"
    assert T.tile_state(out, KEYS[0], CFG, listing=T.DirListing())[0] == "todo"


def _ll(poly):
    tf = Transformer.from_crs(32632, 4326, always_xy=True)
    return shapely.transform(shapely.segmentize(poly, 500), lambda p: np.column_stack(tf.transform(*p.T)))


def test_clip_runs_only_inside(tmp_path):
    import geopandas as gpd
    # a ring across tiles 0 and 1 (hole in tile 0), nothing in tile 2
    poly = shapely.Polygon([(403000, 6585000), (431000, 6587000), (425000, 6597000), (404000, 6598000)],
                           [[(408000, 6590000), (411000, 6590000), (411000, 6594000), (408000, 6594000)]])
    src = tmp_path / "clip.gpkg"
    gpd.GeoDataFrame(geometry=[_ll(poly)], crs=4326).to_file(src)
    out, clip = tmp_path / "o", F.Clip(src)
    cfg = {**CFG, **clip.identity()}
    res = go(out, clip=clip, config=cfg)
    assert (res["shards_ok"], res["shards_empty"]) == (2, 1)
    rec = json.loads((out / f"{T.tile_stem(KEYS[2])}_{T.STEM_SUFFIX}.json").read_text())
    assert rec["status"] == "empty_no_overlap" and "clip" in rec["reason"]
    for k in KEYS[:2]:
        gb, ref = reference(k)
        with rasterio.open(files(out, k)["coarse3"]) as d:
            got = d.read(1)
        burn = [rasterize([g], out_shape=ref.shape, transform=gb.transform).astype(bool)
                for g in (poly, poly.buffer(60))]
        np.testing.assert_array_equal(got[burn[0]], ref[burn[0]])
        assert (got[~burn[1]] == 255).all() and (got != 255).any()
    # the clip is part of what makes a tile "done"
    with pytest.raises(T.ConfigMismatch):
        go(out, config=CFG)
    assert go(out, clip=clip, config=cfg)["shards_skipped"] == 3


def test_clip_geometry_at_the_zone_edge_and_the_antimeridian(tmp_path):
    import geopandas as gpd
    from affine import Affine
    from odc.geo.geobox import GeoBox
    # zone 1N: a tile around 180 degrees, land on both sides of it
    tf = Transformer.from_crs(4326, 32601, always_xy=True)
    x, y = tf.transform(-180.0, 65.0)
    gb = GeoBox((8192, 8192), Affine(10, 0, round(x, -1) - 40960, 0, -10, round(y, -1) + 40960), "EPSG:32601")
    src = tmp_path / "land.gpkg"
    gpd.GeoDataFrame(geometry=[shapely.box(179.6, 64.9, 180, 65.1), shapely.box(-180, 64.9, -179.6, 65.1)],
                     crs=4326).to_file(src)
    both = F.Clip(src).tile(gb, "1N")
    for lon in (179.8, -179.8):
        assert shapely.contains_xy(both, *tf.transform(lon, 65.0))
    assert not shapely.contains_xy(both, *tf.transform(-179.5, 65.0))
    own = F.Clip(src, own_zone=True).tile(gb, "1N")
    assert shapely.contains_xy(own, *tf.transform(-179.8, 65.0))
    assert not shapely.contains_xy(own, *tf.transform(179.8, 65.0))
    assert F.Clip(own_zone=True).identity() == {"own_zone": True}
    # wholly inside / wholly outside
    gpd.GeoDataFrame(geometry=[shapely.box(170, 60, 180, 70), shapely.box(-180, 60, -170, 70)], crs=4326).to_file(src)
    assert F.Clip(src).tile(gb, "1N") is None
    gpd.GeoDataFrame(geometry=[shapely.box(10, 60, 11, 61)], crs=4326).to_file(src)
    assert F.Clip(src).tile(gb, "1N").is_empty


def test_why_not():
    e = SimpleNamespace(level=1, members=[], fp16=True, sharpen=None, cp=[dict(tag="x", method="lac|class")])
    assert F.why_not(e) is None and F.why_not(e, "zstd") is None
    assert "sharpen" in F.why_not(SimpleNamespace(**{**vars(e), "sharpen": 1.0}))
    assert "fp32" in F.why_not(SimpleNamespace(**{**vars(e), "fp16": False}))
    assert "cog" in F.why_not(e, None, False)
    assert "LAC" in F.why_not(SimpleNamespace(**{**vars(e), "cp": [dict(tag="x", method="aps|class")]}))
    assert "nature4" in F.why_not(SimpleNamespace())


def test_zipped_land_and_the_tiles_near_it(tmp_path):
    import zipfile

    import geopandas as gpd
    d = tmp_path / "land"
    d.mkdir()
    gpd.GeoDataFrame({"a": [0, 1]}, geometry=[shapely.box(10, 60, 11, 61), shapely.box(11, 60, 12, 61)],
                     crs=4326).to_file(d / "land.shp")
    with zipfile.ZipFile(tmp_path / "land.zip", "w") as z:
        for f in d.iterdir():
            z.write(f, f"sub/{f.name}")
    assert T.is_region_file(str(tmp_path / "land.zip"))
    land = T.load_polygons(tmp_path / "land.zip")
    assert len(land) == 2                                            # not unioned
    idx = tmp_path / "idx.parquet"
    gpd.GeoDataFrame({"path": ["in", "near", "far"], "year": 2018}, crs=4326, geometry=[
        shapely.box(10.5, 60.2, 11.5, 60.8), shapely.box(12.02, 60, 13, 61), shapely.box(20, 60, 21, 61)],
    ).rename_geometry("geom").to_parquet(idx)
    assert T.region_tiles(idx, land) == T.region_tiles(idx, shapely.union_all(land)) == ["in"]
    assert T.region_tiles(idx, land, buffer_m=500) == ["in", "near"]
