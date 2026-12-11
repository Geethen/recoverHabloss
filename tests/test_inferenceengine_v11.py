"""v11: COG output, no rasters for all-nodata tiles, listing-based tile_state.
Offline: no network, GPU or model weights."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest
import rasterio
import torch
from test_inferenceengine_failures import CFG, stem
from test_inferenceengine_probs import (  # noqa: F401
    FINE,
    GROUP,
    MERGED,
    WINDOWS,
    data,
    geobox,
)
from test_inferenceengine_tiles import KEYS, FakeEns, build_world, run

from inferenceengine import tiles as T
from inferenceengine.writer import ClassMapWriter

TAGS = {"IE_RECIPE": "r", "IE_ETAG_2018": '"abc-26"', "IE_SRC_2018": "a/b.tiff"}


def _write(out, d, prob="zstd", cog=True, tags=None, valid_all=None, skip_empty=False,
           overviews=True):
    from inferenceengine.grid import Window
    w = ClassMapWriter(out, "t", geobox(), MERGED, FINE, prob_compress=prob,
                       group=GROUP if prob else None, tags=tags, cog=cog,
                       skip_empty=skip_empty)
    valid = d["valid"] if valid_all is None else valid_all
    for r0, c0, h, wd in WINDOWS:
        sl = (slice(r0, r0 + h), slice(c0, c0 + wd))
        f = lambda a, sl=sl: a[sl].reshape(-1)
        probs = d["q"][(slice(None),) + sl].reshape(9, -1) if prob else None
        w.write(Window(r0, c0, h, wd), f(d["merged"]), f(d["fine"]), f(d["change"]),
                f(valid), probs=probs)
    w.close(overviews=overviews)
    return w


# ------------------------------------------------------------- change 1: COG

def test_cog_layout_metadata_and_pixels_match_plain(tmp_path, data):    # noqa: F811
    _write(tmp_path / "cog", data, tags=TAGS, cog=True)
    _write(tmp_path / "plain", data, tags=TAGS, cog=False)
    for lay in ("merged2", "coarse3", "change", "coarse3_prob"):
        with rasterio.open(tmp_path / "cog" / f"t_{lay}.tif") as a, \
                rasterio.open(tmp_path / "plain" / f"t_{lay}.tif") as b:
            assert a.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG"
            assert "LAYOUT" not in b.tags(ns="IMAGE_STRUCTURE")
            assert np.array_equal(a.read(), b.read())          # pixel identical
            assert len(a.overviews(1)) == 5 and b.overviews(1) == [2, 4, 8, 16]
            assert a.block_shapes[0] == (512, 512) and a.nodata == 255
            assert a.transform == b.transform and a.crs == b.crs
            assert all(a.tags()[k] == v for k, v in TAGS.items())
            assert a.descriptions == b.descriptions and a.scales == b.scales
            ov = "AVERAGE" if "prob" in lay else "NEAREST"
            assert a.tags(ns="IMAGE_STRUCTURE")["OVERVIEW_RESAMPLING"] == ov
            if "prob" in lay:
                assert a.tags(ns="IMAGE_STRUCTURE")["INTERLEAVE"] == "BAND"
                assert a.descriptions[0] == FINE[0] and a.scales[0] == 0.01
                assert a.tags()["units"] == "percent"
            else:
                assert a.colormap(1) == b.colormap(1) and a.colormap(1)[255] == (0, 0, 0, 0)
                # the class-map overviews are nearest: same as the plain file's
                assert np.array_equal(a.read(1, out_shape=(350, 450)),
                                      b.read(1, out_shape=(350, 450)))
    assert (tmp_path / "cog" / "t_merged2_prob.vrt").exists()
    assert (tmp_path / "cog" / "t_merged2.qml").exists()
    assert sorted(p.name for p in (tmp_path / "cog").iterdir()) == \
        sorted(p.name for p in (tmp_path / "plain").iterdir())    # no scratch left


def test_cog_merged_vrt_still_reads(tmp_path, data):                    # noqa: F811
    _write(tmp_path, data)
    with rasterio.open(tmp_path / "t_merged2_prob.vrt") as v:
        assert v.count == 4 and v.read(1).shape == (700, 900)


def test_abort_removes_scratch_and_finals(tmp_path, data):              # noqa: F811
    from inferenceengine.grid import Window
    w = ClassMapWriter(tmp_path, "t", geobox(), MERGED, FINE, prob_compress="zstd",
                       group=GROUP)
    r0, c0, h, wd = WINDOWS[0]
    sl = (slice(r0, r0 + h), slice(c0, c0 + wd))
    f = lambda a, sl=sl: a[sl].reshape(-1)
    w.write(Window(r0, c0, h, wd), f(data["merged"]), f(data["fine"]), f(data["change"]),
            f(data["valid"]), probs=data["q"][(slice(None),) + sl].reshape(9, -1))
    assert list(tmp_path.glob("*.scratch.tif"))
    w.abort()
    assert not list(tmp_path.iterdir())
    w.abort()                                                    # idempotent


def test_no_cog_writes_the_v10_layout(tmp_path, data):                  # noqa: F811
    _write(tmp_path, data, cog=False)
    assert not list(tmp_path.glob("*.scratch.tif"))
    with rasterio.open(tmp_path / "t_merged2.tif") as ds:
        assert ds.profile["compress"].lower() == "deflate" and ds.block_shapes[0] == (256, 256)
        assert ds.tags(ns="rio_overview")["resampling"] == "nearest"


# ------------------------------------------------ change 2: all-nodata tiles

class NoValid(FakeEns):
    def __call__(self, q18, q24):
        m, f, c, v = super().__call__(q18, q24)
        return m, f, c, torch.zeros_like(v)


@pytest.mark.parametrize("cog", [True, False])
@pytest.mark.parametrize("staged", [True, False])
def test_all_nodata_tile_publishes_no_rasters(tmp_path, cog, staged):
    reader, idx = build_world(1)
    out, stage = tmp_path / "out", tmp_path / "stage"
    res = run(T.run_tiles(KEYS[:1], reader, NoValid(), out, idx, overviews=True, cog=cog,
                          layout="zone", staging_dir=stage if staged else None, config=CFG,
                          prob_compress=None))
    assert res["shards_empty"] == 1
    files = sorted(p.name for p in out.rglob("*") if p.is_file()
                   and "_failures" not in p.parts)
    assert files == [f"{stem(0)}.json"]                  # the record alone
    rec = json.loads((out / "32N" / f"{stem(0)}.json").read_text())
    assert rec["status"] == "empty_all_nodata" and rec["paths"] == {}
    assert rec["valid_pixels"] == 0 and rec["counts"] and rec["timing"] and rec["sources"]
    if staged:
        assert not list(stage.iterdir())
    assert T.tile_state(out, KEYS[0], CFG, "zone")[0] == "done"
    # resume: nothing is planned
    reader2, idx2 = build_world(1)
    res2 = run(T.run_tiles(KEYS[:1], reader2, NoValid(), out, idx2, layout="zone",
                           config=CFG))
    assert res2["shards_skipped"] == 1 and not reader2.calls


def test_all_nodata_with_probs_publishes_nothing(tmp_path, data):       # noqa: F811
    allbad = np.zeros_like(data["valid"])
    w = _write(tmp_path, data, valid_all=allbad, skip_empty=True)
    assert w.empty and not list(tmp_path.iterdir())


def test_aoi_writer_keeps_rasters_when_empty(tmp_path, data):           # noqa: F811
    _write(tmp_path, data, valid_all=np.zeros_like(data["valid"]), skip_empty=False)
    assert (tmp_path / "t_merged2.tif").exists()


def test_old_empty_record_with_paths_still_resumes(tmp_path):
    reader, idx = build_world(1)
    out = tmp_path / "out"
    out.mkdir()
    f = out / "old_merged2.tif"
    f.write_bytes(b"x")
    rec = {"status": "empty_all_nodata", "config": CFG, "paths": {"a": str(f)}}
    T.write_json_atomic(T.record_path(out, KEYS[0]), rec)
    assert T.tile_state(out, KEYS[0], CFG)[0] == "done"
    assert T.tile_state(out, KEYS[0], CFG, listing=T.DirListing())[0] == "done"
    f.write_bytes(b"")
    assert T.tile_state(out, KEYS[0], CFG)[0] == "todo"
    assert T.tile_state(out, KEYS[0], CFG, listing=T.DirListing())[0] == "todo"


# ----------------------------------------------- change 3: listing tile_state

def _synthetic_tree(root, layout):
    """One tile per scenario. Returns {key: scenario}."""
    keys = {}

    def key(i, zone="32N"):
        return f"s3://x/2018/{zone}/h{i}-{i}-0.tiff"

    def rec_for(k, status, paths, config=CFG):
        T.write_json_atomic(T.record_path(root, k, layout),
                            {"status": status, "config": config, "paths": paths,
                             "stem": T.tile_stem(k)})

    def mkfile(k, name, size=5):
        p = T.tile_dir(root, k, layout) / f"{T.tile_stem(k)}_{name}"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * size)
        return str(p)

    k = key(0, "32N"); keys[k] = "ok"
    rec_for(k, "ok", {"a": mkfile(k, "a.tif"), "b": mkfile(k, "b.tif")})
    k = key(1, "33N"); keys[k] = "empty with paths"
    rec_for(k, "empty_all_nodata", {"a": mkfile(k, "a.tif")})
    k = key(2, "32N"); keys[k] = "empty without paths"
    rec_for(k, "empty_all_nodata", {})
    k = key(3, "33N"); keys[k] = "zero size file"
    rec_for(k, "ok", {"a": mkfile(k, "a.tif"), "b": mkfile(k, "b.tif", 0)})
    k = key(4, "32N"); keys[k] = "missing file"
    rec_for(k, "ok", {"a": mkfile(k, "a.tif"),
                      "b": str(T.tile_dir(root, k, layout) / f"{T.tile_stem(k)}_gone.tif")})
    k = key(5, "33N"); keys[k] = "mismatch"
    rec_for(k, "ok", {"a": mkfile(k, "a.tif")}, config={**CFG, "seeds": 3})
    k = key(6, "32N"); keys[k] = "failed in log"
    fl = root / "_failures"
    fl.mkdir(parents=True, exist_ok=True)
    (fl / "failures_h_1_x.jsonl").write_text(json.dumps({"key": k}) + "\n")
    k = key(7, "33N"); keys[k] = "no record"
    k = key(8, "32N"); keys[k] = "non-terminal record"
    rec_for(k, "running", {})
    k = key(9, "33N"); keys[k] = "empty_no_2024"
    rec_for(k, "empty_no_2024", {})
    k = key(10, "34N"); keys[k] = "zone dir missing"
    k = key(11, "32N"); keys[k] = "unparseable record"
    p = T.record_path(root, k, layout)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("{not json")
    return keys


@pytest.mark.parametrize("layout", ["zone", "flat"])
def test_listing_tile_state_agrees_with_stat_version(tmp_path, layout):
    keys = _synthetic_tree(tmp_path, layout)
    ks = list(keys)
    old = {k: T.tile_state(tmp_path, k, CFG, layout) for k in ks}
    new = T.tile_states(tmp_path, ks, CFG, layout)
    serial = {k: T.tile_state(tmp_path, k, CFG, layout, T.DirListing()) for k in ks}
    assert new == old == serial
    states = {keys[k]: old[k][0] for k in ks}
    assert states == {"ok": "done", "empty with paths": "done",
                      "empty without paths": "done", "zero size file": "todo",
                      "missing file": "todo", "mismatch": "mismatch",
                      "failed in log": "todo", "no record": "todo",
                      "non-terminal record": "todo", "empty_no_2024": "done",
                      "zone dir missing": "todo", "unparseable record": "todo"}
    # the reports agree too, and the failed tile is counted as failed
    rep = T.status_report(tmp_path, ks, CFG, layout)
    assert rep["failed"] == 1 and rep["total"] == len(ks)
    assert rep["config_mismatch"] == 1 and rep["ok"] == 1 and rep["empty_all_nodata"] == 2
    assert [keys[k] for k in T.failed_keys(tmp_path, CFG, layout)] == ["failed in log"]


def test_listing_skips_records_that_are_not_listed(tmp_path, monkeypatch):
    keys = _synthetic_tree(tmp_path, "zone")
    reads = []
    real = T.read_record
    monkeypatch.setattr(T, "read_record", lambda p: (reads.append(p), real(p))[1])
    T.tile_states(tmp_path, list(keys), CFG, "zone")
    absent = {k for k, v in keys.items() if v in ("no record", "zone dir missing",
                                                  "failed in log")}
    assert not {T.record_path(tmp_path, k, "zone") for k in absent} & set(reads)


def test_listing_scans_each_directory_once(tmp_path, monkeypatch):
    keys = _synthetic_tree(tmp_path, "zone")
    calls = []
    real = os.scandir
    monkeypatch.setattr(os, "scandir", lambda p: (calls.append(str(p)), real(p))[1])
    T.tile_states(tmp_path, list(keys), CFG, "zone")
    assert len(calls) == len(set(calls)) and len(calls) <= 4


# ------------------------------------------------------------ review fixes

def test_listing_error_falls_back_to_stat(tmp_path, monkeypatch):
    """1: a transient scandir error must not turn finished tiles into todo."""
    keys = _synthetic_tree(tmp_path, "zone")
    ks = list(keys)
    old = {k: T.tile_state(tmp_path, k, CFG, "zone") for k in ks}
    real = os.scandir

    def flaky(p):
        if str(p).endswith("32N"):
            raise OSError(5, "Input/output error")
        return real(p)
    monkeypatch.setattr(os, "scandir", flaky)
    lst = T.DirListing()
    assert lst.exists(tmp_path / "32N" / "x") is None and not lst.listed(tmp_path / "32N" / "x")
    assert T.tile_states(tmp_path, ks, CFG, "zone") == old
    # a missing directory still means "empty"
    assert T.DirListing().exists(tmp_path / "nope" / "x") is False


def test_status_report_reads_failure_log_once(tmp_path, monkeypatch):
    """2"""
    keys = _synthetic_tree(tmp_path, "zone")
    calls = []
    real = T._failure_candidates
    monkeypatch.setattr(T, "_failure_candidates",
                        lambda d: (calls.append(1), real(d))[1])
    T.status_report(tmp_path, list(keys), CFG, "zone")
    assert len(calls) == 1


def test_listing_miss_is_rechecked_with_stat(tmp_path):
    """3: a file published after the scan is seen, by a real stat."""
    k = KEYS[0]
    out = tmp_path
    rp = T.record_path(out, k)
    f = out / "late_merged2.tif"
    T.write_json_atomic(rp, {"status": "ok", "config": CFG, "paths": {"a": str(f)}})
    lst = T.DirListing()
    assert lst.exists(rp) and T.tile_state(out, k, CFG, listing=lst)[0] == "todo"
    f.write_bytes(b"x")                    # appears after the snapshot
    assert not lst.size(f)                 # listing still says missing
    assert T.tile_state(out, k, CFG, listing=lst)[0] == "done"
    f.write_bytes(b"")
    assert T.tile_state(out, k, CFG, listing=T.DirListing())[0] == "todo"


def test_scratch_and_cogtmp_names_are_unique_and_cleaned(tmp_path, data, monkeypatch):  # noqa: F811
    a = ClassMapWriter(tmp_path, "t", geobox(), MERGED, FINE)
    b = ClassMapWriter(tmp_path, "t", geobox(), MERGED, FINE)
    assert not set(a.scratch.values()) & set(b.scratch.values())
    a.abort(); b.abort()
    # a failing COG copy leaves no temp behind and abort removes tracked temps
    c = ClassMapWriter(tmp_path, "t", geobox(), MERGED, FINE)
    tmp = tmp_path / ".t_merged2.tif.zz.cogtmp"
    tmp.write_bytes(b"x")
    c._tmps.append(tmp)
    c.abort()
    assert not list(tmp_path.iterdir())


def test_cog_replaces_existing_final(tmp_path, data):                   # noqa: F811
    (tmp_path / "t_merged2.tif").write_bytes(b"old")
    _write(tmp_path, data, prob=None)
    with rasterio.open(tmp_path / "t_merged2.tif") as ds:
        assert ds.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG"
    assert not [p for p in tmp_path.iterdir() if p.suffix in (".cogtmp",) or "scratch" in p.name]


@pytest.mark.parametrize("n", [1, 8, 15, 16, 17])
@pytest.mark.parametrize("cog", [True, False])
@pytest.mark.parametrize("prob", [None, "zstd"])
def test_small_rasters_do_not_overflow_overview_levels(tmp_path, n, cog, prob):
    from affine import Affine
    from odc.geo.geobox import GeoBox

    from inferenceengine.grid import Window
    gb = GeoBox((n, n), Affine(10, 0, 500000, 0, -10, 6600000), "EPSG:32632")
    w = ClassMapWriter(tmp_path, "s", gb, MERGED, FINE, prob_compress=prob,
                       group=GROUP if prob else None, cog=cog)
    z = np.zeros(n * n, np.uint8)
    w.write(Window(0, 0, n, n), z, z, z, np.ones(n * n, bool),
            probs=np.full((9, n * n), 11, np.uint8) if prob else None)
    w.close()
    with rasterio.open(tmp_path / "s_merged2.tif") as ds:
        assert ds.read(1).shape == (n, n)
    if n >= 16:
        assert len(rasterio.open(tmp_path / "s_merged2.tif").overviews(1)) >= 4


def test_fit_levels_keeps_every_level_where_it_worked():
    from inferenceengine.writer import COG_LEVELS, PLAIN_LEVELS, _fit_levels
    assert _fit_levels(COG_LEVELS, 8192, 8192) == COG_LEVELS
    assert _fit_levels(PLAIN_LEVELS, 100, 100) == PLAIN_LEVELS
    assert _fit_levels(COG_LEVELS, 16, 16) == [2, 4, 8, 16]
    assert _fit_levels(COG_LEVELS, 15, 15) == [2, 4, 8, 16]


def test_failed_shard_publishes_nothing(tmp_path, monkeypatch):
    """6"""
    reader, idx = build_world(1)
    out, stage = tmp_path / "out", tmp_path / "stage"
    published = []
    real = T.publish
    monkeypatch.setattr(T, "publish", lambda f, d: (published.append(d), real(f, d))[1])
    real_close = ClassMapWriter.close
    shards = {}
    real_call = T._Router.__call__

    def spy(self, w):
        wr = real_call(self, w)
        shards[id(wr)] = self.shards[w.shard]
        return wr
    monkeypatch.setattr(T._Router, "__call__", spy)

    def close_then_fail(self, overviews=True):
        real_close(self, overviews)
        shards[id(self)].failed = RuntimeError("failed during close")   # lost the race
    monkeypatch.setattr(ClassMapWriter, "close", close_then_fail)
    run(T.run_tiles(KEYS[:1], reader, FakeEns(), out, idx, staging_dir=stage,
                    layout="zone", config=CFG))
    assert not published and not list(out.rglob("*.tif"))
    assert not list(out.rglob(f"{stem(0)}.json"))
    assert not list(stage.iterdir())


def test_missing_writer_file_fails_the_tile(tmp_path, monkeypatch):
    """7: an ok record never names an incomplete file set."""
    reader, idx = build_world(1)
    out, stage = tmp_path / "out", tmp_path / "stage"
    real_close = ClassMapWriter.close

    def close_losing_qml(self, overviews=True):
        real_close(self, overviews)
        self.paths["change"].with_suffix(".qml").unlink()
    monkeypatch.setattr(ClassMapWriter, "close", close_losing_qml)
    res = run(T.run_tiles(KEYS[:1], reader, FakeEns(), out, idx, staging_dir=stage,
                          layout="zone", config=CFG))
    assert res["shards_failed"] == 1 and res["shards_ok"] == 0
    assert not list(out.rglob("*_change.tif")) and not list(out.rglob(f"{stem(0)}.json"))
    assert not list(stage.iterdir())


def test_run_stream_aborts_writer_when_close_fails(tmp_path, monkeypatch):
    """8"""
    from inferenceengine import engine as E
    reader, idx = build_world(1)
    created = []
    real_init = ClassMapWriter.__init__

    def spy(self, *a, **k):
        real_init(self, *a, **k); created.append(self)
    monkeypatch.setattr(ClassMapWriter, "__init__", spy)
    monkeypatch.setattr(ClassMapWriter, "close",
                        lambda self, overviews=True: (_ for _ in ()).throw(OSError("boom")))
    from inferenceengine.tiles import plan_tile
    stem_, gb, windows, tiles = run(plan_tile(KEYS[0], reader, idx))

    async def fake_resolve(bbox, rd, ix):
        return gb, tiles, windows
    monkeypatch.setattr(E, "resolve", fake_resolve)
    with pytest.raises(OSError):
        run(E.run_stream((0, 0, 1, 1), reader, FakeEns(), tmp_path, "x", index=idx))
    assert created and created[0].closed
    assert not list(tmp_path.glob("*.tif")) and not list(tmp_path.glob("*.scratch*"))
