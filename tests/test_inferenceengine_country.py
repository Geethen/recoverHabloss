"""``country``: output-grid inference equals tile inference + an exact mosaic."""
from __future__ import annotations

import asyncio
from collections import Counter

import numpy as np
import pytest
import rasterio
from affine import Affine
from pyproj import Transformer
from shapely.geometry import Polygon

import inferenceengine.blockmosaic as B
import inferenceengine.country as C
from inferenceengine.grid import SourceTile

N = 2048


def _cls(q18, q24):
    """A stand-in network: any per-pixel function of both years."""
    return ((q18.astype(np.int32).sum(0) * 3 + q24.astype(np.int32).sum(0) * 7) % 9).astype("uint8")


class Reader:
    bytes = 0

    def __init__(self, data):
        self.data, self.reads, self.fail = data, Counter(), 0

    async def read_block(self, t, bx, by):
        await asyncio.sleep(0)
        if self.fail:
            self.fail -= 1
            raise OSError("reset")
        self.reads[t.path, bx, by] += 1
        b = t.block
        return self.data[t.path][:, by * b:(by + 1) * b, bx * b:(bx + 1) * b].copy()


class Fast:
    dev, fallbacks, oom_backoffs = "cpu", 0, 0

    def dispatch(self, a, b, probs):
        c = _cls(a, b)
        return {"c": c, "p": np.stack([c, c + 1]).astype("uint8")}


class Gpu(C.Gpu):
    _pin = staticmethod(lambda a: a)

    def dispatch(self, a, b):
        return self.fast.dispatch(a, b, True)

    def collect(self, res, a, b):
        return res


SPECS = [dict(name="c", key="c", row=None, dtype="uint8", nodata=255, predictor=1, classes=list("abcdefghi"),
              colors={}, colormap={0: (1, 2, 3, 255), 255: (0, 0, 0, 0)}),
         dict(name="p_one", key="p", row=1, dtype="uint8", nodata=255, predictor=2, stack="p",
              description="one & two", scale=0.01, tags={"units": "percent"})]


@pytest.fixture(scope="module")
def world():
    """A south-up 33N tile and a north-up 32N tile overlapping at 12 E."""
    rng = np.random.default_rng(1)
    at = lambda e: Transformer.from_crs(4326, e, always_xy=True).transform(12.0, 62.0)   # noqa: E731
    data, tiles = {}, {}
    for epsg, dx, e in ((32633, -3000, 10), (32632, -16000, -10)):
        x, y = (round(v, -1) for v in at(epsg))
        for yr in C.YEARS:
            p = f"{epsg}_{yr}"
            a = rng.integers(-127, 127, (64, N, N), dtype=np.int8)
            a[:, rng.random((N, N)) < 0.05] = -128                 # whole-pixel nodata
            a[3, 500:520, 500:900] = -128                          # one band only: still invalid
            data[p] = a
            tiles.setdefault(epsg, {})[yr] = [SourceTile(
                path=p, year=yr, epsg=epsg, width=N, height=N, block=1024, a=10, c=x + dx,
                e=e, f=y - 10000 if e > 0 else y + 10000)]
    x, y = at(32633)
    region = Polygon([(x - 9000, y - 12000), (x + 9000, y - 16000), (x + 12000, y + 9000), (x, y + 12000), (x - 8000, y + 8000)])
    return data, tiles, region


def _run(world, folder, reader, monkeypatch, strip=1024, tmp=None):
    data, tiles, region = world
    monkeypatch.setattr(C, "Gpu", Gpu)
    monkeypatch.setattr(C, "STRIP", strip)
    T, H, W = B.grid_of(region.bounds)
    zones = [C.Zone(e, tiles[e], 32633) for e in (32633, 32632)]
    planned, uses = C.plan(region, zones, T, H, W)
    folder.mkdir(exist_ok=True)
    st = asyncio.run(C.infer(planned, uses, SPECS, reader, Fast(), region, zones, T, 32633, H, W, folder, True,
                             prefetch=6, writers=3, tmp=tmp))
    return T, H, W, st


def _reference(world, tmp_path, T, H, W):
    """Infer each tile on its own grid, then blockmosaic.join."""
    data, tiles, region = world
    src = []
    for e in (32633, 32632):
        t = tiles[e][2018][0]
        a, b = data[f"{e}_2018"], data[f"{e}_2024"]
        c = np.where((a != -128).all(0) & (b != -128).all(0), _cls(a, b), 255).astype("uint8")
        if t.e > 0:
            c = c[::-1]
        top = t.f + (N * 10 if t.e > 0 else 0)
        p = tmp_path / f"t{e}.tif"
        with rasterio.open(p, "w", driver="GTiff", height=N, width=N, count=1, dtype="uint8", nodata=255,
                           crs=f"EPSG:{e}", transform=Affine(10, 0, t.c, 0, -10, top)) as d:
            d.write(c, 1)
        src.append(({"c": str(p)}, e))
    B.join([B.Out("c", "c", 1, tmp_path / "ref.tif", 255)], src, 32633, T, H, W, region, workers=2)
    with rasterio.open(tmp_path / "ref.tif") as d:
        return d.read(1)


def test_equals_tiles_then_mosaic_and_survives_a_kill(world, tmp_path, monkeypatch):
    work, out = tmp_path / "w", tmp_path / "o"
    rd = Reader(world[0])
    T, H, W, st = _run(world, work, rd, monkeypatch)
    assert max(rd.reads.values()) == 1                               # every block fetched once
    # kill: two strips lose their journal, one of them its file too
    js = sorted(work.glob("[0-9]*.json"))
    js[0].unlink(); js[1].unlink(); (work / f"{js[1].stem}_c.pack").unlink()
    keep = (work / f"{js[2].stem}_c.pack").stat().st_mtime_ns
    _, _, _, st2 = _run(world, work, Reader(world[0]), monkeypatch)
    assert 0 < st2["windows"] < st["windows"]
    assert (work / f"{js[2].stem}_c.pack").stat().st_mtime_ns == keep
    recs = C.finish(SPECS, work, out, "n", T, 32633, H, W, jobs=2)
    ref = _reference(world, tmp_path, T, H, W)
    with rasterio.open(out / "n_c.tif") as d:
        got = d.read(1)
        assert d.nodata == 255 and d.colormap(1)[0] == (1, 2, 3, 255) and d.transform == T
        assert d.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG"
    assert (ref != 255).sum() > 1_000_000
    assert (got != ref).mean() < 1e-5                                # exact rounding ties only
    assert sum(recs[0]["pixels"].values()) == (got != 255).sum()
    with rasterio.open(out / "n_p_one.tif") as d:
        p = d.read(1)
        assert d.descriptions == ("one & two",) and d.scales == (0.01,) and d.tags()["units"] == "percent"
    assert ((p == 255) == (got == 255)).all() and (p[got != 255] == got[got != 255] + 1).all()
    assert (out / "n_p.vrt").exists() and (out / "n_c.qml").exists()
    assert not list(work.glob("*_c.pack"))                            # strips go once the COG is safe
    assert C.finish(SPECS, work, out, "n", T, 32633, H, W) == recs   # and a second finish is a no-op


def test_strips_on_another_drive_give_the_same_files(world, tmp_path, monkeypatch):
    a, b, t = (tmp_path / k for k in "abt")
    t.mkdir()
    T, H, W, _ = _run(world, a, Reader(world[0]), monkeypatch)
    _run(world, b, Reader(world[0]), monkeypatch, tmp=t)
    assert not list(t.iterdir()) and not list(b.glob(".*"))          # moved as each strip closed
    assert sorted(f.name for f in a.iterdir()) == sorted(f.name for f in b.iterdir())
    C.finish(SPECS, a, tmp_path / "oa", "n", T, 32633, H, W)
    C.finish(SPECS, b, tmp_path / "ob", "n", T, 32633, H, W, tmp=t)
    with rasterio.open(tmp_path / "oa/n_c.tif") as x, rasterio.open(tmp_path / "ob/n_c.tif") as y:
        assert (x.read(1) == y.read(1)).all()


def test_a_failed_read_is_retried_then_fatal(world, tmp_path, monkeypatch):
    real = asyncio.sleep
    monkeypatch.setattr(C.asyncio, "sleep", lambda s: real(0))
    rd = Reader(world[0]); rd.fail = 2
    _run(world, tmp_path / "a", rd, monkeypatch)
    rd = Reader(world[0]); rd.fail = 10**9
    with pytest.raises(OSError):
        _run(world, tmp_path / "b", rd, monkeypatch)


def test_a_damaged_strip_is_inferred_again(world, tmp_path, monkeypatch):
    """Missing, truncated and unreadable strips are redone; sound ones are kept."""
    work, out = tmp_path / "w", tmp_path / "o"
    T, H, W, st = _run(world, work, Reader(world[0]), monkeypatch)
    assert C.drop_damaged(work, out, "n") == []
    C.finish(SPECS, work, tmp_path / "ref", "n", T, 32633, H, W)
    for f in work.iterdir():
        f.unlink()
    _run(world, work, Reader(world[0]), monkeypatch)
    js = sorted(work.glob("[0-9]*.json"))
    cut = work / f"{js[0].stem}_c.pack"
    for k, damage in enumerate((lambda: cut.write_bytes(cut.read_bytes()[:-1]),
                                (work / f"{js[1].stem}_p_one.npz").unlink,
                                lambda: js[2].write_text("{"))):
        damage()
        assert C.drop_damaged(work, out, "n") == [int(js[k].stem)]
        _, _, _, st2 = _run(world, work, Reader(world[0]), monkeypatch)
        assert 0 < st2["windows"] < st["windows"]
        assert C.drop_damaged(work, out, "n") == []
    C.finish(SPECS, work, out, "n", T, 32633, H, W)
    for k in ("c", "p_one"):
        with rasterio.open(out / f"n_{k}.tif") as x, rasterio.open(tmp_path / f"ref/n_{k}.tif") as y:
            assert (x.read(1) == y.read(1)).all()


def test_an_assembled_product_needs_no_strip_files(world, tmp_path, monkeypatch):
    """Killed between two products: the first one's strips are gone on purpose."""
    work, out = tmp_path / "w", tmp_path / "o"
    T, H, W, _ = _run(world, work, Reader(world[0]), monkeypatch)
    C.finish(SPECS[:1], work, out, "n", T, 32633, H, W)
    assert not list(work.glob("*_c.pack")) and C.drop_damaged(work, out, "n") == []
    (out / "n_c.tif").unlink()                                       # but not if the product is lost too
    assert C.drop_damaged(work, out, "n")


def test_journals_without_sizes_still_resume(world, tmp_path, monkeypatch):
    import json
    work = tmp_path / "w"
    _run(world, work, Reader(world[0]), monkeypatch)
    js = sorted(work.glob("[0-9]*.json"))
    for j in js:
        d = json.loads(j.read_text()); del d["sizes"]; j.write_text(json.dumps(d))
    assert C.drop_damaged(work, tmp_path, "n") == []
    (work / f"{js[0].stem}_c.pack").unlink()
    assert C.drop_damaged(work, tmp_path, "n") == [int(js[0].stem)]


def test_out_of_memory_halves_the_sub_batch_and_retries():
    import torch

    from inferenceengine.fastnature4 import MIN_SUB_BATCH, with_backoff

    class F:
        sub_batch, oom_backoffs = 65_536, 0
    f, seen = F(), []

    def fn(limit):
        seen.append(f.sub_batch)
        if f.sub_batch > limit:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return "ok"
    assert with_backoff(f, fn, 20_000) == "ok"
    assert seen == [65_536, 32_768, 16_384] and f.oom_backoffs == 2
    with pytest.raises(torch.cuda.OutOfMemoryError):
        with_backoff(f, fn, 0)
    assert f.sub_batch == MIN_SUB_BATCH
    with pytest.raises(ValueError):                                  # nothing else is retried
        with_backoff(f, lambda: (_ for _ in ()).throw(ValueError("x")))


def test_invalid_means_any_band_in_either_year():
    a = np.zeros((64, 4), np.int8); b = a.copy()
    a[5, 1] = -128; b[60, 2] = -128
    ok = np.empty(4, bool)
    C._valid(a, b, np.arange(4, dtype=np.int32), ok)
    assert ok.tolist() == [True, False, False, True]
    assert (a[:, 1] == -128).all() and (b[:, 1] == -128).all()      # blanked, so another zone can fill it


def test_lac_thresholds_at_the_edges():
    """Read off the calibrated sets, including always-in and never-in classes."""
    from inferenceengine.fastnature4 import lac_thresholds
    t = np.array([0.0, 0.3, np.inf, 0.0197])
    e = {"method": "lac|class", "tag": "x", "classes": list("abcd"), "fn": lambda P: P >= t}
    got = lac_thresholds(e)
    assert got[0] == 0 and np.isinf(got[2]) and np.allclose(got[[1, 3]], t[[1, 3]], atol=1e-12)
    with pytest.raises(SystemExit):
        lac_thresholds({**e, "method": "lac|predclass"})
