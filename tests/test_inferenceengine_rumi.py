"""Offline tests for inferenceengine.rumi_io. Skipped unless rumi is importable.

    PYTHONPATH=~/.cache/inferenceengine/rumi_pkg $PY -m pytest tests/test_inferenceengine_rumi.py
"""
from __future__ import annotations

import asyncio

import numpy as np
import pytest

pytest.importorskip("rumi")

from inferenceengine import rumi_io  # noqa: E402
from inferenceengine.engine import YEARS  # noqa: E402
from inferenceengine.grid import Window  # noqa: E402

TRANSFORM = (10.0, 0.0, 500000.0, 0.0, -10.0, 6650000.0)
H, W, TILE = 150, 190, 64          # both edges clipped


@pytest.fixture(scope="module")
def patch(tmp_path_factory):
    d = tmp_path_factory.mktemp("rumi")
    paths = rumi_io.rumi_paths(d, "t")
    rng = np.random.default_rng(0)
    arrs = {}
    for y in YEARS:
        a = rng.integers(-128, 128, (64, H, W)).astype(np.int8)
        a[:, :10, :10] = -128
        rumi_io.encode(a, paths[y], TRANSFORM, 32632, y, tile=TILE)
        arrs[y] = a
    return paths, arrs


def test_describe_matches_grid(patch):
    paths, _ = patch
    t = asyncio.run(rumi_io.RumiPatchReader().describe(str(paths[2018]), 2018))
    assert (t.width, t.height, t.block, t.epsg) == (W, H, TILE, 32632)
    assert (t.a, t.c, t.e, t.f) == (10.0, 500000.0, -10.0, 6650000.0)


def test_every_block_including_edges(patch):
    paths, arrs = patch
    r = rumi_io.RumiPatchReader()

    async def go():
        t = await r.describe(str(paths[2024]), 2024)
        for by in range(-(-H // TILE)):
            for bx in range(-(-W // TILE)):
                got = await r.read_block(t, bx, by)
                want = arrs[2024][:, by * TILE:(by + 1) * TILE, bx * TILE:(bx + 1) * TILE]
                assert got.dtype == np.int8
                np.testing.assert_array_equal(got, want)
    asyncio.run(go())


def test_sub_aoi_offsets_come_from_the_plan(patch):
    """An AOI smaller than the patch must not read the patch's top-left corner."""
    from inferenceengine.grid import BlockRead
    paths, _ = patch
    t = asyncio.run(rumi_io.RumiPatchReader().describe(str(paths[2018]), 2018))
    # AOI origin at file pixel (70, 80): window (0, 0, 40, 50) sits in block (1, 1)
    br = BlockRead(t, 1, 1, (slice(6, 46), slice(16, 64)), (slice(0, 40), slice(0, 48)),
                   False)
    br2 = BlockRead(t, 2, 1, (slice(6, 46), slice(0, 2)), (slice(0, 40), slice(48, 50)),
                    False)
    w = Window(0, 0, 40, 50, reads={2018: [br, br2]})
    assert rumi_io.patch_window(w, 2018, str(paths[2018])) == (70, 80, 40, 50)
    with pytest.raises(ValueError):          # patch covers only part of the window
        rumi_io.patch_window(Window(0, 0, 40, 50, reads={2018: [br]}), 2018,
                             str(paths[2018]))


def _plan(paths, windows_rc):
    """Real plan reads for windows given in file coordinates (patch == AOI)."""
    from types import SimpleNamespace

    from affine import Affine

    from inferenceengine.grid import plan_windows
    r = rumi_io.RumiPatchReader()
    tiles = {y: [asyncio.run(r.describe(str(paths[y]), y))] for y in YEARS}
    r0, c0, h, w = windows_rc
    aff = Affine(10, 0, TRANSFORM[2] + 10 * c0, 0, -10, TRANSFORM[5] - 10 * r0)
    geobox = SimpleNamespace(transform=aff, shape=SimpleNamespace(y=h, x=w),
                             crs=SimpleNamespace(epsg=32632))
    return plan_windows(geobox, tiles, 2018)


def test_no_partial_files_left(patch):
    paths, _ = patch
    names = sorted(p.name for p in paths[2018].parent.iterdir())
    assert not [n for n in names if ".part" in n]
    assert all(rumi_io.header_path(p).exists() for p in paths.values())


@pytest.mark.parametrize("ahead", [1, 3])
def test_gpu_windows_bit_exact_and_ordered(patch, ahead):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    paths, arrs = patch
    r0, c0 = 21, 33                          # an AOI strictly inside the patch
    windows = _plan(paths, (r0, c0, 100, 120))
    assert len(windows) > 1
    got = list(rumi_io.gpu_windows(windows, paths, rumi_io.RumiPatchReader(),
                                   "cuda:0", ahead=ahead))
    assert [w for w, _ in got] == windows
    for w, q in got:
        for y in YEARS:
            assert q[y].device.type == "cuda" and q[y].dtype == torch.int8
            want = arrs[y][:, r0 + w.row0:r0 + w.row0 + w.height,
                           c0 + w.col0:c0 + w.col0 + w.width]
            np.testing.assert_array_equal(q[y].reshape(64, -1).cpu().numpy(),
                                          want.reshape(64, -1))
