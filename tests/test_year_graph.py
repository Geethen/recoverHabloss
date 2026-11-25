"""Tests for src/year_graph.py (Cayley-graph year encoder)."""
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from year_graph import (YearGraphEncoder, cayley_size, cayley_sl2,  # noqa: E402
                        smallest_cayley_n, year_graph_adjacency)


def _bfs(adj, s):
    dist = {s: 0}
    q = deque([s])
    while q:
        u = q.popleft()
        for v in np.nonzero(adj[u])[0]:
            if int(v) not in dist:
                dist[int(v)] = dist[u] + 1
                q.append(int(v))
    return dist


def test_sizes():
    assert [cayley_size(n) for n in (2, 3, 4, 5)] == [6, 24, 48, 120]
    assert smallest_cayley_n(7) == 3 and smallest_cayley_n(6) == 2


def test_cayley3():
    a = cayley_sl2(3)
    assert a.shape == (24, 24) and (a == a.T).all() and a.diagonal().sum() == 0
    assert (a.sum(1) == 4).all()
    ecc = [max(_bfs(a, s).values()) for s in range(24)]
    assert all(len(_bfs(a, s)) == 24 for s in range(24))
    print("n=3 diameter", max(ecc))
    assert max(ecc) <= 4


def test_cayley5():
    a = cayley_sl2(5)
    assert (a.sum(1) == 4).all() and len(_bfs(a, 0)) == 120


def test_adjacency_kinds():
    adj, real = year_graph_adjacency("cayley", 7)
    assert adj.shape == (24, 24) and len(set(real)) == 7 and real.min() >= 0 and real.max() < 24
    adj, real = year_graph_adjacency("fc", 7)
    assert (adj.sum(1) == 6).all() and (real == np.arange(7)).all()
    assert year_graph_adjacency("none", 7)[0].sum() == 0


@pytest.mark.parametrize("kind", ["cayley", "fc", "none"])
def test_encoder(kind):
    enc = YearGraphEncoder(10, 7, kind=kind).eval()
    x = torch.randn(8, 7, 10)
    y = enc(x)
    assert y.shape == (8, 64) and (y == 0).all()
    enc.train()
    torch.nn.init.normal_(enc.out.weight)
    out = enc(x)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert enc.proj.weight.grad.abs().sum() > 0


def test_none_permutation_invariant():
    enc = YearGraphEncoder(10, 7, kind="none", pos=False).eval()
    torch.nn.init.normal_(enc.out.weight)
    x = torch.randn(4, 7, 10)
    p = torch.randperm(7)
    assert torch.allclose(enc(x), enc(x[:, p]), atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no cuda")
def test_cuda():
    enc = YearGraphEncoder(10, 7).cuda()
    assert enc(torch.randn(2, 7, 10, device="cuda")).shape == (2, 64)


# --------------------------------------------------------------------------
# Wiring in src/model_zoo.py: siam_years / aef_siam_years / _SiameseTrunk.years
# --------------------------------------------------------------------------
import types  # noqa: E402

import model_zoo  # noqa: E402
from model_zoo import HierarchicalSoftmaxNN, _TwoTowerTrunk  # noqa: E402

_BANDS = 4
_YEARS = list(range(2018, 2025))


def _aef_cols(drop=None, seed=0):
    cols = [f"A{b:02d}_{y}" for b in range(_BANDS) for y in _YEARS]
    cols += [f"A{b:02d}_diff" for b in range(_BANDS)]
    if drop:
        cols.remove(drop)
    rng = np.random.default_rng(seed)
    return [cols[i] for i in rng.permutation(len(cols))]


def _fake_model(cols):
    ns = types.SimpleNamespace(aef_columns=cols)
    ns._aef_siam_permutation = types.MethodType(
        HierarchicalSoftmaxNN._aef_siam_permutation, ns)
    return ns


def _mid(cols):
    return HierarchicalSoftmaxNN._aef_siam_mid_years(_fake_model(cols))


def test_mid_years_five_blocks_in_band_order():
    cols = _aef_cols()
    blocks = _mid(cols)
    assert len(blocks) == 5
    stem = lambda i: cols[i].rsplit("_", 1)[0]  # noqa: E731
    want = [f"A{b:02d}" for b in range(_BANDS)]
    for y, blk in zip(range(2019, 2024), blocks):
        assert [stem(i) for i in blk] == want
        assert all(cols[i].endswith(f"_{y}") for i in blk)


def test_mid_years_missing_band_raises():
    with pytest.raises(ValueError, match="2021"):
        _mid(_aef_cols(drop="A02_2021"))


def _build(cols, **kw):
    fake = _fake_model(cols)
    perm = fake._aef_siam_permutation()
    mid = HierarchicalSoftmaxNN._aef_siam_mid_years(fake)
    d_aef, d_tess, out_dim = len(cols), 5, 6
    net = _TwoTowerTrunk(
        d_aef=d_aef, d_tess=d_tess, out_dim=out_dim, modality_dropout=0.0,
        dropout=0.0, aef_siam_perm=perm, aef_siam_dim=8, aef_siam_hidden=(16, 8),
        aef_siam_years=kw.get("years", ("cayley", True, mid)), tess_width=0.05)
    return net.eval(), d_aef, d_tess, out_dim


def _x(n, d_aef, d_tess, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d_aef + d_tess + 2, generator=g)
    x[:, d_aef + d_tess:] = 1.0   # both modality masks present
    return x


def test_twotower_year_graph_forward_and_noop_at_init():
    cols = _aef_cols()
    net, d_aef, d_tess, out_dim = _build(cols)
    x = _x(6, d_aef, d_tess)
    with torch.no_grad():
        y = net(x)
        assert y.shape == (6, out_dim) and torch.isfinite(y).all()
        c2021 = cols.index("A01_2021")
        x2 = x.clone()
        x2[:, c2021] += 5.0
        assert torch.allclose(net(x2), y, atol=1e-6)      # zero-init output
        net.aef_tower.year_graph.out.weight.normal_(0, 0.5)
        assert not torch.allclose(net(x2), net(x), atol=1e-4)


def test_mid_years_do_not_reach_flat_extra_path():
    cols = _aef_cols()
    net, *_ = _build(cols)
    tower = net.aef_tower
    n_diff = sum(c.endswith("_diff") for c in cols)
    assert tower.d_extra == n_diff == _BANDS
    d_comb = 4 * 8 + 1 + 64
    assert tower.mixer[0].in_features == d_comb + n_diff


def test_year_graph_node_order():
    cols = _aef_cols()
    net, d_aef, d_tess, _ = _build(cols)
    tower = net.aef_tower
    seen = {}
    orig = tower.year_graph.forward

    def spy(nodes):
        seen["nodes"] = nodes.detach().clone()
        return orig(nodes)

    tower.year_graph.forward = spy
    x = _x(3, d_aef, d_tess)
    with torch.no_grad():
        net(x)
    nodes = seen["nodes"]
    assert nodes.shape == (3, 7, _BANDS)
    for k, y in enumerate(_YEARS):
        want = torch.stack([x[:, cols.index(f"A{b:02d}_{y}")]
                            for b in range(_BANDS)], dim=1)
        assert torch.equal(nodes[:, k], want), y


def test_no_year_graph_without_years():
    net, *_ = _build(_aef_cols(), years=None)
    assert not hasattr(net.aef_tower, "year_graph")
    assert net.aef_tower.years is None
