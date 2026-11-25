"""``fit(base_stats=mask)``: standardisation and BatchNorm statistics from base rows only.

Low-weight hard-negative rows carry gradient but must not move the input mean/std
or the BatchNorm running statistics (XP9 E2). Checked: None is the unchanged path
(statistics over every row), a mask makes the standardisation exactly the base
rows' statistics, the running BatchNorm statistics differ from the all-rows fit,
and a mask that is all-False is refused.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
torch = pytest.importorskip("torch")

from model_zoo import HierarchicalSoftmaxNN  # noqa: E402

COLS = ("A00_2018", "A01_2018", "A00_2024", "A01_2024", "A00_diff")


def _data():
    rng = np.random.default_rng(0)
    n, n_hn = 160, 60
    X = rng.normal(size=(n + n_hn, len(COLS)))
    X[n:] += 3.0                                   # the hard negatives sit elsewhere
    y = np.array(["Nature -> Nature"] * 60 + ["Cropland -> Cropland"] * 40
                 + ["Nature -> Artificial"] * 30 + ["Cropland -> Artificial"] * 30
                 + ["Nature -> Nature"] * n_hn, dtype=object)
    w = np.r_[np.ones(n), np.full(n_hn, 0.1)]
    base = np.r_[np.ones(n, bool), np.zeros(n_hn, bool)]
    return pd.DataFrame(X, columns=COLS), y, w, base


def _fit(**kw):
    frame, y, w, base = _data()
    m = HierarchicalSoftmaxNN(list(COLS), arch="wide", loss="focal", epochs=4, seed=0)
    m.fit(frame, y, sample_weight=w, known=np.full(len(y), 2), **kw)
    return m, frame, base


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_default_standardises_over_every_row():
    m, frame, _ = _fit()
    assert np.allclose(m.mu, frame.to_numpy("float32").mean(0), atol=1e-5)


def test_mask_standardises_over_base_rows_only():
    m, frame, base = _fit(base_stats=_data()[3])
    X = frame.to_numpy("float32")[base]
    assert np.allclose(m.mu, X.mean(0), atol=1e-5)
    assert np.allclose(m.sd, X.std(0) + 1e-8, atol=1e-5)


def test_mask_moves_the_batchnorm_running_statistics():
    a, _, _ = _fit()
    b, _, _ = _fit(base_stats=_data()[3])
    bn = lambda m: [x.running_mean.clone() for x in m.trunk.modules()  # noqa: E731
                    if isinstance(x, torch.nn.BatchNorm1d)]
    assert any(not torch.allclose(p, q) for p, q in zip(bn(a), bn(b)))


def test_base_bn_false_leaves_batchnorm_alone():
    a, _, _ = _fit(base_stats=_data()[3], base_bn=False)
    b, _, _ = _fit(base_stats=_data()[3])
    bn = lambda m: [x.running_mean.clone() for x in m.trunk.modules()  # noqa: E731
                    if isinstance(x, torch.nn.BatchNorm1d)]
    assert any(not torch.allclose(p, q) for p, q in zip(bn(a), bn(b)))


def test_masked_bn_uses_base_row_statistics_and_leaves_no_trace():
    m, _, _ = _fit(base_stats=_data()[3], base_bn="masked")
    assert not any("forward" in x.__dict__ for x in m.trunk.modules())
    rm = [x.running_mean for x in m.trunk.modules() if isinstance(x, torch.nn.BatchNorm1d)]
    assert all(torch.isfinite(r).all() for r in rm)
    a, _, _ = _fit()
    ra = [x.running_mean for x in a.trunk.modules() if isinstance(x, torch.nn.BatchNorm1d)]
    assert any(not torch.allclose(p, q) for p, q in zip(rm, ra))


def test_empty_mask_is_refused():
    frame, y, w, _ = _data()
    m = HierarchicalSoftmaxNN(list(COLS), arch="wide", loss="focal", epochs=2, seed=0)
    with pytest.raises(AssertionError):
        m.fit(frame, y, sample_weight=w, known=np.full(len(y), 2),
              base_stats=np.zeros(len(y), bool))
