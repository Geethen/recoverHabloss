"""XP9 opt-in flags: the stable/other parity refit and the hard-negative memory gate."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("NATURE4_DEF", "crib")
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
pytest.importorskip("torch")

import infer_nature4 as N  # noqa: E402
import label_policy_lab as L  # noqa: E402


def test_parity_keeps_stable_and_other_sums_equal():
    rng = np.random.default_rng(0)
    n = 400
    truth = rng.choice(L.LEVEL, size=n, p=[0.1, 0.1, 0.5, 0.3]).astype(object)
    P = rng.dirichlet(np.ones(4), size=(3, n))
    for k, g in enumerate(L.LEVEL):                    # make the members informative
        P[:, truth == g, k] += rng.uniform(0.1, 0.6, size=(3, int((truth == g).sum())))
    P /= P.sum(-1, keepdims=True)
    rows = np.arange(n)
    W = L.fit_weights(P, truth, rows, parity=True)
    assert abs(W[:, 2].sum() - W[:, 3].sum()) < 1e-9
    assert W.shape == (3, 4)


def test_memory_gate_is_one_on_a_memory_vector_and_zero_on_an_orthogonal_one():
    cols = [f"A{i:02d}_{y}" for i in range(64) for y in (2018, 2024)]
    rng = np.random.default_rng(1)
    v18, v24 = rng.normal(size=64), rng.normal(size=64)
    mem = (np.hstack([v18 / np.linalg.norm(v18), v24 / np.linalg.norm(v24)])
           / np.sqrt(2.0))[None].astype("float32")
    w18, w24 = rng.normal(size=64), rng.normal(size=64)
    w18 -= v18 * (w18 @ v18) / (v18 @ v18)             # orthogonal in both years
    w24 -= v24 * (w24 @ v24) / (v24 @ v24)
    bands = np.zeros((len(cols), 3), "float32")
    for j, (a, b) in enumerate([(v18 * 3, v24 * 3), (w18, w24), (v18, v24)]):
        for i in range(64):
            bands[cols.index(f"A{i:02d}_2018"), j] = a[i]
            bands[cols.index(f"A{i:02d}_2024"), j] = b[i]
    valid = np.array([True, True, False])
    g, s = N.memory_gate(bands, cols, valid, mem, 0.8, 0.1)
    assert g[0] == pytest.approx(1.0, abs=1e-5) and g[1] == 0.0 and g[2] == 0.0
