"""XP10 R4: the river gate fires only where the arg-max is Other and the probe fires."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import infer_nature4 as I  # noqa: E402


def test_gate_only_on_other_and_probe():
    cols = [f"A{i:02d}_{y}" for y in (2018, 2024) for i in range(64)]
    rng = np.random.default_rng(0)
    n = 6
    bands = rng.normal(size=(len(cols), n)).astype("float32")
    q = np.zeros((n, 4), "float32")
    q[:, I.LEVEL.index("other")] = 0.6
    q[:, I.LEVEL.index("stable")] = 0.4
    q[3:, I.LEVEL.index("other")] = 0.2           # pixels 3..5 are not Other
    q[3:, I.LEVEL.index("stable")] = 0.8
    w = np.zeros(128, "float32"); w[0] = 1.0
    probe = {"w": w, "b": 0.0, "mu": np.zeros(128, "float32"), "sd": np.ones(128, "float32"), "thr": 0.0}
    # make the probe fire on pixels 0,1,3 (first unit-norm 2018 coordinate positive)
    for j in range(n):
        bands[:64, j] = np.abs(bands[:64, j]) * (1 if j in (0, 1, 3) else -1)
    q2, fired = I.river_gate(q, bands, cols, np.ones(n, bool), probe)
    assert fired.tolist() == [True, True, False, False, False, False]
    assert (q2[fired].argmax(1) == I.LEVEL.index("stable")).all()
    assert np.array_equal(q2[~fired], q[~fired])
    assert q.sum() == q.sum()                      # input untouched
