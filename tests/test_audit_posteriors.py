import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit_posteriors import entropy_mi  # noqa: E402


def test_uniform_is_log_k():
    k = 4
    p = np.full((3, 2, k), 1 / k)
    h, mi = entropy_mi(p)
    assert np.allclose(h, np.log(k)) and np.allclose(mi, 0)


def test_identical_seeds_zero_mi():
    row = np.array([0.7, 0.2, 0.1])
    p = np.tile(row, (5, 1, 1))
    h, mi = entropy_mi(p)
    assert np.allclose(mi, 0)
    assert np.allclose(h, -(row * np.log(row)).sum())


def test_disagreeing_onehots_mi_log2():
    p = np.array([[[1.0, 0.0]], [[0.0, 1.0]]])
    h, mi = entropy_mi(p)
    assert np.allclose(h, np.log(2)) and np.allclose(mi, np.log(2))
