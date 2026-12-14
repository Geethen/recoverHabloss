"""River-bed sampler (XP10): thinning, reach selection geometry, holdout separation."""
from __future__ import annotations

import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import build_river_bed_pool as B  # noqa: E402


def test_thin_respects_min_distance():
    rng = np.random.default_rng(0)
    lon = 10 + rng.uniform(0, 0.02, 400)
    lat = 45 + rng.uniform(0, 0.02, 400)
    keep = B.thin(lon, lat, 50.0, rng, 30)
    assert 1 < len(keep) <= 30
    x = np.radians(lon[keep]) * 6371000 * np.cos(np.radians(45))
    y = np.radians(lat[keep]) * 6371000
    d = np.hypot(x[:, None] - x[None], y[:, None] - y[None]) + np.eye(len(keep)) * 1e9
    assert d.min() >= 49.0


def test_reaches_split_is_spatially_disjoint(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    n = 600
    c = pd.DataFrame({"block": rng.choice([f"b{i}" for i in range(20)], n),
                      "lon": rng.uniform(-170, 170, n), "lat": rng.uniform(-50, 70, n),
                      "env": 2, "braided": rng.uniform(0, 100, n),
                      "wc": rng.choice([10, 30, 60], n)})
    monkeypatch.setattr(B, "OUT", tmp_path)
    c.to_csv(tmp_path / "candidates.csv", index=False)
    monkeypatch.setattr(B, "patch_centres", lambda: np.array([[0.0, 0.0]]))
    a = Namespace(patch_sep_km=50, seed=0, n_reaches=40, braided_share=0.3, bare_share=0.25, min_sep_km=50,
                  holdout_share=0.25)
    B.stage_reaches(a)
    r = pd.read_csv(tmp_path / "reaches.csv")
    tr, ho = r[r.split == "train"], r[r.split == "holdout"]
    assert len(ho) >= 8 and len(tr) >= 15
    d = B.hav(tr.lon.values[:, None], tr.lat.values[:, None], ho.lon.values[None], ho.lat.values[None])
    assert d.min() >= 2 * a.min_sep_km
    assert ho.block.is_unique
