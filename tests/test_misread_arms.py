"""XP11: misread-row selection, dose matching, the class-conditional memory gate, big reaches."""
from __future__ import annotations

import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import build_misread_arms as M  # noqa: E402
import build_river_bed_pool as B  # noqa: E402
import infer_nature4 as I  # noqa: E402


def _scores(n=300, seed=0):
    rng = np.random.default_rng(seed)
    c9 = rng.choice([M.AA, M.CC, "Nature -> Nature"], n, p=[0.1, 0.1, 0.8])
    split = np.where(np.arange(n) < 240, "train", "holdout")
    pid = [f"p{i}" for i in range(n)]
    s = pd.DataFrame({"PLOTID": pid, "split": split, "c9": c9, "reach_id": [f"r{i % 20}" for i in range(n)],
                      "valid": True})
    pool_of = {p: ("rvt_x" if sp == "train" else "rvh_x") for p, sp in zip(pid, split)}
    return s, pool_of


def test_selection_never_returns_holdout_and_filters_class():
    s, pool_of = _scores()
    sel = M.select_misreads(s[s.split == "train"], [M.AA], pool_of)
    assert (sel.c9 == M.AA).all() and (sel.split == "train").all()
    full = M.select_misreads(s, [M.AA], pool_of)               # holdout rows are dropped, not selected
    assert (full.split == "train").all() and len(full) == len(sel)
    bad = {**pool_of, s[s.split == "holdout"].PLOTID.iloc[0]: "rvt_x"}   # a holdout row filed as train
    with pytest.raises(AssertionError):
        M.select_misreads(s, [M.AA, M.CC, "Nature -> Nature"], bad)


def test_dose_matching_is_exact():
    s, pool_of = _scores()
    s = s[s.split == "train"]
    pl = M.plan(s, pool_of, r3_total=46.45)
    for q in (25, 50, 100):
        ids, w, _ = pl[f"H_aaq{q}"]
        cids, cw, _ = pl[f"H_rdq{q}"]
        assert len(ids) == len(cids) and w == cw                # same rows, same weight => same total
        assert abs(w * len(ids) - min(len(ids), q / 100 * 46.45)) < 1e-9
    ids, w, _ = pl["H_aa05"]
    assert w == 0.05 and len(pl["H_rd05"][0]) == len(ids)
    a3, w3, _ = pl["H_acq50"]
    assert abs(w3 * len(a3) - 0.5 * 46.45) < 1e-9 or w3 == 1.0


def test_control_is_drawn_from_whole_pool_and_deterministic():
    s, pool_of = _scores()
    tid = [p for p, q in pool_of.items() if q == "rvt_x"]
    a, b = M.matched_control(tid, 30, 3), M.matched_control(tid, 30, 3)
    assert (a == b).all() and len(set(a)) == 30 and set(a) <= set(tid)
    assert len(set(a) - set(s[s.c9 == M.AA].PLOTID)) > 0     # not restricted to misreads


def test_add_rows_refuses_duplicates():
    base = pd.DataFrame({"PLOTID": ["a"], "label": ["Nature -> Nature"], "weight": [1.0], "known": [2]})
    out = M.add_rows(base, ["b", "c"], 0.1)
    assert len(out) == 3 and out.weight.iloc[-1] == 0.1 and (out.known.iloc[1:] == 2).all()
    with pytest.raises(AssertionError):
        M.add_rows(base, ["a"], 0.1)


def test_restrict_gate_acts_only_on_aa_pixels():
    n = 4
    names = ["Artificial -> Artificial", "Cropland -> Cropland", "Nature -> Nature"]
    # four-class fine rows: members' within-group posteriors
    classes = sorted(set(names))
    within = np.eye(3, dtype="float64")[[0, 1, 2, 0]]       # px0 AA, px1 CC, px2 NN, px3 AA
    fine = {"m": (within, classes)}
    q = np.zeros((n, 4), "float32")
    q[:, I.LEVEL.index("other")] = [0.9, 0.9, 0.0, 0.9]      # AA and CC both live in "other"
    q[:, I.LEVEL.index("stable")] = [0.1, 0.1, 1.0, 0.1]
    g = np.ones(n, "float32")
    g2 = I.restrict_gate(g, q, fine, "AA")
    p9, u9 = I.compose_nine(q, fine)
    assert u9 == classes
    assert (p9.argmax(1) == [0, 1, 2, 0]).all()
    assert g2.tolist() == [1.0, 0.0, 0.0, 1.0]
    # four-class loss under a nine-class A->A arg-max: the gate must not fire
    q2 = q.copy()
    q2[3] = 0.0; q2[3, I.LEVEL.index("loss")] = 0.5; q2[3, I.LEVEL.index("other")] = 0.45; q2[3, I.LEVEL.index("stable")] = 0.05
    assert I.restrict_gate(g, q2, fine, "AA").tolist() == [1.0, 0.0, 0.0, 0.0]
    # invalid pixels never count
    assert I.restrict_gate(g, q, fine, "AA", np.array([1, 1, 1, 0], bool)).tolist() == [1.0, 0.0, 0.0, 0.0]


def test_big_reaches_holdout_buffer(tmp_path, monkeypatch):
    rng = np.random.default_rng(2)
    n = 2500
    c = pd.DataFrame({"block": rng.choice([f"b{i}" for i in range(30)], n),
                      "lon": rng.uniform(-170, 170, n), "lat": rng.uniform(-50, 70, n),
                      "env": 2, "braided": rng.uniform(0, 100, n), "wc": rng.choice([10, 30, 60], n)})
    monkeypatch.setattr(B, "OUT", tmp_path)
    c.to_csv(tmp_path / "cb.csv", index=False)
    old = pd.DataFrame({"reach_id": ["o1", "o2"], "split": ["train", "holdout"], "lon": [0.0, 90.0],
                        "lat": [0.0, 10.0], "block": "x"})
    old.to_csv(tmp_path / "reaches.csv", index=False)
    old.iloc[:1].to_csv(tmp_path / "reaches_r80n.csv", index=False)
    monkeypatch.setattr(B, "patch_centres", lambda: np.array([[0.0, 60.0]]))
    a = Namespace(cand_file="cb.csv", patch_sep_km=50, min_sep_km=30, seed=0, n_reaches=120, holdout_share=0.2, braided_share=0.3,
                  bare_share=0.25, hold_buffer_km=200, hold_radius_km=300, n_hold_centres=4, tag="t", known_reaches=[])
    B.stage_big(a)
    r = pd.read_csv(tmp_path / "reaches_t.csv")
    allr = pd.concat([old, r])
    tr, ho = allr[allr.split == "train"], allr[allr.split == "holdout"]
    assert len(ho) >= 3 and len(tr) >= 20
    d = B.hav(tr.lon.values[:, None], tr.lat.values[:, None], ho.lon.values[None], ho.lat.values[None])
    assert d.min() >= 200
    pw = B.hav(r.lon.values[:, None], r.lat.values[:, None], r.lon.values[None], r.lat.values[None]) + np.eye(len(r)) * 1e9
    assert pw.min() >= 30


def test_eligible_reaches_respects_buffer():
    r = pd.DataFrame({"reach_id": ["a", "b", "c", "h"], "split": ["train", "train", "train", "holdout"],
                      "lon": [0.0, 1.0, 10.0, 0.5], "lat": [0.0, 0.0, 0.0, 0.0]})
    assert M.eligible_reaches(r, 200) == {"c"}


def test_plan_restricts_to_eligible_reaches():
    s, pool_of = _scores()
    s = s[s.split == "train"]
    elig = {"r0", "r1", "r2", "r3", "r4"}
    pl = M.plan(s, pool_of, 46.45, eligible=elig)
    ok = set(s[s.reach_id.isin(elig)].PLOTID)
    for k, (ids, w, kind) in pl.items():
        assert set(ids) <= ok, k


def test_stratified_and_reach_matched_controls():
    n = 400
    rng = np.random.default_rng(5)
    ids = [f"q{i}" for i in range(n)]
    ann = pd.DataFrame({"wc": rng.choice([10, 30, 60], n, p=[.5, .3, .2]), "dw_bare": rng.uniform(0, 0.6, n),
                        "dw_built": rng.uniform(0, 0.2, n)}, index=ids)
    reach = pd.Series([f"r{i % 40}" for i in range(n)], index=ids)
    aa = [i for i in ids if ann.loc[i, "wc"] == 60][:30]
    c = M.stratified_control(ann, aa, ids, 1)
    assert len(c) == 30 and not set(c) & set(aa)
    key = lambda d: sorted(zip(d.wc, d.dw_bare > 0.3))  # noqa: E731
    assert key(ann.loc[c]) == key(ann.loc[aa])                  # identical stratum counts
    r = M.reach_matched_control(reach, aa, ids, 1)
    assert not set(r) & set(aa) and len(r) == 30
    prof_a = sorted(reach.loc[aa].value_counts().to_numpy())
    prof_r = sorted(reach.loc[r].value_counts().to_numpy())
    assert prof_a == prof_r                                     # same per-reach multiplicity
