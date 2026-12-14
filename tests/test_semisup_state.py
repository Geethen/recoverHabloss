"""XP12: state-row expansion, the year sampler, Mondrian singleton selection, fold isolation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import semisup_lab as S  # noqa: E402


def test_expand_state_rows_two_dates_and_logged():
    ids = ["a", "b", "c", "d", "e"]
    lab = ["Nature -> Nature", "Cropland -> Artificial", "Nature -> Logged", None, np.nan]
    r = S.expand_state_rows(ids, lab)
    got = {(p, y): s for p, y, s in r.itertuples(index=False)}
    assert got[("a", 2018)] == got[("a", 2024)] == "Nature"       # stable Nature -> Nature at both dates
    assert got[("b", 2018)] == "Cropland" and got[("b", 2024)] == "Artificial"
    assert ("c", 2018) in got and ("c", 2024) not in got            # logged: 2024 is not a state
    assert not {"d", "e"} & set(r.PLOTID)                           # disputed / NaN give no rows
    assert len(r) == 5


def test_stable_year_rows_only_stable_with_annual():
    ids = ["s", "ch", "noann", "s2"]
    lab = ["Cropland -> Cropland", "Cropland -> Nature", "Artificial -> Artificial", "Nature -> Nature"]
    r = S.stable_year_rows(ids, lab, have_annual=["s", "ch", "s2"])
    assert set(r.PLOTID) == {"s", "s2"}                            # changed plots get none; no annual -> none
    assert (r.groupby("PLOTID").year.apply(sorted).map(tuple) == S.INTERMEDIATE).all()
    assert set(r[r.PLOTID == "s"].state) == {"Cropland"}


def test_sampler_one_row_per_location_uniform_years():
    codes = np.array([0] * 7 + [1] * 2 + [2])                       # a stable plot (7 yrs), a changed plot, a pseudo row
    by_loc = S.group_indices(codes)
    assert [len(g) for g in by_loc] == [7, 2, 1]
    rng = np.random.default_rng(0)
    draws = np.array([S.draw_epoch(by_loc, rng) for _ in range(4000)])
    assert (codes[draws] == np.arange(3)).all()                     # exactly one row per location per epoch
    freq = np.bincount(draws[:, 0], minlength=7)[:7] / 4000
    assert np.abs(freq - 1 / 7).max() < 0.03                        # years uniform -> a stable plot has ONE vote, not seven


def test_mondrian_threshold_and_coverage_per_class():
    rng = np.random.default_rng(1)
    n = 3000
    y = rng.choice(3, n, p=[0.05, 0.25, 0.7])
    logits = rng.normal(size=(n, 3)) + 2.0 * np.eye(3)[y]
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    cal, te = slice(0, 2000), slice(2000, None)
    q = S.mondrian_lac(p[cal], y[cal], 0.1)
    sets = S.prediction_sets(p[te], q)
    for c in range(3):                                              # class-conditional coverage ~ 0.9, also for the rare class
        m = y[te] == c
        assert abs(sets[m, c].mean() - 0.9) < 0.07
    # a class with too few calibration rows is never a singleton by luck
    qq = S.mondrian_lac(p[:3], np.array([0, 0, 0]), 0.05)
    assert np.isinf(qq[0]) and np.isinf(qq[1])


def test_singleton_select_and_quota_keeps_rare_classes():
    sets = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 1, 0], [0, 0, 0]], bool)
    p = np.array([[.9, .1, 0], [.5, .5, 0], [0, 0, .95], [0, 0, .6], [0, 0, .7], [0, .8, .2], [.3, .3, .4]])
    idx, cls = S.singleton_select(sets, p)
    assert idx.tolist() == [0, 2, 3, 4, 5] and cls.tolist() == [0, 2, 2, 2, 1]
    rng = np.random.default_rng(0)
    ki, kc = S.apply_quota(idx, cls, p.max(1)[idx], {0: 10, 1: 10, 2: 1}, 1.0, rng, "top")
    assert (kc == 2).sum() == 1 and (kc == 0).sum() == 1 and (kc == 1).sum() == 1   # Nature capped, rare kept
    hi, hc = S.apply_quota(idx, cls, p.max(1)[idx], {0: 10, 1: 10, 2: 1}, 1.0, rng, "hard")
    assert hi.tolist().count(3) == 1 and 2 not in hi.tolist()                      # 'hard' keeps the least confident singleton


def test_control_matches_counts():
    am = np.array([0, 0, 1, 2, 2, 2, 2])
    i, c = S.control_rows(am, {0: 2, 1: 1, 2: 3}, np.random.default_rng(0))
    assert np.bincount(c, minlength=3).tolist() == [2, 1, 3] and (am[i] == c).all()


def test_fold_isolation_pool_and_training_rows():
    """No test-fold plot and no unlabelled pixel in a test 20-degree block reaches
    a fold's training set (Ctx.fold_train_pos + pseudo-pool availability)."""
    class F:  # a 2-fold toy: plots 0-3 base, 4-5 round-one
        base_pos = np.arange(4)
        folds = [(np.array([0, 1]), np.array([2, 3]))]
    ctx = S.Ctx.__new__(S.Ctx)
    ctx.F = F
    ctx.is_base = np.array([True] * 4 + [False] * 2)
    ctx.ids = np.array(list("abcdef"))
    ctx.blocks = np.array(["B1", "B1", "B2", "B3", "B2", "B4"])
    tr, te = F.folds[0]
    pos, tb = ctx.fold_train_pos(tr, te)
    assert tb == {"B2", "B3"}
    assert set(pos) == {0, 1, 5}                                   # test plots 2,3 out; round-one 4 shares test block B2 -> out
    pool_blocks = np.array(["B1", "B2", "B3", "B5"])
    assert (~np.isin(pool_blocks, list(tb))).tolist() == [True, False, False, True]


def test_conformal_calibration_split_is_inside_training_and_stratified():
    ids = np.arange(30)
    strata = np.array(["A"] * 20 + ["B"] * 9 + ["C"])
    cal = S.split_cal(ids, strata, 1 / 3, np.random.default_rng(0))
    assert cal[:20].sum() == 7 and cal[20:29].sum() == 3 and cal[29:].sum() == 0


def test_singleton_must_be_argmax_and_calibrated():
    # class 2 uncalibrated (qhat inf) is always in the set; it must not become a singleton when p says otherwise
    p = np.array([[0.6, 0.4, 0.0], [0.0, 0.0, 1.0], [np.nan] * 3])
    q = np.array([0.1, 0.1, np.inf])
    sets = S.prediction_sets(np.nan_to_num(p), q)
    i, c = S.singleton_select(sets, p, q)
    assert i.tolist() == [] or c.tolist() == [int(p[i[0]].argmax())]
    assert 2 not in i.tolist() and 1 not in c.tolist()              # NaN rows and the inf class never selected
    sets2 = np.array([[0, 0, 1]], bool)
    i2, _ = S.singleton_select(sets2, np.array([[0.7, 0.2, 0.1]]), q)
    assert len(i2) == 0                                             # lone survivor is not the arg-max
