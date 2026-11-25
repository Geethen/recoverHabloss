"""Row weights and level masks for the label-policy refit (``fit(sample_weight=, known=)``).

`src/build_label_policies.py` writes arms whose rows carry a weight (vote
shares, confidence, down-weighted single-label points) and a ``known`` level
(2 nine-class, 1 four-class, 0 gate only). What has to hold:

1. **The weighted path computes the same objective.** With unit weights and
   every level known, `_levels` (main loss, Dice) and the cosine term give the
   plain path's value; and an unchanged `fit` (no policy) is untouched.
2. **A partial row's placeholder is invisible** at the levels it is masked from,
   under the M1 recipe (siamese, natother middle, deep supervision, Dice, cosine):
   swapping it inside its known group gives the identical model.
3. ...and the same swap without the mask moves the model, so (2) can fail.
4. **Weights act**: scaling one class's rows changes the model.
5. Options that read the targets elsewhere refuse a policy.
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

AEF = [f"A{i:02d}_{y}" for i in range(4) for y in ("2018", "2024", "diff")]
DETAIL = ["S0", "S1", "S2"]
COLS = AEF + DETAIL
#: the M1 layout (`twotower_lab.siam_s2off_kwargs` + infer_nature4's M1 extras),
#: shrunk: two-tower, siamese AlphaEarth tower, gated privileged detail tower
M1_LIKE = dict(arch="two_tower", tower_dim=16, aef_columns=AEF, tess_columns=DETAIL,
               mask_column="s2_present", aef_mask_column="aef_present",
               fusion="gated_mean", modality_dropout=0.5, dropout_tess=0.7,
               aef_siam=True, siam_dim=16, siam_combine="conc",
               middle="natother", deep_sup_weight=0.3, dice_weight=0.3,
               dice_level="fine", siam_cos_weight=0.3, siam_cos_margin=0.3,
               siam_hidden=(32, 16))


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _data(tail: str, n_tail: int = 20):
    rng = np.random.default_rng(0)
    n = 160 + n_tail
    frame = pd.DataFrame({c: rng.normal(size=n) for c in COLS})
    frame["s2_present"] = 1.0
    frame["aef_present"] = 1.0
    y =np.array(["Nature -> Nature"] * 50 + ["Cropland -> Cropland"] * 30
                 + ["Nature -> Artificial"] * 20 + ["Nature -> Cropland"] * 20
                 + ["Cropland -> Artificial"] * 20 + ["Cropland -> Nature"] * 20
                 + [tail] * n_tail, dtype=object)
    return frame, y


def _fit(frame, y, recipe=M1_LIKE, **fit_kw):
    m = HierarchicalSoftmaxNN(COLS, loss="focal", epochs=3, seed=0, **recipe)
    return m.fit(frame, y, **fit_kw)


def _probs(m, frame):
    return m._probs(frame)[0]


def test_no_policy_and_trivial_policy_are_the_plain_path():
    frame, y = _data("Nature -> Artificial")
    a = _fit(frame, y)
    b = _fit(frame, y, sample_weight=np.ones(len(y)), known=np.full(len(y), 2))
    assert b._policy is None
    assert np.array_equal(_probs(a, frame), _probs(b, frame))


def test_weighted_levels_equal_plain_levels_at_unit_weight():
    frame, y = _data("Nature -> Artificial")
    m = _fit(frame, y)
    rng = np.random.default_rng(1)
    n = len(y)
    p = torch.softmax(torch.tensor(rng.normal(size=(n, len(m.fine_classes_))),
                                   dtype=torch.float32), dim=1)
    code = {c: i for i, c in enumerate(m.fine_classes_)}
    f2m, m2g = m._build_hierarchy(y)
    ft = torch.tensor([code[c] for c in y])
    mt = torch.tensor(f2m[ft.numpy()])
    gt = torch.tensor(m2g[mt.numpy()])
    w = [torch.ones(k) for k in (len(m.fine_classes_), len(m.merged_classes_),
                                 len(m.gate_classes_))]
    args = (p, ft, mt, gt, *w, *m.level_weights[::-1])
    plain = m._levels(*args)
    ones = torch.ones(n)
    weighted = m._levels(*args, row_w=ones, fine_known=ones, merged_known=ones)
    assert torch.allclose(plain, weighted, atol=1e-6)
    # Dice on its own, both levels
    assert torch.allclose(m._dice_loss(p, p @ m._M @ m._G, ft, gt),
                          m._dice_loss(p, p @ m._M @ m._G, ft, gt,
                                       w_fine_row=ones, w_gate_row=ones), atol=1e-6)


@pytest.mark.parametrize("known_level,swap", [
    (1, ("Nature -> Artificial", "Nature -> Cropland")),     # both loss
    (0, ("Cropland -> Cropland", "Nature -> Nature")),       # other vs stable: both not-change
])
def test_masked_placeholder_is_invisible(known_level, swap):
    frame, ya = _data(swap[0])
    _, yb = _data(swap[1])
    known = np.r_[np.full(160, 2), np.full(20, known_level)]
    a = _fit(frame, ya, known=known)
    b = _fit(frame, yb, known=known)
    assert a.fine_classes_ == b.fine_classes_
    assert np.allclose(_probs(a, frame), _probs(b, frame), atol=1e-6)


@pytest.mark.parametrize("swap", [("Nature -> Artificial", "Nature -> Cropland"),
                                  ("Cropland -> Cropland", "Nature -> Nature")])
def test_unmasked_placeholder_does_move_the_model(swap):
    frame, ya = _data(swap[0])
    _, yb = _data(swap[1])
    assert not np.allclose(_probs(_fit(frame, ya), frame),
                           _probs(_fit(frame, yb), frame), atol=1e-4)


def test_weights_act():
    frame, y = _data("Nature -> Artificial")
    w = np.where(y == "Nature -> Cropland", 0.2, 1.0)
    assert not np.allclose(_probs(_fit(frame, y), frame),
                           _probs(_fit(frame, y, sample_weight=w), frame), atol=1e-4)


def test_policy_refuses_features_that_read_targets_elsewhere():
    frame, y = _data("Nature -> Artificial")
    with pytest.raises(NotImplementedError, match="mixup_alpha"):
        _fit(frame, y, recipe=dict(M1_LIKE, mixup_alpha=0.2),
             sample_weight=np.full(len(y), 0.5))
    with pytest.raises(ValueError, match="known"):
        _fit(frame, y, known=np.full(len(y), 2), fine_known=np.ones(len(y), bool))
