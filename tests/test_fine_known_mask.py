"""The ``fine_known`` mask: merged2-only rows in the hierarchical model.

The WSF onset pool knows ``Vegetation -> Artificial`` but not whether the land
was Cropland or Nature. Those rows go into `fit` with a placeholder coarse3 class
and ``fine_known=False``. What has to hold for the experiment to mean anything:

1. **No mask changes nothing** -- an all-True mask is the deployed path, bit for bit.
2. **The placeholder is invisible.** With the mask on, swapping the placeholder
   between the two classes of the merged group yields the identical model. If it
   did not, the "merged-only" arm would be quietly teaching one of them.
3. ...and the same swap *without* the mask does move the model, so (2) is a test
   that can fail.
4. Training features that read ``fine_t`` elsewhere refuse the mask.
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


def _data(placeholder: str):
    rng = np.random.default_rng(0)
    n = 160
    frame = pd.DataFrame({c: rng.normal(size=n) for c in
                          ("A00_2018", "A01_2018", "A00_2024", "A01_2024", "A00_diff")})
    y = np.array(["Nature -> Nature"] * 60 + ["Cropland -> Cropland"] * 30
                 + ["Nature -> Artificial"] * 25 + ["Cropland -> Artificial"] * 25
                 + [placeholder] * 20, dtype=object)
    known = np.r_[np.ones(140, bool), np.zeros(20, bool)]
    return frame, y, known


def _fit(frame, y, **kw):
    fit_kw = {k: kw.pop(k) for k in ("fine_known",) if k in kw}
    return HierarchicalSoftmaxNN(list(frame.columns), arch="wide", loss="focal",
                                 epochs=3, seed=0, **kw).fit(frame, y, **fit_kw)


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_all_true_mask_is_the_unmasked_path():
    frame, y, _ = _data("Nature -> Artificial")
    a = _fit(frame, y)
    b = _fit(frame, y, fine_known=np.ones(len(y), bool))
    assert np.array_equal(a._probs(frame)[0], b._probs(frame)[0])


def test_masked_placeholder_is_invisible():
    frame, y_nat, known = _data("Nature -> Artificial")
    _, y_crop, _ = _data("Cropland -> Artificial")
    a = _fit(frame, y_nat, fine_known=known)
    b = _fit(frame, y_crop, fine_known=known)
    assert a.fine_classes_ == b.fine_classes_
    assert np.array_equal(a._probs(frame)[0], b._probs(frame)[0])


def test_unmasked_placeholder_does_move_the_model():
    frame, y_nat, _ = _data("Nature -> Artificial")
    _, y_crop, _ = _data("Cropland -> Artificial")
    a = _fit(frame, y_nat)
    b = _fit(frame, y_crop)
    assert not np.allclose(a._probs(frame)[0], b._probs(frame)[0])


def test_mask_refuses_features_that_read_fine_targets_elsewhere():
    frame, y, known = _data("Nature -> Artificial")
    with pytest.raises(NotImplementedError, match="mixup_alpha"):
        _fit(frame, y, fine_known=known, mixup_alpha=0.2)
