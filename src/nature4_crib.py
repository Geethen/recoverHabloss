"""The four-class level as the labelling campaign's cribsheet defines it.

The HABLOSS collector cribsheet (Google Doc linked from the labelling app)
defines habitat loss as "a conversion from natural surfaces to artificial or
cropland surface, **and also the loss of forest cover from logging**". The
coarse3 legend folds ``Nature - forest`` and ``Nature - other`` into Nature, so
``nature_dir_lab.first_level`` scores a logged plot (forest -> other nature) as
stable Nature. Under the cribsheet it is loss.

``crib_target`` relabels those rows ``Nature -> Logged``: a tenth training class
that ``first_level`` already sends to loss (Nature -> not Nature) and that the
Natural/Other middle level sends to Natural -> Other (also loss), so every
recipe and reader in nature4_* works unchanged. Plots labelled plain "Nature"
(no forest/other split) cannot be resolved and stay as they were.

Set ``NATURE4_DEF=crib`` to switch the nature4 scripts to this definition; their
cached arms are then prefixed ``crib_``.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

LOGGED = "Nature -> Logged"


def crib_on() -> bool:
    return os.environ.get("NATURE4_DEF", "") == "crib"


def logged_mask(frame: pd.DataFrame) -> np.ndarray:
    a = frame["lc_2018"].astype(str).str.strip().str.lower()
    b = frame["lc_2024"].astype(str).str.strip().str.lower()
    return ((a == "nature - forest") & (b == "nature - other")).to_numpy()


def crib_target(frame: pd.DataFrame, target: pd.Series) -> pd.Series:
    """``target`` with logged forest relabelled ``Nature -> Logged``."""
    t = target.copy()
    m = logged_mask(frame) & (t.to_numpy() == "Nature -> Nature")
    t.iloc[np.flatnonzero(m)] = LOGGED
    return t


def maybe_crib(frame: pd.DataFrame, target: pd.Series) -> pd.Series:
    return crib_target(frame, target) if crib_on() else target


def prefix() -> str:
    return "crib_" if crib_on() else ""
