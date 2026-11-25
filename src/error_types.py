"""Per-cell error type of a map against a judged label, at **nine** classes.

The errapp viewer (``errapp/web/src/errorTypes.ts``) holds the same function; the two are tied
together by ``tests/test_errapp_marks.py`` on all 81 (model, truth) pairs. Classes are
``"<from> -> <to>"`` names (the legend's nine-class names, never code positions); a class is
*stable* when its two ends are the same.

    model == truth                          correct
    model change, truth stable              false_change
    model stable,  truth change             missed_change
    both stable, differ                     wrong_stable_class     (e.g. Artificial -> Artificial read as Cropland -> Cropland)
    both change, differ                     wrong_change_type

This is deliberately judged on the nine-class read: the four-class polygon path of
``build_hard_negatives.py`` cannot see ``A -> A`` read as ``C -> C``.
"""
from __future__ import annotations

ERROR_TYPES = ("correct", "false_change", "missed_change", "wrong_stable_class", "wrong_change_type")
CORRECT = "correct"


def is_stable(name: str) -> bool:
    a, b = (s.strip() for s in name.split("->"))
    return a == b


def error_type(model: str, truth: str) -> str:
    if model == truth:
        return "correct"
    ms, ts = is_stable(model), is_stable(truth)
    if ms and ts:
        return "wrong_stable_class"
    if ts:
        return "false_change"
    if ms:
        return "missed_change"
    return "wrong_change_type"


def majority(types: list[str]) -> str:
    """The most common type; ties go to the first in ``ERROR_TYPES`` order (stable and testable)."""
    counts = {t: types.count(t) for t in ERROR_TYPES}
    return max(ERROR_TYPES, key=lambda t: (counts[t], -ERROR_TYPES.index(t)))
