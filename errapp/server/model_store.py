"""W1ac25 persisted ensemble: fit once, save, load (errapp M0).

Thin wrapper over the save/load seam in ``src/infer_nature4.py``; the maths is
that module's (``predict_members``, ``compose_nine``), not a copy."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
os.environ.setdefault("NATURE4_DEF", "crib")

ARM = "20261118b/W1ac25"
SEED_START, N_SEEDS = 0, 5


def local_root() -> Path:
    return Path(os.environ.get("ERRAPP_LOCAL", "/var/tmp/errapp"))


def model_dir() -> Path:
    return local_root() / "models" / "W1ac25_s0"


def fit_and_save(dest: Path | None = None) -> tuple[dict, float]:
    """Fit exactly ``infer_nature4.py --arm 20261118b/W1ac25`` seeds 0-4 and persist."""
    import infer_nature4 as N
    from twotower_lab import load_context
    dest = Path(dest or model_dir())
    seeds = list(range(SEED_START, SEED_START + N_SEEDS))
    t0 = time.time()
    ctx = load_context()
    tag, arm = ARM.split("/")
    fitted = N.fit_members_policy(tag, arm, seeds)
    W, eq, fit = N.classwise_weights_policy(tag, arm, seeds)
    man = N.save_ensemble(dest, fitted, W, eq, fit, ctx.aef_cols, ARM, seeds)
    return man, time.time() - t0


def load(dest: Path | None = None):
    import infer_nature4 as N
    return N.load_ensemble(Path(dest or model_dir()))


if __name__ == "__main__":
    m, dt = fit_and_save()
    print(f"fit+save {dt:.0f}s", m["sha256"])
