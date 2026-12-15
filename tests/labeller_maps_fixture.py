"""A fixed set of patch maps for the labeller's browser tests, independent of what is on the project drive.

The browser tests used to read data/inference directly, so every new inference run changed what the app lists
(4 patches became 94, the seed blocks were renamed, and the runs the tests compared against stopped being listed).
Here the four patches the tests were written against (cov_p0026, cov_p0070, oslo, xian_slide4: the W1ac25 maps,
which stay on the drive) are copied ONCE per test session into a temp `inference` folder under two run names
that server/runs.mjs lists, so the app shows them as two seed blocks: `BLOCK_A` (the default, first in sort
order) and `BLOCK_B`. Both hold the same four maps. The run names and their picker labels are read from runs.mjs
itself, so the fixture follows it when the served runs change.

Point a server at it with `LABELLER_INFERENCE_DIR=str(inference_dir())`.
"""
from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
INFER = ROOT / "data" / "inference"
RUNS_MJS = ROOT / "labeller" / "server" / "runs.mjs"
#: patch -> the W1ac25 run on the drive that holds it
SOURCES = {
    "cov_p0026": "nature4_20261119_110528_20261118b_W1ac25_s0",
    "cov_p0070": "nature4_20261119_110528_20261118b_W1ac25_s0",
    "oslo": "nature4_20261118_142447_20261118b_W1ac25_s0",
    "xian_slide4": "nature4_20261118_142447_20261118b_W1ac25_s0",
}
FILES = ("{p}_nature4_nine.tif", "{p}_nature4_nine.qml", "{p}_nature4_nine_probs.tif", "{p}_nature4.json")


@lru_cache(maxsize=1)
def _runs_mjs() -> dict:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    js = "m => console.log(JSON.stringify({extra: m.EXTRA_RUNS, re: m.RUN_RE.source}))"
    out = subprocess.run([node, "--input-type=module", "-e", f"import({json.dumps(RUNS_MJS.as_uri())}).then({js})"],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def _extra_runs() -> dict[str, str]:
    """runs.mjs EXTRA_RUNS: run name -> the picker's block label."""
    return _runs_mjs()["extra"]


def run_re() -> re.Pattern:
    """runs.mjs RUN_RE (the served run, listed as block `s<N>`), as a Python pattern."""
    return re.compile(_runs_mjs()["re"])


def runs() -> tuple[str, str]:
    """The two run names the fixture uses, in the order the app lists them (sorted)."""
    names = sorted(_extra_runs())
    assert len(names) >= 2, "runs.mjs EXTRA_RUNS needs two runs for the fixture's two seed blocks"
    return names[0], names[1]


def block_a() -> str:
    return _extra_runs()[runs()[0]]


def block_b() -> str:
    return _extra_runs()[runs()[1]]


@lru_cache(maxsize=1)
def inference_dir() -> Path:
    missing = [s for s in set(SOURCES.values()) if not (INFER / s).is_dir()]
    if missing:
        pytest.skip(f"fixture maps not on disk: {missing}")
    top = Path(tempfile.mkdtemp(prefix="labeller-maps-", dir=os.environ.get("LABELLER_FIXTURE_TMP")))
    atexit.register(shutil.rmtree, top, ignore_errors=True)
    root = top / "inference"
    for run in runs():
        (root / run).mkdir(parents=True)
        for patch, src in SOURCES.items():
            for f in FILES:
                f = f.format(p=patch)
                if (INFER / src / f).exists():
                    shutil.copyfile(INFER / src / f, root / run / f)
    return root


def mapspec(patch: str) -> Path:
    """The nine-class map the app draws for `patch` in the default block (BLOCK_A)."""
    f = inference_dir() / runs()[0] / f"{patch}_nature4_nine.tif"
    if not f.exists():
        pytest.skip(f"no {patch} nine-class map in the fixture")
    return f
