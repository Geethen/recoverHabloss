"""What made a map: code, model, inputs and machine, captured once per worker.

Every tile record carries this, and the rasters carry its short form as GDAL
metadata, so a file separated from its run still says what produced it.

``inferenceengine/`` is not (yet) tracked by git, so a commit id alone does
not identify the serving code: ``code_sha256`` hashes the engine's own
sources plus ``src/infer_s2.py`` (the model definition) directly.
"""
from __future__ import annotations

import hashlib
import os
import platform
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .model import REPO

SCHEMA = 1


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


#: src/ modules whose arithmetic the engine serves (deployed: infer_s2; the
#: nature4 backend: the ensemble, its composition and the model classes)
SERVING_SRC = ("infer_s2.py", "infer_nature4.py", "model_zoo.py", "nature4_lab.py",
               "nature4_crib.py", "nature_dir_lab.py", "twotower_lab.py")


def code_sha256() -> str:
    """One hash over the serving code, file names included, in sorted order."""
    files = sorted((REPO / "inferenceengine").glob("*.py")) + [REPO / "src" / f for f in SERVING_SRC]
    h = hashlib.sha256()
    for f in files:
        h.update(f.relative_to(REPO).as_posix().encode() + b"\0")
        h.update(f.read_bytes())
    return h.hexdigest()


def _git(*args) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True,
                              text=True, timeout=20, check=True).stdout.strip()
    except Exception:                                   # noqa: BLE001
        return None


def versions() -> dict:
    out = {"python": platform.python_version()}
    for mod in ("torch", "numpy", "rasterio", "obstore", "async_tiff", "imagecodecs",
                "aef_loader"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception:                               # noqa: BLE001
            out[mod] = None
    try:
        import rasterio
        out["gdal"] = rasterio.__gdal_version__
    except Exception:                                   # noqa: BLE001
        pass
    try:
        import torch
        out["cuda"] = torch.version.cuda
    except Exception:                                   # noqa: BLE001
        pass
    return out


def worker_provenance(ens=None, index_path: Path | None = None, part: str | None = None,
                      config: dict | None = None) -> dict:
    """Everything a tile record needs to be reproduced, computed once."""
    p = {
        "schema": SCHEMA,
        "code_sha256": code_sha256(),
        "git_head": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--", "inferenceengine",
                               *[f"src/{f}" for f in SERVING_SRC])),
        "versions": versions(),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "shard_part": part,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": dict(config or {}),
    }
    if index_path is not None:
        index_path = Path(index_path)
        st = index_path.stat()
        p["index"] = {"path": str(index_path), "bytes": st.st_size,
                      "sha256": sha256_file(index_path)}
    if ens is not None:
        cf = getattr(ens, "cache_file", None)
        p["model"] = {"recipe": getattr(ens, "recipe", None),
                      "members": len(getattr(ens, "members", ())),
                      "manifest": ({k: ens.manifest.get(k) for k in
                                    ("model", "arm", "seeds", "members", "classwise_weights", "sha256")}
                                   if getattr(ens, "manifest", None) else None),
                      "sharpen": getattr(ens, "sharpen", None),
                      "cache_file": cf,
                      "cache_sha256": sha256_file(Path(cf)) if cf else None,
                      "device": str(getattr(ens, "device", "")),
                      "gpu": _gpu_name(ens)}
    return p


def _gpu_name(ens) -> str | None:
    try:
        import torch
        if getattr(ens, "device", None) is not None and ens.device.type == "cuda":
            return torch.cuda.get_device_name(ens.device)
    except Exception:                                   # noqa: BLE001
        pass
    return None


def raster_tags(prov: dict, sources: dict, etags: dict | None = None) -> dict:
    """Short form for GDAL metadata on each output raster. ``etags`` (parallel
    to ``sources``) pins the exact version of each source object read."""
    m = prov.get("model") or {}
    cfg = prov.get("config") or {}
    return {"IE_RECIPE": m.get("recipe"), "IE_MODEL_SHA256": m.get("cache_sha256"),
            "IE_CODE_SHA256": prov.get("code_sha256"), "IE_GIT_HEAD": prov.get("git_head"),
            "IE_PRECISION": "fp16" if cfg.get("fp16") else ("tf32" if cfg.get("tf32") else "fp32"),
            "IE_YEARS": ",".join(str(y) for y in cfg.get("years", ())),
            **{f"IE_SRC_{y}": ",".join(v) for y, v in sources.items()},
            **{f"IE_ETAG_{y}": ",".join(e or "" for e in v)
               for y, v in (etags or {}).items()}}
