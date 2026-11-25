"""End-to-end benchmark: reference vs streaming vs download-first, on one AOI.

    python -m inferenceengine.bench --aoi oslo --repeats 3

Every arm is a fresh process (imports, model load and all), timed by
``/usr/bin/time`` for wall clock and peak RSS, and arms are **interleaved**
across repeats because the link to us-west-2 is noisy (the same fetch moved
2.4x between back-to-back runs in ``bench_fetch.py``). Every arm's maps are
diffed against the reference run's; an arm that is not pixel-identical is
reported as such, never silently averaged in.

Arms:
  reference      src/infer_s2.py, the deployed reproduce command (whole AOI in memory)
  stream         engine, RangeReader (obstore ranges), warm header cache
  stream_cold    same, header cache emptied first
  stream_atiff   engine, async_tiff fetch_tile reader
  stream_gdal    engine, rasterio /vsis3/ reader
  download_cold  fetch the patch to local int8 GeoTIFFs, then infer from disk
  download_warm  patch already on disk: no network for pixels at all
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

from .compare import compare
from .model import REPO

PY = "/home/geethen.singh/.pixi/envs/geo/bin/python"
MEM_CAP = "44G"


def arms(aoi, work: Path):
    eng = [PY, "-m", "inferenceengine", "--aoi", aoi, "--output-dir", str(work / "out")]
    lc, lk, bc = work / "layout_cache", work / "tile_lookup", work / "blocks"
    # warm metadata (headers + tile lookup), pixels always from the network
    net = ["--layout-cache", str(lc), "--lookup-cache", str(lk), "--block-cache", ""]
    return {
        "reference": ([PY, "-m", "inferenceengine.aois", "--aois", aoi, "--models",
                       "s2off_centre_m3s3_bf", "--seeds", "5",
                       "--output-dir", str(work / "ref")], None),
        "stream": (eng + ["--reader", "ranges"] + net, None),
        # every cache emptied first: headers, lookup and blocks
        "stream_cold": (eng + ["--reader", "ranges", "--layout-cache", str(lc / "cold"),
                               "--lookup-cache", str(lk / "cold"), "--block-cache", ""],
                        work / "cold_marker"),
        # compressed blocks already on local disk from a previous run
        "stream_cached": (eng + ["--reader", "ranges", "--layout-cache", str(lc),
                                 "--lookup-cache", str(lk), "--block-cache", str(bc)], None),
        "stream_atiff": (eng + ["--reader", "async_tiff", "--concurrency", "6"], None),
        "stream_gdal": (eng + ["--reader", "gdal", "--concurrency", "8"], None),
        "download_cold": (eng + ["--mode", "download", "--patch-dir", str(work / "patch")]
                          + net, work / "patch"),
        "download_warm": (eng + ["--mode", "download", "--patch-dir", str(work / "patch")]
                          + net, None),
    }


def run_one(cmd, clear: Path | None, log: Path):
    if clear is not None and clear.name == "cold_marker":
        for d in ("layout_cache/cold", "tile_lookup/cold"):
            shutil.rmtree(clear.parent / d, ignore_errors=True)
    elif clear is not None and clear.exists():
        shutil.rmtree(clear)
    tf = log.with_suffix(".time")
    t = time.perf_counter()
    # Every arm runs under a cgroup memory cap, so an arm that outgrows the
    # machine (the in-memory reference scales ~2.1 KB/px) is killed, not the box.
    cap = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={MEM_CAP}",
           "-p", "MemorySwapMax=0"] if shutil.which("systemd-run") else []
    p = subprocess.run(cap + ["/usr/bin/time", "-f", "%e %M", "-o", str(tf)] + cmd,
                       cwd=REPO, capture_output=True, text=True)
    wall = time.perf_counter() - t
    log.write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
    if p.returncode:
        oom = p.returncode in (137, -9) or "Killed" in p.stderr
        return {"wall_s": wall, "failed": "OOM (cap %s)" % MEM_CAP if oom
                else f"exit {p.returncode}", "log": str(log)}
    _, rss_kb = tf.read_text().split()[-2:]
    out = re.findall(r"^-> (.+)$", p.stdout, re.M)[-1].strip()
    rec = {"wall_s": wall, "peak_rss_gb": int(rss_kb) / 2**20, "out": out}
    js = [j for j in Path(out).glob("*.json") if j.name != "summary.json"]
    if js:
        r = json.loads(js[0].read_text())
        s = r["stats"]
        rec.update(stream_s=s["t_wall"], plan_s=s["t_plan"], gpu_s=s["t_gpu"],
                   wait_s=s["t_wait"], model_load_s=r.get("t_model_load"),
                   download_s=(r.get("download") or {}).get("t_download"),
                   peak_gpu_mb=s["peak_gpu_mb"])
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--aoi", default="oslo")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--arms", default="reference,stream,stream_cold,stream_cached,"
                   "stream_atiff,stream_gdal,download_cold,download_warm")
    p.add_argument("--work", type=Path, default=REPO / "data" / "inference" / "engine_bench")
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    spec = arms(a.aoi, a.work)
    names = a.arms.split(",")
    rows, ref_dir, ref_name = [], None, None
    if "stream_cached" in names:
        # untimed: fill the block cache so every timed repeat is a true hit
        run_one(*spec["stream_cached"], a.work / "stream_cached_warmup.log")
    for rep in range(a.repeats):
        for name in names:
            cmd, clear = spec[name]
            rec = run_one(cmd, clear, a.work / f"{name}_{rep}.log")
            if "failed" not in rec:
                # The reference is the reference run; if it cannot run (OOM on
                # a large AOI) the first arm that did is the yardstick instead.
                if ref_dir is None and (name == "reference" or "reference" not in names
                                        or any(r["arm"] == "reference" and "failed" in r
                                               for r in rows)):
                    ref_dir, ref_name = Path(rec["out"]), name
                if ref_dir is not None:
                    c = compare(ref_dir, Path(rec["out"]), a.aoi)
                    rec["identical"] = all(v["identical"] for v in c.values())
                    rec["identical_to"] = ref_name
                    rec["change_px"] = c["change"]["change_px"][1]
            rows.append({"arm": name, "rep": rep, **rec})
            print(json.dumps(rows[-1], default=str), flush=True)
    (a.work / f"bench_{a.aoi}.json").write_text(json.dumps(rows, indent=1, default=str))
    print(table(rows, names, a.repeats, ref_name))


def table(rows, names, repeats, ref_name):
    out = [f"\n| arm | wall s (median of {repeats}) | min | peak RSS GB | "
           f"stream s | download s | identical to {ref_name} |",
           "|---|---:|---:|---:|---:|---:|---|"]
    med = lambda v: f"{st.median(v):.1f}" if v else "-"   # noqa: E731
    for name in names:
        rs = [r for r in rows if r["arm"] == name]
        ok = [r for r in rs if "failed" not in r]
        if not ok:
            out.append(f"| {name} | {rs[0]['failed']} | | | | | |")
            continue
        out.append("| {} | {} | {:.1f} | {:.2f} | {} | {} | {} |".format(
            name, med([r["wall_s"] for r in ok]), min(r["wall_s"] for r in ok),
            max(r["peak_rss_gb"] for r in ok),
            med([r["stream_s"] for r in ok if r.get("stream_s") is not None]),
            med([r["download_s"] for r in ok if r.get("download_s")]),
            str(all(r.get("identical", False) for r in ok))
            + (f" ({len(rs) - len(ok)} failed)" if len(ok) < len(rs) else "")))
    return "\n".join(out)


if __name__ == "__main__":
    sys.exit(main())
