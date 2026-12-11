"""Bottleneck sweep: one fresh subprocess per arm, a 5 Hz resource sampler, a table.

    $PY -m inferenceengine.bench_sweep --out DIR [--sweeps a b c] [--repeats 2]

Arms are interleaved across repeats (the network moves ~2x run to run). Block
cache is OFF except in the cached reference arms. Results + time series go to
``DIR/sweep.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

HOME = Path.home()
EXP_BLOCKS = HOME / ".cache/inferenceengine/exp/blocks"


def net_rx() -> int:
    tot = 0
    for line in open("/proc/net/dev").read().splitlines()[2:]:
        name, _, rest = line.partition(":")
        if name.strip() != "lo":
            tot += int(rest.split()[0])
    return tot


class Sampler(threading.Thread):
    """~5 Hz: process-tree CPU%, tree RSS, GPU util/mem (nvidia-smi -lms), net rx."""

    def __init__(self, pid: int, ncpu: int, hz: float = 5.0):
        super().__init__(daemon=True)
        self.pid, self.ncpu, self.dt = pid, ncpu, 1.0 / hz
        self.rows: list[dict] = []
        self.stop_ev = threading.Event()
        self.gpu = {"util": None, "mem": None}
        self.smi = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
             "--format=csv,noheader,nounits", "-lms", "200"],
            stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self._smi, daemon=True).start()

    def _smi(self):
        for ln in self.smi.stdout:
            try:
                u, m = (float(x) for x in ln.split(","))
                self.gpu = {"util": u, "mem": m}
            except ValueError:
                pass

    def run(self):
        try:
            root = psutil.Process(self.pid)
        except psutil.NoSuchProcess:
            return
        t0 = time.perf_counter()
        procs: dict[int, psutil.Process] = {}
        prev_rx, prev_t = net_rx(), t0
        self.rx0 = prev_rx
        while not self.stop_ev.is_set():
            time.sleep(self.dt)
            try:
                kids = [root] + root.children(recursive=True)
            except psutil.NoSuchProcess:
                break
            cpu = rss = 0.0
            for p in kids:
                pr = procs.setdefault(p.pid, p)
                try:
                    cpu += pr.cpu_percent(None)
                    rss += pr.memory_info().rss
                except psutil.Error:
                    pass
            now = time.perf_counter()
            rx = net_rx()
            self.rows.append({"t": now - t0, "cpu_pct": cpu / self.ncpu, "rss_mb": rss / 2**20,
                              "gpu_util": self.gpu["util"], "gpu_mem_mb": self.gpu["mem"],
                              "rx_mb_s": (rx - prev_rx) / 1e6 / (now - prev_t)})
            prev_rx, prev_t = rx, now
        self.rx1 = net_rx()

    def stop(self):
        self.stop_ev.set()
        self.join()
        self.smi.terminate()


def run_arm(arm: dict, out_root: Path, timeout: float, py: str) -> dict:
    out = out_root / f"{arm['name']}_r{arm['rep']}"
    out.mkdir(parents=True, exist_ok=True)
    bc = arm.get("block_cache") or ""
    cmd = [py, "-m", "inferenceengine", "--aoi", arm["aoi"], "--block-cache", bc,
           "--output-dir", str(out), "--concurrency", str(arm["C"]),
           "--prefetch", str(arm["P"]), *arm.get("extra", [])]
    if "sub_batch" in arm:
        cmd += ["--sub-batch", str(arm["sub_batch"])]
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    res = {"arm": arm["name"], "rep": arm["rep"], "sweep": arm["sweep"], "cmd": cmd[2:]}
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         cwd=str(Path(__file__).resolve().parent.parent), env=env)
    smp = Sampler(p.pid, os.cpu_count())
    smp.start()
    timed_out = False
    try:
        log, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        for c in psutil.Process(p.pid).children(recursive=True):
            c.kill()
        p.kill()
        log, _ = p.communicate()
    smp.stop()
    res["proc_wall_s"] = time.perf_counter() - t0
    res["timeout"] = timed_out
    res["rc"] = p.returncode
    res["series"] = smp.rows
    rx = getattr(smp, "rx1", smp.rx0) - smp.rx0
    res["host_rx_mb"] = rx / 1e6
    if timed_out or p.returncode:
        res["log_tail"] = log[-1500:]
        return res
    recs = list(out.glob("engine_*/*.json"))
    rec = json.loads(recs[0].read_text())
    s, r = rec["stats"], rec.get("reader", {})
    rows = smp.rows
    # the engine's own window: from sampler start the process also spends
    # startup (python+imports) before t_wall begins; use samples inside the run
    res.update(rec=rec)
    mpx = s["pixels"] / 1e6
    net_mb = r.get("network_bytes", 0) / 1e6
    dec_px = r.get("decoded_bytes", 0) / 64 / 1e6
    res["m"] = {
        "out_mpx": mpx, "t_wall": s["t_wall"], "t_gpu": s["t_gpu"], "t_write": s["t_write"],
        "t_wait": s["t_wait"], "t_plan": s["t_plan"], "t_model_load": rec["t_model_load"],
        "t_sink_wait": s["extra"].get("t_sink_wait"),
        "t_first_ready": s["extra"].get("t_first_window_ready"),
        "t_aoi": rec["t_aoi"], "t_since_start": rec["t_since_start"],
        "startup_s": res["proc_wall_s"] - rec["t_since_start"],
        "net_mb": net_mb, "cache_mb": r.get("cache_read_bytes", 0) / 1e6,
        "requests": r.get("requests"), "decode_s": r.get("decode_s"),
        "dec_src_mpx": dec_px,
        "net_MBps": net_mb / s["t_wall"],
        "dec_Mpx_per_thread_s": dec_px / r["decode_s"] if r.get("decode_s") else None,
        "dec_Mpx_per_wall_s": dec_px / s["t_wall"],
        "gpu_Mpx_s": mpx / max(s["t_gpu"], 1e-9),
        "e2e_Mpx_s": mpx / s["t_wall"], "e2e_aoi_Mpx_s": mpx / rec["t_aoi"],
        "gb_per_gpx": net_mb / 1e3 / (mpx / 1e3),
        "cpu_mean": mean([x["cpu_pct"] for x in rows]) if rows else None,
        "cpu_max": max([x["cpu_pct"] for x in rows], default=None),
        "rss_peak_mb": max([x["rss_mb"] for x in rows], default=None),
        "gpu_util_mean": mean([x["gpu_util"] for x in rows if x["gpu_util"] is not None]),
        "gpu_util_max": max([x["gpu_util"] for x in rows if x["gpu_util"] is not None], default=None),
        "gpu_mem_max_mb": max([x["gpu_mem_mb"] for x in rows if x["gpu_mem_mb"] is not None], default=None),
        "rx_peak_MBps": max([x["rx_mb_s"] for x in rows], default=None),
        "peak_gpu_alloc_mb": s["peak_gpu_mb"],
    }
    return res


def mean(v):
    v = list(v)
    return sum(v) / len(v) if v else None


def cost(m, usd_h, egress):
    wall_h = m["t_wall"] / 3600
    return (wall_h * usd_h + m["net_mb"] / 1e3 * egress) / (m["out_mpx"] / 1e3)


def build_arms(sweeps, reps, best_c, best_p):
    arms = []
    if "a" in sweeps:
        for C in (1, 4, 8, 16, 32, 64, 128, 256):
            arms.append(dict(sweep="a", name=f"a_C{C}", aoi="oslo", C=C, P=16))
    if "b" in sweeps:
        for P in (2, 4, 8, 16, 32):
            arms.append(dict(sweep="b", name=f"b_P{P}", aoi="oslo_x6", C=best_c, P=P))
        for sb in (65536, 262144, 1048576):
            arms.append(dict(sweep="b", name=f"b_sb{sb}", aoi="oslo_x6", C=best_c, P=16,
                             sub_batch=sb))
    if "c" in sweeps:
        arms.append(dict(sweep="c", name="c_network", aoi="oslo_x6", C=best_c, P=16))
        arms.append(dict(sweep="c", name="c_cache", aoi="oslo_x6", C=best_c, P=16,
                         block_cache=str(EXP_BLOCKS)))
        arms.append(dict(sweep="c", name="c_cache_fp16", aoi="oslo_x6", C=best_c, P=16,
                         block_cache=str(EXP_BLOCKS), extra=["--fp16"]))
    return [{**a, "rep": r} for r in range(reps) for a in arms]   # interleaved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sweeps", nargs="+", default=["a", "b", "c"])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--best-c", type=int, default=128)
    ap.add_argument("--best-p", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=360)
    ap.add_argument("--only", nargs="*", help="arm names to run (default all)")
    ap.add_argument("--usd-per-hour", type=float, default=1.50)
    ap.add_argument("--egress-usd-per-gb", type=float, default=0.00)
    ap.add_argument("--egress-worst", type=float, default=0.09)
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    res_path = a.out / f"sweep_{'_'.join(a.sweeps)}.json"
    results = []
    for arm in build_arms(a.sweeps, a.repeats, a.best_c, a.best_p):
        if a.only and arm["name"] not in a.only:
            continue
        r = run_arm(arm, a.out, a.timeout, a.python)
        if "m" in r:
            m = r["m"]
            m["usd_per_gpx"] = cost(m, a.usd_per_hour, a.egress_usd_per_gb)
            m["usd_per_gpx_worst"] = cost(m, a.usd_per_hour, a.egress_worst)
            print(f"{r['arm']:<16} r{r['rep']} wall {m['t_wall']:6.1f}s  e2e {m['e2e_Mpx_s']:5.2f} Mpx/s  "
                  f"gpu {m['gpu_Mpx_s']:5.2f}  net {m['net_MBps']:6.1f} MB/s ({m['net_mb']:.0f} MB, "
                  f"rxpk {m['rx_peak_MBps']:.0f})  dec {m['dec_Mpx_per_thread_s'] or 0:5.1f} Mpx/thr-s  "
                  f"cpu {m['cpu_mean']:4.1f}% gpu {m['gpu_util_mean']:4.1f}%  rss {m['rss_peak_mb']:.0f}MB  "
                  f"${m['usd_per_gpx']:.2f}/Gpx", flush=True)
        else:
            print(f"{r['arm']:<16} r{r['rep']} FAILED timeout={r['timeout']} rc={r['rc']} "
                  f"after {r['proc_wall_s']:.0f}s", flush=True)
        results.append(r)
        res_path.write_text(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main()
