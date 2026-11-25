"""GPU-only benchmark of serving variants, on real AOI pixels with no I/O.

    python -m inferenceengine.bench_gpu --aoi oslo_x6 --repeats 3

Every window of the AOI is fetched once (block cache), held in host RAM as
int8, and pushed through each variant. Only the model step is timed (H2D of
int8 + model + uint8 codes back), with ``cuda.synchronize`` around it.
Each variant's codes are compared to the deployed fp32 path
(``DeployedEnsemble``), over valid pixels only:

* ``diff_m`` / ``diff_f``: pixels whose merged2 / coarse3 code differs;
* ``iou_m`` / ``iou_f``: change-class IoU (pixel is change in both / either),
  the number to read against the ~0.84 seed self-IoU floor.

Variants (all keep standardisation and softmax in fp32):

  ref        DeployedEnsemble, the deployed arithmetic (bit-identity bar)
  hoist      standardise once (mu/sd are identical across the 5 members),
             int32 LUT index; otherwise the deployed per-member loop
  fold       hoist + eval-mode BatchNorm folded into the preceding Linear
  fused      fold + the 5 members as one batched matmul chain
             (layer 1 one GEMM 192 -> 5x1024, then bmm), fp32 member mean
  fused_tf32 fused with TF32 matmuls
  fused_bf16 fused under autocast bf16 (GEMMs in bf16, accumulate fp32)
  compile_*  torch.compile of the fused step (fixed shapes: tail padded)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
import warnings
from pathlib import Path

import numpy as np

from .model import load_deployed, DeployedEnsemble

LOCAL = Path.home() / ".cache" / "inferenceengine"


# ---------------------------------------------------------------- data
async def _fetch_all(aoi, block_cache, layout_cache, lookup_cache):
    from .__main__ import aoi_bbox
    from .engine import resolve, fetch_window, SharedBlocks
    from .lookup import TileLookup
    from .readers import RangeReader
    reader = RangeReader(128, layout_cache=layout_cache, block_cache=block_cache)
    geobox, tiles, windows = await resolve(aoi_bbox(aoi), reader, TileLookup(lookup_cache))
    shared = SharedBlocks(reader, windows)
    out = []
    for w in windows:
        arrs = await fetch_window(reader, w, shared)
        out.append({y: a.reshape(64, -1) for y, a in arrs.items()})
    return out, reader


# ---------------------------------------------------------------- variants
class Hoist:
    """Deployed per-member loop, standardised once, int32 LUT index."""

    def __init__(self, ens: DeployedEnsemble):
        self.e = ens

    def __call__(self, q18, q24):
        import torch
        e = self.e
        n = q18.shape[1]
        out_m = torch.empty(n, dtype=torch.uint8, device=e.device)
        out_f = torch.empty(n, dtype=torch.uint8, device=e.device)
        for s in range(0, n, e.sub_batch):
            t = min(s + e.sub_batch, n)
            a = e.lut[q18[:, s:t].int() + 128]
            b = e.lut[q24[:, s:t].int() + 128]
            X = torch.empty((e.ncol, t - s), dtype=torch.float32, device=e.device)
            X[e.idx18] = a
            X[e.idx24] = b
            X[e.idxd] = torch.sub(b, a)
            x = X.T
            z = torch.nan_to_num((x - e.mu[0]) / e.sd[0], nan=0.0, posinf=0.0, neginf=0.0)
            acc_m = torch.zeros((t - s, len(e.merged_classes)), dtype=torch.float64, device=e.device)
            acc_f = torch.zeros((t - s, len(e.fine_classes)), dtype=torch.float64, device=e.device)
            for m in e.members:
                rep = m.trunk.aef_tower(z)
                pf = m._compose_block(torch.softmax(m._fine_logits(rep), dim=1), rep)
                acc_m += (pf @ m._M).float()
                acc_f += pf.float()
            out_m[s:t] = (acc_m / len(e.members)).float().argmax(1).to(torch.uint8)
            out_f[s:t] = (acc_f / len(e.members)).float().argmax(1).to(torch.uint8)
        return out_m, out_f


def _fold(lin, bn):
    """W', b' with eval BatchNorm folded into the preceding Linear (float64 fold)."""
    import torch
    W = lin.weight.detach().double()
    b = lin.bias.detach().double()
    if bn is None:
        return W.float(), b.float()
    g = bn.weight.detach().double() / torch.sqrt(bn.running_var.detach().double() + bn.eps)
    return (W * g[:, None]).float(), ((b - bn.running_mean.detach().double()) * g
                                      + bn.bias.detach().double()).float()


class Fused:
    """Standardise once, BN folded, members stacked: one GEMM + 3 bmm."""

    def __init__(self, ens: DeployedEnsemble, stacked: bool = True, dtype=None,
                 compile_mode: str | None = None, sub_batch: int | None = None):
        import torch
        import torch.nn as nn
        self.e = ens
        self.sb = sub_batch or ens.sub_batch
        self.dtype = dtype
        self.stacked = stacked
        layers = []                       # per member: [(W, b), ...] x 4
        for m in ens.members:
            t = m.trunk.aef_tower
            assert isinstance(t[0], nn.Linear) and isinstance(t[1], nn.BatchNorm1d)
            assert isinstance(t[4], nn.Linear) and isinstance(t[5], nn.BatchNorm1d)
            assert isinstance(t[8], nn.Linear) and len(t) == 10
            assert m.head == "flat" and getattr(m, "_block_net", None) is None
            layers.append([_fold(t[0], t[1]), _fold(t[4], t[5]), _fold(t[8], None),
                           _fold(m.fine_head, None)])
        self.per = layers
        # stacked weights, transposed for x @ W: (K, in, out); biases (K, 1, out)
        self.W = [torch.stack([L[i][0].T.contiguous() for L in layers]) for i in range(4)]
        self.B = [torch.stack([L[i][1][None, :] for L in layers]) for i in range(4)]
        # layer 1 as one wide GEMM: (192, K*1024)
        self.W1cat = torch.cat([L[0][0].T for L in layers], dim=1).contiguous()
        self.b1cat = torch.cat([L[0][1] for L in layers]).contiguous()
        self.M = ens.members[0]._M.float()
        self.K = len(layers)
        self.step = self._step
        self.compile_mode = compile_mode
        if compile_mode:
            import torch._dynamo
            # every instance compiles the same code object, so variants share
            # the recompile budget
            torch._dynamo.config.recompile_limit = 64
            torch._dynamo.config.cache_size_limit = 64
            self.step = torch.compile(self._step, mode=compile_mode, dynamic=False,
                                      fullgraph=True)

    def _features(self, q18, q24):
        import torch
        e = self.e
        a = e.lut[q18.int() + 128]
        b = e.lut[q24.int() + 128]
        X = torch.empty((e.ncol, a.shape[1]), dtype=torch.float32, device=e.device)
        X[e.idx18] = a
        X[e.idx24] = b
        X[e.idxd] = torch.sub(b, a)
        x = X.T
        return torch.nan_to_num((x - e.mu[0]) / e.sd[0], nan=0.0, posinf=0.0, neginf=0.0)

    def _step(self, q18, q24):
        import torch
        import torch.nn.functional as F
        z = self._features(q18, q24)
        ctx = (torch.autocast("cuda", dtype=self.dtype) if self.dtype is not None
               else torch.autocast("cuda", enabled=False))
        n = z.shape[0]
        with ctx:
            if self.stacked:
                h = F.gelu(torch.addmm(self.b1cat, z, self.W1cat))      # (n, K*1024)
                h = h.view(n, self.K, -1).transpose(0, 1)               # (K, n, 1024)
                h = F.gelu(torch.baddbmm(self.B[1], h, self.W[1]))
                h = F.gelu(torch.baddbmm(self.B[2], h, self.W[2]))
                lg = torch.baddbmm(self.B[3], h, self.W[3])             # (K, n, 9)
                p = torch.softmax(lg.float(), dim=-1)
                pf = p.mean(0)
            else:
                pf = 0
                for L in self.per:
                    h = F.gelu(F.linear(z, L[0][0], L[0][1]))
                    h = F.gelu(F.linear(h, L[1][0], L[1][1]))
                    h = F.gelu(F.linear(h, L[2][0], L[2][1]))
                    pf = pf + torch.softmax(F.linear(h, L[3][0], L[3][1]).float(), dim=-1)
                pf = pf / self.K
        pm = pf @ self.M
        return pm.argmax(1).to(torch.uint8), pf.argmax(1).to(torch.uint8)

    def __call__(self, q18, q24):
        import torch
        e = self.e
        n = q18.shape[1]
        sb = self.sb
        out_m = torch.empty(n, dtype=torch.uint8, device=e.device)
        out_f = torch.empty(n, dtype=torch.uint8, device=e.device)
        for s in range(0, n, sb):
            t = min(s + sb, n)
            a, b = q18[:, s:t], q24[:, s:t]
            if self.compile_mode and t - s < sb:      # fixed shape for the compiled graph
                pa = torch.full((64, sb), -128, dtype=torch.int8, device=e.device)
                pb = pa.clone()
                pa[:, :t - s] = a
                pb[:, :t - s] = b
                a, b = pa, pb
            elif self.compile_mode:
                # a column slice keeps the window's stride, and Dynamo
                # specialises on strides: one recompile per window width
                a, b = a.contiguous(), b.contiguous()
            m, f = self.step(a, b)
            if self.compile_mode == "reduce-overhead":
                m, f = m.clone(), f.clone()           # cudagraph outputs are overwritten
            out_m[s:t] = m[:t - s]
            out_f[s:t] = f[:t - s]
        return out_m, out_f


# ---------------------------------------------------------------- harness
def _change_masks(ens):
    import numpy as np
    fine_change = np.array(["->" in c and c.split(" -> ")[0] != c.split(" -> ")[-1]
                            for c in ens.fine_classes])
    return ens.is_change, fine_change


def run_variant(fn, data, device, warm=1):
    import torch
    with torch.inference_mode():
        return _run_variant(fn, data, device, warm)


def _run_variant(fn, data, device, warm=1):
    import torch
    outs = []
    # warm-up on the first window (compile, cuBLAS heuristics, allocator)
    for _ in range(warm):
        d = data[0]
        fn(torch.from_numpy(d[2018]).to(device), torch.from_numpy(d[2024]).to(device))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t_gpu = 0.0
    for d in data:
        h18 = torch.from_numpy(d[2018]).pin_memory()
        h24 = torch.from_numpy(d[2024]).pin_memory()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        q18, q24 = h18.to(device, non_blocking=True), h24.to(device, non_blocking=True)
        r = fn(q18, q24)
        m, f = r[0].cpu().numpy(), r[1].cpu().numpy()
        torch.cuda.synchronize()
        t_gpu += time.perf_counter() - t0
        outs.append((m, f))
    return t_gpu, torch.cuda.max_memory_allocated() / 2**20, outs


def score(ref, cand, valid, chg_m, chg_f):
    dm = df = 0
    im = [0, 0]
    jf = [0, 0]
    for (rm, rf), (cm, cf), v in zip(ref, cand, valid):
        dm += int((rm[v] != cm[v]).sum())
        df += int((rf[v] != cf[v]).sum())
        for (r, c, chg, acc) in ((rm, cm, chg_m, im), (rf, cf, chg_f, jf)):
            a, b = chg[r[v]], chg[c[v]]
            acc[0] += int((a & b).sum())
            acc[1] += int((a | b).sum())
    return dict(diff_m=dm, diff_f=df,
                iou_m=im[0] / max(im[1], 1), iou_f=jf[0] / max(jf[1], 1))


def main(argv=None):
    import torch
    p = argparse.ArgumentParser()
    p.add_argument("--aoi", default="oslo_x6")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--variants", nargs="+", default=[
        "ref", "hoist", "fold", "fused", "fused_tf32", "fused_bf16",
        "compile_fp32", "compile_bf16"])
    p.add_argument("--sub-batch", type=int, default=262_144)
    p.add_argument("--fused-sub-batch", type=int, default=65_536,
                   help="the stacked chain holds K x n x 1024 activations")
    p.add_argument("--block-cache", default=str(LOCAL / "exp" / "blocks"))
    p.add_argument("--layout-cache", default=str(LOCAL / "cog_layout"))
    p.add_argument("--lookup-cache", default=str(LOCAL / "tile_lookup"))
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)

    t0 = time.perf_counter()
    data, reader = asyncio.run(_fetch_all(a.aoi, a.block_cache, a.layout_cache,
                                          a.lookup_cache))
    npx = sum(d[2018].shape[1] for d in data)
    print(f"fetched {len(data)} windows, {npx / 1e6:.2f} Mpx in "
          f"{time.perf_counter() - t0:.1f} s (cache hits {reader.cache_hits}, "
          f"misses {reader.cache_misses})", flush=True)
    valid = [((d[2018] != -128).all(0) & (d[2024] != -128).all(0)) for d in data]

    entry, cols = load_deployed()
    ens = DeployedEnsemble(entry, cols, sub_batch=a.sub_batch)
    dev = ens.device
    chg_m, chg_f = _change_masks(ens)
    ref_fn = lambda q18, q24: ens(q18, q24)[:2]

    def build(name):
        torch.backends.cuda.matmul.allow_tf32 = "tf32" in name.split("_")
        if name.split("_")[0] == "ref":
            return ref_fn
        if name == "hoist":
            return Hoist(ens)
        # fold[_tf32|_bf16]            per-member loop, BN folded, sub-batch --sub-batch
        # fused[_tf32|_bf16]           stacked bmm chain, sub-batch --fused-sub-batch
        # compile[_ro|_ma][_loop]_{fp32,tf32,bf16,fp16}   torch.compile of either
        parts = name.split("_")
        prec = parts[-1] if parts[-1] in ("fp32", "tf32", "bf16", "fp16") else "fp32"
        dt = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(prec)
        if parts[0] == "fold":
            return Fused(ens, stacked=False, dtype=dt)
        if parts[0] == "fused":
            return Fused(ens, dtype=dt, sub_batch=a.fused_sub_batch)
        if parts[0] == "compile":
            mode = "reduce-overhead" if "ro" in parts else (
                "max-autotune" if "ma" in parts else "default")
            loop = "loop" in parts
            return Fused(ens, stacked=not loop, dtype=dt, compile_mode=mode,
                         sub_batch=a.sub_batch if loop else a.fused_sub_batch)
        raise SystemExit(f"unknown variant {name}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.backends.cuda.matmul.allow_tf32 = False
        _, _, ref_out = run_variant(ref_fn, data, dev)
        results = []
        fns = {}
        for name in a.variants:
            t = time.perf_counter()
            fns[name] = build(name)
            torch.backends.cuda.matmul.allow_tf32 = "tf32" in name.split("_")
            run_variant(fns[name], data[:1], dev, warm=2)   # compile/warm, untimed
            print(f"  built {name} in {time.perf_counter() - t:.1f} s", flush=True)
        for rep in range(a.repeats):                         # interleaved repeats
            for name in a.variants:
                torch.backends.cuda.matmul.allow_tf32 = "tf32" in name.split("_")
                tg, mem, out = run_variant(fns[name], data, dev)
                s = score(ref_out, out, valid, chg_m, chg_f) if rep == 0 else {}
                results.append(dict(variant=name, rep=rep, t_gpu=tg,
                                    mpx_s=npx / 1e6 / tg, peak_mb=mem, **s))
                print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v)
                                  for k, v in results[-1].items()}), flush=True)
        torch.backends.cuda.matmul.allow_tf32 = False

    print("\nvariant         median t_gpu  Mpx/s   peak MB  diff_m  diff_f  iou_m    iou_f")
    for name in a.variants:
        rs = [r for r in results if r["variant"] == name]
        tg = float(np.median([r["t_gpu"] for r in rs]))
        r0 = rs[0]
        print(f"{name:15s} {tg:10.3f}  {npx / 1e6 / tg:6.2f}  {r0['peak_mb']:7.0f}  "
              f"{r0['diff_m']:6d}  {r0['diff_f']:6d}  {r0['iou_m']:.5f}  {r0['iou_f']:.5f}")
    if a.out:
        a.out.write_text(json.dumps(dict(aoi=a.aoi, npx=npx, results=results), indent=1))


if __name__ == "__main__":
    main()
