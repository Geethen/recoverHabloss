"""The nature4 ensemble as one lean half-precision forward, products on the device.

Same networks as ``nature4.Nature4Ensemble`` (``--fp16``), without what made it
wait: BatchNorm is folded into the Linear before it and weights are cast to half
ONCE (autocast re-cast them 32 times a window), the endpoint pair is standardised
once for all siamese members, finiteness is checked once per call instead of per
network, and everything a run writes -- class codes, percentages, LAC set masks
and sizes -- leaves the device as uint8/uint16 instead of 13 float32 bands that
the CPU then turned into sets.

Built from a loaded ``Nature4Ensemble`` and checked against it on real pixels
(``check``): a recipe this file does not cover is refused, never approximated.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger("inferenceengine.fastnature4")
MIN_SUB_BATCH = 8192
PAD = 8          # GEMM widths are padded to a multiple of this (the mixer's is 577)
BUCKET = 16_384  # --compile: sub-batches are padded to a multiple of this


def _fold(lin, bn, dev):
    """(W, b) half of ``bn(lin(x))`` in eval mode, folded in float64."""
    W, b = lin.weight.detach().double(), lin.bias.detach().double()
    if bn is not None:
        s = bn.weight.detach().double() / (bn.running_var.double() + bn.eps).sqrt()
        b = (b - bn.running_mean.double()) * s + bn.bias.detach().double()
        W = W * s[:, None]
    return W.half().to(dev), b.half().to(dev)


def lac_thresholds(entry) -> np.ndarray:
    """Smallest probability at which class k enters the LAC set, read off the
    calibrated object by bisection on its own ``fn`` (no private attributes)."""
    if entry["method"] not in ("lac|marginal", "lac|class", "lac|clustered"):
        raise SystemExit(f"{entry['tag']}: only LAC sets run on the device")
    K = len(entry["classes"])
    lo, hi = np.zeros(K), np.ones(K)

    def included(p):
        P = np.repeat(((1 - p) / (K - 1))[:, None], K, 1)
        P[np.arange(K), np.arange(K)] = p
        return np.asarray(entry["fn"](P), bool)[np.arange(K), np.arange(K)]
    always, ever = included(lo), included(hi)
    for _ in range(50):
        mid = (lo + hi) / 2
        inc = included(mid)
        hi, lo = np.where(inc, mid, hi), np.where(inc, lo, mid)
    return np.where(always, 0.0, np.where(ever, hi, np.inf))


def with_backoff(fast, fn, *args):
    """``fn(*args)``; a CUDA out-of-memory halves ``fast.sub_batch`` and runs it
    again, down to ``MIN_SUB_BATCH``. The smaller size is kept for later windows."""
    import torch
    while True:
        try:
            return fn(*args)
        except torch.cuda.OutOfMemoryError:
            if fast.sub_batch <= MIN_SUB_BATCH:
                raise
        # outside the handler: the traceback keeps the failed forward's tensors alive
        fast.sub_batch = max(fast.sub_batch // 2, MIN_SUB_BATCH)
        fast.oom_backoffs += 1
        log.warning("CUDA out of memory: sub-batch -> %d", fast.sub_batch)
        torch.cuda.empty_cache()


class FastNature4:
    """``run(q18, q24)`` int8 ``(64, n)`` -> dict of device tensors (n,) / (K, n)."""

    def __init__(self, ens, sub_batch: int = 65_536, compile: bool = False):
        import torch
        self.ens, self.dev, self.sub_batch = ens, ens.device, sub_batch
        dev = self.dev
        if len(ens.std_keys) != 1:
            raise SystemExit("fast nature4: members do not share one standardisation")
        g, mu, sd = ens.std_keys[0]
        nb = 64
        canon = torch.cat([ens.idx18, ens.idx24, ens.idxd])       # [x18 | x24 | diff]
        pos = {int(c): j for j, c in enumerate(canon)}
        to_canon = torch.tensor([pos[int(c)] for c in g], device=dev)   # z column -> canonical
        inv = torch.argsort(to_canon)                             # canonical -> z column
        self.mu, self.sd = mu[inv][:, None], sd[inv][:, None]
        self.siam, self.flat = [], []
        for k, mem in enumerate(ens.members):
            nets = []
            for m in mem["models"]:
                if m.head != "flat" or getattr(m, "_block_net", None) is not None:
                    raise SystemExit(f"fast nature4: {mem['name']} has an unsupported head")
                t = m.trunk.aef_tower
                head = _fold(m.fine_head, None, dev)
                if mem["siam"]:
                    ok = (t.combine, t.year_adapter, t.crfe, t.pyramid, t.fiim, t.years, t.d_end,
                          t.d_extra) == ("conc", "none", "none", False, "cross", None, nb, nb)
                    order = t.reorder if t.reorder is not None else torch.arange(192, device=dev)
                    if not ok or not torch.equal(to_canon[order.to(dev)], torch.arange(192, device=dev)):
                        raise SystemExit(f"fast nature4: {mem['name']}: unsupported siamese options")
                    W, b = _fold(t.mixer[0], t.mixer[1], dev)
                    pad = -W.shape[1] % PAD
                    W = torch.cat([W, W.new_zeros(W.shape[0], pad)], 1)
                    gw, gb = _fold(t.fiim_gate, None, dev)
                    d = gw.shape[0]
                    nets.append(dict(e=[_fold(t.enc[0], t.enc[1], dev), _fold(t.enc[4], t.enc[5], dev),
                                        _fold(t.enc[8], None, dev)],
                                     # both halves of the gate in one GEMM: own date, other date
                                     g=(torch.cat([gw[:, :d], gw[:, d:]]), torch.cat([gb, gb * 0])), m1=(W, b),
                                     pad=pad, m2=_fold(t.mixer[4], None, dev), head=head))
                else:
                    W, b = _fold(t[0], t[1], dev)
                    nets.append(dict(l=[(W[:, inv].contiguous(), b), _fold(t[4], t[5], dev),
                                        _fold(t[8], None, dev)], head=head))
            (self.siam if mem["siam"] else self.flat).append((k, nets, mem["G"]))
        self.cp = []
        for e in ens.cp or []:
            t = torch.tensor(lac_thresholds(e), dtype=torch.float32, device=dev)
            bit = (1 << torch.arange(len(t), device=dev)).to(torch.int32)
            self.cp.append((e["tag"], e["level"], t, bit))
        self.fallbacks = self.oom_backoffs = 0
        self.compiled = None
        if compile:
            self._build_folded(inv)
            import torch._dynamo
            cfg = torch._dynamo.config
            for name in ("recompile_limit", "cache_size_limit"):   # one graph per bucket
                if hasattr(cfg, name):
                    setattr(cfg, name, max(getattr(cfg, name), 32))
            self.compiled = torch.compile(self._posterior_folded, dynamic=False)

    # ------------------------------------------------- folded + compiled path
    def _build_folded(self, inv):
        """``--compile``: the same networks with every affine step that sits in
        front of a Linear folded into it, in float64, then cast to half once.

        - standardisation ``(x - mu) / sd`` into each first layer (flat, encoder
          per date, the mixer's diff block);
        - the diff block ``b - a`` into the two dates (it is linear in them), so
          the flat net takes the 128 date columns, not 192;
        - the mixer's ``d = eb - ea`` into its ``ea``/``eb`` columns (``|d|``
          stays, it is not linear).
        Exact algebra: only fp16 rounding differs (Oslo, 2.95 M px against fp32:
        66/75 four/nine-class flips, the plain path 53/91)."""
        import torch
        ens, dev = self.ens, self.dev
        g, mu, sd = ens.std_keys[0]
        mu_c, sd_c = mu[inv].double(), sd[inv].double()          # canonical order
        if not bool((sd_c > 0).all()):
            raise SystemExit("fast nature4 --compile: a zero standard deviation")
        self.mu_z = mu[inv][:128].float().view(2, 1, 64)
        self.sd_z = sd[inv][:128].float().view(2, 1, 64)

        def f64(lin, bn):
            W, b = lin.weight.detach().double(), lin.bias.detach().double()
            if bn is not None:
                s = bn.weight.detach().double() / (bn.running_var.double() + bn.eps).sqrt()
                b = (b - bn.running_mean.double()) * s + bn.bias.detach().double()
                W = W * s[:, None]
            return W.to(dev), b.to(dev)

        def half(W, b):
            return W.half().contiguous(), b.half()

        self.siam_f, self.flat_f = [], []
        for k, mem in enumerate(ens.members):
            nets = []
            for m in mem["models"]:
                t = m.trunk.aef_tower
                head = half(*f64(m.fine_head, None))
                if mem["siam"]:
                    W1, b1 = f64(t.mixer[0], t.mixer[1])          # [ea eb d |d| cos zx]
                    e = (W1.shape[1] - 1 - 64) // 4
                    Wea, Web, Wd, Wad = (W1[:, i * e:(i + 1) * e] for i in range(4))
                    Wc, Wzx = W1[:, 4 * e:4 * e + 1], W1[:, 4 * e + 1:] / sd_c[128:][None]
                    b1 = b1 - Wzx @ mu_c[128:]
                    Wm = torch.cat([Wea - Wd, Web + Wd, Wad, Wc, -Wzx, Wzx], 1)   # [ea eb |d| cos a b]
                    pad = -Wm.shape[1] % PAD
                    Wm = torch.cat([Wm, Wm.new_zeros(Wm.shape[0], pad)], 1)
                    gw, gb = f64(t.fiim_gate, None)
                    d = gw.shape[0]
                    nets.append(dict(e0=half(*f64(t.enc[0], t.enc[1])), e1=half(*f64(t.enc[4], t.enc[5])),
                                     e2=half(*f64(t.enc[8], None)),
                                     g=half(torch.cat([gw[:, :d], gw[:, d:]]), torch.cat([gb, gb * 0])),
                                     m1=half(Wm, b1), pad=pad, m2=half(*f64(t.mixer[4], None)), head=head))
                else:
                    W0, b0 = f64(t[0], t[1])
                    W0 = W0[:, inv] / sd_c[None]
                    b0 = b0 - W0 @ mu_c
                    Wa, Wb, Wd = W0[:, :64], W0[:, 64:128], W0[:, 128:]
                    nets.append(dict(l=[half(torch.cat([Wa - Wd, Wb + Wd], 1), b0),
                                        half(*f64(t[4], t[5])), half(*f64(t[8], None))], head=head))
            (self.siam_f if mem["siam"] else self.flat_f).append((k, nets, mem["G"]))

    def _siam_f(self, net, A, B, x):
        import torch
        import torch.nn.functional as F
        n = A.shape[0]
        zz = ((torch.stack([A, B]) - self.mu_z) / self.sd_z).view(2 * n, 64).half()
        h = F.gelu(F.linear(zz, *net["e0"]))
        h = F.gelu(F.linear(h, *net["e1"]))
        h = F.linear(h, *net["e2"])
        s, o = F.linear(h, *net["g"]).chunk(2, 1)
        ea = h[:n] * (1 + torch.tanh(s[:n] + o[n:]))
        eb = h[n:] * (1 + torch.tanh(s[n:] + o[:n]))
        cos = F.cosine_similarity(ea.float(), eb.float(), dim=1, eps=1e-8).unsqueeze(1)
        parts = [ea, eb, (eb - ea).abs(), cos.half(), x]
        if net["pad"]:
            parts.append(x.new_zeros(n, net["pad"]))
        r = F.gelu(F.linear(torch.cat(parts, 1), *net["m1"]))
        r = F.gelu(F.linear(r, *net["m2"]))
        return torch.softmax(F.linear(r, *net["head"]).float(), 1)

    @staticmethod
    def _flat_f(net, x):
        import torch
        import torch.nn.functional as F
        for W, b in net["l"]:
            x = F.gelu(F.linear(x, W, b))
        return torch.softmax(F.linear(x, *net["head"]).float(), 1)

    def _posterior_folded(self, q18, q24):
        import torch
        E = self.ens
        A = E.lut[q18.int() + 128].T.float()                     # (n, 64) per date
        B = E.lut[q24.int() + 128].T.float()
        x = torch.cat([A, B], 1).half()
        q, within = 0, 0
        for k, nets, G in self.siam_f:
            p4 = 0
            for net in nets:
                pf = self._siam_f(net, A, B, x)
                xx = pf @ G
                p4 = p4 + xx / xx.sum(1, keepdim=True).clamp_min(1e-12)
                within = within + pf / len(nets)
            q = q + p4 / len(nets) * E.W[k]
        for k, nets, G in self.flat_f:
            p4 = 0
            for net in nets:
                xx = self._flat_f(net, x) @ G
                p4 = p4 + xx / xx.sum(1, keepdim=True).clamp_min(1e-12)
            q = q + p4 / len(nets) * E.W[k]
        q = q / q.sum(1, keepdim=True).clamp_min(1e-12)
        within = within / len(self.siam_f)
        tot = (within @ E.grp_onehot).clamp_min(1e-12)
        return q, (within / (tot @ E.grp_onehot.T) * (q @ E.grp_onehot.T)) @ E.fold9

    # ------------------------------------------------------------- networks
    @staticmethod
    def _siam(net, zz, zx):
        """Fine posterior of one siamese network; ``zz`` = [z18; z24] stacked."""
        import torch
        import torch.nn.functional as F
        n = zx.shape[0]
        h = F.gelu(F.linear(zz, *net["e"][0]))
        h = F.gelu(F.linear(h, *net["e"][1]))
        h = F.linear(h, *net["e"][2])
        a, b = h[:n], h[n:]
        s, o = F.linear(h, *net["g"]).chunk(2, 1)             # gate: own date, other date
        ea = a * (1 + torch.tanh(s[:n] + o[n:]))
        eb = b * (1 + torch.tanh(s[n:] + o[:n]))
        d = eb - ea
        fa, fb = ea.float(), eb.float()
        cos = F.cosine_similarity(fa, fb, dim=1, eps=1e-8).unsqueeze(1)
        parts = [ea, eb, d, d.abs(), cos.half(), zx]
        if net["pad"]:
            parts.append(zx.new_zeros(n, net["pad"]))
        r = F.gelu(F.linear(torch.cat(parts, 1), *net["m1"]))
        r = F.gelu(F.linear(r, *net["m2"]))
        return torch.softmax(F.linear(r, *net["head"]).float(), 1)

    @staticmethod
    def _flat(net, z):
        import torch
        import torch.nn.functional as F
        for W, b in net["l"]:
            z = F.gelu(F.linear(z, W, b))
        return torch.softmax(F.linear(z, *net["head"]).float(), 1)

    def posterior(self, q18, q24):
        """(q (n,4), p9 (n,9)) float32: ``Nature4Ensemble._run``'s composition."""
        import torch
        if self.compiled is not None:
            # pad to a multiple of BUCKET so the compiled graph sees a handful of
            # shapes, not one per window (int8 zeros are a valid input); and make
            # it contiguous -- a column slice keeps its parent's row stride, which
            # differs per window and is a recompile each (34 on 15 tiles, then eager)
            n = q18.shape[1]
            m = -(-n // BUCKET) * BUCKET
            q18 = torch.nn.functional.pad(q18, (0, m - n)).contiguous()
            q24 = torch.nn.functional.pad(q24, (0, m - n)).contiguous()
            q, p9 = self.compiled(q18, q24)
            return q[:n], p9[:n]
        E = self.ens
        a, b = E.lut[q18.int() + 128], E.lut[q24.int() + 128]
        z = torch.nan_to_num((torch.cat([a, b, b - a]) - self.mu) / self.sd).half().T.contiguous()
        zz, zx = torch.cat([z[:, :64], z[:, 64:128]]), z[:, 128:].contiguous()
        q, within = 0, 0
        for nets, G, k, f in [(n, G, k, self._siam) for k, n, G in self.siam] + \
                             [(n, G, k, self._flat) for k, n, G in self.flat]:
            p4 = 0
            for net in nets:
                pf = f(net, zz, zx) if f is self._siam else f(net, z)
                x = pf @ G
                p4 = p4 + x / x.sum(1, keepdim=True).clamp_min(1e-12)
                if f is self._siam:
                    within = within + pf / len(nets)
            q = q + p4 / len(nets) * E.W[k]
        q = q / q.sum(1, keepdim=True).clamp_min(1e-12)
        within = within / len(self.siam)
        tot = (within @ E.grp_onehot).clamp_min(1e-12)
        return q, (within / (tot @ E.grp_onehot.T) * (q @ E.grp_onehot.T)) @ E.fold9

    # ------------------------------------------------------------- products
    def _products(self, q, p9, probs, margin):
        import torch
        out = {"merged2": q.argmax(1).to(torch.uint8), "coarse3": p9.argmax(1).to(torch.uint8)}
        out["change"] = self.ens._is_change_t[out["merged2"].long()].to(torch.uint8)
        if probs:
            out["coarse3_prob"] = (p9.clamp(0, 1) * 100).round().to(torch.uint8).T
            out["merged2_prob"] = (q.clamp(0, 1) * 100).round().to(torch.uint8).T
        if margin:
            out["margin"] = p9[:, self.ens.ia] - p9[:, self.ens.inn]
        for tag, level, t, bit in self.cp:
            if level == "bin":
                pc = q[:, 0] + q[:, 1]
                P = torch.stack([1 - pc, pc], 1)
            else:
                P = q if level == "four" else p9
            P = P.clamp(0, 1)
            S = P / P.sum(1, keepdim=True).clamp_min(1e-12) >= t
            out[f"{tag}_size"] = S.sum(1, dtype=torch.uint8)
            out[f"{tag}_mask"] = (S * bit).sum(1, dtype=torch.int32).to(torch.uint16)
        return out

    def dispatch(self, q18, q24, probs=False, margin=False):
        """(products, all-finite flag as a device bool) without waiting for the GPU."""
        import torch
        with torch.inference_mode():
            outs, fin = [], []
            for lo in range(0, q18.shape[1], self.sub_batch):
                q, p9 = self.posterior(q18[:, lo:lo + self.sub_batch], q24[:, lo:lo + self.sub_batch])
                fin.append(torch.isfinite(q).all() & torch.isfinite(p9).all())
                outs.append(self._products(q, p9, probs, margin))
            return {k: torch.cat([o[k] for o in outs], -1) for k in outs[0]}, torch.stack(fin).all()

    def slow(self, q18, q24, probs=False, margin=False):
        """The same products from the fp32 ensemble (a half-precision overflow)."""
        import torch
        E, sb, outs = self.ens, min(16_384, self.sub_batch), []
        torch.cuda.empty_cache()
        ac, pr = E.autocast, E.probs
        E.autocast, E.probs = None, True
        try:
            with torch.inference_mode():
                for lo in range(0, q18.shape[1], sb):
                    r = E._run(q18[:, lo:lo + sb], q24[:, lo:lo + sb])
                    outs.append(self._products(r[3], r[4], probs, margin))
        finally:
            E.autocast, E.probs = ac, pr
        self.fallbacks += 1
        return {k: torch.cat([o[k] for o in outs], -1) for k in outs[0]}

    def run(self, q18, q24, probs=False, margin=False):
        out, ok = self.dispatch(q18, q24, probs, margin)
        return out if bool(ok) else self.slow(q18, q24, probs, margin)

    def check(self, q18, q24, tol=0.02):
        """Max posterior difference from the fp32 ensemble on real pixels."""
        import torch
        q18, q24 = q18[:, :16384], q24[:, :16384]
        ac, self.ens.autocast = self.ens.autocast, None
        pr, self.ens.probs = self.ens.probs, True
        try:
            r = self.ens._run(q18, q24)
        finally:
            self.ens.autocast, self.ens.probs = ac, pr
        with torch.inference_mode():
            q, p9 = self.posterior(q18, q24)
        d = max(float((q - r[3]).abs().max()), float((p9 - r[4]).abs().max()))
        if not d < tol:
            raise SystemExit(f"fast nature4 differs from the ensemble by {d:.4f} on real pixels")
        return d
