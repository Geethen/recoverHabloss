"""The deployed model, served from raw int8 on the GPU.

Loads ``s2off_centre_m3s3_bf`` through ``infer_s2.fit_models`` -- the same
recipe, the same seed block and the same artifact cache as the reproduce
command in CLAUDE.md, so this is the deployed model and not a copy of it.

Serving is ``HierarchicalSoftmaxNN.probs_aef_only_matrix`` per member with three
things moved onto the device:

* **dequantisation** -- aef_loader's own 256-entry LUT (bit-identical to the
  elementwise formula the reference path's dask branch uses), gathered on the
  GPU, so int8 crosses the bus rather than float32 (4x fewer bytes);
* **the diff block and column order** -- ``A{i}_diff = 2024 - 2018`` in float32,
  laid out band-major exactly as ``infer_s2.stack_aef_bands`` does, then a
  transposed view, exactly as ``infer_s2.predict`` feeds the tower;
* **the member average** -- float64 accumulator, ``/ n``, cast to float32, then
  arg-max, which is ``infer_s2.predict``'s arithmetic. Only the uint8 class
  codes come back to the host.

Standardisation runs once per sub-batch, not once per member: every member
was fit on the same frame, so ``mu``/``sd`` are the same array (checked at
load; bit-identical maps, ~5% of the GPU step). The LUT is indexed with int32.

``fp16=True`` (opt-in, ``--fp16``, NOT the deployed map) folds each member's
eval-mode BatchNorm into the preceding Linear, casts the weights to half once,
and runs the four GEMMs in fp16 on one half cast of the input; standardisation,
softmax and the member mean stay fp32, and the 4-class posterior is the
grouping of the mean 9-class one (one matmul, not five). On
oslo_x6 that is 4.93 -> 1.34 s of GPU at change-IoU 0.9996 (462 merged2 px
of 16.8 M differ); bf16 is as fast with 8x the flips, and torch.compile,
CUDA graphs and fusing the members into bmm add nothing (README v5).

With ``probs=True`` the averaged 9-class posterior also comes back, quantised
on the device to whole percent (``round(p * 100)``, uint8, 255 = nodata): 9
bytes a pixel over the bus instead of 36. The 4-class posterior is NOT
returned: it is exactly the 9-class one summed over ``M`` (checked to 1e-7 on
Oslo and oslo_x6, identical arg-max), so the writer derives it on read.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

DEPLOYED = "s2off_centre_m3s3_bf"


def load_deployed(seeds: int = 5, seed: int = 0, recipe: str = DEPLOYED,
                  require_cache: bool = False):
    """``(members, aef_cols)`` for the deployed recipe, from the model cache.

    ``require_cache`` turns a cache miss into an error instead of a fit: a
    serving worker must never quietly train its own network (training is not
    bit-reproducible across GPUs, so it would map with a different model than
    every other worker). The loaded entry carries ``cache_file`` for the
    provenance fingerprint.

    Both are done by wrapping ``infer_s2``'s cache loader and model class for
    the duration of the call, NOT by editing ``infer_s2.py``: its sha256 is
    part of the model cache key (``_model_code_fingerprints``), so any edit to
    that file -- even a comment -- makes every cached model a miss and the
    next run refits.
    """
    import infer_s2 as I
    from project_paths import project_data_dir

    seen: dict = {}
    real_load, real_cls = I._load_cached_entry, I.HierarchicalSoftmaxNN

    def load(path, metadata):
        # deserialising a cached entry builds HierarchicalSoftmaxNN too: the
        # real class while loading, the refusal only for a fit
        I.HierarchicalSoftmaxNN = real_cls
        try:
            entry = real_load(path, metadata)
        finally:
            if require_cache:
                I.HierarchicalSoftmaxNN = refuse
        if entry is not None:
            seen["cache_file"] = str(path)
        else:
            seen["miss"] = str(path)
        return entry

    def refuse(*a, **k):
        raise RuntimeError(
            f"{recipe}: no cached model for seed {seed}..{seed + seeds - 1} "
            f"(looked for {seen.get('miss', '?')}) and require_cache is set -- copy "
            "the model cache to this node, or check whether src/infer_s2.py, "
            "model_zoo.py or twotower_lab.py changed (their sha256 is in the key)")
    I._load_cached_entry = load
    if require_cache:
        I.HierarchicalSoftmaxNN = refuse
    try:
        models, aef_cols, *_ = I.fit_models(
            project_data_dir("embeddings", "s2_features_habloss_recover_10m.parquet"),
            seed, [recipe], seeds, project_data_dir("models", "s2_ensembles"), True)
    finally:
        I._load_cached_entry, I.HierarchicalSoftmaxNN = real_load, real_cls
    entry = models[recipe]
    if "cache_file" in seen:
        entry["cache_file"] = seen["cache_file"]
    if entry["spec"].get("deploy") != "aef_only":
        raise SystemExit(f"{recipe} is not an AlphaEarth-only serving recipe")
    I._move_loaded_models(entry)
    return entry, list(aef_cols)


def torch_nan_to_num(t):
    import torch
    return torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)


class DeployedEnsemble:
    """Callable: ``(q18, q24)`` int8 ``(64, n)`` device tensors -> uint8 codes."""

    def __init__(self, entry, aef_cols, sub_batch: int = 262_144, probs: bool = False,
                 fp16: bool = False):
        import torch
        from aef_loader.utils import _build_dequant_lut

        self.members = entry["models"]
        self.spec = entry["spec"]
        self.cache_file = entry.get("cache_file")     # for the provenance fingerprint
        self.recipe = DEPLOYED
        m0 = self.members[0]
        self.device = torch.device(m0.device)
        self.merged_classes = list(m0.merged_classes_)
        self.fine_classes = list(m0.fine_classes_)
        for m in self.members:
            m._assert_aef_only_ok()
            if list(m.merged_classes_) != self.merged_classes or \
                    list(m.fine_classes_) != self.fine_classes:
                raise SystemExit("seed members disagree on class order")
            if list(m.aef_columns) != list(m0.aef_columns):
                raise SystemExit("seed members disagree on aef_columns")
            for mod in m._modules_:
                mod.eval()
        cols = list(m0.aef_columns)
        if cols != [c for c in self.spec["columns"] if c in set(aef_cols)]:
            raise SystemExit("model aef_columns are not the recipe's AlphaEarth columns")
        # row index of each (band, kind) in the model's column order
        at = {c: j for j, c in enumerate(cols)}
        nb = 64
        self.idx18 = torch.tensor([at[f"A{i:02d}_2018"] for i in range(nb)], device=self.device)
        self.idx24 = torch.tensor([at[f"A{i:02d}_2024"] for i in range(nb)], device=self.device)
        self.idxd = torch.tensor([at[f"A{i:02d}_diff"] for i in range(nb)], device=self.device)
        self.ncol = len(cols)
        self.lut = torch.as_tensor(_build_dequant_lut(), device=self.device)
        self.mu = [torch.as_tensor(m.mu_a, device=self.device, dtype=torch.float32)
                   for m in self.members]
        self.sd = [torch.as_tensor(m.sd_a, device=self.device, dtype=torch.float32)
                   for m in self.members]
        self.sub_batch = sub_batch
        self.probs = probs
        # one standardisation for all members when they share mu/sd (they do:
        # same training frame); otherwise fall back to per-member
        self.shared_std = all(torch.equal(self.mu[0], mu) and torch.equal(self.sd[0], sd)
                              for mu, sd in zip(self.mu, self.sd))
        self.fp16 = fp16
        self.compact = True
        # Recoveries, counted for the run record (a non-zero value is worth
        # knowing; neither changes a pixel that would otherwise be produced).
        self.oom_backoffs = 0           # sub-batch halvings after a CUDA OOM
        self.fp16_fallbacks = 0         # fp16 sub-batches recomputed in fp32
        self.min_sub_batch = 8192
        # fp16: weights folded and cast to half ONCE; no autocast (it re-cast
        # the input and the weights per member per sub-batch)
        self.folded = ([[(W.half(), b.half()) for W, b in self._fold_member(m)]
                        for m in self.members] if fp16 else None)
        if fp16 and not self.shared_std:
            raise SystemExit("--fp16 assumes the members share mu/sd")
        self.M_f32 = m0._M.detach().float()
        # fine -> merged grouping (9 x 4 one-hot), shared by every member
        M = m0._M.detach().cpu().numpy()
        for m in self.members[1:]:
            if not np.array_equal(m._M.detach().cpu().numpy(), M):
                raise SystemExit("seed members disagree on the fine->merged grouping")
        self.group = M
        # change flag per merged class (index space, never per pixel)
        self.is_change = np.array(
            ["->" in c and c.split(" -> ")[0] != c.split(" -> ")[-1]
             for c in self.merged_classes])
        self._is_change_t = torch.as_tensor(self.is_change, device=self.device)

    @staticmethod
    def _fold_member(m):
        """``[(W, b)] x 4`` with eval BatchNorm folded in (fold in float64)."""
        import torch
        import torch.nn as nn
        t = m.trunk.aef_tower
        ok = (len(t) == 10 and isinstance(t[0], nn.Linear) and isinstance(t[1], nn.BatchNorm1d)
              and isinstance(t[2], nn.GELU) and isinstance(t[4], nn.Linear)
              and isinstance(t[5], nn.BatchNorm1d) and isinstance(t[6], nn.GELU)
              and isinstance(t[8], nn.Linear) and isinstance(t[9], nn.GELU)
              and m.head == "flat" and getattr(m, "_block_net", None) is None)
        if not ok:
            raise SystemExit("--fp16 needs the flat Linear/BN/GELU tower of the deployed recipe")

        def fold(lin, bn=None):
            W, b = lin.weight.detach().double(), lin.bias.detach().double()
            if bn is not None:
                g = bn.weight.detach().double() / torch.sqrt(
                    bn.running_var.detach().double() + bn.eps)
                W = W * g[:, None]
                b = (b - bn.running_mean.detach().double()) * g + bn.bias.detach().double()
            return W.float(), b.float()
        return [fold(t[0], t[1]), fold(t[4], t[5]), fold(t[8]), fold(m.fine_head)]

    def _standardise(self, k, x):
        return torch_nan_to_num((x - self.mu[k]) / self.sd[k])

    def _member_probs(self, k, x, z=None, fp32=False):
        """``probs_aef_only_matrix`` for member k, left on the device.

        ``z`` is the standardised input when it is shared by every member;
        ``fp32`` forces the deployed path even when fp16 weights are loaded."""
        import torch
        m = self.members[k]
        if z is None:
            z = self._standardise(k, x)
        if self.folded is not None and not fp32:
            p_fine = self._member_fp16(k, z.half())
        else:
            rep = m.trunk.aef_tower(z)
            p_fine = m._compose_block(torch.softmax(m._fine_logits(rep), dim=1), rep)
        return p_fine, p_fine @ m._M

    def _member_fp16(self, k, zh):
        """Fine posterior of member k from a half-precision standardised input."""
        import torch
        import torch.nn.functional as F
        L = self.folded[k]
        h = F.gelu(F.linear(zh, *L[0]))
        h = F.gelu(F.linear(h, *L[1]))
        h = F.gelu(F.linear(h, *L[2]))
        return torch.softmax(F.linear(h, *L[3]).float(), dim=1)

    def _subbatch_fp16(self, x):
        """(pm, pf) float32 for one sub-batch: one standardisation, one half cast,
        fp32 member sum, one grouping matmul on the mean (the 4-class posterior
        IS the group sum of the 9-class one)."""
        zh = self._standardise(0, x).half()
        pf = self._member_fp16(0, zh)
        for k in range(1, len(self.members)):
            pf = pf + self._member_fp16(k, zh)
        pf = pf / len(self.members)
        return pf @ self.M_f32, pf

    def _subbatch_fp32(self, x):
        """(pm, pf) float32 for one sub-batch on the deployed fp32 path:
        float64 member accumulator, ``/ n``, cast -- ``infer_s2.predict``'s
        arithmetic."""
        import torch
        z = self._standardise(0, x) if self.shared_std else None
        n = x.shape[0]
        acc_m = torch.zeros((n, len(self.merged_classes)), dtype=torch.float64,
                            device=self.device)
        acc_f = torch.zeros((n, len(self.fine_classes)), dtype=torch.float64,
                            device=self.device)
        for k in range(len(self.members)):
            pf, pm = self._member_probs(k, x, z, fp32=True)
            acc_m += pm.float()
            acc_f += pf.float()
        return ((acc_m / len(self.members)).float(),
                (acc_f / len(self.members)).float())

    def features(self, q18, q24):
        """``(n, ncol)`` float32 view, the layout ``infer_s2.predict`` feeds."""
        import torch
        a = self.lut[q18.int() + 128]            # (64, n); int32 index, same gather
        b = self.lut[q24.int() + 128]
        X = torch.empty((self.ncol, a.shape[1]), dtype=torch.float32, device=self.device)
        X[self.idx18] = a
        X[self.idx24] = b
        X[self.idxd] = torch.sub(b, a)
        return X.T

    def __call__(self, q18, q24):
        """uint8 ``(merged_idx, fine_idx, change, valid)``, each ``(n,)``, on device.

        With ``self.probs`` a fifth item: ``(n_fine, n)`` uint8 percent, 255 where
        invalid.

        Pixels without both years (-128 in either) are written as nodata, so
        with ``self.compact`` (default) the network only sees the valid ones:
        a window with none skips the model, a partial one is gathered,
        run and scattered back. The model is pixel-wise, so this is the same
        arithmetic per pixel; it matters on coast and UTM-zone-edge tiles
        (3-8% valid on the two edge tiles tested), not inland (oslo_x6 100%)."""
        import torch
        valid = (q18 != -128).all(0) & (q24 != -128).all(0)
        if not self.compact or bool(valid.all()):
            return self._run_safe(q18, q24, valid)
        n = q18.shape[1]
        out_m = torch.zeros(n, dtype=torch.uint8, device=self.device)
        out_f = torch.zeros(n, dtype=torch.uint8, device=self.device)
        out_p = (torch.full((len(self.fine_classes), n), 255, dtype=torch.uint8,
                            device=self.device) if self.probs else None)
        idx = valid.nonzero().squeeze(1)
        if idx.numel():
            sub = self._run_safe(q18[:, idx], q24[:, idx], valid[idx])
            out_m[idx], out_f[idx] = sub[0], sub[1]
            if out_p is not None:
                out_p[:, idx] = sub[4]
        change = self._is_change_t[out_m.long()].to(torch.uint8)
        if out_p is not None:
            return out_m, out_f, change, valid, out_p
        return out_m, out_f, change, valid

    def _run_safe(self, q18, q24, valid):
        """``_run``, halving ``sub_batch`` on a CUDA out-of-memory (another
        worker on the same GPU, a fragmented allocator) down to
        ``min_sub_batch``. The model is pixel-wise, so the sub-batch size
        changes no output."""
        import torch
        while True:
            try:
                return self._run(q18, q24, valid)
            except torch.cuda.OutOfMemoryError:
                if self.sub_batch <= self.min_sub_batch:
                    raise
                torch.cuda.empty_cache()
                self.sub_batch = max(self.sub_batch // 2, self.min_sub_batch)
                self.oom_backoffs += 1
                warnings.warn(f"CUDA OOM: sub_batch -> {self.sub_batch}", stacklevel=2)

    def _run(self, q18, q24, valid):
        """The model over every column of ``q18``/``q24``."""
        import torch
        n = q18.shape[1]
        out_m = torch.empty(n, dtype=torch.uint8, device=self.device)
        out_f = torch.empty(n, dtype=torch.uint8, device=self.device)
        out_p = torch.empty((len(self.fine_classes), n), dtype=torch.uint8,
                            device=self.device) if self.probs else None
        with torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for s in range(0, n, self.sub_batch):
                e = min(s + self.sub_batch, n)
                x = self.features(q18[:, s:e], q24[:, s:e])
                if self.folded is not None:
                    pm, pf = self._subbatch_fp16(x)
                    if not bool(torch.isfinite(pf).all()):
                        # fp16 overflow on an out-of-range input would arg-max
                        # NaN to class 0 silently; redo this sub-batch in fp32
                        self.fp16_fallbacks += 1
                        pm, pf = self._subbatch_fp32(x)
                else:
                    pm, pf = self._subbatch_fp32(x)
                out_m[s:e] = pm.argmax(1).to(torch.uint8)
                out_f[s:e] = pf.argmax(1).to(torch.uint8)
                if out_p is not None:
                    out_p[:, s:e] = torch.round(pf * 100).to(torch.uint8).T
        change = self._is_change_t[out_m.long()].to(torch.uint8)
        if out_p is not None:
            out_p[:, ~valid] = 255
            return out_m, out_f, change, valid, out_p
        return out_m, out_f, change, valid
