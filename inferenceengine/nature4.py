"""The four-class Nature ensemble (``infer_nature4.py``) as an engine backend.

``--model nature4 --ensemble-dir DIR`` serves an ensemble persisted by
``infer_nature4.py --save-ensemble DIR`` (three members x seeds, class-wise
member weights ``W``), AlphaEarth-only with the Sentinel-2 gate off, exactly the
read ``infer_nature4.run`` makes, but window by window on the device:

    int8 -> LUT dequant -> per member: standardise -> tower -> fine softmax
         -> four-level posterior (``to_level``), seed mean
    q   = sum_k W_k * P_k, renormalised          -> four-class codes  (``*_merged2``)
    p9  = chain rule: siamese fine posterior within each level x q,
          ``Nature -> Logged`` folded into ``Nature -> Nature``
                                                  -> nine-class codes (``*_coarse3``)
    d   = p9[A->A] - p9[N->N]                      -> margin for ``--sharpen``

``--sharpen ALPHA`` is ``infer_nature4.sharpen_stable``: a 5x5 local-mean
unsharp decode on ``d`` that may only swap ``A->A`` <-> ``N->N`` pixels. It needs
neighbours across window edges, so the writer keeps ``d`` in a float32 scratch
raster and runs the decode in strips with a 2-pixel halo at ``close``; with
``scipy.ndimage``'s reflect mode at the true raster edges that is the
whole-raster result exactly. Outputs ``*_merged2_sharp.tif`` and
``*_coarse3_sharp.tif`` beside the plain maps.

In tile mode each 8192^2 tile is sharpened alone, so its outer 2 px read a
reflected neighbourhood instead of the next tile's. The writer therefore also
publishes ``*_margin_edge.tif``: ``d`` (float32, exact) on the outer
``EDGE_BAND`` = 4 px of the tile and NaN inside (sparse, a few hundred KB).
``mosaic.py`` reads the bands of abutting tiles together and re-decodes the
outer 2 px with the true neighbourhood -- the result a single raster over the
whole region would give.

Class codes: ``merged2`` follows ``LEVEL`` order (``infer_nature4``'s own code
order, NOT sorted), ``coarse3`` the sorted nine-class names. Read the ``.qml``.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np

from .model import REPO, torch_nan_to_num  # noqa: F401  (puts src/ on sys.path)

os.environ.setdefault("NATURE4_DEF", "crib")

SHARP_HALO = 2          # uniform_filter(5) reaches 2 px
EDGE_BAND = 2 * SHARP_HALO   # margin kept at tile edges: 2 px re-decoded + their 2 px halo


def sharpened_margin(d, alpha):
    """``infer_nature4.sharpen_stable``'s unsharp step on the margin ``d``."""
    from scipy import ndimage as ndi
    return d + alpha * (d - ndi.uniform_filter(d, 5))


def sharpen_codes(s, c9, c4, codes, nodata=255):
    """Apply the sharpened margin ``s`` to one block of class codes.

    Only stable ``A->A``/``N->N`` pixels may swap (``s > 0`` -> ``A->A``), and
    the four-class code follows where it is ``other``/``stable``; change pixels
    are never touched. ``codes = (ia, inn, other, stable)``. Returns ``(o4, o9)``."""
    ia, inn, other, stable = codes
    valid = c9 != nodata
    st = valid & np.isin(c9, [ia, inn])
    o9 = c9.copy()
    o9[st] = np.where(s[st] > 0, ia, inn)
    o4 = c4.copy()
    m4 = st & np.isin(c4, [other, stable])
    o4[m4] = np.where(o9[m4] == ia, other, stable)
    return o4, o9


class Nature4Ensemble:
    """Callable: ``(q18, q24)`` int8 ``(64, n)`` device tensors ->
    ``(codes4, codes9, change, valid, margin)`` on the device."""

    def __init__(self, ens_dir: Path, sub_batch: int = 32_768, device=None,
                 sharpen: float | None = 1.0):
        import torch  # noqa: I001  (infer_nature4 is first- or third-party by checkout)
        from aef_loader.utils import _build_dequant_lut

        import infer_nature4 as I

        if os.environ.get("NATURE4_DEF") != "crib":
            raise SystemExit("nature4 backend needs NATURE4_DEF=crib")
        ens_dir = Path(ens_dir)
        fitted, W, aef_cols, _eq, _fit, man = I.load_ensemble(ens_dir, device)
        if list(fitted) != list(I.MEMBERS):
            raise SystemExit(f"ensemble members {list(fitted)} != {list(I.MEMBERS)}")
        self.manifest = man
        self.cache_file = str(ens_dir / "ensemble.pkl")
        self.recipe = f"nature4:{man.get('model')}"
        self.sharpen = sharpen
        self.sub_batch = sub_batch
        self.min_sub_batch = 8192
        self.oom_backoffs = 0
        self.fp16_fallbacks = 0
        self.probs = False
        self.compact = True
        self.group = None                 # 4-class is not a group sum of the 9-class here

        m0 = next(iter(fitted.values()))[1][0]
        self.device = torch.device(m0.device)
        dev = self.device
        self.level = list(I.LEVEL)
        self.merged_classes = [I.NAMES[g] for g in self.level]
        self.W = torch.as_tensor(np.asarray(W, "float32"), device=dev)          # (members, 4)

        # AlphaEarth feature block in the ensemble's own column order
        self.aef_cols = list(aef_cols)
        at = {c: j for j, c in enumerate(self.aef_cols)}
        nb = 64
        self.idx18 = torch.tensor([at[f"A{i:02d}_2018"] for i in range(nb)], device=dev)
        self.idx24 = torch.tensor([at[f"A{i:02d}_2024"] for i in range(nb)], device=dev)
        self.idxd = torch.tensor([at[f"A{i:02d}_diff"] for i in range(nb)], device=dev)
        self.ncol = len(self.aef_cols)
        if self.ncol != 3 * nb:
            raise SystemExit(f"expected 192 AlphaEarth columns (2018, 2024, diff), got {self.ncol}")
        self.lut = torch.as_tensor(_build_dequant_lut(), device=dev)

        # per member: models, column gather, fine->level matrix
        self.members = []
        siam = [k for k, (_, sp) in I.MEMBERS.items() if sp["kind"] != "flat4"]
        self.siam_names = siam
        fine_siam = None
        for name, (cols, models) in fitted.items():
            fc = list(models[0].fine_classes_)
            for m in models:
                m._assert_aef_only_ok()
                if list(m.fine_classes_) != fc:
                    raise SystemExit(f"{name}: seeds disagree on fine classes")
                for mod in m._modules_:
                    mod.eval()
            G = I.to_level(np.eye(len(fc), dtype="float64"), fc)        # row i = level of class i
            self.members.append(dict(
                name=name, models=models, fine=fc, cols=list(cols),
                gather=[torch.tensor([at[c] for c in m.aef_columns], device=dev) for m in models],
                mu=[torch.as_tensor(m.mu_a, device=dev, dtype=torch.float32) for m in models],
                sd=[torch.as_tensor(m.sd_a, device=dev, dtype=torch.float32) for m in models],
                G=torch.as_tensor(G, dtype=torch.float32, device=dev),
                siam=name in siam))
            if name in siam:
                if fine_siam is None:
                    fine_siam = fc
                elif fc != fine_siam:
                    raise SystemExit("siamese members disagree on fine classes")
        # standardisation is shared wherever (columns, mu, sd) agree -- checked, not
        # assumed: z is computed once per distinct key per sub-batch
        self.std_keys = []
        for mem in self.members:
            mem["key"] = []
            for g, mu, sd in zip(mem["gather"], mem["mu"], mem["sd"]):
                for j, (g2, mu2, sd2) in enumerate(self.std_keys):
                    if torch.equal(g, g2) and torch.equal(mu, mu2) and torch.equal(sd, sd2):
                        mem["key"].append(j)
                        break
                else:
                    self.std_keys.append((g, mu, sd))
                    mem["key"].append(len(self.std_keys) - 1)
        self.autocast = None              # torch.float16 under --fp16 (load_nature4)
        self.fp16 = False
        # chain rule: level of each siamese fine class, then fold to the sorted nine
        grp = np.array([I.first_level(c) for c in fine_siam])
        self.grp_onehot = torch.as_tensor(
            np.stack([grp == g for g in self.level], 1).astype("float32"), device=dev)  # (nf, 4)
        names = ["Nature -> Nature" if c == I.LOGGED else c for c in fine_siam]
        u9 = sorted(set(names))
        F = np.zeros((len(fine_siam), len(u9)), "float32")
        for j, c in enumerate(names):
            F[j, u9.index(c)] = 1.0
        self.fold9 = torch.as_tensor(F, device=dev)
        self.fine_classes = u9
        self.ia = u9.index("Artificial -> Artificial")
        self.inn = u9.index("Nature -> Nature")
        self.is_change = np.array([g in ("loss", "gain") for g in self.level])
        self._is_change_t = torch.as_tensor(self.is_change, device=dev)
        self._checked = False
        self.cp = None                    # conformal set constructors (set_conformal)

    # ------------------------------------------------------------- conformal
    def set_conformal(self, path):
        """Load calibrated set constructors written by ``conformal_pyconf.py
        deploy``: a cloudpickle of ``{"entries": [{tag, level, method, alpha,
        classes, fn}], ...}``, ``fn(P) -> bool (n, K)`` on the level's
        posterior. Their classes must be this ensemble's code order, or a set
        bit would name a different class than the map code it is read against."""
        import hashlib

        import cloudpickle
        raw = Path(path).read_bytes()
        spec = cloudpickle.loads(raw)
        want = {"bin": ["no change", "change"], "four": list(self.level),
                "nine": list(self.fine_classes)}
        for e in spec["entries"]:
            if list(e["classes"]) != want[e["level"]]:
                raise SystemExit(f"conformal {e['tag']}: classes {list(e['classes'])} != "
                                 f"the map's {want[e['level']]}")
        if spec.get("model_sha256") not in (None, self.manifest["sha256"]):
            raise SystemExit("conformal spec was calibrated for a different ensemble "
                             f"({spec['model_sha256'][:8]} != {self.manifest['sha256'][:8]})")
        self.cp = spec["entries"]
        self.cp_sha256 = hashlib.sha256(raw).hexdigest()
        self.recipe += f"+cp{self.cp_sha256[:8]}"

    # ------------------------------------------------------------------ check
    def _check_fast_path(self, X):
        """Once, on the first real window: every member's device read must equal
        its pandas frame path (``infer_nature4._fast_ok``), never assumed."""
        import infer_nature4 as I
        a = X[:4096].T.contiguous().cpu().numpy()          # (ncol, n)
        at = {c: j for j, c in enumerate(self.aef_cols)}
        sel = np.arange(a.shape[1])
        for mem in self.members:
            for m in mem["models"]:
                if not I._fast_ok(m, mem["cols"], 4096, a, at, sel):
                    raise SystemExit(f"{mem['name']}: fast path differs from the frame path")
                self._drop_caches(m)
        self._checked = True

    # ---------------------------------------------------------------- forward
    def features(self, q18, q24):
        import torch
        a = self.lut[q18.int() + 128]
        b = self.lut[q24.int() + 128]
        X = torch.empty((self.ncol, a.shape[1]), dtype=torch.float32, device=self.device)
        X[self.idx18] = a
        X[self.idx24] = b
        X[self.idxd] = torch.sub(b, a)
        return X.T

    @staticmethod
    def _drop_caches(m):
        """Trunks keep their last forward's activations (``last_h``, ``last_z18`` ...):
        3 GB per siamese model at 262k rows, pinned until the next forward.
        Written by every forward before they are read, so dropping them is free."""
        import torch
        for mod in m._modules_:
            for sub in mod.modules():
                for k, v in list(vars(sub).items()):
                    if k.startswith("last_") and isinstance(v, (torch.Tensor, list, tuple)):
                        setattr(sub, k, None)

    def _member(self, mem, zs):
        """(seed-mean level posterior (n,4), seed-mean fine posterior or None)."""
        import torch
        n_px = next(iter(zs.values())).shape[0]
        acc4 = torch.zeros((n_px, 4), dtype=torch.float32, device=self.device)
        accf = (torch.zeros((n_px, len(mem["fine"])), dtype=torch.float32,
                            device=self.device) if mem["siam"] else None)
        for m, key in zip(mem["models"], mem["key"]):
            z = zs[key]
            if self.autocast is not None:
                with torch.autocast("cuda", dtype=self.autocast):
                    rep = m.trunk.aef_tower(z)
                    logits = m._fine_logits(rep)
                pf = m._compose_block(torch.softmax(logits.float(), dim=1), rep.float())
                if not bool(torch.isfinite(pf).all()):        # half overflow: this model in fp32
                    self.fp16_fallbacks += 1
                    rep = m.trunk.aef_tower(z)
                    pf = m._compose_block(torch.softmax(m._fine_logits(rep), dim=1), rep)
            else:
                rep = m.trunk.aef_tower(z)
                pf = m._compose_block(torch.softmax(m._fine_logits(rep), dim=1), rep)
            self._drop_caches(m)
            del rep
            p4 = pf @ mem["G"]
            acc4 += p4 / p4.sum(1, keepdim=True).clamp_min(1e-12)
            if accf is not None:
                accf += pf
        n = len(mem["models"])
        return acc4 / n, (accf / n if accf is not None else None)

    def _run(self, q18, q24):
        import torch
        with torch.no_grad():
            x = self.features(q18, q24)
            zs = {}
            for j, (g, mu, sd) in enumerate(self.std_keys):
                zs[j] = torch_nan_to_num((x[:, g] - mu) / sd)
            del x
            q = torch.zeros((q18.shape[1], 4), dtype=torch.float32, device=self.device)
            within = None
            for k, mem in enumerate(self.members):
                p4, pf = self._member(mem, zs)
                q += p4 * self.W[k]
                if pf is not None:
                    within = pf if within is None else within + pf
            del zs
            q = q / q.sum(1, keepdim=True).clamp_min(1e-12)
            within = within / len(self.siam_names)
            # chain rule within each level, then fold Logged into N->N
            tot = (within @ self.grp_onehot).clamp_min(1e-12)          # (n,4) group sums
            p = within / (tot @ self.grp_onehot.T) * (q @ self.grp_onehot.T)
            p9 = p @ self.fold9
            out = (q.argmax(1).to(torch.uint8), p9.argmax(1).to(torch.uint8),
                   p9[:, self.ia] - p9[:, self.inn])
            if self.cp or self.probs:
                out += (q.float(), p9.float())
            return out

    def _run_safe(self, q18, q24):
        """``_run`` over sub-batches (features built per sub-batch, so an OOM
        anywhere in the forward halves ``sub_batch``); pixel-wise, so the
        sub-batch size changes no output."""
        import torch
        while True:
            try:
                n = q18.shape[1]
                outs = [self._run(q18[:, lo:lo + self.sub_batch], q24[:, lo:lo + self.sub_batch])
                        for lo in range(0, n, self.sub_batch)]
                return [torch.cat(t) for t in zip(*outs)]
            except torch.cuda.OutOfMemoryError:
                for mem in self.members:
                    for m in mem["models"]:
                        self._drop_caches(m)
                if self.sub_batch <= self.min_sub_batch:
                    raise
                torch.cuda.empty_cache()
                self.sub_batch = max(self.sub_batch // 2, self.min_sub_batch)
                self.oom_backoffs += 1
                warnings.warn(f"CUDA OOM: sub_batch -> {self.sub_batch}", stacklevel=2)

    def __call__(self, q18, q24):
        import torch
        valid = (q18 != -128).all(0) & (q24 != -128).all(0)
        n = q18.shape[1]
        c4 = torch.zeros(n, dtype=torch.uint8, device=self.device)
        c9 = torch.zeros(n, dtype=torch.uint8, device=self.device)
        d = torch.zeros(n, dtype=torch.float32, device=self.device)
        if not self._checked and bool(valid.any()):
            i = valid.nonzero().squeeze(1)[:4096]
            self._check_fast_path(self.features(q18[:, i], q24[:, i]))
        extra = ()
        if self.cp or self.probs:
            extra = (torch.zeros((n, 4), dtype=torch.float32, device=self.device),
                     torch.zeros((n, len(self.fine_classes)), dtype=torch.float32,
                                 device=self.device))
        if bool(valid.all()):
            c4, c9, d, *ex = self._run_safe(q18, q24)
            extra = tuple(ex)
        else:
            idx = valid.nonzero().squeeze(1)
            if idx.numel():
                a, b, m, *ex = self._run_safe(q18[:, idx], q24[:, idx])
                c4[idx], c9[idx], d[idx] = a, b, m
                for dst, src in zip(extra, ex):
                    dst[idx] = src
        change = self._is_change_t[c4.long()].to(torch.uint8)
        return (c4, c9, change, valid, d, *extra)

    def make_writer(self, out_dir, stem, geobox, prob_compress=None, tags=None,
                    cog=True, skip_empty=False, edge_margin=False):
        return Nature4Writer(out_dir, stem, geobox, self, tags=tags, cog=cog,
                             skip_empty=skip_empty, edge_margin=edge_margin,
                             prob_compress=prob_compress)


def _make_writer_cls():
    import rasterio  # noqa: I001  (as above)
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    from infer_nature4 import COLORS
    from infer_twotower import NODATA

    from .writer import ClassMapWriter

    class _Nature4Writer(ClassMapWriter):
        """``ClassMapWriter`` + the nature4 palette + the sharpened pair."""

        def __init__(self, out_dir, stem, geobox, ens, tags=None, cog=True, skip_empty=False,
                     edge_margin=False, prob_compress=None):
            super().__init__(out_dir, stem, geobox, ens.merged_classes, ens.fine_classes,
                             tags=tags, cog=cog, skip_empty=skip_empty)
            self.layers["merged2"] = (list(ens.merged_classes), COLORS)
            self.set_palette("merged2")          # before any pixel is written
            self.alpha = ens.sharpen
            self.ia, self.inn = ens.ia, ens.inn
            self.other = ens.level.index("other")
            self.stable = ens.level.index("stable")
            self.codes = (self.ia, self.inn, self.other, self.stable)
            self.margin = None
            self.edge_margin = bool(edge_margin) and bool(self.alpha)
            if self.alpha:
                # creation options are not in an open dataset's profile:
                # restate them (under --no-cog the scratch IS the final file)
                prof = {**self.ds["merged2"].profile, "compress": "deflate", "predictor": 1,
                        "tiled": True, "blockxsize": 256, "blockysize": 256,
                        "BIGTIFF": "IF_SAFER"}
                for k in ("merged2", "coarse3"):
                    key = f"{k}_sharp"
                    self.layers[key] = self.layers[k]
                    self.paths[key] = self.paths[k].with_name(f"{self.paths[k].stem}_sharp.tif")
                    self.scratch[key] = (self.paths[key].with_name(
                        f"{self.paths[key].stem}.{self._uid}.scratch.tif") if self.cog
                        else self.paths[key])
                    self.ds[key] = rasterio.open(self.scratch[key], "w", **prof)
                    self.set_palette(key)
                    self.counts[key] = np.zeros(len(self.layers[key][0]), np.int64)
                mp = {**prof, "dtype": "float32", "nodata": None, "predictor": 3,
                      "compress": "zstd", "zstd_level": 1, "BIGTIFF": "IF_SAFER"}
                self.margin_path = self.paths["merged2"].with_name(
                    f"{self.paths['merged2'].stem}.{self._uid}.margin.tif")
                self._tmps.append(self.margin_path)
                self.margin = rasterio.open(self.margin_path, "w", **mp)
                if self.edge_margin:
                    m = self.paths["merged2"]
                    self.paths["margin_edge"] = m.with_name(
                        m.name.replace("_merged2.tif", "_margin_edge.tif"))
            self.cp = list(getattr(ens, "cp", None) or [])
            self.cpds, self.cp_stats, self._cp_pool = {}, {}, None
            for e in self.cp:
                self._add_cp_layers(e)
            self.probds = {}
            if prob_compress:
                self._add_prob_layers(prob_compress.upper())

        # ----------------------------------------------------- probabilities
        def _add_prob_layers(self, codec):
            """``*_coarse3_prob.tif`` (9 bands) and ``*_merged2_prob.tif`` (4):
            uint8 percent, 255 nodata, band = class code + 1. Both are stored:
            the four-class posterior is NOT a group sum of the nine here
            (``Nature -> Logged`` is loss at four and stable at nine), so the
            deployed writer's derived VRT would be wrong."""
            if codec != "ZSTD":
                raise SystemExit("--model nature4 writes --probs zstd only")
            self._prob_codec = codec
            base = self.paths["merged2"]
            for lay in ("coarse3", "merged2"):
                key, names = f"{lay}_prob", self.layers[lay][0]
                self.paths[key] = base.with_name(base.name.replace("_merged2.tif", f"_{key}.tif"))
                self.scratch[key] = (self.paths[key].with_name(
                    f"{self.paths[key].stem}.{self._uid}.scratch.tif") if self.cog
                    else self.paths[key])
                prof = {**self.ds["merged2"].profile, "count": len(names), "nodata": NODATA,
                        "compress": "ZSTD", "zstd_level": 3, "predictor": 2, "tiled": True,
                        "blockxsize": 512, "blockysize": 512, "interleave": "band",
                        "BIGTIFF": "IF_SAFER", "NUM_THREADS": "ALL_CPUS",
                        # 4 byte bands default to RGB+alpha: the fourth class
                        # would then be warped as a transparency mask
                        "photometric": "MINISBLACK", "alpha": "NO"}
                ds = rasterio.open(self.scratch[key], "w", **prof)
                for i, c in enumerate(names, 1):
                    ds.set_band_description(i, c)
                ds.scales = [0.01] * len(names)
                ds.update_tags(units="percent", nodata="255",
                               **{f"band{i}": c for i, c in enumerate(names, 1)})
                self.probds[key] = ds

        def _write_probs(self, win, valid, q, p9):
            for key, P in (("coarse3_prob", p9), ("merged2_prob", q)):
                pct = np.full((P.shape[1], valid.size), NODATA, np.uint8)
                pct[:, valid] = np.rint(np.clip(P[valid], 0, 1) * 100).astype(np.uint8).T
                self.probds[key].write(pct.reshape(-1, win.height, win.width), window=win)

        def _close_probs(self, overviews):
            for key, ds in self.probds.items():
                ds.update_tags(**self.tags)
                ds.close()
                if self.skip_empty and self.empty:
                    continue
                if overviews:
                    self._overviews(self.scratch[key], Resampling.average)
                if self.cog:
                    self._to_cog(self.scratch[key], self.paths[key], self._cog_opts("prob"))

        # --------------------------------------------------------- conformal
        def _add_cp_layers(self, e):
            """``<stem>_<tag>_size.tif``: set size as a paletted class layer
            (0 = empty set, K = every class); ``<stem>_<tag>_mask.tif``: uint16,
            bit j set when class code j is in the set, 65535 nodata."""
            K = len(e["classes"])
            key = f"{e['tag']}_size"
            self.layers[key] = ([str(i) for i in range(K + 1)], cp_size_colors(K))
            base = self.paths["merged2"]
            self.paths[key] = base.with_name(base.name.replace("_merged2.tif", f"_{key}.tif"))
            self.scratch[key] = (self.paths[key].with_name(
                f"{self.paths[key].stem}.{self._uid}.scratch.tif") if self.cog else self.paths[key])
            prof = {**self.ds["merged2"].profile, "compress": "deflate", "predictor": 1,
                    "tiled": True, "blockxsize": 256, "blockysize": 256, "BIGTIFF": "IF_SAFER"}
            self.ds[key] = rasterio.open(self.scratch[key], "w", **prof)
            self.set_palette(key)
            self.counts[key] = np.zeros(K + 1, np.int64)
            mk = f"{e['tag']}_mask"
            self.paths[mk] = base.with_name(base.name.replace("_merged2.tif", f"_{mk}.tif"))
            self.scratch[mk] = (self.paths[mk].with_name(
                f"{self.paths[mk].stem}.{self._uid}.scratch.tif") if self.cog else self.paths[mk])
            mprof = {**prof, "dtype": "uint16", "nodata": CP_MASK_NODATA, "predictor": 2}
            self.cpds[mk] = rasterio.open(self.scratch[mk], "w", **mprof)
            for i, c in enumerate(e["classes"]):
                self.cpds[mk].update_tags(**{f"bit{i}": c})
            self.cp_stats[e["tag"]] = dict(level=e["level"], method=e["method"],
                                           alpha=e["alpha"], n=0, label_in_set=0,
                                           sharp_in_set=0, sharp_moved=0, sharp_moved_in_set=0)

        @staticmethod
        def _level_proba(level, q, p9):
            if level == "bin":
                pc = q[:, 0] + q[:, 1]                       # LEVEL = loss, gain, ...
                P = np.stack([1.0 - pc, pc], 1)
            else:
                P = q if level == "four" else p9
            P = np.clip(np.asarray(P, "float64"), 0.0, 1.0)
            return P / np.clip(P.sum(1, keepdims=True), 1e-12, None)

        def _write_cp(self, win, valid, merged, fine, change, q, p9):
            """Sets for every entry on the valid pixels. The level posterior is
            built once per level, and entries run on a small thread pool: numpy
            and the numba kernels release the GIL, and one writer thread at
            ~0.7 Mpx/s for nine entries would otherwise outrun the GPU."""
            h, w = win.height, win.width
            nv = int(valid.sum())
            levels = {e["level"] for e in self.cp}
            P = {lv: self._level_proba(lv, q[valid], p9[valid]) for lv in levels} if nv else {}
            labs = {"bin": change[valid], "four": merged[valid], "nine": fine[valid]}

            def one(e):
                K = len(e["classes"])
                mask = np.full(valid.shape, CP_MASK_NODATA, np.uint16)
                size = np.full(valid.shape, NODATA, np.uint8)
                inset = 0
                if nv:
                    S = np.asarray(e["fn"](P[e["level"]]), bool)
                    bits = S.view(np.uint8) @ (1 << np.arange(K, dtype=np.uint16))
                    bits = bits.astype(np.uint16)
                    mask[valid] = bits
                    size[valid] = S.sum(1, dtype=np.uint8)
                    inset = int(((bits >> labs[e["level"]].astype(np.uint16)) & 1).sum())
                return e, mask, size, inset

            if self._cp_pool is None:
                from concurrent.futures import ThreadPoolExecutor
                self._cp_pool = ThreadPoolExecutor(min(len(self.cp), CP_THREADS),
                                                   thread_name_prefix="ie-cp")
            for e, mask, size, inset in self._cp_pool.map(one, self.cp):
                K = len(e["classes"])
                st = self.cp_stats[e["tag"]]
                st["n"] += nv
                st["label_in_set"] += inset
                self.counts[f"{e['tag']}_size"] += np.bincount(size[valid], minlength=K + 1)
                self.ds[f"{e['tag']}_size"].write(size.reshape(h, w), 1, window=win)
                self.cpds[f"{e['tag']}_mask"].write(mask.reshape(h, w), 1, window=win)

        def write(self, window, merged, fine, change, valid, margin=None, q=None, p9=None):
            super().write(window, merged, fine, change, valid)
            win = Window(window.col0, window.row0, window.width, window.height)
            if self.cp:
                if q is None:
                    raise ValueError("conformal layers need the posteriors (ens.cp unset?)")
                self._write_cp(win, valid, merged, fine, change, q, p9)
            if self.probds:
                if q is None:
                    raise ValueError("probability layers need the posteriors (ens.probs unset?)")
                self._write_probs(win, valid, q, p9)
            if self.margin is not None:
                d = np.where(valid, margin, 0.0).astype("float32")
                self.margin.write(d.reshape(window.height, window.width), 1, window=win)

        def _sharpen(self, rows: int = 1024):
            H, W = self.geobox.shape.y, self.geobox.shape.x
            self.margin.close()
            for k in ("merged2", "coarse3"):
                self.ds[k].close()
            self.cpread = {}
            for mk, ds in self.cpds.items():
                ds.close()
                self.cpread[mk] = rasterio.open(self.scratch[mk])
            with rasterio.open(self.margin_path) as dm, \
                    rasterio.open(self.scratch["merged2"]) as d4, \
                    rasterio.open(self.scratch["coarse3"]) as d9:
                for r0 in range(0, H, rows):
                    r1 = min(r0 + rows, H)
                    h0, h1 = max(r0 - SHARP_HALO, 0), min(r1 + SHARP_HALO, H)
                    win = Window(0, h0, W, h1 - h0)
                    s = sharpened_margin(dm.read(1, window=win), self.alpha)
                    core = slice(r0 - h0, r0 - h0 + (r1 - r0))
                    s = s[core]
                    cw = Window(0, r0, W, r1 - r0)
                    c9 = d9.read(1, window=cw)
                    c4 = d4.read(1, window=cw)
                    valid = c9 != NODATA
                    o4, o9 = sharpen_codes(s, c9, c4, self.codes, NODATA)
                    self._cp_sharp_stats(cw, valid, c4, c9, o4, o9)
                    for key, arr in (("merged2_sharp", o4), ("coarse3_sharp", o9)):
                        self.counts[key] += np.bincount(arr[valid], minlength=len(self.counts[key]))
                        self.ds[key].write(arr, 1, window=cw)
                if self.edge_margin:
                    self._write_edge(dm, H, W)
            # reopen the closed class layers so the base close() can tag them
            for k in ("merged2_sharp", "coarse3_sharp"):
                self.ds[k].close()
            for k in ("merged2", "coarse3", "merged2_sharp", "coarse3_sharp"):
                self.ds[k] = rasterio.open(self.scratch[k], "r+")
            self.margin_path.unlink(missing_ok=True)

        def _cp_sharp_stats(self, cw, valid, c4, c9, o4, o9):
            """How often the sharpened label leaves the conformal set: the
            sharpen decode swaps A->A <-> N->N by a neighbourhood vote, the set
            is the pixel's own calibrated uncertainty, and the two can disagree."""
            for e in self.cp:
                if e["level"] == "bin":
                    continue                              # sharpen never moves change
                st = self.cp_stats[e["tag"]]
                src = self.cpread[f"{e['tag']}_mask"]
                bits = src.read(1, window=cw)[valid]
                old, new = ((c4, o4) if e["level"] == "four" else (c9, o9))
                old, new = old[valid].astype(np.uint16), new[valid].astype(np.uint16)
                inset = (bits >> new) & 1
                moved = old != new
                st["sharp_in_set"] += int(inset.sum())
                st["sharp_moved"] += int(moved.sum())
                st["sharp_moved_in_set"] += int(inset[moved].sum())

        def _close_cp_masks(self, overviews):
            for mk, ds in self.cpds.items():
                if not ds.closed:
                    ds.close()                          # _sharpen closed it already
                if self.skip_empty and self.empty:
                    continue
                tag = mk[: -len("_mask")]
                with rasterio.open(self.scratch[mk], "r+") as d:
                    d.update_tags(**self.tags,
                                  **{f"cp_{k}": str(v) for k, v in self.cp_stats[tag].items()})
                if self.skip_empty and self.empty:
                    continue
                if overviews:
                    self._overviews(self.scratch[mk], Resampling.nearest)
                if self.cog:
                    self._to_cog(self.scratch[mk], self.paths[mk],
                                 {**self._cog_opts("class"), "PREDICTOR": "2"})

        def summary(self):
            out = super().summary()
            if self.cp:
                out["conformal"] = {k: dict(v) for k, v in self.cp_stats.items()}
            return out

        def _write_edge(self, dm, H, W):
            """``d`` on the outer EDGE_BAND px, NaN elsewhere (sparse file)."""
            e = EDGE_BAND
            prof = {**dm.profile, "dtype": "float32", "nodata": float("nan"),
                    "compress": "zstd", "zstd_level": 9, "predictor": 3,
                    "tiled": True, "blockxsize": 256, "blockysize": 256,
                    "SPARSE_OK": True, "BIGTIFF": "IF_SAFER"}
            bands = [Window(0, 0, W, min(e, H)), Window(0, max(H - e, 0), W, min(e, H)),
                     Window(0, 0, min(e, W), H), Window(max(W - e, 0), 0, min(e, W), H)]
            with rasterio.open(self.paths["margin_edge"], "w", **prof) as de:
                for w in bands:
                    de.write(dm.read(1, window=w), 1, window=w)
                de.update_tags(sharpen_alpha=repr(float(self.alpha)), edge_band=str(e),
                               codes_ia_inn_other_stable=",".join(map(str, self.codes)),
                               **self.tags)

        def close(self, overviews: bool = True):
            if self.margin is not None:
                if self.skip_empty and int(self.counts["merged2"].sum()) == 0:
                    self.margin.close()             # nothing valid: base close publishes nothing
                    self.margin_path.unlink(missing_ok=True)
                else:
                    self._sharpen()
            self.empty = int(self.counts["merged2"].sum()) == 0
            if self._cp_pool is not None:
                self._cp_pool.shutdown()
            self._close_cp_masks(overviews)
            self._close_probs(overviews)
            super().close(overviews)

        def abort(self):
            if self.margin is not None and not self.margin.closed:
                self.margin.close()
            for ds in [*getattr(self, "cpds", {}).values(), *getattr(self, "probds", {}).values()]:
                if not ds.closed:
                    ds.close()
            super().abort()

    return _Nature4Writer


CP_MASK_NODATA = 65535
CP_THREADS = 4               # writer-side set construction (the GPU forward is ~1.7 Mpx/s fp16)


def cp_size_colors(K):
    """Set-size palette: empty red, singleton green, then yellow -> purple,
    every class (no information) grey."""
    ramp = [(253, 231, 37), (122, 209, 81), (34, 168, 132), (42, 120, 142),
            (65, 68, 135), (68, 1, 84)]
    col = {"0": (215, 48, 39), "1": (26, 152, 80), str(K): (150, 150, 150)}
    for i in range(2, K):
        col[str(i)] = ramp[min(round((i - 2) * (len(ramp) - 1) / max(K - 3, 1)), len(ramp) - 1)]
    return col


def Nature4Writer(*a, **kw):
    global _W
    try:
        cls = _W
    except NameError:
        cls = _W = _make_writer_cls()
    return cls(*a, **kw)


#: 12 GB vGPU: the siamese encoder holds 2n x 1024 fp32 per layer, so 262k OOMs;
#: 16k-131k all run at ~0.62 Mpx/s (compute-bound), 32k peaks at 5.9 GB.
NATURE4_SUB_BATCH = 32_768


def load_nature4(ens_dir, sub_batch, tf32=False, sharpen=1.0, fp16=False):
    ens = Nature4Ensemble(ens_dir, sub_batch=min(sub_batch, NATURE4_SUB_BATCH), sharpen=sharpen)
    if fp16:
        # Approximate (opt-in, --fp16): autocast GEMMs in half, softmax and every
        # composition step in fp32. Oslo: 91 of 2.95 M four-class px differ from
        # fp32, change IoU 0.9997 (seed floor ~0.84); 0.66 -> 1.69 Mpx/s on the
        # DC-12Q. bf16 is as fast with 7x the flips.
        import torch
        ens.autocast = torch.float16
        ens.fp16 = True                   # read by the tile record's top-level "fp16"
        ens.recipe += "+fp16"
    if tf32:
        import torch
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return ens
