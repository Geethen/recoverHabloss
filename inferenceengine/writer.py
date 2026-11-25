"""Windowed class-map writer: the same three rasters as ``infer_s2.py``.

``*_merged2.tif`` (whether), ``*_coarse3.tif`` (what kind) and ``*_change.tif``,
as paletted uint8 + overviews + ``.qml``, using the deployed writer's palettes and
QML builder so the files are interchangeable with ``write_class_raster``'s. The
difference is that pixels arrive window by window and are written in place,
so the AOI never has to fit in memory.

Optional probability layers (``prob_compress`` set):

* ``*_coarse3_prob.tif`` -- one band per 9-class transition, uint8 **percent**
  (0-100, 255 = nodata, band description = class label, scale 0.01), tiled 512,
  band-interleaved, predictor 2, overviews by AVERAGE. Codec chosen by a
  measured comparison (``inferenceengine/README.md``): zstd is 18.3 bits/px on oslo_x6 with 4.5 ms
  window reads; LERC_ZSTD and lossless JPEG-XL are smaller and slower to read.
* ``*_merged2_prob.vrt`` -- the 4-class posterior, derived: each band is the
  ``sum`` pixel function over its 9-class bands. Exact because the model's
  4-class posterior IS that group sum (1e-7, identical arg-max), so it costs
  no disk. Rounding error is at most 0.5% per summed band.

Class codes follow the *sorted* class list (the model's ``merged_classes_`` /
``fine_classes_``), exactly as the deployed writer does. Read the code->label
mapping from the ``.qml``, never from palette order.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS as RioCRS
from rasterio.enums import Resampling

from .model import REPO  # noqa: F401  (puts src/ on sys.path)

import infer_s2 as _I                                   # noqa: E402
from infer_cities import CLASS_COLORS                   # noqa: E402
from infer_twotower import MERGED_COLORS, NODATA, _write_qml  # noqa: E402


class ClassMapWriter:
    def __init__(self, out_dir: Path, stem: str, geobox, merged_classes, fine_classes,
                 prob_compress: str | None = None, group=None, tags: dict | None = None):
        out_dir.mkdir(parents=True, exist_ok=True)
        self.geobox = geobox
        # Provenance written into every raster, so a file separated from its
        # run record still says what made it (GDAL metadata, ``gdalinfo``).
        self.tags = {k: str(v) for k, v in (tags or {}).items()}
        self.closed = False
        H, W = geobox.shape.y, geobox.shape.x
        self.layers = {
            "merged2": (list(merged_classes), MERGED_COLORS),
            "coarse3": (list(fine_classes), CLASS_COLORS),
            "change": (["stable", "change"], _I.CHANGE_COLORS),
        }
        self.paths = {k: out_dir / f"{stem}_{k}.tif" for k in self.layers}
        prof = dict(driver="GTiff", height=H, width=W, count=1, dtype="uint8",
                    crs=RioCRS.from_epsg(geobox.crs.epsg), transform=geobox.transform,
                    nodata=NODATA, compress="deflate", predictor=1, tiled=True,
                    blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER")
        self.ds = {k: rasterio.open(p, "w", **prof) for k, p in self.paths.items()}
        self.counts = {k: np.zeros(len(v[0]), np.int64) for k, v in self.layers.items()}
        self.prob = None
        if prob_compress:
            if group is None:
                raise ValueError("prob_compress needs the fine->merged group matrix")
            self.group = np.asarray(group)
            self.paths["coarse3_prob"] = out_dir / f"{stem}_coarse3_prob.tif"
            self.paths["merged2_prob"] = out_dir / f"{stem}_merged2_prob.vrt"
            c = prob_compress.upper()
            codec = {"ZSTD": dict(compress="ZSTD", zstd_level=9, predictor=2),
                     "DEFLATE": dict(compress="DEFLATE", zlevel=6, predictor=2),
                     "LERC_ZSTD": dict(compress="LERC_ZSTD", max_z_error=0),
                     "JXL": dict(compress="JXL", jxl_lossless="YES", jxl_effort=3)}[c]
            pp = {**prof, **codec, "count": len(fine_classes), "nodata": 255,
                  "blockxsize": 512, "blockysize": 512, "interleave": "band",
                  "NUM_THREADS": "ALL_CPUS"}
            self.prob = rasterio.open(self.paths["coarse3_prob"], "w", **pp)
            for i, cname in enumerate(fine_classes, 1):
                self.prob.set_band_description(i, cname)
            self.prob.scales = [0.01] * len(fine_classes)
            self.prob.update_tags(units="percent", nodata="255",
                                  merged2="derived in *_merged2_prob.vrt as group sums")

    def write(self, window, merged, fine, change, valid, probs=None):
        """``(h*w,)`` uint8 arrays for one window (host numpy); ``probs`` is
        ``(n_fine, h*w)`` uint8 percent when probability layers are on."""
        from rasterio.windows import Window
        win = Window(window.col0, window.row0, window.width, window.height)
        if (probs is None) != (self.prob is None):
            raise ValueError("probability layer requested on one side only "
                             "(ensemble.probs and the writer's prob_compress must agree)")
        if probs is not None:
            self.prob.write(probs.reshape(-1, window.height, window.width), window=win)
        for k, arr in (("merged2", merged), ("coarse3", fine), ("change", change)):
            self.counts[k] += np.bincount(arr[valid], minlength=len(self.counts[k]))
            codes = np.where(valid, arr, NODATA).astype("uint8")
            self.ds[k].write(codes.reshape(window.height, window.width), 1, window=win)

    def files(self) -> list[Path]:
        """Every file this writer produces (rasters, .qml, the derived VRT)."""
        out = list(self.paths.values())
        out += [self.paths[k].with_suffix(".qml") for k in self.layers]
        return out

    def abort(self):
        """Close every handle without finalising and delete what was written.
        Safe to call twice and after a failed ``close``."""
        for ds in [*self.ds.values(), self.prob]:
            try:
                if ds is not None and not ds.closed:
                    ds.close()
            except Exception:                           # noqa: BLE001
                pass
        for f in self.files():
            for g in (f, Path(f"{f}.ovr"), Path(f"{f}.aux.xml")):
                g.unlink(missing_ok=True)
        self.closed = True

    def close(self, overviews: bool = True):
        if self.tags and self.prob is not None:
            self.prob.update_tags(**self.tags)
        for k, ds in self.ds.items():
            classes, colors = self.layers[k]
            code_of = {c: i for i, c in enumerate(classes)}
            cmap = {i: (*colors.get(c, (120, 120, 120)), 255) for c, i in code_of.items()}
            cmap[NODATA] = (0, 0, 0, 0)
            ds.write_colormap(1, cmap)
            # tags AFTER the colormap: tagging first flushes the directory and
            # GDAL then cannot set PhotometricInterpretation=palette (harmless,
            # but one "ERROR 1" per layer per tile)
            if self.tags:
                ds.update_tags(**self.tags)
            ds.close()
            if overviews:
                with rasterio.Env(GDAL_NUM_THREADS="ALL_CPUS"), \
                        rasterio.open(self.paths[k], "r+") as d:
                    d.build_overviews([2, 4, 8, 16], Resampling.nearest)
                    d.update_tags(ns="rio_overview", resampling="nearest")
            _write_qml(self.paths[k].with_suffix(".qml"), code_of, colors)
        if self.prob is not None:
            self.prob.close()
            if overviews:
                with rasterio.Env(GDAL_NUM_THREADS="ALL_CPUS"), \
                        rasterio.open(self.paths["coarse3_prob"], "r+") as d:
                    d.build_overviews([2, 4, 8, 16], Resampling.average)
                    d.update_tags(ns="rio_overview", resampling="average")
            self._write_merged_vrt()
        self.closed = True

    def _write_merged_vrt(self):
        """4-band VRT: band j = sum of the 9-class bands grouped into merged class j."""
        from xml.sax.saxutils import escape
        src = self.paths["coarse3_prob"]
        H, W = self.geobox.shape.y, self.geobox.shape.x
        gt = self.geobox.transform
        merged = self.layers["merged2"][0]
        bands = []
        for j, mname in enumerate(merged):
            members = [i for i in range(self.group.shape[0]) if self.group[i, j]]
            srcs = "".join(
                f'<ComplexSource><SourceFilename relativeToVRT="1">{escape(src.name)}'
                f'</SourceFilename><SourceBand>{i + 1}</SourceBand><NODATA>255</NODATA>'
                f'</ComplexSource>' for i in members)
            bands.append(
                f'<VRTRasterBand dataType="Byte" band="{j + 1}" subClass="VRTDerivedRasterBand">'
                f'<Description>{escape(mname)}</Description><NoDataValue>255</NoDataValue>'
                f'<Scale>0.01</Scale><PixelFunctionType>sum</PixelFunctionType>'
                f'<PixelFunctionArguments propagateNoData="true"/>'
                f'<SourceTransferType>Int16</SourceTransferType>{srcs}</VRTRasterBand>')
        xml = (f'<VRTDataset rasterXSize="{W}" rasterYSize="{H}">'
               f'<SRS>{escape(RioCRS.from_epsg(self.geobox.crs.epsg).to_wkt())}</SRS>'
               f'<GeoTransform>{gt.c}, {gt.a}, {gt.b}, {gt.f}, {gt.d}, {gt.e}</GeoTransform>'
               + "".join(bands) + "</VRTDataset>")
        self.paths["merged2_prob"].write_text(xml)

    def summary(self) -> dict:
        out = {}
        for k, (classes, _) in self.layers.items():
            out[k] = {c: int(self.counts[k][i]) for i, c in enumerate(classes)}
        return out
