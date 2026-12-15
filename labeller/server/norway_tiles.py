"""XYZ tile server for the country-scale classification mosaics (labeller overlay).

The labeller's map picker reads a whole GeoTIFF into the browser, which is right for a 5 km patch and
impossible for the Norway mosaic (122k x 154k px). This serves the mosaic's COG overviews as Web Mercator
PNG tiles instead, coloured from the `.qml` sidecar (codes follow the sidecar, never a hard-coded order),
nodata (255) transparent. The labeller's dev server proxies `/norway/*` here (vite.config.mjs).

    GET /norway/layers.json                 the layers found: id, file, legend [{code,color,label}], bounds
    GET /norway/<layer>/<z>/<x>/<y>.png     one 256 px tile, nearest-neighbour
    GET /norway/<layer>/value?lon=&lat=     the class code + label at a point (the full-resolution pixel)

Layer ids are whitelisted from the directory listing; nothing from the request is joined onto a path.

    python labeller/server/norway_tiles.py [--dir MOSAIC_DIR] [--port 5181]
"""
from __future__ import annotations

import argparse
import io
import json
import math
import re
import threading
import xml.etree.ElementTree as ET
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform as warp_transform
from rasterio.windows import from_bounds

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DIR = REPO / "data/inference/engine_southnorway_XPc2_cp/mosaic"
# Which mosaic products are offered, in picker order; the prefix is read from *_mosaic.json. Never a sharpened map
# (the user, 2026-12-15): in a sharpened mosaic `<name>_9class.tif` IS the sharpened one, so the plain
# `<name>_9class_unsharpened.tif` is served under the product's id whenever it exists.
LAYERS = ["9class", "4class", "change_gate"]
WEB_R = 6378137.0
TILE = 256


def parse_qml(path: Path) -> list[dict]:
    root = ET.parse(path).getroot()
    out = []
    for e in root.iter("paletteEntry"):
        out.append({"code": int(e.get("value")), "color": e.get("color"), "label": e.get("label"),
                    "alpha": int(e.get("alpha", 255))})
    return out


def discover(mosaic_dir: Path) -> dict[str, dict]:
    metas = sorted(mosaic_dir.glob("*_mosaic.json"))
    if not metas:
        raise SystemExit(f"no *_mosaic.json in {mosaic_dir}")
    name = json.loads(metas[0].read_text())["name"]
    found = {}
    for lid in LAYERS:
        stem = f"{name}_{lid}_unsharpened" if (mosaic_dir / f"{name}_{lid}_unsharpened.tif").exists() else f"{name}_{lid}"
        tif, qml = mosaic_dir / f"{stem}.tif", mosaic_dir / f"{stem}.qml"
        if not (tif.exists() and qml.exists()):
            continue
        legend = parse_qml(qml)
        lut = np.zeros((256, 4), np.uint8)                  # every code not in the legend (nodata 255) transparent
        for e in legend:
            c = e["color"].lstrip("#")
            lut[e["code"]] = [int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16), e["alpha"]]
        with rasterio.open(tif) as ds:
            b = ds.bounds
            lons, lats = warp_transform(ds.crs, "EPSG:4326", [b.left, b.right, b.left, b.right],
                                        [b.bottom, b.bottom, b.top, b.top])
        found[lid] = {"id": lid, "name": name, "file": tif.name, "tif": tif, "legend": legend, "lut": lut,
                      "bounds": [min(lons), min(lats), max(lons), max(lats)]}
    return found


_local = threading.local()


def _vrt(layer: dict) -> WarpedVRT:
    """One open dataset + Web Mercator warped view per thread and layer (GDAL handles are not thread-safe)."""
    cache = getattr(_local, "vrts", None)
    if cache is None:
        cache = _local.vrts = {}
    if layer["id"] not in cache:
        ds = rasterio.open(layer["tif"])
        cache[layer["id"]] = (ds, WarpedVRT(ds, crs="EPSG:3857", resampling=Resampling.nearest, nodata=255))
    return cache[layer["id"]]


def tile_bounds(z: int, x: int, y: int):
    n = 2 ** z
    size = 2 * math.pi * WEB_R / n
    left = -math.pi * WEB_R + x * size
    top = math.pi * WEB_R - y * size
    return left, top - size, left + size, top


_EMPTY = None


def empty_png() -> bytes:
    global _EMPTY
    if _EMPTY is None:
        buf = io.BytesIO()
        Image.new("RGBA", (TILE, TILE), (0, 0, 0, 0)).save(buf, "PNG")
        _EMPTY = buf.getvalue()
    return _EMPTY


def render(layer: dict, z: int, x: int, y: int) -> bytes:
    ds, vrt = _vrt(layer)
    l, b, r, t = tile_bounds(z, x, y)
    vb = vrt.bounds
    if r <= vb.left or l >= vb.right or t <= vb.bottom or b >= vb.top:
        return empty_png()
    # WarpedVRT refuses boundless reads: read the part of the tile inside the raster into its own slot
    cl, cb, cr, ct = max(l, vb.left), max(b, vb.bottom), min(r, vb.right), min(t, vb.top)
    px = (r - l) / TILE
    c0, c1 = int(round((cl - l) / px)), int(round((cr - l) / px))
    r0, r1 = int(round((t - ct) / px)), int(round((t - cb) / px))
    arr = np.full((TILE, TILE), 255, np.uint8)
    if c1 <= c0 or r1 <= r0:
        return empty_png()
    win = from_bounds(l + c0 * px, t - r1 * px, l + c1 * px, t - r0 * px, vrt.transform)
    arr[r0:r1, c0:c1] = vrt.read(1, window=win, out_shape=(r1 - r0, c1 - c0), resampling=Resampling.nearest)
    if (arr == 255).all():
        return empty_png()
    rgba = layer["lut"][arr]
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG", optimize=False, compress_level=1)
    return buf.getvalue()


def value_at(layer: dict, lon: float, lat: float) -> dict:
    ds, _ = _vrt(layer)
    xs, ys = warp_transform("EPSG:4326", ds.crs, [lon], [lat])
    row, col = ds.index(xs[0], ys[0])
    if not (0 <= row < ds.height and 0 <= col < ds.width):
        return {"code": None, "label": None}
    v = int(ds.read(1, window=((row, row + 1), (col, col + 1)))[0, 0])
    lab = next((e["label"] for e in layer["legend"] if e["code"] == v), None)
    return {"code": None if lab is None else v, "label": lab}


TILE_RE = re.compile(r"^/norway/([A-Za-z0-9_]+)/(\d+)/(\d+)/(\d+)\.png$")
VALUE_RE = re.compile(r"^/norway/([A-Za-z0-9_]+)/value$")


def make_handler(layers: dict):
    public = [{k: v for k, v in L.items() if k not in ("tif", "lut")} for L in layers.values()]

    @lru_cache(maxsize=4096)
    def cached(lid, z, x, y):
        return render(layers[lid], z, x, y)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype: str, cache="public, max-age=3600"):
            self.send_response(code)
            self.send_header("content-type", ctype)
            self.send_header("content-length", str(len(body)))
            self.send_header("cache-control", cache)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            try:
                if u.path == "/norway/layers.json":
                    return self._send(200, json.dumps(public).encode(), "application/json", "no-store")
                m = TILE_RE.match(u.path)
                if m and m.group(1) in layers:
                    z, x, y = int(m.group(2)), int(m.group(3)), int(m.group(4))
                    if z > 22 or not (0 <= x < 2 ** z and 0 <= y < 2 ** z):
                        return self._send(400, b"bad tile", "text/plain")
                    return self._send(200, cached(m.group(1), z, x, y), "image/png")
                m = VALUE_RE.match(u.path)
                if m and m.group(1) in layers:
                    q = parse_qs(u.query)
                    lon, lat = float(q["lon"][0]), float(q["lat"][0])
                    return self._send(200, json.dumps(value_at(layers[m.group(1)], lon, lat)).encode(),
                                      "application/json", "no-store")
                return self._send(404, b"not found", "text/plain")
            except Exception as e:                     # a bad tile must not take the server down
                return self._send(500, str(e).encode(), "text/plain", "no-store")

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5181)
    a = ap.parse_args()
    layers = discover(a.dir)
    print(f"norway tiles: {len(layers)} layers from {a.dir}: {', '.join(layers)}", flush=True)
    ThreadingHTTPServer((a.host, a.port), make_handler(layers)).serve_forever()


if __name__ == "__main__":
    main()
