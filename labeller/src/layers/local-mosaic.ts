// A country-scale classification mosaic (an inference engine output folder such as
// data/inference/engine_za_XPc2rNo_c2) read straight from a folder the user picked: the browser twin of
// server/norway_tiles.py, for the published site, which has no tile server.
//
// The mosaics are COGs (512 px tiles, overviews, ZSTD) far too big to read whole (South Africa is 162k x 143k
// cells), so each map tile reads only the COG tiles under it, at the overview that matches the zoom
// (geotiff.js over Blob.slice: a picked File is a handle, nothing is loaded up front). Like the server, every
// output pixel is projected exactly (Web Mercator -> lon/lat -> the raster's UTM) and sampled nearest-neighbour,
// coloured from the .qml (codes follow the sidecar, never a hard-coded order), nodata transparent.
//
// Tiles reach MapLibre through a custom protocol, `lmosaic://<layer>/<z>/<x>/<y>`, so the existing
// country-map box in imagery.ts draws them exactly as it draws the server's PNGs.
import type { GeoTIFF, GeoTIFFImage } from "geotiff";
import { addDecoder, fromBlob } from "geotiff";
import proj4 from "proj4";
import { ZSTDDecoder } from "zstddec";
import { crs, gridBounds, RES } from "../patchmap/geo.js";

// geotiff.js 2.1 has no ZSTD (compression 50000), which is how the engine writes its COGs. Its decoder
// contract is one method, `decode(fileDirectory, buffer)`; these files carry no predictor, and one that does
// is refused rather than drawn wrong.
const zstd = new ZSTDDecoder();
class ZstdDecoder {
  async decode(dir: { Predictor?: number }, buffer: ArrayBuffer): Promise<ArrayBuffer> {
    if (dir.Predictor && dir.Predictor !== 1) throw new Error(`ZSTD with predictor ${dir.Predictor} is not supported`);
    await zstd.init();
    return zstd.decode(new Uint8Array(buffer)).slice().buffer;
  }
}
addDecoder(50000, async () => ZstdDecoder);

/** The products offered, in picker order (norway_tiles.py LAYERS). */
const PRODUCTS = ["9class", "4class", "9class_unsharpened", "4class_unsharpened", "change_gate"];
const PRODUCT_RE = new RegExp(`^(.+)_(${PRODUCTS.join("|")})\\.tif$`);
const NODATA = 255;
const TILE = 256;
const WEB_R = 6378137;

export interface LegendEntry { code: number; color: string; label: string; alpha: number }
interface Level { img: GeoTIFFImage; res: number; w: number; h: number }
export interface LocalMosaicLayer {
  /** the product, e.g. "9class" (unique within one mosaic) */
  id: string;
  name: string;
  file: string;
  legend: LegendEntry[];
  bounds: [number, number, number, number];
  local: true;
}
interface Opened extends LocalMosaicLayer {
  tiff: GeoTIFF; epsg: number; xmin: number; ymax: number; levels: Level[]; lut: Uint8Array;
  fwd: (p: [number, number]) => [number, number];
}

const opened = new Map<string, Opened>();

function parseQmlEntries(text: string): LegendEntry[] {
  const doc = new DOMParser().parseFromString(text, "text/xml");
  return [...doc.getElementsByTagName("paletteEntry")].map((e) => ({
    code: Number(e.getAttribute("value")), color: e.getAttribute("color") ?? "#000000",
    label: e.getAttribute("label") ?? "", alpha: Number(e.getAttribute("alpha") ?? 255),
  }));
}

/** True when the picked files hold a country mosaic (the patch picker routes the folder here). */
export function looksLikeMosaic(files: File[]): boolean {
  return files.some((f) => PRODUCT_RE.test(f.name));
}

/** Open every product of the mosaic in a picked folder: headers only (a few small reads per file). */
export async function openLocalMosaic(files: File[]): Promise<LocalMosaicLayer[]> {
  const byName = new Map(files.map((f) => [f.name, f]));
  const found: { name: string; product: string; tif: File; qml: File }[] = [];
  for (const f of files) {
    const m = PRODUCT_RE.exec(f.name);
    const qml = m && byName.get(f.name.replace(/\.tif$/, ".qml"));
    if (m && qml) found.push({ name: m[1]!, product: m[2]!, tif: f, qml });
  }
  if (!found.length) throw new Error("no mosaic products (<name>_9class.tif with its .qml) in that folder");
  const name = found.map((x) => x.name).sort()[0]!;              // one mosaic per folder; the first if several
  opened.clear();
  const out: LocalMosaicLayer[] = [];
  for (const product of PRODUCTS) {
    const it = found.find((x) => x.name === name && x.product === product);
    if (!it) continue;
    const legend = parseQmlEntries(await it.qml.text());
    const lut = new Uint8Array(256 * 4);                          // every code not in the legend (nodata 255) transparent
    for (const e of legend) {
      const c = e.color.replace("#", "");
      lut.set([parseInt(c.slice(0, 2), 16), parseInt(c.slice(2, 4), 16), parseInt(c.slice(4, 6), 16), e.alpha], e.code * 4);
    }
    const tiff = await fromBlob(it.tif);
    const img0 = await tiff.getImage(0);
    const [rx = NaN] = img0.getResolution();
    if (Math.abs(rx) !== RES) throw new Error(`${it.tif.name}: resolution ${rx} m, expected ${RES} m`);
    const keys = img0.getGeoKeys() as { ProjectedCSTypeGeoKey?: number };
    const epsg = keys.ProjectedCSTypeGeoKey;
    if (!epsg) throw new Error(`${it.tif.name}: no EPSG code`);
    const [xmin = NaN, ymax = NaN] = img0.getOrigin();
    const w0 = img0.getWidth(), h0 = img0.getHeight();
    const levels: Level[] = [];
    const n = await tiff.getImageCount();
    for (let i = 0; i < n; i++) {
      const img = i === 0 ? img0 : await tiff.getImage(i);
      const w = img.getWidth(), h = img.getHeight();
      // a COG may carry mask IFDs beside the overviews (NewSubfileType bit 2): skip them
      const sub = (img.getFileDirectory() as { NewSubfileType?: number }).NewSubfileType ?? 0;
      if (i > 0 && (sub & 4)) continue;
      levels.push({ img, w, h, res: RES * (w0 / w) });
    }
    const layer: Opened = {
      id: product, name, file: it.tif.name, legend, local: true,
      bounds: gridBounds({ epsg, xmin, ymax, w: w0, h: h0 }),
      tiff, epsg, xmin, ymax, levels, lut,
      fwd: proj4("EPSG:4326", crs(epsg)).forward as (p: [number, number]) => [number, number],
    };
    opened.set(product, layer);
    out.push({ id: layer.id, name, file: layer.file, legend, bounds: layer.bounds, local: true });
  }
  return out;
}

let emptyPng: ArrayBuffer | null = null;
async function encode(rgba: Uint8ClampedArray<ArrayBuffer> | null): Promise<ArrayBuffer> {
  if (!rgba && emptyPng) return emptyPng;
  const cv = new OffscreenCanvas(TILE, TILE);
  const ctx = cv.getContext("2d")!;                              // convertToBlob needs a context, even for an empty tile
  if (rgba) ctx.putImageData(new ImageData(rgba, TILE, TILE), 0, 0);
  const buf = await (await cv.convertToBlob({ type: "image/png" })).arrayBuffer();
  if (!rgba) emptyPng = buf;
  return buf;
}

/** One 256 px Web Mercator tile of a product, as PNG bytes. */
export async function renderTile(id: string, z: number, x: number, y: number, signal?: AbortSignal): Promise<ArrayBuffer> {
  const L = opened.get(id);
  if (!L) throw new Error(`no mosaic layer ${id}`);
  const n = 2 ** z, size = (2 * Math.PI * WEB_R) / n, px = size / TILE;
  const left = -Math.PI * WEB_R + x * size, top = Math.PI * WEB_R - y * size;
  const lon = (mx: number) => (mx / WEB_R) * 180 / Math.PI;
  const lat = (my: number) => (2 * Math.atan(Math.exp(my / WEB_R)) - Math.PI / 2) * 180 / Math.PI;
  const [bw, bs, be, bn] = L.bounds;
  if (lon(left + size) < bw || lon(left) > be || lat(top) < bs || lat(top - size) > bn) return encode(null);
  // every output pixel centre, projected exactly into the raster's UTM
  const xs = new Float64Array(TILE * TILE), ys = new Float64Array(TILE * TILE);
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let r = 0; r < TILE; r++) {
    const la = lat(top - (r + 0.5) * px);
    for (let c = 0; c < TILE; c++) {
      const [ux, uy] = L.fwd([lon(left + (c + 0.5) * px), la]);
      const i = r * TILE + c;
      xs[i] = ux; ys[i] = uy;
      if (ux < x0) x0 = ux; if (ux > x1) x1 = ux; if (uy < y0) y0 = uy; if (uy > y1) y1 = uy;
    }
  }
  // the coarsest overview still at least as fine as one screen pixel on the ground (as GDAL's overview choice)
  const ground = px * Math.cos((lat(top - size / 2) * Math.PI) / 180);
  let lv = L.levels[0]!;
  for (const l of L.levels) if (l.res <= ground && l.res > lv.res) lv = l;
  const c0 = Math.max(0, Math.floor((x0 - L.xmin) / lv.res)), c1 = Math.min(lv.w, Math.floor((x1 - L.xmin) / lv.res) + 1);
  const r0 = Math.max(0, Math.floor((L.ymax - y1) / lv.res)), r1 = Math.min(lv.h, Math.floor((L.ymax - y0) / lv.res) + 1);
  if (c1 <= c0 || r1 <= r0) return encode(null);
  const rs = (await lv.img.readRasters({ window: [c0, r0, c1, r1], samples: [0], interleave: false, signal })) as unknown as Uint8Array[];
  const band = rs[0]!, ww = c1 - c0;
  const rgba = new Uint8ClampedArray(TILE * TILE * 4);
  let any = false;
  for (let i = 0; i < TILE * TILE; i++) {
    const col = Math.floor((xs[i]! - L.xmin) / lv.res) - c0, row = Math.floor((L.ymax - ys[i]!) / lv.res) - r0;
    if (col < 0 || col >= ww || row < 0 || row >= r1 - r0) continue;
    const v = band[row * ww + col]!;
    if (v === NODATA) continue;
    const o = v * 4;
    if (!L.lut[o + 3]) continue;
    rgba[i * 4] = L.lut[o]!; rgba[i * 4 + 1] = L.lut[o + 1]!; rgba[i * 4 + 2] = L.lut[o + 2]!; rgba[i * 4 + 3] = L.lut[o + 3]!;
    any = true;
  }
  return encode(any ? rgba : null);
}

/** The class at a lon/lat from the full-resolution pixel (norway_tiles.py `value_at`). */
export async function valueAt(id: string, lon: number, lat: number): Promise<{ code: number | null; label: string | null }> {
  const L = opened.get(id);
  if (!L) return { code: null, label: null };
  const [ux, uy] = L.fwd([lon, lat]);
  const lv = L.levels[0]!;
  const col = Math.floor((ux - L.xmin) / RES), row = Math.floor((L.ymax - uy) / RES);
  if (col < 0 || col >= lv.w || row < 0 || row >= lv.h) return { code: null, label: null };
  const rs = (await lv.img.readRasters({ window: [col, row, col + 1, row + 1], samples: [0], interleave: false })) as unknown as Uint8Array[];
  const v = rs[0]![0]!;
  const e = L.legend.find((x) => x.code === v);
  return e ? { code: v, label: e.label } : { code: null, label: null };
}

/** The MapLibre protocol handler: `lmosaic://<layer>/<z>/<x>/<y>`. */
export async function mosaicProtocol(params: { url: string }, abort: AbortController): Promise<{ data: ArrayBuffer }> {
  const m = /^lmosaic:\/\/([^/]+)\/(\d+)\/(\d+)\/(\d+)/.exec(params.url);
  if (!m) throw new Error(`bad mosaic tile url ${params.url}`);
  return { data: await renderTile(m[1]!, Number(m[2]), Number(m[3]), Number(m[4]), abort.signal) };
}
