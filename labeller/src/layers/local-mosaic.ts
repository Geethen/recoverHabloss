// Country-scale classification mosaics (inference engine output folders such as
// data/inference/engine_za_XPc2rNo_c2) read straight from folders the user picked: the browser twin of
// server/norway_tiles.py, for the published site, which has no tile server. Several mosaics can be open at
// once (each pick adds; a folder picked again replaces its own entry).
//
// The mosaics are COGs (512 px tiles, overviews, ZSTD) far too big to read whole (South Africa is 162k x 143k
// cells), so each map tile reads only the COG tiles under it, at the overview that matches the zoom
// (geotiff.js over Blob.slice: a picked File is a handle, nothing is loaded up front). Like the server, every
// output pixel is projected exactly (Web Mercator -> lon/lat -> the raster's UTM) and sampled nearest-neighbour.
//
// The display options are the patch picker's (patchmap/render.ts), so a country map reads like a patch map:
//   "class" coloured from the .qml (codes follow the sidecar, never a hard-coded order);
//   "prob"  max_k p_k of the posterior on viridis over [1/K, 1];
//   "blend" the class colour carried by that confidence, "suppress" (fade to grey) or "shade" (hillshade-like);
//   filters: change only / stable only (by class NAME), and "max p below t" (uncertain areas).
// The posterior is one COG per class (`<name>_<product>_prob_<class>.tif`, percent), matched to the legend through
// the product's `_prob.vrt` (band description -> file), or by the engine's file-name rule when the vrt is absent.
//
// Tiles reach MapLibre through a custom protocol, `lmosaic://<layer>/<z>/<x>/<y>?<options>`, so the existing
// country-map box in imagery.ts draws them as it draws the server's PNGs; the options are in the URL so a
// changed option is a different tile, never a stale cached one.
import type { GeoTIFFImage } from "geotiff";
import { addDecoder, fromBlob } from "geotiff";
import proj4 from "proj4";
import { ZSTDDecoder } from "zstddec";
import { crs, gridBounds, RES } from "../patchmap/geo.js";
import type { BlendStyle, PatchFilter, PatchLayerKind } from "../patchmap/render.js";
import { blendColor, PROB_STOPS } from "../patchmap/render.js";

// geotiff.js 2.1 has no ZSTD (compression 50000), which is how the engine writes its COGs. Its decoder
// contract is one method, `decode(fileDirectory, buffer)`; these files carry no predictor, and one that does
// is refused rather than drawn wrong.
const zstd = new ZSTDDecoder();
interface TiffDir { Predictor?: number; TileWidth?: number; TileLength?: number; ImageWidth?: number; RowsPerStrip?: number; BitsPerSample?: number[] | number; SamplesPerPixel?: number; PlanarConfiguration?: number }
class ZstdDecoder {
  async decode(dir: TiffDir, buffer: ArrayBuffer): Promise<ArrayBuffer> {
    if (dir.Predictor && dir.Predictor !== 1) throw new Error(`ZSTD with predictor ${dir.Predictor} is not supported`);
    await zstd.init();
    // The block's decoded size, passed explicitly: a frame written without its content size otherwise leaves the
    // decoder guessing, and a wrong guess is a crashed tab, not an error (seen on gdal_translate output).
    const bits = Array.isArray(dir.BitsPerSample) ? dir.BitsPerSample[0]! : (dir.BitsPerSample ?? 8);
    const spp = dir.PlanarConfiguration === 2 ? 1 : (dir.SamplesPerPixel ?? 1);
    const w = dir.TileWidth ?? dir.ImageWidth ?? 0, h = dir.TileLength ?? dir.RowsPerStrip ?? 0;
    const size = Math.ceil((w * bits * spp) / 8) * h;
    return zstd.decode(new Uint8Array(buffer), size).slice().buffer;
  }
}
addDecoder(50000, async () => ZstdDecoder);

/** The products offered, in picker order (norway_tiles.py LAYERS). */
const PRODUCTS = ["9class", "4class", "9class_unsharpened", "4class_unsharpened", "change_gate"];
const PRODUCT_RE = new RegExp(`^(.+)_(${PRODUCTS.join("|")})\\.tif$`);
const NODATA = 255;
const TILE = 256;
const WEB_R = 6378137;

export interface MosaicOpts { layer: PatchLayerKind; blend: BlendStyle; filter: PatchFilter; maxBelow: number | null }
export const DEFAULT_OPTS: MosaicOpts = { layer: "class", blend: "suppress", filter: "all", maxBelow: null };
export interface LegendEntry { code: number; color: string; label: string; alpha: number }
interface Level { img: GeoTIFFImage; res: number; w: number; h: number }
interface Raster { levels: Level[] }
export interface LocalMosaicLayer {
  /** `<mosaic>__<product>`: unique across every open mosaic, and safe in a URL */
  id: string;
  /** the mosaic's name, e.g. za_XPc2rNo_c2 */
  name: string;
  product: string;
  file: string;
  legend: LegendEntry[];
  bounds: [number, number, number, number];
  /** a posterior is beside it (one file per class): the probability layers and the confidence filter work */
  hasProbs: boolean;
  local: true;
}
interface Opened extends LocalMosaicLayer {
  epsg: number; xmin: number; ymax: number; cls: Raster; probs: (Raster | null)[]; probScale: number;
  lut: Uint8Array; rgb: [number, number, number][]; stable: boolean[];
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

/** Stable vs change by the class NAME (as `legend.stable` in patchmap/qml.ts): "A -> B" is stable when A == B; the
 *  4-class and gate products name their change classes. */
function isStable(label: string): boolean {
  const m = /^(.+?)\s*->\s*(.+)$/.exec(label);
  if (m) return m[1]!.trim() === m[2]!.trim();
  return !/^(nature loss|nature gain|change)$/i.test(label.trim());
}

/** The engine's per-class file name: "Artificial -> Cropland" -> "Artificial-to-Cropland", "Other (no Nature)" -> "Other_no_Nature". */
const probStem = (label: string) => label.replace(/\s*->\s*/g, "-to-").replace(/[^A-Za-z0-9-]+/g, "_").replace(/^_+|_+$/g, "");

/** A picked file's folder (its parent directory), from webkitRelativePath or the drop path. */
const PATHS = new WeakMap<File, string>();
export function setRelativePath(f: File, path: string): void { PATHS.set(f, path); }
export function relativePath(f: File): string { return PATHS.get(f) || f.webkitRelativePath || f.name; }
const folderOf = (f: File) => relativePath(f).split("/").slice(0, -1).join("/");

/** True when the picked files hold at least one country mosaic. */
export function looksLikeMosaic(files: File[]): boolean {
  return files.some((f) => PRODUCT_RE.test(f.name));
}

async function openRaster(file: File, w0: number, h0: number): Promise<Raster> {
  const tiff = await fromBlob(file);
  const levels: Level[] = [];
  const n = await tiff.getImageCount();
  for (let i = 0; i < n; i++) {
    const img = await tiff.getImage(i);
    // a COG may carry mask IFDs beside the overviews (NewSubfileType bit 2): skip them
    const sub = (img.getFileDirectory() as { NewSubfileType?: number }).NewSubfileType ?? 0;
    if (i > 0 && (sub & 4)) continue;
    levels.push({ img, w: img.getWidth(), h: img.getHeight(), res: RES * (w0 / img.getWidth()) });
  }
  if (levels[0]!.w !== w0 || levels[0]!.h !== h0) throw new Error(`${file.name}: ${levels[0]!.w} x ${levels[0]!.h}, expected ${w0} x ${h0}`);
  return { levels };
}

/** Open every mosaic in the picked files (one per folder): headers only, a few small reads per file. Returns the
 *  layers of the mosaics opened by THIS pick; `allLayers()` has every open one. */
export async function openLocalMosaics(files: File[]): Promise<LocalMosaicLayer[]> {
  const byFolder = new Map<string, Map<string, File>>();
  for (const f of files) {
    const d = folderOf(f);
    if (!byFolder.has(d)) byFolder.set(d, new Map());
    byFolder.get(d)!.set(f.name, f);
  }
  const out: LocalMosaicLayer[] = [];
  for (const [folder, dir] of [...byFolder].sort((a, b) => a[0].localeCompare(b[0]))) {
    const found = [...dir.keys()].map((n) => PRODUCT_RE.exec(n)).filter((m): m is RegExpExecArray => !!m && dir.has(m[0].replace(/\.tif$/, ".qml")));
    if (!found.length) continue;
    const name = found.map((m) => m[1]!).sort()[0]!;              // one mosaic per folder; the first name if several
    for (const id of [...opened.keys()]) if (opened.get(id)!.name === name) opened.delete(id);   // a re-pick replaces
    for (const product of PRODUCTS) {
      const tif = dir.get(`${name}_${product}.tif`), qml = dir.get(`${name}_${product}.qml`);
      if (!tif || !qml) continue;
      try {
        out.push(await openProduct(name, product, tif, qml, dir));
      } catch (e) {
        throw new Error(`${folder}/${tif.name}: ${(e as Error).message}`);
      }
    }
  }
  if (!out.length) throw new Error("no mosaic products (<name>_9class.tif with its .qml) in that folder");
  return out;
}

async function openProduct(name: string, product: string, tif: File, qml: File, dir: Map<string, File>): Promise<LocalMosaicLayer> {
  const legend = parseQmlEntries(await qml.text());
  const lut = new Uint8Array(256 * 4);                          // every code not in the legend (nodata 255) transparent
  const rgb: [number, number, number][] = [], stable: boolean[] = [];
  for (const e of legend) {
    const c = e.color.replace("#", "");
    const col: [number, number, number] = [parseInt(c.slice(0, 2), 16), parseInt(c.slice(2, 4), 16), parseInt(c.slice(4, 6), 16)];
    lut.set([...col, e.alpha], e.code * 4);
    rgb[e.code] = col; stable[e.code] = isStable(e.label);
  }
  const tiff = await fromBlob(tif);
  const img0 = await tiff.getImage(0);
  const [rx = NaN] = img0.getResolution();
  if (Math.abs(rx) !== RES) throw new Error(`resolution ${rx} m, expected ${RES} m`);
  const epsg = (img0.getGeoKeys() as { ProjectedCSTypeGeoKey?: number }).ProjectedCSTypeGeoKey;
  if (!epsg) throw new Error("no EPSG code");
  const [xmin = NaN, ymax = NaN] = img0.getOrigin();
  const w0 = img0.getWidth(), h0 = img0.getHeight();
  const cls = await openRaster(tif, w0, h0);

  // the posterior: one file per legend class, matched by the vrt's band descriptions (else by file name)
  const byLabel = new Map<string, string>();
  let probScale = 0.01;                                         // the engine writes percent
  const vrt = dir.get(`${name}_${product}_prob.vrt`);
  if (vrt) {
    const doc = new DOMParser().parseFromString(await vrt.text(), "text/xml");
    for (const b of doc.getElementsByTagName("VRTRasterBand")) {
      const desc = b.getElementsByTagName("Description")[0]?.textContent ?? "";
      const src = b.getElementsByTagName("SourceFilename")[0]?.textContent ?? "";
      const sc = b.getElementsByTagName("Scale")[0]?.textContent;
      if (sc) probScale = Number(sc);
      if (desc && src) byLabel.set(desc, src.split(/[\\/]/).pop()!);
    }
  }
  const probs: (Raster | null)[] = [];
  let nProbs = 0;
  for (const e of legend) {
    const f = dir.get(byLabel.get(e.label) ?? `${name}_${product}_prob_${probStem(e.label)}.tif`);
    probs[e.code] = f ? await openRaster(f, w0, h0) : null;
    if (f) nProbs++;
  }
  const hasProbs = nProbs === legend.length && legend.length > 1;
  const layer: Opened = {
    id: `${name}__${product}`, name, product, file: tif.name, legend, local: true, hasProbs,
    bounds: gridBounds({ epsg, xmin, ymax, w: w0, h: h0 }),
    epsg, xmin, ymax, cls, probs: hasProbs ? probs : [], probScale, lut, rgb, stable,
    fwd: proj4("EPSG:4326", crs(epsg)).forward as (p: [number, number]) => [number, number],
  };
  opened.set(layer.id, layer);
  return { id: layer.id, name, product, file: tif.name, legend, bounds: layer.bounds, hasProbs, local: true };
}

/** Every open mosaic layer, grouped by mosaic in the order they were opened. */
export function allLayers(): LocalMosaicLayer[] {
  return [...opened.values()].map(({ id, name, product, file, legend, bounds, hasProbs }) => ({ id, name, product, file, legend, bounds, hasProbs, local: true as const }));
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

/** A window of one raster covering a UTM box, at the coarsest overview no coarser than `ground` metres. */
interface Win { band: Uint8Array; res: number; c0: number; r0: number; w: number; h: number }
async function readWin(r: Raster, ground: number, box: [number, number, number, number], L: Opened, signal?: AbortSignal): Promise<Win | null> {
  let lv = r.levels[0]!;
  for (const l of r.levels) if (l.res <= ground && l.res > lv.res) lv = l;
  const [x0, y0, x1, y1] = box;
  const c0 = Math.max(0, Math.floor((x0 - L.xmin) / lv.res)), c1 = Math.min(lv.w, Math.floor((x1 - L.xmin) / lv.res) + 1);
  const r0 = Math.max(0, Math.floor((L.ymax - y1) / lv.res)), r1 = Math.min(lv.h, Math.floor((L.ymax - y0) / lv.res) + 1);
  if (c1 <= c0 || r1 <= r0) return null;
  const rs = (await lv.img.readRasters({ window: [c0, r0, c1, r1], samples: [0], interleave: false, signal })) as unknown as Uint8Array[];
  return { band: rs[0]!, res: lv.res, c0, r0, w: c1 - c0, h: r1 - r0 };
}
function sample(wn: Win, L: Opened, x: number, y: number): number {
  const col = Math.floor((x - L.xmin) / wn.res) - wn.c0, row = Math.floor((L.ymax - y) / wn.res) - wn.r0;
  return col < 0 || col >= wn.w || row < 0 || row >= wn.h ? NODATA : wn.band[row * wn.w + col]!;
}

/** viridis over [floor, 1] (render.ts probColor with the floor of a K-class posterior). */
function probRgb(p: number, floor: number): [number, number, number] {
  const t = Math.min(1, Math.max(0, (p - floor) / (1 - floor))) * (PROB_STOPS.length - 1);
  const i = Math.min(PROB_STOPS.length - 2, Math.floor(t)), f = t - i;
  const a = PROB_STOPS[i]!, b = PROB_STOPS[i + 1]!;
  return [Math.round(a[0] + f * (b[0] - a[0])), Math.round(a[1] + f * (b[1] - a[1])), Math.round(a[2] + f * (b[2] - a[2]))];
}

/** One 256 px Web Mercator tile of a layer, as PNG bytes. */
export async function renderTile(id: string, z: number, x: number, y: number, o: MosaicOpts, signal?: AbortSignal): Promise<ArrayBuffer> {
  const L = opened.get(id);
  if (!L) return encode(null);                                 // re-picked while this tile was in flight: the new layer redraws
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
  const box: [number, number, number, number] = [x0, y0, x1, y1];
  const needProbs = L.hasProbs && (o.layer !== "class" || o.maxBelow !== null);
  const [cw, ...pws] = await Promise.all([readWin(L.cls, ground, box, L, signal),
    ...(needProbs ? L.probs.map((r) => (r ? readWin(r, ground, box, L, signal) : Promise.resolve(null))) : [])]);
  if (!cw) return encode(null);
  const K = L.legend.length, floor = 1 / K;
  // colour tables over the percent values 0..100 (built per tile: 101 x K entries)
  const steps = Math.round(1 / L.probScale);
  const pOf = (v: number) => Math.min(1, v * L.probScale);
  const probTab = o.layer === "prob" ? Array.from({ length: steps + 1 }, (_, v) => probRgb(pOf(v), floor)) : null;
  const blendTab = o.layer === "blend"
    ? L.rgb.map((c) => (c ? Array.from({ length: steps + 1 }, (_, v) => blendColor(c, Math.min(1, Math.max(0, (pOf(v) - floor) / (1 - floor))), o.blend)) : null))
    : null;
  const maxBelowV = o.maxBelow === null ? null : o.maxBelow / L.probScale;
  const rgba = new Uint8ClampedArray(TILE * TILE * 4);
  let any = false;
  for (let i = 0; i < TILE * TILE; i++) {
    const code = sample(cw, L, xs[i]!, ys[i]!);
    if (code === NODATA) continue;
    const a = L.lut[code * 4 + 3]!;
    if (!a) continue;
    if (o.filter === "change" && L.stable[code]) continue;
    if (o.filter === "stable" && !L.stable[code]) continue;
    let col: readonly number[] = L.rgb[code]!;
    if (needProbs) {
      let best = -1;
      for (const wn of pws) {
        if (!wn) continue;
        const v = sample(wn, L, xs[i]!, ys[i]!);
        if (v !== NODATA && v > best) best = v;
      }
      if (best < 0) continue;                                    // no posterior here: nothing to say about confidence
      if (maxBelowV !== null && best >= maxBelowV) continue;
      const v = Math.min(best, steps);
      if (probTab) col = probTab[v]!;
      else if (blendTab) col = blendTab[code]![v]!;
    }
    rgba[i * 4] = col[0]!; rgba[i * 4 + 1] = col[1]!; rgba[i * 4 + 2] = col[2]!; rgba[i * 4 + 3] = o.layer === "class" ? a : 255;
    any = true;
  }
  return encode(any ? rgba : null);
}

/** The class (and, with a posterior, max p) at a lon/lat from the full-resolution pixel (norway_tiles.py `value_at`). */
export async function valueAt(id: string, lon: number, lat: number): Promise<{ code: number | null; label: string | null; maxp?: number }> {
  const L = opened.get(id);
  if (!L) return { code: null, label: null };
  const [ux, uy] = L.fwd([lon, lat]);
  const box: [number, number, number, number] = [ux, uy, ux, uy];
  const cw = await readWin(L.cls, 0, box, L);
  if (!cw) return { code: null, label: null };
  const v = sample(cw, L, ux, uy);
  const e = L.legend.find((x) => x.code === v);
  if (!e) return { code: null, label: null };
  if (!L.hasProbs) return { code: v, label: e.label };
  const ps = await Promise.all(L.probs.map((r) => (r ? readWin(r, 0, box, L) : null)));
  const best = Math.max(...ps.map((w) => (w ? sample(w, L, ux, uy) : -1)).filter((x) => x !== NODATA));
  return { code: v, label: e.label, maxp: best >= 0 ? best * L.probScale : undefined };
}

/** The options as a URL query (part of the tile URL, so a changed option is a new tile). */
export const optsQuery = (o: MosaicOpts): string =>
  `l=${o.layer}&b=${o.blend}&f=${o.filter}&t=${o.maxBelow === null ? "" : o.maxBelow.toFixed(2)}`;

/** The MapLibre protocol handler: `lmosaic://<layer>/<z>/<x>/<y>?<optsQuery>`. */
export async function mosaicProtocol(params: { url: string }, abort: AbortController): Promise<{ data: ArrayBuffer }> {
  const m = /^lmosaic:\/\/([^/]+)\/(\d+)\/(\d+)\/(\d+)(?:\?(.*))?$/.exec(params.url);
  if (!m) throw new Error(`bad mosaic tile url ${params.url}`);
  const q = new URLSearchParams(m[5] ?? "");
  const o: MosaicOpts = {
    layer: (q.get("l") as PatchLayerKind) || "class", blend: (q.get("b") as BlendStyle) || "suppress",
    filter: (q.get("f") as PatchFilter) || "all", maxBelow: q.get("t") ? Number(q.get("t")) : null,
  };
  return { data: await renderTile(m[1]!, Number(m[2]), Number(m[3]), Number(m[4]), o, abort.signal) };
}

/** The most full-resolution cells one class lookup reads (the box around the cells, in the raster's grid): the same
 *  5 million as the polygon scan limit (polygon.ts MAX_SCAN_CELLS), a few MB of uint8 and ~20 COG tiles. */
export const MAX_LOOKUP_CELLS = 6_000_000;

/** The map class of each 10 m cell (given by its centre in UTM `epsg`), for the "label only these classes" mask: one
 *  full-resolution read of the window under all of them, then nearest-pixel lookups. A label per cell, or null
 *  outside the map / on no data. Throws when the window is over MAX_LOOKUP_CELLS (the caller says: draw smaller). */
export async function classesAtCells(id: string, epsg: number, centres: [number, number][], toLonLat: (x: number, y: number) => [number, number]): Promise<(string | null)[]> {
  const L = opened.get(id);
  if (!L || !centres.length) return centres.map(() => null);
  // the centres in the raster's own UTM: integer-exact when the zones agree, projected when not
  const same = epsg === L.epsg;
  const xs = new Float64Array(centres.length), ys = new Float64Array(centres.length);
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  centres.forEach(([x, y], i) => {
    const [ux, uy] = same ? [x, y] : L.fwd(toLonLat(x, y));
    xs[i] = ux; ys[i] = uy;
    if (ux < x0) x0 = ux; if (ux > x1) x1 = ux; if (uy < y0) y0 = uy; if (uy > y1) y1 = uy;
  });
  const area = ((x1 - x0) / RES + 1) * ((y1 - y0) / RES + 1);
  if (area > MAX_LOOKUP_CELLS) throw new Error(`the shape covers ${Math.round(area).toLocaleString("en")} cells of ${L.name}; the class mask reads at most ${MAX_LOOKUP_CELLS.toLocaleString("en")}`);
  const wn = await readWin(L.cls, 0, [x0, y0, x1, y1], L);
  if (!wn) return centres.map(() => null);
  const names = new Map(L.legend.map((e) => [e.code, e.label]));
  return centres.map((_, i) => {
    const v = sample(wn, L, xs[i]!, ys[i]!);
    return v === NODATA ? null : names.get(v) ?? null;
  });
}
