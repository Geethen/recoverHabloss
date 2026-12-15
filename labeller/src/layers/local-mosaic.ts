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
// Reading is built for a network drive (data/inference on CIFS) and a page that must stay responsive:
//   * COG tiles are read by this module, not geotiff.js's readRasters: one Blob slice per 512 px tile, decoded
//     once and kept in a byte-capped LRU (TILE_CACHE_BYTES) shared by the map tiles, the cell readout and the class
//     mask -- neighbouring map tiles overlap the same COG tile, and an option change or a pan back reads nothing;
//   * at most MAX_IO tile reads are in flight, newest first, and a queued read no map tile still wants is dropped;
//   * the posterior (nine files, ~100x the class map's bytes) is opened on first use, and a map tile reads only
//     the probability files of the classes present under it: max p over those classes, which is the true max p
//     wherever the arg-max class is one of them (always, for an unsharpened product; the sharpened one can differ
//     only where its stable-class swap moved a pixel to a class absent from the whole tile);
//   * each map tile projects a 17 x 17 grid exactly and interpolates between (the residual is far below a pixel).
//
// Tiles reach MapLibre through a custom protocol, `lmosaic://<layer>/<z>/<x>/<y>?<options>`, so the existing
// country-map box in imagery.ts draws them as it draws the server's PNGs; the options are in the URL so a
// changed option is a different tile, never a stale cached one.
import type { GeoTIFFImage } from "geotiff";
import { addDecoder, fromBlob, getDecoder } from "geotiff";
import proj4 from "proj4";
import { ZSTDDecoder } from "zstddec";
import { isLazy, realFile } from "../patchmap/filecache.js";
import { crs, gridBounds, RES } from "../patchmap/geo.js";
import type { BlendStyle, PatchFilter, PatchLayerKind } from "../patchmap/render.js";
import { blendColor, HI_FADE, HI_RGB, PROB_STOPS } from "../patchmap/render.js";

// geotiff.js 2.1 has no ZSTD (compression 50000), which is how the engine writes its COGs. Its decoder
// contract is one method, `decode(fileDirectory, buffer)`. The class maps carry no predictor; the probability
// files carry horizontal differencing (PREDICTOR=2), undone here after zstd. Floating-point prediction (3) is
// refused rather than drawn wrong.
const zstd = new ZSTDDecoder();
interface TiffDir { Predictor?: number; TileWidth?: number; TileLength?: number; ImageWidth?: number; RowsPerStrip?: number; BitsPerSample?: ArrayLike<number> | number; SamplesPerPixel?: number; PlanarConfiguration?: number }
class ZstdDecoder {
  async decode(dir: TiffDir, buffer: ArrayBuffer): Promise<ArrayBuffer> {
    const pred = dir.Predictor ?? 1;
    if (pred !== 1 && pred !== 2) throw new Error(`ZSTD with predictor ${pred} is not supported`);
    await zstd.init();
    // The block's decoded size, passed explicitly: a frame written without its content size otherwise leaves the
    // decoder guessing, and a wrong guess is a crashed tab, not an error (seen on gdal_translate output).
    // geotiff.js gives the per-sample tags as typed arrays (Uint16Array), not Arrays
    const bps = dir.BitsPerSample;
    const bits = typeof bps === "number" ? bps : Number(bps?.[0] ?? 8);
    const spp = dir.PlanarConfiguration === 2 ? 1 : (dir.SamplesPerPixel ?? 1);
    const w = dir.TileWidth ?? dir.ImageWidth ?? 0, h = dir.TileLength ?? dir.RowsPerStrip ?? 0;
    const size = Math.ceil((w * bits * spp) / 8) * h;
    const out = zstd.decode(new Uint8Array(buffer), size);       // already a fresh copy off the wasm heap
    const buf = out.byteOffset === 0 && out.byteLength === out.buffer.byteLength ? out.buffer as ArrayBuffer : out.slice().buffer;
    if (pred === 2) undoHorizontal(buf, w, h, spp, bits);
    return buf;
  }
}
/** TIFF predictor 2: each sample was stored as its difference from the one `spp` to its left in the same row. */
function undoHorizontal(buf: ArrayBuffer, w: number, h: number, spp: number, bits: number): void {
  const a = bits === 8 ? new Uint8Array(buf) : bits === 16 ? new Uint16Array(buf) : bits === 32 ? new Uint32Array(buf) : null;
  if (!a) throw new Error(`predictor 2 with ${bits}-bit samples is not supported`);
  const row = w * spp;
  for (let r = 0; r < h; r++) {
    const o = r * row;
    for (let i = o + spp, e = o + row; i < e; i++) a[i] = a[i]! + a[i - spp]!;   // typed arrays wrap, as the encoder did
  }
}
addDecoder(50000, async () => ZstdDecoder);

/** Every product file a mosaic may hold (norway_tiles.py LAYERS), for recognising a mosaic folder. */
const PRODUCT_FILES = ["9class", "4class", "9class_unsharpened", "4class_unsharpened", "change_gate"];
const PRODUCT_RE = new RegExp(`^(.+)_(${PRODUCT_FILES.join("|")})\\.tif$`);
/** The products offered, in picker order. Never a sharpened map (the user, 2026-12-15): in a sharpened mosaic
 *  (inferenceengine/mosaic.py) `<name>_9class.tif` IS the sharpened one and the plain arg-max is
 *  `<name>_9class_unsharpened.tif`, so that file is opened under the product's name whenever it exists. */
const PRODUCTS = ["9class", "4class", "change_gate"];
const NODATA = 255;
const TILE = 256;
const WEB_R = 6378137;

/** `hi`: class labels picked for the class mask, drawn in the selection's yellow (what a shape will label), the rest faded */
export interface MosaicOpts { layer: PatchLayerKind; blend: BlendStyle; filter: PatchFilter; maxBelow: number | null; hi?: readonly string[] }
export const DEFAULT_OPTS: MosaicOpts = { layer: "class", blend: "suppress", filter: "all", maxBelow: null, hi: [] };
export interface LegendEntry { code: number; color: string; label: string; alpha: number }
interface Level {
  img: GeoTIFFImage; res: number; w: number; h: number;
  /** the COG tile size, the tiles per row, and where each tile's bytes are */
  tw: number; th: number; across: number; offsets: ArrayLike<number>; counts: ArrayLike<number>;
}
interface Raster { file: File; key: number; levels: Level[] }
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
  epsg: number; xmin: number; ymax: number; w0: number; h0: number; cls: Raster;
  /** the posterior's files per class code, opened on first use (`probsOf`) */
  probFiles: (File | null)[]; probs: Promise<(Raster | null)[]> | null; probScale: number;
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

let rasterKeys = 0;
async function openRaster(file: File, w0: number, h0: number, tiff?: Awaited<ReturnType<typeof fromBlob>>): Promise<Raster> {
  const t = tiff ?? await fromBlob(file);
  const levels: Level[] = [];
  const n = await t.getImageCount();
  for (let i = 0; i < n; i++) {
    const img = await t.getImage(i);
    const fd = img.getFileDirectory() as { NewSubfileType?: number; TileOffsets?: ArrayLike<number>; TileByteCounts?: ArrayLike<number> };
    // a COG may carry mask IFDs beside the overviews (NewSubfileType bit 2): skip them
    if (i > 0 && ((fd.NewSubfileType ?? 0) & 4)) continue;
    if (!img.isTiled || !fd.TileOffsets || !fd.TileByteCounts) throw new Error(`${file.name}: not a tiled GeoTIFF (COG)`);
    const tw = img.getTileWidth(), th = img.getTileHeight();
    levels.push({ img, w: img.getWidth(), h: img.getHeight(), res: RES * (w0 / img.getWidth()), tw, th,
      across: Math.ceil(img.getWidth() / tw), offsets: fd.TileOffsets, counts: fd.TileByteCounts });
  }
  if (levels[0]!.w !== w0 || levels[0]!.h !== h0) throw new Error(`${file.name}: ${levels[0]!.w} x ${levels[0]!.h}, expected ${w0} x ${h0}`);
  return { file, key: ++rasterKeys, levels };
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
    // folder-API files are lazy stand-ins (patchmap/filecache.ts): a mosaic folder is a few dozen files, read by slices, so
    // fetch them all now, side by side
    await Promise.all([...dir].map(async ([n, f]) => { if (isLazy(f)) dir.set(n, await realFile(f)); }));
    for (const id of [...opened.keys()]) if (opened.get(id)!.name === name) opened.delete(id);   // a re-pick replaces
    // the products' headers in parallel; each one's posterior waits for first use
    const got = await Promise.all(PRODUCTS.map(async (product) => {
      const plain = dir.has(`${name}_${product}_unsharpened.tif`) ? `${name}_${product}_unsharpened` : `${name}_${product}`;
      const tif = dir.get(`${plain}.tif`), qml = dir.get(`${plain}.qml`) ?? dir.get(`${name}_${product}.qml`);
      if (!tif || !qml) return null;
      try { return await openProduct(name, product, tif, qml, dir); }
      catch (e) { throw new Error(`${folder}/${tif.name}: ${(e as Error).message}`); }
    }));
    for (const g of got) {
      if (!g) continue;
      out.push(g);
      // opened in parallel, they reached the map in finishing order: put them back in product order (9class first)
      const o = opened.get(g.id)!;
      opened.delete(g.id); opened.set(g.id, o);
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
  const cls = await openRaster(tif, w0, h0, tiff);          // the same parsed file, not a second one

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
  const probFiles: (File | null)[] = [];
  let nProbs = 0;
  for (const e of legend) {
    const f = dir.get(byLabel.get(e.label) ?? `${name}_${product}_prob_${probStem(e.label)}.tif`) ?? null;
    probFiles[e.code] = f;
    if (f) nProbs++;
  }
  const hasProbs = nProbs === legend.length && legend.length > 1;
  const layer: Opened = {
    id: `${name}__${product}`, name, product, file: tif.name, legend, local: true, hasProbs,
    bounds: gridBounds({ epsg, xmin, ymax, w: w0, h: h0 }),
    epsg, xmin, ymax, w0, h0, cls, probFiles: hasProbs ? probFiles : [], probs: null, probScale, lut, rgb, stable,
    fwd: proj4("EPSG:4326", crs(epsg)).forward as (p: [number, number]) => [number, number],
  };
  opened.set(layer.id, layer);
  return { id: layer.id, name, product, file: tif.name, legend, bounds: layer.bounds, hasProbs, local: true };
}

/** Every open mosaic layer, grouped by mosaic in the order they were opened. */
export function allLayers(): LocalMosaicLayer[] {
  return [...opened.values()].map(({ id, name, product, file, legend, bounds, hasProbs }) => ({ id, name, product, file, legend, bounds, hasProbs, local: true as const }));
}

/** The posterior's rasters, opened on first use (headers only; all files at once). A failed open is retried. */
function probsOf(L: Opened): Promise<(Raster | null)[]> {
  if (!L.probs) {
    L.probs = Promise.all(L.probFiles.map((f) => (f ? openRaster(f, L.w0, L.h0) : Promise.resolve(null))));
    L.probs.catch(() => { L.probs = null; });
  }
  return L.probs;
}

// ---- COG tiles: read once, kept decoded, shared ---------------------------------------------------------------
/** Decoded COG tiles kept in memory: 512 x 512 uint8 is 256 KB, so ~1000 tiles. */
const TILE_CACHE_BYTES = 256 * 1024 * 1024;
/** Tile reads in flight at once: enough to keep the drive busy, few enough that a new view is not queued behind an
 *  old one (MapLibre asks for up to 16 map tiles at once, and a probability view is several COG tiles each). */
const MAX_IO = 8;
const tileCache = new Map<string, Uint8Array>();                // insertion order = LRU order
let cacheBytes = 0;
interface Job { key: string; r: Raster; li: number; tx: number; ty: number; signals: (AbortSignal | undefined)[];
  ok: (b: Uint8Array) => void; bad: (e: unknown) => void; promise: Promise<Uint8Array> }
const inflight = new Map<string, Job>();
const queue: Job[] = [];
let active = 0;
type Decoder = { decode(fd: object, b: ArrayBuffer): Promise<ArrayBuffer> };
const decoders = new WeakMap<Level, Promise<Decoder>>();
const abortError = () => new DOMException("aborted", "AbortError");

function remember(key: string, band: Uint8Array): void {
  tileCache.set(key, band); cacheBytes += band.byteLength;
  for (const [k, v] of tileCache) {
    if (cacheBytes <= TILE_CACHE_BYTES) break;
    tileCache.delete(k); cacheBytes -= v.byteLength;
  }
}
/** Coalescing (the idea of @developmentseed/range-reader): a COG stores a row of tiles back to back, so the
 *  queued tiles of one level whose bytes adjoin (or sit within RUN_GAP of each other) are read as ONE slice of at
 *  most RUN_BYTES. On a network drive every read is a round trip; a window of four tiles becomes one. */
const RUN_BYTES = 8 * 1024 * 1024, RUN_GAP = 64 * 1024;
const span = (j: Job): [number, number] => {
  const lv = j.r.levels[j.li]!, i = j.ty * lv.across + j.tx;
  return [lv.offsets[i]!, lv.counts[i]!];
};
const dead = (j: Job) => j.signals.every((s) => s?.aborted);
let pumpQueued = false;
/** Pump after the current task, so the tiles asked for together (one window, one frame) are merged. */
function schedulePump(): void {
  if (pumpQueued) return;
  pumpQueued = true;
  queueMicrotask(() => { pumpQueued = false; pump(); });
}
function pump(): void {
  while (active < MAX_IO && queue.length) {
    const job = queue.pop()!;                                  // newest first: the view the user is looking at now
    // nobody waiting still wants it (every map tile that asked was cancelled): drop it unread
    if (dead(job)) { inflight.delete(job.key); job.bad(abortError()); continue; }
    const group = [job];
    let [lo, n] = span(job), hi = lo + n;
    for (let grown = n > 0; grown && hi - lo < RUN_BYTES;) {
      grown = false;
      for (let i = queue.length - 1; i >= 0; i--) {
        const q = queue[i]!;
        if (q.r !== job.r || q.li !== job.li || dead(q)) continue;
        const [o, m] = span(q);
        if (!m) continue;
        if (o >= hi && o - hi <= RUN_GAP) hi = o + m;
        else if (o + m <= lo && lo - (o + m) <= RUN_GAP) lo = o;
        else continue;
        group.push(q); queue.splice(i, 1); grown = true;
      }
    }
    active++;
    void runGroup(group, lo, hi).finally(() => { active--; pump(); });
  }
}
async function decodeTile(lv: Level, bytes: ArrayBuffer): Promise<Uint8Array> {
  let dec = decoders.get(lv);
  if (!dec) { dec = getDecoder(lv.img.getFileDirectory()) as unknown as Promise<Decoder>; decoders.set(lv, dec); }
  return new Uint8Array(await (await dec).decode(lv.img.getFileDirectory(), bytes));
}
async function runGroup(group: Job[], lo: number, hi: number): Promise<void> {
  let bytes: ArrayBuffer | null = null;
  try {
    if (hi > lo) bytes = await group[0]!.r.file.slice(lo, hi).arrayBuffer();
    // past the end of the file a slice is just shorter, and zstd pads its output: a cut-off file would draw as p = 0
    if (bytes && bytes.byteLength < hi - lo) throw new Error(`${group[0]!.r.file.name} is shorter than its own index (cut off, or still being written)`);
  }
  catch (e) { for (const j of group) { inflight.delete(j.key); j.bad(e); } return; }
  await Promise.all(group.map(async (j) => {
    try {
      const lv = j.r.levels[j.li]!, [o, m] = span(j);
      // a sparse COG leaves empty tiles unwritten
      const band = !m ? new Uint8Array(lv.tw * lv.th).fill(NODATA) : await decodeTile(lv, bytes!.slice(o - lo, o - lo + m));
      remember(j.key, band);
      j.ok(band);
    } catch (e) { j.bad(e); }
    finally { inflight.delete(j.key); }
  }));
}
/** One decoded COG tile (row-major, tw x th), from memory or the drive. */
function cogTile(r: Raster, li: number, tx: number, ty: number, signal?: AbortSignal): Promise<Uint8Array> {
  const key = `${r.key}/${li}/${tx}/${ty}`;
  const hit = tileCache.get(key);
  if (hit) { tileCache.delete(key); tileCache.set(key, hit); return Promise.resolve(hit); }
  const busy = inflight.get(key);
  if (busy) { busy.signals.push(signal); return busy.promise; }
  let ok!: (b: Uint8Array) => void, bad!: (e: unknown) => void;
  const promise = new Promise<Uint8Array>((a, b) => { ok = a; bad = b; });
  const job: Job = { key, r, li, tx, ty, signals: [signal], ok, bad, promise };
  inflight.set(key, job); queue.push(job); schedulePump();
  return promise;
}

/** A window of one raster covering a UTM box, at the coarsest overview no coarser than `ground` metres. */
interface Win { band: Uint8Array; res: number; c0: number; r0: number; w: number; h: number }
function levelFor(r: Raster, ground: number): number {
  let li = 0;
  r.levels.forEach((l, i) => { if (l.res <= ground && l.res > r.levels[li]!.res) li = i; });
  return li;
}
async function readWin(r: Raster, ground: number, box: [number, number, number, number], L: Opened, signal?: AbortSignal): Promise<Win | null> {
  const li = levelFor(r, ground), lv = r.levels[li]!;
  const [x0, y0, x1, y1] = box;
  const c0 = Math.max(0, Math.floor((x0 - L.xmin) / lv.res)), c1 = Math.min(lv.w, Math.floor((x1 - L.xmin) / lv.res) + 1);
  const r0 = Math.max(0, Math.floor((L.ymax - y1) / lv.res)), r1 = Math.min(lv.h, Math.floor((L.ymax - y0) / lv.res) + 1);
  if (c1 <= c0 || r1 <= r0) return null;
  const tx0 = Math.floor(c0 / lv.tw), tx1 = Math.floor((c1 - 1) / lv.tw), ty0 = Math.floor(r0 / lv.th), ty1 = Math.floor((r1 - 1) / lv.th);
  const jobs: Promise<[number, number, Uint8Array]>[] = [];
  for (let ty = ty0; ty <= ty1; ty++) for (let tx = tx0; tx <= tx1; tx++)
    jobs.push(cogTile(r, li, tx, ty, signal).then((b) => [tx, ty, b]));
  const tiles = await Promise.all(jobs);
  if (signal?.aborted) throw abortError();
  const w = c1 - c0, h = r1 - r0, band = new Uint8Array(w * h);
  for (const [tx, ty, b] of tiles) {
    // the part of this COG tile inside the window, row by row
    const ca = Math.max(c0, tx * lv.tw), cb = Math.min(c1, (tx + 1) * lv.tw);
    const ra = Math.max(r0, ty * lv.th), rb = Math.min(r1, (ty + 1) * lv.th);
    for (let row = ra; row < rb; row++) {
      const src = (row - ty * lv.th) * lv.tw + (ca - tx * lv.tw);
      band.set(b.subarray(src, src + (cb - ca)), (row - r0) * w + (ca - c0));
    }
  }
  return { band, res: lv.res, c0, r0, w, h };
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

/** A map tile goes to MapLibre as an ImageBitmap (it takes one from a protocol as is: no PNG encode and decode). */
const bitmap = (rgba: Uint8ClampedArray<ArrayBuffer> | null): Promise<ImageBitmap> =>
  createImageBitmap(rgba ? new ImageData(rgba, TILE, TILE) : new ImageData(TILE, TILE));

/** Every output pixel centre of a Web Mercator tile in the raster's UTM: a GRID x GRID lattice projected exactly,
 *  bilinear in between (Transverse Mercator is smooth at this scale: far below a pixel). */
function projectTile(L: Opened, z: number, x: number, y: number): { xs: Float64Array; ys: Float64Array; box: [number, number, number, number]; lat0: number } {
  const n = 2 ** z, size = (2 * Math.PI * WEB_R) / n, px = size / TILE;
  const left = -Math.PI * WEB_R + x * size, top = Math.PI * WEB_R - y * size;
  const G = z < 8 ? 33 : 17, step = (TILE - 1) / (G - 1);
  const lat = (my: number) => (2 * Math.atan(Math.exp(my / WEB_R)) - Math.PI / 2) * 180 / Math.PI;
  const gx = new Float64Array(G * G), gy = new Float64Array(G * G);
  for (let j = 0; j < G; j++) {
    const la = lat(top - (j * step + 0.5) * px);
    for (let i = 0; i < G; i++) {
      const [ux, uy] = L.fwd([((left + (i * step + 0.5) * px) / WEB_R) * 180 / Math.PI, la]);
      gx[j * G + i] = ux; gy[j * G + i] = uy;
    }
  }
  const k = new Int32Array(TILE), f = new Float64Array(TILE);
  for (let c = 0; c < TILE; c++) { const u = c / step; k[c] = Math.min(G - 2, Math.floor(u)); f[c] = u - k[c]!; }
  const xs = new Float64Array(TILE * TILE), ys = new Float64Array(TILE * TILE);
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let r = 0; r < TILE; r++) {
    const kr = k[r]!, fr = f[r]!;
    for (let c = 0; c < TILE; c++) {
      const kc = k[c]!, fc = f[c]!, a = kr * G + kc, b = a + G;
      const ux = (gx[a]! * (1 - fc) + gx[a + 1]! * fc) * (1 - fr) + (gx[b]! * (1 - fc) + gx[b + 1]! * fc) * fr;
      const uy = (gy[a]! * (1 - fc) + gy[a + 1]! * fc) * (1 - fr) + (gy[b]! * (1 - fc) + gy[b + 1]! * fc) * fr;
      const i = r * TILE + c;
      xs[i] = ux; ys[i] = uy;
      if (ux < x0) x0 = ux; if (ux > x1) x1 = ux; if (uy < y0) y0 = uy; if (uy > y1) y1 = uy;
    }
  }
  return { xs, ys, box: [x0, y0, x1, y1], lat0: lat(top - size / 2) };
}

/** One 256 px Web Mercator tile of a layer. */
export async function renderTile(id: string, z: number, x: number, y: number, o: MosaicOpts, signal?: AbortSignal): Promise<ImageBitmap> {
  const L = opened.get(id);
  if (!L || signal?.aborted) return bitmap(null);              // re-picked while this tile was in flight: the new layer redraws
  const n = 2 ** z, size = (2 * Math.PI * WEB_R) / n, px = size / TILE;
  const left = -Math.PI * WEB_R + x * size, top = Math.PI * WEB_R - y * size;
  const lon = (mx: number) => (mx / WEB_R) * 180 / Math.PI;
  const lat = (my: number) => (2 * Math.atan(Math.exp(my / WEB_R)) - Math.PI / 2) * 180 / Math.PI;
  const [bw, bs, be, bn] = L.bounds;
  if (lon(left + size) < bw || lon(left) > be || lat(top) < bs || lat(top - size) > bn) return bitmap(null);
  const { xs, ys, box, lat0 } = projectTile(L, z, x, y);
  // the coarsest overview still at least as fine as one screen pixel on the ground (as GDAL's overview choice)
  const ground = px * Math.cos((lat0 * Math.PI) / 180);
  const cw = await readWin(L.cls, ground, box, L, signal);
  if (!cw) return bitmap(null);
  const N = TILE * TILE, codes = new Uint8Array(N);
  const present = new Set<number>();
  for (let i = 0; i < N; i++) {
    const c = sample(cw, L, xs[i]!, ys[i]!);
    codes[i] = c;
    if (c !== NODATA && L.lut[c * 4 + 3]) present.add(c);
  }
  if (!present.size) return bitmap(null);
  // max p from the probability files of the classes present here only (see the header)
  const needProbs = L.hasProbs && (o.layer !== "class" || o.maxBelow !== null);
  let best: Int16Array | null = null;
  if (needProbs) {
    const rasters = await probsOf(L);
    const pws = await Promise.all([...present].map((c) => (rasters[c] ? readWin(rasters[c]!, ground, box, L, signal) : Promise.resolve(null))));
    best = new Int16Array(N).fill(-1);
    for (const wn of pws) {
      if (!wn) continue;
      for (let i = 0; i < N; i++) {
        if (codes[i] === NODATA) continue;
        const v = sample(wn, L, xs[i]!, ys[i]!);
        if (v !== NODATA && v > best[i]!) best[i] = v;
      }
    }
  }
  if (signal?.aborted) return bitmap(null);
  const K = L.legend.length, floor = 1 / K;
  // colour tables over the percent values 0..100 (built per tile: 101 x K entries)
  const steps = Math.round(1 / L.probScale);
  const pOf = (v: number) => Math.min(1, v * L.probScale);
  const probTab = o.layer === "prob" ? Array.from({ length: steps + 1 }, (_, v) => probRgb(pOf(v), floor)) : null;
  const blendTab = o.layer === "blend"
    ? L.rgb.map((c) => (c ? Array.from({ length: steps + 1 }, (_, v) => blendColor(c, Math.min(1, Math.max(0, (pOf(v) - floor) / (1 - floor))), o.blend)) : null))
    : null;
  const maxBelowV = o.maxBelow === null ? null : o.maxBelow / L.probScale;
  const rgba = new Uint8ClampedArray(N * 4);
  const hiOn = !!o.hi?.length;
  const hiCode = new Uint8Array(256);
  if (hiOn) for (const e of L.legend) if (o.hi!.includes(e.label)) hiCode[e.code] = 1;
  let any = false;
  for (let i = 0; i < N; i++) {
    const code = codes[i]!;
    if (code === NODATA) continue;
    const a = L.lut[code * 4 + 3]!;
    if (!a) continue;
    if (o.filter === "change" && L.stable[code]) continue;
    if (o.filter === "stable" && !L.stable[code]) continue;
    let col: readonly number[] = L.rgb[code]!;
    if (best) {
      const b = best[i]!;
      if (b < 0) continue;                                       // no posterior here: nothing to say about confidence
      if (maxBelowV !== null && b >= maxBelowV) continue;
      const v = Math.min(b, steps);
      if (probTab) col = probTab[v]!;
      else if (blendTab) col = blendTab[code]![v]!;
    }
    let alpha = o.layer === "class" ? a : 255;
    if (hiOn) { if (hiCode[code]) { col = HI_RGB; alpha = 255; } else alpha = Math.round(alpha * HI_FADE); }
    rgba[i * 4] = col[0]!; rgba[i * 4 + 1] = col[1]!; rgba[i * 4 + 2] = col[2]!; rgba[i * 4 + 3] = alpha;
    any = true;
  }
  return bitmap(any ? rgba : null);
}

/** The class at a lon/lat from the full-resolution pixel, and with `withProbs` its max p (over the classes present
 *  in the COG tile around it, as the map draws it). Cached tiles make a repeat click free. */
export async function valueAt(id: string, lon: number, lat: number, withProbs = true, signal?: AbortSignal): Promise<{ code: number | null; label: string | null; maxp?: number }> {
  const L = opened.get(id);
  if (!L) return { code: null, label: null };
  const [ux, uy] = L.fwd([lon, lat]);
  const lv = L.cls.levels[0]!;
  const col = Math.floor((ux - L.xmin) / RES), row = Math.floor((L.ymax - uy) / RES);
  if (col < 0 || row < 0 || col >= lv.w || row >= lv.h) return { code: null, label: null };
  const tx = Math.floor(col / lv.tw), ty = Math.floor(row / lv.th);
  const tile = await cogTile(L.cls, 0, tx, ty, signal);
  const v = tile[(row - ty * lv.th) * lv.tw + (col - tx * lv.tw)]!;
  const e = L.legend.find((x) => x.code === v);
  if (!e) return { code: null, label: null };
  if (!L.hasProbs || !withProbs) return { code: v, label: e.label };
  const present = new Set<number>();
  for (let i = 0; i < tile.length; i++) if (tile[i] !== NODATA) present.add(tile[i]!);
  const rasters = await probsOf(L);
  let best = -1;
  for (const c of present) {
    const r = rasters[c];
    if (!r) continue;
    const pl = r.levels[0]!, ptx = Math.floor(col / pl.tw), pty = Math.floor(row / pl.th);
    const pt = await cogTile(r, 0, ptx, pty, signal);
    const p = pt[(row - pty * pl.th) * pl.tw + (col - ptx * pl.tw)]!;
    if (p !== NODATA && p > best) best = p;
  }
  return { code: v, label: e.label, maxp: best >= 0 ? best * L.probScale : undefined };
}

/** The options as a URL query (part of the tile URL, so a changed option is a new tile). */
export const optsQuery = (o: MosaicOpts): string =>
  `l=${o.layer}&b=${o.blend}&f=${o.filter}&t=${o.maxBelow === null ? "" : o.maxBelow.toFixed(2)}` +
  (o.hi?.length ? `&h=${encodeURIComponent(o.hi.join("|"))}` : "");

/** A tile that fails to draw is otherwise silent: MapLibre keeps the previous picture, so a broken probability layer
 *  looked exactly like the class layer. The first failure of each kind is handed to whoever listens (the Display panel). */
let errorListener: ((msg: string | null) => void) | null = null;
let lastError: string | null = null;
export function onMosaicError(cb: ((msg: string | null) => void) | null): void { errorListener = cb; cb?.(lastError); }
function reportError(msg: string | null): void {
  if (msg === lastError) return;
  lastError = msg;
  if (msg) console.warn("country map:", msg);
  errorListener?.(msg);
}

/** The MapLibre protocol handler: `lmosaic://<layer>/<z>/<x>/<y>?<optsQuery>`. */
export async function mosaicProtocol(params: { url: string }, abort: AbortController): Promise<{ data: ImageBitmap }> {
  const m = /^lmosaic:\/\/([^/]+)\/(\d+)\/(\d+)\/(\d+)(?:\?(.*))?$/.exec(params.url);
  if (!m) throw new Error(`bad mosaic tile url ${params.url}`);
  const q = new URLSearchParams(m[5] ?? "");
  const o: MosaicOpts = {
    layer: (q.get("l") as PatchLayerKind) || "class", blend: (q.get("b") as BlendStyle) || "suppress",
    filter: (q.get("f") as PatchFilter) || "all", maxBelow: q.get("t") ? Number(q.get("t")) : null,
    hi: q.get("h") ? q.get("h")!.split("|") : [],
  };
  try {
    const data = await renderTile(m[1]!, Number(m[2]), Number(m[3]), Number(m[4]), o, abort.signal);
    if (lastError && !abort.signal.aborted) reportError(null);    // a tile drew: whatever failed before is fixed
    return { data };
  } catch (e) {
    if ((e as Error)?.name !== "AbortError") reportError(`a tile did not draw: ${(e as Error)?.message ?? e}`);
    throw e;
  }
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
