// Fetching and decoding a patch map: the index, the nine-class GeoTIFF and its qml. The geometry comes
// from the GeoTIFF itself (origin, resolution, size, EPSG key), not from the index, so what is drawn is
// what is in the file; the index values are only the picker's labels and the fly-to bounds.
import { fromArrayBuffer } from "geotiff";
import type { GridGeo, LonLat } from "./geo.js";
import { cellAt, fromUTM, gridBounds, RES, toUTM } from "./geo.js";
import type { Legend } from "./qml.js";
import { decodeEntities, parseAttrs, parseQml } from "./qml.js";
import { fileBytes, urlBytes } from "./filecache.js";
import { pickedFile } from "./local.js";

/** The bytes of one file of a run: from the folder the user picked (local.ts) when it is there, else from the server's
 *  /maps/. Either way through filecache.ts: read once per session (and, from a picked folder, once per computer). */
function runFileBytes(run: string, file: string, base: string): Promise<ArrayBuffer> {
  const f = pickedFile(run, file);
  const p = f ? fileBytes(f, `${run}/${file}`) : urlBytes(`${base}/maps/${encodeURIComponent(run)}/${encodeURIComponent(file)}`);
  return p.catch((e: Error) => { throw new Error(`${file}: ${e.message}`); });
}
/** Read a patch's files ahead of time, so picking it later costs no wait on the share: the class map and its legend, and
 *  with `probs` its posterior too (~50x the bytes, so only for the patches next to the one shown). */
export function prefetchPatch(entry: IndexEntry, probs: boolean, base = ""): Promise<unknown> {
  return Promise.all([runFileBytes(entry.run, entry.file, base), runFileBytes(entry.run, entry.qml, base),
    ...(probs && entry.probs ? [runFileBytes(entry.run, entry.probs, base)] : [])]);
}

export interface IndexEntry {
  run: string; block: string; patch: string; file: string; qml: string;
  /** step 3: the `*_nine_probs.tif` beside it (9 bands, posterior x 250), or null */
  probs: string | null;
  bounds: [number, number, number, number] | null; epsg: number | null; size: [number, number] | null;
  /** the class map's size in bytes (0 for a folder-API file not yet read: filecache.ts) */
  bytes: number;
}
export interface PatchMap {
  entry: IndexEntry;
  grid: GridGeo;
  /** the nine-class codes, row-major, 255 = no data */
  codes: Uint8Array;
  legend: Legend;
  bounds: [number, number, number, number];
  /** step 3: the nine posterior bands, loaded on demand (`loadProbs`) */
  probs?: PatchProbs;
}
/** The nine-class posterior of a patch map: `bands[k][i]` = P(class k) x 250 at pixel i (255 = no data). Band k is class code k
 *  (the same order as the qml: checked against the band descriptions in `loadProbs`). `maxp` / `arg` are the max and its class. */
export interface PatchProbs { bands: Uint8Array[]; maxp: Uint8Array; arg: Uint8Array }
export const PROB_SCALE = 250;
export const NODATA = 255;

export async function fetchIndex(base = ""): Promise<IndexEntry[]> {
  const r = await fetch(`${base}/maps/index.json`);
  if (!r.ok) throw new Error(`/maps/index.json: HTTP ${r.status}`);
  return ((await r.json()) as { maps: IndexEntry[] }).maps;
}

export async function loadPatch(entry: IndexEntry, base = ""): Promise<PatchMap> {
  const [tif, qml] = await Promise.all([runFileBytes(entry.run, entry.file, base), runFileBytes(entry.run, entry.qml, base)]);
  return decodePatch(entry, tif, new TextDecoder().decode(qml));
}

/** The decoding half of `loadPatch`, on bytes already in hand (the node tests call it on files on disk). */
export async function decodePatch(entry: IndexEntry, tif: ArrayBuffer, qml: string): Promise<PatchMap> {
  const legend = parseQml(qml);
  const tiff = await fromArrayBuffer(tif);
  const img = await tiff.getImage();
  const [ox = NaN, oy = NaN] = img.getOrigin(), [rx = NaN, ry = NaN] = img.getResolution();
  if (Math.abs(rx) !== RES || Math.abs(ry) !== RES) throw new Error(`${entry.file}: resolution ${rx} x ${ry}, expected ${RES} m`);
  const keys = img.getGeoKeys() as { ProjectedCSTypeGeoKey?: number };
  const epsg = keys.ProjectedCSTypeGeoKey ?? entry.epsg;
  if (!epsg) throw new Error(`${entry.file}: no EPSG code`);
  const w = img.getWidth(), h = img.getHeight();
  const rs = (await img.readRasters({ interleave: false })) as unknown as Uint8Array[];
  const grid: GridGeo = { epsg, xmin: ox, ymax: oy, w, h };
  return { entry, grid, codes: rs[0]!, legend, bounds: gridBounds(grid) };
}

/** The model's nine-class read at a lon/lat, or null outside the raster. */
export function classAt(p: PatchMap, lon: number, lat: number): { col: number; row: number; code: number; name: string } | null {
  const c = cellAt(p.grid, lon, lat);
  if (!c.inside) return null;
  const code = p.codes[c.row * p.grid.w + c.col]!;
  return { col: c.col, row: c.row, code, name: code === NODATA ? "" : p.legend.names[code] ?? "" };
}

/** The same for a 10 m cell given by its UTM corner in ITS zone (which may not be the raster's). When the
 *  zones agree the lattices coincide and the lookup is exact integer arithmetic. */
export function classAtUtmCell(p: PatchMap, epsg: number, x0: number, y0: number): { col: number; row: number; code: number; name: string } | null {
  if (epsg === p.grid.epsg) {
    const col = Math.floor((x0 + RES / 2 - p.grid.xmin) / RES), row = Math.floor((p.grid.ymax - (y0 + RES / 2)) / RES);
    if (col < 0 || col >= p.grid.w || row < 0 || row >= p.grid.h) return null;
    const code = p.codes[row * p.grid.w + col]!;
    return { col, row, code, name: code === NODATA ? "" : p.legend.names[code] ?? "" };
  }
  const [lon, lat] = fromUTM({ epsg }, x0 + RES / 2, y0 + RES / 2);
  return classAt(p, lon, lat);
}
export type { LonLat };
export { toUTM };

/** Fetch and decode a patch's probability tif (lazily: only when a layer or filter needs it). Throws if the bands are not
 *  in the qml's code order. */
export async function loadProbs(p: PatchMap, base = ""): Promise<PatchProbs> {
  if (!p.entry.probs) throw new Error(`${p.entry.patch}: no probability map beside the class map`);
  return decodeProbs(p, await runFileBytes(p.entry.run, p.entry.probs, base));
}

export async function decodeProbs(p: PatchMap, tif: ArrayBuffer): Promise<PatchProbs> {
  const tiff = await fromArrayBuffer(tif);
  const img = await tiff.getImage();
  if (img.getWidth() !== p.grid.w || img.getHeight() !== p.grid.h || img.getSamplesPerPixel() !== 9)
    throw new Error(`${p.entry.probs}: ${img.getWidth()} x ${img.getHeight()} x ${img.getSamplesPerPixel()}, expected ${p.grid.w} x ${p.grid.h} x 9`);
  // band k must be "P(<name of code k>) x 250": the order is VERIFIED from the file, never assumed, keyed by each item's
  // `sample` index (GDAL lists them in any order), and a missing or misordered description refuses the layer.
  const meta = (img.getFileDirectory() as { GDAL_METADATA?: string }).GDAL_METADATA ?? "";
  const descs = new Map<number, string>();
  for (const m of meta.matchAll(/<Item\b([^>]*)>([^<]*)<\/Item>/g)) {
    const attrs = parseAttrs("<Item " + m[1]);
    if (attrs.role === "description" && attrs.sample !== undefined) descs.set(Number(attrs.sample), decodeEntities(decodeEntities(m[2]!)));
  }
  for (let k = 0; k < 9; k++) {
    const want = `P(${p.legend.names[k]}) x 250`;
    const got = descs.get(k);
    // GDAL writes the description XML-escaped inside an XML metadata string: "&amp;gt;" -> "&gt;" -> ">"
    if (got === undefined) throw new Error(`${p.entry.probs}: band ${k} has no description; cannot verify that it is "${want}"`);
    if (got !== want) throw new Error(`${p.entry.probs}: band ${k} is "${got}", the qml says code ${k} is "${p.legend.names[k]}"`);
  }
  const bands = (await img.readRasters({ interleave: false })) as unknown as Uint8Array[];
  const n = p.grid.w * p.grid.h, maxp = new Uint8Array(n), arg = new Uint8Array(n).fill(NODATA);
  for (let i = 0; i < n; i++) {
    // no data in ANY band is no data (the bands are written together, but one stray 255 must not become a probability of 1.02)
    let nodata = false;
    for (let k = 0; k < 9; k++) if (bands[k]![i] === NODATA) { nodata = true; break; }
    if (nodata) { maxp[i] = NODATA; continue; }
    let best = -1, bk = 0;
    for (let k = 0; k < 9; k++) { const v = bands[k]![i]!; if (v > best) { best = v; bk = k; } }       // first of equal maxima, as np.argmax
    // Equal uint8 maxima are real (0.06-0.4% of pixels): the class map picked one of them and np.argmax picks the first, so the
    // class map's own pick wins the tie, and the argmax here equals the class map wherever p(its class) is the maximum.
    const c = p.codes[i]!;
    if (c !== NODATA && c < 9 && bands[c]![i] === best) bk = c;
    maxp[i] = best; arg[i] = bk;
  }
  return { bands, maxp, arg };
}
