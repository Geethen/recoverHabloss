// Fetching and decoding a patch map: the index, the nine-class GeoTIFF and its qml. The geometry comes
// from the GeoTIFF itself (origin, resolution, size, EPSG key), not from the index, so what is drawn is
// what is in the file; the index values are only the picker's labels and the fly-to bounds.
import type { GridGeo, LonLat } from "./geo.js";
import { cellAt, fromUTM, RES, toUTM } from "./geo.js";
import type { Legend } from "./qml.js";
import { decodePatch, decodeProbs, NODATA } from "./decode.js";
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

export { decodePatch, decodeProbs, NODATA };

// ---- decoding off the main thread (decode.worker.ts) -------------------------------------------------------------
// One worker, started on first use. The bytes are posted as a copy (they stay in filecache's LRU); the decoded arrays
// come back transferred. A worker that cannot start (or dies) is not an error: that decode, and every later one, runs
// here instead.
class WorkerDown extends Error {}
let worker: Worker | null | undefined;
let seq = 0;
const waiting = new Map<number, { ok: (v: unknown) => void; bad: (e: Error) => void }>();
function decoder(): Worker | null {
  if (worker !== undefined) return worker;
  try {
    const w = new Worker(new URL("./decode.worker.ts", import.meta.url), { type: "module" });
    w.onmessage = (ev: MessageEvent<{ id: number; error?: string }>) => {
      const cb = waiting.get(ev.data.id);
      if (!cb) return;
      waiting.delete(ev.data.id);
      if (ev.data.error !== undefined) cb.bad(new Error(ev.data.error)); else cb.ok(ev.data);
    };
    // the worker died, or a reply could not be read (no id to answer it by): everything waiting is decoded here instead
    const down = () => {
      worker = null;
      w.terminate();
      for (const cb of waiting.values()) cb.bad(new WorkerDown());
      waiting.clear();
    };
    w.onerror = down;
    w.onmessageerror = down;
    worker = w;
  } catch { worker = null; }
  return worker;
}
async function offThread<T>(msg: Record<string, unknown>, here: () => Promise<T>): Promise<T> {
  const w = typeof Worker === "undefined" ? null : decoder();
  if (!w) return here();
  try {
    return await new Promise<T>((ok, bad) => {
      const id = ++seq;
      waiting.set(id, { ok: ok as (v: unknown) => void, bad });
      try { w.postMessage({ ...msg, id }); }
      catch { waiting.delete(id); bad(new WorkerDown()); }       // could not be sent (cloning failed): decode it here
    });
  } catch (e) {
    if (e instanceof WorkerDown) return here();
    throw e;
  }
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

export async function fetchIndex(base = ""): Promise<IndexEntry[]> {
  const r = await fetch(`${base}/maps/index.json`);
  if (!r.ok) throw new Error(`/maps/index.json: HTTP ${r.status}`);
  return ((await r.json()) as { maps: IndexEntry[] }).maps;
}

export async function loadPatch(entry: IndexEntry, base = ""): Promise<PatchMap> {
  const [tif, qml] = await Promise.all([runFileBytes(entry.run, entry.file, base), runFileBytes(entry.run, entry.qml, base)]);
  const text = new TextDecoder().decode(qml);
  const r = await offThread<Omit<PatchMap, "entry">>({ kind: "patch", entry, tif, qml: text }, () => decodePatch(entry, tif, text));
  return { ...r, entry };                                       // the caller's entry object, not the worker's copy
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
  const tif = await runFileBytes(p.entry.run, p.entry.probs, base);
  const r = await offThread<{ probs: PatchProbs }>({ kind: "probs", p: { entry: p.entry, grid: p.grid, legend: p.legend, codes: p.codes }, tif },
    async () => ({ probs: await decodeProbs(p, tif) }));
  return r.probs;
}
