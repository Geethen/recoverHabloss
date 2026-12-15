// Decoding a patch map's GeoTIFFs: pure work on bytes in hand (no files, no DOM), so it runs in the decode worker
// (decode.worker.ts, off the main thread) and in the node tests alike. load.ts re-exports both.
import { fromArrayBuffer } from "geotiff";
import type { GridGeo } from "./geo.js";
import { gridBounds, RES } from "./geo.js";
import { decodeEntities, parseAttrs, parseQml } from "./qml.js";
import type { IndexEntry, PatchMap, PatchProbs } from "./load.js";

export const NODATA = 255;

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
