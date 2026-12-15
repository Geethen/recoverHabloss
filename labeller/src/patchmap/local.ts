// The patch maps from a folder the user picks, for the published site (GitHub Pages), which has no server to
// glob data/inference. A page on github.io cannot open the project drive by path, so the user selects a
// folder once per session (<input webkitdirectory>, Firefox and Chromium) and the files are read from there:
// `File`s are handles, so picking a 240 MB run reads only the small json sidecars up front, and each map
// only when it is opened.
//
// The index built here is the one server/maps.mjs `discoverMaps` returns for the same files (same pattern,
// same run labels from server/runs.mjs, same sidecars), so the rest of the app cannot tell the two apart.
import { blockFor, NINE_RE } from "../../server/runs.mjs";
import { relativePath } from "../layers/local-mosaic.js";
import { mapLimit } from "./folders.js";
import type { IndexEntry } from "./load.js";

/** `run/file` -> the picked File. Filled by `indexFromFiles`, read by load.ts before it falls back to fetch. */
const picked = new Map<string, File>();
const key = (run: string, file: string) => `${run}/${file}`;

export function pickedFile(run: string, file: string): File | undefined {
  return picked.get(key(run, file));
}

/** The run of a picked file: its parent folder. The user may pick one run folder or data/inference itself. */
function runAndName(f: File): [string, string] | null {
  const parts = relativePath(f).split("/");
  if (parts.length < 2) return null;
  return [parts[parts.length - 2]!, parts[parts.length - 1]!];
}

/** Index the nine-class maps in a picked folder. When the pick holds any run the labeller knows (runs.mjs), only
 *  those are listed, as on the dev server; a folder of other runs is listed whole, each labelled by its run name. */
export async function indexFromFiles(files: Iterable<File>): Promise<IndexEntry[]> {
  const byRun = new Map<string, Map<string, File>>();
  for (const f of files) {
    const rn = runAndName(f);
    if (!rn) continue;
    const [run, name] = rn;
    if (!byRun.has(run)) byRun.set(run, new Map());
    byRun.get(run)!.set(name, f);
  }
  const runs = [...byRun.keys()].filter((r) => [...byRun.get(r)!.keys()].some((n) => NINE_RE.test(n))).sort();
  const known = runs.filter((r) => blockFor(r) !== null);
  // the json sidecars first, all of them MAX_PARALLEL at a time (one round trip to the share each; read one after
  // another they were most of the time it took to open a 100-patch folder)
  const sidecars = (known.length ? known : runs).flatMap((run) => [...byRun.get(run)!.entries()]
    .filter(([n]) => n.endsWith("_nature4.json")).map(([, f]) => f));
  type Meta = { bbox?: [number, number, number, number]; epsg?: number; shape?: [number, number] };
  const metaOf = new Map<File, Meta>();
  await mapLimit(sidecars, async (f) => { try { metaOf.set(f, JSON.parse(await f.text())); } catch { /* geometry is read from the tif */ } });
  const out: IndexEntry[] = [];
  for (const run of known.length ? known : runs) {
    const dir = byRun.get(run)!;
    const label = blockFor(run) ?? run;
    for (const file of [...dir.keys()].sort()) {
      const n = NINE_RE.exec(file);
      if (!n) continue;
      const patch = n[1]!;
      const qml = file.replace(/\.tif$/, ".qml");
      if (!dir.has(qml)) continue;                               // no legend, no map: codes come from the qml
      const probsName = `${patch}_nature4_nine_probs.tif`;
      const js = dir.get(`${patch}_nature4.json`);
      const meta: Meta | null = (js && metaOf.get(js)) || null;
      const [h, w] = meta?.shape ?? [null, null];
      for (const name of [file, qml, ...(dir.has(probsName) ? [probsName] : [])]) picked.set(key(run, name), dir.get(name)!);
      out.push({
        run, block: label + (n[2] ? " sharp" : ""), patch, file, qml, probs: dir.has(probsName) ? probsName : null,
        bounds: meta?.bbox ?? null, epsg: meta?.epsg ?? null,
        size: w != null && h != null ? [w, h] : null, bytes: dir.get(file)!.size,
      });
    }
  }
  return out;
}
