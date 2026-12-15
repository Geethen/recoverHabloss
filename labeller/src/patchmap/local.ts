// The patch maps from a folder the user picks, for the published site (GitHub Pages), which has no server to
// glob data/inference. A page on github.io cannot open the project drive by path, so the user selects a
// folder once per session (<input webkitdirectory>, Firefox and Chromium) and the files are read from there:
// `File`s are handles, so picking a 240 MB run reads nothing up front but the folder listing: the small json sidecars
// come from the index cache (filecache.ts) or are read in the background, and each map when it is opened or prefetched.
//
// The index built here is the one server/maps.mjs `discoverMaps` returns for the same files (same pattern,
// same run labels from server/runs.mjs, same sidecars), so the rest of the app cannot tell the two apart.
import { blockFor, NINE_RE } from "../../server/runs.mjs";
import { relativePath } from "../layers/local-mosaic.js";
import { cachedIndex, folderStamp, isLazy, realFile, storeIndex } from "./filecache.js";
import { mapLimit } from "./folders.js";
import type { IndexEntry } from "./load.js";

type Meta = { bbox?: [number, number, number, number]; epsg?: number; shape?: [number, number] };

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
 *  those are listed, as on the dev server; a folder of other runs is listed whole, each labelled by its run name.
 *
 *  The list is built from the file NAMES and returned at once: a patch's geometry comes from its tif when it is drawn,
 *  so nothing waits on the json sidecars. Their bbox, EPSG and shape (the strip's label counts, the picker's labels) come
 *  from the index cache when the folder is unchanged (filecache.ts: same names, same stamp), else they are read in the
 *  background, MAX_PARALLEL at a time, written INTO the returned entries (which keeps every entry's identity: the shown
 *  patch's entry is one of them), cached, and announced with `onFilled`. Without `onFilled` the call waits for them. */
export async function indexFromFiles(files: Iterable<File>, onFilled?: (entries: IndexEntry[]) => void): Promise<IndexEntry[]> {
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
  const listed = known.length ? known : runs;
  const out: IndexEntry[] = [];
  const unread: { run: string; stamp: string; todo: [IndexEntry, File][] }[] = [];
  for (const run of listed) {
    const dir = byRun.get(run)!;
    const label = blockFor(run) ?? run;
    const sidecars = [...dir.keys()].filter((n) => n.endsWith("_nature4.json")).sort();
    const stamp = await folderStamp([...dir.keys()], dir.get(sidecars[0] ?? ""));
    const cached = await cachedIndex<Record<string, Meta>>(run, stamp);
    const todo: [IndexEntry, File][] = [];
    for (const file of [...dir.keys()].sort()) {
      const n = NINE_RE.exec(file);
      if (!n) continue;
      const patch = n[1]!;
      const qml = file.replace(/\.tif$/, ".qml");
      if (!dir.has(qml)) continue;                               // no legend, no map: codes come from the qml
      const probsName = `${patch}_nature4_nine_probs.tif`;
      for (const name of [file, qml, ...(dir.has(probsName) ? [probsName] : [])]) picked.set(key(run, name), dir.get(name)!);
      const e: IndexEntry = {
        run, block: label, patch, file, qml, probs: dir.has(probsName) ? probsName : null,
        bounds: null, epsg: null, size: null, bytes: isLazy(dir.get(file)!) ? 0 : dir.get(file)!.size,
      };
      out.push(e);
      const js = `${patch}_nature4.json`;
      if (cached) setMeta(e, cached[js]);
      else if (dir.has(js)) todo.push([e, dir.get(js)!]);
    }
    if (!cached) unread.push({ run, stamp, todo });
  }
  if (!unread.length) return out;
  const fill = Promise.all(unread.map(async ({ run, stamp, todo }) => {
    const metas: Record<string, Meta> = {};
    let failed = 0;
    await mapLimit(todo, async ([e, f]) => {
      try {
        const { bbox, epsg, shape } = JSON.parse(await (await realFile(f)).text()) as Meta;
        metas[`${e.patch}_nature4.json`] = { bbox, epsg, shape };
        setMeta(e, metas[`${e.patch}_nature4.json`]);
      } catch { failed++; /* geometry is read from the tif */ }
    });
    // kept only when every sidecar was read: one dropped read (a share hiccup) must not be remembered as "no bbox"
    if (!failed) storeIndex(run, stamp, metas);
  }));
  if (!onFilled) { await fill; return out; }
  void fill.then(() => onFilled(out));
  return out;
}
function setMeta(e: IndexEntry, m: Meta | undefined): void {
  if (!m) return;
  const [h, w] = m.shape ?? [null, null];
  e.bounds = m.bbox ?? null; e.epsg = m.epsg ?? null; e.size = w != null && h != null ? [w, h] : null;
}
