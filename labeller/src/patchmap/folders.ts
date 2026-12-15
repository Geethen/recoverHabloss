// Choosing map folders on the project drive. Two browser routes, because a page cannot open a path by itself:
//
//  * Chromium (Chrome, Edge): the File System Access API. Its prompt asks to let the site VIEW files -- nothing
//    leaves the machine, and the old folder input's "Upload N files to this site?" said the opposite. The drive is
//    connected ONCE: any folder on the path to data/inference is accepted (the P drive itself on Windows, the
//    mount on Linux, or any folder below it), the rest of the way is walked by name, and the data/inference handle
//    is kept in IndexedDB. After that every map folder opens in one click, from a list, with no dialog (the
//    browser may ask to confirm "view files" again after a restart).
//  * Firefox: no such API. The folder input is used, and a quick-select copies the folder's path so it can be
//    pasted into the dialog's address bar.
//
// Either way the files are read where they are; the result is a list of Files with their paths kept
// (layers/local-mosaic.ts `setRelativePath`), which patchmap/local.ts and layers/local-mosaic.ts sort into runs
// and mosaics.
import { setRelativePath } from "../layers/local-mosaic.js";

/** Where the maps live, as a labeller on Windows sees the project drive. */
export const INFERENCE_PATH = "P:\\155069_habloss\\Geethen\\recoverHabloss\\data\\inference";
/** The same folders below the drive, which is all that is the same on every machine: on Linux the share is mounted
 *  somewhere else (/data/P-Prosjekter2 here), and a browser never sees full paths anyway. */
export const INFERENCE_CHAIN = ["155069_habloss", "Geethen", "recoverHabloss", "data", "inference"];
const isWindows = (): boolean => /win/i.test(navigator.platform || navigator.userAgent);
/** The path of a folder in data/inference, written for this machine (for the Firefox dialog). */
export function folderPath(folder: string): string {
  return isWindows() ? `${INFERENCE_PATH}\\${folder}` : `<P drive mount, e.g. /data/P-Prosjekter2>/${INFERENCE_CHAIN.join("/")}/${folder}`;
}

export interface QuickFolder { folder: string; label: string; note: string; missing?: boolean }
/** The quick selections: the round-two random patches (first: they are the labelling priority), the two country
 *  maps and the 100 patch maps of the model that made them, and the
 *  first model's patch maps for comparison. */
export const QUICK_FOLDERS: QuickFolder[] = [
  { folder: "nature4_20261215_patches_r2_XPc2rNo_c2_s0", label: "Round-two patches", note: "p0100-p0399, current model (XPc2rNo_c2)" },
  { folder: "engine_norway_XPc2rNo_c2", label: "Norway country map", note: "current model" },
  { folder: "engine_za_XPc2rNo_c2", label: "South Africa country map", note: "current model" },
  { folder: "nature4_20261211_014612_20261118b_XPc2rNo_c2_s0", label: "100 patches", note: "current model (XPc2rNo_c2)" },
  { folder: "nature4_20261120_000419_20261118b_H_p13a05_s0", label: "100 patches", note: "H_p13a05; not on the drive at the moment", missing: true },
];

type DirHandle = FileSystemDirectoryHandle & {
  values(): AsyncIterable<FileSystemHandle>;
  queryPermission(o: { mode: "read" }): Promise<PermissionState>;
  requestPermission(o: { mode: "read" }): Promise<PermissionState>;
};
type Picker = (o?: { id?: string; mode?: "read"; startIn?: FileSystemHandle | string }) => Promise<DirHandle>;
const picker = (): Picker | null => (globalThis as { showDirectoryPicker?: Picker }).showDirectoryPicker ?? null;
export const canViewFolders = (): boolean => picker() !== null;

// ---- the stored data\inference handle (IndexedDB: a FileSystemHandle is structured-cloneable) ----------------
const DB = "labeller-folders", STORE = "handles", KEY = "inference";
function idb<T>(mode: IDBTransactionMode, f: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  return new Promise((ok, bad) => {
    const open = indexedDB.open(DB, 1);
    open.onupgradeneeded = () => open.result.createObjectStore(STORE);
    open.onerror = () => bad(open.error);
    open.onsuccess = () => {
      const tx = open.result.transaction(STORE, mode), r = f(tx.objectStore(STORE));
      r.onsuccess = () => ok(r.result); r.onerror = () => bad(r.error);
    };
  });
}
const loadRoot = () => idb<DirHandle | undefined>("readonly", (s) => s.get(KEY) as IDBRequest<DirHandle | undefined>).catch(() => undefined);
const saveRoot = (h: DirHandle) => idb("readwrite", (s) => s.put(h, KEY)).catch(() => undefined);

async function readable(h: DirHandle, ask: boolean): Promise<boolean> {
  if ((await h.queryPermission({ mode: "read" })) === "granted") return true;
  return ask && (await h.requestPermission({ mode: "read" })) === "granted";
}

/** Every file under a directory handle, its path starting with the directory's own name (as a folder input's). */
async function filesUnder(dir: DirHandle, prefix = dir.name): Promise<File[]> {
  const out: File[] = [];
  for await (const h of dir.values()) {
    if (h.kind === "file") {
      const f = await (h as FileSystemFileHandle).getFile();
      setRelativePath(f, `${prefix}/${h.name}`);
      out.push(f);
    } else out.push(...(await filesUnder(h as DirHandle, `${prefix}/${h.name}`)));
  }
  return out;
}

const same = (a: string, b: string) => a.toLowerCase() === b.toLowerCase(); // the share is case-insensitive
async function child(dir: DirHandle, name: string): Promise<DirHandle | null> {
  try { return (await dir.getDirectoryHandle(name)) as DirHandle; } catch { /* try case-insensitively */ }
  for await (const h of dir.values()) if (h.kind === "directory" && same(h.name, name)) return h as DirHandle;
  return null;
}
/** data/inference from any folder on its path: the drive root or mount, 155069_habloss, ..., inference itself.
 *  The part above 155069_habloss differs between Windows (P:\) and Linux (/data/P-Prosjekter2) and is never
 *  looked at. Null if the folder is not on the path. */
async function inferenceFrom(dir: DirHandle): Promise<DirHandle | null> {
  const at = INFERENCE_CHAIN.findIndex((n) => same(n, dir.name));
  let cur: DirHandle | null = dir;
  for (const name of INFERENCE_CHAIN.slice(at + 1)) { cur = await child(cur, name); if (!cur) return null; }
  return cur;
}
const isMapFolder = (name: string) => /^(engine_|nature4_)/i.test(name);

/** The remembered data/inference folder, if this browser has it and may still read it. With `ask`, a browser that
 *  forgot the grant after a restart asks "view files?" again (needs a click). */
export async function connectedRoot(ask = false): Promise<DirHandle | null> {
  const root = await loadRoot();
  return root && (await readable(root, ask)) ? root : null;
}

/** Connect the project drive once (Chromium). Any folder on the path to data/inference will do. A map folder picked
 *  directly is opened instead, and returned as files. */
export async function connectDrive(): Promise<{ root: DirHandle | null; files?: File[] } | null> {
  const p = picker();
  if (!p) return null;
  let dir: DirHandle;
  try { dir = await p({ id: "labeller-maps", mode: "read", startIn: (await loadRoot()) ?? "documents" }); }
  catch (e) { if ((e as DOMException).name === "AbortError") return { root: await connectedRoot() }; throw e; }
  const root = await inferenceFrom(dir);
  if (root) { await saveRoot(root); return { root }; }
  if (isMapFolder(dir.name)) return { root: await connectedRoot(), files: await filesUnder(dir) };
  throw new Error(`"${dir.name}" is not on the way to ${INFERENCE_CHAIN.join("\\")}: choose the data\\inference folder`);
}

/** The map folders in data/inference (run and engine folders), newest first. */
export async function listMapFolders(root: DirHandle): Promise<string[]> {
  const out: string[] = [];
  for await (const h of root.values()) if (h.kind === "directory" && isMapFolder(h.name)) out.push(h.name);
  return out.sort().reverse();
}

/** Open one folder of data/inference by name. Chromium only: null where there is no folder API (Firefox). Connects
 *  the drive first if this browser has not yet. */
export async function openFolder(folder: string): Promise<File[] | null> {
  if (!picker()) return null;
  let root = await connectedRoot(true);
  if (!root) {
    const c = await connectDrive();
    if (!c) return null;
    if (c.files) return c.files;
    root = c.root;
    if (!root) return [];
  }
  const sub = await child(root, folder);
  if (!sub) throw new Error(`${folder} is not in data\\inference`);
  return filesUnder(sub);
}

/** Open another folder of data/inference by choosing it (Chromium). The dialog starts in data/inference and only a
 *  folder inside it is accepted (the browser's own `resolve` says whether it is). Connects the drive first if this
 *  browser has not yet; that pick then only connects (a second dialog straight after would need another click). */
export async function viewFolder(): Promise<File[] | null> {
  const p = picker();
  if (!p) return null;
  let root = await connectedRoot(true);
  if (!root) {
    const c = await connectDrive();
    if (!c) return null;
    return c.files ?? [];
  }
  let dir: DirHandle;
  try { dir = await p({ id: "labeller-inference", mode: "read", startIn: root }); }
  catch (e) { if ((e as DOMException).name === "AbortError") return []; throw e; }
  const rel = await root.resolve(dir);
  if (!rel) throw new Error(`"${dir.name}" is not in data\\inference: only folders in ${INFERENCE_PATH} can be opened`);
  if (!rel.length) throw new Error("That is data\\inference itself: choose one map folder inside it");
  return filesUnder(dir);
}

/** Where the browser cannot say where a folder is (Firefox's file dialog, a drop from the file manager), only folders
 *  named like data/inference's map folders are taken. Returns the reason for refusing, or null. */
export function refuseOutsideInference(files: File[], pathOf: (f: File) => string): string | null {
  const tops = [...new Set(files.map((f) => pathOf(f).split("/")[0] ?? ""))];
  const bad = tops.filter((t) => !isMapFolder(t));
  return bad.length ? `${bad.join(", ")}: only map folders from data\\inference (engine_… or nature4_…) can be opened` : null;
}
