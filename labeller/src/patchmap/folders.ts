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
// Chrome on Linux takes the Chromium route like Chrome on Windows. What differs is only what the user is told: the
// share is mounted at LINUX_MOUNT (/data/P-Prosjekter2), paths are written with "/", and the GTK dialog opens in the
// home folder, so connecting copies the data/inference path for its location bar (Ctrl+L).
//
// Every request to the share is a round trip, and a 650-file run folder over a VPN spent most of its opening time
// waiting on them one after another. Now a folder opens as its listing only: files are fetched when first read
// (filecache.ts, which also keeps the folder's index and the files read across sessions), and what must be read is
// read MAX_PARALLEL at a time.
//
// Either way the files are read where they are; the result is a list of Files with their paths kept
// (layers/local-mosaic.ts `setRelativePath`), which patchmap/local.ts and layers/local-mosaic.ts sort into runs
// and mosaics.
import { setRelativePath } from "../layers/local-mosaic.js";
import { lazyFile } from "./filecache.js";

/** Where the maps live, as a labeller on Windows sees the project drive. */
export const INFERENCE_PATH = "P:\\155069_habloss\\Geethen\\recoverHabloss\\data\\inference";
/** The same folders below the drive, which is all that is the same on every machine: on Linux the share is mounted
 *  somewhere else (/data/P-Prosjekter2 here), and a browser never sees full paths anyway. */
export const INFERENCE_CHAIN = ["155069_habloss", "Geethen", "recoverHabloss", "data", "inference"];
/** Where the share is mounted on the project's Linux machines (P: on Windows). */
export const LINUX_MOUNT = "/data/P-Prosjekter2";
const isWindows = (): boolean => /^win/i.test(navigator.platform) || /Windows/.test(navigator.userAgent);
/** data/inference as this machine writes it: P:\...\data\inference on Windows, /data/P-Prosjekter2/.../data/inference elsewhere. */
export function inferencePath(): string {
  return isWindows() ? INFERENCE_PATH : `${LINUX_MOUNT}/${INFERENCE_CHAIN.join("/")}`;
}
/** "data\inference" or "data/inference", for messages. */
export const inferenceName = (): string => (isWindows() ? "data\\inference" : "data/inference");
/** The project drive as the user knows it on this machine. */
export const driveName = (): string => (isWindows() ? "the P drive" : `the project drive (${LINUX_MOUNT})`);
/** The path of a folder in data/inference, written for this machine (for a file dialog's address bar). */
export function folderPath(folder: string): string {
  return isWindows() ? `${INFERENCE_PATH}\\${folder}` : `${inferencePath()}/${folder}`;
}

/** Up to MAX_PARALLEL calls of `f` in flight at once over `items`; results in input order. */
export const MAX_PARALLEL = 32;
export async function mapLimit<T, R>(items: readonly T[], f: (t: T) => Promise<R>, limit = MAX_PARALLEL): Promise<R[]> {
  const out = new Array<R>(items.length);
  let next = 0;
  const worker = async () => { while (next < items.length) { const i = next++; out[i] = await f(items[i]!); } };
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, worker));
  return out;
}

export interface QuickFolder { folder: string; label: string; note: string; missing?: boolean }
/** The quick selections: the round-two random patches, one set of 100 per labeller (first: they are the labelling
 *  priority), the two country maps and the 100 patch maps of the model that made them, and the first model's patch
 *  maps for comparison. */
export const QUICK_FOLDERS: QuickFolder[] = [
  { folder: "nature4_20261215_patches_r2_XPc2rNo_c2_s0_set1", label: "Round two, set 1", note: "100 patches for labeller 1, current model (XPc2rNo_c2)" },
  { folder: "nature4_20261215_patches_r2_XPc2rNo_c2_s0_set2", label: "Round two, set 2", note: "100 patches for labeller 2, current model (XPc2rNo_c2)" },
  { folder: "nature4_20261215_patches_r2_XPc2rNo_c2_s0_set3", label: "Round two, set 3", note: "100 patches for labeller 3, current model (XPc2rNo_c2)" },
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

/** Every file under a directory handle, its path starting with the directory's own name (as a folder input's). The
 *  listing is one request per folder (subfolders side by side), and nothing more: the files are lazy stand-ins
 *  (filecache.ts), each fetched from the share only when its contents are first read. */
async function filesUnder(dir: DirHandle, prefix = dir.name): Promise<File[]> {
  const files: File[] = [];
  const walk = async (d: DirHandle, pre: string): Promise<void> => {
    const subs: Promise<void>[] = [];
    for await (const h of d.values()) {
      if (h.kind === "file") { const f = lazyFile(h as FileSystemFileHandle); setRelativePath(f, `${pre}/${h.name}`); files.push(f); }
      else subs.push(walk(h as DirHandle, `${pre}/${h.name}`));
    }
    await Promise.all(subs);
  };
  await walk(dir, prefix);
  return files;
}

const same = (a: string, b: string) => a.toLowerCase() === b.toLowerCase(); // the share is case-insensitive
async function child(dir: DirHandle, name: string): Promise<DirHandle | null> {
  try { return (await dir.getDirectoryHandle(name)) as DirHandle; } catch { /* try case-insensitively */ }
  for await (const h of dir.values()) if (h.kind === "directory" && same(h.name, name)) return h as DirHandle;
  return null;
}
/** data/inference from any folder on its path: the drive root or mount, 155069_habloss, ..., inference itself.
 *  The part above 155069_habloss differs between Windows (P:\) and Linux (/data/P-Prosjekter2) and is never
 *  looked at, except that /data itself (the mount's parent on Linux) is also accepted. Null if the folder is not on
 *  the path. */
async function inferenceFrom(dir: DirHandle): Promise<DirHandle | null> {
  const down = async (from: DirHandle, names: string[]): Promise<DirHandle | null> => {
    let cur: DirHandle | null = from;
    for (const name of names) { cur = await child(cur, name); if (!cur) return null; }
    return cur;
  };
  // a folder on the chain ("data" is on it twice over: /data and recoverHabloss/data, so each reading is tried)
  const at = INFERENCE_CHAIN.findIndex((n) => same(n, dir.name));
  if (at >= 0) { const r = await down(dir, INFERENCE_CHAIN.slice(at + 1)); if (r) return r; }
  // the drive root or mount, then the mount's parent (/data on Linux)
  return (await down(dir, INFERENCE_CHAIN)) ?? (await down(dir, [LINUX_MOUNT.split("/").pop()!, ...INFERENCE_CHAIN]));
}
const isMapFolder = (name: string) => /^(engine_|nature4_)/i.test(name);

/** The remembered data/inference folder, if this browser has it and may still read it. With `ask`, a browser that
 *  forgot the grant after a restart asks "view files?" again (needs a click). A handle that no longer answers (the
 *  share unmounted, the folder moved) counts as not connected. */
export async function connectedRoot(ask = false): Promise<DirHandle | null> {
  const root = await loadRoot();
  try { return root && (await readable(root, ask)) ? root : null; } catch { return null; }
}
/** True when this browser remembers data/inference but must be allowed to view it again (after a restart): one
 *  click on "Allow again" (`connectedRoot(true)`), no dialog. */
export async function rememberedButAsleep(): Promise<boolean> {
  const root = await loadRoot();
  try { return !!root && (await root.queryPermission({ mode: "read" })) === "prompt"; } catch { return false; }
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
  throw new Error(`"${dir.name}" is not on the way to ${inferencePath()}: choose the ${inferenceName()} folder`);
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
  if (!sub) throw new Error(`${folder} is not in ${inferenceName()}`);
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
  if (!rel) throw new Error(`"${dir.name}" is not in ${inferenceName()}: only folders in ${inferencePath()} can be opened`);
  if (!rel.length) throw new Error(`That is ${inferenceName()} itself: choose one map folder inside it`);
  return filesUnder(dir);
}

/** Where the browser cannot say where a folder is (Firefox's file dialog, a drop from the file manager), only folders
 *  named like data/inference's map folders are taken. Returns the reason for refusing, or null. */
export function refuseOutsideInference(files: File[], pathOf: (f: File) => string): string | null {
  const tops = [...new Set(files.map((f) => pathOf(f).split("/")[0] ?? ""))];
  const bad = tops.filter((t) => !isMapFolder(t));
  return bad.length ? `${bad.join(", ")}: only map folders from ${inferenceName()} (engine_… or nature4_…) can be opened` : null;
}
