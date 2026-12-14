// Choosing map folders on the project drive. Two browser routes, because a page cannot open a path by itself:
//
//  * Chromium (Chrome, Edge): the File System Access API. Its prompt asks to let the site VIEW files -- nothing
//    leaves the machine, and the old folder input's "Upload N files to this site?" said the opposite. The handle
//    is kept in IndexedDB, so once data\inference has been granted, every quick-select folder opens from it in one
//    click (the browser may ask to confirm "view files" again after a restart), with no dialog and no listing of
//    the whole tree.
//  * Firefox: no such API. The folder input is used, and a quick-select copies the folder's path so it can be
//    pasted into the dialog's address bar.
//
// Either way the files are read where they are; the result is a list of Files with their paths kept
// (layers/local-mosaic.ts `setRelativePath`), which patchmap/local.ts and layers/local-mosaic.ts sort into runs
// and mosaics.
import { setRelativePath } from "../layers/local-mosaic.js";

/** Where the maps live, as a labeller on Windows sees the project drive. */
export const INFERENCE_PATH = "P:\\155069_habloss\\Geethen\\recoverHabloss\\data\\inference";
/** The folder the stored handle is expected to be: data\inference. */
const ROOT_NAME = "inference";

export interface QuickFolder { folder: string; label: string; note: string; missing?: boolean }
/** The quick selections: the two country maps and the 100 patch maps of the model that made them, and the
 *  first model's patch maps for comparison. */
export const QUICK_FOLDERS: QuickFolder[] = [
  { folder: "engine_norway_XPc2rNo_c2", label: "Norway country map", note: "XPc2rNo_c2, the current model" },
  { folder: "engine_za_XPc2rNo_c2", label: "South Africa country map", note: "XPc2rNo_c2, the current model" },
  { folder: "nature4_20261211_014612_20261118b_XPc2rNo_c2_s0", label: "100 patches, current model", note: "XPc2rNo_c2, the model of the country maps" },
  { folder: "nature4_20261120_000419_20261118b_H_p13a05_s0", label: "100 patches, first model", note: "H_p13a05; not on the drive at the moment", missing: true },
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

async function readable(h: DirHandle): Promise<boolean> {
  if ((await h.queryPermission({ mode: "read" })) === "granted") return true;
  return (await h.requestPermission({ mode: "read" })) === "granted";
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

/** Ask for a folder (Chromium route). A pick of data\inference is remembered for the quick selections. */
export async function viewFolder(): Promise<File[] | null> {
  const p = picker();
  if (!p) return null;
  let dir: DirHandle;
  try { dir = await p({ id: "labeller-maps", mode: "read", startIn: (await loadRoot()) ?? "documents" }); }
  catch (e) { if ((e as DOMException).name === "AbortError") return []; throw e; }
  if (dir.name === ROOT_NAME) await saveRoot(dir);
  return filesUnder(dir);
}

/** Open one quick-select folder. Chromium: from the stored data\inference handle, asking for it once if there is
 *  none (a pick of the folder itself also works). Returns null where the browser has no folder API (Firefox). */
export async function openQuick(q: QuickFolder): Promise<File[] | null> {
  const p = picker();
  if (!p) return null;
  let root = await loadRoot();
  if (root && !(await readable(root))) root = undefined;
  if (!root) {
    let dir: DirHandle;
    try { dir = await p({ id: "labeller-maps", mode: "read", startIn: "documents" }); }
    catch (e) { if ((e as DOMException).name === "AbortError") return []; throw e; }
    if (dir.name === q.folder) return filesUnder(dir);
    if (dir.name !== ROOT_NAME) throw new Error(`pick the data\\inference folder (or ${q.folder} itself); "${dir.name}" is neither`);
    await saveRoot(dir);
    root = dir;
  }
  let sub: DirHandle;
  try { sub = (await root.getDirectoryHandle(q.folder)) as DirHandle; }
  catch { throw new Error(`${q.folder} is not in ${INFERENCE_PATH}`); }
  return filesUnder(sub);
}
