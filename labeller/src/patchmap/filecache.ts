// Reading map folders fast. A map folder in data/inference is written once by an inference run and never changes
// afterwards, so what has been read from it once need not be read from the share again:
//
//  * lazy files (folder-API route): a folder opens as its list of names. Each file is fetched from the share
//    (`getFile`, one round trip) the first time its CONTENTS are read, not all of them up front -- a 300-patch run is
//    1,201 files, and the patch list needs none of them once the folder's index is cached.
//  * the folder index (each patch's bbox, EPSG and shape from its json sidecar) is kept in IndexedDB, keyed by the
//    folder's name and its list of file names and stamped with one sidecar's size and time: a folder opened again
//    reads no sidecars (a rewritten folder has a new stamp and is read anew).
//  * file bytes: a byte-capped LRU in memory (a request in flight is shared, so a prefetch and a pick of the same
//    patch read it once), over Cache Storage across sessions, keyed by path, size and modification time.
//  * prefetch: a background queue, PREFETCH_PARALLEL reads in flight, that the next request replaces. The patch
//    being opened never waits behind it: it reads directly (or joins a prefetch of the same file already on its way).
//
// The cache on disk is capped (DISK_CAP, oldest dropped first) and can be emptied from the folder chooser.

/** A picked file before it is fetched: a handle of the folder API, read on first use. */
export interface FileHandleLike { readonly name: string; getFile(): Promise<File> }
const HANDLES = new WeakMap<File, FileHandleLike>();
const REAL = new WeakMap<File, Promise<File>>();

/** A stand-in File for a handle: its name is right, its contents are empty until `realFile`. Anything that reads
 *  contents must go through `realFile` (or `fileBytes`, `fileText`). */
export function lazyFile(h: FileHandleLike): File {
  const f = new File([], h.name);
  HANDLES.set(f, h);
  return f;
}
export const isLazy = (f: File): boolean => HANDLES.has(f);
/** The readable File behind a picked one (itself, unless it is a lazy stand-in); fetched once. */
export function realFile(f: File): Promise<File> {
  const h = HANDLES.get(f);
  if (!h) return Promise.resolve(f);
  let p = REAL.get(f);
  if (!p) {
    p = h.getFile();
    REAL.set(f, p);
    p.catch(() => REAL.delete(f));
  }
  return p;
}

// ---- bytes: memory LRU over Cache Storage ---------------------------------------------------------------------
export const MEM_CAP = 384 * 2 ** 20;
export const DISK_CAP = 1.5 * 2 ** 30;
const DISK = "labeller-map-files-v1";
const mem = new Map<string, { p: Promise<ArrayBuffer>; n: number }>();
let memBytes = 0;
function memGet(k: string): Promise<ArrayBuffer> | undefined {
  const e = mem.get(k);
  if (e) { mem.delete(k); mem.set(k, e); }                      // most recent last
  return e?.p;
}
function memPut(k: string, p: Promise<ArrayBuffer>): void {
  const e = { p, n: 0 };
  mem.set(k, e);
  p.then((b) => {
    if (mem.get(k) !== e) return;
    e.n = b.byteLength; memBytes += e.n;
    for (const [key, o] of mem) {                                  // oldest first; never one still in flight
      if (memBytes <= MEM_CAP) break;
      if (!o.n || o === e) continue;
      mem.delete(key); memBytes -= o.n;
    }
  }, () => { if (mem.get(k) === e) mem.delete(k); });
}

const ids = new WeakMap<File, number>();
let nextId = 0;
const idOf = (f: File) => { let i = ids.get(f); if (i === undefined) ids.set(f, (i = ++nextId)); return i; };
const diskUrl = (k: string) => `https://labeller-cache.invalid/${encodeURIComponent(k)}`;
const hasDisk = () => typeof caches !== "undefined";
async function diskGet(k: string): Promise<ArrayBuffer | null> {
  if (!hasDisk()) return null;
  try { const r = await (await caches.open(DISK)).match(diskUrl(k)); return r ? await r.arrayBuffer() : null; }
  catch { return null; }
}
let puts = 0, epoch = 0;
function diskPut(k: string, b: ArrayBuffer): void {
  if (!hasDisk()) return;
  const mine = epoch;
  void (async () => {
    let c: Cache | null = null;
    try {
      if (mine !== epoch) return;                                  // the cache was emptied since this read started
      c = await caches.open(DISK);
      await c.put(diskUrl(k), new Response(b));                    // the body is a copy: the caller keeps `b`
      if (++puts % 16 === 0) await pruneDisk(c);
    } catch (e) {
      // the browser's quota for this site is below DISK_CAP: make room, so the cache keeps working once full
      if (c && (e as DOMException)?.name === "QuotaExceededError") await pruneDisk(c, true).catch(() => undefined);
      /* else a private window: the share is still there */
    }
  })();
}
/** Over DISK_CAP (the whole origin's use, as the browser estimates it), or `force`d: drop the oldest quarter. */
async function pruneDisk(c: Cache, force = false): Promise<void> {
  const est = force ? null : await navigator.storage?.estimate?.();
  if (!force && (!est?.usage || est.usage <= DISK_CAP)) return;
  const keys = await c.keys();                                     // insertion order: oldest first
  await Promise.all(keys.slice(0, Math.ceil(keys.length / 4)).map((k) => c.delete(k)));
}
/** Empty the cache of map files on this computer (and in memory). */
export async function clearFileCache(): Promise<void> {
  stopPrefetch();                                                  // or the queue fills it again straight away
  epoch++;
  mem.clear(); memBytes = 0;
  if (hasDisk()) await caches.delete(DISK).catch(() => false);
  await idb("readwrite", (s) => s.clear()).catch(() => undefined);
}

/** The bytes of a picked file. `path` names it on disk (run/file): the cache key is path, size and time, so a file
 *  rewritten under the same name is read anew. Callers must not detach the buffer (it is shared). */
export function fileBytes(f: File, path: string): Promise<ArrayBuffer> {
  const k = `f${idOf(f)}`;
  const hit = memGet(k);
  if (hit) return hit;
  const p = (async () => {
    const real = await realFile(f);
    const dk = `${path}|${real.size}|${real.lastModified}`;
    const d = await diskGet(dk);
    if (d) return d;
    const b = await real.arrayBuffer();
    diskPut(dk, b);
    return b;
  })();
  memPut(k, p);
  return p;
}
/** The bytes at a URL (the dev server's /maps/), kept in the same memory LRU. */
export function urlBytes(url: string): Promise<ArrayBuffer> {
  const k = `u${url}`;
  const hit = memGet(k);
  if (hit) return hit;
  const p = fetch(url).then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.arrayBuffer(); });
  memPut(k, p);
  return p;
}

// ---- background prefetch ---------------------------------------------------------------------------------------
export const PREFETCH_PARALLEL = 4;
let generation = 0;
/** Run `tasks` in order in the background, PREFETCH_PARALLEL at a time. A later call replaces the queue: tasks not yet
 *  started are dropped (those running finish). Failures are ignored (the pick that needs the file reports it). */
export function prefetch(tasks: (() => Promise<unknown>)[]): void {
  const mine = ++generation;
  let next = 0;
  const worker = async () => {
    while (generation === mine && next < tasks.length) {
      const t = tasks[next++]!;
      try { await t(); } catch { /* reported when picked */ }
    }
  };
  for (let i = 0; i < Math.min(PREFETCH_PARALLEL, tasks.length); i++) void worker();
}
export const stopPrefetch = (): void => { generation++; };

// ---- the folder index ------------------------------------------------------------------------------------------
const DB = "labeller-cache", STORE = "index";
function idb<T>(mode: IDBTransactionMode, f: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  return new Promise((ok, bad) => {
    const open = indexedDB.open(DB, 1);
    open.onupgradeneeded = () => open.result.createObjectStore(STORE);
    open.onerror = () => bad(open.error);
    open.onsuccess = () => {
      const tx = open.result.transaction(STORE, mode), r = f(tx.objectStore(STORE));
      r.onsuccess = () => ok(r.result); r.onerror = () => bad(r.error);
      tx.oncomplete = () => open.result.close();
    };
  });
}
/** A folder's identity for the index cache: its file names (count and a hash) and one file's size and time. */
export async function folderStamp(names: string[], probe: File | undefined): Promise<string> {
  let h = 0x811c9dc5;                                               // FNV-1a over the sorted names
  for (const n of [...names].sort()) for (let i = 0; i <= n.length; i++) {
    h ^= i < n.length ? n.charCodeAt(i) : 10;
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  const r = probe ? await realFile(probe) : null;
  return `${names.length}:${h.toString(16)}:${r ? `${r.size}@${r.lastModified}` : "-"}`;
}
export async function cachedIndex<T>(folder: string, stamp: string): Promise<T | null> {
  const v = await idb<{ stamp: string; data: T } | undefined>("readonly", (s) => s.get(folder) as IDBRequest<{ stamp: string; data: T } | undefined>)
    .catch(() => undefined);
  return v && v.stamp === stamp ? v.data : null;
}
export function storeIndex<T>(folder: string, stamp: string, data: T): void {
  void idb("readwrite", (s) => s.put({ stamp, data }, folder)).catch(() => undefined);
}
