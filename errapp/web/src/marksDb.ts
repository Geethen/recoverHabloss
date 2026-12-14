// Marks live in IndexedDB (a mark can hold tens of thousands of cells; localStorage cannot), keyed by id with an
// index on the tile. Every call goes through ONE promise chain, so a read issued after a write sees it and
// writes land in the order they were made. `flush()` resolves when everything queued so far is on disk.
import type { Mark } from "./marks";

const NAME = "errapp", STORE = "marks";
let dbp: Promise<IDBDatabase> | null = null;
let chain: Promise<unknown> = Promise.resolve();
let pending = 0;
export const dbState = { error: "" };

function open(): Promise<IDBDatabase> {
  if (!dbp) dbp = new Promise((res, rej) => {
    const r = indexedDB.open(NAME, 1);
    r.onupgradeneeded = () => {
      const s = r.result.createObjectStore(STORE, { keyPath: "id" });
      s.createIndex("tile", "tile_id");
    };
    r.onsuccess = () => {
      // another tab (or a test) deleting the database must not hang on our open connection
      r.result.onversionchange = () => { r.result.close(); dbp = null; };
      res(r.result);
    };
    r.onerror = () => rej(r.error);
  });
  return dbp;
}
const done = (tx: IDBTransaction) => new Promise<void>((res, rej) => { tx.oncomplete = () => res(); tx.onabort = () => rej(tx.error); tx.onerror = () => rej(tx.error); });
const req = <T>(r: IDBRequest<T>) => new Promise<T>((res, rej) => { r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });

function run<T>(fn: (db: IDBDatabase) => Promise<T>): Promise<T> {
  pending++;
  const p = chain.then(open).then(fn);
  chain = p.then(() => { pending--; }, (e) => { pending--; dbState.error = String(e); });
  return p;
}
export const flush = () => chain.then(() => undefined);
export const pendingWrites = () => pending;

export const putMarks = (ms: Mark[]) => run(async (db) => {
  const tx = db.transaction(STORE, "readwrite");
  ms.forEach((m) => tx.objectStore(STORE).put(m));
  await done(tx);
});
export const putMark = (m: Mark) => putMarks([m]);
export const deleteMark = (id: string) => run(async (db) => {
  const tx = db.transaction(STORE, "readwrite");
  tx.objectStore(STORE).delete(id);
  await done(tx);
});
export const marksOfTile = (tile: string) => run(async (db) =>
  (await req(db.transaction(STORE).objectStore(STORE).index("tile").getAll(IDBKeyRange.only(tile)))) as Mark[]);
export const allMarks = () => run(async (db) => (await req(db.transaction(STORE).objectStore(STORE).getAll())) as Mark[]);
/** (mark id -> tile id) without loading a single cell array: a key cursor over the tile index */
export const markIndex = () => run((db) => new Promise<Map<string, string>>((res, rej) => {
  const out = new Map<string, string>();
  const c = db.transaction(STORE).objectStore(STORE).index("tile").openKeyCursor();
  c.onsuccess = () => { const cur = c.result; if (cur) { out.set(String(cur.primaryKey), String(cur.key)); cur.continue(); } else res(out); };
  c.onerror = () => rej(c.error);
}));
export const clearAll = () => run(async (db) => { const tx = db.transaction(STORE, "readwrite"); tx.objectStore(STORE).clear(); await done(tx); });
