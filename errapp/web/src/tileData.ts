import { fromArrayBuffer } from "geotiff";
import { API } from "./api";

export interface TileData { id: string; w: number; h: number; bands: Uint8Array[] }

const cache = new Map<string, TileData>();   // ~11 MB each; keep the last few
const MAX = 4;

/** Fetch the tile COG (the request blocks until the server has inferred it) and decode all
 * 11 uint8 bands: 1 nine-class, 2 four-class, 3-11 nine-class posterior x 250. */
export async function loadTile(id: string, signal?: AbortSignal): Promise<TileData> {
  const hit = cache.get(id);
  if (hit) { cache.delete(id); cache.set(id, hit); return hit; }
  const r = await fetch(`${API}/tile/${id}`, { signal });
  if (!r.ok) throw new Error(`tile ${id}: ${r.status} ${await r.text()}`);
  const tiff = await fromArrayBuffer(await r.arrayBuffer());
  const img = await tiff.getImage();
  const rs = (await img.readRasters({ interleave: false })) as unknown as Uint8Array[];
  const td: TileData = { id, w: img.getWidth(), h: img.getHeight(), bands: Array.from(rs) };
  cache.set(id, td);
  while (cache.size > MAX) cache.delete(cache.keys().next().value!);
  return td;
}

/** Ask the server to infer a tile (so it is cached when we get there) without keeping the bytes. */
export function warm(id: string) {
  fetch(`${API}/tile/${id}`).then((r) => r.body?.cancel()).catch(() => {});
}
