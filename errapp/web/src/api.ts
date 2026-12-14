// All requests go through /api (Vite proxies it to the Python tile server: no CORS).
export const API = "/api";

export interface TileInfo {
  id: string;
  zone: string;
  epsg: number;
  bounds_lonlat: [number, number, number, number];
  /** (xmin, ymin, xmax, ymax) in the tile's own UTM CRS (EPSG `epsg`): the exact frame. */
  bounds_utm: [number, number, number, number];
  /** north-up affine (a, b, c, d, e, f) = (10, 0, xmin, 0, -10, ymax) */
  transform_north_up: [number, number, number, number, number, number];
  /** SW, NW, NE, SE as [lon, lat] (informational; geometry is exact via geo.ts, not these) */
  corners_lonlat: [number, number][];
  status: string;
}
export interface QueueEntry { patch_id: string; tile: string }
export interface QueueResp { patches: { patch_id: string; bbox: number[]; tiles: TileInfo[] }[]; entries: QueueEntry[] }
export interface Legend {
  model: string;
  /** /legend carries these from the server's next restart on; before that they come from /health */
  model_sha256?: string;
  precision?: string;
  nine: { codes: Record<string, string>; colors: Record<string, number[]> };
  four: { codes: Record<string, string>; colors: Record<string, number[]> };
}

export async function getJSON<T>(path: string, signal?: AbortSignal): Promise<T> {
  const r = await fetch(API + path, { signal });
  if (!r.ok) throw new Error(`${path}: ${r.status} ${await r.text()}`);
  return r.json();
}
export interface Health { ok: boolean; model_sha256: string; precision: string }
