// Marks: sets of 10 m cells on the ACTIVE tile's UTM lattice. Pure (no DOM, no React), so node can test it
// against shapely / pyproj (tests/test_errapp_marks.py). Every tool ends as a sorted set of cell indices
// (row * 1024 + col); a mark never spans two tiles.
import { fromUTM, pixelToLonLat, RES, SIZE, toUTM, type LonLat, type TileGeo } from "./geo";
import { ERROR_TYPES, errorType, majorityType, type ErrorType } from "./errorTypes";

export type Tool = "polygon" | "brush";
export const NODATA = 255;
export interface ModelInfo { name: string; sha256: string; precision: string; names9: string[]; names4: string[] }
export interface Mark {
  id: string; tile_id: string; patch_id: string; epsg: number;
  /** (xmin, ymin, xmax, ymax) of the tile: with col/row it gives every cell's exact UTM centre */
  bounds_utm: [number, number, number, number];
  tool: Tool; label: string; created_at: string;
  /** the user's mark-level error type; null = the majority of the cells */
  override: ErrorType | null;
  /** sorted cell indices, row * 1024 + col */
  cells: Uint32Array;
  /** per-cell snapshot taken at creation: model nine-class code, four-class code, posterior x 250 (9 per cell) */
  m9: Uint8Array; m4: Uint8Array; p9: Uint8Array;
  /** per-cell index into ERROR_TYPES, from names9[m9] against `label` */
  et: Uint8Array;
  model: ModelInfo;
}

export const cellIdx = (col: number, row: number) => row * SIZE + col;
export const colOf = (i: number) => i & (SIZE - 1);
export const rowOf = (i: number) => i >> 10;
export const inTile = (col: number, row: number) => col >= 0 && col < SIZE && row >= 0 && row < SIZE;

export function sortedUnique(arr: ArrayLike<number>): Uint32Array {
  const a = Uint32Array.from(arr as ArrayLike<number>);
  a.sort();
  let n = 0;
  for (let i = 0; i < a.length; i++) if (i === 0 || a[i] !== a[i - 1]) a[n++] = a[i];
  return a.slice(0, n);
}
/** index of `v` in a sorted array, or -1 */
export function find(a: Uint32Array, v: number): number {
  let lo = 0, hi = a.length - 1;
  while (lo <= hi) { const mid = (lo + hi) >> 1; if (a[mid] === v) return mid; if (a[mid] < v) lo = mid + 1; else hi = mid - 1; }
  return -1;
}

// ---------------------------------------------------------------- tools -> cells
/** Cells whose CENTRES lie in the polygon (even-odd), exactly in the tile's UTM grid: the lon/lat vertices are
 * projected into the tile's CRS and tested in cell units, where a cell centre is (col + .5, row + .5). */
export function cellsInPolygon(t: TileGeo, verts: LonLat[]): Uint32Array {
  const px = new Float64Array(verts.length), py = new Float64Array(verts.length);
  verts.forEach(([lon, lat], k) => {
    const [x, y] = toUTM(t, lon, lat);
    px[k] = (x - t.bounds_utm[0]) / RES; py[k] = (t.bounds_utm[3] - y) / RES;
  });
  return cellsInPixelPolygon(px, py);
}
export function cellsInPixelPolygon(px: ArrayLike<number>, py: ArrayLike<number>): Uint32Array {
  const n = px.length, out: number[] = [];
  if (n < 3) return new Uint32Array(0);
  let y0 = Infinity, y1 = -Infinity;
  for (let k = 0; k < n; k++) { y0 = Math.min(y0, py[k]); y1 = Math.max(y1, py[k]); }
  const r0 = Math.max(0, Math.ceil(y0 - 0.5)), r1 = Math.min(SIZE - 1, Math.floor(y1 - 0.5));
  for (let r = r0; r <= r1; r++) {
    const yc = r + 0.5, xs: number[] = [];
    for (let i = 0, j = n - 1; i < n; j = i++) {
      if ((py[i] <= yc) !== (py[j] <= yc)) xs.push(px[i] + ((yc - py[i]) * (px[j] - px[i])) / (py[j] - py[i]));
    }
    xs.sort((a, b) => a - b);
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const c0 = Math.max(0, Math.ceil(xs[k] - 0.5)), c1 = Math.min(SIZE - 1, Math.ceil(xs[k + 1] - 0.5) - 1);
      for (let c = c0; c <= c1; c++) out.push(cellIdx(c, r));
    }
  }
  return Uint32Array.from(out);       // row-major scan: already sorted
}

/** brush radius 0..3 cells: a disk of dc^2 + dr^2 <= r^2 + r  (1 cell, 3x3, 21 cells, 37 cells) */
export function brushOffsets(r: number): [number, number][] {
  const out: [number, number][] = [];
  for (let dr = -r; dr <= r; dr++) for (let dc = -r; dc <= r; dc++) if (dc * dc + dr * dr <= r * r + r) out.push([dc, dr]);
  return out;
}
export function brushCells(col: number, row: number, r: number): number[] {
  const out: number[] = [];
  for (const [dc, dr] of brushOffsets(r)) if (inTile(col + dc, row + dr)) out.push(cellIdx(col + dc, row + dr));
  return out;
}
/** the cells on the line between two cells (Bresenham), ends included; the ends may lie outside the tile */
export function lineCells(c0: number, r0: number, c1: number, r1: number): [number, number][] {
  const out: [number, number][] = [];
  let dx = Math.abs(c1 - c0), dy = -Math.abs(r1 - r0);
  const sx = c0 < c1 ? 1 : -1, sy = r0 < r1 ? 1 : -1;
  let err = dx + dy, c = c0, r = r0;
  for (let guard = 0; guard < 100000; guard++) {
    out.push([c, r]);
    if (c === c1 && r === r1) break;
    const e2 = 2 * err;
    if (e2 >= dy) { err += dy; c += sx; }
    if (e2 <= dx) { err += dx; r += sy; }
  }
  return out;
}

// ---------------------------------------------------------------- the mark
function snapshot(bands: Uint8Array[], w: number, idxs: ArrayLike<number>) {
  const keep: number[] = [];
  for (let k = 0; k < idxs.length; k++) { const i = idxs[k]; if (bands[0][i] !== NODATA) keep.push(i); }
  const n = keep.length;
  const cells = Uint32Array.from(keep), m9 = new Uint8Array(n), m4 = new Uint8Array(n), p9 = new Uint8Array(9 * n);
  for (let k = 0; k < n; k++) {
    const i = keep[k];
    m9[k] = bands[0][i]; m4[k] = bands[1][i];
    for (let c = 0; c < 9; c++) p9[9 * k + c] = bands[2 + c][i];
  }
  void w;
  return { cells, m9, m4, p9, skipped: idxs.length - n };
}
export function errorTypesOf(names9: string[], m9: Uint8Array, label: string): Uint8Array {
  const lut = new Uint8Array(256).fill(255);
  names9.forEach((n, k) => { lut[k] = ERROR_TYPES.indexOf(errorType(n, label)); });
  const et = new Uint8Array(m9.length);
  for (let k = 0; k < m9.length; k++) et[k] = lut[m9[k]];
  return et;
}
export function typeCounts(m: Pick<Mark, "et">): number[] {
  const c = [0, 0, 0, 0, 0];
  for (let k = 0; k < m.et.length; k++) if (m.et[k] < 5) c[m.et[k]]++;
  return c;
}
export const majorityOf = (m: Pick<Mark, "et">): ErrorType => majorityType(typeCounts(m));
export const effectiveType = (m: Pick<Mark, "et" | "override">): ErrorType => m.override ?? majorityOf(m);

export interface NewMark {
  tile: TileGeo & { id: string }; patch_id: string; tool: Tool; label: string; model: ModelInfo;
  bands: Uint8Array[]; w: number; idxs: ArrayLike<number>; id?: string; now?: Date;
}
let seq = 0;
export const newMarkId = () => `mk_${Date.now().toString(36)}${(seq++).toString(36)}${Math.random().toString(36).slice(2, 6)}`;

/** Snapshot the cells from the decoded tile NOW (the tile LRU evicts) and derive the per-cell error types.
 * Cells with no model output (255) cannot be scored and are left out; `skipped` says how many. */
export function buildMark(a: NewMark): { mark: Mark; skipped: number } {
  const s = snapshot(a.bands, a.w, sortedUnique(a.idxs));
  const mark: Mark = {
    id: a.id ?? newMarkId(), tile_id: a.tile.id, patch_id: a.patch_id, epsg: a.tile.epsg,
    bounds_utm: [...a.tile.bounds_utm] as Mark["bounds_utm"], tool: a.tool, label: a.label,
    created_at: (a.now ?? new Date()).toISOString(), override: null,
    cells: s.cells, m9: s.m9, m4: s.m4, p9: s.p9, et: errorTypesOf(a.model.names9, s.m9, a.label), model: a.model,
  };
  return { mark, skipped: s.skipped };
}

export function eraseCells(m: Mark, idxs: ArrayLike<number>): Mark | null {
  const drop = new Set<number>(Array.from(idxs));
  const keep: number[] = [];
  for (let k = 0; k < m.cells.length; k++) if (!drop.has(m.cells[k])) keep.push(k);
  if (keep.length === m.cells.length) return m;
  if (!keep.length) return null;
  const n = keep.length, cells = new Uint32Array(n), m9 = new Uint8Array(n), m4 = new Uint8Array(n), et = new Uint8Array(n), p9 = new Uint8Array(9 * n);
  keep.forEach((k, j) => { cells[j] = m.cells[k]; m9[j] = m.m9[k]; m4[j] = m.m4[k]; et[j] = m.et[k]; p9.set(m.p9.subarray(9 * k, 9 * k + 9), 9 * j); });
  return { ...m, cells, m9, m4, et, p9 };
}
/** add cells to a mark; the new cells are snapshotted from `bands` now, the old ones keep their stored snapshot */
export function addCells(m: Mark, idxs: ArrayLike<number>, bands: Uint8Array[], w: number): Mark {
  const add = sortedUnique(idxs);
  const fresh: number[] = [];
  for (const i of add) if (find(m.cells, i) < 0 && bands[0][i] !== NODATA) fresh.push(i);
  if (!fresh.length) return m;
  const s = snapshot(bands, w, fresh);
  const all = sortedUnique([...m.cells, ...s.cells]);
  const n = all.length, m9 = new Uint8Array(n), m4 = new Uint8Array(n), p9 = new Uint8Array(9 * n);
  for (let k = 0; k < n; k++) {
    const a = find(m.cells, all[k]);
    if (a >= 0) { m9[k] = m.m9[a]; m4[k] = m.m4[a]; p9.set(m.p9.subarray(9 * a, 9 * a + 9), 9 * k); }
    else { const b = find(s.cells, all[k]); m9[k] = s.m9[b]; m4[k] = s.m4[b]; p9.set(s.p9.subarray(9 * b, 9 * b + 9), 9 * k); }
  }
  return { ...m, cells: all, m9, m4, p9, et: errorTypesOf(m.model.names9, m9, m.label) };
}

// ---------------------------------------------------------------- the outline of a set of cells
export type Pt = [number, number];
export interface Poly { outer: Pt[]; holes: Pt[][] }
const W1 = SIZE + 1;
const STEP = [1, W1, -1, -W1];            // E, S, W, N  (screen coordinates, y down)
let bitmap: Uint8Array | null = null;

/** The exact outline of the union of cells, as rings of integer corner coordinates ((0,0) = the NW corner of
 * cell (0,0)). Directed boundary edges keep the cells on the right; at a corner where two cells touch only
 * diagonally the walk turns right, so they stay two separate rings. Straight runs are one segment. Outer rings
 * come out clockwise on screen (positive shoelace area), holes the other way. */
export function outlinePolys(cells: ArrayLike<number>): Poly[] {
  if (!bitmap) bitmap = new Uint8Array(SIZE * SIZE);
  const bm = bitmap;
  for (let k = 0; k < cells.length; k++) bm[cells[k]] = 1;
  const mask = new Map<number, number>();
  const add = (x: number, y: number, d: number) => { const v = y * W1 + x; mask.set(v, (mask.get(v) ?? 0) | (1 << d)); };
  const has = (c: number, r: number) => c >= 0 && c < SIZE && r >= 0 && r < SIZE && bm[r * SIZE + c] === 1;
  for (let k = 0; k < cells.length; k++) {
    const c = colOf(cells[k]), r = rowOf(cells[k]);
    if (!has(c, r - 1)) add(c, r, 0);
    if (!has(c + 1, r)) add(c + 1, r, 1);
    if (!has(c, r + 1)) add(c + 1, r + 1, 2);
    if (!has(c - 1, r)) add(c, r + 1, 3);
  }
  for (let k = 0; k < cells.length; k++) bm[cells[k]] = 0;
  const rings: { pts: Pt[]; area: number }[] = [];
  for (const start of mask.keys()) {
    while ((mask.get(start) ?? 0) !== 0) {
      const m0 = mask.get(start)!;
      const d0 = [0, 1, 2, 3].find((d) => (m0 >> d) & 1)!;
      const seq: [number, number][] = [];
      let v = start, d = d0;
      for (let guard = 0; guard < 4 * SIZE * SIZE; guard++) {
        seq.push([v, d]);
        const w = v + STEP[d];
        const m = mask.get(w) ?? 0;
        const nd = [(d + 1) & 3, d, (d + 3) & 3].find((e) => (m >> e) & 1);
        if (nd === undefined) throw new Error("outline: open boundary");
        if (w === start && nd === d0) break;
        v = w; d = nd;
      }
      for (const [vv, dd] of seq) mask.set(vv, mask.get(vv)! & ~(1 << dd));
      const pts: Pt[] = [];
      for (let k = 0; k < seq.length; k++) {
        const prev = seq[(k + seq.length - 1) % seq.length][1];
        if (prev !== seq[k][1]) pts.push([seq[k][0] % W1, Math.floor(seq[k][0] / W1)]);
      }
      let a = 0;
      for (let k = 0; k < pts.length; k++) { const p = pts[k], q = pts[(k + 1) % pts.length]; a += p[0] * q[1] - q[0] * p[1]; }
      rings.push({ pts, area: a / 2 });
    }
  }
  const outers = rings.filter((r) => r.area > 0).map((r) => ({ outer: r.pts, holes: [] as Pt[][], area: r.area }));
  for (const h of rings.filter((r) => r.area < 0)) {
    // a point that is on no other ring: the midpoint of the hole's first edge, nudged into the hole's own side
    const a = h.pts[0], b = h.pts[1 % h.pts.length], mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
    let host: (typeof outers)[number] | null = null;
    for (const o of outers) if ((!host || o.area < host.area) && pointInRing(mx, my, o.outer)) host = o;
    if (host) host.holes.push(h.pts);
  }
  return outers.map(({ outer, holes }) => ({ outer, holes }));
}
function pointInRing(x: number, y: number, ring: Pt[]): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i], [xj, yj] = ring[j];
    if ((yi > y) !== (yj > y) && x < xi + ((y - yi) * (xj - xi)) / (yj - yi)) inside = !inside;
  }
  return inside;
}
/** the ring as closed lon/lat, projected exactly vertex by vertex; edges longer than `maxSeg` cells are split
 * so a long straight UTM edge is not drawn as one lon/lat chord */
export function projectRing(t: TileGeo, ring: Pt[], maxSeg = 64): LonLat[] {
  const out: LonLat[] = [];
  for (let k = 0; k < ring.length; k++) {
    const [x0, y0] = ring[k], [x1, y1] = ring[(k + 1) % ring.length];
    const n = Math.max(1, Math.ceil(Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0)) / maxSeg));
    for (let s = 0; s < n; s++) out.push(pixelToLonLat(t, x0 + ((x1 - x0) * s) / n, y0 + ((y1 - y0) * s) / n));
  }
  out.push(out[0]);
  return out;
}
export const projectPoly = (t: TileGeo, p: Poly, maxSeg = 64): LonLat[][] => [projectRing(t, p.outer, maxSeg), ...p.holes.map((h) => projectRing(t, h, maxSeg))];

export function cellBounds(cells: ArrayLike<number>): { c0: number; r0: number; c1: number; r1: number } {
  let c0 = SIZE, r0 = SIZE, c1 = -1, r1 = -1;
  for (let k = 0; k < cells.length; k++) {
    const c = colOf(cells[k]), r = rowOf(cells[k]);
    if (c < c0) c0 = c; if (c > c1) c1 = c; if (r < r0) r0 = r; if (r > r1) r1 = r;
  }
  return { c0, r0, c1, r1 };
}

// ---------------------------------------------------------------- export
export const P9 = Array.from({ length: 9 }, (_, k) => `p9_${k}`);
export const CSV_COLUMNS = ["mark_id", "tile_id", "patch_id", "epsg", "col", "row", "x", "y", "lon", "lat", "label", "model9", "model4",
  ...P9, "error_type", "mark_error_type", "mark_error_type_override", "tool", "created_at", "model", "model_sha256", "precision",
  "label_code", "model9_name", "model4_name"];

const q = (s: string) => (/[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s);
const num = (v: number, d: number) => v.toFixed(d);

export function cellsCsv(marks: Mark[]): string {
  const lines: string[] = [CSV_COLUMNS.join(",")];
  for (const m of marks) {
    const t: TileGeo = { epsg: m.epsg, bounds_utm: m.bounds_utm };
    const majority = majorityOf(m), codeOf = m.model.names9.indexOf(m.label);
    for (let k = 0; k < m.cells.length; k++) {
      const col = colOf(m.cells[k]), row = rowOf(m.cells[k]);
      const x = m.bounds_utm[0] + RES * (col + 0.5), y = m.bounds_utm[3] - RES * (row + 0.5);
      const [lon, lat] = fromUTM(t, x, y);
      const p = Array.from(m.p9.subarray(9 * k, 9 * k + 9), String);
      lines.push([q(m.id), q(m.tile_id), q(m.patch_id), m.epsg, col, row, num(x, 1), num(y, 1), num(lon, 8), num(lat, 8), q(m.label),
        m.m9[k], m.m4[k], ...p, ERROR_TYPES[m.et[k]], majority, m.override ?? "", m.tool, m.created_at,
        q(m.model.name), m.model.sha256, m.model.precision, codeOf, q(m.model.names9[m.m9[k]] ?? ""), q(m.model.names4[m.m4[k]] ?? "")].join(","));
    }
  }
  return lines.join("\n") + "\n";
}

/** the GeoJSON ring convention (RFC 7946): exterior counter-clockwise, holes clockwise, in lon/lat */
const ccw = (r: LonLat[]) => r.slice().reverse();
export function markPolygons(m: Mark, maxSeg = 128): LonLat[][][] {
  const t: TileGeo = { epsg: m.epsg, bounds_utm: m.bounds_utm };
  return outlinePolys(m.cells).map((p) => projectPoly(t, p, maxSeg).map(ccw));
}
export function polygonsGeoJSON(marks: Mark[], legend: { nine: string[]; four: string[] }): object {
  return {
    type: "FeatureCollection", name: "errapp_marks", crs: { type: "name", properties: { name: "urn:ogc:def:crs:OGC:1.3:CRS84" } },
    legend,
    features: marks.map((m) => {
      const polys = markPolygons(m), c = typeCounts(m);
      return {
        type: "Feature",
        geometry: polys.length === 1 ? { type: "Polygon", coordinates: polys[0] } : { type: "MultiPolygon", coordinates: polys },
        properties: {
          mark_id: m.id, tile_id: m.tile_id, patch_id: m.patch_id, epsg: m.epsg, label: m.label, n_cells: m.cells.length,
          area_m2: m.cells.length * RES * RES, mark_error_type: majorityOf(m), mark_error_type_override: m.override,
          effective_error_type: effectiveType(m), counts: Object.fromEntries(ERROR_TYPES.map((t, k) => [t, c[k]])),
          tool: m.tool, created_at: m.created_at, model: m.model.name, model_sha256: m.model.sha256, precision: m.model.precision,
        },
      };
    }),
  };
}

export interface TileStatusRow { tile_id: string; patch_id: string; status: string; seen_parts: number[] }
export function reviewJSON(a: { tiles: TileStatusRow[]; marks: Mark[]; legend: { nine: string[]; four: string[] }; model: { name: string; sha256: string; precision: string }; now?: Date }): object {
  const per = new Map<string, Mark[]>();
  for (const m of a.marks) per.set(m.tile_id, [...(per.get(m.tile_id) ?? []), m]);
  return {
    format: "errapp-review", version: 1, exported_at: (a.now ?? new Date()).toISOString(), model: a.model, legend: a.legend,
    note: "status 'done' with n_marks 0 means the tile was looked at and the map is right there",
    tiles: a.tiles.map((t) => ({ ...t, n_marks: per.get(t.tile_id)?.length ?? 0, n_cells: (per.get(t.tile_id) ?? []).reduce((s, m) => s + m.cells.length, 0) })),
    marks: a.marks.map((m) => ({
      mark_id: m.id, tile_id: m.tile_id, label: m.label, n_cells: m.cells.length, mark_error_type: majorityOf(m),
      mark_error_type_override: m.override, tool: m.tool, created_at: m.created_at,
    })),
  };
}

// ---------------------------------------------------------------- import
export function parseCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [], f = "", inq = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inq) {
      if (ch === '"') { if (text[i + 1] === '"') { f += '"'; i++; } else inq = false; } else f += ch;
    } else if (ch === '"') inq = true;
    else if (ch === ",") { row.push(f); f = ""; }
    else if (ch === "\n" || ch === "\r") { if (ch === "\r" && text[i + 1] === "\n") i++; row.push(f); f = ""; if (row.length > 1 || row[0] !== "") rows.push(row); row = []; }
    else f += ch;
  }
  if (f !== "" || row.length) { row.push(f); rows.push(row); }
  return rows;
}

/** Marks from a cells CSV this module wrote. Mark-level fields come from the first row of each mark_id; the
 * per-cell snapshot and error types are read back as written. `fallback` supplies the legend names the CSV
 * does not carry whole (a model with the same legend is assumed). */
export function marksFromCsv(text: string, fallback: { names9: string[]; names4: string[] }): { marks: Mark[]; warnings: string[] } {
  const rows = parseCsv(text), warnings: string[] = [];
  const head = rows.shift();
  if (!head) return { marks: [], warnings: ["empty file"] };
  const ix = Object.fromEntries(head.map((h, k) => [h, k]));
  const need = ["mark_id", "tile_id", "epsg", "col", "row", "x", "y", "label", "model9", "model4", "error_type", "tool", "created_at", ...P9];
  const miss = need.filter((n) => !(n in ix));
  if (miss.length) return { marks: [], warnings: [`not a cells file: missing ${miss.join(", ")}`] };
  const by = new Map<string, string[][]>();
  for (const r of rows) { const k = r[ix.mark_id]; by.set(k, [...(by.get(k) ?? []), r]); }
  const marks: Mark[] = [];
  for (const [id, rs] of by) {
    const r0 = rs[0], col0 = Number(r0[ix.col]), row0 = Number(r0[ix.row]);
    const bounds_utm: Mark["bounds_utm"] = [Number(r0[ix.x]) - RES * (col0 + 0.5), 0, 0, Number(r0[ix.y]) + RES * (row0 + 0.5)];
    bounds_utm[2] = bounds_utm[0] + SIZE * RES; bounds_utm[1] = bounds_utm[3] - SIZE * RES;
    const sorted = rs.map((r) => ({ i: cellIdx(Number(r[ix.col]), Number(r[ix.row])), r })).sort((a, b) => a.i - b.i);
    const n = sorted.length;
    const cells = new Uint32Array(n), m9 = new Uint8Array(n), m4 = new Uint8Array(n), et = new Uint8Array(n), p9 = new Uint8Array(9 * n);
    sorted.forEach(({ i, r }, k) => {
      cells[k] = i; m9[k] = Number(r[ix.model9]); m4[k] = Number(r[ix.model4]);
      et[k] = Math.max(0, ERROR_TYPES.indexOf(r[ix.error_type] as ErrorType));
      for (let c = 0; c < 9; c++) p9[9 * k + c] = Number(r[ix[`p9_${c}`]]);
    });
    const ov = r0[ix.mark_error_type_override] ?? "";
    marks.push({
      id, tile_id: r0[ix.tile_id], patch_id: r0[ix.patch_id] ?? "free", epsg: Number(r0[ix.epsg]), bounds_utm,
      tool: (r0[ix.tool] === "brush" ? "brush" : "polygon"), label: r0[ix.label], created_at: r0[ix.created_at],
      override: (ERROR_TYPES as readonly string[]).includes(ov) ? (ov as ErrorType) : null,
      cells, m9, m4, p9, et,
      model: { name: r0[ix.model] ?? "", sha256: r0[ix.model_sha256] ?? "", precision: r0[ix.precision] ?? "", names9: fallback.names9, names4: fallback.names4 },
    });
    if (!fallback.names9.includes(r0[ix.label])) warnings.push(`mark ${id}: label "${r0[ix.label]}" is not in the current legend`);
  }
  return { marks, warnings };
}
