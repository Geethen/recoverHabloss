// A polygon label's cells: the 10 m cells whose CENTRES lie inside the ring, on the UTM lattice of the
// polygon's centroid's zone.
//
// The scan is errapp/web/src/marks.ts `cellsInPixelPolygon` (tested against shapely by
// tests/test_errapp_marks.py), with two changes and no other:
//   * errapp clamps to its 1024 x 1024 tile (`SIZE`); a label here has no tile, so the lattice is
//     ABSOLUTE (cell index = floor(metres / 10), the same lattice `s2Cell` and the deployed raster use)
//     and a result is a list of RUNS [row, first col, last col] rather than indices into a tile;
//   * the vertices go to UTM through cell.ts (`utmEpsg` for the zone, including the 32V and Svalbard
//     exceptions, and `utmForward`) instead of proj4, so the zone is chosen by the same logic as a click.
// Even-odd, cell centre at (col + .5, row + .5) in cell units.
import { LABEL_CELL_M, utmEpsg, utmForward, utmInverse } from "./cell.js";

export type LonLat = [number, number];
/** [cell row (y index), first cell col (x index), last cell col], all absolute, both ends inclusive */
export type Run = [number, number, number];

/** A polygon this big is a coastline, not a label (and 250k runs of cells would not fit in storage). */
export const MAX_POLY_CELLS = 250_000;

export interface PolyCells {
  epsg: number;
  runs: Run[];
  count: number;
  /** the ring has vertices (or a bounding-box corner) in another UTM zone than the centroid's */
  crossesSeam: boolean;
  /** more than MAX_POLY_CELLS: `runs` is then empty */
  tooBig: boolean;
  areaM2: number;
  centroid: LonLat;
}

/** Area-weighted centroid of a closed lon/lat ring (planar in lon/lat: fine for choosing a zone and a
 *  label position); the vertex mean when the ring has no area. */
export function ringCentroid(ring: LonLat[]): LonLat {
  const n = ring.length > 1 && ring[0]![0] === ring[ring.length - 1]![0] && ring[0]![1] === ring[ring.length - 1]![1] ? ring.length - 1 : ring.length;
  let a = 0, cx = 0, cy = 0;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const [x0, y0] = ring[j]!, [x1, y1] = ring[i]!;
    const f = x0 * y1 - x1 * y0;
    a += f; cx += (x0 + x1) * f; cy += (y0 + y1) * f;
  }
  if (Math.abs(a) < 1e-18) {
    let sx = 0, sy = 0;
    for (let i = 0; i < n; i++) { sx += ring[i]![0]; sy += ring[i]![1]; }
    return [sx / n, sy / n];
  }
  return [cx / (3 * a), cy / (3 * a)];
}

/** marks.ts cellsInPixelPolygon without the tile clamp: runs per scanline. px, py are in cell units. */
export function runsInPixelPolygon(px: ArrayLike<number>, py: ArrayLike<number>): Run[] {
  const n = px.length, out: Run[] = [];
  if (n < 3) return out;
  let y0 = Infinity, y1 = -Infinity;
  for (let k = 0; k < n; k++) { y0 = Math.min(y0, py[k]!); y1 = Math.max(y1, py[k]!); }
  const r0 = Math.ceil(y0 - 0.5), r1 = Math.floor(y1 - 0.5);
  for (let r = r0; r <= r1; r++) {
    const yc = r + 0.5, xs: number[] = [];
    for (let i = 0, j = n - 1; i < n; j = i++) {
      if ((py[i]! <= yc) !== (py[j]! <= yc)) xs.push(px[i]! + ((yc - py[i]!) * (px[j]! - px[i]!)) / (py[j]! - py[i]!));
    }
    xs.sort((a, b) => a - b);
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const c0 = Math.ceil(xs[k]! - 0.5), c1 = Math.ceil(xs[k + 1]! - 0.5) - 1;
      if (c1 >= c0) out.push([r, c0, c1]);
    }
  }
  return out;
}

export const runCount = (runs: Run[]): number => runs.reduce((s, r) => s + (r[2] - r[1] + 1), 0);

export function* cellsOfRuns(runs: Run[]): Generator<[number, number]> {
  for (const [r, c0, c1] of runs) for (let c = c0; c <= c1; c++) yield [c, r];
}
/** UTM corner of a cell index. */
export const cellCorner = (cx: number, cy: number): [number, number] => [cx * LABEL_CELL_M, cy * LABEL_CELL_M];
/** UTM centre of a cell index. */
export const cellCentreUtm = (cx: number, cy: number): [number, number] => [cx * LABEL_CELL_M + LABEL_CELL_M / 2, cy * LABEL_CELL_M + LABEL_CELL_M / 2];

export function polygonCells(ring: LonLat[]): PolyCells {
  const closed = ring.length > 1 && ring[0]![0] === ring[ring.length - 1]![0] && ring[0]![1] === ring[ring.length - 1]![1];
  const verts = closed ? ring.slice(0, -1) : ring.slice();
  const centroid = ringCentroid(ring);
  // The zone is the one holding the MOST VERTICES (ties: the centroid's): a C-shape across a seam has its
  // centroid in the gap, and the cells should land in the zone most of the ring is in.
  const votes = new Map<number, number>();
  for (const [lo, la] of verts) { const z = utmEpsg(lo, la); votes.set(z, (votes.get(z) ?? 0) + 1); }
  const cz = utmEpsg(centroid[0], centroid[1]);
  let epsg = cz, best = votes.get(cz) ?? 0;
  for (const [z, n] of votes) if (n > best) { epsg = z; best = n; }
  const lons = verts.map((v) => v[0]), lats = verts.map((v) => v[1]);
  const [w, e, s, nn] = [Math.min(...lons), Math.max(...lons), Math.min(...lats), Math.max(...lats)];
  // The seam test looks at every vertex AND the bounding box's corners: an edge of a ring whose vertices
  // all sit in one zone can still bulge across a boundary (the 32V cut-out is not a meridian).
  const probes: LonLat[] = [...verts, [w, s], [w, nn], [e, s], [e, nn]];
  const crossesSeam = probes.some(([lo, la]) => utmEpsg(lo, la) !== epsg);
  const px: number[] = [], py: number[] = [];
  for (const [lon, lat] of verts) {
    const [x, y] = utmForward(lon, lat, epsg);
    px.push(x / LABEL_CELL_M); py.push(y / LABEL_CELL_M);
  }
  let runs = runsInPixelPolygon(px, py);
  let count = runCount(runs);
  if (count > MAX_POLY_CELLS) return { epsg, runs: [], count, crossesSeam, tooBig: true, areaM2: count * LABEL_CELL_M ** 2, centroid };
  if (crossesSeam) {
    // CLIP TO ONE ZONE: keep a cell only if its own centre belongs to the chosen zone.
    const kept: Run[] = [];
    for (const [r, c0, c1] of runs) {
      let start = -1;
      for (let c = c0; c <= c1 + 1; c++) {
        let ok = false;
        if (c <= c1) {
          const [x, y] = cellCentreUtm(c, r);
          const [lon, lat] = utmInverse(x, y, epsg);
          ok = utmEpsg(lon, lat) === epsg;
        }
        if (ok && start < 0) start = c;
        if (!ok && start >= 0) { kept.push([r, start, c - 1]); start = -1; }
      }
    }
    runs = kept; count = runCount(runs);
  }
  return { epsg, runs, count, crossesSeam, tooBig: false, areaM2: count * LABEL_CELL_M ** 2, centroid };
}

/** A closed lon/lat ring from WKT `POLYGON((lon lat, ...))` (outer ring only), or null. */
export function ringFromWkt(wkt: string): LonLat[] | null {
  const m = /^\s*POLYGON\s*\(\(\s*([^()]*)\)/i.exec(wkt);
  if (!m) return null;
  const ring = m[1]!.split(",").map((p) => p.trim().split(/\s+/).map(Number) as number[]);
  if (ring.length < 4 || ring.some((p) => p.length < 2 || !Number.isFinite(p[0]) || !Number.isFinite(p[1]))) return null;
  return ring.map((p) => [p[0]!, p[1]!] as LonLat);
}
/** `POLYGON((lon lat, ...))`, closed, 7 decimals (1 cm). */
export function wktOfRing(ring: LonLat[]): string {
  const r = ring.slice();
  const f = r[0]!, l = r[r.length - 1]!;
  if (f[0] !== l[0] || f[1] !== l[1]) r.push([f[0], f[1]]);
  return `POLYGON((${r.map(([x, y]) => `${+x.toFixed(7)} ${+y.toFixed(7)}`).join(", ")}))`;
}
/** Signed area of a ring in lon/lat (positive = counter-clockwise). */
export function signedArea(ring: LonLat[]): number {
  let a = 0;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) a += ring[j]![0] * ring[i]![1] - ring[i]![0] * ring[j]![1];
  return a / 2;
}
export function pointInRing(lon: number, lat: number, ring: LonLat[]): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i]!, [xj, yj] = ring[j]!;
    if ((yi > lat) !== (yj > lat) && lon < xi + ((lat - yi) * (xj - xi)) / (yj - yi)) inside = !inside;
  }
  return inside;
}
