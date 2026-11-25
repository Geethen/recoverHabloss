// Exact tile geometry. A tile is a 1024 x 1024 block of 10 m cells on one UTM zone's lattice.
// Everything here goes lon/lat <-> the tile's own EPSG with proj4 and then the tile's north-up
// transform (x = xmin + 10*col, y = ymax - 10*row); nothing is interpolated between corners.
import proj4 from "proj4";

export const RES = 10;
export const SIZE = 1024;
export interface TileGeo { epsg: number; bounds_utm: [number, number, number, number] }
export type LonLat = [number, number];

const known = new Set<number>();
function crs(epsg: number): string {
  const name = `EPSG:${epsg}`;
  if (!known.has(epsg)) {
    const south = epsg >= 32700;
    proj4.defs(name, `+proj=utm +zone=${epsg % 100}${south ? " +south" : ""} +datum=WGS84 +units=m +no_defs`);
    known.add(epsg);
  }
  return name;
}
export const toUTM = (t: TileGeo, lon: number, lat: number): [number, number] =>
  proj4("EPSG:4326", crs(t.epsg), [lon, lat]) as [number, number];
export const fromUTM = (t: TileGeo, x: number, y: number): LonLat =>
  proj4(crs(t.epsg), "EPSG:4326", [x, y]) as LonLat;

/** Pixel coordinates (float; (0,0) = the NW corner of cell (0,0), (1024,1024) = the SE corner) to lon/lat. */
export const pixelToLonLat = (t: TileGeo, colF: number, rowF: number): LonLat =>
  fromUTM(t, t.bounds_utm[0] + RES * colF, t.bounds_utm[3] - RES * rowF);

/** The 10 m cell holding a lon/lat. `inside` is false outside the tile (col/row then fall outside 0..1023). */
export function cellAt(t: TileGeo, lon: number, lat: number): { col: number; row: number; inside: boolean } {
  const [x, y] = toUTM(t, lon, lat);
  const col = Math.floor((x - t.bounds_utm[0]) / RES), row = Math.floor((t.bounds_utm[3] - y) / RES);
  return { col, row, inside: col >= 0 && col < SIZE && row >= 0 && row < SIZE };
}
/** The cell's outline as a closed lon/lat ring (NW, NE, SE, SW, NW). */
export function cellPolygon(t: TileGeo, col: number, row: number): LonLat[] {
  const c = [[col, row], [col + 1, row], [col + 1, row + 1], [col, row + 1], [col, row]];
  return c.map(([a, b]) => pixelToLonLat(t, a, b));
}
/** The tile outline; edges are straight in UTM and curved in lon/lat, so they are densified. */
export function tileRing(t: TileGeo, per = 16): LonLat[] {
  const out: LonLat[] = [], s = SIZE / per;
  for (let i = 0; i < per; i++) out.push(pixelToLonLat(t, i * s, 0));
  for (let i = 0; i < per; i++) out.push(pixelToLonLat(t, SIZE, i * s));
  for (let i = 0; i < per; i++) out.push(pixelToLonLat(t, SIZE - i * s, SIZE));
  for (let i = 0; i < per; i++) out.push(pixelToLonLat(t, 0, SIZE - i * s));
  out.push(out[0]);
  return out;
}
export const tileCentre = (t: TileGeo): LonLat => pixelToLonLat(t, SIZE / 2, SIZE / 2);

// ---- Web Mercator (what a web map interpolates in) -------------------------------------------
const R = 6378137;
export const merc = (lon: number, lat: number): [number, number] =>
  [(lon * Math.PI / 180) * R, Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI / 180) / 2)) * R];

// ---- the textured mesh ---------------------------------------------------------------------
// deck's BitmapLayer is two triangles with linear interpolation in Web Mercator between four exactly
// projected corners; over a whole 10 km tile that is up to ~1 px off the UTM lattice. The tile is
// therefore drawn as N x N such quads (each of 1024/N cells), every corner exactly projected.
export const MESH_N = 8;
export interface Quad {
  i: number; j: number;
  /** [SW, NW, NE, SE] as BitmapLayer wants them */
  bounds: [LonLat, LonLat, LonLat, LonLat];
  /** source rectangle in the tile's pixel grid */
  sx: number; sy: number; sw: number; sh: number;
}
export function meshQuads(t: TileGeo, n = MESH_N): Quad[] {
  const s = SIZE / n, out: Quad[] = [];
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const x0 = i * s, x1 = x0 + s, y0 = j * s, y1 = y0 + s;
    out.push({ i, j, sx: x0, sy: y0, sw: s, sh: s,
      bounds: [pixelToLonLat(t, x0, y1), pixelToLonLat(t, x0, y0), pixelToLonLat(t, x1, y0), pixelToLonLat(t, x1, y1)] });
  }
  return out;
}

/** Worst displacement, in source pixels, between where the exact projection puts a point of the
 * tile and where a triangle-interpolated N x N mesh draws it (both diagonals considered; the larger
 * is reported). Sampled on a (g+1)^2 grid per tile. */
export function meshResidual(t: TileGeo, n: number, g = 48): { max: number; centre: number } {
  const exact = (c: number, r: number) => merc(...pixelToLonLat(t, c, r));
  const s = SIZE / n;
  let worst = 0, centre = 0;
  for (let J = 0; J < n; J++) for (let I = 0; I < n; I++) {
    const NW = exact(I * s, J * s), NE = exact((I + 1) * s, J * s), SW = exact(I * s, (J + 1) * s), SE = exact((I + 1) * s, (J + 1) * s);
    for (let a = 0; a <= g; a++) for (let b = 0; b <= g; b++) {
      const u = a / g, v = b / g;
      const M = exact(I * s + u * s, J * s + v * s);
      const px = Math.hypot(...(exact(I * s + u * s + 1, J * s + v * s).map((q, k) => q - M[k]) as [number, number]));
      const ex = (P: number[]) => Math.hypot(P[0] - M[0], P[1] - M[1]) / px;
      const lin = (o: number[], e1: number[], e2: number[], x: number, y: number) =>
        [o[0] + x * (e1[0] - o[0]) + y * (e2[0] - o[0]), o[1] + x * (e1[1] - o[1]) + y * (e2[1] - o[1])];
      // diagonal SW-NE: triangles (NW,NE,SW) for u+v<=1, (SE,SW,NE) otherwise
      const d1 = u + v <= 1 ? lin(NW, NE, SW, u, v) : lin(SE, SW, NE, 1 - u, 1 - v);
      // diagonal NW-SE: triangles (NW,NE,SE) for u>=v, (NW,SW,SE) otherwise
      const d2 = u >= v ? lin(NW, NE, SE, u - v, v) : lin(NW, SW, SE, v - u, u);
      const e = Math.max(ex(d1), ex(d2));
      worst = Math.max(worst, e);
      if (I * s + u * s === SIZE / 2 && J * s + v * s === SIZE / 2) centre = Math.max(e, centre);
    }
  }
  return { max: worst, centre };
}
