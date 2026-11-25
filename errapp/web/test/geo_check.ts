// Run by tests/test_errapp_geo.py (bundled with esbuild, run under node). Input: JSON of reference
// points computed with pyproj; output: JSON of what geo.ts says, for Python to compare.
import { readFileSync } from "node:fs";
import { cellAt, cellPolygon, meshResidual, pixelToLonLat } from "../src/geo";

const refs = JSON.parse(readFileSync(process.argv[2], "utf8"));
const out: any = { cells: [], rings: [], residual: {} };
for (const r of refs.points) {
  const c = cellAt(r.tile, r.lon, r.lat);
  out.cells.push({ name: r.name, col: c.col, row: c.row, inside: c.inside });
}
for (const r of refs.rings) out.rings.push({ name: r.name, ring: cellPolygon(r.tile, r.col, r.row), nw: pixelToLonLat(r.tile, r.col, r.row) });
for (const t of refs.tiles) {
  out.residual[t.name] = {};
  for (const n of refs.meshN) out.residual[t.name][n] = meshResidual(t.tile, n);
}
console.log(JSON.stringify(out));
