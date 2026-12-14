// Run by tests/test_errapp_marks.py (bundled with esbuild, run under node). Input: reference data from Python;
// output: what marks.ts / errorTypes.ts say, for Python to compare against shapely / pyproj / error_types.py.
import { readFileSync } from "node:fs";
import { ERROR_TYPES, errorType, majorityType } from "../src/errorTypes";
import {
  brushCells, buildMark, cellsCsv, cellsInPolygon, eraseCells, addCells, marksFromCsv, outlinePolys, polygonsGeoJSON, projectPoly,
  typeCounts, majorityOf, type Mark,
} from "../src/marks";

const refs = JSON.parse(readFileSync(process.argv[2], "utf8"));
const out: any = {};
const names9: string[] = refs.names9;

out.pairs = names9.flatMap((m) => names9.map((t) => ({ m, t, e: errorType(m, t) })));
out.majority = refs.counts.map((c: number[]) => majorityType(c));
out.polygons = refs.polygons.map((p: any) => Array.from(cellsInPolygon(p.tile, p.verts)));
out.outlines = refs.cellsets.map((cs: number[]) => {
  const polys = outlinePolys(cs);
  return polys.map((p) => ({ outer: p.outer, holes: p.holes }));
});
out.brush = refs.brush.map((b: any) => brushCells(b.col, b.row, b.r));

// a mark from synthetic bands, the CSV round trip, GeoJSON
const t = refs.tile;
const bands: Uint8Array[] = [];
for (let b = 0; b < 11; b++) bands.push(Uint8Array.from(refs.bands[b]));
const model = { name: "W1ac25", sha256: "abc", precision: "fp16", names9, names4: ["Nature loss", "Nature gain", "Stable Nature", "Other (no Nature)"] };
const { mark, skipped } = buildMark({ tile: { ...t, id: "T" }, patch_id: "p", tool: "polygon", label: refs.label, model, bands, w: 1024, idxs: refs.mark_cells, id: "mk_a", now: new Date("2026-11-25T12:00:00Z") });
out.mark = { n: mark.cells.length, skipped, cells: Array.from(mark.cells), m9: Array.from(mark.m9), m4: Array.from(mark.m4), p9: Array.from(mark.p9),
  et: Array.from(mark.et).map((k) => ERROR_TYPES[k]), counts: typeCounts(mark), majority: majorityOf(mark) };
const mark2: Mark = { ...mark, id: "mk_b", override: "missed_change", tool: "brush" };
const csv = cellsCsv([mark, mark2]);
out.csv = csv;
const back = marksFromCsv(csv, { names9, names4: model.names4 });
out.roundtrip = {
  n: back.marks.length, warnings: back.warnings,
  same: back.marks.every((b, i) => {
    const o = [mark, mark2][i];
    return b.id === o.id && b.label === o.label && b.override === o.override && b.tool === o.tool && b.cells.length === o.cells.length
      && b.cells.every((v, k) => v === o.cells[k]) && b.m9.every((v, k) => v === o.m9[k]) && b.p9.every((v, k) => v === o.p9[k])
      && b.et.every((v, k) => v === o.et[k]) && b.bounds_utm.every((v, k) => Math.abs(v - o.bounds_utm[k]) < 1e-6) && b.epsg === o.epsg
      && b.created_at === o.created_at && b.model.sha256 === o.model.sha256;
  }),
};
out.geojson = polygonsGeoJSON([mark, mark2], { nine: names9, four: model.names4 });
// edits
const er = eraseCells(mark, refs.erase);
out.erase = er ? { cells: Array.from(er.cells), p9len: er.p9.length, et: Array.from(er.et) } : null;
const ad = addCells(er ?? mark, refs.erase, bands, 1024);
out.add = { cells: Array.from(ad.cells), same_m9: Array.from(ad.m9) };
console.log(JSON.stringify(out));
