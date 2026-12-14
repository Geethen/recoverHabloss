// The two exports step 2 adds to the labels CSV: polygons as GeoJSON, and the labelled CELLS as a CSV
// that `src/build_hard_negatives.py --cells` reads.
//
// The cells CSV is errapp's (`CSV_COLUMNS` in errapp/web/src/marks.ts, so one reader serves both), and
// what `sample_cells` REQUIRES of it is: mark_id, epsg, col, row, x, y, label, error_type -- one mark per
// mark_id, one epsg and one label per mark. `label` is the judged "<from> -> <to>" name; `error_type` is
// the model's nine-class read against it (errorTypes.ts), and `sample_cells` drops the rows that are
// already "correct" unless --keep-correct. Where there is no loaded patch map covering a cell the model
// columns are BLANK (and so is error_type): a blank is not "correct", so the row is kept, which is what
// a label with no model read to compare against should do.
import type { PatchMap } from "../patchmap/load.js";
import { classAtUtmCell } from "../patchmap/load.js";
import { LABEL_CELL_M, utmForward, utmInverse } from "./cell.js";
import { ERROR_TYPES, errorType, majorityType } from "./errorTypes.js";
import type { LonLat, PolyCells } from "./polygon.js";
import { cellCentreUtm, cellsOfRuns, polygonCells, ringFromWkt, runCount, runsFromText, signedArea } from "./polygon.js";
import type { LabelRecord } from "./store.js";
import { isPolygonRecord } from "./store.js";

/** The nine class names in the SORTED class list order (the codes of every nine-class raster). */
export const NAMES9 = ["Artificial -> Artificial", "Artificial -> Cropland", "Artificial -> Nature", "Cropland -> Artificial",
  "Cropland -> Cropland", "Cropland -> Nature", "Nature -> Artificial", "Nature -> Cropland", "Nature -> Nature"];

/** A record's cells: a polygon's from its ring, a point label's the one cell it is. */
export function cellsOfRecord(r: LabelRecord): { epsg: number; cells: [number, number][]; pc: PolyCells | null } {
  if (isPolygonRecord(r)) {
    const ring = ringFromWkt(r.geometry!);
    if (!ring) return { epsg: r.epsg, cells: [], pc: null };
    const pc = polygonCells(ring);
    // a masked polygon: only the cells the model showed (on the polygon's own lattice, so `pc.epsg`)
    // indices are on the lattice of the zone the label was SAVED in (r.epsg), never a re-derived one; a malformed mask
    // is no cells, never "every cell of the geometry"
    if (r.cell_mask) {
      const runs = runsFromText(r.cell_mask);
      return { epsg: r.epsg, cells: runs ? [...cellsOfRuns(runs)] : [], pc };
    }
    return { epsg: pc.epsg, cells: [...cellsOfRuns(pc.runs)], pc };
  }
  return { epsg: r.epsg, cells: [[r.cell_x / LABEL_CELL_M, r.cell_y / LABEL_CELL_M]], pc: null };
}

// ---- GeoJSON ------------------------------------------------------------------------------------
/** RFC 7946: exterior ring counter-clockwise. */
const ccw = (ring: LonLat[]): LonLat[] => (signedArea(ring) < 0 ? ring.slice().reverse() : ring);

export function polygonsGeoJSON(records: LabelRecord[]): object {
  const feats = [];
  for (const r of records) {
    if (!isPolygonRecord(r)) continue;
    const ring = ringFromWkt(r.geometry!);
    if (!ring) continue;
    const pc = polygonCells(ring);
    feats.push({
      type: "Feature",
      geometry: { type: "Polygon", coordinates: [ccw(ring)] },
      properties: {
        point_id: r.point_id, class_2018: r.class_2018, class_2024: r.class_2024, transition: r.transition,
        is_change: r.is_change, flags: r.flags.join("|"), confidence: r.confidence, change_year: r.change_year,
        notes: r.notes, uninterpretable_reason: r.uninterpretable_reason, expert_id: r.expert_id,
        labeller: r.labeller, labelled_at: r.labelled_at, epsg: r.cell_mask ? r.epsg : pc.epsg,
        n_cells: r.cell_mask ? runCount(runsFromText(r.cell_mask) ?? []) : pc.count, n_cells_geometry: pc.count,
        cell_mask: r.cell_mask ?? "",
        area_m2: r.cell_mask ? runCount(runsFromText(r.cell_mask) ?? []) * 100 : pc.areaM2, crosses_utm_seam: pc.crossesSeam, year_shown: r.year_shown,
      },
    });
  }
  return { type: "FeatureCollection", name: "labeller_polygons", crs: { type: "name", properties: { name: "urn:ogc:def:crs:OGC:1.3:CRS84" } }, features: feats };
}

/** The point samples (every label that is one 10 m cell, not a polygon) as GeoJSON Points at the cell's centre,
 *  with the cell itself (epsg, cell_x, cell_y: its lower-left corner on the UTM 10 m grid) so the exact pixel
 *  can be recovered. */
export function pointsGeoJSON(records: LabelRecord[]): object {
  const feats = records.filter((r) => !isPolygonRecord(r)).map((r) => ({
    type: "Feature",
    geometry: { type: "Point", coordinates: [r.lon, r.lat] },
    properties: {
      point_id: r.point_id, class_2018: r.class_2018, class_2024: r.class_2024, transition: r.transition,
      is_change: r.is_change, flags: r.flags.join("|"), confidence: r.confidence, change_year: r.change_year,
      notes: r.notes, uninterpretable_reason: r.uninterpretable_reason, expert_id: r.expert_id,
      labeller: r.labeller, labelled_at: r.labelled_at, epsg: r.epsg, cell_x: r.cell_x, cell_y: r.cell_y,
      year_shown: r.year_shown,
    },
  }));
  return { type: "FeatureCollection", name: "labeller_points", crs: { type: "name", properties: { name: "urn:ogc:def:crs:OGC:1.3:CRS84" } }, features: feats };
}

// ---- cells CSV ----------------------------------------------------------------------------------
export const P9 = Array.from({ length: 9 }, (_, k) => `p9_${k}`);
/** errapp's CSV_COLUMNS (errapp/web/src/marks.ts), unchanged and in the same order. */
export const CELLS_COLUMNS = ["mark_id", "tile_id", "patch_id", "epsg", "col", "row", "x", "y", "lon", "lat", "label", "model9", "model4",
  ...P9, "error_type", "mark_error_type", "mark_error_type_override", "tool", "created_at", "model", "model_sha256", "precision",
  "label_code", "model9_name", "model4_name"];

const q = (s: string) => (/[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s);

export interface CellsCsvResult { csv: string; rows: number; marks: number; skipped: number }

/** One row per labelled cell. A record without a class call (cannot interpret) has no label to be judged
 *  against and is left out. `patch` is the loaded map, or null. */
export function cellsCsv(records: LabelRecord[], patch: PatchMap | null): CellsCsvResult {
  const lines: string[] = [CELLS_COLUMNS.join(",")];
  let rows = 0, marks = 0, skipped = 0;
  for (const r of records) {
    if (!r.transition) { skipped++; continue; }
    const { epsg, cells } = cellsOfRecord(r);
    if (!cells.length) { skipped++; continue; }
    const tool = isPolygonRecord(r) ? (r.cell_mask ? "polygon_masked" : "polygon") : "point";
    const codeOf = NAMES9.indexOf(r.transition);
    const body: { fields: (string | number)[]; et: number }[] = [];
    const counts = [0, 0, 0, 0, 0];
    for (const [cx, cy] of cells) {
      const [x, y] = cellCentreUtm(cx, cy);
      const [lon, lat] = utmInverse(x, y, epsg);
      const hit = patch ? classAtUtmCell(patch, epsg, cx * LABEL_CELL_M, cy * LABEL_CELL_M) : null;
      // A polygon in another UTM zone than the patch has x/y on one lattice and the patch's col/row on another:
      // the model columns are blank rather than a mix of the two.
      const known = !!hit && hit.name !== "" && !!patch && patch.grid.epsg === epsg;
      const et = known ? ERROR_TYPES.indexOf(errorType(hit!.name, r.transition)) : -1;
      if (et >= 0) counts[et]!++;
      body.push({ et, fields: [
        q(r.point_id), known ? q(patch!.entry.run) : "", known ? q(patch!.entry.patch) : "", epsg,
        hit ? hit.col : "", hit ? hit.row : "", x.toFixed(1), y.toFixed(1), lon.toFixed(8), lat.toFixed(8), q(r.transition),
        known ? hit!.code : "", "", ...P9.map(() => ""), et >= 0 ? ERROR_TYPES[et]! : "", "", "", tool, r.labelled_at,
        known ? q(patch!.entry.run) : "", "", "", codeOf >= 0 ? codeOf : "", known ? q(hit!.name) : "", "",
      ] });
    }
    const majority = counts.some((c) => c > 0) ? majorityType(counts) : "";
    const iMajority = CELLS_COLUMNS.indexOf("mark_error_type");
    for (const b of body) { b.fields[iMajority] = majority; lines.push(b.fields.join(",")); rows++; }
    marks++;
  }
  return { csv: lines.join("\n") + "\n", rows, marks, skipped };
}
