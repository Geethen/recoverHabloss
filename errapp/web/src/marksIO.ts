// Browser-side plumbing for export and import: downloads, and what an import did.
import { cellsCsv, marksFromCsv, polygonsGeoJSON, reviewJSON, type Mark, type TileStatusRow } from "./marks";

export function download(name: string, text: string, mime: string) {
  const url = URL.createObjectURL(new Blob([text], { type: mime }));
  const a = document.createElement("a");
  a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}
export const stamp = () => new Date().toISOString().replace(/[-:]/g, "").replace(/\..*/, "").replace("T", "-");

export interface Legend9 { nine: string[]; four: string[] }
export interface ExportInput {
  marks: Mark[]; tiles: TileStatusRow[]; legend: Legend9; model: { name: string; sha256: string; precision: string };
}
export type ExportKind = "cells" | "polygons" | "review";
export function exportFiles(kinds: ExportKind[], a: ExportInput): string[] {
  const s = stamp(), names: string[] = [];
  const marks = [...a.marks].sort((x, y) => x.created_at.localeCompare(y.created_at) || x.id.localeCompare(y.id));
  if (kinds.includes("cells")) { const n = `errapp_cells_${s}.csv`; download(n, cellsCsv(marks), "text/csv"); names.push(n); }
  if (kinds.includes("polygons")) { const n = `errapp_polygons_${s}.geojson`; download(n, JSON.stringify(polygonsGeoJSON(marks, a.legend)), "application/geo+json"); names.push(n); }
  if (kinds.includes("review")) { const n = `errapp_review_${s}.json`; download(n, JSON.stringify(reviewJSON({ tiles: a.tiles, marks, legend: a.legend, model: a.model }), null, 1), "application/json"); names.push(n); }
  return names;
}

export interface ImportResult {
  marks: Mark[]; statuses: Record<string, string>; seen: Record<string, number[]>; notes: string[];
}
/** Read the files a user drops in. A cells CSV restores marks (cells, snapshots, labels); a review JSON restores tile
 * statuses; a polygons GeoJSON carries outlines only (no per-cell model snapshot), so it adds nothing a CSV does not. */
export async function readImport(files: File[], fallback: { names9: string[]; names4: string[] }): Promise<ImportResult> {
  const out: ImportResult = { marks: [], statuses: {}, seen: {}, notes: [] };
  for (const f of files) {
    const text = await f.text();
    const lower = f.name.toLowerCase();
    if (lower.endsWith(".csv")) {
      const r = marksFromCsv(text, fallback);
      out.marks.push(...r.marks); out.notes.push(...r.warnings.slice(0, 5));
    } else {
      let j: { format?: string; type?: string; tiles?: { tile_id: string; status: string; seen_parts?: number[] }[]; features?: unknown[] };
      try { j = JSON.parse(text); } catch { out.notes.push(`${f.name}: not JSON`); continue; }
      if (j.format === "errapp-review" && j.tiles) {
        for (const t of j.tiles) { out.statuses[t.tile_id] = t.status; if (t.seen_parts?.length) out.seen[t.tile_id] = t.seen_parts; }
      } else if (j.type === "FeatureCollection") {
        out.notes.push(`${f.name}: outlines only (${j.features?.length ?? 0} marks); import the cells CSV to restore marks`);
      } else out.notes.push(`${f.name}: not an errapp file`);
    }
  }
  return out;
}
