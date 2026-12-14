// The marking tools on the ACTIVE tile: polygon, brush, select; undo/redo; the label picker; persistence.
// Everything that is pure lives in marks.ts; this file is the browser glue (map events, React state, IndexedDB).
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type maplibregl from "maplibre-gl";
import { PathLayer, PolygonLayer, ScatterplotLayer } from "@deck.gl/layers";
import type { Legend, TileInfo } from "./api";
import { cellAt, pixelToLonLat, type LonLat } from "./geo";
import { ERROR_TYPES, type ErrorType } from "./errorTypes";
import {
  addCells, brushCells, brushOffsets, buildMark, cellBounds, cellIdx, cellsInPolygon, eraseCells, find, inTile, lineCells,
  outlinePolys, projectPoly, sortedUnique, type Mark, type ModelInfo, type Tool,
} from "./marks";
import * as db from "./marksDb";
import type { TileData } from "./tileData";

export type ToolMode = "select" | "polygon" | "brush";
type StrokeMode = "new" | "add" | "erase";
interface Draft { verts: LonLat[]; strokes: number[][]; cur: Set<number>; mode: StrokeMode | null; last: [number, number] | null; cursor: LonLat | null }
const newDraft = (): Draft => ({ verts: [], strokes: [], cur: new Set(), mode: null, last: null, cursor: null });
interface Cmd { tile: string; id: string; before: Mark | null; after: Mark | null }
export interface PickerState { n: number; tool: Tool; suggested: string }

const LAST = "errapp.lastlabel.v1";
const readLast = () => { try { return localStorage.getItem(LAST) ?? ""; } catch { return ""; } };
const writeLast = (v: string) => { try { localStorage.setItem(LAST, v); } catch { /* private window */ } };
const names = (c: Record<string, string>) => Object.entries(c).sort((a, b) => Number(a[0]) - Number(b[0])).map((x) => x[1]);
/** outlines in the label colour, pulled 45% toward white so a dark class (Nature -> Nature) is still seen on dark imagery */
const lighten = (c: number[] | undefined) => (c ? c.slice(0, 3).map((v) => Math.round(v + (255 - v) * 0.45)) : undefined);
const rgb = (c: number[] | undefined, a: number): [number, number, number, number] => [c?.[0] ?? 255, c?.[1] ?? 255, c?.[2] ?? 255, a];

export interface MarkingArgs {
  map: { current: maplibregl.Map | null };
  info: TileInfo | undefined; td: TileData | null; legend: Legend | null; patchId: string;
  gate: boolean; precision: string; suspended: boolean; onExport: () => void;
}

export function useMarking(a: MarkingArgs) {
  const [tool, setToolState] = useState<ToolMode>("select");
  const [brushR, setBrushR] = useState(1);
  const [marks, setMarks] = useState<Mark[]>([]);
  const [selId, setSelId] = useState<string | null>(null);
  const [picker, setPicker] = useState<PickerState | null>(null);
  const [ver, setVer] = useState(0);
  const [knownVer, setKnownVer] = useState(0);
  const [msg, setMsg] = useState("");
  const D = useRef<Draft>(newDraft());
  const P = useRef<{ cells: Uint32Array; tool: Tool } | null>(null);
  const known = useRef(new Map<string, string>());          // mark id -> tile id, for every stored mark
  const undo = useRef(new Map<string, Cmd[]>()), redo = useRef(new Map<string, Cmd[]>());
  const raf = useRef(0);

  const legendNames = useMemo(() => (a.legend ? { n9: names(a.legend.nine.codes), n4: names(a.legend.four.codes) } : null), [a.legend]);
  const S = useRef({ ...a, tool, brushR, marks, selId, picker, names: legendNames });
  S.current = { ...a, tool, brushR, marks, selId, picker, names: legendNames };

  const bump = useCallback(() => setVer((v) => v + 1), []);
  const bumpSoon = useCallback(() => { if (!raf.current) raf.current = requestAnimationFrame(() => { raf.current = 0; setVer((v) => v + 1); }); }, []);
  const tell = useCallback((s: string) => setMsg(s), []);
  const modelInfo = (): ModelInfo | null => {
    const s = S.current;
    if (!s.legend || !s.names) return null;
    return { name: s.legend.model, sha256: s.legend.model_sha256 ?? "", precision: s.legend.precision ?? s.precision, names9: s.names.n9, names4: s.names.n4 };
  };

  // ---------------------------------------------------------------- storage
  useEffect(() => {
    db.markIndex().then((ix) => { ix.forEach((t, id) => known.current.set(id, t)); setKnownVer((v) => v + 1); })
      .catch((e) => tell(`IndexedDB unavailable: ${e}`));
    (window as unknown as { __errapp: unknown }).__errapp = { flush: db.flush };
  }, [tell]);
  const counts = useMemo(() => {
    const c: Record<string, number> = {};
    known.current.forEach((t) => { c[t] = (c[t] ?? 0) + 1; });
    return c;
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [knownVer]);

  const tileId = a.info?.id ?? null;
  useEffect(() => {
    D.current = newDraft(); P.current = null; setPicker(null); setSelId(null); setMarks([]); bump();
    if (!tileId) return;
    let dead = false;
    db.marksOfTile(tileId).then((ms) => { if (!dead) setMarks(sortMarks(ms)); }).catch((e) => tell(`IndexedDB: ${e}`));
    return () => { dead = true; };
  }, [tileId, bump, tell]);

  /** put a mark (or its absence) in the state, the store and the counts. The only writer. */
  const applyMark = useCallback((tile: string, id: string, m: Mark | null) => {
    const fail = (e: unknown) => setMsg(`could not save to IndexedDB: ${e}`);
    if (m) { db.putMark(m).catch(fail); known.current.set(id, tile); } else { db.deleteMark(id).catch(fail); known.current.delete(id); }
    setKnownVer((v) => v + 1);
    if (S.current.info?.id === tile) {
      setMarks((p) => sortMarks(m ? (p.some((x) => x.id === id) ? p.map((x) => (x.id === id ? m : x)) : [...p, m]) : p.filter((x) => x.id !== id)));
      if (!m) setSelId((s) => (s === id ? null : s));
    }
  }, []);
  const stack = (mp: Map<string, Cmd[]>, t: string) => { let s = mp.get(t); if (!s) { s = []; mp.set(t, s); } return s; };
  const commit = useCallback((c: Cmd) => {
    stack(undo.current, c.tile).push(c); stack(redo.current, c.tile).length = 0;
    applyMark(c.tile, c.id, c.after);
  }, [applyMark]);
  const undoCmd = useCallback(() => {
    const t = S.current.info?.id; if (!t) return;
    const c = stack(undo.current, t).pop(); if (!c) { tell("nothing to undo"); return; }
    stack(redo.current, t).push(c); applyMark(t, c.id, c.before); setSelId(c.before ? c.id : null); tell("undone");
  }, [applyMark, tell]);
  const redoCmd = useCallback(() => {
    const t = S.current.info?.id; if (!t) return;
    const c = stack(redo.current, t).pop(); if (!c) { tell("nothing to redo"); return; }
    stack(undo.current, t).push(c); applyMark(t, c.id, c.after); setSelId(c.after ? c.id : null); tell("redone");
  }, [applyMark, tell]);

  const importMarks = useCallback(async (ms: Mark[]) => {
    let added = 0, replaced = 0;
    for (const m of ms) if (known.current.has(m.id)) replaced++; else added++;
    await db.putMarks(ms);
    for (const m of ms) known.current.set(m.id, m.tile_id);
    setKnownVer((v) => v + 1);
    const here = S.current.info?.id;
    const mine = ms.filter((m) => m.tile_id === here);
    if (mine.length) setMarks((p) => sortMarks([...p.filter((x) => !mine.some((m) => m.id === x.id)), ...mine]));
    for (const m of ms) { stack(undo.current, m.tile_id).length = 0; stack(redo.current, m.tile_id).length = 0; }
    return { added, replaced };
  }, []);

  // ---------------------------------------------------------------- the draft -> a mark
  const setTool = useCallback((t: ToolMode) => {
    D.current = newDraft(); P.current = null; setPicker(null); setToolState(t); bump();
  }, [bump]);
  const cancelDraft = useCallback(() => { D.current = newDraft(); P.current = null; setPicker(null); bump(); }, [bump]);

  const finish = useCallback(() => {
    const s = S.current, d = D.current;
    if (s.tool === "select" || !s.info || !s.td || s.td.id !== s.info.id) return;
    let cells: Uint32Array;
    if (s.tool === "polygon") {
      if (d.verts.length < 3) { tell("a polygon needs at least 3 vertices"); return; }
      cells = cellsInPolygon(s.info, d.verts);
    } else cells = sortedUnique(d.strokes.flat());
    if (!cells.length) { tell("no cell centre inside the active tile: nothing to mark"); return; }
    P.current = { cells, tool: s.tool };
    const last = readLast(), n9 = s.names?.n9 ?? [];
    setPicker({ n: cells.length, tool: s.tool, suggested: n9.includes(last) ? last : n9[0] ?? "" });
  }, [tell]);

  const choose = useCallback((label: string) => {
    const s = S.current, p = P.current, model = modelInfo();
    if (!p || !s.info || !s.td || !model) return;
    const { mark, skipped } = buildMark({ tile: s.info, patch_id: s.patchId, tool: p.tool, label, model, bands: s.td.bands, w: s.td.w, idxs: p.cells });
    if (!mark.cells.length) { tell("no model output under those cells (nodata): nothing to mark"); setPicker(null); return; }
    commit({ tile: s.info.id, id: mark.id, before: null, after: mark });
    writeLast(label); D.current = newDraft(); P.current = null; setPicker(null); setSelId(mark.id);
    tell(`mark of ${mark.cells.length} cells as ${label}` + (skipped ? ` (${skipped} cells with no model output left out)` : ""));
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [commit, tell]);

  const remove = useCallback((id: string) => {
    const m = S.current.marks.find((x) => x.id === id); if (!m) return;
    commit({ tile: m.tile_id, id, before: m, after: null }); tell("mark deleted");
  }, [commit, tell]);
  const setOverride = useCallback((id: string, o: ErrorType | null) => {
    const m = S.current.marks.find((x) => x.id === id); if (!m || m.override === o) return;
    commit({ tile: m.tile_id, id, before: m, after: { ...m, override: o } });
  }, [commit]);
  const zoomTo = useCallback((id: string) => {
    const m = S.current.marks.find((x) => x.id === id), map = S.current.map.current, t = S.current.info;
    if (!m || !map || !t) return;
    setSelId(id);
    const { c0, r0, c1, r1 } = cellBounds(m.cells);
    const pts = [pixelToLonLat(t, c0, r0), pixelToLonLat(t, c1 + 1, r0), pixelToLonLat(t, c1 + 1, r1 + 1), pixelToLonLat(t, c0, r1 + 1)];
    const lon = pts.map((p) => p[0]), lat = pts.map((p) => p[1]);
    map.fitBounds([[Math.min(...lon), Math.min(...lat)], [Math.max(...lon), Math.max(...lat)]], { padding: 90, maxZoom: 19, duration: 300 });
  }, []);

  // ---------------------------------------------------------------- the map
  useEffect(() => {
    const m = S.current.map.current; if (!m) return;
    const draw = tool !== "select";
    const h = [m.dragPan, m.doubleClickZoom, m.boxZoom];
    h.forEach((x) => (draw ? x.disable() : x.enable()));
    m.getCanvas().style.cursor = draw ? "crosshair" : "";
  }, [tool]);

  useEffect(() => {
    const m = S.current.map.current; if (!m) return;
    const live = () => { const s = S.current; return s.info && s.td && s.td.id === s.info.id && s.gate && !s.picker && !s.suspended ? s : null; };
    const paint = (lon: number, lat: number) => {
      const s = live(), d = D.current; if (!s || !s.info) return;
      const { col, row } = cellAt(s.info, lon, lat);
      const from = d.last ?? [col, row];
      for (const [c, r] of lineCells(from[0], from[1], col, row)) for (const i of brushCells(c, r, s.brushR)) d.cur.add(i);
      d.last = [col, row];
    };
    const down = (e: maplibregl.MapMouseEvent) => {
      const s = live(), d = D.current;
      if (!s || !s.info || s.tool !== "brush" || e.originalEvent.button !== 0) return;
      const mode: StrokeMode = e.originalEvent.altKey ? "erase" : e.originalEvent.shiftKey ? "add" : "new";
      if (mode !== "new" && !s.marks.some((x) => x.id === s.selId)) { tell("select a mark first (V, then click it): Alt-drag erases from it, Shift-drag adds to it"); return; }
      d.mode = mode; d.cur = new Set(); d.last = null;
      paint(e.lngLat.lng, e.lngLat.lat); bumpSoon();
    };
    const move = (e: maplibregl.MapMouseEvent) => {
      const d = D.current;
      d.cursor = [e.lngLat.lng, e.lngLat.lat];
      if (d.mode && S.current.tool === "brush" && d.last) paint(e.lngLat.lng, e.lngLat.lat);
      if (S.current.tool !== "select") bumpSoon();
    };
    const up = () => {
      const s = S.current, d = D.current;
      if (!d.mode || !d.last) { d.mode = null; return; }
      const mode = d.mode, cells = [...d.cur];
      d.mode = null; d.last = null; d.cur = new Set();
      if (s.tool !== "brush" || !cells.length || !s.info || !s.td) { bump(); return; }
      if (mode === "new") d.strokes.push(cells);
      else {
        const sel = s.marks.find((x) => x.id === s.selId);
        if (sel) {
          const next = mode === "erase" ? eraseCells(sel, cells) : addCells(sel, cells, s.td.bands, s.td.w);
          if (next !== sel) { commit({ tile: sel.tile_id, id: sel.id, before: sel, after: next }); tell(mode === "erase" ? (next ? "erased from the mark" : "mark erased completely") : "added to the mark"); }
        }
      }
      bump();
    };
    const dbl = (e: maplibregl.MapMouseEvent) => { if (S.current.tool === "polygon" && live()) { e.preventDefault(); finish(); } };
    m.on("mousedown", down); m.on("mousemove", move); m.on("dblclick", dbl);
    window.addEventListener("mouseup", up);
    return () => { m.off("mousedown", down); m.off("mousemove", move); m.off("dblclick", dbl); window.removeEventListener("mouseup", up); };
  }, [bump, bumpSoon, commit, finish, tell]);

  /** a map click. Returns true when the marking tools consumed it (the app then must not activate a tile) */
  const onClick = useCallback((lon: number, lat: number): boolean => {
    const s = S.current, d = D.current;
    if (s.tool === "polygon") {
      if (!s.info || !s.td || s.td.id !== s.info.id || !s.gate || s.picker) return true;
      const map = s.map.current!;
      const p = map.project([lon, lat]), q = d.verts.length ? map.project(d.verts[d.verts.length - 1]) : null;
      if (q && Math.hypot(p.x - q.x, p.y - q.y) < 4) return true;           // the second click of a double click
      d.verts.push([lon, lat]); bump();
      return true;
    }
    if (s.tool === "brush") return true;
    if (s.info && s.gate) {
      const { col, row, inside } = cellAt(s.info, lon, lat);
      if (inside) {
        const i = cellIdx(col, row);
        let hit: string | null = null;
        for (let k = s.marks.length - 1; k >= 0; k--) if (find(s.marks[k].cells, i) >= 0) { hit = s.marks[k].id; break; }
        setSelId(hit);
      }
    }
    return false;
  }, [bump]);

  // ---------------------------------------------------------------- keys
  const onKey = useCallback((e: KeyboardEvent): boolean => {
    const s = S.current, d = D.current, k = e.key, kl = k.toLowerCase();
    if (s.suspended) return false;
    if (s.picker) {
      const n9 = s.names?.n9 ?? [];
      if (!e.ctrlKey && !e.metaKey && !e.altKey) {
        if (/^[1-9]$/.test(k) && n9[Number(k) - 1]) { choose(n9[Number(k) - 1]); return true; }
        if (k === "Enter") { choose(s.picker.suggested); return true; }
        if (k === "Escape") { setPicker(null); return true; }
        return true;
      }
    }
    if (e.ctrlKey || e.metaKey) {
      if (kl === "z") { if (e.shiftKey) redoCmd(); else if (!popDraft(d, s.tool)) undoCmd(); else bump(); return true; }
      if (kl === "y") { redoCmd(); return true; }
      if (kl === "s") { s.onExport(); return true; }
      return false;
    }
    if (e.altKey) return false;
    const drafting = d.verts.length > 0 || d.strokes.length > 0;
    switch (kl) {
      case "l": setTool("polygon"); return true;
      case "b": setTool("brush"); return true;
      case "v": setTool("select"); return true;
      case "[": setBrushR((r) => Math.max(0, r - 1)); return true;
      case "]": setBrushR((r) => Math.min(3, r + 1)); return true;
      case "enter": if (s.tool !== "select") { finish(); return true; } return false;
      case "escape":
        if (drafting) { cancelDraft(); return true; }
        if (s.tool !== "select") { setTool("select"); return true; }
        if (s.selId) { setSelId(null); return true; }
        return false;
      case "backspace": case "delete":
        if (kl === "backspace" && s.tool === "polygon" && d.verts.length) { d.verts.pop(); bump(); return true; }
        if (s.selId && !drafting) { remove(s.selId); return true; }
        return false;
      default: return false;
    }
  }, [bump, cancelDraft, choose, finish, redoCmd, remove, setTool, undoCmd]);

  // ---------------------------------------------------------------- layers
  const geom = useRef(new WeakMap<Mark, LonLat[][][]>());
  // the stored marks: rebuilt only when a mark, the selection or the view changes (never on a mouse move, so a big mark
  // is not re-tessellated 60 times a second); the draft below is cheap and follows the cursor
  const markLayers = useMemo(() => {
    const t = a.info, lg = a.legend;
    if (!t || !lg || !a.gate) return [];
    const out: unknown[] = [];
    const items: { id: string; poly: LonLat[][]; col: number[] | undefined }[] = [];
    for (const m of marks) {
      let g = geom.current.get(m);
      if (!g) { g = outlinePolys(m.cells).map((p) => projectPoly(t, p)); geom.current.set(m, g); }
      g.forEach((poly) => items.push({ id: m.id, poly, col: lg.nine.colors[m.label] }));
    }
    const tex = { pickable: false, lineWidthUnits: "pixels", getPolygon: (d: { poly: LonLat[][] }) => d.poly } as const;
    if (items.length) {
      out.push(new PolygonLayer({ ...tex, id: "marks-fill", data: items, filled: true, stroked: false, getFillColor: (d: { col?: number[] }) => rgb(d.col, 48) } as never));
      out.push(new PolygonLayer({ ...tex, id: "marks-casing", data: items, filled: false, stroked: true, getLineWidth: 4, getLineColor: [0, 0, 0, 170] } as never));
      out.push(new PolygonLayer({ ...tex, id: "marks-line", data: items, filled: false, stroked: true, getLineWidth: 2, getLineColor: (d: { col?: number[] }) => rgb(lighten(d.col), 255) } as never));
      const sel = items.filter((d) => d.id === selId);
      if (sel.length) out.push(new PolygonLayer({ ...tex, id: "marks-selected", data: sel, filled: false, stroked: true, getLineWidth: 3, getLineColor: [255, 255, 255, 255] } as never));
    }
    return out;
  }, [marks, selId, a.info, a.legend, a.gate]);
  const draftLayers = useMemo(() => {
    const t = a.info;
    if (!t || !a.gate) return [];
    const out: unknown[] = [];
    const tex = { pickable: false, lineWidthUnits: "pixels", getPolygon: (d: { poly: LonLat[][] }) => d.poly } as const;
    const d = D.current;
    if (tool === "polygon" && d.verts.length) {
      const path = [...d.verts, ...(d.cursor && !picker ? [d.cursor] : [])];
      out.push(new PathLayer({ id: "draft-path", data: [path], getPath: (x: LonLat[]) => x, widthUnits: "pixels", getWidth: 2, getColor: [255, 255, 255, 255], pickable: false } as never));
      if (d.verts.length >= 3) out.push(new PathLayer({ id: "draft-close", data: [[d.verts[d.verts.length - 1], d.verts[0]]], getPath: (x: LonLat[]) => x, widthUnits: "pixels", getWidth: 1, getColor: [255, 255, 255, 120], pickable: false } as never));
      out.push(new ScatterplotLayer({ id: "draft-verts", data: d.verts, getPosition: (x: LonLat) => x, radiusUnits: "pixels", getRadius: 4, getFillColor: [255, 255, 255, 255], getLineColor: [0, 0, 0, 255], stroked: true, lineWidthUnits: "pixels", getLineWidth: 1, pickable: false } as never));
    }
    if (tool === "brush") {
      const all = new Set<number>(); d.strokes.forEach((s) => s.forEach((i) => all.add(i)));
      const strokeCol: [number, number, number, number] = d.mode === "erase" ? [255, 70, 70, 255] : d.mode === "add" ? [90, 255, 120, 255] : [255, 255, 255, 255];
      const draw = (id: string, cells: Set<number>, col: [number, number, number, number], fill: number) => {
        if (!cells.size) return;
        const data = outlinePolys([...cells]).map((p) => ({ poly: projectPoly(t, p) }));
        out.push(new PolygonLayer({ ...tex, id, data, filled: true, stroked: true, getLineWidth: 1.5, getLineColor: col, getFillColor: [col[0], col[1], col[2], fill] } as never));
      };
      draw("draft-cells", all, [255, 255, 255, 255], 70);
      draw("draft-stroke", d.cur, strokeCol, 90);
      if (d.cursor && !d.mode && !picker) {
        const { col, row } = cellAt(t, d.cursor[0], d.cursor[1]);
        if (inTile(col, row)) {
          const fp = brushOffsets(brushR).map(([dc, dr]) => [col + dc, row + dr]).filter(([c, r]) => inTile(c, r)).map(([c, r]) => cellIdx(c, r));
          const data = outlinePolys(fp).map((p) => ({ poly: projectPoly(t, p) }));
          out.push(new PolygonLayer({ ...tex, id: "brush-footprint", data, filled: false, stroked: true, getLineWidth: 1.5, getLineColor: [255, 255, 255, 230] } as never));
        }
      }
    }
    return out;
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ver, a.info, a.gate, tool, brushR, picker]);
  const layers = useMemo(() => [...markLayers, ...draftLayers], [markLayers, draftLayers]);

  const d = D.current;
  const draftCount = tool === "polygon" ? d.verts.length : new Set(d.strokes.flat()).size;
  return {
    tool, setTool, brushR, setBrushR, marks, selId, setSelId, picker, choose, cancelPicker: () => setPicker(null),
    layers, counts, msg, tell, undo: undoCmd, redo: redoCmd, remove, setOverride, zoomTo, onClick, onKey, finish, cancelDraft,
    importMarks, draftCount, drafting: draftCount > 0, errorTypes: ERROR_TYPES, hasNames: !!legendNames,
  };
}

function sortMarks(ms: Mark[]): Mark[] {
  return [...ms].sort((x, y) => x.created_at.localeCompare(y.created_at) || x.id.localeCompare(y.id));
}
/** Ctrl+Z inside a draft takes back the last vertex / the last stroke before it takes back a stored mark */
function popDraft(d: Draft, tool: ToolMode): boolean {
  if (tool === "polygon" && d.verts.length) { d.verts.pop(); return true; }
  if (tool === "brush" && d.strokes.length) { d.strokes.pop(); return true; }
  return false;
}
