import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import maplibregl from "maplibre-gl";
import { MapboxOverlay } from "@deck.gl/mapbox";
import { BitmapLayer, PolygonLayer } from "@deck.gl/layers";
import { getJSON, type Health, type Legend, type QueueResp, type TileInfo } from "./api";
import { cellAt, cellPolygon, MESH_N, meshQuads, pixelToLonLat, tileCentre, tileRing } from "./geo";
import { buildImage, DIM_ALPHA, isStable, namesOf, NODATA, type Read } from "./render";
import { loadTile, warm, type TileData } from "./tileData";
import { useAdhoc, useSeen, useStatuses, type Status } from "./store";
import { useMarking } from "./useMarking";
import { exportFiles, readImport, type ExportKind } from "./marksIO";
import { effectiveType, majorityOf, type Mark } from "./marks";
import * as marksDb from "./marksDb";
import { Picker } from "./Picker";

const GATE_Z = 14;
const PART_Z = 15.5;
type Imagery = "osm" | "eox2018" | "eox2024";
const IMAGERY: { id: Imagery; label: string; key: string }[] = [
  { id: "osm", label: "Map (OSM)", key: "1" },
  { id: "eox2018", label: "S2 cloudless 2018", key: "2" },
  { id: "eox2024", label: "S2 cloudless 2024", key: "3" },
];
const eox = (y: number) => `https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-${y}_3857/default/g/{z}/{y}/{x}.jpg`;
const STATUS_COL: Record<Status, [number, number, number]> = {
  unreviewed: [120, 150, 190], in_progress: [255, 190, 40], done: [70, 200, 110], skipped: [150, 150, 150],
};
const hex = (c: number[]) => `rgb(${c[0]},${c[1]},${c[2]})`;
const isEditable = (t: EventTarget | null) =>
  t instanceof HTMLInputElement || t instanceof HTMLTextAreaElement || t instanceof HTMLSelectElement ||
  (t instanceof HTMLElement && t.isContentEditable);

interface Entry { patch_id: string; tile: string }
interface Inspect { col: number; row: number; nine: number; four: number; top: [string, number][] }
interface Subs { id: string; bms: ImageBitmap[] }

function startParams() {
  const q = new URLSearchParams(location.search);
  const z = Number(q.get("z") ?? NaN);
  const imgp = q.get("img");
  const c = (q.get("c") ?? "").split(",").map(Number);
  return {
    tile: q.get("tile"),
    z: Number.isFinite(z) && z >= 0 && z <= 22 && q.get("z") !== "" ? z : null,
    img: IMAGERY.find((i) => i.id === imgp)?.id ?? ("eox2024" as Imagery),
    read: (q.get("read") === "4" ? "4" : "9") as Read,
    c: c.length === 2 && c.every(Number.isFinite) && Math.abs(c[1]) <= 85 && Math.abs(c[0]) <= 180 ? (c as [number, number]) : null,
  };
}

export function App() {
  const start = useMemo(startParams, []);
  const [legend, setLegend] = useState<Legend | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [queue, setQueue] = useState<QueueResp | null>(null);
  const [queueReady, setQueueReady] = useState(false);
  const [adhoc, setAdhoc] = useAdhoc();
  const [statuses, setStatuses] = useStatuses();
  const [seen, setSeen] = useSeen();

  const [imagery, setImagery] = useState<Imagery>(start.img);
  const [read, setRead] = useState<Read>(start.read);
  const [opacity, setOpacity] = useState(0.7);
  const [flicker, setFlicker] = useState(false);
  const [flickPhase, setFlickPhase] = useState(true);
  const [flickEpoch, setFlickEpoch] = useState(0);     // restarts the flicker clock when H is released
  const [hold, setHold] = useState(false);
  const [changeOnly, setChangeOnly] = useState(false);
  const [dimStable, setDimStable] = useState(true);
  const [help, setHelp] = useState(false);
  const [zoom, setZoom] = useState(start.z ?? (start.tile ? 15 : 12));
  const [urlReady, setUrlReady] = useState(false);

  const [activeId, setActiveId] = useState<string | null>(null);
  const [entryIdx, setEntryIdx] = useState(-1);
  const [td, setTd] = useState<TileData | null>(null);
  const [subs, setSubs] = useState<Subs | null>(null);
  const [load, setLoad] = useState<{ state: string; t0: number; err?: string } | null>(null);
  const [now, setNow] = useState(0);
  const [around, setAround] = useState<TileInfo[]>([]);
  const [inspect, setInspect] = useState<Inspect | null>(null);
  const [part, setPart] = useState<number | null>(null);

  const mapEl = useRef<HTMLDivElement>(null);
  const map = useRef<maplibregl.Map | null>(null);
  const overlay = useRef<MapboxOverlay | null>(null);
  const infos = useRef(new Map<string, TileInfo>());       // every tile geometry we have seen
  const abort = useRef<AbortController | null>(null);
  const actSeq = useRef(0);        // bumped by every activation: stale async work checks it
  const navSeq = useRef(0);        // bumped by every navigation request (click, Enter, arrows, queue)
  const hover = useRef<[number, number] | null>(null);
  const prevBms = useRef<ImageBitmap[]>([]);
  const [, bump] = useState(0);

  const info = (id: string | null) => (id ? infos.current.get(id) : undefined);
  const remember = (ts: TileInfo[]) => { ts.forEach((t) => infos.current.set(t.id, t)); bump((n) => n + 1); };

  // ---------------------------------------------------------------- queue
  const entries: Entry[] = useMemo(() => {
    const q = queue?.entries ?? [];
    const have = new Set(q.map((e) => e.tile));
    return [...q, ...adhoc.filter((a) => !have.has(a.tile))];
  }, [queue, adhoc]);
  const statusOf = (id: string): Status => statuses[id] ?? "unreviewed";
  const setStatus = (id: string, s: Status) => setStatuses((p) => ({ ...p, [id]: s }));
  const curEntry = entryIdx >= 0 && entries[entryIdx]?.tile === activeId ? entryIdx : entries.findIndex((e) => e.tile === activeId);

  useEffect(() => {
    getJSON<Legend>("/legend").then(setLegend).catch((e) => setLoad({ state: "error", t0: 0, err: String(e) }));
    getJSON<Health>("/health").then(setHealth).catch(() => {});
    getJSON<QueueResp>("/queue").then((q) => { remember(q.patches.flatMap((p) => p.tiles)); setQueue(q); })
      .catch((e) => console.warn("queue", e)).finally(() => setQueueReady(true));
  }, []);

  // only free-roam tiles join the ad-hoc queue: not queue tiles, and not a URL restore of one
  useEffect(() => {
    if (!queueReady || !activeId) return;
    if (queue?.entries.some((e) => e.tile === activeId)) return;
    setAdhoc((p) => (p.some((a) => a.tile === activeId) ? p : [...p, { patch_id: "free", tile: activeId }]));
  }, [queueReady, queue, activeId, setAdhoc]);

  // ---------------------------------------------------------------- activate a tile
  const activate = useCallback(async (id: string, opts?: { jump?: boolean | "centre"; known?: TileInfo; entry?: number }) => {
    const seq = ++actSeq.current;
    navSeq.current++;                                    // supersedes any click still resolving
    const live = () => actSeq.current === seq;
    abort.current?.abort();
    const ac = new AbortController();
    abort.current = ac;
    if (opts?.known) infos.current.set(id, opts.known);
    let ti = infos.current.get(id);
    setActiveId(id); setEntryIdx(opts?.entry ?? -1); setTd(null); setSubs(null); setPart(null); setInspect(null);
    setLoad({ state: "queued", t0: performance.now() });
    let poll: ReturnType<typeof setInterval> | undefined;
    try {
      if (!ti) { ti = await getJSON<TileInfo>(`/tile_info/${id}`, ac.signal); if (!live()) return; remember([ti]); }
      if (opts?.jump) {
        const [lon, lat] = tileCentre(ti);
        const m = map.current!;
        m.jumpTo(opts.jump === "centre" ? { center: [lon, lat] } : { center: [lon, lat], zoom: Math.max(m.getZoom(), GATE_Z + 0.5) });
      }
      setStatuses((p) => (p[id] ? p : { ...p, [id]: "in_progress" }));
      poll = setInterval(() => {
        getJSON<{ status: string }>(`/tile/${id}/status`, ac.signal).then((s) => {
          if (live()) setLoad((l) => (l && l.state !== "ready" && l.state !== "error" ? { ...l, state: s.status } : l));
        }).catch(() => {});
      }, 500);
      const data = await loadTile(id, ac.signal);
      if (!live()) return;
      setTd(data); setLoad((l) => ({ state: "ready", t0: l?.t0 ?? 0 }));
    } catch (e) {
      if (ac.signal.aborted || !live()) return;
      setLoad((l) => ({ state: "error", t0: l?.t0 ?? 0, err: String(e) }));
    } finally { clearInterval(poll); }
  }, [setStatuses]);

  // The tile at a lon/lat (click, Enter): the server resolves it; a newer navigation wins.
  const activateAt = useCallback(async (lon: number, lat: number) => {
    const my = ++navSeq.current;
    try {
      const t = await getJSON<TileInfo>(`/tile_at?lon=${lon}&lat=${lat}`);
      if (navSeq.current !== my) return;
      remember([t]);
      activate(t.id, { known: t, entry: entries.findIndex((x) => x.tile === t.id) });
    } catch (e) { if (navSeq.current === my) setLoad({ state: "error", t0: performance.now(), err: String(e) }); }
  }, [activate, entries]);

  // sub-bitmaps of the picture (one per mesh quad); the replaced ones are closed
  useEffect(() => {
    if (!td || !legend) return;
    let dead = false;
    const img = buildImage(td, legend, read, changeOnly, dimStable);
    const N = MESH_N;
    const s = td.w / N;
    Promise.all(Array.from({ length: N * N }, (_, k) =>
      createImageBitmap(img, (k % N) * s, Math.floor(k / N) * s, s, s, { premultiplyAlpha: "none" }))).then((bms) => {
      if (dead) bms.forEach((b) => b.close()); else setSubs({ id: td.id, bms });
    });
    return () => { dead = true; };
  }, [td, legend, read, changeOnly, dimStable]);
  useEffect(() => {
    const cur = subs?.bms ?? [], old = prevBms.current;
    prevBms.current = cur;
    old.forEach((b) => { if (!cur.includes(b)) b.close(); });
  }, [subs]);

  // warm the next queue tile (by the entry actually in use)
  useEffect(() => {
    if (!td || curEntry < 0) return;
    const nx = entries.slice(curEntry + 1).find((e) => e.tile !== td.id);
    if (nx) warm(nx.tile);
  }, [td, entries, curEntry]);

  useEffect(() => {
    if (!load || load.state === "ready" || load.state === "error") return;
    const t = setInterval(() => setNow(performance.now()), 200);
    return () => clearInterval(t);
  }, [load]);

  // ---------------------------------------------------------------- map
  useEffect(() => {
    const src = (tiles: string[], maxzoom: number, attribution: string) =>
      ({ type: "raster" as const, tiles, tileSize: 256, maxzoom, attribution });
    const m = new maplibregl.Map({
      container: mapEl.current!, center: (start.c ?? [10.75, 59.92]) as [number, number],
      zoom: start.z ?? (start.tile ? 15 : 12), maxZoom: 19, attributionControl: { compact: true },
      style: {
        version: 8,
        sources: {
          osm: src(["https://tile.openstreetmap.org/{z}/{x}/{y}.png"], 19, "© OpenStreetMap"),
          eox2018: src([eox(2018)], 14, "Sentinel-2 cloudless 2018 © EOX (Copernicus)"),
          eox2024: src([eox(2024)], 14, "Sentinel-2 cloudless 2024 © EOX (Copernicus)"),
        },
        layers: IMAGERY.map((i) => ({ id: i.id, type: "raster" as const, source: i.id, layout: { visibility: "none" as const } })),
      },
    });
    const ov = new MapboxOverlay({ interleaved: false, layers: [] });
    m.addControl(ov as unknown as maplibregl.IControl);
    m.on("move", () => setZoom((z) => (Math.abs(z - m.getZoom()) > 0.01 ? m.getZoom() : z)));
    m.on("mousemove", (e) => { hover.current = [e.lngLat.lng, e.lngLat.lat]; });
    m.on("mouseout", () => { hover.current = null; setInspect(null); });
    map.current = m; overlay.current = ov;
    (window as unknown as { __map: maplibregl.Map }).__map = m;
    return () => { m.remove(); map.current = null; };
  }, [start]);

  useEffect(() => {
    const m = map.current; if (!m) return;
    const go = () => IMAGERY.forEach((i) => m.setLayoutProperty(i.id, "visibility", i.id === imagery ? "visible" : "none"));
    if (m.isStyleLoaded()) go(); else m.once("load", go);
  }, [imagery]);

  // tile grid hint below the gate: the tile at screen centre and its 8 neighbours (a late answer is dropped)
  useEffect(() => {
    const m = map.current; if (!m) return;
    let t: ReturnType<typeof setTimeout>, latest = 0;
    const upd = () => {
      clearTimeout(t);
      t = setTimeout(() => {
        const my = ++latest;
        if (m.getZoom() < 8) return setAround([]);
        const c = m.getCenter();
        getJSON<{ tiles: TileInfo[] }>(`/tiles_around?lon=${c.lng}&lat=${c.lat}`)
          .then((r) => { if (my === latest) { remember(r.tiles); setAround(r.tiles); } })
          .catch(() => { if (my === latest) setAround([]); });
      }, 250);
    };
    m.on("moveend", upd); upd();
    return () => { latest = Infinity; clearTimeout(t); m.off("moveend", upd); };
  }, []);

  // ---------------------------------------------------------------- URL
  const activeInfo = info(activeId);
  const mk = useMarking({
    map, info: activeInfo, td, legend, patchId: entries[curEntry]?.patch_id ?? "free", gate: zoom >= GATE_Z,
    precision: health?.precision ?? "unknown", suspended: help, onExport: () => exportRef.current(["cells", "polygons", "review"]),
  });
  const exportRef = useRef<(k: ExportKind[]) => void>(() => {});
  const fileEl = useRef<HTMLInputElement>(null);
  const names = (c: Record<string, string>) => Object.entries(c).sort((a, b) => Number(a[0]) - Number(b[0])).map((x) => x[1]);
  exportRef.current = async (kinds) => {
    if (!legend) return;
    try {
      const all = await marksDb.allMarks();
      const patch = new Map<string, string>();
      entries.forEach((e) => { if (!patch.has(e.tile)) patch.set(e.tile, e.patch_id); });
      const ids = new Set<string>([...entries.map((e) => e.tile), ...Object.keys(statuses), ...all.map((m) => m.tile_id)]);
      const tiles = [...ids].map((t) => ({ tile_id: t, patch_id: patch.get(t) ?? "free", status: statuses[t] ?? "unreviewed", seen_parts: seen[t] ?? [] }));
      const files = exportFiles(kinds, {
        marks: all, tiles, legend: { nine: names(legend.nine.codes), four: names(legend.four.codes) },
        model: { name: legend.model, sha256: legend.model_sha256 ?? health?.model_sha256 ?? "", precision: legend.precision ?? health?.precision ?? "unknown" },
      });
      mk.tell(`exported ${all.length} marks (${all.reduce((n, m) => n + m.cells.length, 0)} cells) in ${files.join(", ")}`);
    } catch (e) { mk.tell(`export failed: ${e}`); }
  };
  const doImport = async (files: File[]) => {
    if (!legend || !files.length) return;
    try {
      const r = await readImport(files, { names9: names(legend.nine.codes), names4: names(legend.four.codes) });
      const res = await mk.importMarks(r.marks);
      const valid = new Set<string>(["unreviewed", "in_progress", "done", "skipped"]);
      const st = Object.entries(r.statuses).filter(([, v]) => valid.has(v)) as [string, Status][];
      const changed = st.filter(([t, v]) => (statuses[t] ?? "unreviewed") !== v).length;
      if (st.length) setStatuses((p) => ({ ...p, ...Object.fromEntries(st) }));
      if (Object.keys(r.seen).length) setSeen((p) => ({ ...p, ...r.seen }));
      mk.tell([`import: ${res.added} marks added, ${res.replaced} replaced (same mark_id)`, st.length ? `${st.length} tile statuses read, ${changed} changed` : "", ...r.notes].filter(Boolean).join("; "));
    } catch (e) { mk.tell(`import failed: ${e}`); }
  };
  // restore ?tile= once, and only then let the URL be rewritten
  const restored = useRef(false);
  useEffect(() => {
    if (restored.current) return;
    restored.current = true;
    if (start.tile) activate(start.tile, { jump: start.c ? false : "centre" });
    setUrlReady(true);
  }, [start, activate]);
  useEffect(() => {
    const m = map.current; if (!m || !urlReady) return;
    const upd = () => {
      const c = m.getCenter(), q = new URLSearchParams();
      if (activeId) q.set("tile", activeId);
      q.set("z", m.getZoom().toFixed(2)); q.set("read", read); q.set("img", imagery);
      q.set("c", `${c.lng.toFixed(5)},${c.lat.toFixed(5)}`);
      history.replaceState(null, "", "?" + q.toString());
    };
    upd(); m.on("moveend", upd);
    return () => { m.off("moveend", upd); };
  }, [urlReady, activeId, read, imagery]);

  // ---------------------------------------------------------------- inspector: exact cell, from the decoded bands
  useEffect(() => {
    if (!td || !activeInfo || !legend || zoom < GATE_Z) { setInspect(null); return; }
    let raf = 0, last: [number, number] | null = null;
    const names9 = Object.entries(legend.nine.codes).sort((a, b) => Number(a[0]) - Number(b[0])).map((x) => x[1]);
    const tick = () => {
      raf = requestAnimationFrame(tick);
      const h = hover.current;
      if (h === last) return;
      last = h;
      if (!h) return setInspect(null);
      const { col, row, inside } = cellAt(activeInfo, h[0], h[1]);
      if (!inside) return setInspect(null);
      const i = row * td.w + col;
      const top = names9.map((n, k) => [n, td.bands[2 + k][i]] as [string, number])
        .filter((x) => x[1] !== NODATA).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([n, p]) => [n, p / 250] as [string, number]);
      setInspect({ col, row, nine: td.bands[0][i], four: td.bands[1][i], top });
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [td, activeInfo, legend, zoom]);

  // click inside the active tile only inspects; elsewhere it activates that tile
  const clickRef = useRef<(lon: number, lat: number) => void>(() => {});
  clickRef.current = (lon, lat) => {
    if (mk.onClick(lon, lat)) return;
    if (activeInfo && zoom >= GATE_Z && cellAt(activeInfo, lon, lat).inside) return;
    activateAt(lon, lat);
  };
  useEffect(() => {
    const m = map.current!;
    const h = (e: maplibregl.MapMouseEvent) => clickRef.current(e.lngLat.lng, e.lngLat.lat);
    m.on("click", h);
    return () => { m.off("click", h); };
  }, []);

  // ---------------------------------------------------------------- navigation
  const goQueue = useCallback((dir: 1 | -1) => {
    if (!entries.length) return;
    let j = curEntry >= 0 ? curEntry : dir === 1 ? -1 : entries.length;
    for (let k = 0; k < entries.length; k++) {
      j = (j + dir + entries.length) % entries.length;
      if (entries[j].tile !== activeId) break;
    }
    activate(entries[j].tile, { jump: true, entry: j });
  }, [entries, curEntry, activeId, activate]);

  const goAdjacent = useCallback(async (dx: number, dy: number) => {
    const here = activeInfo ?? around[0];
    if (!here) return;
    const my = ++navSeq.current;
    const [clon, clat] = tileCentre(here);
    try {
      const r = await getJSON<{ tiles: TileInfo[] }>(`/tiles_around?lon=${clon}&lat=${clat}`);
      if (navSeq.current !== my) return;
      remember(r.tiles);
      let best: TileInfo | null = null, bs = -Infinity;
      for (const t of r.tiles) {
        if (t.id === here.id) continue;
        const [lo, la] = tileCentre(t);
        const ex = (lo - clon) * Math.cos(clat * Math.PI / 180), ny = la - clat, n = Math.hypot(ex, ny);
        const s = (ex * dx + ny * dy) / n;
        if (s > bs) { bs = s; best = t; }
      }
      if (best && bs > 0.7) activate(best.id, { jump: true, known: best, entry: entries.findIndex((x) => x.tile === best!.id) });
    } catch { /* offline / no coverage: stay */ }
  }, [activeInfo, around, activate, entries]);

  const gotoPart = useCallback((k: number) => {
    if (!activeInfo || !activeId) return;
    setPart(k);
    setSeen((p) => ({ ...p, [activeId]: [...new Set([...(p[activeId] ?? []), k])] }));
    const [lon, lat] = pixelToLonLat(activeInfo, ((k % 4) + 0.5) * 256, (Math.floor(k / 4) + 0.5) * 256);
    map.current?.easeTo({ center: [lon, lat], zoom: PART_Z, duration: 250 });
  }, [activeInfo, activeId, setSeen]);
  const nextPart = useCallback((dir: 1 | -1 = 1) => {
    if (!activeId) return;
    const got = new Set(seen[activeId] ?? []);
    let k = part ?? (dir === 1 ? -1 : 16);
    for (let n = 0; n < 16; n++) { k = (k + dir + 16) % 16; if (!got.has(k)) break; }
    gotoPart(k);
  }, [activeId, part, seen, gotoPart]);

  // ---------------------------------------------------------------- keyboard
  const keyRef = useRef<(e: KeyboardEvent) => void>(() => {});
  keyRef.current = (e) => {
    if (isEditable(e.target)) return;
    if (mk.onKey(e)) { e.preventDefault(); return; }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key;
    const arrow = ({ ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] } as Record<string, number[]>)[k];
    if (arrow && e.shiftKey) { e.preventDefault(); goAdjacent(arrow[0], arrow[1]); return; }
    let handled = true;
    switch (k.toLowerCase()) {
      case "1": setImagery("osm"); break;
      case "2": setImagery("eox2018"); break;
      case "3": setImagery("eox2024"); break;
      case "t": setRead((r) => (r === "9" ? "4" : "9")); break;
      case "f": setFlicker((x) => !x); break;
      case "c": setChangeOnly((x) => !x); break;
      case "g": setDimStable((x) => !x); break;
      case "h": setHold(true); break;
      case "n": goQueue(1); break;
      case "p": goQueue(-1); break;
      case "d": if (activeId) setStatus(activeId, "done"); break;
      case "s": if (activeId) setStatus(activeId, "skipped"); break;
      case " ": nextPart(e.shiftKey ? -1 : 1); break;
      case "enter": { const c = map.current!.getCenter(); activateAt(c.lng, c.lat); break; }
      case "?": setHelp((x) => !x); break;
      case "escape": setHelp(false); break;
      default: handled = false;
    }
    if (handled) e.preventDefault();
  };
  useEffect(() => {
    const d = (e: KeyboardEvent) => keyRef.current(e);
    const rel = () => { setHold(false); setFlickPhase(true); setFlickEpoch((n) => n + 1); };
    const u = (e: KeyboardEvent) => { if (e.key.toLowerCase() === "h") rel(); };
    const b = rel;
    window.addEventListener("keydown", d); window.addEventListener("keyup", u); window.addEventListener("blur", b);
    return () => { window.removeEventListener("keydown", d); window.removeEventListener("keyup", u); window.removeEventListener("blur", b); };
  }, []);

  useEffect(() => {
    if (!flicker) { setFlickPhase(true); return; }
    const t = setInterval(() => setFlickPhase((p) => !p), 500);
    return () => clearInterval(t);
  }, [flicker, flickEpoch]);

  // ---------------------------------------------------------------- deck layers
  const gate = zoom >= GATE_Z;
  const shown = !!subs && subs.id === activeId && !!activeInfo && gate && !hold && (!flicker || flickPhase);
  const quads = useMemo(() => (activeInfo ? meshQuads(activeInfo) : []), [activeInfo]);
  const rings = useRef(new Map<string, [number, number][]>());
  const ringOf = (t: TileInfo) => {
    let r = rings.current.get(t.id);
    if (!r) { r = tileRing(t); rings.current.set(t.id, r); }
    return r;
  };
  useEffect(() => {
    const layers: unknown[] = [];
    const outlines = new Map<string, TileInfo>();
    for (const t of around) outlines.set(t.id, t);
    for (const e of entries) { const t = infos.current.get(e.tile); if (t) outlines.set(t.id, t); }
    if (activeInfo) outlines.set(activeInfo.id, activeInfo);
    const inQueue = new Set(entries.map((e) => e.tile));
    layers.push(new PolygonLayer<TileInfo>({
      id: "outlines", data: [...outlines.values()], filled: false, stroked: true, lineWidthUnits: "pixels",
      getPolygon: ringOf,
      getLineColor: (t) => {
        if (t.id === activeId) return [76, 194, 255, 255];
        const inQ = inQueue.has(t.id);
        return [...(inQ ? STATUS_COL[statusOf(t.id)] : [200, 200, 200]), gate ? 90 : inQ ? 230 : 130] as [number, number, number, number];
      },
      getLineWidth: (t) => (t.id === activeId ? 3 : 1.5),
      updateTriggers: { getLineColor: [activeId, statuses, gate, entries], getLineWidth: [activeId] },
    }));
    if (activeInfo && subs && subs.id === activeInfo.id && gate) {
      quads.forEach((q, k) => layers.unshift(new BitmapLayer({
        id: `model-${activeInfo.id}-${q.i}-${q.j}`, image: subs.bms[k], bounds: q.bounds as never,
        opacity, visible: shown, pickable: false,
        textureParameters: { minFilter: "nearest", magFilter: "nearest", mipmapFilter: "none", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" } as never,
      })));
    }
    layers.push(...mk.layers);
    if (inspect && activeInfo && mk.tool !== "brush") {
      layers.push(new PolygonLayer({
        id: "cell", data: [0], filled: false, stroked: true, lineWidthUnits: "pixels", getLineWidth: 2,
        getPolygon: () => cellPolygon(activeInfo, inspect.col, inspect.row), getLineColor: [255, 255, 255, 255],
      }));
    }
    overlay.current?.setProps({ layers: layers as never });
    (window as unknown as { __layers: unknown }).__layers = (layers as { id: string; props: { visible?: boolean } }[]).map((l) => ({ id: l.id, visible: l.props.visible !== false }));
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [around, entries, activeInfo, activeId, subs, quads, gate, opacity, shown, statuses, inspect, mk.layers, mk.tool]);

  // ---------------------------------------------------------------- UI
  const uniq = useMemo(() => [...new Set(entries.map((e) => e.tile))], [entries]);
  const done = uniq.filter((t) => statusOf(t) === "done").length;
  const elapsed = load && load.t0 && load.state !== "ready" && load.state !== "error" ? ((now || performance.now()) - load.t0) / 1000 : 0;
  const lg = legend ? namesOf(legend, read) : null;
  const seenSet = new Set(activeId ? seen[activeId] ?? [] : []);
  const label = (name: string, col?: number[]) => (<><span className="sw" style={{ background: col ? hex(col) : "#888" }} />{name}</>);

  return (
    <div className="app" data-overlay={shown ? "1" : "0"} data-zoom={zoom.toFixed(2)} data-load={load?.state ?? ""}
      data-tool={mk.tool} data-marks={mk.marks.length} data-draft={mk.draftCount} data-picker={mk.picker ? "1" : "0"} data-sel={mk.selId ?? ""}
      data-read={read} data-imagery={imagery} data-dim={dimStable ? "1" : "0"} data-changeonly={changeOnly ? "1" : "0"}>
      <div className="map">
        <div id="map" ref={mapEl} />
        {!gate && <div className="hint">Zoom in to z {GATE_Z} to see the model (now z {zoom.toFixed(1)}). Click a tile or press <kbd>Enter</kbd> to activate it.</div>}
        {gate && !activeId && <div className="hint">Click inside a tile, or press <kbd>Enter</kbd>, to make it active.</div>}
        {load && load.state !== "ready" && (
          <div className="badge">
            {load.state === "error" ? <span className="err">{load.err}</span> : <>tile {load.state}, {elapsed.toFixed(1)} s</>}
          </div>
        )}
      </div>
      <div className="side">
        <section>
          <h3>Imagery</h3>
          <div className="row">
            {IMAGERY.map((i) => (
              <button key={i.id} className={imagery === i.id ? "on" : ""} onClick={() => setImagery(i.id)}>
                <kbd>{i.key}</kbd> {i.label}
              </button>
            ))}
          </div>
        </section>
        <section>
          <h3>Model overlay{legend ? ` (${legend.model})` : ""}</h3>
          <div className="row">
            <button className={read === "9" ? "on" : ""} onClick={() => setRead("9")}>9-class</button>
            <button className={read === "4" ? "on" : ""} onClick={() => setRead("4")}>4-class</button>
            <span><kbd>T</kbd></span>
            <button className={flicker ? "on" : ""} onClick={() => setFlicker((x) => !x)}><kbd>F</kbd> flicker</button>
            <button className={changeOnly ? "on" : ""} onClick={() => setChangeOnly((x) => !x)}><kbd>C</kbd> change only</button>
            <button className={dimStable ? "on" : ""} onClick={() => setDimStable((x) => !x)}><kbd>G</kbd> dim stable</button>
          </div>
          <div className="row" style={{ marginTop: 6 }}>
            opacity <input type="range" min={0} max={1} step={0.05} value={opacity}
              onChange={(e) => setOpacity(Number(e.target.value))} onPointerUp={(e) => e.currentTarget.blur()} />
            <span>hold <kbd>H</kbd> to hide</span>
          </div>
          {lg && (
            <div style={{ marginTop: 6 }}>
              {Object.entries(lg.codes).map(([code, name]) => (
                <div key={code} style={{ opacity: changeOnly && isStable(name, read) ? 0.3 : dimStable && isStable(name, read) ? 0.6 : 1 }}>{label(name, lg.colors[name])}</div>
              ))}
            </div>
          )}
        </section>
        <section>
          <h3>Pixel</h3>
          {inspect && legend ? (
            <div data-testid="inspector">
              <div>col {inspect.col}, row {inspect.row}</div>
              <div>9: {inspect.nine === NODATA ? "no data" : label(legend.nine.codes[inspect.nine] ?? `code ${inspect.nine}`, legend.nine.colors[legend.nine.codes[inspect.nine]])}</div>
              <div>4: {inspect.four === NODATA ? "no data" : label(legend.four.codes[inspect.four] ?? `code ${inspect.four}`, legend.four.colors[legend.four.codes[inspect.four]])}</div>
              {inspect.top.map(([n, p]) => <div key={n} style={{ color: "var(--dim)" }}>{(p * 100).toFixed(0)}% {n}</div>)}
            </div>
          ) : <div style={{ color: "var(--dim)" }}>hover the active tile (z ≥ {GATE_Z})</div>}
        </section>
        <section data-testid="marking">
          <h3>Marking</h3>
          <div className="row">
            <button className={mk.tool === "select" ? "on" : ""} onClick={(e) => { mk.setTool("select"); e.currentTarget.blur(); }}><kbd>V</kbd> select</button>
            <button className={mk.tool === "polygon" ? "on" : ""} onClick={(e) => { mk.setTool("polygon"); e.currentTarget.blur(); }}><kbd>L</kbd> polygon</button>
            <button className={mk.tool === "brush" ? "on" : ""} onClick={(e) => { mk.setTool("brush"); e.currentTarget.blur(); }}><kbd>B</kbd> brush</button>
            <span style={{ color: "var(--dim)" }}>radius <button onClick={() => mk.setBrushR((r) => Math.max(0, r - 1))}>[</button> <b data-testid="brushr">{mk.brushR}</b> <button onClick={() => mk.setBrushR((r) => Math.min(3, r + 1))}>]</button></span>
          </div>
          {mk.tool !== "select" && (
            <div style={{ marginTop: 4, color: "var(--dim)" }}>
              {mk.tool === "polygon" ? "click vertices; Enter or double-click closes, Backspace drops one, Esc cancels" : "drag to paint; Enter finishes; Alt-drag erases from, Shift-drag adds to, the selected mark"}
              {mk.drafting && <div style={{ color: "var(--fg)" }}>draft: {mk.draftCount} {mk.tool === "polygon" ? "vertices" : "cells"} <button onClick={(e) => { mk.finish(); e.currentTarget.blur(); }}>label it (Enter)</button> <button onClick={(e) => { mk.cancelDraft(); e.currentTarget.blur(); }}>discard (Esc)</button></div>}
            </div>
          )}
          {!activeInfo && <div style={{ color: "var(--dim)", marginTop: 4 }}>activate a tile to mark it</div>}
          {mk.msg && <div className="msg" data-testid="mark-msg">{mk.msg}</div>}
        </section>
        <section data-testid="marklist">
          <h3>Marks on this tile ({mk.marks.length})</h3>
          <div className="row" style={{ marginBottom: 4 }}>
            <button onClick={(e) => { mk.undo(); e.currentTarget.blur(); }}>undo <kbd>Ctrl Z</kbd></button>
            <button onClick={(e) => { mk.redo(); e.currentTarget.blur(); }}>redo <kbd>Ctrl ⇧ Z</kbd></button>
          </div>
          <div className="marks">
            {mk.marks.map((m: Mark) => (
              <div key={m.id} data-mark={m.id} className={`mk ${m.id === mk.selId ? "sel" : ""}`} onClick={() => mk.zoomTo(m.id)}>
                <div className="row">
                  <span className="sw" style={{ background: legend ? hex(legend.nine.colors[m.label] ?? [136, 136, 136]) : "#888" }} />
                  <b>{m.label}</b>
                  <span style={{ marginLeft: "auto", color: "var(--dim)" }}>{m.cells.length} cells</span>
                  <button title="delete (Delete)" onClick={(e) => { e.stopPropagation(); mk.remove(m.id); }}>×</button>
                </div>
                <div className="row" style={{ color: "var(--dim)" }}>
                  <select value={m.override ?? ""} data-testid="override" onClick={(e) => e.stopPropagation()}
                    onChange={(e) => { mk.setOverride(m.id, (e.target.value || null) as never); e.currentTarget.blur(); }}>
                    <option value="">{majorityOf(m)} (majority)</option>
                    {mk.errorTypes.map((t) => <option key={t} value={t}>{t}</option>)}
                  </select>
                  <span>{m.tool} · {m.created_at.slice(11, 16)}</span>
                  {m.override && <span title="the majority of the cells">majority {majorityOf(m)}</span>}
                </div>
              </div>
            ))}
            {!mk.marks.length && <div style={{ color: "var(--dim)" }}>none yet</div>}
          </div>
        </section>
        <section>
          <h3>Export / import</h3>
          <div className="row">
            <button onClick={() => exportRef.current(["cells"])}>cells CSV</button>
            <button onClick={() => exportRef.current(["polygons"])}>polygons GeoJSON</button>
            <button onClick={() => exportRef.current(["review"])}>review JSON</button>
            <button onClick={() => exportRef.current(["cells", "polygons", "review"])}>all <kbd>Ctrl S</kbd></button>
            <button onClick={() => fileEl.current?.click()}>import…</button>
            <input ref={fileEl} type="file" multiple accept=".csv,.json,.geojson" style={{ display: "none" }} data-testid="import"
              onChange={(e) => { const f = [...(e.target.files ?? [])]; e.target.value = ""; doImport(f); }} />
          </div>
          <div style={{ color: "var(--dim)", marginTop: 4 }}>all tiles, from this browser's store. Import merges by mark_id.</div>
        </section>
        <section>
          <h3>Active tile</h3>
          {activeInfo ? (
            <>
              <div style={{ wordBreak: "break-all" }}>{activeInfo.id} ({activeInfo.zone})</div>
              <div>{entries[curEntry]?.patch_id ?? "free"} · {statusOf(activeInfo.id)} · {load?.state}</div>
              <div className="row" style={{ marginTop: 4 }}>
                <button onClick={() => setStatus(activeInfo.id, "done")}><kbd>D</kbd> done</button>
                <button onClick={() => setStatus(activeInfo.id, "skipped")}><kbd>S</kbd> skip</button>
                <button onClick={() => setStatus(activeInfo.id, "in_progress")}>reopen</button>
              </div>
              <div className="row" style={{ marginTop: 6, alignItems: "flex-start" }}>
                <div className="mini">
                  {Array.from({ length: 16 }, (_, k) => (
                    <div key={k} data-part={k} className={`${seenSet.has(k) ? "seen" : ""} ${part === k ? "cur" : ""}`}
                      onClick={() => gotoPart(k)} />
                  ))}
                </div>
                <div style={{ color: "var(--dim)" }}><kbd>Space</kbd> next part<br />{seenSet.size}/16 seen</div>
              </div>
            </>
          ) : <div style={{ color: "var(--dim)" }}>none</div>}
        </section>
        <section>
          <h3>Queue {done}/{uniq.length} tiles done{curEntry >= 0 ? ` · at ${curEntry + 1}/${entries.length}` : ""}</h3>
          <div className="row" style={{ marginBottom: 4 }}>
            <button onClick={() => goQueue(-1)}><kbd>P</kbd> prev</button>
            <button onClick={() => goQueue(1)}><kbd>N</kbd> next</button>
            <button onClick={() => setHelp(true)}><kbd>?</kbd> help</button>
          </div>
          <div className="queue">
            {entries.map((e, i) => {
              const s = statusOf(e.tile);
              return (
                <div key={e.patch_id + e.tile + i} className={`qi ${i === curEntry ? "active" : ""}`}
                  onClick={() => activate(e.tile, { jump: true, entry: i })}>
                  <span className="dot" style={{ background: hex(STATUS_COL[s]) }} />
                  <span style={{ width: 80 }}>{e.patch_id}</span>
                  <span style={{ color: "var(--dim)" }}>{e.tile.split("_").slice(-2).join(" ")}</span>
                  {mk.counts[e.tile] ? <span className="nmarks" data-testid="qcount">{mk.counts[e.tile]} mark{mk.counts[e.tile] > 1 ? "s" : ""}</span> : null}
                  <span style={{ marginLeft: "auto", color: "var(--dim)" }}>{s.replace("_", " ")}</span>
                </div>
              );
            })}
            {!entries.length && <div className="qi">{queueReady ? "queue empty" : "loading queue…"}</div>}
          </div>
        </section>
      </div>
      {mk.picker && legend && mk.hasNames && (
        <Picker names={Object.entries(legend.nine.codes).sort((x, y) => Number(x[0]) - Number(y[0])).map((x) => x[1])} colors={legend.nine.colors}
          suggested={mk.picker.suggested} n={mk.picker.n} onChoose={mk.choose} onCancel={mk.cancelPicker} />
      )}
      {help && (
        <div className="help" onClick={() => setHelp(false)}>
          <div>
            <h3>Keys</h3>
            <table><tbody>
              {[["1 2 3", "imagery: map / S2 2018 / S2 2024"], ["T", "9-class / 4-class"], ["H (hold)", "hide the model"], ["F", "flicker the model (~1 Hz)"],
                ["C", "change only: hide every pixel whose NINE-class label is stable (X -> X), in either read"],
                ["G", `dim stable (default on): stable pixels at ${Math.round(DIM_ALPHA * 100)}% of the overlay opacity, change at full`],
                ["Enter / click", "make the tile at screen centre / click active"],
                ["Shift + arrows", "adjacent tile"], ["N / P", "next / previous queue tile"], ["Space (Shift)", "next (previous) unseen part, 4x4"],
                ["D / S", "mark tile done / skipped"],
                ["V / L / B", "marking: select (pan) / polygon / brush on the active tile"],
                ["L: click, Enter", "polygon: click vertices; Enter or double-click closes; Backspace drops a vertex; Esc cancels"],
                ["B: drag, Enter", "brush: drag paints; Enter finishes; Shift-drag adds to / Alt-drag erases from the selected mark"],
                ["[ / ]", "brush radius 0-3 cells"],
                ["1-9 (picker open)", "choose the true nine-class label; Enter takes the highlighted (last used)"],
                ["Delete", "delete the selected mark (click a mark in select mode, or in the list)"],
                ["Ctrl Z / Ctrl Shift Z", "undo / redo (in a draft: last vertex / stroke)"], ["Ctrl S", "export cells CSV, polygons GeoJSON and review JSON"],
                ["?", "this help"]].map(([a, b]) => (
                <tr key={a}><td><kbd>{a}</kbd></td><td>{b}</td></tr>))}
            </tbody></table>
          </div>
        </div>
      )}
    </div>
  );
}
