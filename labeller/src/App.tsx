import { BitmapLayer, PathLayer, PolygonLayer, ScatterplotLayer } from "@deck.gl/layers";
import { MapLibreOverlay } from "@deck.gl/maplibre";
import { LoadingWidget } from "@deck.gl/widgets";
import {
  COLORMAP_INDEX,
  createColormapTexture,
  decodeColormapSprite,
} from "@developmentseed/deck.gl-raster/gpu-modules";
import colormapsPngUrl from "@developmentseed/deck.gl-raster/gpu-modules/colormaps.png";
import type { GetTileDataOptions } from "@developmentseed/deck.gl-zarr";
import { ZarrLayer, ZarrSource } from "@developmentseed/deck.gl-zarr";
import type { Device, Texture } from "@luma.gl/core";
import { DeckGlOverlay, loadingWidgetProps } from "./shared/index.js";
import "@deck.gl/widgets/stylesheet.css";
import "maplibre-gl/dist/maplibre-gl.css";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { MapLayerMouseEvent, MapRef } from "react-map-gl/maplibre";
import { Map as MaplibreMap } from "react-map-gl/maplibre";
import * as zarr from "zarrita";
import { fetchBandLabels } from "./aef/band-labels.js";
import { MIN_ZOOM, VARIABLE, YEAR_IDX_2018, YEAR_ORIGIN, ZARR_URL } from "./aef/constants.js";
import type { FeatureSet } from "./aef/dequantize.js";
import { featureDims, readPixelFeature } from "./aef/dequantize.js";
import type { AefTileData } from "./aef/get-tile-data.js";
import { loadTile } from "./aef/get-tile-data.js";
import { locatePixel } from "./aef/locate-pixel.js";
import type { Location } from "./aef/locations.js";
import { LOCATIONS } from "./aef/locations.js";
import type { RgbSettings, TileView } from "./aef/render-tile.js";
import { BACKDROP_BRIGHTNESS, makeRenderTile } from "./aef/render-tile.js";
import { buildSelection } from "./aef/selection.js";
import { emeans } from "./analysis/emeans.js";
import { sphericalKMeans } from "./analysis/kmeans.js";
import type { LogisticOptions } from "./analysis/logistic.js";
import { DEFAULT_LOGISTIC_OPTIONS, fitLogistic } from "./analysis/logistic.js";
import { samplePixels } from "./analysis/sample-pixels.js";
import type { AnalysisStatus } from "./analysis/tile-analysis.js";
import { TileAnalysis } from "./analysis/tile-analysis.js";
import type { AnalysisTask } from "./onnx/model-runner.js";
import type { Backend } from "./onnx/runtime.js";
import { backendName, onBackendChange } from "./onnx/runtime.js";
import { ClassifierNotice } from "./ui/classifier-notice.js";
import type { S2Cell } from "./label/cell.js";
import { s2Cell } from "./label/cell.js";
import { transitionRgb } from "./label/classes.js";
import type { KeyActions } from "./label/keys.js";
import { useLabelKeys } from "./label/keys.js";
import type { Draft, LabelRecord } from "./label/store.js";
import {
  BATCH_ID, buildPolygonRecord, buildRecord, CAMPAIGN, cellCentre, cellId, cellRing, downloadText, draftFromRecord,
  emptyDraft, isPolygonRecord, loadExpert, loadLabels, mergeImport, normaliseDraft, orderedIds, parseCSV,
  persistLabels, recordFromExport, saveable, saveExpert, toCSV,
} from "./label/store.js";
import { secondsOnPoint, startPoint } from "./label/timer.js";
import { HelpOverlay } from "./ui/help-overlay.js";
import { LabelPanel } from "./ui/label-panel.js";
import type { ClusterFit, FitMethod, LabeledPoint, Mode } from "./ui/control-panel.js";
import { ControlPanel } from "./ui/control-panel.js";
import { ZoomNotice } from "./ui/zoom-notice.js";
// ── step 2 ──
import "./layers/layers.css";
import type { ImageryApi } from "./layers/imagery.js";
import { DECK_FLOOR, mountImagery } from "./layers/imagery.js";
import { googleEarthUrl, waybackSiteUrl } from "./layers/links.js";
import { cellsCsv, cellsOfRecord, polygonsGeoJSON } from "./label/export.js";
import type { LonLat, PolyCells } from "./label/polygon.js";
import { cellsOfRuns, pointInRing, polygonCells, ringFromWkt } from "./label/polygon.js";
import { PatchPicker } from "./ui/patch-picker.js";
import type { StripPatch } from "./ui/patch-strip.js";
import { PatchStrip } from "./ui/patch-strip.js";
import type { IndexEntry, PatchMap } from "./patchmap/load.js";
import { classAt, classAtUtmCell, fetchIndex, loadPatch, loadProbs, NODATA, PROB_SCALE } from "./patchmap/load.js";
import type { QuadImage } from "./patchmap/render.js";
import type { PatchFilter, PatchLayerKind } from "./patchmap/render.js";
import { buildQuadImages, closeQuadImages, probColor } from "./patchmap/render.js";

const DEFAULT_LOCATION = LOCATIONS[0]!;
const DEFAULT_YEAR_IDX = 8; // 2025
/** Zoom used when a saved label is flown to: a 10 m cell is a few pixels wide here. */
const CELL_ZOOM = 17;
const DEFAULT_RGB: RgbSettings = {
  rBandIdx: 0,
  gBandIdx: 16,
  bBandIdx: 32,
  rescaleMin: -0.3,
  rescaleMax: 0.3,
};
/** Pixels sampled from the loaded tiles to fit k-means. */
/**
 * Where similarity looks for its first query, as fractions of the map's width
 * and height: the middle, then points around it.
 */
const AUTO_QUERY_POINTS: readonly [number, number][] = [
  [0.5, 0.5],
  [0.4, 0.5],
  [0.6, 0.5],
  [0.5, 0.4],
  [0.5, 0.6],
  [0.3, 0.3],
  [0.7, 0.3],
  [0.3, 0.7],
  [0.7, 0.7],
];
/** Tiles to load before the first query may come from outside the middle. */
const AUTO_QUERY_MIN_TILES = 6;

/** Pixels sampled from the loaded tiles to fit the centroids (e-means and k-means alike). */
const KMEANS_SAMPLES = 20_000;
/** e-means passes over the sample (upstream default nepochs=5, base: README "nepochs"). */
const EMEANS_NEPOCHS = 5;
const KMEANS_ITERATIONS = 25;
const KMEANS_SEED = 7;

/** A polygon that is the current selection: saved (id) or not yet (null). Its cells are DERIVED from the ring. */
const wrapLon = (lon: number): number => ((((lon + 180) % 360) + 360) % 360) - 180;

type PolySel = { id: string | null; ring: LonLat[]; pc: PolyCells };

export default function App() {
  const mapRef = useRef<MapRef>(null);
  const [source, setSource] = useState<ZarrSource<"int8"> | null>(null);
  const [bandLabels, setBandLabels] = useState<string[] | null>(null);
  const [device, setDevice] = useState<Device | null>(null);
  const [colormapTexture, setColormapTexture] = useState<Texture | null>(null);

  const [locationId, setLocationId] = useState(DEFAULT_LOCATION.id);
  const [yearIdx, setYearIdx] = useState(DEFAULT_YEAR_IDX);
  // step 3: the feature space of the three model modes, how centroids are fitted, and Change mode's colour range
  const [featureSet, setFeatureSet] = useState<FeatureSet>("year");
  const [fitMethod, setFitMethod] = useState<FitMethod>("emeans");
  const [changeRange, setChangeRange] = useState<[number, number]>([0, 0.5]);
  const [changeThreshold, setChangeThreshold] = useState(0.05);
  const [rgb, setRgb] = useState<RgbSettings>(DEFAULT_RGB);
  const [belowMinZoom, setBelowMinZoom] = useState(
    DEFAULT_LOCATION.zoom < MIN_ZOOM,
  );

  const [mode, setMode] = useState<Mode>("similarity");
  // Which ONNX Runtime execution provider this browser gets; `null` until known
  const [backend, setBackend] = useState<Backend | null>(null);
  const [colormapName, setColormapName] =
    useState<keyof typeof COLORMAP_INDEX>("magma");
  const [opacity, setOpacity] = useState(0.85);
  const [showBackdrop, setShowBackdrop] = useState(true);
  const [notice, setNotice] = useState<string | null>(null);

  const [query, setQuery] = useState<LabeledPoint | null>(null);
  // Whether similarity still picks its own query, near the middle of the map
  const [autoQuery, setAutoQuery] = useState(true);
  const [similarityRange, setSimilarityRange] = useState<[number, number]>([
    0.5, 1,
  ]);
  const [similarityThreshold, setSimilarityThreshold] = useState(0.7);

  const [clusterCount, setClusterCount] = useState(6);
  const [clusterFit, setClusterFit] = useState<ClusterFit | null>(null);

  const [points, setPoints] = useState<LabeledPoint[]>([]);
  const [nextLabel, setNextLabel] = useState<0 | 1>(1);
  const [probabilityThreshold, setProbabilityThreshold] = useState(0.5);
  const [logisticOptions, setLogisticOptions] = useState<LogisticOptions>(
    DEFAULT_LOGISTIC_OPTIONS,
  );

  const [status, setStatus] = useState<AnalysisStatus | null>(null);
  const [analysis] = useState(() => new TileAnalysis(setStatus));

  useEffect(() => {
    let cancelled = false;
    (async () => {
      const source = await ZarrSource.open(new zarr.FetchStore(ZARR_URL), {
        path: VARIABLE,
      });
      if (!source.is("int8")) {
        throw new Error(
          `Expected AEF embeddings to be int8, got ${source.levels[0]!.dtype}`,
        );
      }
      const labels = await fetchBandLabels(zarr.root(source.node.store));
      if (cancelled) {
        return;
      }
      setSource(source);
      setBandLabels(labels);
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  // Decode the colormap sprite, then upload it once the device exists.
  useEffect(() => {
    if (!device) {
      return;
    }
    let cancelled = false;
    (async () => {
      const response = await fetch(colormapsPngUrl);
      const image = await decodeColormapSprite(await response.arrayBuffer());
      if (!cancelled) {
        setColormapTexture(createColormapTexture(device, image));
      }
    })().catch((error) => console.error("Failed to load colormaps", error));
    return () => {
      cancelled = true;
    };
  }, [device]);

  useEffect(() => {
    // ONNX always runs: WebGPU, or the WebAssembly CPU fallback (upstream patch, see README).
    void backendName().then(setBackend);
    return onBackendChange(setBackend); // WebGPU can fail later: the panel says so
  }, []);

  // Load ONNX Runtime and the mode's model as soon as the mode is picked
  useEffect(() => {
    if (mode !== "rgb" && backend) {
      void analysis.prepare(mode === "change" ? "change" : featureSet === "diff" ? `${mode}_diff` : mode);
    }
  }, [analysis, mode, featureSet, backend]);

  // Two-year tiles (2018 and 2024) are fetched for Change mode and the 2018 + difference features; the layer is
  // then pinned to 2018, so the year selector does not apply.
  const dims = featureDims(featureSet);
  const pair = mode === "change" || (featureSet === "diff" && mode !== "rgb");

  const classifier = useMemo(() => {
    const labels = Uint8Array.from(points, (point) => point.label);
    const positives = labels.reduce((sum, label) => sum + label, 0);
    if (positives === 0 || positives === labels.length) {
      return null;
    }
    // examples of the other feature space are about to be cleared (an effect, after this render): never fit or copy them
    if (!points.every((point) => point.vector.length === dims)) {
      return null;
    }
    const samples = new Float32Array(points.length * dims);
    for (const [i, point] of points.entries()) {
      samples.set(point.vector, i * dims);
    }
    return fitLogistic(samples, labels, dims, logisticOptions);
  }, [points, logisticOptions, dims]);

  const task = useMemo<AnalysisTask | null>(() => {
    switch (mode) {
      case "similarity":
        return query && query.vector.length === dims ? { model: "similarity", feature: featureSet, query: query.vector } : null;
      case "clusters":
        return clusterFit && clusterFit.feature === featureSet
          ? {
              model: "clusters",
              feature: featureSet,
              centroids: clusterFit.centroids,
              bias: clusterFit.bias,
              k: clusterFit.k,
            }
          : null;
      case "classifier":
        return classifier
          ? {
              model: "classifier",
              feature: featureSet,
              weights: classifier.weights,
              bias: classifier.bias,
            }
          : null;
      case "change":
        return { model: "change" };
      case "rgb":
        return null;
    }
  }, [mode, query, clusterFit, classifier, featureSet, dims]);

  // The tiles that count are the ones loaded for THIS selection (year, pair or not): a tile from the previous one is about
  // to be replaced, and must neither run a model nor feed the cluster fit or the auto-query (TileAnalysis.isCurrent).
  const effYearIdx = pair ? YEAR_IDX_2018 : yearIdx;
  useEffect(() => {
    analysis.setExpected({ yearIdx: effYearIdx, pair });
    analysis.setTask(backend ? task : null);
  }, [analysis, task, backend, effYearIdx, pair]);

  const fitClusters = useCallback(() => {
    const start = performance.now();
    const tilesUsed = analysis.residentTiles().filter((t) => analysis.isCurrent(t));
    const samples = samplePixels(tilesUsed, KMEANS_SAMPLES, featureSet);
    const sampleCount = samples.length / dims;
    if (sampleCount < clusterCount) {
      setNotice("Wait for tiles to load, then fit the clusters again.");
      return;
    }
    let centroids: Float32Array;
    let bias = new Float32Array(clusterCount);
    let loss: number | null = null;
    if (fitMethod === "emeans") {
      // Euclidean e-means (analysis/emeans.ts): assignment is argmax of c.p - |c|^2/2, hence the bias
      const fit = emeans(samples, sampleCount, dims, clusterCount, { nepochs: EMEANS_NEPOCHS, seed: KMEANS_SEED });
      centroids = fit.centroids;
      loss = fit.loss;
      for (let j = 0; j < clusterCount; j++) {
        let q = 0;
        for (let c = 0; c < dims; c++) q += centroids[j * dims + c]! ** 2;
        bias[j] = -0.5 * q;
      }
    } else {
      // spherical k-means: unit samples, unit centroids, assignment by dot product (zero bias)
      const unit = Float32Array.from(samples);
      for (let i = 0; i < sampleCount; i++) {
        let q = 0;
        for (let c = 0; c < dims; c++) q += unit[i * dims + c]! ** 2;
        q = Math.sqrt(q) || 1;
        for (let c = 0; c < dims; c++) unit[i * dims + c] = unit[i * dims + c]! / q;
      }
      centroids = sphericalKMeans(unit, dims, { k: clusterCount, iterations: KMEANS_ITERATIONS, seed: KMEANS_SEED });
      bias = new Float32Array(clusterCount);
      let cos = 0;
      for (let i = 0; i < sampleCount; i++) {
        let best = -Infinity;
        for (let j = 0; j < clusterCount; j++) {
          let dot = 0;
          for (let c = 0; c < dims; c++) dot += unit[i * dims + c]! * centroids[j * dims + c]!;
          if (dot > best) best = dot;
        }
        cos += 1 - best;
      }
      loss = cos / sampleCount;
    }
    setClusterFit({
      centroids,
      bias,
      feature: featureSet,
      method: fitMethod,
      loss,
      sampleYearIdx: tilesUsed[0]?.yearIdx ?? -1,
      k: clusterCount,
      sampleCount,
      ms: performance.now() - start,
    });
  }, [analysis, clusterCount, featureSet, fitMethod, dims]);

  // Fit clusters on entering the mode or changing k / the features / the fit, once tiles are loaded
  const tileCount = status?.tileCount ?? 0;
  useEffect(() => {
    // a pair view needs the second year's tiles before it can be sampled
    const ready = analysis.residentTiles().some((t) => analysis.isCurrent(t));
    if (
      mode === "clusters" &&
      ready &&
      (clusterFit?.k !== clusterCount || clusterFit?.feature !== featureSet || clusterFit?.method !== fitMethod)
    ) {
      fitClusters();
    }
  }, [mode, tileCount, status, clusterFit, clusterCount, featureSet, fitMethod, fitClusters, analysis]);

  // The feature space changed: a query or examples of the other dimension mean nothing
  useEffect(() => {
    setQuery(null);
    setAutoQuery(true);
    setPoints([]);
  }, [featureSet]);

  /** The embedding of the loaded pixel at a position, or why there is none. */
  const pixelAt = useCallback(
    (
      longitude: number,
      latitude: number,
    ): Float32Array | "not-loaded" | "no-data" => {
      const location = source && locatePixel(source, longitude, latitude);
      const tile = location ? analysis.getTile(location.key) : undefined;
      if (!location || !tile || !analysis.isCurrent(tile)) {
        return "not-loaded";
      }
      // a pair view reads the pixel from both years; a one-year tile has no 2024 to read
      if (featureSet === "diff" && !tile.embeddings2) {
        return "not-loaded";
      }
      const vector = readPixelFeature(tile, location.row, location.col, featureSet);
      if (!vector) return "no-data";
      if (featureSet === "diff" && mode === "similarity") {
        // the similarity graph divides the pixel norm out and expects a UNIT query (models/make_models.py)
        let q = 0;
        for (const v of vector) q += v * v;
        q = Math.sqrt(q) || 1;
        for (let i = 0; i < vector.length; i++) vector[i] = vector[i]! / q;
      }
      return vector;
    },
    [analysis, source, featureSet, mode],
  );

  // Until the user clicks, similarity searches for a pixel near the middle of
  // the map, so the mode opens with something to look at. `status` changes
  // whenever a tile loads, which runs this again.
  // biome-ignore lint/correctness/useExhaustiveDependencies: see above
  useEffect(() => {
    const map = mapRef.current;
    if (!autoQuery || mode !== "similarity" || !map || tileCount === 0) {
      return;
    }
    const { clientWidth, clientHeight } = map.getContainer();
    // The middle first. The other points wait for a few tiles, in case the
    // middle one is still loading.
    const points =
      tileCount < AUTO_QUERY_MIN_TILES
        ? AUTO_QUERY_POINTS.slice(0, 1)
        : AUTO_QUERY_POINTS;
    for (const [x, y] of points) {
      const { lng, lat } = map.unproject([x * clientWidth, y * clientHeight]);
      const vector = pixelAt(lng, lat);
      if (typeof vector !== "string") {
        setQuery({ longitude: lng, latitude: lat, vector, label: 1 });
        setAutoQuery(false);
        return;
      }
    }
  }, [autoQuery, mode, tileCount, status, pixelAt]);

  const handleClick = useCallback(
    (event: MapLayerMouseEvent) => {
      const { lng: longitude, lat: latitude } = event.lngLat;
      // Step 2: while a polygon is being drawn a click is a vertex (and only a click: a drag pans).
      if (live.current.draw) { addVertex(longitude, latitude); return; }
      // A click inside a saved polygon selects the polygon; Alt+click reaches the cell under it.
      if (!event.originalEvent.altKey && selectPolyAt(longitude, latitude)) return;
      // Every click selects the 10 m cell, whatever the mode then does with it.
      selectAt(longitude, latitude);
      if (mode !== "similarity" && mode !== "classifier") {
        return;
      }
      const vector = pixelAt(longitude, latitude);
      if (typeof vector === "string") {
        setNotice(
          vector === "no-data"
            ? "That pixel has no data."
            : "No data loaded there yet.",
        );
        return;
      }
      setNotice(null);
      if (mode === "similarity") {
        setQuery({ longitude, latitude, vector, label: 1 });
        setAutoQuery(false);
        return;
      }
      const label = event.originalEvent.shiftKey ? 0 : nextLabel;
      setPoints((previous) => [
        ...previous,
        { longitude, latitude, vector, label },
      ]);
    },
    // biome-ignore lint/correctness/useExhaustiveDependencies: selectAt reads refs
    [mode, nextLabel, pixelAt],
  );

  // pair views pin the layer to 2018 (and the tile carries 2024 beside it)
  const selection = useMemo(() => buildSelection({ yearIdx: pair ? YEAR_IDX_2018 : yearIdx }), [yearIdx, pair]);

  const getTileData = useCallback(
    async (
      arr: zarr.Array<"int8", zarr.Readable>,
      options: GetTileDataOptions,
    ): Promise<AefTileData> => {
      const tile = await loadTile(arr, options, pair);
      await analysis.addTile(tile, options.signal);
      return tile;
    },
    [analysis, pair],
  );

  const view = useMemo<TileView>(() => {
    if (mode === "rgb") {
      return { kind: "rgb" };
    }
    // Nothing to draw until the mode has a query, a fit or a classifier
    if (!task) {
      return { kind: "none" };
    }
    if (mode === "clusters") {
      return { kind: "clusters", opacity };
    }
    if (!colormapTexture) {
      return { kind: "none" };
    }
    const [rangeMin, rangeMax] =
      mode === "similarity" ? similarityRange : mode === "change" ? changeRange : [probabilityThreshold, 1];
    return {
      kind: "value",
      model: mode,
      colormapTexture,
      colormapIndex: COLORMAP_INDEX[colormapName],
      rangeMin,
      rangeMax,
      threshold:
        mode === "similarity" ? similarityThreshold : mode === "change" ? changeThreshold : probabilityThreshold,
      opacity,
    };
  }, [
    mode,
    task,
    opacity,
    colormapTexture,
    colormapName,
    similarityRange,
    similarityThreshold,
    probabilityThreshold,
    changeRange,
    changeThreshold,
  ]);

  const backdrop = showBackdrop ? BACKDROP_BRIGHTNESS : 0;
  const renderTile = useMemo(
    () => makeRenderTile(rgb, view, backdrop),
    [rgb, view, backdrop],
  );

  // ── labelling ──────────────────────────────────────────────────────────────
  const [labels, setLabels] = useState<Record<string, LabelRecord>>(() => loadLabels(loadExpert()));
  const [selected, setSelected] = useState<S2Cell | null>(null);
  // step 2: a polygon can be the selection instead of a cell, and one may be being drawn
  const [poly, setPoly] = useState<PolySel | null>(null);
  const [draw, setDraw] = useState<LonLat[] | null>(null);
  const [drawCursor, setDrawCursor] = useState<LonLat | null>(null);
  const [draft, setDraft] = useState<Draft>(emptyDraft);
  const [expert, setExpert] = useState(loadExpert);
  const [toast, setToast] = useState<string | null>(null);
  const [help, setHelp] = useState(false);
  const [flicker, setFlicker] = useState(false);
  const [zoom, setZoom] = useState(DEFAULT_LOCATION.zoom);
  // Cells visited, most recent last: Backspace goes back along it.
  const history = useRef<{ lon: number; lat: number }[]>([]);
  const live = useRef<{ labels: Record<string, LabelRecord>; selected: S2Cell | null; poly: PolySel | null; draw: LonLat[] | null;
    draft: Draft; yearIdx: number; expert: string; help: boolean; patch: PatchMap | null }>(null!);
  const imagery = useRef<ImageryApi | null>(null);
  const [layersReady, setLayersReady] = useState(false);
  const [showEmbedding, setShowEmbedding] = useState(true);
  const compareOverlay = useRef<MapLibreOverlay | null>(null);
  const makeLayersRef = useRef<(zarr: boolean) => unknown[]>(() => []);
  // ── the patch picker's state ──
  const [patchIndex, setPatchIndex] = useState<IndexEntry[] | null>(null);
  const [patchIndexErr, setPatchIndexErr] = useState<string | null>(null);
  const [patchEntry, setPatchEntry] = useState<IndexEntry | null>(null);
  const [patch, setPatch] = useState<PatchMap | null>(null);
  const [patchStatus, setPatchStatus] = useState("");
  const [patchOpacity, setPatchOpacity] = useState(0.8);
  // "Change only" and "Stable only" are one setting: ticking one unticks the other, neither shows all
  const [patchFilter, setPatchFilter] = useState<PatchFilter>("all");
  // step 3: the layer (class map / max-class probability) and the low-confidence filter (null = off)
  const [patchLayer, setPatchLayer] = useState<PatchLayerKind>("class");
  const [lowConf, setLowConf] = useState<number | null>(null);
  const [patchOn, setPatchOn] = useState(true);
  const [quads, setQuads] = useState<QuadImage[]>([]);
  live.current = { labels, selected, poly, draw, draft, yearIdx, expert, help, patch };

  const showCell = useCallback((cell: S2Cell, saved: LabelRecord | undefined) => {
    setSelected(cell);
    setPoly(null);
    setDraft(saved ? draftFromRecord(saved) : emptyDraft());
    startPoint();
    setToast(null);
    // the capture-date read-out, the Wayback local filter and the Earth Engine box follow the point
    const [lon, lat] = cellCentre(cell);
    imagery.current?.setPoint({ lon, lat });
  }, []);

  /** A polygon becomes the selection (saved or not): the same label panel then assigns its class pair. */
  const showPoly = useCallback((ps: PolySel, saved?: LabelRecord) => {
    setSelected(null);
    setPoly(ps);
    setDraft(saved ? draftFromRecord(saved) : emptyDraft());
    startPoint();
    setToast(null);
    imagery.current?.setPoint({ lon: ps.pc.centroid[0], lat: ps.pc.centroid[1] });
  }, []);

  // A saved polygon's parsed ring, cached: it is asked for on every click and every step.
  const ringCache = useRef(new Map<string, LonLat[] | null>());
  const ringOf = useCallback((r: LabelRecord): LonLat[] | null => {
    const key = r.point_id + "|" + r.geometry;
    if (!ringCache.current.has(key)) ringCache.current.set(key, ringFromWkt(r.geometry ?? ""));
    return ringCache.current.get(key) ?? null;
  }, []);
  const polyOfRecord = useCallback((r: LabelRecord): PolySel | null => {
    const ring = ringOf(r);
    return ring ? { id: r.point_id, ring, pc: polygonCells(ring) } : null;
  }, [ringOf]);

  /** The smallest saved polygon under a point, selected; false when there is none. */
  const selectPolyAt = useCallback((lonIn: number, lat: number): boolean => {
    const lon = wrapLon(lonIn);
    let best: LabelRecord | null = null, bestArea = Infinity;
    for (const r of Object.values(live.current.labels)) {
      if (!isPolygonRecord(r)) continue;
      const ring = ringOf(r);
      if (!ring || !pointInRing(lon, lat, ring)) continue;
      const xs = ring.map((q) => q[0]), ys = ring.map((q) => q[1]);
      const area = (Math.max(...xs) - Math.min(...xs)) * (Math.max(...ys) - Math.min(...ys));
      if (area < bestArea) { best = r; bestArea = area; }
    }
    const ps = best && polyOfRecord(best);
    if (!best || !ps) return false;
    showPoly(ps, best);
    (document.activeElement as HTMLElement | null)?.blur();
    return true;
  }, [ringOf, polyOfRecord, showPoly]);

  const selectAt = useCallback(
    (lon: number, lat: number, record = true) => {
      // renderWorldCopies hands back lng outside [-180, 180] on a wrapped copy of the world
      const cell = s2Cell(((((lon + 180) % 360) + 360) % 360) - 180, lat);
      showCell(cell, live.current.labels[cellId(cell)]);
      if (record) history.current.push({ lon, lat });
      (document.activeElement as HTMLElement | null)?.blur();
    },
    [showCell],
  );

  /** Fly to a saved label's cell and select it. */
  const goToLabel = useCallback(
    (rec: LabelRecord, record = true) => {
      const map = mapRef.current;
      if (isPolygonRecord(rec)) {
        const ps = polyOfRecord(rec);
        if (ps && map) {
          const xs = ps.ring.map((q) => q[0]), ys = ps.ring.map((q) => q[1]);
          map.fitBounds([[Math.min(...xs), Math.min(...ys)], [Math.max(...xs), Math.max(...ys)]], { padding: 120, maxZoom: 19, duration: 0 });
          showPoly(ps, rec);
        }
        return;
      }
      map?.jumpTo({
        center: [rec.lon, rec.lat],
        zoom: Math.max(map.getZoom(), CELL_ZOOM),
      });
      selectAt(rec.lon, rec.lat, record);
    },
    [selectAt, polyOfRecord, showPoly],
  );

  const step = useCallback(
    (delta: number) => {
      const { labels: all, selected: sel, poly: ps } = live.current;
      const ids = orderedIds(all);
      if (ids.length === 0) {
        return;
      }
      const at = ps ? (ps.id ? ids.indexOf(ps.id) : -1) : sel ? ids.indexOf(cellId(sel)) : -1;
      const next =
        at < 0
          ? delta > 0 ? 0 : ids.length - 1
          : Math.min(ids.length - 1, Math.max(0, at + delta));
      goToLabel(all[ids[next]!]!);
    },
    [goToLabel],
  );

  const back = useCallback(() => {
    history.current.pop(); // the current cell
    const previous = history.current.pop();
    if (!previous) {
      return;
    }
    mapRef.current?.jumpTo({ center: [previous.lon, previous.lat] });
    selectAt(previous.lon, previous.lat);
  }, [selectAt]);

  /** Every draft change goes through here: updaters are pure, and the timing question is dropped
   *  from the state as soon as it stops applying. */
  const update = useCallback((f: (d: Draft) => Draft) => setDraft((d) => normaliseDraft(f(d))), []);

  const pick = useCallback((year: "2018" | "2024", cls: string) => {
    update((d) => ({ ...d, [year === "2018" ? "c2018" : "c2024"]: (year === "2018" ? d.c2018 : d.c2024) === cls ? null : cls }));
  }, [update]);

  const toggleFlag = useCallback((key: string) => {
    update((d) => {
      const flags = new Set(d.flags);
      const was = flags.has(key);
      if (was) flags.delete(key);
      else flags.add(key);
      const next = { ...d, flags };
      // "cannot interpret" is not a class call: it clears the two dates (and the confidence), and
      // un-toggling brings the pair back (deployed behaviour).
      if (key === "uninterpretable") {
        if (!was) {
          if (d.c2018 || d.c2024) next.stash = { a: d.c2018, b: d.c2024 };
          next.c2018 = next.c2024 = null;
          // Both are meaningless on a row that never reaches the training set.
          next.conf = null;
          next.year = null;
        } else {
          if (d.stash) {
            next.c2018 = d.stash.a;
            next.c2024 = d.stash.b;
            next.stash = null;
          }
          next.reason = null;
          next.reasonText = "";
        }
      }
      return next;
    });
  }, [update]);

  const setReason = useCallback((key: string) => {
    update((d) => {
      const reason = d.reason === key ? null : key;
      return { ...d, reason, reasonText: reason !== "other" ? "" : d.reasonText };
    });
  }, [update]);

  const setConf = useCallback((n: number) => {
    update((d) => (d.flags.has("uninterpretable") ? d : { ...d, conf: d.conf === n ? null : n }));
  }, [update]);

  const toastTimer = useRef<number>(0);
  /** A message for the panel's toast, cleared after 4 s. */
  const flash = useCallback((msg: string) => {
    setToast(msg);
    window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToast(null), 4000);
  }, []);
  const save = useCallback(() => {
    const { selected: sel, poly: ps, draft: d, yearIdx: yi, expert: who, labels: all } = live.current;
    if ((!sel && !ps) || !saveable(d)) {
      setToast(sel || ps ? "Needs a 2018 class, a 2024 class and a confidence (1/2/3) — or cannot interpret with a reason." : "Click the map to select a cell first.");
      return;
    }
    const rec = ps
      ? buildPolygonRecord(ps.ring, ps.pc, d, YEAR_ORIGIN + yi, who, secondsOnPoint(), ps.id ?? undefined, imagery.current?.captureNotes())
      : buildRecord(sel!, d, YEAR_ORIGIN + yi, who, secondsOnPoint(), imagery.current?.captureNotes());
    // a new polygon now has an id: saving again edits it rather than minting a second label
    if (ps && !ps.id) setPoly({ ...ps, id: rec.point_id });
    const next = { ...all, [rec.point_id]: rec };
    const failure = persistLabels(who, next);
    setLabels(next); // kept in memory either way, so Export CSV still has it
    // A failed write is NOT announced as "Saved".
    setToast(failure
      ? `Not stored: ${failure}. It is in this tab only: Export CSV now.`
      : `Saved · ${rec.transition || "cannot interpret"}`);
    window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToast(null), 4000);
  }, []);

  const exportCsv = useCallback(() => {
    const ids = orderedIds(live.current.labels);
    downloadText(
      `${CAMPAIGN}_${BATCH_ID}_labels.csv`,
      toCSV(ids.map((id) => live.current.labels[id]!)),
    );
  }, []);

  const importCsv = useCallback(async (file: File) => {
    const rows = parseCSV(await file.text());
    if (rows.length === 0 || !rows.some((r) => r.point_id && r.labelled_at)) {
      setToast("Nothing to restore: not a label export from this app.");
      return;
    }
    const { labels: all, selected: sel, expert: who } = live.current;
    const m = mergeImport(all, rows.map(recordFromExport));
    if (m.added + m.replaced === 0) {
      setToast(`Nothing restored from ${file.name}: ${m.older} older than what is here, ${m.rejected} unusable.`);
      return;
    }
    const failure = persistLabels(who, m.next);
    setLabels(m.next);
    // If the selected cell's label was just replaced, show the restored values (app.js 4959-4960).
    if (sel && m.replacedIds.includes(cellId(sel))) setDraft(draftFromRecord(m.next[cellId(sel)]!));
    const ps = live.current.poly;
    if (ps?.id && m.replacedIds.includes(ps.id)) setDraft(draftFromRecord(m.next[ps.id]!));
    setToast(`Restored from ${file.name}: ${m.added} added, ${m.replaced} replaced, ${m.older} skipped as older, ${m.rejected} rejected.`
      + (failure ? ` Not stored: ${failure}.` : ""));
  }, []);

  /** Switching labeller opens that expert's own workspace (LS.key in app/js/app.js). */
  const switchExpert = useCallback((name: string) => {
    setExpert(name);
    saveExpert(name);
    const mine = loadLabels(name);
    setLabels(mine);
    const sel = live.current.selected;
    setDraft(sel && mine[cellId(sel)] ? draftFromRecord(mine[cellId(sel)]!) : emptyDraft());
  }, []);

  const keyActions: KeyActions = {
    pick,
    toggleFlag,
    setConf,
    save,
    step,
    patchStep: (d) => patchStepRef.current(d),
    back,
    flicker: setFlicker,
    toggleHelp: () => setHelp((h) => !h),
    helpOpen: () => live.current.help,
    closeHelp: () => {
      if (!live.current.help) return false;
      setHelp(false);
      return true;
    },
    year: (y) => { if (imagery.current) void imagery.current.showYear(y); else flash("The layer controls are still loading."); },
    togglePolygon: () => togglePolygon(),
    del: () => deleteSelected(),
    drawing: () => !!live.current.draw,
    closePoly: () => finishDraw(),
    dropVertex: () => setDraw((d) => d && d.slice(0, -1)),
    cancelDraw: () => cancelDraw(),
  };
  useLabelKeys(keyActions, save);

  const savedCells = useMemo(
    () =>
      Object.values(labels).filter((r) => !isPolygonRecord(r)).map((r) => ({
        id: r.point_id,
        ring: cellRing(r.epsg, r.cell_x, r.cell_y),
        rgb: transitionRgb(r.transition, r.flags.includes("uninterpretable")),
      })),
    [labels],
  );
  const selectedId = selected ? cellId(selected) : null;

  // ── step 2: polygons ───────────────────────────────────────────────────────
  const savedPolys = useMemo(
    () => Object.values(labels).filter(isPolygonRecord).flatMap((r) => {
      const ring = ringOf(r);
      return ring ? [{ id: r.point_id, ring, rgb: transitionRgb(r.transition, r.flags.includes("uninterpretable")) }] : [];
    }),
    [labels, ringOf],
  );

  /** One more vertex. A click within 3 px of the last vertex is dropped: a double-click is two clicks and
   *  a `dblclick`, and the second click would otherwise leave a zero-length edge. */
  const addVertex = useCallback((lonIn: number, lat: number) => {
    const map = mapRef.current;
    const lon = wrapLon(lonIn);   // renderWorldCopies hands back lng outside [-180, 180] on a wrapped copy (as selectAt)
    setDraw((prev) => {
      if (!prev) return prev;
      const last = prev[prev.length - 1];
      if (last && map) {
        const a = map.project(last), c = map.project([lon, lat]);
        if (Math.hypot(a.x - c.x, a.y - c.y) < 3) return prev;
      }
      return [...prev, [lon, lat]];
    });
  }, []);
  const cancelDraw = useCallback((): boolean => {
    if (!live.current.draw) return false;
    setDraw(null);
    setDrawCursor(null);
    flash("Polygon cancelled.");
    return true;
  }, [flash]);
  const togglePolygon = useCallback(() => {
    if (live.current.draw) { cancelDraw(); return; }
    setDraw([]);
    setDrawCursor(null);
    setToast("Click the vertices. Enter or double-click closes, Backspace drops the last, Esc cancels.");
  }, [cancelDraw]);
  const finishDraw = useCallback(() => {
    const verts = live.current.draw;
    if (!verts) return;
    if (verts.length < 3) { flash("A polygon needs at least 3 vertices."); return; }
    const ring: LonLat[] = [...verts, verts[0]!];
    const pc = polygonCells(ring);
    if (pc.tooBig) { flash(`That polygon is ${pc.count.toLocaleString("en")} 10 m cells; the limit is 250,000 (25 km²). Draw a smaller one.`); return; }
    if (pc.count === 0) { flash("No 10 m cell centre falls inside that polygon: draw it larger."); return; }
    setDraw(null);
    setDrawCursor(null);
    showPoly({ id: null, ring, pc });
    if (pc.crossesSeam) flash(`The polygon crosses a UTM zone seam: its cells are clipped to zone ${pc.epsg % 100} (EPSG:${pc.epsg}).`);
  }, [flash, showPoly]);

  /** Delete the selected saved label, after a confirm. Cell or polygon. */
  const deleteSelected = useCallback(() => {
    const { poly: ps, selected: sel, labels: all, expert: who } = live.current;
    const id = ps ? ps.id : sel ? cellId(sel) : null;
    if (!id || !all[id]) { flash("There is no saved label here to delete."); return; }
    if (!window.confirm(`Delete the saved label ${id} (${all[id]!.transition || "cannot interpret"})?`)) return;
    const next = { ...all };
    delete next[id];
    const failure = persistLabels(who, next);
    setLabels(next);
    if (ps) setPoly(null);
    setDraft(emptyDraft());
    flash(failure ? `Deleted here but not in storage: ${failure}.` : `Deleted ${id}.`);
  }, [flash]);

  // ── step 2: exports ────────────────────────────────────────────────────────
  const exportGeo = useCallback(() => {
    const recs = orderedIds(live.current.labels).map((id) => live.current.labels[id]!).filter(isPolygonRecord);
    if (recs.length === 0) { flash("No polygon labels to export."); return; }
    downloadText(`${CAMPAIGN}_${BATCH_ID}_polygons.geojson`, JSON.stringify(polygonsGeoJSON(recs), null, 1), "application/geo+json;charset=utf-8");
  }, [flash]);
  const exportCells = useCallback(() => {
    const recs = orderedIds(live.current.labels).map((id) => live.current.labels[id]!);
    const r = cellsCsv(recs, live.current.patch);
    downloadText(`${CAMPAIGN}_${BATCH_ID}_cells.csv`, r.csv);
    flash(`Cells CSV: ${r.rows.toLocaleString("en")} cells from ${r.marks} label${r.marks === 1 ? "" : "s"}`
      + (r.skipped ? `, ${r.skipped} without a class call left out` : "") + (live.current.patch ? "." : " (no patch map loaded: the model columns are empty)."));
  }, [flash]);

  // ── step 2: the patch picker ───────────────────────────────────────────────
  useEffect(() => {
    fetchIndex().then(setPatchIndex).catch((e: Error) => setPatchIndexErr(e.message));
  }, []);
  const patchToken = useRef(0);
  const pickPatch = useCallback(async (entry: IndexEntry | null) => {
    const token = ++patchToken.current;
    setPatchEntry(entry);
    if (!entry) { setPatch(null); setPatchStatus(""); return; }
    setPatchStatus(`Loading ${entry.patch} (${entry.block})…`);
    try {
      const p = await loadPatch(entry);
      if (token !== patchToken.current) return;
      setPatch(p);
      setPatchStatus(`${entry.patch} · ${entry.block} · EPSG:${p.grid.epsg} · ${p.grid.w} × ${p.grid.h} cells · run ${entry.run.slice(8, 23)}`);
      const [w, s, e, n] = p.bounds;
      // The panels cover the two sides of the map: fit the patch into what is left between them.
      mapRef.current?.fitBounds([[w, s], [e, n]], { padding: { top: 40, bottom: 40, left: 400, right: 440 }, duration: 0, maxZoom: 18 });
      const km = Math.max(p.grid.w, p.grid.h) * 10 / 1000;
      imagery.current?.setPoint({ lon: (w + e) / 2, lat: (s + n) / 2, cellKm: km / 1.4 });
    } catch (err) {
      if (token !== patchToken.current) return;
      setPatch(null);
      setPatchStatus(`Could not load ${entry.patch}: ${(err as Error).message}`);
    }
  }, []);
  // ── step 3: the patch strip (ui/patch-strip.tsx) ──
  // one dot per patch (the seed block stays the picker's choice); `done` = a saved label inside its bbox
  const stripPatches = useMemo<(StripPatch & { entry: IndexEntry })[]>(() => {
    const seen = new Map<string, IndexEntry>();
    for (const m of patchIndex ?? []) if (!seen.has(m.patch)) seen.set(m.patch, m);
    const recs = Object.values(labels);
    return [...seen.values()].map((m) => {
      const b = m.bounds;
      const n = b ? recs.filter((r) => r.lon >= b[0] && r.lon <= b[2] && r.lat >= b[1] && r.lat <= b[3]).length : 0;
      return { name: m.patch, labels: n, entry: m };
    });
  }, [patchIndex, labels]);
  const stripCurrent = stripPatches.findIndex((p) => p.name === patchEntry?.patch);
  /** Load patch `i` of the strip exactly as the picker does, keeping the picker's seed block where the patch has it. */
  const goPatch = useCallback((i: number) => {
    const target = stripPatches[i];
    if (!target) return;
    // the patch that is already loaded: nothing to do (no refetch, no fitBounds, no lost probabilities), also at the clamped ends
    if (target.name === patchEntry?.patch) { (document.activeElement as HTMLElement | null)?.blur?.(); return; }
    const block = patchEntry?.block;
    const entry = (patchIndex ?? []).find((m) => m.patch === target.name && m.block === block) ?? target.entry;
    void pickPatch(entry);
    (document.activeElement as HTMLElement | null)?.blur?.();
  }, [stripPatches, patchEntry, patchIndex, pickPatch]);
  /** ← / →: the previous / next patch (clamped, like the app's step along its batch). */
  const patchStep = useCallback((delta: number) => {
    if (stripPatches.length === 0) return;
    const at = stripCurrent < 0 ? (delta > 0 ? 0 : stripPatches.length - 1) : Math.min(stripPatches.length - 1, Math.max(0, stripCurrent + delta));
    goPatch(at);
  }, [stripPatches, stripCurrent, goPatch]);
  const patchStepRef = useRef(patchStep);
  patchStepRef.current = patchStep;

  // step 3: the posterior is fetched only when something needs it (the probability layer, or the low-confidence filter).
  // One fetch per patch at a time, and its outcome is reported against ITS patch only (a late answer for a patch that is no
  // longer shown changes nothing); a patch without a probability map offers neither control.
  const needProbs = patchLayer === "prob" || lowConf !== null;
  const noProbs = !!patch && !patch.entry.probs;
  const [probsStatus, setProbsStatus] = useState<{ entry: IndexEntry; text: string } | null>(null);
  const probsInFlight = useRef<IndexEntry | null>(null);
  const patchRef = useRef<PatchMap | null>(null);
  patchRef.current = patch;
  useEffect(() => {
    if (noProbs) { setPatchLayer("class"); setLowConf(null); }
  }, [noProbs]);
  useEffect(() => {
    if (!patch || patch.probs || !needProbs || !patch.entry.probs) return;
    const entry = patch.entry;
    if (probsInFlight.current === entry) return;                       // already on its way
    probsInFlight.current = entry;
    setProbsStatus({ entry, text: "loading probabilities…" });
    loadProbs(patch).then((probs) => {
      setPatch((cur) => (cur && cur.entry === entry ? { ...cur, probs } : cur));
      setProbsStatus((st) => (st && st.entry === entry ? null : st));
    }).catch((e: Error) => setProbsStatus({ entry, text: `probabilities failed: ${e.message}` }))
      .finally(() => { if (probsInFlight.current === entry) probsInFlight.current = null; });
  }, [patch, needProbs]);

  // The picture is rebuilt when the patch or its filters change; opacity is a layer prop, not a rebuild. The previous
  // bitmaps are closed only once the new ones are in place and a frame has been drawn from them (never on a timer).
  const shownQuads = useRef<QuadImage[]>([]);
  useEffect(() => {
    const retire = (old: QuadImage[]) => { if (old.length) requestAnimationFrame(() => requestAnimationFrame(() => closeQuadImages(old))); };
    if (!patch) { const old = shownQuads.current; shownQuads.current = []; setQuads([]); retire(old); return; }
    let cancelled = false;
    void buildQuadImages(patch, { filter: patchFilter, layer: patchLayer, maxBelow: lowConf }).then((q) => {
      if (cancelled) { closeQuadImages(q); return; }
      const old = shownQuads.current;
      shownQuads.current = q;
      setQuads(q);
      retire(old);
    });
    return () => { cancelled = true; };
  }, [patch, patchFilter, patchLayer, lowConf]);
  useEffect(() => () => closeQuadImages(shownQuads.current), []);

  /** What the model says at the selection, from the loaded map and from nothing else. */
  const modelRead = useMemo((): string[] => {
    if (!patch) return [];
    const tag = `Model (${patch.entry.patch}, ${patch.entry.block})`;
    if (selected) {
      const hit = classAtUtmCell(patch, selected.epsg, selected.x0, selected.y0);
      const lines = [hit && hit.code !== NODATA && hit.name ? `${tag}: ${hit.name} [code ${hit.code}]` : `${tag}: outside the loaded map`];
      // step 3 (as errapp's inspector): the top three classes of the posterior, when it is loaded
      if (hit && patch.probs && hit.code !== NODATA) {
        const i = hit.row * patch.grid.w + hit.col;
        if (patch.probs.maxp[i] === NODATA) {
          lines.push("Top 3: no probabilities here");
        } else {
          // equal probabilities are ordered like the class map's own pick (it wins the tie), so #1 is the Model line's class
          const top = patch.probs.bands.map((b, k) => [k, b[i]! / PROB_SCALE] as const)
            .sort((a, b) => b[1] - a[1] || Number(b[0] === hit.code) - Number(a[0] === hit.code) || a[0] - b[0]).slice(0, 3);
          lines.push("Top 3: " + top.map(([k, v]) => `${patch.legend.names[k]} ${v.toFixed(2)}`).join(", "));
        }
      }
      return lines;
    }
    if (poly) {
      const counts = new Map<string, number>();
      let outside = 0, n = 0;
      for (const [cx, cy] of cellsOfRuns(poly.pc.runs)) {
        n++;
        const hit = classAtUtmCell(patch, poly.pc.epsg, cx * 10, cy * 10);
        if (!hit || hit.code === NODATA || !hit.name) outside++;
        else counts.set(hit.name, (counts.get(hit.name) ?? 0) + 1);
      }
      const top = [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 3)
        .map(([k, v]) => `${k} ${Math.round((100 * v) / n)}%`).join(", ");
      return [`${tag}, ${n.toLocaleString("en")} cells: ${top || "none inside the map"}${outside ? `; ${outside.toLocaleString("en")} outside` : ""}`];
    }
    return [];
  }, [patch, selected, poly]);
  const links = useMemo(() => {
    const c = selected ? cellCentre(selected) : poly ? poly.pc.centroid : null;
    return c ? { earth: googleEarthUrl(c[1], c[0]) as string, wayback: waybackSiteUrl(c[1], c[0]) as string } : null;
  }, [selected, poly]);
  const selectedKey = poly ? poly.id : selected ? cellId(selected) : null;

  // What the layer controls (layers/imagery.ts) need from this component.
  const imageryHost = useMemo(() => ({
    toast: (m: string) => flash(m),
    flagImageryGap: () => { if (!live.current.draft.flags.has("imagery_gap")) toggleFlag("imagery_gap"); },
    drawing: () => !!live.current.draw,
    embeddingVisible: (on: boolean) => setShowEmbedding(on),
    compareReady: (cmap: import("maplibre-gl").Map) => {
      const ov = new MapLibreOverlay({ interleaved: true, layers: makeLayersRef.current(false) as never,
        deviceProps: { _reuseDevices: true } as never });
      cmap.addControl(ov as never);
      compareOverlay.current = ov;
    },
  }), [flash, toggleFlag]);

  const handleLocationChange = useCallback((location: Location) => {
    setLocationId(location.id);
    // A jump, not a flight: an animated flight passes through wide views that
    // each select hundreds of tiles, and deck.gl keeps the ones that load
    mapRef.current?.jumpTo({
      center: [location.longitude, location.latitude],
      zoom: location.zoom,
    });
    // Search for a pixel of the new place
    setQuery(null);
    setAutoQuery(true);
  }, []);

  const markers: LabeledPoint[] =
    mode === "similarity" && query
      ? [query]
      : mode === "classifier"
        ? points
        : [];

  // The cell layers do not need the zarr source: saved and selected outlines draw from the start.
  // A factory, because the Wayback swipe's second map gets the SAME layers (minus the embeddings) from a
  // second deck.gl overlay: each deck needs its own layer instances.
  const makeLayers = (withZarr: boolean) => [
    ...(withZarr && source && layersReady
      ? [
          new ZarrLayer<AefTileData, "int8">({
            id: "aef-zarr-layer",
            source,
            selection,
            getTileData,
            renderTile,
            onTileUnload: (tile) => {
              if (tile.content) {
                analysis.removeTile(tile.content);
              }
            },
            minZoom: MIN_ZOOM,
            // Hold Space: hide the embedding / model overlay (tiles stay loaded)
            visible: showEmbedding && !flicker,
            // Tiles are heavy, so limit memory with a small cache
            maxCacheSize: 10,
            updateTriggers: {
              renderTile: [rgb, view, backdrop, status?.renderVersion],
              getTileData: [pair],
            },
            // @ts-expect-error beforeId is injected by @deck.gl/maplibre; LayerProps
            // doesn't know about it.
            // step 2: the raster stack (basemaps, Wayback, Earth Engine) lives below this anchor, the
            // embeddings sit on it, and every other deck layer is above (layers/imagery.ts addStack)
            beforeId: DECK_FLOOR,
          }),
        ]
      : []),
        // step 2: the nine-class model map, one BitmapLayer per mesh block (patchmap/geo.ts)
        ...quads.map(({ quad, image }) => new BitmapLayer({
          id: `patch-${patch?.entry.run ?? ""}-${patch?.entry.patch ?? ""}-${quad.i}-${quad.j}`,
          image, bounds: quad.bounds as never, opacity: patchOpacity, visible: patchOn, pickable: false,
          textureParameters: { minFilter: "nearest", magFilter: "nearest", mipmapFilter: "none",
            addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" } as never,
        })),
        new ScatterplotLayer<LabeledPoint>({
          id: "markers",
          data: markers,
          getPosition: (point) => [point.longitude, point.latitude],
          getFillColor: (point) =>
            mode === "similarity"
              ? [255, 255, 255]
              : point.label === 1
                ? [34, 197, 94]
                : [239, 68, 68],
          getLineColor: [0, 0, 0],
          lineWidthMinPixels: 1.5,
          stroked: true,
          radiusUnits: "pixels",
          getRadius: 6,
          updateTriggers: { getFillColor: [mode] },
        }),
        // Saved cells, coloured by transition: the exact UTM 10 m square, as a lon/lat polygon.
        new PolygonLayer<{ id: string; ring: [number, number][]; rgb: [number, number, number] }>({
          id: "saved-cells",
          data: savedCells,
          getPolygon: (c) => c.ring,
          getFillColor: (c) => [...c.rgb, 150],
          getLineColor: (c) => [...c.rgb, 255],
          getLineWidth: 1.5,
          lineWidthUnits: "pixels",
          stroked: true,
          filled: true,
          pickable: false,
        }),
        // step 2: saved polygons, coloured by transition like saved cells
        new PolygonLayer<{ id: string; ring: LonLat[]; rgb: [number, number, number] }>({
          id: "saved-polys",
          data: savedPolys,
          getPolygon: (c) => c.ring,
          getFillColor: (c) => [...c.rgb, 90],
          getLineColor: (c) => [...c.rgb, 255],
          getLineWidth: 2,
          lineWidthUnits: "pixels",
          stroked: true,
          filled: true,
          pickable: false,
        }),
        new PolygonLayer<PolySel>({
          id: "selected-poly",
          data: poly ? [poly] : [],
          getPolygon: (c) => c.ring,
          getLineColor: [255, 235, 0, 255],
          getLineWidth: 3,
          lineWidthUnits: "pixels",
          stroked: true,
          filled: false,
        }),
        // the polygon being drawn: the edges so far, a rubber band to the cursor, and the vertices
        new PathLayer<{ path: LonLat[] }>({
          id: "draw-path",
          data: draw && draw.length ? [{ path: drawCursor ? [...draw, drawCursor] : draw }] : [],
          getPath: (d) => d.path,
          getColor: [255, 235, 0, 255],
          getWidth: 2,
          widthUnits: "pixels",
        }),
        new ScatterplotLayer<{ p: LonLat; first: boolean }>({
          id: "draw-verts",
          data: draw ? draw.map((p, i) => ({ p, first: i === 0 })) : [],
          getPosition: (d) => d.p,
          getFillColor: (d) => (d.first ? [255, 235, 0] : [255, 255, 255]),
          getLineColor: [0, 0, 0],
          stroked: true,
          lineWidthMinPixels: 1.5,
          radiusUnits: "pixels",
          getRadius: (d) => (d.first ? 7 : 5),
        }),
        // The selected cell: outline only, so the pixel underneath stays visible.
        new PolygonLayer<S2Cell>({
          id: "selected-cell",
          data: selected ? [selected] : [],
          getPolygon: (c) => c.ring,
          getLineColor: [255, 235, 0, 255],
          getLineWidth: 2,
          lineWidthUnits: "pixels",
          stroked: true,
          filled: false,
        }),
        // A 10 m cell is sub-pixel when zoomed out: a ring marks where it is.
        new ScatterplotLayer<S2Cell>({
          id: "selected-locator",
          data: selected && zoom < 16 ? [selected] : [],
          getPosition: (c) => cellCentre(c),
          stroked: true,
          filled: false,
          getLineColor: [255, 235, 0, 255],
          lineWidthMinPixels: 2,
          radiusUnits: "pixels",
          getRadius: 12,
        }),
  ];
  makeLayersRef.current = makeLayers;
  const layers = makeLayers(true);
  // The swipe's second map shows the same overlay (the embeddings excepted): refresh it with every render.
  useEffect(() => { compareOverlay.current?.setProps({ layers: makeLayers(false) as never }); });
  // Test / benchmark handles: the analysis state, the resident tiles, and a sampler (step 3).
  useEffect(() => {
    const w = window as unknown as Record<string, unknown>;
    w.__labellerBench = { status, mode, featureSet, pair, fitMethod, query: query ? Array.from(query.vector) : null, clusterFit: clusterFit && { k: clusterFit.k, ms: clusterFit.ms, loss: clusterFit.loss, method: clusterFit.method, dims: clusterFit.centroids.length / clusterFit.k, sampleYearIdx: clusterFit.sampleYearIdx, centroids: Array.from(clusterFit.centroids), bias: Array.from(clusterFit.bias) } };
    w.__labellerAnalysis = analysis;
    w.__labellerPatch = patch;
    w.__labellerRerun = () => analysis.setTask(backend ? task : null);       // tests: run the current task again on the (possibly edited) tiles
    w.__labellerProbColor = probColor;
    w.__labellerSample = (feature: FeatureSet, n: number) => samplePixels(analysis.residentTiles(), n, feature);
  });
    // Test/debug handle (as errapp's __layers): which deck layers exist and whether each is visible.
  useEffect(() => {
    (window as unknown as { __labellerDeck?: unknown }).__labellerDeck = layers.map((l) => ({ id: l.id, visible: (l.props as { visible?: boolean }).visible !== false }));
  });

  return (
    // The app's layout (label_app.html 502-503): the map area, then the strip row, then the counts row.
    <div style={{ display: "flex", flexDirection: "column", width: "100%", height: "100%" }}>
    <div style={{ position: "relative", flex: "1 1 0", minHeight: 0 }}>
      <MaplibreMap
        ref={mapRef}
        initialViewState={{
          longitude: DEFAULT_LOCATION.longitude,
          latitude: DEFAULT_LOCATION.latitude,
          zoom: DEFAULT_LOCATION.zoom,
        }}
        mapStyle="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json"
        onZoom={(e) => {
          setBelowMinZoom(e.viewState.zoom < MIN_ZOOM);
          setZoom(e.viewState.zoom);
        }}
        onClick={handleClick}
        // Test/debug handle: the Playwright test unprojects pixels through it.
        onLoad={(e) => {
          (window as unknown as { __labellerMap?: unknown }).__labellerMap = e.target;
          // step 2: the imagery stack and the layer-controls card go onto this map
          void mountImagery(e.target as never, imageryHost).then((api) => {
            imagery.current = api;
            (window as unknown as { __labellerImagery?: unknown }).__labellerImagery = api;
            setLayersReady(true);
          }).catch((err) => console.error("layer controls failed to mount", err));
        }}
        onDblClick={() => { if (live.current.draw) finishDraw(); }}
        onMouseMove={(e) => { if (live.current.draw) setDrawCursor([e.lngLat.lng, e.lngLat.lat]); }}
        doubleClickZoom={!draw}
        // Shift-click labels a negative example rather than starting a box zoom
        boxZoom={false}
        cursor={
          draw || mode === "similarity" || mode === "classifier" ? "crosshair" : "grab"
        }
      >
        <DeckGlOverlay
          layers={layers}
          widgets={[new LoadingWidget(loadingWidgetProps)]}
          interleaved
          onDeviceInitialized={setDevice}
        />
      </MaplibreMap>
      {belowMinZoom && <ZoomNotice />}
      {mode === "classifier" && !classifier && (
        <ClassifierNotice
          positives={points.filter((point) => point.label === 1).length}
          negatives={points.filter((point) => point.label === 0).length}
        />
      )}
      {help && <HelpOverlay onClose={() => setHelp(false)} />}
      <LabelPanel
          poly={poly ? { id: poly.id, count: poly.pc.count, areaM2: poly.pc.areaM2, centroid: poly.pc.centroid, epsg: poly.pc.epsg, crossesSeam: poly.pc.crossesSeam } : null}
          drawing={draw ? draw.length : null}
          links={links}
          modelRead={modelRead}
          canDelete={!!selectedKey && !!labels[selectedKey]}
          onDraw={togglePolygon}
          onDelete={deleteSelected}
          onExportGeo={exportGeo}
          onExportCells={exportCells}
          cell={selected}
          cellId={selectedId}
          centre={selected ? cellCentre(selected) : null}
          draft={draft}
          isSaved={!!selectedKey && !!labels[selectedKey]}
          savedCount={Object.keys(labels).length}
          toast={toast}
          expert={expert}
          yearShown={YEAR_ORIGIN + yearIdx}
          onExpert={switchExpert}
          onPick={pick}
          onFlag={toggleFlag}
          onConf={setConf}
          onNotes={(notes) => update((d) => ({ ...d, notes }))}
          onYear={(y) => update((d) => ({ ...d, year: d.year === y ? null : y }))}
          onReason={setReason}
          onReasonText={(reasonText) => update((d) => ({ ...d, reasonText }))}
          onSave={save}
          onExport={exportCsv}
          onImport={(f) => void importCsv(f)}
          onHelp={() => setHelp(true)}
        />
      <ControlPanel
        featureSet={featureSet}
        onFeatureSetChange={setFeatureSet}
        fitMethod={fitMethod}
        onFitMethodChange={setFitMethod}
        changeRange={changeRange}
        changeThreshold={changeThreshold}
        onChangeRangeChange={setChangeRange}
        onChangeThresholdChange={setChangeThreshold}
        yearUnused={pair}
        topSlot={
          <PatchPicker
            index={patchIndex} indexError={patchIndexErr} entry={patchEntry} patch={patch} status={patchStatus + (probsStatus && probsStatus.entry === patch?.entry ? " · " + probsStatus.text : "")}
            noProbs={noProbs}
            layer={patchLayer} onLayer={setPatchLayer} lowConf={lowConf} onLowConf={setLowConf}
            opacity={patchOpacity} changeOnly={patchFilter === "change"} stableOnly={patchFilter === "stable"} visible={patchOn}
            onPick={(en) => void pickPatch(en)} onOpacity={setPatchOpacity} onChangeOnly={(v) => setPatchFilter(v ? "change" : "all")} onStableOnly={(v) => setPatchFilter(v ? "stable" : "all")} onVisible={setPatchOn}
          />
        }
        locationId={locationId}
        yearIdx={yearIdx}
        bandLabels={bandLabels}
        rgb={rgb}
        mode={mode}
        colormapName={colormapName}
        opacity={opacity}
        showBackdrop={showBackdrop}
        notice={notice}
        query={query}
        similarityRange={similarityRange}
        similarityThreshold={similarityThreshold}
        clusterCount={clusterCount}
        clusterFit={clusterFit}
        points={points}
        nextLabel={nextLabel}
        probabilityThreshold={probabilityThreshold}
        logisticOptions={logisticOptions}
        status={status}
        backend={backend}
        onLocationChange={handleLocationChange}
        onYearIdxChange={setYearIdx}
        onRgbChange={setRgb}
        onModeChange={setMode}
        onColormapNameChange={setColormapName}
        onOpacityChange={setOpacity}
        onShowBackdropChange={setShowBackdrop}
        onSimilarityRangeChange={setSimilarityRange}
        onSimilarityThresholdChange={setSimilarityThreshold}
        onClusterCountChange={setClusterCount}
        onRefitClusters={fitClusters}
        onNextLabelChange={setNextLabel}
        onClearPoints={() => setPoints([])}
        onProbabilityThresholdChange={setProbabilityThreshold}
        onLogisticOptionsChange={setLogisticOptions}
      />
    </div>
      {stripPatches.length > 0 && <PatchStrip patches={stripPatches} current={stripCurrent} onGo={goPatch} />}
      <div id="counts" data-testid="counts">{stripPatches.length > 0
        ? `${stripPatches.length} patches · ${stripPatches.filter((p) => p.labels > 0).length} with labels`
        : ""}</div>
    </div>
  );
}
