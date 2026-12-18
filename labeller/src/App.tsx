import { BitmapLayer, PathLayer, PolygonLayer, ScatterplotLayer } from "@deck.gl/layers";
import { MapLibreOverlay } from "@deck.gl/maplibre";
import {
  COLORMAP_INDEX,
  createColormapTexture,
  decodeColormapSprite,
} from "@developmentseed/deck.gl-raster/gpu-modules";
import colormapsPngUrl from "@developmentseed/deck.gl-raster/gpu-modules/colormaps.png";
import type { GetTileDataOptions } from "@developmentseed/deck.gl-zarr";
import { ZarrLayer, ZarrSource } from "@developmentseed/deck.gl-zarr";
import type { Device, Texture } from "@luma.gl/core";
import { DeckGlOverlay } from "./shared/index.js";
import { deckLayerName, LoadingPill, LoadWatch } from "./ui/loading-pill.js";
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
import { s2Cell, utmEpsg, utmForward, utmInverse } from "./label/cell.js";
import { transitionRgb } from "./label/classes.js";
import type { KeyActions } from "./label/keys.js";
import { useLabelKeys } from "./label/keys.js";
import type { Draft, LabelRecord } from "./label/store.js";
import {
  BATCH_ID, buildPolygonRecord, buildRecord, CAMPAIGN, cellCentre, cellId, cellRing, downloadText, draftFromRecord,
  emptyDraft, isPolygonRecord, loadExpert, loadLabels, mergeImport, normaliseDraft, orderedIds, parseCSV,
  persistLabels, recordFromExport, saveable, saveExpert, slugExpert, toCSV,
  checkedCsv, loadChecked, persistChecked, type CheckedPatch,
} from "./label/store.js";
import { secondsOnPoint, startPoint } from "./label/timer.js";
import { HelpOverlay } from "./ui/help-overlay.js";
import { LabelPanel } from "./ui/label-panel.js";
import type { ClusterFit, FitMethod, LabeledPoint, Mode } from "./ui/control-panel.js";
import { ControlPanel } from "./ui/control-panel.js";
import { ZoomNotice } from "./ui/zoom-notice.js";
import type { Theme } from "./theme/theme.js";
import { currentTheme, setTheme } from "./theme/theme.js";
import type { Tool } from "./ui/draw-toolbar.js";
import { DrawToolbar } from "./ui/draw-toolbar.js";
import type { Paint } from "./ui/paint-tool.js";
import type { StrokeDelta } from "./ui/paint-tool.js";
import { BRUSH_MAX, BRUSH_MIN, BRUSH_STORE, clearDelta, emptyDelta, emptyPaint, nextBrush, PaintBar, paintRing, paintRuns, strokeSegment, undoDelta } from "./ui/paint-tool.js";
import { MaskCompositor, type MaskSrc, type MaskTile, PaintRaster } from "./label/mask-raster.js";
import type { BoxB } from "./ui/box-tool.js";
import { BoxTool, boxRing, initialBox } from "./ui/box-tool.js";
// ── step 2 ──
import "./layers/layers.css";
import type { ImageryApi, MosaicMeta } from "./layers/imagery.js";
import { DECK_FLOOR, mountImagery } from "./layers/imagery.js";
import { googleEarthUrl, waybackSiteUrl } from "./layers/links.js";
import { cellsCsv, cellsOfRecord, pointsGeoJSON, polygonsGeoJSON } from "./label/export.js";
import type { LonLat, PolyCells, Run } from "./label/polygon.js";
import { cellCentreUtm, cellsOfRuns, MAX_MASK_RUNS, MAX_POLY_CELLS, MAX_SCAN_CELLS, pointInRing, polygonCells, ringFromWkt, runCount, runsFromText, runsOfCells } from "./label/polygon.js";
import { PatchPicker } from "./ui/patch-picker.js";
import type { StripPatch } from "./ui/patch-strip.js";
import type { PatchSet } from "./ui/patch-picker.js";
import { PatchStrip } from "./ui/patch-strip.js";
import type { IndexEntry, PatchMap } from "./patchmap/load.js";
import { classAt, classAtUtmCell, fetchIndex, loadPatch, loadProbs, NODATA, prefetchPatch, PROB_SCALE } from "./patchmap/load.js";
import { prefetch, stopPrefetch } from "./patchmap/filecache.js";
import { loadSheetConfig, noteLocal, onSyncStatus, pull, type SyncStatus } from "./label/sync.js";
import { indexFromFiles } from "./patchmap/local.js";
import type { LocalMosaicLayer } from "./layers/local-mosaic.js";
import { allLayers as allMosaicLayers, classesAtCells, looksLikeMosaic, onMosaicError, openLocalMosaics, valueAt as mosaicValueAt } from "./layers/local-mosaic.js";
/** The served run's block label (server/maps.mjs RUN_RE); comparison runs carry their own labels. */
const SERVED_BLOCK = "s0";
/** The block a "differs from" comparison reads against, or null for the served block itself. */
const refBlockFor = (block: string): string | null =>
  block === SERVED_BLOCK ? null : block === `${SERVED_BLOCK} sharp` ? SERVED_BLOCK
    : block.endsWith(" sharp") ? `${SERVED_BLOCK} sharp` : SERVED_BLOCK;
import type { QuadImage } from "./patchmap/render.js";
import type { BlendStyle, PatchFilter, PatchLayerKind } from "./patchmap/render.js";
import { buildQuadImages, closeQuadImages, probColor } from "./patchmap/render.js";
import { gridBounds, meshQuads } from "./patchmap/geo.js";
import { buildPreview, previewGrid } from "./analysis/label-preview.js";

const DEFAULT_LOCATION = LOCATIONS[0]!;
const DEFAULT_YEAR_IDX = 8; // 2025
/** deck parameters for layers drawn flat on the map: no depth test and no depth writes, so the stacking order
 *  (the layer list, and beforeId for the embeddings) is all that decides what is on top. */
const FLAT_2D = { depthCompare: "always", depthWriteEnabled: false } as const;
/** A Space held at least this long (ms) is a peek: the layers come back on release. A tap toggles. */
const PEEK_MS = 450;
/** The box tool needs at least this zoom: below it a 40%-of-the-screen box is millions of 10 m cells. */
const BOX_MIN_ZOOM = 12;
/** "Seed the classifier": at most this many positive and this many negative examples. */
const SEED_PER_CLASS = 100;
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

/** `mask`: a polygon/box saved in a model mode carries ONLY the cells the model showed inside it (see `modelMask`). */
type PolyMask = { runs: Run[] };
type PolySel = { id: string | null; ring: LonLat[]; pc: PolyCells; mask?: PolyMask | null };
/** The cells a polygon selection labels: its mask when it has one, else every cell of the geometry. */
const selRuns = (ps: PolySel): Run[] => ps.mask?.runs ?? ps.pc.runs;
/** The paint tool's paint, and the selection's mask: the selection yellow. */
const PAINT_RGB = [255, 235, 0] as const;
/** Mask tiles (label/mask-raster.ts) as BitmapLayers: nearest-neighbour, so a cell is a crisp square at any zoom. */
const maskLayers = (prefix: string, tiles: MaskTile[], opacity: number, visible: boolean) =>
  tiles.map((t) => new BitmapLayer({
    id: `${prefix}-${t.key}`, image: t.image, bounds: t.bounds as never, opacity, visible, pickable: false,
    textureParameters: { minFilter: "nearest", magFilter: "nearest", mipmapFilter: "none",
      addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" } as never,
  }));
/** A label record's mask, parsed once per record object (records are replaced, never edited, on a change). */
const maskSrcOf = new WeakMap<LabelRecord, MaskSrc | null>();
let maskSrcSeq = 0;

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

  const [mode, setMode] = useState<Mode>("rgb");   // the overlay starts off: plain imagery first
  // Which ONNX Runtime execution provider this browser gets; `null` until known
  const [backend, setBackend] = useState<Backend | null>(null);
  const [colormapName, setColormapName] =
    useState<keyof typeof COLORMAP_INDEX>("magma");
  const [opacity, setOpacity] = useState(0.85);
  const [showBackdrop, setShowBackdrop] = useState(true);
  /** Draw what a polygon or box will label (picked clusters; classifier / change at >= the threshold; picked map classes)
   *  in the selection's yellow. */
  const [highlightLabel, setHighlightLabel] = useState(true);
  /** The yellow on the LABEL grid (analysis/label-preview.ts): its mesh images, and whether it is on (else, zoomed out, the
   *  overlay's own approximate yellow is drawn). `viewTick` moves on every moveend, so the preview follows the view. */
  const [previewQuads, setPreviewQuads] = useState<QuadImage[]>([]);
  const [previewActive, setPreviewActive] = useState(false);
  const [viewTick, setViewTick] = useState(0);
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
  // Clusters mode: the clusters (segments) that count towards labels -- a box saved in this mode labels only their
  // cells -- and that "Seed the classifier" turns into positive examples. Ids belong to ONE fit: a refit clears them.
  const [segSel, setSegSel] = useState<number[]>([]);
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
    setSegSel([]);                      // cluster ids belong to one fit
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

  useEffect(() => { setSegSel([]); }, [clusterFit]);
  const toggleSegment = useCallback((j: number) => {
    setSegSel((s) => (s.includes(j) ? s.filter((x) => x !== j) : [...s, j].sort((a, b) => a - b)));
  }, []);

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

  /** The cluster of one feature vector under the CURRENT fit: argmax of centroids . v + bias, first index on a tie --
   *  the `clusters` / `clusters_diff` graph's own rule (models/make_models.py), so it is the colour on screen. -1: no fit. */
  const clusterOf = useCallback((v: Float32Array): number => {
    if (!clusterFit || clusterFit.feature !== featureSet) return -1;
    const { centroids, bias, k } = clusterFit, d = v.length;
    let best = -1, bestScore = -Infinity;
    for (let j = 0; j < k; j++) {
      let sc = bias[j]!;
      for (let c = 0; c < d; c++) sc += centroids[j * d + c]! * v[c]!;
      if (sc > bestScore) { bestScore = sc; best = j; }
    }
    return best;
  }, [clusterFit, featureSet]);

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

  /** Shift-click outside Clusters/Classifier mode: pick or unpick the map class under the pointer for "Label only these
   *  classes" (as shift-click picks clusters). Set below, where the loaded maps are known; false = no map class there. */
  const classPickAt = useRef<(lon: number, lat: number) => boolean>(() => false);
  const handleClick = useCallback(
    (event: MapLayerMouseEvent) => {
      const { lng: longitude, lat: latitude } = event.lngLat;
      // Step 2: while a polygon is being drawn a click is a vertex (and only a click: a drag pans).
      if (live.current.draw) { addVertex(longitude, latitude); return; }
      // The box tool owns the map: a click outside the box neither selects a cell nor feeds the mode
      if (live.current.box) return;
      // so does the paint tool (a click is a one-dab stroke, handled by its own pointer listeners)
      if (live.current.paintOn) return;
      // The point tool: the click is a point sample, nothing else -- the cell under it even inside a saved
      // polygon (no Alt needed), and no Similarity query or Classifier example taken from it.
      if (live.current.pointTool) { selectAt(longitude, latitude); return; }
      // Clusters mode: shift-click adds/removes the cluster under the pointer (the cell selection is left alone) --
      // before the saved-polygon test, which would otherwise swallow it anywhere inside a saved box
      if (mode === "clusters" && event.originalEvent.shiftKey) {
        const v = pixelAt(longitude, latitude);
        const j = typeof v === "string" ? -1 : clusterOf(v);
        if (j < 0) { setNotice(v === "no-data" ? "That pixel has no data." : "No clusters there yet."); return; }
        setNotice(null);
        toggleSegment(j);
        return;
      }
      if (event.originalEvent.shiftKey && mode !== "classifier" && classPickAt.current(longitude, latitude)) return;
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
    [mode, nextLabel, pixelAt, clusterOf, toggleSegment],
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
      // the picked clusters in yellow: what a polygon or box will label
      // the picked clusters in yellow: what a polygon or box will label. On the label grid when the preview is on (the
      // overlay is then only faded), else on the mosaic's own pixels
      if (previewActive) return { kind: "clusters", opacity, fadeAll: true };
      return { kind: "clusters", opacity, highlightMask: highlightLabel ? segSel.reduce((m, j) => (j >= 0 && j < 31 ? m | (1 << j) : m), 0) : 0 };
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
      // classifier and change label what they show at >= the threshold: that, in yellow (similarity labels nothing)
      highlight: highlightLabel && mode !== "similarity" && !previewActive,
      fadeAll: previewActive,
    };
  }, [
    previewActive,
    highlightLabel,
    segSel,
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
  /** patches marked as looked over (per expert), labelled or not */
  const [checked, setChecked] = useState<Record<string, CheckedPatch>>(() => loadChecked(loadExpert()));
  const [toast, setToast] = useState<string | null>(null);
  const [help, setHelp] = useState(false);
  // Space: hide every layer but the basemap imagery (a toggle; a hold longer than PEEK_MS is a peek and
  // restores on release, which is what the old hold-Space did to the embedding overlay alone)
  const [layersHidden, setLayersHidden] = useState(false);
  const spaceDownAt = useRef<{ at: number; wasHidden: boolean } | null>(null);
  const hiddenRef = useRef(false);
  // L: hide only the labels (saved cells, point dots, polygons and their masks, the selection's mask and the paint
  // tool's brush strokes -- not the brush itself); everything else stays
  const [labelsHidden, setLabelsHidden] = useState(false);
  // step 2+: the box tool's rectangle (lon/lat bounds) while that tool is the active one
  const [box, setBox] = useState<BoxB | null>(null);
  // the point-sample tool: no geometry of its own, so it survives a save, a patch step and a jump to a label
  const [pointTool, setPointTool] = useState(false);
  // the paint tool (ui/paint-tool.tsx): on/off, the painted cells (a ref, mutated per pointer move) and their image
  // (label/mask-raster.ts, updated cell by cell), the strokes to undo (what each changed, not a copy of the paint), the
  // brush diameter in cells and where the brush is on the map. While a stroke is drawn the deck layers are pushed
  // straight to the overlay once a frame (`pushDeck`), without re-rendering the app; `paintVer` re-renders it for the
  // bar's count, at the end of a stroke and a few times a second during one.
  const [paintOn, setPaintOn] = useState(false);
  const paintRef = useRef<Paint | null>(null);
  const paintRaster = useRef<PaintRaster | null>(null);
  const [paintVer, setPaintVer] = useState(0);
  const paintUndo = useRef<StrokeDelta[]>([]);
  const [brush, setBrushState] = useState(() => {
    const v = Number(localStorage.getItem(BRUSH_STORE));
    return Number.isFinite(v) && v >= BRUSH_MIN && v <= BRUSH_MAX ? v : 3;
  });
  const brushRef = useRef(brush);
  brushRef.current = brush;
  const stepBrush = useCallback((dir: 1 | -1) => setBrushState((b) => { const n = nextBrush(b, dir); localStorage.setItem(BRUSH_STORE, String(n)); return n; }), []);
  const brushAt = useRef<{ at: LonLat; erase: boolean } | null>(null);
  /** Ends the stroke in progress, if any (set by the paint tool's pointer handlers): Undo, Clear, Enter or leaving the
   *  tool mid-stroke must not leave it writing into the paint they just changed. */
  const abortStroke = useRef<() => void>(() => {});
  const clearPaint = () => { abortStroke.current(); paintRef.current = null; paintRaster.current = null; paintUndo.current = []; brushAt.current = null; setPaintVer((v) => v + 1); };
  /** The main deck overlay (shared/deckgl-overlay.tsx), for `pushDeck`. */
  const deckOverlay = useRef<MapLibreOverlay | null>(null);
  /** cells painted and not yet made the selection: the label panel waits for them (`lockedBy`) */
  const paintPending = paintOn && (paintRef.current?.count ?? 0) > 0;
  /** Leave the polygon / box / paint tool without a word: the map is about to go somewhere else (a saved label, a patch). */
  const dropTools = () => { setDraw(null); setDrawCursor(null); setBox(null); setPaintOn(false); clearPaint(); };
  const [theme, setThemeState] = useState<Theme>(currentTheme);
  const changeTheme = useCallback((t: Theme) => { setTheme(t); setThemeState(t); }, []);
  // Only which side of zoom 16 and 17 the map is on matters (the saved-point dots, the selection ring). Kept as that
  // band, not the zoom: a zoom in state re-rendered the whole app and rebuilt every deck layer on every animation frame.
  const zoomBandOf = (z: number): 0 | 1 | 2 => (z < 16 ? 0 : z < 17 ? 1 : 2);
  const [zoomBand, setZoomBand] = useState(() => zoomBandOf(DEFAULT_LOCATION.zoom));
  // Cells visited, most recent last: Backspace goes back along it.
  const history = useRef<{ lon: number; lat: number }[]>([]);
  const live = useRef<{ labels: Record<string, LabelRecord>; selected: S2Cell | null; poly: PolySel | null; draw: LonLat[] | null; box: BoxB | null; pointTool: boolean; paintOn: boolean; paintPending: boolean;
    draft: Draft; yearIdx: number; expert: string; help: boolean; patch: PatchMap | null }>(null!);
  const imagery = useRef<ImageryApi | null>(null);
  /** Settles when the layer controls have mounted (or failed to): a folder opened before then WAITS for them rather than
   *  failing. They mount on the map's `load`, which waits for the base style, and then read the app config, so on a slow
   *  network a folder can easily be opened first. */
  const imageryWait = useRef<{ p: Promise<ImageryApi>; ok: (a: ImageryApi) => void; bad: (e: Error) => void } | null>(null);
  if (!imageryWait.current) {
    let ok!: (a: ImageryApi) => void, bad!: (e: Error) => void;
    const p = new Promise<ImageryApi>((a, b) => { ok = a; bad = b; });
    p.catch(() => { /* reported where it is awaited */ });
    imageryWait.current = { p, ok, bad };
  }
  const [waitingImagery, setWaitingImagery] = useState(false);
  /** The layer controls, waiting up to `ms` for them to mount; throws a message that says why they are not there. */
  const needImagery = useCallback(async (ms: number): Promise<ImageryApi> => {
    if (imagery.current) return imagery.current;
    setWaitingImagery(true);
    try {
      return await Promise.race([
        imageryWait.current!.p.catch((e: Error) => { throw new Error(`the layer controls failed to start (${e.message}); reload the page`); }),
        new Promise<never>((_, bad) => setTimeout(() => {
          const map = mapRef.current?.getMap();
          bad(new Error(!map || !map.isStyleLoaded()
            ? `the map has not finished loading after ${ms / 1000} s: its base style (basemaps.cartocdn.com) did not arrive. Check the network or an ad/content blocker, then reload the page`
            : `the layer controls have not started after ${ms / 1000} s; reload the page`));
        }, ms)),
      ]);
    } finally { setWaitingImagery(false); }
  }, []);
  const [layersReady, setLayersReady] = useState(false);
  const [showEmbedding, setShowEmbedding] = useState(false);

  // ── what a shape will label, in yellow on the LABEL grid (analysis/label-preview.ts) ──
  // Rebuilt (debounced) when the view settles, new model output lands, or the pick / threshold changes. Zoomed out past
  // MAX_PREVIEW_CELLS it is off and the overlay's own yellow is drawn (a cell is then about one screen pixel).
  const previewShown = useRef<QuadImage[]>([]);
  useEffect(() => {
    const masked = mode === "clusters" ? segSel.length > 0 : mode === "classifier" || mode === "change";
    const map = mapRef.current?.getMap();
    const clear = () => {
      const old = previewShown.current; previewShown.current = [];
      setPreviewQuads([]); if (old.length) requestAnimationFrame(() => requestAnimationFrame(() => closeQuadImages(old)));
    };
    if (!highlightLabel || !showEmbedding || !masked || !source || !map || map.getZoom() < MIN_ZOOM) { setPreviewActive(false); clear(); return; }
    const b = map.getBounds();
    const grid = previewGrid(b.getWest(), b.getSouth(), b.getEast(), b.getNorth());
    if (!grid) { setPreviewActive(false); clear(); return; }
    setPreviewActive(true);
    let cancelled = false;
    const t = setTimeout(() => {
      const sel = new Set(segSel);
      const thr = mode === "classifier" ? probabilityThreshold : changeThreshold;
      const keep = mode === "clusters" ? (v: number) => v >= 0 && sel.has(Math.round(v)) : (v: number) => v >= thr;
      const img = buildPreview(grid, source, (k) => analysis.getTile(k), (tile) => analysis.outputOf(tile), keep);
      if (!img) { clear(); return; }
      void Promise.all(meshQuads(grid).map(async (quad) => ({
        quad, image: await createImageBitmap(img, quad.sx, quad.sy, quad.sw, quad.sh, { premultiplyAlpha: "none" }),
      }))).then((q) => {
        if (cancelled) { closeQuadImages(q); return; }
        const old = previewShown.current; previewShown.current = q; setPreviewQuads(q);
        if (old.length) requestAnimationFrame(() => requestAnimationFrame(() => closeQuadImages(old)));
      });
    }, 150);
    return () => { cancelled = true; clearTimeout(t); };
  }, [highlightLabel, showEmbedding, mode, segSel, source, analysis, probabilityThreshold, changeThreshold, status?.renderVersion, viewTick]);
  useEffect(() => () => closeQuadImages(previewShown.current), []);
  const compareOverlay = useRef<MapLibreOverlay | null>(null);
  const makeLayersRef = useRef<(zarr: boolean) => unknown[]>(() => []);
  /** The current layers, straight to both deck overlays, without re-rendering the app: the paint tool's per-frame
   *  redraw. The layers read the paint and the brush from refs, so they are the latest whoever builds them. */
  const pushDeck = useCallback(() => {
    deckOverlay.current?.setProps({ layers: makeLayersRef.current(true) as never });
    compareOverlay.current?.setProps({ layers: makeLayersRef.current(false) as never });
  }, []);
  // ── the patch picker's state ──
  const [patchIndex, setPatchIndex] = useState<IndexEntry[] | null>(null);
  const [patchIndexErr, setPatchIndexErr] = useState<string | null>(null);
  /** Patch sets: the run folders opened by one pick (a labeller's set of 100, a comparison run, ...). The strip, the Patch
   *  list and the prefetch show the CURRENT set only, so opening another set replaces the strip rather than appending to
   *  it; every opened run stays in the index (a patch's other seed blocks, and switching back, need no reopening). No
   *  sets (the dev server's index): everything is one list, as before. */
  const [patchSets, setPatchSets] = useState<PatchSet[]>([]);
  const [patchSetKey, setPatchSetKey] = useState<string | null>(null);
  /** No /maps/ server (the published site): the maps come from a folder the user picks (patchmap/local.ts). */
  const [patchNoServer, setPatchNoServer] = useState(false);
  const [patchEntry, setPatchEntry] = useState<IndexEntry | null>(null);
  const [patch, setPatch] = useState<PatchMap | null>(null);
  /** The picked country maps drawn now (layers/local-mosaic.ts), as the layer controls report them. */
  const [mosaicOn, setMosaicOn] = useState<LocalMosaicLayer[]>([]);
  /** the country maps' controls (Model maps), as imagery.ts reports them */
  const [mosaicMeta, setMosaicMeta] = useState<MosaicMeta | null>(null);
  /** "Label only these classes": class NAMES (so one choice works on a patch map and a country map alike). */
  const [classPick, setClassPick] = useState<string[]>([]);
  const [patchStatus, setPatchStatus] = useState("");
  const [patchOpacity, setPatchOpacity] = useState(0.8);
  // "Change only" and "Stable only" are one setting: ticking one unticks the other, neither shows all
  const [patchFilter, setPatchFilter] = useState<PatchFilter>("all");
  // step 3: the layer (class map / max-class probability) and the low-confidence filter (null = off)
  const [patchLayer, setPatchLayer] = useState<PatchLayerKind>("class");
  const [patchBlend, setPatchBlend] = useState<BlendStyle>("suppress");
  const [lowConf, setLowConf] = useState<number | null>(null);
  // comparison runs: draw only the pixels whose class differs from the served block's map of the same patch
  const [diffOn, setDiffOn] = useState(false);
  const [refPatch, setRefPatch] = useState<PatchMap | null>(null);
  const [patchOn, setPatchOn] = useState(true);
  const [quads, setQuads] = useState<QuadImage[]>([]);
  hiddenRef.current = layersHidden;
  live.current = { labels, selected, poly, draw, box, pointTool, paintOn, paintPending, draft, yearIdx, expert, help, patch };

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
    if (!ring) return null;
    // a malformed mask is NO cells (never "every cell of the geometry"); indices are on the saved zone r.epsg
    const mask = r.cell_mask ? { runs: runsFromText(r.cell_mask) ?? [] } : null;
    const pc = polygonCells(ring);
    return { id: r.point_id, ring, pc: mask ? { ...pc, epsg: r.epsg } : pc, mask };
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
      dropTools();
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
    dropTools();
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
      ? buildPolygonRecord(ps.ring, ps.pc, d, YEAR_ORIGIN + yi, who, secondsOnPoint(), ps.id ?? undefined, imagery.current?.captureNotes(), ps.mask)
      : buildRecord(sel!, d, YEAR_ORIGIN + yi, who, secondsOnPoint(), imagery.current?.captureNotes());
    // a new polygon now has an id: saving again edits it rather than minting a second label
    if (ps && !ps.id) setPoly({ ...ps, id: rec.point_id });
    const next = { ...all, [rec.point_id]: rec };
    const failure = persistLabels(who, next);
    live.current.labels = next;                  // now, not at the next render: a Sheet pull answering meanwhile merges into it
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
    live.current.labels = m.next;
    setLabels(m.next);
    // If the selected cell's label was just replaced, show the restored values (app.js 4959-4960).
    if (sel && m.replacedIds.includes(cellId(sel))) setDraft(draftFromRecord(m.next[cellId(sel)]!));
    const ps = live.current.poly;
    if (ps?.id && m.replacedIds.includes(ps.id)) {
      setDraft(draftFromRecord(m.next[ps.id]!));
      setPoly(polyOfRecord(m.next[ps.id]!));     // its geometry and mask may have changed too: never save the old mask over it
    }
    setToast(`Restored from ${file.name}: ${m.added} added, ${m.replaced} replaced, ${m.older} skipped as older, ${m.rejected} rejected.`
      + (failure ? ` Not stored: ${failure}.` : ""));
  }, []);

  // ── the labels in the Google Sheet (label/sync.ts, labeller/apps_script/Code.gs) ──
  // The browser stays the first copy; every change is sent, and this expert's labels on the sheet are pulled in on start
  // and on switching labeller (another computer's labels, deletions included), merged newest-wins.
  const checkedRef = useRef(checked);
  checkedRef.current = checked;
  const [sheet, setSheet] = useState<SyncStatus | null>(null);
  const [sheetReady, setSheetReady] = useState(false);
  useEffect(() => onSyncStatus(setSheet), []);
  const pullSheet = useCallback(async (who: string) => {
    const m = await pull(who, () => ({ labels: live.current.labels, checked: checkedRef.current }));
    if (!m || live.current.expert !== who || !m.got) return;
    const before = live.current.labels;
    live.current.labels = m.labels; checkedRef.current = m.checked;
    setLabels(m.labels); setChecked(m.checked);
    const failure = [persistLabels(who, m.labels), persistChecked(who, m.checked)].filter(Boolean).join("; ");
    // the selected cell or polygon changed under the panel: show the Sheet's version (saving the old draft would undo it)
    const sel = live.current.selected, ps = live.current.poly;
    if (sel && before[cellId(sel)] !== m.labels[cellId(sel)])
      setDraft(m.labels[cellId(sel)] ? draftFromRecord(m.labels[cellId(sel)]!) : emptyDraft());
    if (ps?.id && before[ps.id] !== m.labels[ps.id]) {
      const r = m.labels[ps.id];
      if (r) { setDraft(draftFromRecord(r)); setPoly(polyOfRecord(r)); } else { setPoly(null); setDraft(emptyDraft()); }
    }
    flash(`${m.got} label${m.got === 1 ? "" : "s"} or marks updated from the Sheet.` + (failure ? ` Not stored: ${failure}.` : ""));
  }, [flash, polyOfRecord]);
  useEffect(() => { void loadSheetConfig().then(() => { setSheetReady(true); void pullSheet(live.current.expert); }); }, [pullSheet]);
  useEffect(() => { if (sheetReady) noteLocal(expert, labels, checked); }, [sheetReady, expert, labels, checked]);
  // Another tab of this app saved this expert's labels or marks: take them, rather than writing this tab's older copy
  // over them on the next save (and sending what that copy lacks to the Sheet as deletions).
  useEffect(() => {
    const onStorage = (e: StorageEvent) => {
      const id = slugExpert(live.current.expert);
      if (e.key === `labeller:labels:v1:${id}`) { const l = loadLabels(live.current.expert); live.current.labels = l; setLabels(l); }
      else if (e.key === `labeller:checked:v1:${id}`) { const c = loadChecked(live.current.expert); checkedRef.current = c; setChecked(c); }
    };
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, []);

  /** The sheet line in the label panel: what is in the Sheet, and what is not yet (null = no sheet configured). */
  const sheetText = (st: SyncStatus | null): { text: string; bad: boolean } | null => {
    if (!st || (st.state === "off" && !st.message)) return null;
    if (st.state === "off") return { text: "Type your name above to send your labels to the Sheet.", bad: true };
    if (st.state === "sent") return { text: "✓ All labels are in the Sheet.", bad: false };
    if (st.state === "error") return { text: `${st.waiting} not yet in the Sheet: ${st.message}. They are kept in this browser and sent when it answers.`, bad: true };
    return { text: `Sending ${st.waiting} to the Sheet…`, bad: false };
  };

  /** Switching labeller opens that expert's own workspace (LS.key in app/js/app.js). */
  const switchExpert = useCallback((name: string) => {
    setExpert(name);
    saveExpert(name);
    const mine = loadLabels(name), marks = loadChecked(name);
    setLabels(mine);
    setChecked(marks);
    // the pull below must see the new expert, and merge into THEIR labels, before React renders them
    live.current.expert = name; live.current.labels = mine; checkedRef.current = marks;
    void pullSheet(name);
    const sel = live.current.selected;
    setPoly(null);                                // another expert's polygon (and mask) must not be saved into this workspace
    setDraft(sel && mine[cellId(sel)] ? draftFromRecord(mine[cellId(sel)]!) : emptyDraft());
  }, [pullSheet]);

  /** The label panel waits while a shape is open: the classes, flags, confidence and Save belong to the cells a box, a
   *  polygon or the paint WILL select, and until "Label these cells" (Enter) there is no such selection -- a click there
   *  used to go to whatever was selected before. The keys are held by the same rule. */
  const lockedBy: "polygon" | "box" | "paint" | null = draw ? "polygon" : box ? "box" : paintPending ? "paint" : null;
  const lockedNow = () => {
    const l = live.current;
    const by = l.draw ? "polygon" : l.box ? "box" : l.paintPending ? "paint" : null;
    if (by) flash(by === "polygon" ? "Close the polygon first (Enter or double-click); then pick its classes." : "Label these cells first (Enter), or Esc; then pick their classes.");
    return !!by;
  };
  const keyActions: KeyActions = {
    pick: (y, c) => { if (!lockedNow()) pick(y, c); },
    toggleFlag: (k) => { if (!lockedNow()) toggleFlag(k); },
    setConf: (n) => { if (!lockedNow()) setConf(n); },
    save,
    step,
    patchStep: (d) => patchStepRef.current(d),
    toggleChecked: () => toggleCheckedRef.current(),
    back,
    flicker: (down) => {
      // hiddenRef is written here as well as on render: two Space events before React commits must not read a stale value
      if (down) { const next = !hiddenRef.current; spaceDownAt.current = { at: performance.now(), wasHidden: hiddenRef.current }; hiddenRef.current = next; setLayersHidden(next); return; }
      const d = spaceDownAt.current;
      spaceDownAt.current = null;
      // a hold is a peek: put back what was there at key-down (not a blind toggle: the pill or the card may have
      // changed the state in between, and then there is nothing to put back)
      if (d && performance.now() - d.at >= PEEK_MS && hiddenRef.current !== d.wasHidden) { hiddenRef.current = d.wasHidden; setLayersHidden(d.wasHidden); }
    },
    toggleHelp: () => setHelp((h) => !h),
    toggleLabels: () => setLabelsHidden((h) => !h),
    helpOpen: () => live.current.help,
    closeHelp: () => {
      if (!live.current.help) return false;
      setHelp(false);
      return true;
    },
    year: (y) => { if (imagery.current) void imagery.current.showYear(y); else flash("The layer controls are still loading."); },
    togglePolygon: () => togglePolygon(),
    togglePoint: () => setTool(live.current.pointTool ? "hand" : "point"),
    del: () => deleteSelected(),
    drawing: () => !!live.current.draw || !!live.current.box || live.current.paintOn && live.current.paintPending,
    closePoly: () => finishDraw(),
    dropVertex: () => { if (live.current.draw) setDraw((d) => d && d.slice(0, -1)); else if (live.current.paintOn) undoPaint(); },
    cancelDraw: () => cancelDraw(),
  };
  useLabelKeys(keyActions, save);

  const savedCells = useMemo(
    () =>
      Object.values(labels).filter((r) => !isPolygonRecord(r)).map((r) => ({
        id: r.point_id,
        ring: cellRing(r.epsg, r.cell_x, r.cell_y),
        at: [r.lon, r.lat] as [number, number],
        rgb: transitionRgb(r.transition, r.flags.includes("uninterpretable")),
      })),
    [labels],
  );
  const selectedId = selected ? cellId(selected) : null;

  // ── step 2: polygons ───────────────────────────────────────────────────────
  const savedPolys = useMemo(
    () => Object.values(labels).filter(isPolygonRecord).flatMap((r) => {
      const ring = ringOf(r);
      return ring ? [{ id: r.point_id, ring, masked: !!r.cell_mask, rgb: transitionRgb(r.transition, r.flags.includes("uninterpretable")) }] : [];
    }),
    [labels, ringOf],
  );
  const savedCasing = useMemo(() => [...savedCells, ...savedPolys], [savedCells, savedPolys]);
  // A masked polygon is drawn as its cells, its outline unfilled; so is the selection's mask. The cells are images on
  // the label grid (label/mask-raster.ts), composited per 128-cell tile and kept between saves: a save re-draws only
  // the tiles the new label covers, where one polygon per run of every saved mask was rebuilt and re-tessellated.
  const savedMaskComp = useRef(new MaskCompositor());
  const selMaskComp = useRef(new MaskCompositor());
  const maskTiles = useMemo(() => {
    const srcs: MaskSrc[] = [];
    for (const r of Object.values(labels)) {
      if (!isPolygonRecord(r) || !r.cell_mask) continue;
      let m = maskSrcOf.get(r);
      if (m === undefined) {
        const runs = runsFromText(r.cell_mask);
        m = runs ? { id: ++maskSrcSeq, epsg: r.epsg, runs, rgb: transitionRgb(r.transition, r.flags.includes("uninterpretable")) } : null;
        maskSrcOf.set(r, m);
      }
      if (m) srcs.push(m);
    }
    return savedMaskComp.current.update(srcs);
  }, [labels]);
  const selMaskTiles = useMemo(() => selMaskComp.current.update(poly?.mask && !poly.id
    ? [{ id: ++maskSrcSeq, epsg: poly.pc.epsg, runs: poly.mask.runs, rgb: PAINT_RGB }] : []), [poly]);
  // the same array object between renders unless the selection changed: a new `[x]` every render makes deck re-tessellate
  const polyData = useMemo(() => (poly ? [poly] : []), [poly]);
  const selData = useMemo(() => (selected ? [selected] : []), [selected]);
  const selRingData = useMemo(() => (selected && zoomBand < 1 ? [selected] : []), [selected, zoomBand]);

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
    // Esc: the active drawing tool goes back to the hand
    if (live.current.box) {
      setBox(null);
      flash("Box cancelled.");
      return true;
    }
    if (live.current.pointTool) {
      setPointTool(false);
      flash("Point tool off.");
      return true;
    }
    if (live.current.paintOn) {
      const had = live.current.paintPending;
      setPaintOn(false);
      clearPaint();
      flash(had ? "Paint tool off; the unlabelled painted cells were dropped." : "Paint tool off.");
      return true;
    }
    if (!live.current.draw) return false;
    setDraw(null);
    setDrawCursor(null);
    flash("Polygon cancelled.");
    return true;
  }, [flash]);
  /** The box is axis-aligned on screen only on a north-up, flat map. */
  const setMapBearingNorth = () => { const m = mapRef.current; if (m && (m.getBearing() !== 0 || m.getPitch() !== 0)) m.easeTo({ bearing: 0, pitch: 0, duration: 0 }); };
  /** The toolbar's one active tool (ui/draw-toolbar.tsx): exactly one of hand / polygon / box. The polygon is
   *  `draw !== null`, the box is `box !== null`, the hand is neither, so the P key, the panel's button, the
   *  toolbar and Esc cannot disagree. Leaving a tool drops its unfinished geometry. */
  const setTool = useCallback((t: Tool) => {
    const cur: Tool = live.current.draw ? "polygon" : live.current.box ? "box" : live.current.pointTool ? "point" : live.current.paintOn ? "paint" : "hand";
    if (t === cur) return;
    if ((t === "box" || t === "paint") && (mapRef.current?.getZoom() ?? 0) < BOX_MIN_ZOOM) {
      flash(`Zoom in to zoom ${BOX_MIN_ZOOM} or closer to use the ${t} (at this scale a 10 m cell is far smaller than a screen pixel).`);
      return;
    }
    setDraw(null);
    setDrawCursor(null);
    setBox(null);
    setPointTool(t === "point");
    setPaintOn(t === "paint");
    clearPaint();
    window.clearTimeout(toastTimer.current);          // an old "cancelled" timer must not erase this tool's hint
    if (t === "hand") setToast(null);
    if (t === "point") {
      setToast("Point samples: click a 10 m cell, label it, Enter saves; the tool stays on for the next. O or Esc ends it.");
    } else if (t === "polygon") {
      setDraw([]);
      setToast("Click the vertices. Enter or double-click closes, Backspace drops the last, Esc cancels.");
    } else if (t === "box" && mapRef.current) {
      setMapBearingNorth();
      setBox(initialBox(mapRef.current));
      setToast("Drag the box's edges or corners to size it and its inside to move it. Enter labels every 10 m cell in it, Esc cancels.");
    } else if (t === "paint") {
      setToast("Hold the left button to paint 10 m cells, the right to erase, the middle to pan. Ctrl+= / Ctrl+- size the brush. Enter makes the painted cells one label; Esc ends the tool.");
    }
  }, [flash]);
  // The box is axis-aligned on screen only on a flat north-up map: while it is on, undo any rotation or pitch at once
  // (keyboard Shift+arrows and touch gestures included, which `dragRotate` alone does not stop).
  useEffect(() => {
    const m = mapRef.current?.getMap();
    if (!box || !m) return;
    const f = () => { if (m.getBearing() !== 0 || m.getPitch() !== 0) m.jumpTo({ bearing: 0, pitch: 0 }); };
    m.on("move", f);
    return () => { m.off("move", f); };
  }, [!!box]);
  // The paint tool owns the mouse buttons: left held paints, right held erases, the middle pans (MapLibre's drag-pan and
  // drag-rotate are off meanwhile; the wheel still zooms). Strokes go into `paintRef` on the zone of the first dab and
  // are redrawn once a frame.
  useEffect(() => {
    const m = mapRef.current?.getMap();
    if (!paintOn || !m) return;
    m.dragPan.disable(); m.dragRotate.disable(); m.doubleClickZoom.disable();
    const el = m.getCanvasContainer();
    let mode: "paint" | "erase" | "pan" | null = null;
    let last: [number, number] | null = null, panAt: [number, number] = [0, 0], frame = 0, capWarned = false, dirty = false;
    let stroke: StrokeDelta | null = null, countAt = 0;
    // At most one deck update a frame, for the paint and the brush cursor together (a pointermove is far more often).
    // The layers go straight to the overlay: re-rendering the whole app per frame was most of a stroke's cost. The app
    // itself re-renders (the bar's cell count) only every COUNT_MS during a stroke, and once at its end.
    const COUNT_MS = 250;
    const redraw = (now = false) => {
      if (now) { if (frame) { cancelAnimationFrame(frame); frame = 0; } pushDeck(); return; }
      if (!frame) frame = requestAnimationFrame((t) => {
        frame = 0;
        pushDeck();
        if (dirty && t - countAt > COUNT_MS) { dirty = false; countAt = t; setPaintVer((v) => v + 1); }
      });
    };
    const touch = (c: number, r: number, on: boolean) => {
      paintRaster.current?.set(c, r, on);
      if (stroke) (on ? stroke.added : stroke.removed).push(c, r);
    };
    const where = (e: PointerEvent) => {
      const r = el.getBoundingClientRect(), ll = m.unproject([e.clientX - r.left, e.clientY - r.top]);
      return [wrapLon(ll.lng), ll.lat] as LonLat;
    };
    const dab = (e: PointerEvent) => {
      const [lon, lat] = where(e);
      if (!paintRef.current) {
        paintRef.current = emptyPaint(utmEpsg(lon, lat));
        paintRaster.current = new PaintRaster(paintRef.current.epsg, PAINT_RGB);
        if (stroke) stroke.epsg = paintRef.current.epsg;
      }
      const p = paintRef.current, [x, y] = utmForward(lon, lat, p.epsg), at: [number, number] = [x / 10, y / 10];
      const ok = strokeSegment(p, last, at, brushRef.current, mode === "erase", MAX_POLY_CELLS, touch);
      last = at;
      if (!ok && !capWarned) { capWarned = true; flash(`One label holds at most ${MAX_POLY_CELLS.toLocaleString("en")} cells: label these, then paint on.`); }
      dirty = true;
      redraw();
    };
    abortStroke.current = () => { if (mode === "paint" || mode === "erase") { mode = null; stroke = null; last = null; } };
    const down = (e: PointerEvent) => {
      if (mode) return;                                      // one stroke (or pan) at a time
      if (e.button !== 0 && e.button !== 1 && e.button !== 2) return;
      e.preventDefault(); e.stopPropagation();
      el.setPointerCapture(e.pointerId);
      if (e.button === 1) { mode = "pan"; panAt = [e.clientX, e.clientY]; return; }
      mode = e.button === 2 ? "erase" : "paint";
      if (mode === "erase" && !paintRef.current) { mode = null; return; }   // nothing to erase
      brushAt.current = { at: where(e), erase: mode === "erase" };
      stroke = emptyDelta(paintRef.current?.epsg ?? 0);
      last = null; capWarned = false;
      dab(e);
    };
    const move = (e: PointerEvent) => {
      if (mode === "pan") { m.panBy([panAt[0] - e.clientX, panAt[1] - e.clientY], { duration: 0 }); panAt = [e.clientX, e.clientY]; return; }
      brushAt.current = { at: where(e), erase: mode === "erase" };
      if (mode) dab(e); else redraw();
    };
    const up = (e: PointerEvent) => {
      if (!mode) return;
      if (el.hasPointerCapture(e.pointerId)) el.releasePointerCapture(e.pointerId);
      // the stroke is one undo step (an empty one -- a dab on painted cells, an erase of nothing -- is none)
      if (stroke && (stroke.added.length || stroke.removed.length)) {
        paintUndo.current.push(stroke);
        if (paintUndo.current.length > 30) paintUndo.current.shift();
      }
      if (paintRef.current && !paintRef.current.count) { paintRef.current = null; paintRaster.current = null; }
      stroke = null; mode = null; last = null;
      if (brushAt.current) brushAt.current = { ...brushAt.current, erase: false };
      dirty = false;
      redraw(true);
      setPaintVer((v) => v + 1);
    };
    const leave = () => { if (!mode) { brushAt.current = null; redraw(); } };
    const noMenu = (e: MouseEvent) => e.preventDefault();
    el.addEventListener("pointerdown", down, true);
    el.addEventListener("pointermove", move);
    el.addEventListener("pointerup", up);
    el.addEventListener("pointercancel", up);
    el.addEventListener("pointerleave", leave);
    el.addEventListener("contextmenu", noMenu);
    return () => {
      cancelAnimationFrame(frame);
      el.removeEventListener("pointerdown", down, true);
      el.removeEventListener("pointermove", move);
      el.removeEventListener("pointerup", up);
      el.removeEventListener("pointercancel", up);
      el.removeEventListener("pointerleave", leave);
      el.removeEventListener("contextmenu", noMenu);
      m.dragPan.enable(); m.doubleClickZoom.enable();
      if (!live.current.box) m.dragRotate.enable();
      brushAt.current = null;
      abortStroke.current = () => {};
      pushDeck();
    };
  }, [paintOn, flash, pushDeck]);
  /** Apply `d`'s inverse to the paint (creating it on `d`'s zone if it was cleared), keeping the image in step. */
  const applyUndo = useCallback((d: StrokeDelta) => {
    if (paintRef.current && paintRef.current.epsg !== d.epsg) { paintUndo.current = []; setPaintVer((v) => v + 1); return; }   // another zone's paint: nothing to undo onto
    if (!paintRef.current) { paintRef.current = emptyPaint(d.epsg); paintRaster.current = new PaintRaster(d.epsg, PAINT_RGB); }
    undoDelta(paintRef.current, d, (c, r, on) => paintRaster.current?.set(c, r, on));
    if (!paintRef.current.count) { paintRef.current = null; paintRaster.current = null; }
    setPaintVer((v) => v + 1);
  }, []);
  /** Backspace / the bar's Undo: the paint as it was before the last stroke. */
  const undoPaint = useCallback(() => {
    abortStroke.current();
    const d = paintUndo.current.pop();
    if (d) applyUndo(d);
  }, [applyUndo]);
  /** The bar's Clear: every painted cell erased, as one undoable step. */
  const clearPaintStep = useCallback(() => {
    abortStroke.current();
    const p = paintRef.current;
    if (!p) return;
    paintUndo.current.push(clearDelta(p));
    if (paintUndo.current.length > 30) paintUndo.current.shift();
    paintRef.current = null; paintRaster.current = null;
    setPaintVer((v) => v + 1);
  }, []);
  // Ctrl+= / Ctrl++ / Ctrl+- size the brush while the paint tool is on (and not the page: the browser's zoom is kept off)
  useEffect(() => {
    if (!paintOn) return;
    const onKey = (e: KeyboardEvent) => {
      if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
      const up = e.key === "=" || e.key === "+" || e.code === "NumpadAdd", dn = e.key === "-" || e.key === "_" || e.code === "NumpadSubtract";
      if (!up && !dn) return;
      e.preventDefault();
      stepBrush(up ? 1 : -1);
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [paintOn, stepBrush]);
  const togglePolygon = useCallback(() => {
    if (live.current.draw) { cancelDraw(); return; }
    setTool("polygon");
  }, [cancelDraw, setTool]);
  const toggleBox = useCallback(() => {
    if (live.current.box) { cancelDraw(); return; }
    setTool("box");
  }, [cancelDraw, setTool]);
  /** A closed ring (a polygon's, or the box's four corners) becomes the selection: the same checks, wording
   *  and save path for both. @return true when it became the selection. */
  /** Classifier mode: the cells of `pc` the classifier SHOWS (p >= the threshold, the overlay's own rule), each judged
   *  at its centre's AlphaEarth mosaic pixel with the fitted weights. A string is why there is no mask. */
  const modelMask = useCallback((pc: PolyCells): PolyMask | string => {
    let keep: (v: Float32Array) => boolean;
    let none: string;
    // Change mode reads both years whatever the feature set: the overlay's 1 - cos(e2018, e2024), shown at >= the threshold
    let read: (lon: number, lat: number) => Float32Array | "not-loaded" | "no-data" = pixelAt;
    if (mode === "change") {
      const thr = changeThreshold;
      read = (lon, lat) => {
        const loc = source && locatePixel(source, lon, lat);
        const tile = loc ? analysis.getTile(loc.key) : undefined;
        if (!loc || !tile || !analysis.isCurrent(tile) || !tile.embeddings2) return "not-loaded";
        return readPixelFeature(tile, loc.row, loc.col, "diff") ?? "no-data";   // [e2018, e2024 - e2018]
      };
      keep = (v) => {
        const n = v.length / 2;
        let dot = 0, na = 0, nb = 0;
        for (let i = 0; i < n; i++) { const a = v[i]!, b = a + v[n + i]!; dot += a * b; na += a * a; nb += b * b; }
        return 1 - dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-12) >= thr;
      };
      none = `None of its ${pc.count.toLocaleString("en")} cells shows change at 1 − cos ≥ ${thr.toFixed(2)}: nothing to label.`;
    } else if (mode === "clusters") {
      if (!clusterFit || clusterFit.feature !== featureSet) return "The clusters are not fitted yet.";
      if (!segSel.length) return "Pick the clusters that count first: click their swatches in the panel, or shift-click them on the map.";
      const sel = new Set(segSel);
      keep = (v) => sel.has(clusterOf(v));
      none = `None of its ${pc.count.toLocaleString("en")} cells is in the picked cluster${segSel.length > 1 ? "s" : ""}: nothing to label.`;
    } else {
      if (!classifier) return "Classifier mode has no fitted classifier yet: click at least one positive and one negative (shift-click) example.";
      const w = classifier.weights, b = classifier.bias, thr = probabilityThreshold;
      keep = (v) => {
        let z = b;
        for (let i = 0; i < v.length; i++) z += w[i]! * v[i]!;
        return 1 / (1 + Math.exp(-z)) >= thr;
      };
      none = `The classifier shows none of its ${pc.count.toLocaleString("en")} cells at p ≥ ${thr.toFixed(2)}: nothing to label.`;
    }
    const kept: [number, number][] = [];
    let notLoaded = 0;
    let tooMany = false;
    for (const [cx, cy] of cellsOfRuns(pc.runs)) {
      const [x, y] = cellCentreUtm(cx, cy);
      const [lon, lat] = utmInverse(x, y, pc.epsg);
      const v = read(lon, lat);
      if (v === "not-loaded") { notLoaded++; break; }           // the answer is "no" already: stop scanning
      if (v === "no-data") continue;
      if (keep(v)) { kept.push([cx, cy]); if (kept.length > MAX_POLY_CELLS) { tooMany = true; break; } }
    }
    const what = mode === "clusters" ? "picked clusters hold" : mode === "change" ? "change overlay shows" : "classifier shows";
    if (notLoaded) return `Part of it has no AlphaEarth tile loaded, so the ${mode === "clusters" ? "clusters are" : mode === "change" ? "change is" : "classifier output is"} unknown there. Keep the whole shape on screen (zoom ≥ ${MIN_ZOOM}) and wait for the tiles.`;
    if (tooMany) return `The ${what} more than ${MAX_POLY_CELLS.toLocaleString("en")} cells in it; that is the most one label can hold. Make it smaller${mode === "clusters" ? " or pick fewer clusters" : " or raise the threshold"}.`;
    if (!kept.length) return none;
    const runs = runsOfCells(kept);
    if (runs.length > MAX_MASK_RUNS) return `The ${what} ${kept.length.toLocaleString("en")} cells in ${runs.length.toLocaleString("en")} separate pieces: too speckled to store as one label (limit ${MAX_MASK_RUNS.toLocaleString("en")}). Make it smaller${mode === "clusters" ? "" : " or raise the threshold"}.`;
    return { runs };
  }, [mode, clusterFit, featureSet, segSel, clusterOf, classifier, probabilityThreshold, pixelAt, changeThreshold, source, analysis]);

  /** Clusters -> classifier: examples on a regular grid over the open box (else the map view), positive where the
   *  pixel is in a picked cluster and negative elsewhere, up to SEED_PER_CLASS of each spread evenly; then
   *  Classifier mode. They are ordinary examples (same feature space), so more can be clicked or cleared. */
  const seedClassifier = useCallback(() => {
    const map = mapRef.current;
    if (!clusterFit || clusterFit.feature !== featureSet) { flash("The clusters are not fitted for these features yet."); return; }
    if (!segSel.length || !map) { flash("Pick at least one cluster first."); return; }
    const bx = live.current.box;
    const b = map.getBounds();
    const [w, s, e, n] = bx ? [bx.w, bx.s, bx.e, bx.n] : [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()];
    const sel = new Set(segSel);
    const pos: LabeledPoint[] = [], neg: LabeledPoint[] = [];
    const G = 80;
    for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) {
      const lon = w + ((i + 0.5) / G) * (e - w), lat = s + ((j + 0.5) / G) * (n - s);
      const v = pixelAt(lon, lat);
      if (typeof v === "string") continue;
      const inSel = sel.has(clusterOf(v));
      (inSel ? pos : neg).push({ longitude: lon, latitude: lat, vector: v, label: inSel ? 1 : 0, seeded: true });
    }
    if (!pos.length || !neg.length) { flash(pos.length ? "Every loaded pixel there is in the picked clusters: nothing to contrast them with." : "No loaded pixel there is in the picked clusters."); return; }
    const thin = (a: LabeledPoint[]) => (a.length <= SEED_PER_CLASS ? a : Array.from({ length: SEED_PER_CLASS }, (_, k) => a[Math.floor((k * a.length) / SEED_PER_CLASS)]!));
    const add = [...thin(pos), ...thin(neg)];
    setPoints((prev) => [...prev.filter((p) => !p.seeded), ...add]);   // a re-seed replaces the last seeds, keeps clicks
    setMode("classifier");
    flash(`Classifier seeded from cluster${segSel.length > 1 ? "s" : ""} ${segSel.join(", ")}: ${thin(pos).length} positive and ${thin(neg).length} negative examples${bx ? " from the box" : " from the map view"}.`);
  }, [clusterFit, featureSet, segSel, pixelAt, clusterOf, flash]);

  // ── the class mask: a polygon or box labels only the cells whose MAP class is picked ──
  /** The classes on offer: the loaded patch map's and the drawn country maps', by name, first colour wins. */
  const classOptions = useMemo(() => {
    const out = new Map<string, [number, number, number]>();
    if (patch) patch.legend.names.forEach((n, k) => { if (n && patch.legend.has[k] && !out.has(n)) out.set(n, patch.legend.colors[k]!); });
    for (const L of mosaicOn) for (const e of L.legend) if (e.label && !out.has(e.label)) {
      const c = e.color.replace("#", "");
      out.set(e.label, [parseInt(c.slice(0, 2), 16), parseInt(c.slice(2, 4), 16), parseInt(c.slice(4, 6), 16)]);
    }
    return [...out].map(([label, rgb]) => ({ label, rgb }));
  }, [patch, mosaicOn]);
  /** The picked classes that a loaded map still offers (a pick outlives a map change, but only offered ones apply). */
  const classOn = useMemo(() => classPick.filter((c) => classOptions.some((o) => o.label === c)), [classPick, classOptions]);
  /** Keep the cells of `runs` whose map class is picked: the patch map where it covers a cell, else the first drawn country
   *  map that does (one full-resolution read under the shape). A string is why there is no mask. */
  const classMask = useCallback(async (pc: PolyCells, runs: Run[]): Promise<PolyMask | string> => {
    const want = new Set(classOn);
    const cells = [...cellsOfRuns(runs)];
    const label: (string | null)[] = new Array(cells.length).fill(null);
    if (patch) cells.forEach(([cx, cy], i) => { const hit = classAtUtmCell(patch, pc.epsg, cx * 10, cy * 10); if (hit && hit.name) label[i] = hit.name; });
    for (const L of mosaicOn) {
      const todo = label.flatMap((v, i) => (v === null ? [i] : []));
      if (!todo.length) break;
      let got: (string | null)[];
      try { got = await classesAtCells(L.id, pc.epsg, todo.map((i) => cellCentreUtm(cells[i]![0], cells[i]![1])), (x, y) => utmInverse(x, y, pc.epsg)); }
      catch (e) { return `The class mask cannot be read: ${(e as Error).message}. Zoom in and draw a smaller shape.`; }
      todo.forEach((i, k) => { label[i] = got[k]!; });
    }
    if (label.every((v) => v === null)) return "No loaded map covers that shape, so its classes are unknown: open the patch or country map for it first.";
    const kept = cells.filter((_, i) => label[i] !== null && want.has(label[i]!));
    if (!kept.length) return `None of its ${cells.length.toLocaleString("en")} cells is mapped as ${classOn.join(" or ")}: nothing to label.`;
    if (kept.length > MAX_POLY_CELLS) return `The map has more than ${MAX_POLY_CELLS.toLocaleString("en")} cells of those classes in it; that is the most one label can hold. Make it smaller or pick fewer classes.`;
    const out = runsOfCells(kept);
    if (out.length > MAX_MASK_RUNS) return `Those classes cover ${kept.length.toLocaleString("en")} cells in ${out.length.toLocaleString("en")} separate pieces: too speckled to store as one label (limit ${MAX_MASK_RUNS.toLocaleString("en")}). Make it smaller.`;
    return { runs: out };
  }, [classOn, patch, mosaicOn]);
  const [masking, setMasking] = useState(false);
  classPickAt.current = (lon, lat) => {
    if (!classOptions.length) return false;
    const toggle = (name: string) => {
      const on = classPick.includes(name);
      setClassPick(on ? classPick.filter((c) => c !== name) : [...classPick, name]);
      flash(`${on ? "Unpicked" : "Picked"} ${name}: a polygon or box now labels only ${on && classPick.length === 1 ? "every cell (no class picked)" : "the cells mapped as the picked classes"}.`);
    };
    const hit = patch ? classAt(patch, lon, lat) : null;
    if (hit && hit.name) { toggle(hit.name); return true; }
    if (!mosaicOn.length) { flash("No loaded map there: shift-click a cell of the patch or country map to pick its class."); return true; }
    void (async () => {
      for (const L of mosaicOn) {
        const v = await mosaicValueAt(L.id, lon, lat, false).catch(() => null);
        if (v?.label) { toggle(v.label); return; }
      }
      flash("No loaded map there: shift-click a cell of the patch or country map to pick its class.");
    })();
    return true;
  };

  const commitRing = useCallback(async (ring: LonLat[], what: "polygon" | "box"): Promise<boolean> => {
    // classifier / clusters / change mode label only what the overlay shows (or the picked clusters), so the shape is merely
    // scanned and may be much larger
    // only while the overlay is on: a mask from a layer that is not on screen would label what nobody can see
    const modeMasked = showEmbedding && (mode === "classifier" || mode === "clusters" || mode === "change");
    const masked = modeMasked || classOn.length > 0;
    const cap = masked ? MAX_SCAN_CELLS : MAX_POLY_CELLS;
    const pc = polygonCells(ring, cap);
    if (pc.tooBig) { flash(`That ${what} is ${pc.count.toLocaleString("en")} 10 m cells; the limit is ${cap.toLocaleString("en")} (${cap / 10_000} km²)${masked ? " to scan" : ""}. ${what === "box" ? "Make it smaller." : "Draw a smaller one."}`); return false; }
    if (pc.count === 0) { flash(`No 10 m cell centre falls inside that ${what}: ${what === "box" ? "make it larger" : "draw it larger"}.`); return false; }
    // In classifier mode the label goes on what the classifier shows inside the shape, never the whole shape.
    let mask: PolyMask | null = null;
    if (modeMasked) {
      const m = modelMask(pc);
      if (typeof m === "string") { flash(m); return false; }
      mask = m;
    }
    const modeCount = mask ? runCount(mask.runs) : 0;
    // the class mask narrows whatever is left (the mode's mask, else the whole shape)
    let classNote = "";
    if (classOn.length) {
      setMasking(true);
      const before = mask ? runCount(mask.runs) : pc.count;
      const m = await classMask(pc, mask ? mask.runs : pc.runs).finally(() => setMasking(false));
      if (typeof m === "string") { flash(m); return false; }
      mask = m;
      classNote = `Class mask: ${runCount(m.runs).toLocaleString("en")} of ${before.toLocaleString("en")} cells are mapped as ${classOn.join(" or ")} and carry the label.`;
    }
    setDraw(null);
    setDrawCursor(null);
    setBox(null);
    showPoly({ id: null, ring, pc, mask });
    const modeNote = !modeMasked ? "" : mode === "change"
      ? `Change mask: ${modeCount.toLocaleString("en")} of ${pc.count.toLocaleString("en")} cells shown at 1 − cos ≥ ${changeThreshold.toFixed(2)} carry the label.`
      : mode === "clusters"
      ? `Cluster mask: ${modeCount.toLocaleString("en")} of ${pc.count.toLocaleString("en")} cells in cluster${segSel.length > 1 ? "s" : ""} ${segSel.join(", ")} carry the label.`
      : `Classifier mask: ${modeCount.toLocaleString("en")} of ${pc.count.toLocaleString("en")} cells shown at p ≥ ${probabilityThreshold.toFixed(2)} carry the label.`;
    const note = [modeNote, classNote].filter(Boolean).join(" ");
    if (pc.crossesSeam) flash(`The ${what} crosses a UTM zone seam: its cells are clipped to zone ${pc.epsg % 100} (EPSG:${pc.epsg}). ${note}`);
    else if (note) flash(note);
    return true;
  }, [flash, showPoly, mode, modelMask, probabilityThreshold, segSel, changeThreshold, classOn, classMask, showEmbedding]);
  /** The painted cells become the selection: a polygon whose ring is their bounding rectangle and whose cell mask is the
   *  cells themselves (the record a masked box saves). Picked map classes ("Label only these classes") narrow them as
   *  they narrow a box; the cluster / classifier / change masks do not (the brush is already that choice). The tool
   *  stays on, empty, for the next patch of paint. */
  const commitPaint = useCallback(async (): Promise<boolean> => {
    const p = paintRef.current;
    if (!p || !p.count) { flash("Nothing is painted yet: hold the left button and drag over the map."); return false; }
    const runs = paintRuns(p);
    if (runs.length > MAX_MASK_RUNS) { flash(`The paint is ${runs.length.toLocaleString("en")} separate pieces: too speckled to store as one label (limit ${MAX_MASK_RUNS.toLocaleString("en")}). Use a larger brush.`); return false; }
    const ring = paintRing(p.epsg, runs);
    const pc = polygonCells(ring, MAX_SCAN_CELLS);
    if (pc.tooBig) { flash(`The painted cells are spread over ${pc.count.toLocaleString("en")} cells' worth of ground; the most one label may span is ${MAX_SCAN_CELLS.toLocaleString("en")}. Label them in parts.`); return false; }
    if (pc.epsg !== p.epsg) { flash(`The paint crosses a UTM zone seam (painted on EPSG:${p.epsg}). Label each side on its own.`); return false; }
    let keep = runs, classNote = "";
    if (classOn.length) {
      setMasking(true);
      const m = await classMask(pc, runs).finally(() => setMasking(false));
      if (typeof m === "string") { flash(m); return false; }          // the paint stays, to be changed or unpicked
      keep = m.runs;
      classNote = ` (${runCount(keep).toLocaleString("en")} of the ${p.count.toLocaleString("en")} painted are mapped as ${classOn.join(" or ")})`;
    }
    clearPaint();
    showPoly({ id: null, ring, pc, mask: { runs: keep } });
    flash(`${runCount(keep).toLocaleString("en")} cells are the selection${classNote}: pick the two classes and the confidence, Enter saves.`);
    return true;
  }, [flash, showPoly, classOn, classMask]);
  const finishDraw = useCallback(() => {
    if (live.current.paintOn) { void commitPaint(); return; }
    const bx = live.current.box;
    if (bx) { void commitRing(boxRing(bx), "box"); return; }
    const verts = live.current.draw;
    if (!verts) return;
    if (verts.length < 3) { flash("A polygon needs at least 3 vertices."); return; }
    void commitRing([...verts, verts[0]!], "polygon");
  }, [flash, commitRing, commitPaint]);
  const modeMasks = showEmbedding && (mode === "classifier" || mode === "clusters" || mode === "change");
  const boxCap = modeMasks || classOn.length > 0 ? MAX_SCAN_CELLS : MAX_POLY_CELLS;
  const boxCells = useMemo(() => (box ? polygonCells(boxRing(box), boxCap) : null), [box, boxCap]);

  /** Delete the selected saved label, after a confirm. Cell or polygon. */
  const deleteSelected = useCallback(() => {
    const { poly: ps, selected: sel, labels: all, expert: who } = live.current;
    const id = ps ? ps.id : sel ? cellId(sel) : null;
    if (!id || !all[id]) { flash("There is no saved label here to delete."); return; }
    if (!window.confirm(`Delete the saved label ${id} (${all[id]!.transition || "cannot interpret"})?`)) return;
    const next = { ...all };
    delete next[id];
    const failure = persistLabels(who, next);
    live.current.labels = next;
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
  const exportPoints = useCallback(() => {
    const recs = orderedIds(live.current.labels).map((id) => live.current.labels[id]!).filter((r) => !isPolygonRecord(r));
    if (recs.length === 0) { flash("No point labels to export."); return; }
    downloadText(`${CAMPAIGN}_${BATCH_ID}_points.geojson`, JSON.stringify(pointsGeoJSON(recs), null, 1), "application/geo+json;charset=utf-8");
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
    // On the published site there is no /maps/ server: that is not an error, it is the cue to pick a folder.
    fetchIndex().then(setPatchIndex).catch(() => setPatchNoServer(true));
  }, []);
  // Folders picked or dropped (several at once, or data/inference itself): run folders (nature4_…) add their patch maps to
  // the picker, engine folders (engine_…) open as country maps in the layer controls (layers/local-mosaic.ts). Every pick
  // ADDS to what is open; a folder picked again replaces its own entries.
  const pickMapFolder = useCallback(async (files: File[]) => {
    const notes: string[] = [];
    try {
      if (looksLikeMosaic(files)) {
        // opened before the layer controls are up (early, or a slow map load): wait for them instead of failing
        const api = await needImagery(60_000);
        const opened = await openLocalMosaics(files);
        api.setLocalMosaic(allMosaicLayers(), opened);
        const names = [...new Set(opened.map((l) => l.name))];
        const bs = opened.map((l) => l.bounds);
        const w = Math.min(...bs.map((b) => b[0])), s2 = Math.min(...bs.map((b) => b[1])), e = Math.max(...bs.map((b) => b[2])), n = Math.max(...bs.map((b) => b[3]));
        mapRef.current?.fitBounds([[w, s2], [e, n]], { padding: { top: 40, bottom: 40, left: 400, right: 440 }, duration: 0 });
        notes.push(`country map${names.length > 1 ? "s" : ""} ${names.join(", ")} (under Basemap & overlays)`);
      }
      // the list is up as soon as the folder is listed; the sidecars' bboxes (the strip's label counts) may follow, written
      // into the same entries, and a new array makes the strip count again
      const found = await indexFromFiles(files, () => setPatchIndex((prev) => (prev ? [...prev] : prev)));
      if (found.length) {
        // a second pick adds runs; the same run picked again replaces its entries
        setPatchIndex((prev) => {
          const runs = new Set(found.map((m) => m.run));
          return [...(prev ?? []).filter((m) => !runs.has(m.run)), ...found];
        });
        const runList = [...new Set(found.map((m) => m.run))].sort(), runs = runList.length;
        const set: PatchSet = { key: runList.join("|"), runs: runList,
          label: runs === 1 ? found[0]!.block.replace(/·[^·]*$/, "") : `${runs} run folders (${new Set(found.map((m) => m.patch)).size} patches)` };
        setPatchSets((prev) => [...prev.filter((x) => x.key !== set.key), set]);
        setPatchSetKey(set.key);
        notes.push(`${new Set(found.map((m) => m.patch)).size} patch maps from ${runs} run folder${runs > 1 ? "s" : ""}`);
        // the strip now shows this set: open its first patch unless the one shown is in it (nor when the pick also held a
        // country map, which is what the user is then looking at)
        if (!looksLikeMosaic(files)) showSetPatch(found);
      }
      if (!notes.length) { setPatchIndexErr("no maps there: pick run folders (nature4_…, patch maps) or engine folders (engine_…, country maps)"); return; }
      setPatchIndexErr(null);
      flash(`Opened ${notes.join(" and ")}.`);
    } catch (e) { setPatchIndexErr((e as Error).message); }
  }, [flash, needImagery]);
  const patchToken = useRef(0);
  const shownPatchName = useRef<string | null>(null);
  const shownEntry = useRef<IndexEntry | null>(null);
  /** A set has just been shown: keep the patch on screen when the set has it -- drawn from THIS set's run (two sets of
   *  the same patches are two models: the view stays, the map changes) -- else open the set's first patch. */
  const showSetPatch = (entries: IndexEntry[]) => {
    const name = shownPatchName.current, now = shownEntry.current;
    const same = name ? entries.filter((m) => m.patch === name) : [];
    if (same.length) {
      if (now && same.includes(now)) return;
      void pickPatchRef.current?.(same.find((m) => m.block === now?.block) ?? same[0]!);
      return;
    }
    const first = [...entries].sort((a, b) => a.patch.localeCompare(b.patch) || a.block.localeCompare(b.block))[0];
    if (first) void pickPatchRef.current?.(first);
  };
  const pickPatchRef = useRef<((e: IndexEntry | null) => Promise<void>) | null>(null);
  const pickPatch = useCallback(async (entry: IndexEntry | null) => {
    dropTools();
    const token = ++patchToken.current;
    setPatchEntry(entry);
    shownEntry.current = entry;
    if (!entry) { setPatch(null); setPatchStatus(""); shownPatchName.current = null; return; }
    setPatchStatus(`Loading ${entry.patch} (${entry.block})…`);
    try {
      const p = await loadPatch(entry);
      if (token !== patchToken.current) return;
      setPatch(p);
      setPatchStatus(`${entry.patch} · ${entry.block} · EPSG:${p.grid.epsg} · ${p.grid.w} × ${p.grid.h} cells · run ${entry.run.slice(8, 23)}`);
      const [w, s, e, n] = p.bounds;
      // switching seed block on the same patch keeps the view, so two runs can be compared in place
      const samePatch = shownPatchName.current === entry.patch;
      shownPatchName.current = entry.patch;
      if (samePatch) return;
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
  pickPatchRef.current = pickPatch;
  // ── step 3: the patch strip (ui/patch-strip.tsx) ──
  // one dot per patch (the seed block stays the picker's choice); `done` = a saved label inside its bbox
  const currentSet = patchSets.find((x) => x.key === patchSetKey) ?? null;
  /** the entries of the current set (all of them when there are no sets) */
  const setIndex = useMemo(() => (currentSet ? (patchIndex ?? []).filter((m) => currentSet.runs.includes(m.run)) : patchIndex),
    [patchIndex, currentSet]);
  const setPatchNames = useMemo(() => (currentSet ? [...new Set((setIndex ?? []).map((m) => m.patch))] : null), [currentSet, setIndex]);
  /** Show another opened set: its patches in the strip, and its first patch unless the one shown is in it. */
  const chooseSet = useCallback((key: string) => {
    const set = patchSets.find((x) => x.key === key);
    if (!set) return;
    setPatchSetKey(key);
    showSetPatch((patchIndex ?? []).filter((m) => set.runs.includes(m.run)));
  }, [patchSets, patchIndex]);
  const stripPatches = useMemo<(StripPatch & { entry: IndexEntry })[]>(() => {
    const seen = new Map<string, IndexEntry>();
    for (const m of setIndex ?? []) if (!seen.has(m.patch)) seen.set(m.patch, m);
    const recs = Object.values(labels);
    return [...seen.values()].map((m) => {
      const b = m.bounds;
      const n = b ? recs.filter((r) => r.lon >= b[0] && r.lon <= b[2] && r.lat >= b[1] && r.lat <= b[3]).length : 0;
      return { name: m.patch, labels: n, checked: !!checked[m.patch], entry: m };
    });
  }, [setIndex, labels, checked]);
  const stripCurrent = stripPatches.findIndex((p) => p.name === patchEntry?.patch);
  /** Load patch `i` of the strip exactly as the picker does, keeping the picker's seed block where the patch has it. */
  const goPatch = useCallback((i: number) => {
    const target = stripPatches[i];
    if (!target) return;
    // the patch that is already loaded: nothing to do (no refetch, no fitBounds, no lost probabilities), also at the clamped ends
    if (target.name === patchEntry?.patch) { (document.activeElement as HTMLElement | null)?.blur?.(); return; }
    const block = patchEntry?.block;
    const entry = (setIndex ?? []).find((m) => m.patch === target.name && m.block === block) ?? target.entry;
    void pickPatch(entry);
    (document.activeElement as HTMLElement | null)?.blur?.();
  }, [stripPatches, patchEntry, setIndex, pickPatch]);
  /** ← / →: the previous / next patch (clamped, like the app's step along its batch). */
  const patchStep = useCallback((delta: number) => {
    if (stripPatches.length === 0) return;
    const at = stripCurrent < 0 ? (delta > 0 ? 0 : stripPatches.length - 1) : Math.min(stripPatches.length - 1, Math.max(0, stripCurrent + delta));
    goPatch(at);
  }, [stripPatches, stripCurrent, goPatch]);
  const patchStepRef = useRef(patchStep);
  patchStepRef.current = patchStep;
  /** Y / the button: mark the loaded patch as checked (or clear the mark). A patch with no labels is a valid answer:
   *  "looked at, the model is right here", which no label can say. */
  const toggleChecked = useCallback(() => {
    if (!patchEntry) { flash("Load a patch first (the strip below, or the picker)."); return; }
    const name = patchEntry.patch;
    const who = live.current.expert;
    const next = { ...checked };
    if (next[name]) delete next[name];
    else next[name] = {
      patch: name, block: patchEntry.block, run: patchEntry.run, expert_id: slugExpert(who), labeller: who.trim(),
      checked_at: new Date().toISOString(), labels_at_check: stripPatches[stripCurrent]?.labels ?? 0,
    };
    checkedRef.current = next;
    setChecked(next);
    const failure = persistChecked(who, next);
    flash(failure ? `Not stored: ${failure}.` : next[name] ? `${name} marked checked.` : `${name}: checked mark cleared.`);
  }, [patchEntry, checked, stripPatches, stripCurrent, flash]);
  const toggleCheckedRef = useRef(toggleChecked);
  toggleCheckedRef.current = toggleChecked;
  const exportChecked = useCallback(() => {
    const rows = Object.values(checked);
    if (rows.length === 0) { flash("No checked patches to export."); return; }
    downloadText(`${CAMPAIGN}_${BATCH_ID}_checked_patches.csv`, checkedCsv(rows));
  }, [checked, flash]);

  // step 3: the posterior is fetched only when something needs it (the probability layer, or the low-confidence filter).
  // One fetch per patch at a time, and its outcome is reported against ITS patch only (a late answer for a patch that is no
  // longer shown changes nothing); a patch without a probability map offers neither control.
  // the patch itself has no probability map: it is drawn as the class map (the Display options may still be on for a
  // country map that has probabilities)
  const patchNoProbs = !!patch && !patch.entry.probs;
  const needProbs = !patchNoProbs && (patchLayer !== "class" || lowConf !== null);
  /** no loaded map has probabilities: the Display panel turns the probability options off */
  const noProbs = (!patch || patchNoProbs) && !mosaicOn.some((L) => L.hasProbs);
  const [probsStatus, setProbsStatus] = useState<{ entry: IndexEntry; text: string } | null>(null);
  const probsInFlight = useRef<IndexEntry | null>(null);
  const patchRef = useRef<PatchMap | null>(null);
  patchRef.current = patch;
  useEffect(() => {
    if (noProbs) { setPatchLayer("class"); setLowConf(null); }
  }, [noProbs]);
  /** a country-map tile that failed to draw (local-mosaic.ts reports it; MapLibre alone would keep the old picture) */
  const [mosaicError, setMosaicError] = useState<string | null>(null);
  useEffect(() => { onMosaicError(setMosaicError); return () => onMosaicError(null); }, []);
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

  // Patches ahead of time (patchmap/filecache.ts): once the shown patch is drawn, the others' class maps are read in the
  // background, nearest in the strip first, and with a probability view on, the posterior of the two either side as well.
  // Stepping along the strip then waits on nothing; a later pick replaces the queue rather than waiting behind it.
  const stripKey = stripPatches.map((s) => s.name).join("\n");
  useEffect(() => {
    if (!patch) { stopPrefetch(); return; }
    const names = stripKey.split("\n"), at = names.indexOf(patch.entry.patch), block = patch.entry.block;
    if (at < 0 || names.length < 2) { stopPrefetch(); return; }          // the shown patch is not in this set: its queue is stale
    const entryOf = (name: string) => (setIndex ?? []).find((m) => m.patch === name && m.block === block)
      ?? (setIndex ?? []).find((m) => m.patch === name);
    const order: string[] = [];
    for (let d = 1; d < names.length; d++) { if (at + d < names.length) order.push(names[at + d]!); if (at - d >= 0) order.push(names[at - d]!); }
    prefetch(order.map((name, k) => () => { const e = entryOf(name); return e ? prefetchPatch(e, needProbs && k < 4) : Promise.resolve(); }));
  }, [patch?.entry, stripKey, setIndex, needProbs]);

  // The picture is rebuilt when the patch or its filters change; opacity is a layer prop, not a rebuild. The previous
  // bitmaps are closed only once the new ones are in place and a frame has been drawn from them (never on a timer).
  // the served block's map of the same patch, when a comparison block is shown and "differs" is on
  // like for like: a sharpened block is compared with "s0 sharp", and "s0 sharp" itself with "s0" (what sharpening changed)
  const refBlock = patchEntry ? refBlockFor(patchEntry.block) : null;
  const refEntry = useMemo(() => (patchEntry && refBlock
    ? (patchIndex ?? []).find((m) => m.patch === patchEntry.patch && m.block === refBlock) ?? null : null), [patchEntry, patchIndex, refBlock]);
  useEffect(() => {
    if (!diffOn || !refEntry) { setRefPatch(null); return; }
    let cancelled = false;
    loadPatch(refEntry).then((r) => { if (!cancelled) setRefPatch(r); })
      .catch((e: Error) => { if (!cancelled) { setRefPatch(null); setPatchStatus(`Could not load the ${refEntry.block} map: ${e.message}`); } });
    return () => { cancelled = true; };
  }, [diffOn, refEntry]);
  // only on an identical grid (every run here is written on the same snapped lattice; anything else is refused, not resampled)
  const differsFrom = useMemo(() => {
    if (!diffOn || !patch || !refPatch || refPatch.entry !== refEntry) return null;
    const a = patch.grid, b = refPatch.grid;
    return a.epsg === b.epsg && a.xmin === b.xmin && a.ymax === b.ymax && a.w === b.w && a.h === b.h ? refPatch.codes : null;
  }, [diffOn, patch, refPatch, refEntry]);
  const diffNote = useMemo(() => {
    if (!diffOn || !refEntry) return "";
    if (!refPatch || refPatch.entry !== refEntry) return `loading ${refEntry.block}…`;
    if (!differsFrom || !patch) return `the ${refEntry.block} map is on a different grid: not compared`;
    let n = 0;
    for (let i = 0; i < patch.codes.length; i++) { const v = patch.codes[i]!; if (v !== NODATA && differsFrom[i] !== NODATA && v !== differsFrom[i]) n++; }
    return `${n.toLocaleString()} cells (${(n / 1e4).toFixed(2)} km²) differ from ${refEntry.block}`;
  }, [diffOn, refEntry, refPatch, differsFrom, patch]);
  // the same Display options draw the country maps (debounced: the threshold slider fires on every step, and each
  // change re-requests the country map's tiles)
  useEffect(() => {
    const t = setTimeout(() => imagery.current?.setMosaicDisplay({ layer: patchLayer, blend: patchBlend, filter: patchFilter, maxBelow: lowConf, hi: highlightLabel ? classOn : [] }), 200);
    return () => clearTimeout(t);
  }, [patchLayer, patchBlend, patchFilter, lowConf, highlightLabel, classOn]);
  const shownQuads = useRef<QuadImage[]>([]);
  useEffect(() => {
    const retire = (old: QuadImage[]) => { if (old.length) requestAnimationFrame(() => requestAnimationFrame(() => closeQuadImages(old))); };
    if (!patch) { const old = shownQuads.current; shownQuads.current = []; setQuads([]); retire(old); return; }
    let cancelled = false;
    void buildQuadImages(patch, { filter: patchFilter, layer: patchNoProbs ? "class" : patchLayer, maxBelow: patchNoProbs ? null : lowConf, blend: patchBlend, differsFrom, hi: highlightLabel ? classOn : [] }).then((q) => {
      if (cancelled) { closeQuadImages(q); return; }
      const old = shownQuads.current;
      shownQuads.current = q;
      setQuads(q);
      retire(old);
    });
    return () => { cancelled = true; };
  }, [patch, patchFilter, patchLayer, lowConf, patchBlend, differsFrom, highlightLabel, classOn]);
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
      for (const [cx, cy] of cellsOfRuns(selRuns(poly))) {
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
    drawing: () => !!live.current.draw || !!live.current.box || live.current.paintOn,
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
  const vis = !layersHidden;
  // The saved labels are on whatever else is shown: Space (hide the layers) leaves them, only the eye / L hides them.
  // They are also the top of the deck stack bar the selection and the tool in hand (the raster stack is all below
  // DECK_FLOOR), and drawn with a dark casing, since they share the model maps' transition colours.
  const labVis = !labelsHidden;
  // Every deck layer here is flat on the ground at z = 0: the Change overlay's tiles, the 9-class patch map, the labels.
  // With deck's default depth test, two of them overlapping at the same depth are decided per triangle by rounding,
  // which drew tile-shaped blocks of one layer through the other. No depth test: the layer order decides, as in 2D.
  const makeLayers = (withZarr: boolean) => makeLayersRaw(withZarr).map((l) => l.clone({ parameters: FLAT_2D } as never));
  const makeLayersRaw = (withZarr: boolean) => [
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
            visible: showEmbedding && vis,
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
          image, bounds: quad.bounds as never, opacity: patchOpacity, visible: patchOn && vis, pickable: false,
          textureParameters: { minFilter: "nearest", magFilter: "nearest", mipmapFilter: "none",
            addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" } as never,
        })),
        // what a polygon or box will label, on the label grid (the patch map's cells): analysis/label-preview.ts
        ...(withZarr ? previewQuads : []).map(({ quad, image }) => new BitmapLayer({
          id: `label-preview-${quad.i}-${quad.j}`,
          image, bounds: quad.bounds as never, opacity: 0.85, visible: vis && showEmbedding, pickable: false,
          textureParameters: { minFilter: "nearest", magFilter: "nearest", mipmapFilter: "none",
            addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" } as never,
        })),
        new ScatterplotLayer<LabeledPoint>({
          id: "markers",
          visible: vis,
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
        // Saved point samples as dots while their 10 m square is too small to see (zoomed out), so a run of
        // point samples can be found again; the square itself takes over once it is a few pixels wide.
        new ScatterplotLayer<{ id: string; ring: [number, number][]; rgb: [number, number, number]; at: [number, number] }>({
          id: "saved-points",
          visible: labVis && zoomBand < 2,
          data: savedCells,
          getPosition: (c) => c.at,
          getFillColor: (c) => [...c.rgb, 230],
          getLineColor: [0, 0, 0, 200],
          stroked: true,
          lineWidthMinPixels: 1,
          radiusUnits: "pixels",
          getRadius: 4,
          pickable: false,
        }),
        // the dark casing under the saved cells' and polygons' coloured outlines: a label on a model map of the same
        // colours (or on the class mask's yellow) would otherwise vanish into it
        new PolygonLayer<{ ring: [number, number][] }>({
          id: "saved-casing",
          visible: labVis,
          data: savedCasing,
          getPolygon: (c) => c.ring,
          getLineColor: [0, 0, 0, 210],
          getLineWidth: 4,
          lineWidthUnits: "pixels",
          stroked: true,
          filled: false,
          pickable: false,
        }),
        // Saved cells, coloured by transition: the exact UTM 10 m square, as a lon/lat polygon.
        new PolygonLayer<{ id: string; ring: [number, number][]; rgb: [number, number, number] }>({
          id: "saved-cells",
          visible: labVis,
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
        new PolygonLayer<{ id: string; ring: LonLat[]; masked: boolean; rgb: [number, number, number] }>({
          id: "saved-polys",
          visible: labVis,
          data: savedPolys,
          getPolygon: (c) => c.ring,
          getFillColor: (c) => [...c.rgb, c.masked ? 0 : 90],
          getLineColor: (c) => [...c.rgb, 255],
          getLineWidth: 2,
          lineWidthUnits: "pixels",
          stroked: true,
          filled: true,
          pickable: false,
          updateTriggers: { getFillColor: savedPolys },
        }),
        ...maskLayers("saved-mask", maskTiles, 140 / 255, labVis),
        // the selection's mask (painted cells just made the selection, not yet saved): the eye hides it too
        ...maskLayers("selected-mask", selMaskTiles, 110 / 255, vis && labVis),
        new PolygonLayer<PolySel>({
          id: "selected-poly",
          visible: vis,
          data: polyData,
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
          visible: vis || !!draw,
          data: draw && draw.length ? [{ path: drawCursor ? [...draw, drawCursor] : draw }] : [],
          getPath: (d) => d.path,
          getColor: [255, 235, 0, 255],
          getWidth: 2,
          widthUnits: "pixels",
        }),
        new ScatterplotLayer<{ p: LonLat; first: boolean }>({
          id: "draw-verts",
          visible: vis || !!draw,
          data: draw ? draw.map((p, i) => ({ p, first: i === 0 })) : [],
          getPosition: (d) => d.p,
          getFillColor: (d) => (d.first ? [255, 235, 0] : [255, 255, 255]),
          getLineColor: [0, 0, 0],
          stroked: true,
          lineWidthMinPixels: 1.5,
          radiusUnits: "pixels",
          getRadius: (d) => (d.first ? 7 : 5),
        }),
        // the paint tool: the cells painted so far (images, label/mask-raster.ts; the eye hides them with the labels),
        // and the brush where the pointer is (never hidden: it is the tool, not a label)
        ...maskLayers("paint", paintOn ? paintRaster.current?.tiles() ?? [] : [], 150 / 255, paintOn && labVis),
        new ScatterplotLayer<{ at: LonLat; erase: boolean }>({
          id: "paint-brush",
          visible: paintOn,
          data: paintOn && brushAt.current ? [brushAt.current] : [],
          getPosition: (d) => d.at,
          getRadius: Math.max(brush, 1) * 5,
          radiusUnits: "meters",
          radiusMinPixels: 3,
          stroked: true,
          filled: true,
          getFillColor: (d) => (d.erase ? [239, 68, 68, 50] : [255, 235, 0, 40]),
          getLineColor: (d) => (d.erase ? [239, 68, 68, 255] : [255, 255, 255, 255]),
          lineWidthUnits: "pixels",
          getLineWidth: 1.5,
          pickable: false,
          updateTriggers: { getFillColor: brushAt.current?.erase, getLineColor: brushAt.current?.erase },
        }),
        // The selected cell: outline only, so the pixel underneath stays visible.
        new PolygonLayer<S2Cell>({
          id: "selected-cell",
          visible: vis,
          data: selData,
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
          visible: vis,
          data: selRingData,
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
  // one widget for the life of the map: a new array every render made deck.gl remount it on every Space press. It has no UI:
  // it reports which deck layers are still loading to the loading pill (ui/loading-pill.tsx)
  const [deckLoading, setDeckLoading] = useState<string[]>([]);
  const loadingWidgets = useMemo(() => [new LoadWatch(
    (ids) => setDeckLoading([...new Set(ids.map(deckLayerName).filter((n): n is string => !!n))]),
  )], []);
  const getMainMap = useCallback(() => mapRef.current?.getMap(), []);
  /** the app's own work in progress, for the loading pill */
  const busyNow = [
    ...(status?.busy ? [mode === "clusters" ? "clusters" : mode === "classifier" ? "classifier" : mode === "change" ? "change" : mode === "similarity" ? "similarity" : "embeddings"] : []),
    ...(patchStatus.startsWith("Loading") ? ["patch map"] : []),
    ...(probsStatus && probsStatus.entry === patch?.entry && /loading/i.test(probsStatus.text) ? ["probabilities"] : []),
    ...(masking ? ["class mask"] : []),
    ...(waitingImagery ? ["the map (the country map opens when it is ready)"] : []),
  ];
  // The Earth Engine overlay covers the whole loaded patch (with a 10% margin) while the view is on it
  // (layers/imagery.ts eeTarget); without this it was clipped to 7 km round the last click, wherever that was.
  const patchGrid = patch?.grid;
  useEffect(() => {
    const api = imagery.current;
    if (!api) return;
    if (!patchGrid) { api.setEeArea(null); return; }
    const [w, s, e, n] = gridBounds(patchGrid), lat = (s + n) / 2;
    const km = Math.max((e - w) * 111.32 * Math.cos(lat * Math.PI / 180), (n - s) * 110.574) * 1.1;
    api.setEeArea({ lon: (w + e) / 2, lat, km });
  }, [patchGrid, layersReady]);
  // Space: the map-style and DOM layers (Wayback, Earth Engine, labels) follow `layersHidden` through the imagery
  // module, which restores exactly what it hid; the deck layers get `visible` props in makeLayers.
  useEffect(() => { imagery.current?.setHidden(layersHidden); }, [layersHidden, layersReady]);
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
          setZoomBand(zoomBandOf(e.viewState.zoom));
        }}
        onMoveEnd={() => setViewTick((n) => n + 1)}
        onClick={handleClick}
        // Test/debug handle: the Playwright test unprojects pixels through it.
        onLoad={(e) => {
          (window as unknown as { __labellerMap?: unknown }).__labellerMap = e.target;
          // step 2: the imagery stack and the layer-controls card go onto this map
          void mountImagery(e.target as never, imageryHost).then((api) => {
            imagery.current = api;
            imageryWait.current?.ok(api);
            api.onMosaicChange(setMosaicOn);
            api.onMosaicMeta(setMosaicMeta);
            (window as unknown as { __labellerImagery?: unknown }).__labellerImagery = api;
            setLayersReady(true);
          }).catch((err) => { console.error("layer controls failed to mount", err); imageryWait.current?.bad(err instanceof Error ? err : new Error(String(err))); });
        }}
        onDblClick={() => { if (live.current.draw) finishDraw(); }}
        onMouseMove={(e) => { if (live.current.draw) setDrawCursor([e.lngLat.lng, e.lngLat.lat]); }}
        doubleClickZoom={!draw}
        // Shift-click labels a negative example rather than starting a box zoom
        boxZoom={false}
        // the box tool's rectangle is axis-aligned on screen only on a north-up map
        dragRotate={!box}
        cursor={
          draw || pointTool || paintOn || mode === "similarity" || mode === "classifier" ? "crosshair" : "grab"
        }
      >
        <DeckGlOverlay
          onOverlay={(o) => { deckOverlay.current = o; }}
          layers={layers}
          widgets={loadingWidgets}
          interleaved
          onDeviceInitialized={setDevice}
        />
      </MaplibreMap>
      {belowMinZoom && showEmbedding && !layersHidden && <ZoomNotice />}
      <LoadingPill getMap={getMainMap} deckLoading={deckLoading} busy={busyNow} />
      <DrawToolbar tool={draw ? "polygon" : box ? "box" : pointTool ? "point" : paintOn ? "paint" : "hand"} onTool={setTool}
        labelsHidden={labelsHidden} onToggleLabels={() => setLabelsHidden((h) => !h)} />
      {box && boxCells && mapRef.current && (
        <BoxTool map={mapRef.current} box={box} onBox={setBox} count={boxCells.count} areaHa={boxCells.areaM2 / 1e4}
          tooBig={boxCells.tooBig} limit={boxCap} masked={modeMasks || classOn.length > 0} crossesSeam={boxCells.crossesSeam} onCommit={finishDraw} onCancel={cancelDraw} />
      )}
      {paintOn && mapRef.current && (
        <PaintBar map={mapRef.current} count={paintRef.current?.count ?? 0} brush={brush}
          full={(paintRef.current?.count ?? 0) >= MAX_POLY_CELLS} classes={classOn} canUndo={paintUndo.current.length > 0}
          onBrush={stepBrush} onCommit={finishDraw} onClear={clearPaintStep}
          onUndo={undoPaint} onDone={() => setTool("hand")} />
      )}
      {layersHidden && (
        <div id="hidden-pill" role="status" data-testid="hidden-pill" title="Click, or press Space, to bring the layers back"
          onClick={() => { spaceDownAt.current = null; hiddenRef.current = false; setLayersHidden(false); }}>layers hidden — <kbd>Space</kbd></div>
      )}
      {labelsHidden && (
        <div id="labels-hidden-pill" role="status" style={layersHidden ? { bottom: 48 } : undefined} data-testid="labels-hidden-pill" title="Click, or press L, to show the saved labels again"
          onClick={() => setLabelsHidden(false)}>labels hidden — <kbd>L</kbd></div>
      )}
      {mode === "classifier" && !classifier && (
        <ClassifierNotice
          positives={points.filter((point) => point.label === 1).length}
          negatives={points.filter((point) => point.label === 0).length}
        />
      )}
      {help && <HelpOverlay onClose={() => setHelp(false)} />}
      <LabelPanel
          poly={poly ? { id: poly.id, count: runCount(selRuns(poly)), areaM2: poly.mask ? runCount(poly.mask.runs) * 100 : poly.pc.areaM2, centroid: poly.pc.centroid, epsg: poly.pc.epsg, crossesSeam: poly.pc.crossesSeam } : null}
          drawing={draw ? draw.length : null}
          boxing={!!box}
          painting={paintOn}
          lockedBy={lockedBy}
          onBox={toggleBox}
          links={links}
          modelRead={modelRead}
          canDelete={!!selectedKey && !!labels[selectedKey]}
          onDraw={togglePolygon}
          onDelete={deleteSelected}
          onExportGeo={exportGeo}
          onExportPoints={exportPoints}
          onExportCells={exportCells}
          sheetStatus={sheetText(sheet)}
          cell={selected}
          cellId={selectedId}
          centre={selected ? cellCentre(selected) : null}
          draft={draft}
          isSaved={!!selectedKey && !!labels[selectedKey]}
          savedCount={Object.keys(labels).length}
          toast={toast}
          expert={expert}
          yearShown={showEmbedding && mode !== "change" ? YEAR_ORIGIN + yearIdx : null}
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
        showEmbedding={showEmbedding}
        onShowEmbeddingChange={(on) => {
          setShowEmbedding(on);
          // the same switch as Map controls' checkbox (imagery.ts listens there and reports back through host)
          const cb = document.getElementById("ov-embed") as HTMLInputElement | null;
          if (cb) cb.checked = on;
        }}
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
            classOptions={classOptions} classPick={classOn} onClassPick={setClassPick} classBusy={masking}
            index={setIndex} patchNames={setPatchNames} sets={patchSets} set={patchSetKey} onSet={chooseSet} indexError={patchIndexErr} noServer={patchNoServer} onPickFolder={(f) => void pickMapFolder(f)} entry={patchEntry} patch={patch} status={patchStatus + (probsStatus && probsStatus.entry === patch?.entry ? " · " + probsStatus.text : "")}
            noProbs={noProbs} mosaicCount={mosaicOn.length}
            mosaic={mosaicMeta} onMosaicView={(v) => imagery.current?.setMosaicView(v)}
            probClasses={[...(patch && !patchNoProbs ? [9] : []), ...mosaicOn.filter((L) => L.hasProbs).map((L) => L.legend.length)]}
            mosaicError={mosaicOn.length ? mosaicError : null}
            layer={patchLayer} onLayer={setPatchLayer} blend={patchBlend} onBlend={setPatchBlend} lowConf={lowConf} onLowConf={setLowConf}
            opacity={patchOpacity} changeOnly={patchFilter === "change"} stableOnly={patchFilter === "stable"} visible={patchOn}
            diffAvailable={!!refEntry} diffOn={diffOn} onDiff={setDiffOn} diffNote={diffNote} servedBlock={refEntry?.block ?? SERVED_BLOCK}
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
        highlightLabel={highlightLabel}
        onHighlightLabelChange={setHighlightLabel}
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
        segSel={segSel}
        onToggleSegment={toggleSegment}
        onSeedClassifier={seedClassifier}
        onNextLabelChange={setNextLabel}
        onClearPoints={() => setPoints([])}
        onProbabilityThresholdChange={setProbabilityThreshold}
        onLogisticOptionsChange={setLogisticOptions}
        theme={theme}
        onThemeChange={changeTheme}
      />
    </div>
      {stripPatches.length > 0 && <PatchStrip patches={stripPatches} current={stripCurrent} onGo={goPatch} />}
      {stripPatches.length > 0 && <div id="counts" data-testid="counts">
        {`${stripPatches.length} patch${stripPatches.length === 1 ? "" : "es"} · ${stripPatches.filter((p) => p.labels > 0).length} with labels · `
          + `${stripPatches.filter((p) => p.checked).length} checked`}
        <button className="mini" data-testid="mark-checked" disabled={stripCurrent < 0}
          onClick={(e) => { toggleChecked(); e.currentTarget.blur(); }}
          title="Mark the loaded patch as looked over, whether or not it needed a label (Y). Press again to clear.">
          {stripPatches[stripCurrent]?.checked ? "Checked ✓ (clear)" : "Mark patch checked"} <kbd>Y</kbd></button>
        <button className="mini" data-testid="export-checked" disabled={Object.keys(checked).length === 0} onClick={exportChecked}
          title="One row per checked patch: patch, seed block, run, who, when, and how many labels it had then">Checked CSV</button>
      </div>}
    </div>
  );
}
