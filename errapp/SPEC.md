# errapp — patch error-marking app (spec, draft 2, 2026-11-25)

A local tool for marking where the model's map is wrong, patch by patch or
anywhere, and exporting the marked 10 m cells as training rows. It is built on
the deck.gl-raster `examples/experimental/onnx-embeddings` example (AlphaEarth
GeoZarr + ONNX Runtime Web on WebGPU), with parts of the current labelling app
ported.

**It is separate from `app/`.** It has its own folder (`errapp/`), its own
`package.json` and Vite build, and it runs locally. It is not published, and it
does not touch `app/`, `.github/workflows/pages.yml` or the campaign Sheet. It
has one user and no remote backend.

Draft 2 folds in the review by agy / Gemini 4 Neon (2026-11-25). Its claims were
checked against the code before anything was adopted; §10 lists what changed.

## 0. Layout on disk

- **Source** lives in `errapp/` (in git, on CIFS).
- **Runtime data** lives in `ERRAPP_LOCAL` (default `/var/tmp/errapp/`). This is
  local disk, but it is the 16 GB `/var` partition with about 2.7 GB free; the
  92 GB root disk is not writable. All caches are therefore LRU-capped (see
  `errapp/server/BENCH.md`). It holds `node_modules`, the patch COGs,
  the persisted W1ac25 weights and the server's tile cache. Nothing is served off
  CIFS. The path is set in `errapp/.env`.
- The JS package manager is npm (pnpm is not installed). It installs into
  `ERRAPP_LOCAL` via a symlinked `node_modules`.

## 1. The model on screen

- **Base model: `W1ac25`**, the nature4 ensemble (M1/M2/M3, class-wise member
  weights, seeds 0–4) *before* the p0026/p0004/p0007 hard negatives
  (`infer_nature4.py --arm 20261118b/W1ac25`). No sharpen.
- **Read**: a toggle between the **nine-class** (chain rule; `Nature -> Logged`
  folded to `N->N` as in `infer_nature4.py`) and the **four-class** view. Codes
  and labels come from the `.qml`. The nine-class read is always the one marks
  are scored against, whichever view is on screen.
- **One source of truth for the map: a local GPU server** (`errapp/server/`,
  geo env, FastAPI).
  - At startup it fits W1ac25 once and **persists the weights** to
    `ERRAPP_LOCAL`; later starts load them. Today `infer_nature4.py` refits on
    every run, so this needs a small save/load seam in `infer_nature4.py`.
  - **The unit is one 1024 × 1024 tile (10.24 km) = one source block** (user,
    2026-11-25): the UTM zone and 10 m lattice of the AlphaEarth source COG
    (8192² COGs, zstd, planar, 1024² blocks, `inferenceengine/README.md` §4).
    The source cannot be read in pieces smaller than a block, so one fetch is
    exactly one tile. A tile id is `(source COG, block row, block col)`, and
    the zone comes with it.
  - The first request for a tile fetches its block for 2018 and 2024 (~80 MB),
    runs the ensemble on its 1 Mpx, and writes the tile's maps and
    probabilities to `ERRAPP_LOCAL`. A revisit comes from that cache.
  - `GET /tile/{id}` returns the tile as a small COG (or raw uint8 planes): the
    nine-class and four-class codes plus the nine-class posterior.
    `GET /tile/{id}/status` reports `cached` / `queued` / `running`.
    `GET /tile_at?lon=&lat=` resolves a click to a tile id.
  - **Prefetch**: after a tile is served, the 8 surrounding tiles are fetched
    and inferred in the background at low priority, as is the next tile in the
    queue. The GPU worker is one persistent process (model loaded
    once), with requests ahead of prefetch.
  - **Latency budget**: a cached tile in under 200 ms; a new block in "a few
    seconds" (target ≤ 3 s, measured in M0). If M0 measures well over that, the
    fallback is pre-rendering a ring around the view.
  - Queue patches are pre-rendered by the same code path, so a queue map and a
    free-roam map can never differ.
  - Parity: the server's map on cov_p0026 and cov_p0070 equals the existing
    `nature4_20261119_110528_20261118b_W1ac25_s0` tifs pixel for pixel. This is
    a pytest.
- **No browser inference of the model.** The AEF mosaic is EPSG:4326
  (0.0000898°, about 5 m east–west at 60°N), resampled from the UTM tiles, so it
  cannot reproduce the model's pixels.

## 2. Getting around — one active tile at a time

- **Zoom gate: results show only at z ≥ 14.** Below that the map shows the
  imagery and the tile grid outline. Queue tiles are coloured by status.
- **One active tile** (10.24 km, about one screen across at z 14; pan inside it).
  Click a tile, or press Enter for the one at screen centre, to make it active.
  Only that tile is inferred, drawn and markable; the rest of the screen is
  imagery. A "next unreviewed part" key steps the view through the tile in a
  4 × 4 raster, so a big tile is covered systematically and none of it is
  missed. `N`/`P` step to the next and previous tile in the queue,
  and the arrow keys with Shift step to the adjacent tile.
- **Tile status**: unreviewed / in progress / done / skipped. "Done" with no marks
  is a valid answer ("the map is right here") and is exported, because it says
  that tile was looked at.
- **Patch queue**: built from `EXTRA_AOIS` (cov_p00xx, xian_slide4), Oslo and the
  random-pilot patches. A patch expands to the tiles it covers. Status is kept in
  localStorage and written into the export.
- **Free roam**: pan anywhere and activate any tile; it is appended to an ad-hoc
  queue.
- An addressable view: `?tile=&z=&read=9|4`.

## 3. Layers

- **Imagery** (mutually exclusive among themselves): plain basemap,
  **EOX S2 cloudless 2018 / 2024**, **Esri Wayback swipe**.
- **The model is always an overlay** above whichever imagery is on, with an
  opacity slider, hold-`H` to hide, and a flicker toggle. It is never switched
  off by picking imagery.
- An optional **AEF RGB** layer (from the mosaic, as in the example) to show
  where embeddings have loaded.

## 4. Marking tools — every tool ends as a set of 10 m cells

| tool | gesture | result |
| --- | --- | --- |
| Polygon | click vertices | the cells whose centres fall inside |
| Brush | paint | cells directly |
| Similarity-grow | click an error pixel, set a threshold slider | the AEF-cosine region (connected or tile-wide), previewed and then accepted |
| Classifier | click / shift-click examples | a logistic-regression probability mask over a threshold, previewed and then accepted |

- **Marks are confined to the active tile**, and are clipped at its edge. A
  mark never spans two tiles, so it has one zone and one grid.
- **The grid is the active tile's grid**: its UTM zone and 10 m lattice, from
  the server. Zone seams are not a problem, because a tile lives in one zone. The
  port of `cell.js` is checked against `label_cell.py` in a test.
- **The embedding tools** (similarity, classifier, k-means) run in the browser
  with ONNX on mosaic pixels. They only *propose* masks, which are then
  resampled to the UTM grid (cell centre → mosaic pixel). k-means is a view mode
  only. Similarity can carry its query to the next tile, which is how a known
  error is followed through a patch.
- Marks can be edited, deleted, and undone/redone.

## 5. What a mark records

- `label`: the **true nine-class transition** (required).
- Per cell: the model's nine-class and four-class code and its nine-class
  posterior. These come from the server COG and are stored, so a mark outlives
  a model change.
- `error_type`, derived per cell from the nine-class model code against
  `label`: `false_change`, `missed_change`, `wrong_stable_class`,
  `wrong_change_type`, `correct`. The mark keeps the majority plus counts. The
  user can override the majority.
- `model` (`W1ac25`, seed block, weights hash), `patch_id` or `view_bbox`, `tool`,
  `created_at`.

## 6. Export → training rows

- **Cells file** (GeoParquet or CSV): one row per marked cell, with lon/lat
  (cell centre), UTM zone, x/y, the mark id, `label`, the model codes,
  `error_type`, and the posterior.
- **Polygons file** (GeoJSON, EPSG:4326): the outline of each mark, kept for
  viewing in QGIS.
- **New sampler path**: `build_hard_negatives.py --cells file`. It thins by
  `--poly-cell` on UTM x/y, keeps by default only cells whose `error_type` is not
  `correct` (judged at **nine** classes, so `A->A` read as `C->C` is kept), and
  needs no `--tif`. The existing `--polygons` path is left as it is.
- **Re-import** of an export carries on where you stopped.

## 7. Ported from the current labelling app

- **Esri Wayback swipe**, snapped to 2018 / 2024 (`wbSnapToTargets`,
  `wbSnapRefine`), with the local-imagery filter on and the capture date shown,
  including "no dated survey".
- **EOX Sentinel-2 cloudless 2018 / 2024** basemaps.
- **S2 filmstrip + dense index series** for a clicked cell, live through the
  **existing Code.gs token broker** (`GET /exec?action=ee_token&token=…`; the URL
  and token are read from `app/config.js` at dev-server start). It uses the
  12-scene cap, `distinct(DATATAKE_IDENTIFIER)` and `growingSeason()`. The
  per-point p2–p98 ramp is **computed live** (one `reduceRegion` percentile per
  click), because `chips.js` only reads it from a baked batch. The `comboBounds`
  maths is ported unchanged. Lightbox with play.

## 8. Not in scope

Sheet sync, the expert roster, confidence scores, calibration batches,
publishing, and browser-side model inference.

## 9. Build order

1. **M0, server**: the W1ac25 save/load seam, the block worker with the
   `/tile` endpoints, the parity pytest against the existing W1ac25 tifs, and
   **measured latency**: cold block fetch, nature4 GPU time per 1 Mpx, and a cached
   tile. Pre-render the queue.
2. **M1, viewer**: Vite+TS+React from the example (`@developmentseed/deck.gl-raster`
   and `deck.gl-zarr` 0.10.0 from npm), server COGs as the overlay with the 9/4
   toggle, the patch queue, and EOX basemaps.
3. **M2, marking**: polygon and brush on the UTM grid, per-cell model codes,
   error_type, export/import, the `--cells` sampler path, and a round trip to rows.
4. **M3, embedding tools**: similarity-grow, classifier and k-means, resampled
   to the grid.
5. **M4, imagery**: the Wayback swipe, then the EE filmstrip and dense series
   with the live ramp.

## 10. Open risks

- The fit time at first start is unmeasured: 3 members × 5 seeds, probably
  minutes. After that it is a load.
- The cold-block latency is unmeasured. The engine fetches Oslo (3 Mpx) in about
  5–10 s, which suggests 1–3 s per block, and the deployed model does 4–14
  Mpx/s on the GPU. nature4's three members, two of them siamese with FIIM, are
  heavier by an unknown factor. M0 measures both before M1 starts.
- Disk: about 80 MB per cached block of raw AEF. Only the outputs are kept by
  default (about 3 MB per block), with the raw AEF in an LRU cache capped at
  20 GB.
- WebGPU in Linux Chrome on this machine is unverified. It is needed only for the
  embedding tools; the rest of the app works without it.
- The localhost → `/exec` broker is unverified. It is a simple GET via the Apps
  Script redirect, so it should behave as it does from Pages. Note that the
  minted token carries `earthengine.writer` (CLAUDE.md), not a read-only scope.
- `onnx` is not in the geo env. It is needed only to rebuild the example's
  small embedding-tool graphs, and those can be taken prebuilt from the example.

## 11. Changes from draft 1 (agy review, verified)

| review point | verified? | action |
| --- | --- | --- |
| The AEF mosaic is EPSG:4326, so the 99.9% browser-parity gate is impossible | yes (`zarr.json`: `proj:code EPSG:4326`) | live model moved to a local GPU server on UTM tiles |
| `--polygons` samples stable marks against the 4-class tif, so `A->A`↔`C->C` gives 0 rows, and it needs `--tif` | yes (`build_hard_negatives.py:100`, `:119`) | the app exports cells; new `--cells` path |
| `error_type` cannot be read from the 4-class view | yes | always derived from the nine-class read |
| `errapp/public` is on CIFS | yes | runtime data in `/var/tmp/errapp` |
| Exclusivity would hide the model | yes (draft 1's wording) | model is always an overlay |
| The p2–p98 ramp is baked-only | yes (`chips.js` `chipStretch`) | live percentile per click |
| W1ac25 maps exist for only a few AOIs | yes (Oslo, xian, cov_p0002/0026/0034/0070) | queue pre-rendered by the server |
| No pnpm, no `onnx` | yes | npm; prebuilt graphs |
| Use `H_p47ra05` instead | user's choice is W1ac25 | kept |
| Cut k-means and cross-patch similarity | user chose them | kept |

## 12. M2 as built (2026-11-25) -- where it differs from §4-§6

- **Tools**: polygon (`L`), brush (`B`, radius 0-3, Shift-drag adds to / Alt-drag erases from the selected mark) and select (`V`).
  Similarity-grow and the classifier are M3.
- **Cells with no model output** (nodata 255) are left out of a mark: they cannot be scored.
- **Override**: the sampler judges a mark with `mark_error_type_override` set by the override instead of the per-cell
  `error_type` (so overriding a mark to `correct` drops it, and overriding to a change type keeps all its cells). With no
  override it is the per-cell type, as §6 says.
- **Cells CSV** carries three columns beyond the §6 list (`label_code`, `model9_name`, `model4_name`) so the file names its own codes.
- **Import**: a cells CSV restores marks; a review JSON restores statuses; a polygons GeoJSON is recognised but adds nothing
  (an outline has no per-cell model snapshot). Merge is by `mark_id`.
- **Server**: `/legend` now also returns `precision`; before a restart the viewer takes it from `/health`.
