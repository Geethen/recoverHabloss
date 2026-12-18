# labeller — steps 1 to 3

A fast labelling front end on AlphaEarth embeddings. It streams 256 px AlphaEarth GeoZarr tiles from
source.coop and runs tiny ONNX models (similarity / k-means clusters / click classifier) in the
browser, on WebGPU when there is one and on the CPU (WebAssembly) when not. On top of that it
adds the deployed labelling app's labelling panel: click a pixel, call its 2018 and 2024 class, save.

Step 1 is deliberately small: no server, no imagery. Labels live in the browser (localStorage) and
leave as a CSV. **Step 2** adds the deployed app's layer controls (imagery basemaps, Esri Wayback with
the 2018/2024 swipe, Earth Engine layers), `V` / `B` for the 2018 / 2024 imagery, Google Earth and Wayback
links, a picker for the nine-class W1ac25 maps on disk, a polygon tool, and two more exports. The sections
below marked *step 2* are the new ones; "What came from where (step 2)" says which `app/` function each
feature was ported from.

## Setup and run

```bash
labeller/setup.sh          # npm install into ~/.cache/labeller-node (CIFS has no symlinks); ~620 MB
cd labeller && npm run dev # http://localhost:5180/
npm run typecheck          # tsc --noEmit
npm run build              # vite build -> labeller/dist
```

**Norway classification map (optional second server).** The country mosaic (XPc2, `data/inference/engine_southnorway_XPc2_cp/mosaic/`,
122k x 154k px) is too big for the patch picker, so `labeller/server/norway_tiles.py` serves its COG overviews as XYZ PNG tiles
(coloured from the `.qml`) and the dev/preview server proxies `/norway/*` to it (`LABELLER_NORWAY_TILES`, default
`http://127.0.0.1:5181`). Start it beside `npm run dev`:
`/home/geethen.singh/.pixi/envs/geo/bin/python labeller/server/norway_tiles.py [--dir MOSAIC_DIR] [--port 5181]`.
It shows up in *Basemap & overlays* as a checkbox with a product picker (9class, 4class, their unsharpened versions,
change gate), an opacity slider, a legend and the class at the selected cell; Space hides it. Without the tile server the
section stays hidden.

**Published site (GitHub Pages).** `.github/workflows/pages-labeller.yml` builds this app with
`LABELLER_BASE=/recoverHabloss/` on every push to `main` that touches `labeller/`, and writes `app-config.js`
from the `LABEL_APP_CONFIG_JS` secret. There is no data server there: the *Model maps* section opens folders
under `data/inference` on the project drive instead, and the browser reads them where they are (nothing is sent to
the site). `src/patchmap/folders.ts` has the quick selections (the Norway and South Africa country maps and the
100 patch maps of their model) and the two routes. Chromium's File System Access API asks to *view* files and
the drive is **connected once**: any folder on the path to `data\inference` is accepted (the P drive itself on
Windows, the mount on Linux, or any folder below it), the rest of the way is walked by name
(`INFERENCE_CHAIN`, case-insensitive), so the part of the path that differs between machines never matters. The
`data\inference` handle is kept in IndexedDB; after that the quick selects and a list of every other map folder
in `data\inference` open in one click with no dialog. **Only folders inside `data\inference` open**: "Open a folder in
data\inference…" starts its dialog there and refuses anything the connected handle cannot `resolve()` (and
`data\inference` itself). Firefox has no such API: its folder input is used, a quick select copies the path (the `P:\`
one on Windows) for the dialog, and since that input (like a drop from the file manager) does not say where a
folder is, only folders *named* like map folders (`engine_…`, `nature4_…`) are taken. Several folders can be
opened, and every one adds to what is shown.

**On Linux, use Chrome** (`google-chrome https://geethen.github.io/recoverHabloss/`): it takes the same route as
Chrome on Windows. The share is mounted at `/data/P-Prosjekter2` (`LINUX_MOUNT`), and every path, button and message
says so instead of `P:\`. The GTK dialog opens in the home folder, so *Connect the project drive…* first copies
`/data/P-Prosjekter2/155069_habloss/Geethen/recoverHabloss/data/inference` to the clipboard (Ctrl+L, Ctrl+V, Enter,
Select). Picking `/data` or the mount itself also works. After a browser restart Chrome may forget the grant but
not the folder: the button then reads *Allow again*, and one click (no dialog) reconnects.

**Opening a folder reads its files side by side** (`mapLimit`, `MAX_PARALLEL` = 32 in flight): the `getFile()` walk
of the Chromium route, a drop from the file manager, and the patch sidecars (`*_nature4.json`). Read one after
another, each was a round trip to the file server: with 30 ms per read (a laptop on VPN), indexing the 100-patch
folder took 3.3 s, and 0.2 s side by side (measured); the Chromium walk of its 658 files is 658 such round trips, ~20 s one at a time (estimated).
Country-map tiles were already read this way (coalesced, `MAX_IO` in flight, LRU).

**Labels go to a Google Sheet** (`src/label/sync.ts`, `apps_script/Code.gs`), as the old app's do, but to a sheet
and script of their own: the old app's deployment must not change, its columns have no polygon geometry or cell mask,
and its /exec still mints the Earth Engine tokens. The browser stays the first copy (saving never waits); every saved,
edited or deleted label and every checked mark is sent, and the panel says what is in the Sheet and what is still
waiting. On start and on switching labeller, that person's rows are pulled back and merged newest-wins, so a label
made on one computer appears on the next, and a deletion follows. Rows are keyed (campaign, batch_id, point_id,
expert_id); a deletion is a row with `deleted_at`; a value over a cell's 50,000 characters (a painted ring) is kept
whole in the `long` sheet. Configure with `public/labeller-config.js` (`sheetUrl`, `submitToken`; deploy steps at the
top of `Code.gs`); with no `sheetUrl`, labels stay in the browser as before. Tests: `tests/test_labeller_sheet.py` runs
the real `Code.gs` in node (`tests/gas_fake.mjs`) and the app against it.

Newest wins on both sides. The Sheet skips a row older than the one it holds for that key (and still acknowledges
it), so a post delayed on a computer that was offline cannot overwrite a later edit or bring back a deleted label. A
deletion is dated when it is first seen, not when it is finally sent. A pull does not bring back a label deleted here
whose tombstone has not gone out yet. Each tab takes the labels another tab of the same browser saves, and a labeller
switched away from still has their unsent labels sent. A row is sent under the workspace's expert id, so an imported
CSV of someone else's labels does not land on their rows. **`Code.gs` changed after the first deployment
(2026-12-15): paste it again into the Sheet's Apps Script editor (keep `SUBMIT_TOKEN`) and use Deploy ▸ Manage
deployments ▸ edit ▸ New version, so the /exec URL stays the same.**

**Each folder pick is a set.** The run folders opened by one pick (a labeller's 100 round-two patches, a comparison
run) are a *set*: the strip, the Patch list, the counts and the prefetch show the current set only, so opening set 2
after set 1 shows set 2's 100 patches, not 200. A *Set* list (when more than one is open) switches back without
reopening the folder. Every opened run stays loaded, so a patch's seed blocks from other runs still compare.

**A map folder is read once, then kept** (`src/patchmap/filecache.ts`), because a folder in data/inference never
changes after its run writes it:

- *lazy files*: in the Chromium route a folder opens as its listing; each file is fetched (`getFile`) when its
  contents are first read, not all 1,201 of a 300-patch run up front.
- *nothing waits on the sidecars*: the patch list and the first patch appear straight after the listing. The
  sidecars' bbox/EPSG/shape (only the strip's label counts use them) come from the **index cache** (IndexedDB, keyed by
  folder name, its file names and one sidecar's size and time), or are read in the background and cached.
- *prefetch*: once a patch is drawn, the other patches' class maps are read in the background (4 at a time, nearest
  in the strip first), and with a probability view on, the posterior of the two either side too.
- *decoding off the main thread*: the GeoTIFFs are inflated, and the posterior's max / arg-max computed, in a worker
  (`src/patchmap/decode.worker.ts`; `decode.ts` is the code it runs, shared with the node tests). The longest freeze
  while a patch's probabilities load went from 85-613 ms to 0-55 ms (four fixture patches, Chrome, real GPU); a class
  map's 56-181 ms is drawing its picture, which is still on the main thread.
- *bytes*: an LRU in memory (384 MB) over **Cache Storage** across sessions (1.5 GB, oldest dropped), keyed by path,
  size and modification time, so a rewritten file is read again. *How folder access works ▸ Remove the cached maps*
  empties it.

Measured in Chrome (real GPU) on a 300-patch folder with 30 / 100 ms added to every read of the share: first open
1.83 → 0.43 s / 4.33 → 0.88 s; reopening after a reload 1.90 → 0.48 s / 4.42 → 0.53 s, which is the 0 ms time
(0.45 s): the share is out of the open path. A patch step is ~0.16 s either way, which is drawing, not reading.

Everything about the loaded maps is in *Model maps*: a **Country maps** block (on/off, product, one checkbox per open
country map when there are several, opacity, the class and max p at the selected cell), the patch controls, and
**Display** (layer: class / max-class probability / class × confidence with suppress or shade; change only; stable
only; low confidence), which draws the patch map and the country maps alike and ends in the **one legend** for all
of them: class swatches, the probability ramp (its floor 1/K said per K, 1/9 or 1/4), or a confidence bar per
class, whichever the layer draws. The app drives the country maps through `ImageryApi.setMosaicDisplay` and
`setMosaicView` and hears back through `onMosaicMeta`; the old country-map box in the Basemap card stays hidden as
the store `norOpts` reads (it is shown only for the dev tile server below).

**Read access.** The folder a labeller connects is readable by every page of the `geethen.github.io` origin (all
Pages sites of that account share it) for as long as the browser keeps the grant, so the UI asks for
`data\inference`, the narrowest folder that works, and not the drive. The app itself only reads and never uploads. Run folders (`nature4_…`) go to the patch picker (`src/patchmap/local.ts`, same listing
rules as `server/maps.mjs` via `server/runs.mjs`); engine folders (`engine_…`) open as country maps in *Model maps*
(`src/layers/local-mosaic.ts`, the browser twin of `norway_tiles.py`): every open mosaic is a checkbox,
one product is drawn for all of them, with the patch picker's options (class map, max-class probability,
class × confidence as suppress or shade, change / stable only, low confidence only) read from the per-class
probability COGs. *Label only these classes* (in *Model maps*, once a map is loaded) narrows a polygon or box to the cells
the loaded map shows as the picked classes, like the cluster mask: the patch map from memory, a country map by one
full-resolution read under the shape (`classesAtCells`, at most 6 M cells, so the 500 km² scan limit is the zoom
limit). It composes with the mode masks (classifier, clusters, change).

**Reading country maps over the network drive** (`local-mosaic.ts`). COG tiles are read by the module itself, one
`Blob.slice` per run of tiles: decoded once into a 256 MB LRU shared by map tiles, the cell readout and the class
mask; at most 8 reads in flight, newest first, with queued reads no map tile still wants dropped; tiles adjacent in
the file merged into one read (the coalescing idea of `@developmentseed/range-reader`). The posterior (nine files,
~100x the class map's bytes per tile) is opened on first use and a map tile reads only the probability files of
the classes present under it. Each map tile projects a 17 x 17 grid exactly and interpolates, goes to MapLibre as an
ImageBitmap (no PNG round trip), and country maps are requested only up to zoom 16 (10 m data; MapLibre enlarges
beyond that). A display option swaps the tile URL in place (`setTiles`), so it recolours cached data instead of
re-reading it. Measured on a cropped South Africa copy with 8 ms added per read: the probability view 285 reads /
26 MB against 1,205 / 97 MB before; a later option change, pan back or zoom in reads nothing.

**Defaults**: the AlphaEarth overlay starts off and the mode is RGB, and the mode masks (classifier, clusters,
change) apply to a drawn shape only while the overlay is on, so a shape never labels by a layer nobody can see. Labels are per browser *and per site*: labels made on `localhost:5180` must be exported and
imported to appear there. The old labelling app's deploy (`pages.yml`) is manual-only now; running it by hand puts
that app back.

`node_modules` is outside the repo, resolved by one plugin in `vite.config.mjs` and by `paths` in
`tsconfig.json` (the approach of `errapp/web/vite.config.mjs`). Override with
`LABELLER_NODE_MODULES`; the port with `LABELLER_PORT`.

Tests (geo pixi env): `tests/test_labeller_cell.py` (TS cell vs `src/label_cell.py`, in node via
esbuild) and `tests/test_labeller_web.py` (Chromium with WebGPU off; needs `npm run build` first and
the network; about 3-6 minutes, software GL). Step 2: `tests/test_labeller_step2.py` (node: the data
middleware, qml vs rasterio, the mesh, error types, polygon cells vs shapely, the cells CSV through
`build_hard_negatives.sample_cells`, the links vs `app.js`) and `tests/test_labeller_step2_web.py`
(Chromium; builds into a temp dir and starts its own `vite preview`, so a running `npm run dev` is not
touched; needs the network; the Earth Engine test skips, saying why, when the token broker is unreachable).

`setup.sh` now also installs `geotiff` (the nine-class GeoTIFFs) and `proj4` (the exact UTM mesh), both
listed in `package.json`.

## The labelling unit

The snapped Sentinel-2 10 m pixel: UTM of the MGRS zone (32V and Svalbard exceptions), floored to
10 m. `src/label/cell.ts` is `app/js/cell.js` with types, logic unchanged. Every click selects the
cell *and* does what the mode does (similarity query, classifier example). The selected cell is
outlined in yellow (the exact UTM square projected to lon/lat); saved cells are filled and outlined
by transition (legend in the panel); a ring marks the selection below zoom 16 where a 10 m square is
sub-pixel. The cell id is `<epsg>_<x0>_<y0>` and is the `point_id`.

**Two footprints.** The similarity query (and a classifier example) reads the AlphaEarth mosaic
pixel (EPSG:4326 grid) under the click, while the label is the UTM 10 m cell. They are different
squares and differ slightly, more so at high latitude. That is expected, not a bug: the model overlay
is a guide to where to look, the cell is what you label.

## Storage and the CPU fallback

* Labels are in localStorage under `labeller:labels:v1:<expert_id>` (one workspace per labeller, as
  `LS.key` in `app/js/app.js`). The labeller name is committed on blur/Enter; `expert_id` is
  `slugExpert(name)` exactly as in the deployed app (`x-ann`, `x-anon` when blank). A failed write
  (quota, private mode) shows an error toast instead of "Saved"; the label stays in the tab so Export
  still has it.
* `seconds_on_point` is the deployed timer (time on the cell minus time the tab was hidden).
* CSV quoting also quotes a bare `\r`. `toCSV` in `app/js/app.js` does not, so a note containing one
  would be split on re-import there; not changed in `app/`.
* Import compares `labelled_at` as dates (ties go to the import), reports added / replaced / skipped as
  older / rejected (non-finite lon, lat or cell), and reloads the form if the selected cell was
  replaced.
* ONNX: WebGPU when there is an adapter. If its session or device then fails, the models fall back
  to the WebAssembly provider once for the rest of the session and the panel says
  "CPU (WebGPU failed)"; a session that failed to create is not retried per tile; a device-lost run
  drops and releases the GPU sessions and recreates them on the CPU.

## Keys (mirror the deployed app; `?` shows them in the app)

| keys | action |
|---|---|
| `A` `S` `D` | 2018 class: Nature / Cropland / Artificial |
| `Z` `X` `C` | 2024 class |
| `U` unsure, `K` cannot interpret, `M` mixed 10 m square, `G` imagery date gap, `T` change seen endpoints match, `R` flag for review | flags (same tooltips) |
| `1` `2` `3` | confidence; required to save unless `K` (which needs a reason instead) |
| `Enter` / `Ctrl+Enter` in the notes box | save the selected cell |
| `←` `→` | **previous / next patch** of the strip at the bottom (step 3; as the deployed app's ←/→ walk its points) |
| `Shift`+`←` `→` | previous / next saved label (flies to it and selects it) |
| `Backspace` | back to the previously selected cell (while drawing a polygon: drop the last vertex) |
| `Y` | mark the loaded patch as **checked** (looked over), labels or not; again to clear (*Checked patches*, below) |
| `V` / `B` | *step 2.* Show the **2018** / **2024** imagery of the active source (below) |
| `P` | *step 2.* Draw a polygon: click vertices; `Enter` or double-click closes, `Backspace` drops the last vertex, `Esc` cancels |
| `Delete` | *step 2.* Delete the selected saved label (cell or polygon), after a confirm |
| Alt+click | *step 2.* Select the 10 m cell under a saved polygon (a plain click there selects the polygon) |
| `Space` | hide every layer but the basemap imagery; press again to restore (*drawing tools and theme*, below) |
| `Esc` | back to the hand tool (cancels a polygon or box being drawn), else blur the focused control (or close help) |
| `?` | help |

Keys are ignored while typing in text inputs, textareas, selects and contentEditable. Unlike the
deployed app, radio/checkbox/range inputs are *not* "typing" here: the example's mode selector and
sliders leave one focused after a click, which would otherwise silence every hotkey until Esc.
Selects are blurred after a change for the same reason. A radio/checkbox focused with Tab keeps Space
and the arrows; a focused slider keeps only its navigation keys (arrows, Home, End, PageUp/Down).
While the help overlay is open only `?` and `Esc` act (as the deployed lightbox). The upstream example
had **no keyboard bindings** to conflict with; its one modifier binding is shift-click = negative
example in Classifier mode, kept.

## Layers (step 2)

The **Map controls** card (top, left of the labelling panel) is the deployed app's `#ctrl-right`:

* **Basemap**: the app's list (Esri World Imagery, Esri + place labels, EOX Sentinel-2 cloudless 2017-2025
  with 2018 and 2024 marked, OpenStreetMap) plus the example's own dark map. **Esri World Imagery is the default** (the app's first option); Carto's
  boundaries and labels are hidden over imagery and come back with the dark map. The checkbox below it shows
  or hides the AlphaEarth embedding overlay (Space hides far more, below).
* **Esri Wayback**: the release list, the *only releases with new imagery here* filter (on by default),
  the capture-date read-out (two probe waves, dated rows only, band nearest the working zoom; `no dated
  survey` is an answer, not a failure), the swipe split snapped to 2018 and 2024 in two passes, and the
  swipe's two date labels in one row at the top (just right of the left panel, `--lpanel-w` + 36 px).
  Turning it on opens the swipe at the two endpoints. With no cell selected it reads the map centre.
* **Earth Engine**: the app's `EE_PRESETS` / `EE_LAYERS` (Dynamic World, ESRI land cover, WorldCover,
  Hansen, JRC, GHSL, Open Buildings, terrain), every layer with its end year and a legend. The token comes
  from the campaign's broker, which is the Apps Script `/exec` URL and submit token in `app/config.js`:
  the dev and preview servers serve that file at `/app-config.js` at request time, so **nothing of it is
  copied into `labeller/`** (a test checks). A production `dist/` served by something else has no
  `/app-config.js`; the card then shows the app's own "Connect Earth Engine" sign-in path (client id box).
  An overlay is computed over a box (`eeTarget` in `layers/imagery.ts`): the **whole loaded patch** plus 10%
  while the view is on it; else 7 km round the selected cell while that is in view; else the view itself
  (7-25 km). It is re-minted on a selection, a patch change or a pan (`eeFollow`, on `moveend`) only when the
  target's centre leaves the middle 60% of the minted box or needs a bigger one, not on every click. It used to
  be 7 km round the last click, and loading a patch did not move it: a patch (9-17 km) was never wholly
  covered, and the layer stayed wherever the last click had been.
* **One source at a time**, exactly `useMapSource`: choosing a basemap turns Wayback and the Earth Engine
  layer off, turning Wayback on turns the layer off, and so on. Raster layers are added to the labeller's
  maplibre style under a `deck-floor` sentinel, so every deck.gl layer (embeddings, patch map, cells,
  polygons) draws above them; the swipe's second map gets the same deck layers except the embeddings.

**`V` / `B`** show the 2018 / 2024 member of the active source: Wayback: one release, swipe off (the swipe
is a tick box away), snapped by release date at once and then to the release whose *capture* date at the
point is nearest the target; EOX: the cloudless 2018 / 2024 mosaic; Earth Engine: `dw18`/`dw24` or
`esri18`/`esri24`; any other source says it has no year pair (a toast). The card's "On screen" line and a
pill at the top of the map say which year (and, for Wayback, the capture date and its distance from the
target) is showing.

Saved labels also carry `imagery_a` / `imagery_b` (the capture notes of the imagery on screen, `wbCaptureNote`
as in `app.js` 1483; `imagery_b` only while the swipe is on). The `?eeProject=`, `?eeAuthMode=`, `?eeClientId=`,
`?eeTokenUrl=` ... overrides of `app.js` 85-95 work. With a V / B single view on, selecting another cell
re-snaps THAT year (both passes), never the swipe pair, and the gap warning is measured against that year's
target. A failed Earth Engine tile is reported in the card (`eeTileError`). The dev and preview servers
listen on 127.0.0.1 only; `/app-config.js` and `/maps/*` answer GET/HEAD only, send
`Cross-Origin-Resource-Policy: same-origin`, and refuse anything whose real path leaves `data/inference`.

## The patch picker (step 2)

The **Embeddings** panel starts with *Model map (W1ac25, nine classes)*: choose a patch and a seed block,
and the map flies to it and draws it. The maps are `data/inference/nature4_*_20261118b_W1ac25_s{0,5}/
*_nature4_nine.tif` (oslo and xian_slide4 in s0 and s5, cov_p0026 and cov_p0070 in s0), **found by glob**
by `server/maps.mjs` at every request and served read-only at `/maps/index.json` and
`/maps/<run>/<file>` (Range supported; a whitelist of the globbed names, so nothing outside the maps and
their `.qml` is reachable). The hard-negative refits (`H_*_W1ac25`) are not listed.
Comparison runs (`EXTRA_RUNS` in `server/maps.mjs`) appear as extra seed blocks of the same patch: the labm100/labm10
refits, and the XP13 arms (EXTERNAL_POOLS.md: `XP13 base·s0`/`·s5`, `LF_fscsd20`, `LF_mix`, `LF_ancmixs`, `LF_ancmix`,
`LF_fscs1`, `LF_anc1`, 17 patches each). The list is read at server start: restart the dev server after editing it.

* **Codes and colours come from the `.qml`** and from nothing else (CLAUDE.md: codes follow the sorted
  class list, not the palette order). "Change only" means from != to, decided from the *name*.
* **The raster is drawn exactly**: `src/patchmap/geo.ts` is `errapp/web/src/geo.ts` (proj4, exact UTM
  cell transforms, a textured mesh of BitmapLayers) generalised from errapp's fixed 1024-cell tile to any
  w x h in blocks of at most 128 cells. Worst residual against the exact projection on the six maps:
  0.010 px (errapp measured 0.017).
* The cell readout shows the map's nine-class class at the selected cell (`Nature -> Nature [code 8]`); for a
  polygon, the share of its cells in each class.

## Polygons (step 2)

`P`, then click the vertices; `Enter` or a double-click closes, `Backspace` drops the last vertex, `Esc`
cancels. Only a click adds a vertex (a drag pans). The finished polygon is the **current selection**, and
the same panel labels it: `A`/`S`/`D` + `Z`/`X`/`C`, flags, confidence, notes, `Enter` saves. A polygon
label is one row (`point_id` = `poly_...`, lon/lat = centroid); its **cells** are the 10 m cells whose
centres fall inside it, on the UTM lattice of the zone of its centroid (`src/label/polygon.ts`, errapp's
`cellsInPixelPolygon` with absolute coordinates; the zone logic is `cell.ts`'s, 32V and Svalbard included).
A polygon that crosses a zone seam is clipped to the centroid's zone and says so; one over 250,000 cells
(25 km^2) is refused. Saved polygons are drawn filled by transition; click inside one to select it (Alt+click
for the cell under it); `Delete` removes the selected label after a confirm; `←`/`→` walk cells and
polygons together. They live in the same per-expert localStorage as cell labels.

## Step 3

* **Stable only** (from = to, judged by the qml names) next to *Change only*: the two are one setting, ticking one
  unticks the other, neither shows all.
* **Patch strip** (bottom of the map): one dot per W1ac25 patch, ported from the deployed app's sample strip
  (`app/label_app.html` 502, `app.js` 2330-2411, `app.css` 751-771; see the header of `src/ui/patch-strip.tsx`).
  The dots are numbered and carry the patch name as tooltip; `cur` = the loaded patch; `done` = at least one saved label
  inside its bounding box (the app's other dot states have no counterpart here and are not drawn). A click loads the
  patch exactly as the picker does, and the two stay in sync (the seed block remains the picker's choice).
  **`←` / `→` walk the patches** (as the deployed app's walk its points); **`Shift`+`←`/`→` step the saved labels**.
  On a focused dot (Tab reaches the strip; one tab stop, roving tabindex) `←` `→` `Home` `End` `Enter` `Space` are the
  strip's own, as `wireStrip`'s.
* **The strip's look is the app's**: `#strip` and `#counts` are a full-width row under the map (as `label_app.html` 502-503),
  with `app.css` 751-776 verbatim (17 px dots, 4 px radius, `--ok` done fill, 2 px `--accent` outline at offset 1 px) and the
  variables' light and dark values; the dot number shows only while the patch has no label (`paintDot`); `#counts` reads
  "N patches · M with labels". The computed dot style is the same as the app's (checked against `label_app.html` served
  with `python -m http.server`).
* **Max-class probability layer** (patch controls, *Layer*): every map's `*_nine_probs.tif` (9 bands, posterior x 250) is served
  by the same whitelist and fetched only when the layer or the low-confidence filter is switched on. Band k is class code k:
  checked from the band descriptions against the qml on load (a mismatch refuses the layer). Each pixel is coloured by
  max p on a viridis ramp over [1/9, 1] (legend under the control), drawn on the same exact UTM mesh, obeying the opacity
  slider and the change-only / stable-only filters (judged on the argmax class). *Low confidence only* keeps pixels with max
  p < t (slider). The selected cell's readout adds the top three classes with their probabilities. Where the first-index
  argmax of the uint8 posterior differs from the class map (0.001-0.37% of pixels, always an exact tie of two bands) the
  class map's own pick wins, so argmax(probs) equals the class map everywhere.
* **Change mode**: next to RGB / Similarity / Clusters / Classifier. Each pixel is coloured by 1 - cosine of its
  dequantised 2018 and 2024 embeddings (signed square, /127.5^2; -128 nodata masked) through the existing colormap and a
  threshold. The year selector does not apply and says so.
* **Features** for Similarity / Clusters / Classifier: *One year* (as before, the default) or *2018 + difference*: 128
  values per pixel, dequantised e2018 followed by e2024 - e2018, built **inside the ONNX graph** from two int8 tiles, so
  uploads stay int8. Both need the second year's tile (a second download); the layer is then pinned to 2018.
  `models/make_models.py` extends the upstream script (`developmentseed/deck.gl-raster` `examples/experimental/
  onnx-embeddings/models/make_models.py`) with `similarity_diff`, `clusters_diff`, `classifier_diff` and `change`, and
  gives `clusters` a `bias` input (zeros = the upstream dot product; `-|c|^2/2` = Euclidean assignment). Regenerate with a
  throwaway venv (not the geo env; `onnx` is not installed there):
  `python3 -m venv /var/tmp/lab3/venv && /var/tmp/lab3/venv/bin/pip install numpy onnx onnxruntime onnxscript &&
  /var/tmp/lab3/venv/bin/python labeller/models/make_models.py labeller/public/models` (it checks every graph against
  NumPy as upstream does).
* **E-means replaces k-means for fitting the centroids** (the `clusters` graph still only assigns): `src/analysis/emeans.ts`
  is a port of the NumPy/CPU path of **e-means** (Meta FAIR, `facebookresearch/faiss` `contrib/e_means`, **MIT licence**,
  Copyright (c) Meta Platforms, Inc. and affiliates; "E-Means: Scaling Laws for Mini-Batch K-Means",
  https://arxiv.org/abs/2611.09501), with upstream's variable names and file:line citations: the initialisation, the
  batch and step scaling laws (quality batch for d <= 16), the cosine EMA step schedule, `nepochs` (5, fractional allowed),
  and the default cost-based cluster revival. It works in both feature spaces (64-d, 128-d). Not ported: the closing
  handover (upstream's documented alternative without captured assignments is used), mass-based revival, the GPU classes.
  A *Fit: e-means (default) / k-means* toggle keeps the old spherical k-means to compare. The panel shows the fit time and
  the final mean squared distance (e-means) or mean 1 - cos (k-means).
* Tests: `tests/test_labeller_step3.py` (scaling laws vs Python; TS e-means vs faiss `NumpyEmeans` as distributions over 12
  seeds on recorded Oslo pixels, `tests/data/oslo_aef_sample.npz`; e-means vs k-means; the graphs vs NumPy; needs the venv
  above plus `tests/step3_ref/ref_emeans.py`'s setup, skips without), `tests/test_labeller_step3_web.py` (stable-only
  pixels, the strip and its keys, Change and the diff features against NumPy on a recorded tile) and
  `tests/bench_labeller_step3.py` (the slowdown benchmark).

## Checked patches

A patch with no polygon is ambiguous on its own: the model may be right there, or nobody looked. `Y` (or *Mark patch
checked* in the row under the strip) records that the loaded patch was looked over, **with or without labels**; `Y` again
clears it. Marks are per expert in localStorage (`labeller:checked:v1:<expert_id>`, beside the labels). A checked dot shows
a ✓ (outlined if it has no labels, filled if it has), and the counts row adds "K checked". *Checked CSV* writes
`labeller_explore_checked_patches.csv`: `campaign, patch_id, block, run, expert_id, labeller, checked_at, labels_at_check`
(labels inside the patch's bounding box when it was marked; 0 = judged correct as mapped). `patch_id` is the name
`src/labfix.py` keys its area table on. Not restored by *Import CSV*.

## Export

`Export CSV` writes `labeller_explore_labels.csv` with the deployed app's `EXPORT_COLS`
(so `src/label_rounds.py` reads it): `campaign` (`labeller`), `batch_id` (`explore`), `point_id`,
`lon`, `lat` (cell centre), `class_2018`, `class_2024`, `transition`, `is_change`, `flags` (`|`
joined), `confidence`, `change_year`, `notes`, `calibration`, `reference`, `channel`, `rank`,
`score`, `expert_id`, `labeller`, `labelled_at`, `seconds_on_point`, `uninterpretable_reason`,
`imagery_a`, `imagery_b`, `app_version`, `assigned`, `blind_transition`, `mismatch_reason` — then
four columns only this app has: `epsg`, `cell_x`, `cell_y`, `year_shown` (calendar year of the
embedding layer on screen when saved), and, last, **`geometry`** (step 2): the WKT `POLYGON((lon lat, ...))`
of a polygon label, empty on a cell label. Columns with no meaning here are written empty. `Import CSV`
restores an export (newer `labelled_at` wins per label), polygons included.

Step 2 adds two more files:

* **Polygons GeoJSON** (`labeller_explore_polygons.geojson`): EPSG:4326 (CRS84), one feature per polygon
  label, exterior counter-clockwise, with the label's fields and `n_cells`, `area_m2`, `epsg`.
* **Cells CSV** (`labeller_explore_cells.csv`): one row per labelled 10 m cell (every cell of a polygon, the
  one cell of a cell label; `cannot interpret` has no class and is left out), in errapp's column set, which
  is what `src/build_hard_negatives.py --cells` reads (`mark_id, epsg, col, row, x, y, label, error_type`;
  `label` is the judged `From -> To` name). Where a **patch map is loaded and covers the cell**, `col`/`row`
  index that map, `model9`/`model9_name` are its nine-class read and `error_type` is the model against the
  label (`src/error_types.py`, ported to `src/label/errorTypes.ts` and tied to it on all 81 pairs by a
  test); elsewhere those columns are blank, and a blank `error_type` is kept by `sample_cells` (it is not
  "correct"). `x`/`y` are UTM cell centres in the label's own zone.

## What came from where

* Upstream: `examples/experimental/onnx-embeddings` of developmentseed/deck.gl-raster at commit
  `9ac7a491372204ce4b601b19a323267aa77da305`, with the local CPU-fallback patch (WebAssembly
  execution provider when there is no WebGPU adapter: `src/onnx/runtime.ts`,
  `src/onnx/model-runner.ts`, and the WebGPU gate removed in `App.tsx`). `src/aef`,
  `src/analysis`, `src/gpu`, `src/onnx`, `public/models` are the example's.
* npm 0.10.0 of `@developmentseed/deck.gl-raster` / `deck.gl-zarr` (+ `morecantile`) has every API
  the example uses, so **nothing is vendored**.
* `src/shared/` are local copies of the few `deck.gl-raster-examples-shared` components used
  (Chakra provider/theme, field, tooltip, range slider, colormap preview, deck overlay, loading
  widget); the DevSeed icons and footer links were dropped.
* From the deployed app (`app/`): see the table in the report; `src/label/{classes,store,keys}.ts`,
  `src/label/label.css`, `src/ui/label-panel.tsx`.
* Models: `public/models/*.onnx`.

## What came from where (step 2)

| feature | source |
|---|---|
| card markup, Wayback card, Earth Engine card | `app/label_app.html` 116-130, 167-213, 245-301 (`src/layers/card.ts`; pixel inspector omitted) |
| card CSS | `app/app.css` 295-479, 827-847, 873-875, 1054-1063, 1104, scoped to `#ctrl-right` (`src/layers/layers.css`) |
| basemaps, EOX years, anchors | `app.js` 2552-2608, 2637-2638 (`src/layers/imagery.ts`) |
| `useMapSource` | `app.js` 3055-3076 |
| Wayback: state, dates, metadata probe, local releases, snapping | `app.js` 3140-3708, `initWayback` 3812-4398 |
| Earth Engine: broker token, presets, layers, tile errors, legend box | `app.js` 5018-6166, `initEE` 6435-6538 |
| Google Earth / Wayback links | `app.js` 2915-2980, 3020-3023 (`src/layers/links.ts`, verbatim) |
| Stable only, the patch strip (`←`/`→`), Change mode, the 2018 + difference features, e-means | step 3 (see above); strip: `app.js` 2330-2411 |
| `V` / `B`, the "On screen" read-out, the pill, `deck-floor`, polygon tool, patch picker, exports | new, in the app's style |

Not ported (and why): the capture-date prefetch and bake (`wbSeed*`, `wbPrefetch*`: no batch), the chip
strip and the pixel inspector (they need `s2Chip` and the batch's evidence), the 5 km footprint / 100 m
scale-box overlays (no batch cell), Space-flicker of the swipe (Space already hides the embedding overlay
here). `Backspace` stays "back to the previous cell" outside polygon drawing, as in the app.

## Drawing tools, Space and the theme

* **Opens in Change mode** (it was Similarity) **on Esri World Imagery** (it was the Carto dark map).
* **Toolbar** (top right of the map, just left of the Map controls card; it follows the two right-hand panels'
  widths through `--rpanel-w` / `--ctrl-w` in `layers/layers.css`): hand, point, polygon, box, paint, in the manner of Earth
  Engine's drawing tools. Exactly one is active; `Esc` returns to the hand. `P` and the panel's *Draw polygon*
  button go through the same state (`setTool` in `App.tsx`), so they cannot disagree with the toolbar.
* **Box tool.** A rectangle starting at 40% of the map's width and height, centred in the free space between the
  panels. Drag an edge or corner to size it, its inside to move it (the wheel still zooms; the map is held
  north-up while it is on). The bar under it says how many 10 m cells and hectares it holds; *Label these cells*
  or `Enter` makes it the selection, and the label panel then assigns its class pair exactly as for a polygon. A
  box *is* a polygon label: a 4-vertex ring through `polygonCells` (same cell rule, `MAX_POLY_CELLS` guard and
  seam clipping), saved by `buildPolygonRecord` as one row with `channel = explore_polygon` and exported in the
  labels CSV, polygons GeoJSON and cells CSV like any polygon.
  **Not done: "only the cells where the current mode's mask is on".** A polygon label stores only its ring and
  derives its cells from it (`cellsOfRecord`), so a filtered subset cannot be stored without a schema change
  (a stored run list per label, its CSV column, and the three exporters reading it), and the mask itself is a
  per-pixel GPU output on the AlphaEarth grid, which would have to be sampled at each UTM cell centre. The
  polygon path has no such filter either, so nothing was mirrored.
* **Paint tool** (the brush, `ui/paint-tool.tsx`). Hold the left button to paint 10 m cells, the right to erase,
  the middle to pan (MapLibre's drag-pan and drag-rotate are off while it is on; the wheel zooms). `Ctrl+=` /
  `Ctrl+-` (or the bar's − / +) step the round brush through 1-81 cells across (stored in `labeller:brush`; the
  browser's own zoom is kept off those keys while the tool is on), `Backspace` undoes a stroke. Cells are on the
  label grid of the first dab's UTM zone (`utmEpsg`, the cell rule `s2Cell` uses), so they are the patch map's
  own pixels. *Label these cells* / `Enter` makes **exactly** the painted cells the selection: a polygon label
  whose ring is their bounding rectangle and whose `cell_mask` is the painted cells, the same record a box drawn
  in Clusters mode saves, so every exporter already reads it. Picked map classes (*Label only these classes*)
  narrow the paint as they narrow a box, and the bar says so; the cluster / classifier / change masks do not (the
  brush is already that choice). The tool stays on, empty, for the next patch; `Esc` ends it and drops anything
  not yet labelled.
* **Cell masks are drawn as images, not polygons** (`label/mask-raster.ts`): the live paint, every saved masked
  label and the selection's mask are RGBA tiles of 128 x 128 cells on the zone's own 10 m lattice, each a
  BitmapLayer between its four exactly projected corners (`meshQuads`, the patch map's block size). They used to be
  one PolygonLayer feature per run of a row, rebuilt and re-tessellated in full on every frame of a stroke and, for
  every saved mask, on every save -- so painting slowed as the paint grew and as labels piled up. Now a dab changes
  a brush's worth of texels and re-uploads its tile only, and a save re-draws only the tiles its label covers
  (`MaskCompositor`, keyed on the immutable record). During a stroke the deck layers go straight to the overlay
  once a frame (`pushDeck`) instead of re-rendering the app; the bar's count follows every 250 ms and at the end
  of the stroke. Undo stores what each stroke changed (`StrokeDelta`), not a copy of the whole paint, and *Clear*
  is an undoable step. Saving serialises only the changed record (`labelsJson`, a per-record JSON cache) and the
  Sheet sync hashes only changed records (`labelRowSig`); the write itself is still synchronous, so a failed one
  is reported at once and another tab sees it at once.
* **The label form waits while a shape is open.** A box, a polygon being drawn, or paint not yet labelled has no
  selection to take classes, so the class, flag, confidence, notes and Save controls are disabled (one
  `<fieldset disabled>`) with a note saying what unlocks them, and the class / flag / confidence keys flash the
  same note instead of editing whatever was selected before.
* **Saved labels are always drawn**: Space does not hide them, only the eye button / `L` does. The eye also hides
  the paint tool's brush strokes and the selection's cell mask (not the brush cursor, which is the tool). They have a dark
  casing under their coloured outline, since they share the model maps' transition colours.
* **Space** hides every layer but the basemap imagery and the saved labels: the embedding overlay, the model map,
  the selection and drawing outlines, Wayback and its swipe, Earth Engine and its legend, place
  labels and the V/B pill. A pill at the bottom says `layers hidden - Space`. A second Space (or a click on the
  pill) restores exactly what was on. A Space *held* for 450 ms or more is a peek, which keeps the old
  hold-to-hide behaviour: the layers return on release. It follows `keys.ts` precedence: not in a text field, not
  while a Tab-focused button/checkbox/strip dot owns Space, not while help is open. Nothing else was bound to
  Space in the labeller (the help overlay's "Space" is the strip dot's own key).
* **Theme.** The *Dark* / *Light* button in the left panel's header; stored in `localStorage`
  (`recover-labels:theme`, the deployed app's key), light by default, the OS preference is not followed (as the
  app). `label.css` now carries the whole of `app/app.css`'s dark token block; `theme/theme.ts` is
  `applyTheme` from `app.js` plus the `dark` class Chakra's own controls key off. It applies to all three
  panels, the toolbar, the box bar and the notices.
* **Left panel ("Maps & tools").** Same card as the right ones, in the order of the work. **Model maps** first:
  the folder chooser (connect, quick selects, other folders; folded into *Open more maps* once a map is open),
  then Country maps, the patch maps, Display with the one legend, and *Label only these classes*. Then
  **Labelling tools**, open, with the tool picker (RGB, Similarity, Clusters, Classifier, Change) always shown
  at its top and the overlay switch in its header (the same switch as Map controls' checkbox, kept in step both
  ways; choosing a tool other than RGB switches the overlay on): then *<Tool>* settings, Location & year, Result
  display (colormap, result opacity, embeddings underneath), Engine & diagnostics (collapsed) and the data
  source. (It was briefly an *AlphaEarth embeddings* group closed until the overlay was on, which hid the
  tools.) Each slider/select/checkbox is a row with its own label and its current
  value; open/closed is remembered per section.
* **Loading pill.** One indicator at the foot of the map (`ui/loading-pill.tsx`): a spinner and what is loading,
  e.g. *Loading AlphaEarth embeddings, Wayback imagery…*, shown after 300 ms of continuous loading so a quick pan
  does not flicker it. It reads the MapLibre sources with a visible layer that still have tiles in flight (basemap,
  Wayback, Earth Engine, country maps), the deck layers that are not loaded (embeddings, patch map; reported by the
  UI-less `LoadWatch` widget, which replaced deck.gl's LoadingWidget that sat under the label panel), and the app's
  own work (a model pass, a patch or its probabilities, a class-mask read). No pill while something is still
  wrong means it is stuck, not loading.
* **What a shape will label is yellow** (the selection's yellow, `What a shape labels, in yellow` in Result
  display, on by default): in Clusters the picked clusters (others faded, `gpu/cluster-overlay.ts`
  `highlightMask`), in Classifier and Change every pixel at or above the threshold (`gpu/value-overlay.ts`
  `highlight`; untick to see the colormap), and with *Label only these classes* the picked map classes on the patch
  map and the country maps (others faded; `RenderOpts.hi` / `MosaicOpts.hi`). Similarity labels nothing, so it
  keeps its colormap. The drawn shape's own mask is yellow as before.
  **The tool yellow is drawn on the label grid** (`analysis/label-preview.ts`), not on the embedding overlay's pixels.
  The AlphaEarth mosaic (source.coop `tge-labs/aef-mosaic`) is **EPSG:4326 at 0.0000898°**, a resample of the UTM
  originals: its pixels are ~10 m tall but cos(lat) × 10 m wide (5 m at 60° N) and on no UTM grid, so they can never
  line up with a 10 m class-map cell. The preview tests every 10 m UTM cell in view (the zone of the view centre, as
  a shape drawn there uses) at its centre's mosaic pixel against the output the overlay draws
  (`TileAnalysis.outputOf`), which is how `modelMask` decides a shape's cells, and draws the result through the
  patch map's mesh; the overlay's own pixels are then only faded. Measured: every yellow edge within 1 screen px of
  a UTM cell edge at 57 px per cell; ~0.4 s to rebuild a zoom-15 view. Zoomed out past 1.5 M cells in view it falls
  back to the overlay's own yellow (a cell is then about one screen pixel).
* **Panel sizes follow the screen.** The three panels' widths are one set of tokens in `layers/layers.css`
  (`--lpanel-w`, `--rpanel-w`, `--ctrl-w`), each a share of the window: 360 / 380 / 300 px at 1600 px and wider,
  shrinking below that (307 / 324 / 256 on a 1366 px laptop) to floors that keep the three class buttons in a row.
  The toolbar, the year pill and the swipe's date labels are placed off the same tokens. On a laptop screen
  (`max-width: 1480px` or `max-height: 820px`, the same breakpoint in `layers.css`, `control-panel.css`,
  `label.css` and `imagery.ts` `COMPACT_MQ`) titles, type and padding are tighter and Map controls starts with
  its sections folded (once a section is opened or closed, that choice is remembered). The left panel folded to
  its header is only as wide as the header.
