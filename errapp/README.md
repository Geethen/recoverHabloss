# errapp

Patch error-marking app; see `SPEC.md`. M0 = `server/` (local GPU tile server), M1 = `web/` (viewer), M2 = marking, export and the `--cells` sampler path (also in `web/`; see *Marking* below).

## Run it

One-off setup. `node_modules` lives **outside the repo** (`/data` is CIFS: no symlinks, slow), in
`~/.cache/errapp-node/` (override with `ERRAPP_NODE_ROOT` / `ERRAPP_NODE_MODULES`):

```bash
errapp/web/setup.sh            # npm install there, clears the npm cache, prints the size (~190 MB)
```

Each session, two terminals, from the repo root:

```bash
# 1. the tile server (geo env; first start fits and persists W1ac25, ~30 s)
ERRAPP_LOCAL=/var/tmp/errapp /home/geethen.singh/.pixi/envs/geo/bin/python -m errapp.server.app --port 8765

# 2. the viewer; /api is proxied to the server, so there is no CORS
cd errapp/web && npm run dev                       # http://localhost:5173
#   other server port:  ERRAPP_PORT=9000 npm run dev   (or ERRAPP_API=http://host:port)
#   production build:   npm run build && npm run preview   (also proxies /api)
#   type check:         npm run typecheck
```

Open e.g. `http://localhost:5173/?tile=32612_418080_3686400_r7_c6&z=15&read=9` (a cov_p0026 tile).
Press `?` in the app for the keys. The URL carries `tile`, `z`, `read` (`9|4`), and also `img`
(`osm|eox2018|eox2024`) and `c` (centre `lon,lat`) so a pan is restored too.

Geometry test (node + pyproj, no server): `python -m pytest tests/test_errapp_geo.py -q -s`.
Viewer test (needs the GPU server or a running one on :8765, node_modules, Chromium and network):
`python -m pytest tests/test_errapp_web.py -q -s` (screenshots to `$ERRAPP_SHOTS`).

Bare imports from `errapp/web/src` resolve from the external node_modules through one plugin in `vite.config.mjs`, so a new package needs only `package.json` + `setup.sh`.

Notes: TypeScript 7 is used (`tsc` = the native compiler); `tsconfig.json` has the absolute
`~/.cache/errapp-node/node_modules` path in `paths` because the config cannot read an environment
variable. Edit it if the home directory differs.

## Marking (M2)

Marks live on the **active tile only** (z >= 14, model loaded); a mark never spans two tiles, and every tool ends as a set of
10 m cells on that tile's UTM lattice. Press `?` in the app for the keys.

| key | |
| --- | --- |
| `V` / `L` / `B` | select (pan, click a mark to select it) / polygon / brush |
| polygon | click vertices; `Enter` or double-click closes; `Backspace` drops the last vertex; `Esc` cancels. The cells are those whose centres lie inside, computed in the tile's UTM grid (even-odd) |
| brush | drag paints (`[` / `]` = radius 0-3 cells: 1, 9, 21, 37 cells); `Enter` finishes; with a mark selected, **Shift-drag adds** to it and **Alt-drag erases** from it. The draw modes never pan the map |
| picker | closing a draft opens it: the nine classes in `/legend` code order, keys `1`-`9`, `Enter` = the highlighted one (the last label used), `Esc` back to the draft. No label, no mark |
| `Delete` | delete the selected mark |
| `Ctrl+Z` / `Ctrl+Shift+Z` | undo / redo (per tile, in memory for the session; inside a draft: last vertex / last stroke) |
| `Ctrl+S` | export all three files |

Per cell, at creation, from the decoded tile: the model's nine-class code, four-class code and posterior x 250 (nine
values), and `error_type` from the nine-class code against the label (`src/error_types.py` = `web/src/errorTypes.ts`):
`correct`; `false_change` (model change, truth stable); `missed_change`; `wrong_stable_class` (both stable, differ:
`Artificial -> Artificial` read as `Cropland -> Cropland`); `wrong_change_type`. A mark shows the majority of its cells and
a dropdown to override it. Cells with no model output (255) are left out of a mark. Marks are stored in **IndexedDB**
(survive a reload; the browser's origin, so `localhost:5173` and a preview port hold separate stores); the queue shows a
per-tile mark count.

**Export** (buttons or `Ctrl+S`; all tiles in the store):

- `errapp_cells_<stamp>.csv`, one row per marked cell. Columns: `mark_id, tile_id, patch_id, epsg, col, row, x, y` (UTM cell
  centre), `lon, lat, label, model9, model4` (codes), `p9_0 .. p9_8` (posterior x 250, in `/legend` code order),
  `error_type, mark_error_type` (the majority), `mark_error_type_override`, `tool, created_at, model, model_sha256, precision`,
  and, to make the file self-describing, `label_code, model9_name, model4_name`.
- `errapp_polygons_<stamp>.geojson` (EPSG:4326): per mark, the exact union outline of its cells (dissolved in UTM, then
  projected; long edges densified), with the mark-level fields, counts per error type and the legend.
- `errapp_review_<stamp>.json`: per-tile status (including `done` tiles with no marks), the legend, the model, and a mark summary.

**Import** (`import...`, several files at once): a cells CSV restores marks (cells, snapshots, label, override), merging by
`mark_id` (added or replaced is reported); a review JSON restores tile statuses; a polygons GeoJSON carries outlines only,
so it is recognised and adds nothing (the CSV is the source of the marks). Export, import, export is the identity.

**To training rows**: the cells file goes straight to the sampler, no `--tif`:

```bash
/home/geethen.singh/.pixi/envs/geo/bin/python src/build_hard_negatives.py \
    --cells errapp_cells_20261125-143000.csv --aoi cov_p0026     # --poly-cell 20 --seed 0 --keep-correct
```

It thins per mark by `--poly-cell` m on the UTM x/y (the polygon path's keyed-random rule and seed handling), keeps only
`error_type != correct` (a mark with an override is judged by the override), and writes the same points CSV, AlphaEarth
read and parquet as the polygon path. The `--tif` and `--polygons` paths are untouched.

Tests: `tests/test_errapp_marks.py` (node: JS == Python error types on all 81 pairs, polygon cells vs shapely, outlines vs
shapely union, CSV/GeoJSON vs pyproj), `tests/test_build_hard_negatives_cells.py`, and `tests/test_errapp_marking.py` (the
browser round trip on cached tiles). Run the browser ones with `ERRAPP_NO_PREFETCH=1 ERRAPP_BATCH=50000
ERRAPP_TEST_PORT=<a free port, not the one your server uses>` (and `ERRAPP_WEB=` to test another copy of `web/`).
