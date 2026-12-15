# inferenceengine

## 1. What it is

A streaming inference engine for the deployed model `s2off_centre_m3s3_bf`
(5-seed ensemble, AlphaEarth-only; Sentinel-2 is never read). It pulls
AlphaEarth 2018/2024 embeddings from Source Cooperative window by window,
runs the ensemble on the GPU and writes the class maps as it goes. Output is
pixel-identical to `src/infer_s2.py` (same model, same seed block, same
arithmetic), and memory does not grow with AOI size.

## 2. Quick start

Use the geo env. The project `.venv` is empty and `uv run` fails.

```bash
PY=/home/geethen.singh/.pixi/envs/geo/bin/python
cd /data/P-Prosjekter2/155069_habloss/Geethen/recoverHabloss

# stream Oslo (default mode: stream, default reader: ranges)
$PY -m inferenceengine --aoi oslo

# download mode: fetch the patch to local int8 GeoTIFFs, then infer from disk
$PY -m inferenceengine --aoi oslo --mode download

# custom bbox (lon/lat)
$PY -m inferenceengine --aoi west,south,east,north

# several AOIs in one process: one model load, shared reader and caches
$PY -m inferenceengine --aoi oslo oslo_x6

# pixel agreement of two runs (same grid required)
$PY -m inferenceengine.compare REF_DIR CAND_DIR [--stem oslo]

# benchmarks
$PY -m inferenceengine.bench --aoi oslo --repeats 3
$PY -m inferenceengine.bench_fetch
$PY -m inferenceengine.bench_gpu --aoi oslo_x6 --repeats 3   # GPU step only, data in RAM
$PY -m inferenceengine.bench_sweep --help                    # throughput/resource sweeps

# tests (offline)
$PY -m pytest tests/test_inferenceengine_*.py -q
```

Other CLI flags: `--reader {ranges,async_tiff,gdal}`, `--prefetch` (default 16
windows in flight), `--concurrency` (default 128), `--seeds` (5),
`--sub-batch`, `--output-dir`, `--patch-dir`; caches (all under
`~/.cache/inferenceengine`, `''` disables one): `--layout-cache` (COG headers),
`--lookup-cache` (bbox -> tiles), `--block-cache` + `--block-cache-gb`
(compressed source blocks, LRU, default 20 GB); `--tf32` (approximate, off);
`--fp16` (approximate, off: BatchNorm folded, fp16 GEMMs, see v5);
`--no-cog` (v11: write the v10 layout, plain tiled GTiff + appended overviews,
instead of Cloud-Optimised GeoTIFFs; not a resume setting).

Outputs go to `<output-dir>/engine_<timestamp>/`, plus a run record `.json`:

- `*_merged2.tif`: four-transition map, the read for **whether** change occurred.
- `*_coarse3.tif`: nine-transition map, answers **what kind**.
- `*_change.tif`: change map.
- each with a `.qml` sidecar.
- since v11 every raster is a true COG (ZSTD, 512 blocks, overviews 2-32).

Class codes follow the *sorted* class list, not palette order. Read the
code-to-label mapping from the `.qml`.

Named AOIs come from `infer_cities.CITY_AOIS` plus `aois.py` (`oslo_x6`, a
~41 km square in the same source tile as Oslo, for memory-scaling tests).

## 2b. The nature4 backend (`--model nature4`, 2026-12-07)

Serves an `infer_nature4.py` ensemble (three members x seeds, class-wise
weights, chain-rule nine-class read, optional stable-only sharpen) instead of
the deployed `s2off` model. The ensemble is the file written by
`infer_nature4.py --save-ensemble DIR`; the engine never fits.

```bash
NATURE4_DEF=crib $PY src/extpools_lab.py --map XPc2 -- --seeds 5 --nine --sharpen 1.0 \
    --aois oslo --save-ensemble data/models/nature4_XPc2_s0          # once
NATURE4_DEF=crib $PY -m inferenceengine --model nature4 \
    --ensemble-dir data/models/nature4_XPc2_s0 --aoi oslo            # exact
NATURE4_DEF=crib $PY -m inferenceengine --model nature4 --ensemble-dir ... \
    --tiles @keys.txt --layout zone --output-dir OUT                 # region run
```

Outputs: `*_merged2.tif` is the **four-class** map (codes in `LEVEL` order:
loss, gain, stable, other -- read the `.qml`), `*_coarse3.tif` the nine-class
map, `*_change.tif` loss/gain, and with `--sharpen A` (default off since v14)
`*_merged2_sharp.tif` / `*_coarse3_sharp.tif`. The stem carries the arm and
the first 8 hex of the ensemble's payload hash (`nature4_XPc2_3d32d7cb`).

**Parity (Oslo, 2.95 Mpx) against `infer_nature4.py`:** nine-class, both
sharp maps identical; four-class 1 px differs (float summation order).

**Throughput, DC-12Q, steady state:** fp32 0.66 Mpx/s (compute-bound; the
two siamese members are 80% of it), TF32 1.01, **fp16 1.69** (`--fp16`:
autocast GEMMs, fp32 softmax and composition, per-model fp32 recompute if
anything is non-finite). On Oslo fp16 moves 91 four-class px of 2.95 M,
change IoU 0.9997 (TF32 61 px / 0.9998; bf16 673 px / 0.9973). Sub-batch is
capped at 32k: 16k-131k run at the same rate, 32k peaks at 1.0 GB.

Review fixes (agy + codex, 2026-12-07): trunks keep their last forward's
activations (`last_h`, `last_z18`, ... -- 3 GB per siamese model at 262k
rows); they are dropped after every forward (peak 9.4 -> 1.0 GB). All 15
models share one standardisation, checked at load and computed once per
sub-batch. Features are built inside the OOM-retry loop. Tile resume identity
now includes `sharpen` and `model_sha256`, `seeds` come from the manifest,
and provenance hashes the nature4 source closure. Not taken: codex's "siamese
members cannot load / standardise wrongly" (refuted: every member passes the
frame-path parity check on real pixels and Oslo matches); agy's palette loss
(refuted: all five COGs carry their palette).

**Mosaic speed and `--probs` (2026-12-11).** `--mosaic` no longer runs one
`gdalwarp -cutline` per product (that re-rasterised the boundary densified to 1 px,
single-threaded, per zone and product: ~1,100 s each whatever the size, ~3 h for 22).
`blockmosaic.py` computes the geometry once per output block and writes all layers in
windowed passes: Norway, 22 products, 948 s in total including COGs and the CIFS copy.
Against `gdalwarp -et 0`: 26 of 345 M px differ; the old default (`-et 0.125`) differed
on 0.02 %. `--model nature4 --probs` writes uint8 percent, one COG per class in the
mosaic plus a `.vrt` stack. A 4-band byte GTiff needs `photometric=MINISBLACK, alpha=NO`,
or the fourth class is warped as a transparency mask.

**Tile seams (fixed 2026-12-08 by `--mosaic`).** In `--tiles` mode the 5x5
sharpen sees each tile alone, so a tile's own `*_sharp` differs from a
whole-region decode in a 2-px band along its edges (plain maps are pixel-wise
and unaffected). Each tile therefore also publishes `*_margin_edge.tif` (the
exact float32 margin on its outer 4 px, NaN inside, ~200 KB), and the mosaic
re-decodes every tile's outer 2 px with the neighbouring tile's margin. The
joined `*_4class.tif`/`*_9class.tif` equal a decode of the whole region as one
raster, except within 2 px of the region's outer edge
(`tests/test_inferenceengine_mosaic.py`). The per-tile `*_sharp.tif` files keep
their seams; read the mosaic. Tiles written before this change have no edge band
and keep their seams in the mosaic (`<name>_mosaic.json` counts them).

## 2c. Country runs: boundary file in, one file per product out (2026-12-08)

```bash
P=/home/geethen.singh/.pixi/envs/geo/bin/python
$P -m inferenceengine --model nature4 --ensemble-dir data/models/nature4_XPc2_s0 --fp16 \
    --tiles norge_kommuner.geojson --region-layer Kommune \
    --output-dir /home/geethen.singh/inference/engine_norway_XPc2 --mosaic norway_XPc2
# rebuild only the mosaic from finished tiles (no model, no inference):
$P -m inferenceengine ... --tiles norge_kommuner.geojson --region-layer Kommune --mosaic norway_XPc2 --mosaic-only
# or directly:  $P -m inferenceengine.mosaic OUT_DIR --name N [--clip F [--clip-layer L] | --bbox w,s,e,n]
```

- **`--tiles <boundary file>`** (`.gpkg/.geojson/.shp/.fgb/.parquet`): every 2018
  tile whose index footprint intersects the union of its polygons. Norway: 134
  tiles, against 349 for its bounding box (the rest is Sweden, Finland and sea).
  A multi-layer file needs `--region-layer`; a layer of lines is refused rather
  than read as an empty region (the default layer of `norge_kommuner.geojson` is
  the border lines).
- **`--mosaic NAME`**: after the run (all tiles ok), `mosaic.py` joins the tiles
  into `OUTPUT_DIR/mosaic/NAME_{4class,9class,4class_unsharpened,9class_unsharpened,change_gate}.tif`
  (`4class` = `merged2`, `9class` = `coarse3`; the sharpened layers when present).
  Each is a COG at 10 m on one CRS (`--mosaic-crs`, default the UTM zone with
  the most tiles), nearest-neighbour, cut to the boundary (simplified by 5 m)
  or to the bbox; the target zone is warped last so its pixels are the model's
  own where zones overlap. `.qml` beside each, and `NAME_mosaic.json` with the
  inputs, the seam repair and the class counts. Norway: ~1 h for five products.
- **Refusals** (review, agy + codex): `--mosaic` needs every requested tile
  finished under the run's config (no silent holes), is refused with
  `--retry-failed` (it would join only the retried tiles) and `--shard-part`;
  a run where some tiles lack a layer (e.g. half sharpened) stops instead of
  degrading; a non-metre `--mosaic-crs`, or > 8 UTM zones without one, is
  refused. VRTs, seam patches and the warp's staging live on local disk
  (`~/.cache/inferenceengine/mosaic_work/<name>.<pid>.<uuid>`); only finished
  COGs are copied to the destination (unique `.part`, then rename). Both
  reviewers checked the seam arithmetic and found it correct; agy also checked
  the global index: 0 within-zone overlaps, every 2018 tile on the 10 m grid,
  in all 120 zones.
- **No more `ERROR 1 ... PhotometricInterpretation`**: the palette is set when
  a class file is created (libtiff fixes the tag at the first write), not at
  close. It came from every writer, deployed model included; it was harmless.

## 2d. One pass, straight into the country map (`inferenceengine.country`, 2026-12-11)

Use this for a country or region with the nature4 ensemble when you do not need
sharpened maps. It replaces `--tiles ... --mosaic` there: no tile files, no mosaic
stage, no COG conversion.

```bash
NATURE4_DEF=crib $P -m inferenceengine.country --region norway.gpkg --crs EPSG:32633 \
    --ensemble-dir data/models/nature4_XPc2rNo_c2_s0 --conformal CP.pkl --probs \
    --name norway_XPc2rNo_c2 --output-dir data/inference/engine_norway_XPc2rNo_c2
```

How it works (design checked with agy, code reviewed by agy and codex):

- **Output grid first.** Each 1024 px window inside the boundary finds its source
  pixels (`blockmosaic`'s geometry), reads the AlphaEarth blocks holding them once,
  and runs the network once. Nothing is inferred outside the boundary or twice where
  UTM zones overlap. A second zone is fetched only for pixels the first leaves empty.
- **`fastnature4`.** BatchNorm folded, half-precision weights cast once, LAC sets and
  percentages made on the GPU. Checked against the fp32 ensemble on the region's own
  pixels at every start. `torch.compile` added nothing.
- **`cogpack`.** Each window is compressed once, directly into the final COG's tiles
  and overviews. The end step writes a header and copies bytes. GDAL's COG driver,
  used first, needed > 15 min for Norway's 23 layers because it re-reads and
  recompresses everything.
- **Resume.** Strips of 8192 rows are journalled; run the same command again after a
  crash. Each journal records its files' sizes; a strip with a missing or short file
  is inferred again at the start of the resume, not found out at the final assembly. Strips stay on local disk if they fit, otherwise they move to the output
  folder as each one closes.

- **GPU memory.** A CUDA out-of-memory halves the sub-batch (floor 8192) and repeats the
  window; `infer.oom_backoffs` in the run record counts them. Checked with a 0.7 GB cap
  on a 3.7 Mpx box: one halving, 38 four-class px differ (half-precision rounding).
- **Leave the sea out.** The model runs on everything inside `--region`. For Norway use
  `data/external/norway_boundary/norway_land500m.gpkg` (land + 500 m, see its README).

Same map as the tile route: identical coverage; class codes differ on 4-8 pixels per
million (half-precision rounding). Where a pixel centre falls exactly on a source
cell border (within 1e-5 px) either neighbour may be taken.

Norway (134 tiles, 4.2 Gpx, 22 layers with probabilities), measured 2026-12-11:

| | tiles + `--mosaic` | `country` |
|---|---|---|
| inference | 80-90 min | 29.6 min (2.37 Mpx/s, 271 GB read) |
| joining, COGs | 16 min | 4.7 min (strips read from and written to the network drive) |
| **total** | **~100 min** | **34.5 min** |

All 22 layers against the tile route: same valid pixels, class codes differ on < 4 per
million, percentages by at most 1 point (one pixel excepted). RAM ~25 GB. The GPU is
now the limit (~90 % busy; 2.8 Mpx/s on its own); the network ran at ~150 MB/s.

## 2e. The fast tile engine: `--tiles` for a global run (2026-12-11)

With `--model nature4`, half precision (now its default) and no `--sharpen` (now its
default too), `--tiles` runs the same code as `country`: `fastnature4`, `cogpack`, no
pixels outside the boundary. Use it for the global run; use `country` to check a model on
one region first. The log says `engine: fast`, or `engine: standard (reason)` when an
option needs the old path: `--sharpen`, `--no-fp16`, `--no-cog`, `--probs` with a codec
other than zstd, conformal sets that are not LAC, the deployed model.

```bash
# a country: the boundary file picks the tiles and is the clip
NATURE4_DEF=crib $PY -m inferenceengine --model nature4 --ensemble-dir ENS --conformal CP.pkl --probs \
    --tiles norway.gpkg --own-zone --output-dir OUT --mosaic norway --mosaic-crs EPSG:32633

# all land, in chunks of 200 tiles, resumable (run it again to continue); with TILES=all
# the script adds --clip <pinned OSM land> --clip-buffer 2000 --own-zone itself (v14)
NATURE4_DEF=crib inferenceengine/global_run.sh OUT all 1 200 -- --model nature4 \
    --ensemble-dir ENS --conformal CP.pkl --probs
```

- **`--clip auto|none|FILE`**, `--clip-buffer M`: the model runs only inside these
  polygons plus M metres (30). `auto` is the `--tiles` boundary file. A tile with nothing
  inside gets the record `empty_no_overlap`. The clip's hash is part of the resume
  settings, so clipped and whole tiles cannot be mixed in one output folder.
- **`--own-zone`**: each tile runs only in its own UTM zone's 6 degrees (+30 m).
  Neighbouring zones' tiles overlap; without this those pixels are inferred twice.
- **How** (`fasttiles.py`): windows go pick -> GPU -> collect -> write on separate
  threads. Failure isolation, records, staging and retries are `run_tiles`' own, unchanged.
- **Mosaic.** `--mosaic` packs each layer straight into its COG (`cogpack`); GDAL's COG
  conversion is gone, for sharpened runs too. Layers are joined in as many passes as the
  free local disk needs.
- **Found by the Norway run:** the share answers size 0 for about 1 in 5,000 files just
  renamed. Records now hold the size of the local file, every copy is checked against it,
  and a resume reruns a tile whose file is short.
- **Found in review (agy, codex):** a share error while writing a record or a failure log
  could lose a tile silently or stop the worker; it now fails that tile, which is retried.
  If the fast forward does not match the fp32 ensemble the run stops (exit 4).

Norway, 134 tiles, 4.2 Gpx, 22 layers, GPU not shared:

| | old `--tiles` | fast `--tiles` | `country` |
|---|---|---|---|
| inference | 80-90 min | 31 min (2.24 Mpx/s) | 29.6 min |
| mosaic / files | 16 min | 7.9 min | 4.7 min |
| **total** | **~100 min** | **39 min** | **34.5 min** |

Against the verified Norway map: class codes differ on about 4 pixels per million (half
precision), and 12 of 4.2 billion pixels are nodata that were not before. Those 12 lie
inside their own zone, where that zone's source tile has no data but the neighbour's has.

All land within 500 m (OSM, 60 S to 84 N): 31,373 tiles to open, ~1,370 Gpx to run (from a
sample of 300), so about 7 days on this GPU at this rate. Tests:
`tests/test_inferenceengine_fasttiles.py`.

## 3. How it works

```
index + header -> window plan -> fetch (obstore ranges, shared limiter)
  -> queue (prefetch) -> GPU thread:
       int8 -> LUT dequant -> features -> 5 towers -> mean -> argmax
  -> windowed writer
```

- `grid.py`: window plan. The AOI grid is the deployed `aoi_geobox` (UTM zone,
  10 m lattice, north-up). A window is the AOI's intersection with one 1024²
  source block. Pure slicing, no reprojection; raises `NotAligned` otherwise.
- `readers.py`: block readers returning `(64, h, w)` raw int8.
  `RangeReader` (default; obstore ranges, one per band-plane, or merged per
  sparse block row since v12, zstd via
  imagecodecs, on-disk header cache), `AsyncTiffReader` (`fetch_tile`),
  `GdalReader` (/vsis3/), `LocalReader` (local patch).
- `engine.py`: `resolve` (index query, geobox, plan), `SharedBlocks`
  (reference-counted so a block is fetched once even when the two years'
  grids disagree), `fetch_window`, `stream` (bounded prefetch queue; at most
  `prefetch` windows in flight), `gpu_sink` (worker thread, torch releases
  the GIL), `run_stream`.
- `model.py`: `load_deployed` goes through `infer_s2.fit_models`, so it is the
  deployed model, not a copy. `DeployedEnsemble` does dequant by the
  256-entry `aef_loader` LUT on GPU, builds the diff block and column order as
  `infer_s2` does, averages members in float64, then arg-max. Only uint8 class
  codes return to the host.
- `writer.py`: `ClassMapWriter`, paletted uint8 + overviews + `.qml`, using the
  deployed writer's palettes, written in place window by window.
- `download.py`: fetches the AOI patch as raw int8, 64 bands stored one by one
  with a predictor (v13), north-up, -128 kept; a second run on the same AOI skips the network.
- `tiles.py`: the tile-sharded persistent worker (`--tiles`), v6; per-tile
  failure isolation, status records, failure log, staging + publish, v9.
- `pairing.py`: exact 2018 -> 2024 tile pairing from the index's UTM columns.
- `provenance.py`: code / model / index / machine fingerprint for every record.
- `global_run.sh`: the GNU parallel driver for a global run (v9).
- `aois.py`: extra benchmark AOIs; `run_reference` runs `infer_s2.py`.
- `compare.py`: exact pixel agreement. Exact equality is the bar for this fp32
  engine; for any approximate variant read change-class IoU against the ~0.84
  seed self-IoU floor.
- `bench.py`, `bench_fetch.py`: end-to-end and fetch-layer benchmarks.
- `__main__.py`: the CLI.

## 4. Source data facts that drive the design

- 8192² x 64-band int8 COGs, zstd, **planar** (band-interleaved), 1024² blocks.
- One band-plane of a block is ~0.62 MB compressed, so a block is ~40 MB.
- **South-up**: GDAL reads the transform with `e = +10` (ModelTransformation).
- Nodata is -128.
- A band's blocks are contiguous, row-major, each with an 8-byte leader.
- The 64 planes of one block sit ~35 MB apart, so a block is 64 separate
  ranges, which is what the reader issues.

## 5. Results

### v14 (2026-12-15): `--compile`, a folded and compiled nature4 forward (default on); land + 2 km

`--compile` (both `country` and `--tiles`) gives `FastNature4` a second forward:
every affine step in front of a Linear is folded into it in float64 -- the
standardisation into each first layer, the diff block `b - a` into the two
dates (the flat net takes 128 columns, not 192), the mixer's `d = eb - ea` into
its `ea`/`eb` columns -- and the whole posterior goes through `torch.compile`.
Exact algebra; only fp16 rounding differs. It still passes the start-up
`check()` against the fp32 ensemble (0.00035 on Oslo, limit 0.02).

| 15 tiles near Oslo (XPc2rNo_c2 + LAC, network on) | plain | `--compile` |
|---|---|---|
| GPU per full tile (median) | 26.5 s | 22.7 s (1.17x) |
| full tile end to end | 38.7 s | 33.5 s (1.16x) |
| wall, 15 tiles (incl. ~25 s compiling) | 290 s | 263 s |

Against the plain run, per million pixels: four-class 7.5, nine-class 7.1,
change 1.4, LAC sets 19/86/89 (bin/four/nine). That is inside fp16's own
distance from fp32: on Oslo's 2.95 M px plain-vs-fp32 is 52/90 class and
281/828/661 set pixels, compiled-vs-fp32 70/73 and 302/838/669.

- **On by default** in `--tiles`, `country` and `globe.py run` (which passes it to
  `country`); `--no-compile` turns it off. A compiled output records `compile: true`
  (tile records, `country`'s run id, `globe`'s block marker) and a resume refuses to
  mix it with a plain one -- continue an output made before v14 with `--no-compile`.
- **Sea**: `globe.py`'s land buffer is 2 km (was 500 m, which cut real South African
  coast), and `global_run.sh` with TILES=all and nature4 clips to the pinned OSM land
  + 2 km, own zone only, unless `--clip` is given. `--clip-buffer` itself stays 30 m:
  it is also the pad around country boundary files, where 2 km spills over borders.
  A plan made before v14 has 500 m regions: re-plan (a new plan is a new output dir).
- Sub-batches are padded to a multiple of 16,384 **and made contiguous**: a
  column slice keeps its parent's row stride, which differs per window, and
  `dynamic=False` recompiled on every one (34 recompiles on 15 tiles, then the
  limit and eager). Four graphs now, three recompiles.
- Not bit-identical to the plain path, so do not mix the two in one run.
- Measured and not taken (Oslo, against fp32): fp8 `_scaled_mm` on `enc[1]`
  +11% for 8x the flips (and with fp16 output it returns garbage on sm_120 --
  use bf16 out); cuBLASLt GELU epilogue +17% but tanh-approximate GELU, 2x the
  flips; three CUDA streams, slower; sub-batch 32k/131k, slower; a cascade
  (3 of 15 nets screen, 15% routed: class maps identical, 3.1x) cannot keep
  LAC sets, whose thresholds (0.015-0.26) sit near some probability in almost
  every pixel. Folding without compile is slower than the plain path.

### v13 (2026-12-11): one decode task per block, merged requests in `country`, smaller patches

Came out of a second look at rumi (v7): rumi itself still cannot read the source
COGs, but three of its habits transfer. No pixel changes in any of them.

- **One decode task per block** (`RangeReader._decode_block`), not one per plane.
  The 64 hand-offs a block took Python's GIL from the thread feeding the GPU.
- **`country` merges sparse block rows** as `--tiles` has since v12. The logic is
  now `engine.RowGroups`, used by both `SharedBlocks` and `country.Blocks`. Only
  blocks of a window's first zone join a row (a fallback-zone block may never be
  needed), a planned block that is never read releases its row, and a retried
  block fetches itself, not the row. `--no-coalesce` turns it off; the run record
  has `requests`, `coalesced_rows` and `row_failures`.
- **Download mode** writes band-interleaved with predictor 2 and reads with at
  most 8 threads instead of `--concurrency`. Patches written before are still
  read; delete them to get the new layout.

Old against new, alternating, all output rasters identical:

| | old | new |
|---|---|---|
| `country`, sparse coast, 115 Mpx, 22 layers | 62.9 / 60.7 / 62.7 s | 58.4 / 56.5 / 59.0 s |
| `country`, dense inland, 103 Mpx, 22 layers | 43.4 / 44.2 / 45.5 s | 41.9 / 43.6 / 42.5 s |
| fetch + decode only, oslo_x6, blocks in RAM (median of 6) | 1.32 s | 1.16 s |
| fetch + decode only, oslo_x6, network (median of 10) | 9.8 s | 10.0 s (tie: runs spread 7.6-12.4) |
| download mode, oslo_x6: patch on disk | 2.10 GB | 1.24 GB |
| download mode, oslo_x6: summed read time, warm | 20.9-22.5 s | 7.7-8.4 s |

A warm download-mode run still takes 7-8 s either way: model load and the GPU step
set it. Streaming the deployed model is bound by the network and does not change.
Tests: `tests/test_inferenceengine_v13.py`.

### v12 (2026-12-09): row coalescing -- fewer requests on sparse tiles

Idea from reading FTW's global inference (`fieldsoftheworld/ftw-global-data-catalog`,
`pipeline/inference/stream.py`: one whole-object GET per band COG, "3x faster than
/vsicurl range reads"), reviewed by agy (Gemini 4 Neon). FTW's form does not transfer:
our COGs put the overviews first, and the base is only 67-76% of the object.

**The cost it removes.** Per-plane reads are 64 ranges a block, 4,096 a tile-year,
whatever the bytes: at 128 in flight from Norway that is a ~7 s latency floor
(t ≈ max(7 s, size / 300 MB/s)). 38% of 2018 tiles are under 2 GB, 14% under 400 MB
(5,847 tiffs, 14 zones). Fetch only, medians of 3:

| tile-year (32N) | per-plane ranges | 8 MiB chunks @32 | 32 MiB @128 |
|---|---|---|---|
| 3.8 MB | 4,096 req, 7.2 s | 1 req, 0.4-1.6 s | - |
| 89 MB | 4,096 req, 7.5 s | 0.7-1.6 s (one 32 s) | 2.3 s |
| 400 MB | 4,096 req, 8.0 s | 4.6-9 s (one 32 s) | 3.7 s |
| 3.4 GB | 4,096 req, 11.0 s (305 MB/s) | 10.7 s | 33 s |

Ranges of 8-32 MiB stalled for ~30 s (the request timeout) a few times in every
arm. Hedging fixed that, but at a 2 s trigger it re-sent every range of the 400 MB
tile. Hence a **small cap**, as v8 measured (1 MiB: sparse 7.8 → 1.9 s, dense flat;
4 MiB slowed dense to 12 s).

**What changed.** `SharedBlocks` groups the planned blocks of each (object, block
row) and asks `RangeReader.row_group` for them once: the planes, which sit 8 bytes
apart within a band's row, merge into ranges of at most `COALESCE_CAP` = 2 MiB
(gap ≤ 16 B, so an unplanned block is never fetched), under the same ETag
`If-Match`. Each block then decodes its own slices and is verified exactly as
before. A row whose planned planes exceed `COALESCE_ROW_MAX` = 128 MiB (dense) is
declined and keeps the per-plane path. That also bounds the compressed bytes a
live row holds; a row is dropped after its last planned use. A failed row fetch
is not an error: its blocks fall back to their own per-plane reads, and a retry
attempt always does, so a republished object still fails as `SourceChangedError`.
Cached blocks are left out of the row. Also: request timeout 60 → 30 s (no range
exceeds 2 MiB now; 20 s was tight for 128 x 2 MiB on a slow link), and retry backoff jittered (x0.5-1.5, after FTW).
`--no-coalesce` restores the old pattern; it changes no pixel, so it is not a
resume key. The run record carries `reader.coalesced_rows`.

**End to end**, 4 tiles (three sparse 32N tiles + the dense Oslo tile), deployed
fp32, `--tiles`, no block cache, arms interleaved, 2 runs each:

| arm | wall s | requests | network bytes |
|---|---:|---:|---:|
| `--no-coalesce` | 78.1 / 75.5 | 32,768 | 5,795,391,492 |
| coalesced | 58.7 / 58.6 | 11,264 | 5,795,563,524 (+172 KB of leaders) |

Per tile (t_shard, run 1): 3.8 MB tile 18.4 → 7.3 s, 89 MB 19.0 → 7.1 s, 400 MB
16.3 → 14.2 s, dense Oslo 28.2 → 28.7 s. **Pixels:** `compare` reports 0 px differing
in merged2, coarse3 and change on all four tiles. Offline:
`tests/test_inferenceengine_coalesce.py` (9: exact bytes, request count, cap, dense
decline, single-block AOI, only planned blocks fetched, failed and short row →
fallback, republished object, cached blocks).

Where it pays: runs of sparse coast, island and zone-edge tiles. With `--model
nature4` dense tiles are GPU-bound (~40 s fp16), so the fetch saving shows up
there only. Run in us-west-2, the latency floor would be gone either way.

### v11 (2026-12-06): COG output, no files for all-nodata tiles, listed tile states

Three output-side changes; the ideas came from reading geeflow's export code
(`create_tiff_options`/`write_tif`, `get_data_for_one_split`, `_get_utm_zones`).
**Pixels are unchanged**: `compare` on the Oslo tile and on oslo_x6, v10 code
against v11, every layer `differ: 0`, change-class IoU 1.0 (tile: 67,108,864 px,
446,165 change px; oslo_x6: 18,861,649 px, 204,379 change px), and the 9-band
`coarse3_prob` arrays are equal too. A v11 COG run also equals a v11 `--no-cog`
run.

**1. Cloud-Optimised GeoTIFF.** Windows are still written in place, to a
`*.scratch.tif` beside the final name (the v10 profile, so streaming is
unchanged). `close()` builds overviews on the scratch file (class maps nearest,
prob average, levels 2-32) and copies it with GDAL's COG driver
(`OVERVIEWS=FORCE_USE_EXISTING`, ZSTD level 9, 512 blocks, `NUM_THREADS=ALL_CPUS`;
prob also `INTERLEAVE=BAND`, because the driver defaults to PIXEL), then deletes
the scratch; `abort()` removes scratch files too. `gdalinfo`/rasterio report
`LAYOUT=COG`. Palette, nodata 255, band descriptions, scales, every `IE_*` tag
(ETags included) and the `.qml`/`merged2_prob.vrt` carry over. Two things differ:
the COG driver does not copy the `rio_overview` tag domain (the resampling is
in `IMAGE_STRUCTURE` as `OVERVIEW_RESAMPLING`, which GDAL writes itself), and
the class-map predictor is **off**, not 2: measured on the Oslo tile, PREDICTOR
NO / STANDARD = 1,549,921 / 1,838,269 B (merged2), 2,502,248 / 2,936,043
(coarse3), 545,983 / 608,178 (change) -- palette indices do not difference well.
Sizes, bytes, v10 -> v11 (the COG gain is small; these maps already compress to
~0.2 bit/px):

| layer | Oslo tile v10 | v11 | oslo_x6 v10 | v11 |
|---|---|---|---|---|
| merged2 | 1,668,913 | 1,549,921 (-7%) | 723,645 | 687,218 (-5%) |
| coarse3 | 2,642,501 | 2,502,248 (-5%) | 1,075,975 | 1,035,195 (-4%) |
| change | 645,917 | 545,983 (-15%) | 257,999 | 227,124 (-12%) |
| coarse3_prob | 216,251,283 | 216,506,247 (+0.1%) | 62,019,403 | 62,096,684 (+0.1%) |

**It is not free.** Tile record `t_close` (s), v10 -> v11: plain 0.28 (n=2) ->
0.69 (n=3, median); `--probs` 2.64 (n=1) -> 6.03 (n=3). Tile wall time on this
box is noisy (the source fetch dominates; v10-code `--no-cog` reruns of the same
config spread 29.6-36.3 s): plain tile 31.4 s v10 (n=2) / 34.6 `--no-cog`
(n=3) / 36.1 v11 (n=3); `--probs` tile 34.7 (n=1) / 32.9 / 42.2; oslo_x6 plain
12.2 (n=2) / 12.7 / 14.5, `--probs` 12.8 (n=1) / 14.6 / 15.8 (n=1). So on a
single-tile run COG adds roughly 0.4 s (plain) to 3.4 s (`--probs`) to `t_close`
and 1-9 s of wall time; in a multi-tile run the close runs on the closer thread
under the next tile's fetch, which a one-tile test cannot show. Use `--no-cog`
to get v10's layout back (rows measured with it above are v11 code).
`--no-cog` is deliberately not in `CONFIG_KEYS`: layouts may mix in one output
directory and old runs resume.

**2. No rasters for an all-nodata tile.** The tile worker's writer is created with
`skip_empty`: if no pixel was valid at `close()`, overviews and the COG copy are
skipped, the scratch/staged files are deleted, nothing is published, and the
record is `empty_all_nodata` with `paths: {}` (counts, timing, sources kept). A
resume then stats nothing for it. Older records that list paths for an empty
tile still resume as before (done while the files are non-empty). The AOI path
keeps writing its rasters for an empty AOI.

**3. Tile states from a directory listing.** `tiles.DirListing` does one
`os.scandir` per directory (`out_dir` for `flat`, `out_dir/<zone>` for `zone`),
cached for one `run_tiles` / `status_report` / `failed_keys` call. A record that
is not listed is never opened, and a path's size comes from the cached entry
(size 0 or missing -> todo, as before); `tile_states` reads many records on 16
threads, and `status_report` shares one listing between its two passes instead
of re-stating every failed key. A test builds a synthetic tree (ok, empty with
and without paths, zero-size file, missing file, mismatched config, failed in
log, unparseable record, missing zone dir) and asserts old and new agree.
`--status` on 5,000 synthetic tiles on the CIFS drive (6 files each, 50 failed
keys), median of 3: **21.11 s -> 5.14 s (4.1x)**. Note `scandir` entries still
need one `stat` each on Linux for the size, so the saving is the unlisted
records and the parallelism, not a size-free listing.

**Review fixes (same day).** (1) A `scandir` error other than
FileNotFoundError/NotADirectoryError no longer reads as "empty directory": the
directory is left unlisted and `tile_state` falls back to per-path `stat`.
(2) `status_report` reads the failure log once. (3) A listing miss or zero size
is re-checked with a real `stat` before a tile is called todo (the listing is
not atomic; positives are trusted). (4) Scratch and `.cogtmp` names carry
pid + uuid, `final` is unlinked before the rename, abort removes tracked temps.
(5) Overview levels are trimmed so at most one is 1x1 (15x15 and 16x16 rasters
now write; sizes that worked keep every level). (6) `finalise` checks `failed`
before `publish`. (7) A non-empty tile whose writer lacks any expected file
raises and goes through `fail()` instead of recording a short `ok`. (8)
`run_stream` aborts the writer if `close()` raises. Re-run: Oslo tile identical to
v10 (`differ: 0`, 446,165 change px); `--status` on 5,000 tiles 20.88 s -> 5.37 s
(median of 3), so the speed-up survives the extra `stat` on misses.

### v10 (2026-11-27): each source object pinned to one version (ETag)

Borrowed from Source Cooperative's data proxy (PR #189's chunk cache keys on
the ETag and sends `If-Match` on every chunk). Before this, the caches
trusted the object *key* to mean the same bytes forever: the layout cache was
keyed by key, the block cache by key + block and verified by size only. An
object republished in place (CDSE did this to its 2018 Sentinel-2) would have
been served stale from a warm cache, or stitched from two versions mid-run,
with nothing in any record to show it.

- `RangeReader.etag_of`: one HEAD per object per process; every plane GET
  carries `If-Match` (S3 answers 412 to a stale one -- checked live).
  Measured: `If-Match` GETs 239-275 MB/s vs plain 201-231, 3,200 x 0.62 MB,
  3 interleaved reps -- no cost.
- Layout cache stores the ETag; a mismatch or a pre-v10 file is a quiet miss
  (`layout_stale`). Block-cache files are named by key + ETag, so a new
  version gets new files and the old ones age out of the LRU. **Pre-v10
  block-cache files are all misses once** (oslo_x6: 50/50 misses, then 50/50
  hits).
- A 412 mid-run raises `SourceChangedError`: not retried, and the key is not
  re-pinned in place (a concurrent read would fetch the new version against
  the old plan); shard cleanup `forget`s it and the retry pass replans.
- Tile and AOI records carry `source_etags`; rasters carry `IE_ETAG_<year>`;
  the worker summary counts `heads`, `layout_stale`, `source_changed`.

Checked: oslo_x6 cold (11.4 s, 2.03 GB) and block-cache warm (9.5 s, 0 MB)
both **pixel-identical** to the pre-v10 run, all three layers (18.9 Mpx);
the Oslo tile via `--tiles` 22.4 s (v9: 22.8 s), ETags in record and tags.
Offline: `tests/test_inferenceengine_etag.py` (6, on obstore's `MemoryStore`,
which enforces `If-Match` like S3); the per-version block-cache test fails
with the old key-only naming (verified by reverting it). 87 engine tests.

Also tested that day and **not** adopted: reading through the proxy itself
(`data.source.coop`, Cloudflare, HTTP/2, Oslo PoP): ~0.95 s to first byte
per range vs ~0.22 s direct, 154-315 MB/s vs 212-316 -- no better, noisier.
The European Source Cooperative buckets do not hold `tge-labs/aef`.

### v9 (2026-11-25): global-run hardening -- failures, retries, records

Reviewed as if for a global run (33,291 x 2018 tiles, days, several workers,
CIFS output), by hand and by agy; each agy claim was checked before it was
acted on. What was wrong, and what replaced it:

| was | measured / found | now |
|---|---|---|
| 2024 partner from a WGS84 index query per tile | **320 equatorial tiles** have a zero-height footprint in the index and failed every time ("no 2024 tile"); 56 zone-1/60 tiles built a ~354 deg-wide query; 5 tiles have no 2024 data at all | `pairing.TilePairs`: exact `(crs, utm rect)` join, 0.3 s for the planet; 33,286 pair 1:1, the 5 are recorded `empty_no_2024` |
| any error -> the whole worker restarted (`--retries 2`, no backoff) | one bad tile stopped every tile after it, forever | per-tile isolation at plan / fetch / gpu / write / close; `--tile-retries` passes over just the failures; `--max-consecutive-failures` (default 10) is the only thing that stops a worker |
| failures only printed | nothing to retry from | `OUT/_failures/failures_<host>_<pid>_<t>.jsonl`: key, stage, window, exception, traceback, attempt; `--retry-failed` runs exactly the keys that still lack a record |
| record = "exists" | `--probs`/`--fp16` reruns skipped finished fp32 tiles silently; a truncated JSON counted as done; empty tiles wrote no record and were re-planned on every resume | record carries `status` (`ok`, `empty_all_nodata`, `empty_no_overlap`, `empty_no_2024`) and the pixel-changing `config`; resume parses it, refuses a config mismatch (`ConfigMismatch`), and reruns an `ok` whose rasters vanished |
| rasters opened at their final CIFS path, overviews `r+` there; a failed shard's writer left open and rewritten in place on retry | the in-place-rewrite pattern that has left CIFS paths permanently EIO | `--staging-dir` (local, default `~/.cache/inferenceengine/staging`): write, close, overviews there; copy under a unique temp name, rename, record last; `ClassMapWriter.abort()` on failure; SIGTERM cancels cleanly (exit 143); a start-up sweep removes staging folders of dead pids |
| `zstd_decode` result length ignored | **verified**: it returns a short slice for an empty or short frame without raising, leaving `np.empty` garbage in the block | body length and decoded length checked; sparse planes (byte count 0) filled with nodata; `BLOCK_ATTEMPTS = 3` with backoff, then `BlockReadError`; corrupt block/layout cache files removed and refetched |
| obstore transport implicit | defaults are 10 retries / 30 s per request (agy's "no read timeout, a stall hangs" was wrong) | pinned `CLIENT_OPTIONS`/`RETRY_CONFIG`, recorded in the worker summary |
| block cache on by default in `--tiles`, never pruned | ~160 TB of `.zst64` into `/home` (98 % full) on a planet run | off by default for `--tiles` |
| model cache miss -> silent refit | a fresh node would map with its own network | `--tiles` refuses (`--allow-model-fit` to override); the cache file's sha256 is in every record |
| CUDA OOM fatal; fp16 overflow arg-maxed NaN to class 0 | -- | `_run_safe` halves `sub_batch` (floor 8192); non-finite fp16 sub-batches redone in fp32; both counted in the record |
| `print`, one `t_shard` | -- | `logging` with host / part / pid; `[k/N ok empty failed | tiles/h | ETA]` per tile; watchdog warning after 300 s without a window; per-tile `t_plan / t_gpu / t_close`; 2018 **and 2024** source keys; code sha256 (the package is untracked in git), git head + dirty, index sha256, versions, GPU; GDAL tags `IE_*` on every raster |
| one flat output directory | ~250k files on an SMB share | `--layout zone` (default for `--tiles`): `OUT/<zone>/` |

Checked on real data (fp32, network, no block cache): the Oslo tile through
the new path is **pixel-identical** to the `infer_s2.py` references on all of
Oslo and oslo_x6, all three layers, in 22.8 s (v6: 22.7 s); `--aoi oslo`
still identical. The 52S equatorial tile now plans and is
`empty_all_nodata` (its pixels north of the equator live in the 52N tile).
Offline: `tests/test_inferenceengine_failures.py` (20 tests: each failure
stage isolated and cleaned up, retry picks up only the failed tile, resume
rejects other settings and bad records, pairing, short reads, corrupt caches,
OOM backoff).

**GNU parallel is the driver, over chunks of whole tiles** (`global_run.sh`):
a job is ~25 tiles (~10 min; the ~5 s model load is ~1 %), so the +44 %
overfetch of cutting inside a tile never arises. Parallel supplies process
isolation, `--timeout` (with `--termseq TERM,5000,KILL,25` so the worker can
abort cleanly), `--retries` and `--resume-failed`; the worker's exit code says
whether its chunk still has failed tiles (3), the circuit opened (4) or it was
terminated (143). The record is the truth for a tile, the joblog only for a
job. The script pins one copy of the index and freezes the key list and the
chunks in `OUT/_run/`, so re-running it is the retry. Tested on 4 keys
(1 ok, 1 equatorial, 1 2018-only, 1 nonexistent): status
`ok 2, empty_no_2024 1, failed 1`, and the second invocation reran only the
failed chunk.

Two facts this cost a run to learn:

* **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` breaks this GPU**: the
  DC-12Q vGPU slice answers "CUDA driver error: operation not supported" on
  the first allocation (agy recommended it). Not set anywhere.
* **Editing `src/infer_s2.py` invalidates the model cache**: its sha256 is in
  the cache key (`_model_code_fingerprints`, with `model_zoo.py` and
  `twotower_lab.py`). The first version of the `require_cache` guard was an
  edit there and made the deployed cache a miss; it now lives in
  `model.load_deployed`, wrapping the loader for the duration of the call.
  `s2off_centre_m3s3_bf_seed0_n5_13f5d54a56413d08.pt` is dated
  2026-11-25 11:25, consistent with a refit after an earlier edit there.

```bash
inferenceengine/global_run.sh OUT all 2 25            # planet, 2 workers, 25 tiles/job
inferenceengine/global_run.sh OUT all 2 25            # again = retry failed jobs only
$PY -m inferenceengine --status --tiles @OUT/_run/keys.txt --output-dir OUT --index OUT/_run/aef_index.parquet
$PY -m inferenceengine --retry-failed --output-dir OUT --index OUT/_run/aef_index.parquet
```

Not done: per-pixel (not per-band) merge of overlapping tiles in
`fetch_window` (only matters if a pixel can be nodata in some bands and not
others -- unverified); `/tmp` index download is still not atomic (the
driver pins a copy, so workers never race on it).

### v8 (2026-11-25): fewer requests -- Zarr mosaic, and bounded range merging

**`tge-labs/aef-mosaic`** (Zarr v3, EPSG:4326, 256^2 x 64-band chunks),
`bench_mosaic.py`, resampled to the UTM grid by nearest neighbour, medians of 5.

| AOI | requests COG / mosaic | MB | fetch+decode s | total s | change IoU of maps |
|---|---|---|---|---|---:|
| 2.5 km patch | 128 / 14 | 75 / 21 | - | 2.85 / 2.76 | 0.92 |
| oslo | 768 / 238 | 492 / 389 | 4.5 / 6.8 | 4.5 / 7.4 | 0.89 |
| oslo_x6 | 3200 / 1276 | 2032 / 2154 | 10.3 / 10.0 | 10.3 / 13.5 | 0.84 |

(patch row and the IoUs are from the first run, before the timing fix.) Not
faster, and not the deployed input: 66-86 % of pixels have all 64 values equal
(best at zero shift, half pixels included). At 60 N its pixels are ~2x
oversampled east-west. Merging adjacent chunks was slower.

**Merging byte-adjacent COG planes** (not in the engine; fetch+decode of one
tile, 128 in flight, medians of 5, merged only within one block row):

| tile (compressed) | per plane | <= 256 KiB | <= 1 MiB |
|---|---|---|---|
| sparse, 3 MB | 4096 req, 7.8 s | 512 req, 2.1 s | 512 req, 1.9 s |
| sparse, 85 MB | 4096 req, 8.3 s | 561 req, 2.9 s | 512 req, 2.7 s |
| dense, 16 blocks | 1024 req, 4.6 s | 1024 req, 4.3 s | 983 req, 4.5 s |

Merging across rows too: 3 MB tile 1.3 s at 1 MiB; a 4 MiB limit slows the
dense tile (12.0 s). In the engine this needs a block row fetched as one group.

### v7 (2026-11-25): rumi as the local patch format (experiment, not adopted)

`rumi_io.py` + `bench_rumi.py`, `rumi-eo` 0.32.0 installed beside the env
(see the `rumi_io.py` docstring). rumi cannot read the source COGs and rejects
their zstd frames, so it only replaces download mode's local patch; streaming
is unchanged. oslo_x6, medians of 7, seconds, 8 GDAL threads / prefetch 4,
12 GB vGPU, 8 cores. `gtiff` is download.py's layout; `gtiff_planar` is
band-interleaved, predictor 2, zstd-1.

| arm | disk GB | read warm | read cold | fp32 warm | fp32 cold | fp16 warm | fp16 cold |
|---|---:|---:|---:|---:|---:|---:|---:|
| stream_cache | - | 1.62 | 2.18 | 5.59 | 5.69 | 2.36 | 2.66 |
| gtiff | 2.10 | 2.39 | 2.69 | 5.73 | 5.60 | 2.51 | 2.46 |
| gtiff_planar | 1.24 | 1.19 | 1.38 | 5.51 | 5.48 | 2.07 | 2.05 |
| rumi_cpu | 0.94 | 0.60 | 1.20 | 5.21 | 5.15 | 1.91 | 1.70 |
| rumi_gpu | 0.94 | 0.43 | 0.88 | 5.36 | 5.57 | 1.77 | 2.03 |

- `read` = disk to int8 on the GPU, no model. `fp*` = end to end, model
  preloaded. stream_cache reads whole 1024 blocks (39 % more pixels here).
- fp32 maps identical to the `infer_s2.py` reference in every run of every
  arm. fp16 arms match the reference's usual fp16 differences; between arms up
  to 2 px differ (1024 vs 512 windows).
- End-to-end ranges overlap on oslo_x6 (single runs reach 8 s in fp32); on
  Oslo fp32 warm, rumi_cpu 0.84-0.88 vs gtiff_planar 0.93-0.99.
- rumi_gpu wins the read test and not the pipeline: its decode shares the GPU
  and the consumer waits 0.4-0.7 s per run.
- Size, 24 source blocks relative to published zstd: rumi planar>zigzag>lanes
  0.636; planar+zigzag in front of zstd-1/-19 (512 tiles) 0.695 / 0.643. The
  predictor is most of the gain.
- Encoding oslo_x6 takes ~4 s once.
- `download.py`'s readers get `--concurrency` (128) GDAL threads: in an fp16
  sweep gtiff took 2.75-2.85 s at 128 and 2.29-2.31 s at 8. Not changed here.

### v6 (2026-11-21): tile worker, write-behind, compaction, fp16 tidy

**Tile-sharded persistent worker** (`--tiles`, `tiles.py`). A shard is one
8192^2 source tile, written on its own grid (UTM zone, 10 m, north-up), so:
no overfetch (every block used whole), no UTM seams (each tile in its own
zone), and the same pixels as an AOI run -- the Oslo tile's maps cropped to
the `infer_s2.py` references are identical on all of Oslo (2.95 Mpx) and
oslo_x6 (18.9 Mpx), all three layers. One process loads the model once and
streams every shard through one prefetch queue (shard i+1 planned and fetched
while shard i is on the GPU; a finished shard closes and builds overviews on a
background pool). Resumable: the per-shard record JSON is written last,
atomically, and a restart skips it (tested by killing a run after shard 1).
Partitionable: `--shard-part i/n`. `--list-tiles` prints the plan.

```bash
$PY -m inferenceengine --tiles 11.5,59.8,12.3,60.4 --list-tiles      # 8 tiles, 32N + 33N
$PY -m inferenceengine --tiles @tiles.txt --shard-part 0/4 --output-dir OUT --block-cache ''
```

| run (network, no block cache) | wall s | GPU s | starved s | fetched | requests |
|---|---:|---:|---:|---:|---:|
| Oslo tile (67.1 Mpx, all valid), fp32 | 27.7 | 17.5 | 3.4 | 5.06 GB | 8,192 |
| 3 tiles (201 Mpx; 2 on zone edges, 3 % / 8 % valid), fp32 | 54.7 | 20.7 | 27.1 | 5.36 GB | 24,576 |
| same, `--fp16` | 58.4 | 7.4 | 45.2 | 5.36 GB | 24,576 |

75 GB per Gpx fetched on the dense tile (oslo_x6 AOI: 108). With `--fp16` the
3-tile run is network-bound (the link was ~105 MB/s that hour).

**Compaction** (default, `DeployedEnsemble.compact`): pixels without both
years are nodata anyway, so the model now sees only valid ones (gather, run,
scatter; a window with none skips the model). Identical on the deployed fp32
path (0 px differ on the 33N edge tile, all layers); that tile's GPU step
17.5 -> 2.2 s. Inland tiles are all valid and take the unchanged path. (The
v5 claim that this is worth nothing was measured on oslo_x6, 100 % valid.)

**Write-behind** (`engine.WriteBehind`): window writes on one background
thread, ordered, at most 2 pending; errors surface on the next submit. Maps
identical; ~0.3 s on oslo_x6, more with `--probs`.

**fp16 tidy**: weights folded and cast to half once, one half cast of the
input, fp32 member sum, one grouping matmul. Same 462 / 633 px as before
against the reference, and no measurable speed change (2.0 s on oslo_x6):
the engine-vs-bench_gpu gap is per-window pin + H2D (~6-15 ms/window) and
the D2H sync, not the model code.

**Robustness found on the way**: a lazy source that raised (a tile that would
not plan) killed the producer and left the consumer blocked on `q.get()`
forever, idle, no traceback. The producer now passes its exception through
the queue (`stream_items`). Offline tests: `tests/test_inferenceengine_tiles.py`
(34; 61 engine tests in all).

**Next bottleneck: request count on sparse tiles.** The two edge tiles were
16,384 requests for 557 MB -- ~34 KB per range, so latency, not bandwidth.
Every block is 64 per-plane ranges whatever its size. Row coalescing lost on
dense data (fewer, larger requests = less parallelism), but on tiny planes it
should win; an adaptive rule (coalesce a band's row of blocks when its byte
count is small, from the header alone) is untested. Coast and zone-edge tiles
are a large share of the planet.

### v5b (2026-11-21): bottlenecks, measured end to end

`python -m inferenceengine.bench_sweep`: fresh process per arm, interleaved
repeats, resource series sampled at 5 Hz (process-tree CPU, RSS,
nvidia-smi GPU util/mem, /proc/net/dev rx); `RangeReader` now counts decode
thread-seconds, decoded bytes, requests and cache-read bytes into the run
record (`rec["reader"]`; outputs re-checked identical). Raw series:
scratch only. The link averaged ~200 MB/s today (peaks 430-510), about 2x the
v2-v3 sessions, so oslo_x6 streamed in 9.6-10.3 s rather than 13.1 s.

| regime | bound by | evidence |
|---|---|---|
| ranges in flight C < 64 | request latency | wall halves per doubling of C, 1 -> 64 (249 -> 6.1 s Oslo); CPU < 6 %, GPU < 4 % |
| C 64-256 | not the network | Oslo 4.8-9.5 s, inside noise; default 128 kept |
| prefetch 2-4 windows | network wait | P=2: consumer starved 16.6 of 25.9 s, GPU 15 % busy |
| oslo_x6, P >= 8, fp32 | **serial GPU step + model load** | starved 0.01 s; GPU 5.2 s + load wait 3.6-4.0 s of ~10 s; block-cache arm (no network) is no faster (9.9 s) |
| oslo_x6, cache + `--fp16` | **model load** | 4.0 of 6.7 s; GPU 2.05 s |

- Not bottlenecks: CPU 21-24 % of 8 cores (peak ~50 %); zstd decode ~560 MB/s
  per thread, ~0.7 s of wall per run; write 0.3 s; sub-batch 65k = 262k
  (1,048,576 OOMs the 12 GB slice).
- Overfetch: 107.7 GB per Gpx output on oslo_x6 (1.39x), 166 GB on Oslo (2.1x).
- Cost at $1.50/h GPU node: $0.21-0.23 per Gpx streamed at $0 egress (Source
  Cooperative), $0.15 with `--fp16` from cache; at $0.09/GB internet egress it
  is ~$9.9/Gpx and egress is 98 % of it.
- **Planet extrapolation** (computed, not run; ~1.5e12 land px, ~1.39x
  overfetch): ~162 TB to fetch, ~225 h at 200 MB/s; GPU ~116 h fp32, ~46 h
  fp16 at the engine's measured 3.6 / 9.1 Mpx/s (the fp16 engine rate is below
  bench_gpu's 14 because H2D and per-window sync are included). So fp32 is
  roughly balanced with this link, and with fp16 the fetch is the ceiling --
  a global run scales by sharding fetch across nodes on 8192^2 tile
  boundaries. The ~4 s model load is per process: a long-running worker pays
  it once.

### v5 (2026-11-21): the GPU step, tested against outside advice

External advice (torch.compile, bf16/fp16 autocast, TensorRT/ONNX, buffer
reuse, big batches) was reviewed by Gemini 4 Argon against this engine, then
measured with `python -m inferenceengine.bench_gpu`: every oslo_x6 window
(16.8 Mpx) held in RAM, only H2D + model + codes back timed, 3 interleaved
repeats, each variant scored against the deployed fp32 path on valid pixels.

| variant | GPU s | Mpx/s | peak MB | merged2 / coarse3 px differing | change-IoU m / f |
|---|---:|---:|---:|---:|---:|
| ref (deployed fp32) | 4.93 | 3.8 | 2975 | 0 / 0 | 1 / 1 |
| ref + TF32 (`--tf32`) | 3.43 | 5.5 | 2975 | 256 / 357 | 0.9997 / 0.9997 |
| hoist: standardise once, int32 LUT index | 4.68 | 4.0 | 3355 | **0 / 0** | 1 / 1 |
| fold: + eval BatchNorm folded into Linear | 3.87 | 4.9 | 3009 | 1 / 2 | 1.0000 / 1.0000 |
| fold + TF32 | 2.34 | 8.1 | 3009 | 360 / 359 | 0.9995 / 0.9997 |
| fold + bf16 autocast | 1.40 | 13.5 | 1857 | 3802 / 5043 | 0.9964 / 0.9965 |
| **fold + fp16 autocast** | **1.34** | **14.1** | 1635 | 462 / 633 | **0.9996 / 0.9995** |
| fused: 5 members as one GEMM + 3 bmm, fp32 | 4.87 | 3.9 | 3110 | 0 / 2 | 1 / 1 |
| fused + bf16 | 1.72 | 11.0 | 1830 | 3802 / 5043 | 0.9964 / 0.9965 |
| torch.compile(fold), fp32 | 4.18 | 4.5 | 2555 | 0 / 2 | 1 / 1 |
| torch.compile(fold), bf16 | 1.37 | 13.7 | 1815 | 3802 / 5043 | 0.9964 / 0.9965 |
| torch.compile reduce-overhead (CUDA graphs), bf16 | 1.38 | 13.7 | 628 | 3802 / 5043 | 0.9964 / 0.9965 |

Standardisation and softmax stay fp32 in every arm; the harness reproduces
the engine's `--tf32` result exactly (256 / 357), which validates it.

- **Precision is the only lever.** fp16 runs at bf16's speed with 8x fewer
  flips (3 more mantissa bits; no overflow seen), so if a reduced-precision
  path is ever enabled it is fp16, not bf16. 3.7x the deployed GPU rate, IoU
  0.9996 against a 0.84 seed floor -- but not identical, so not the default.
- **torch.compile buys nothing over eager** once BN is folded (1.37 vs 1.40 s
  bf16, 4.18 vs 3.87 s fp32 -- worse). The step is GEMM-bound, not
  launch- or elementwise-bound, which also says TensorRT/ONNX have little room
  (not installed; not tried). CUDA graphs cut peak memory to 628 MB and
  nothing else. Compile pitfalls hit: column slices keep the window's stride
  and Dynamo recompiles per stride; every instance shares one code object and
  so one recompile budget.
- **Fusing the members into bmm is negative** (fp32 4.87 vs 3.87 s per-member;
  bf16 1.72 vs 1.40 s): it forces a 4x smaller sub-batch to fit the K x n x
  1024 activations in the 12 GB slice.
- **hoist is bit-identical** (mu/sd are the same array in all 5 members) and
  worth 5%; fold is 1-2 px off for 22%.
- **Where it matters** is in v5b below, measured end to end.

- **Landed in the engine.** Standardise-once and the int32 LUT index are the
  default (maps re-checked identical to `infer_s2.py` on Oslo and oslo_x6).
  `--fp16` is opt-in: against the reference, Oslo 193 / 216 px differ
  (change-IoU 0.9997), oslo_x6 462 / 633 (0.9996); oslo_x6 block-cache-warm
  with `--probs zstd` 7.4 -> 4.2 s wall, GPU 5.1 -> 1.6 s.
- **Writer**: overview builds now run under `GDAL_NUM_THREADS=ALL_CPUS`
  (`writer.close`): oslo_x6 with `--probs zstd`, block cache warm, 14.6 ->
  12.7 s (3/3 repeats), every level of all four rasters byte-identical.

### v4 (2026-11-20): lazy torch import, probability layers, GNU parallel

**Lazy import.** `run_stream` imported torch and the writer (which pulls in
`infer_s2`) before planning; the model thread was importing the same modules,
so the event loop sat on the import lock and the first window arrived 1.5 s
late. Imported after the model is ready instead. Oslo, 5 interleaved repeats,
all identical: network run 7.70 -> **6.94 s**, first window 4.81 -> 3.30 s;
block-cached run unchanged (5.9 vs 6.0 s, it waits on the model load either way).

**Probability layers (`--probs [zstd|deflate|lerc_zstd|jxl]`).** The 4-class
posterior is exactly the 9-class one summed over the model's grouping (1e-7,
identical arg-max), so only the 9 are stored: `*_coarse3_prob.tif`, uint8
percent, 255 = nodata, band = class label, scale 0.01, overviews by average.
`*_merged2_prob.vrt` derives the 4 with the `sum` pixel function (zero bytes,
<= 1.9 points off the unrounded posterior on Oslo). Quantised on the GPU, so 9
bytes/px cross the bus. Class maps stay pixel-identical with it on. Arg-max of
the rounded bands disagrees with the class map on 0.2% of pixels (ties after
rounding): the class maps are the class read.

Format comparison, 9 bands, oslo_x6 posterior, base level only, one core:

| format | bits/px | write Mpx/s | 512x512 read ms |
|---|---:|---:|---:|
| GTiff uint8 %, zstd 9, pred 2, **band**-interleaved (default) | 18.3 | 6.6 | 4.5 |
| same, pixel-interleaved (GDAL 3.13's multiband default) | 20.6 | 5.4 | 10 |
| same, deflate | 18.9 | 4.6 | 6 |
| LERC_ZSTD lossless | 17.0 | 8.5 | 14 |
| JPEG-XL lossless, effort 3 | 11.8 | 3.1 | 60 |
| JPEG-XL lossless, effort 1 | 15.3 | 25 | 25 |
| uint8 0-250 (0.4% steps) | 26.8 | 6.2 | 5 |
| uint16 0-10000 | 82.6 | 3.6 | 12 |
| float16 / float32, zstd | 107 / 228 | 3.4 / 2.4 | 10 / 12 |
| float32 LERC, max error 0.005 | 24.3 | 6.7 | 12 |
| Zarr v3, (9,512,512) chunks, zstd 9 (sharded or not) | 20.0 | (threaded) | 4 |

Zarr is the same size as the GTiff codec for codec (it has no predictor); it
is a layout choice, not a size one. Dropping one band (recover it as 100 -
sum) saves another ~22% but means one class is not stored; not done.
Largest-remainder rounding (bands sum to exactly 100) costs ~3% over plain
rounding. End to end on oslo_x6 (block cache warm): 12.2 s -> 15.0 s with zstd
probabilities (62 MB including overviews, which add ~45%), 23.1 s with jxl;
the extra time is the overview build in `close()`, not the windowed write.

**GNU parallel.** oslo_x6 cut into 4 quadrants, block cache off, 3 repeats:
whole AOI in one process 11.6 s / 2.03 GB fetched; quadrants in one process
24 s; `parallel -j2` 18 s; `-j4` OOM on the 12 GB vGPU slice, 13.6 s with
`--sub-batch 65536`. Every quadrant arm fetches 2.93 GB (+44%): blocks
straddling a cut are fetched by each side. Aggregate fetch rate is ~25% higher
with 4 processes, so parallel only pays when jobs are cut on block (or tile)
boundaries; for an AOI, one process with a bigger AOI wins.

### v3 (model load overlapped, tile-lookup cache, block cache, 16 x 128)

RTX Pro 6000 Blackwell, 8 cores, link to us-west-2 from Norway. Every arm
pixel-identical to the reference; fresh process per run, wall includes imports
and model load. Oslo median of 3 interleaved runs, oslo_x6 one run.

| arm | Oslo wall s | Oslo RSS GB | oslo_x6 wall s | oslo_x6 RSS GB |
|---|---:|---:|---:|---:|
| reference `infer_s2.py` | 19.7 | 6.41 | 56.4 | 28.45 |
| stream (pixels from network, metadata caches warm) | **8.0** | 2.36 | **13.1** | 2.82 |
| stream, every cache empty | 11.2 | 3.52 | - | - |
| stream, block cache warm (no network) | **5.7** | 1.92 | **10.4** | 3.62 |
| stream, async_tiff fetch_tile | 15.1 | 3.34 | - | - |
| stream, GDAL /vsis3/ | 51.1 | 3.27 | - | - |
| download, cold | 9.8 | 4.16 | 26.3 | 8.64 |
| download, warm | 5.9 | 3.40 | 11.5 | 6.76 |

v2 -> v3 on the same arms: Oslo stream 12.7 -> 8.0 s, oslo_x6 stream 23.4 ->
13.1 s. What moved it:

- **Model load in a thread** (`__main__._load_ensemble`): imports + cache read
  (~4 s) now overlap planning and the first fetches. On a network run the
  consumer waits 0.0 s for the model; on a block-cache-warm run it still waits
  ~2 s (`t_sink_wait`), because then the model IS the critical path.
- **Tile-lookup cache** (`lookup.py`): the 1.25 s GeoParquet load is skipped
  on a warm run; keyed on bbox, year and the index file's size + mtime.
- **Block cache** (`RangeReader(block_cache=)`): each block's 64 compressed
  planes on local disk, verified by size, LRU-pruned (`--block-cache-gb`,
  default 20). Shared across AOIs: in `--aoi oslo oslo_x6` Oslo fetched 0 MB,
  its blocks being a subset of oslo_x6's.
- **Several AOIs per process** (`--aoi a b ...`): `oslo oslo_x6` with blocks
  cached ran in 12.7 s against 5.9 + 11.1 s as two processes.
- **TF32** (`--tf32`, opt-in, NOT the deployed map): with blocks cached on
  oslo_x6 GPU time 5.4 -> 4.0 s, wall 11.1 -> 9.7 s; 256 merged2 / 357
  coarse3 px of 16.8 M differ, change-IoU 0.9997 -- far above the 0.84 seed
  self-IoU floor, but not identical, so it stays off by default.

Measured and NOT worth doing (per 1024^2 window): reusing pinned buffers saves
~0.5 ms (pin 1.3 ms + H2D 1.3 ms vs copy 0.8 + 1.3); the south-up flip costs
nothing (paste 5.9 ms flipped vs 6.5 ms not); an int32 LUT index is the same
1.7 ms; moving masking/bincount to the GPU replaces 0.4 ms of copies;
`sub_batch` 131k-524k is flat (268-270 ms). Summed they are ~2 ms per window
(~12 ms on Oslo) and they sit on the GPU side, which overlaps the network.
Remaining model-load costs: CUDA init + `.to(device)` 0.55 s, `torch.load`
0.4 s, and 0.6 s of `fit_models` verifying the training inputs and code
fingerprints -- kept, because skipping them could serve a stale model.

### v2 (before the overlap and caches)


RTX Pro 6000 Blackwell, 8 cores, link to us-west-2 from Norway. Every arm is
pixel-identical to the reference (17,225 / 204,379 change px).

Oslo (1716x1722 = 2.95 Mpx, 12 blocks), median of 3 interleaved fresh-process
runs, wall includes imports and model load:

| arm | wall s | peak RSS GB |
|---|---|---|
| reference infer_s2.py | 19.8 | 6.41 |
| stream (ranges reader) | 12.7 | 3.23 |
| stream, cold header cache | 13.0 | 3.25 |
| stream, async_tiff fetch_tile | 17.0 | 3.51 |
| stream, GDAL /vsis3/ | 61.2 | 4.38 |
| download, cold | 15.2 | 4.65 |
| download, warm (patch on disk) | 6.2 | 3.31 |

That Oslo bench ran at the old defaults (prefetch 8 / 64 ranges). With the
current defaults the Oslo streaming stage measured 6.4 s.

oslo_x6 (about 4100x4100 = 16.8 Mpx, 50 blocks), 1 run:

| arm | wall s | peak RSS GB |
|---|---|---|
| reference | 55.5 | 28.48 |
| stream | 23.4 | 3.36 |
| download, cold | 36.4 | 8.98 |
| download, warm | 12.1 | 5.71 |

Tuning sweep on oslo_x6 (streaming stage only, 2 interleaved repeats), prefetch
x ranges: 8x64 16.1/16.1 s; 8x96 12.9/12.8 then 17.4/13.3; 16x96 12.4/15.7;
8x128 13.4/12.7; 16x128 11.4/11.9 (default; 4.0 GB peak RSS vs 3.9 GB at
8x64); 4x48 22.5/19.8. Network noise is large: the same fetch moved ~2x between
back-to-back runs.

Fetch microbenchmark (6 Oslo 2018 blocks, 247 MB):

- async_tiff `fetch_tile`: 26 MB/s.
- obstore range per band-plane: 82-104 MB/s at 64 in flight; 25-35 at 16;
  erratic 31-85 at 128/256.
- row-coalesced ranges: 38-41 MB/s (lost: fewer, larger requests means less
  parallelism).
- GDAL: 16 MB/s.

Where time goes (Oslo stream): ~1.3 s index load, ~1.8 s cold header open
(cached to ~0 warm), ~5 s network, 1.1 s GPU. Fixed per-process cost: ~1 s
torch import, 1.3 s `src` imports, 2.1 s model load from cache. The GPU is busy
1.1 s (Oslo) / 5.6 s (oslo_x6); the network is the bottleneck.

## 6. When to use which mode

- **stream**: one-off runs and large AOIs (flat memory).
- **download**: re-running the same AOI. Warm is ~2x faster than stream on
  Oslo, but cold costs more than streaming and the patch is stored (default
  `~/.cache/inferenceengine/aef_patches`, off CIFS).
- **reference `src/infer_s2.py`**: when an AOI crosses a UTM seam. The engine
  raises `NotAligned`; it is a pure-slice fast path with no reprojection.

## 7. Tested negative / decided against

- Row coalescing: measured loss (38-41 vs 82-104 MB/s).
- `async_tiff` `fetch_tile` as the byte path: `get_ranges` caps 10 concurrent
  per call, and it measured 26 MB/s. Kept as a reader option only.
- GDAL `/vsis3/`: slowest (61 s on Oslo). Also, `src/extract_s2_points.py` sets
  `CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"` process-wide at import, which made
  `/vsis3/` opens of `.tiff` fail silently. GDAL options now go through a
  per-call `rasterio.Env`.
- HTTP/2: the endpoint is HTTP/1.1.
- Mixed precision: off by default (see v5: fp16 is 3.7x on the GPU at IoU 0.9996). The GPU is not the streamed bottleneck, and an approximate
  path would need the ~0.84 seed self-IoU floor check before its maps could be
  called equivalent.

## 8. Review history

The draft was reviewed by Gemini 4 Neon and Gemini 4 Argon via agy. Taken:

- both years fetched in one gather;
- error and cancellation handling;
- download-mode concurrent writes to one rasterio handle, now serialised
  (Argon reproduced corruption, 1.49 M of 189 M values);
- nodata-aware paste where tiles overlap;
- window cuts from every year's grid, plus reference-counted `SharedBlocks`, so
  a block is fetched once even when the years' grids disagree (a refcount bug
  here was caught by the engine tests);
- own-zone tile filter at UTM seams;
- header prefetch;
- hashed cache stem for custom bboxes;
- caches moved off CIFS (`~/.cache/inferenceengine`).

Not taken: both reviewers' top-ranked row coalescing (measured slower).

## 9. Limits and next steps

- Same-CRS, lattice-aligned AOIs only (see `NotAligned`).
- Per-process fixed cost of ~4-5 s; a long-running service would amortise it.
- Overfetch on small AOIs is inherent to 1024² blocks: Oslo needs 2.95 Mpx and
  fetches 12.6 Mpx of blocks, ~2.1x.
- Numbers are from one machine and one link.
