# errapp local GPU tile server (M0)

One persistent process serves the W1ac25 nature4 ensemble over 1024 x 1024 tiles (one
block of the AlphaEarth source COG: 10.24 km, 10 m, UTM). The model is loaded once,
Sentinel-2 is never read.

## Start

```bash
cd /data/P-Prosjekter2/155069_habloss/Geethen/recoverHabloss
export ERRAPP_LOCAL=/var/tmp/errapp          # default
/home/geethen.singh/.pixi/envs/geo/bin/python -m errapp.server.app --port 8765
```

First start fits `--arm 20261118b/W1ac25`, seeds 0-4 (about 20-30 s) and persists it to
`$ERRAPP_LOCAL/models/W1ac25_s0/` (`ensemble.pkl` + `manifest.json` with the sha256);
later starts load it (<2 s); the pickle holds weights only (training-only state is dropped) and loads on CPU-only hosts. To refit: delete that directory, or
`python errapp/server/model_store.py`. The seam is in `src/infer_nature4.py`
(`save_ensemble`, `load_ensemble`, and the opt-in CLI flags `--save-ensemble DIR`,
`--load-ensemble DIR`). FastAPI/uvicorn are not in the geo env, so the server is aiohttp.

## Environment

| var | default | |
| --- | --- | --- |
| `ERRAPP_LOCAL` | `/var/tmp/errapp` | weights, tile cache (`tiles/<model hash>/`), raw cache, header caches |
| `ERRAPP_RAW_CACHE_GB` | `0.25` | LRU cap of the compressed-source-block cache. Only needed to re-infer a tile; outputs are cached separately. `/var` is the system partition with ~1 GB free, so keep this small |
| `ERRAPP_MODEL_DIR` | `$ERRAPP_LOCAL/models/W1ac25_s0` | |
| `ERRAPP_PRECISION` | `fp16` | `fp16` = members under autocast (5.05 -> 4.15 s GPU/tile; <= 0.01% of pixels differ, change-IoU >= 0.999, see BENCH.md); `fp32` = bit-exact with the reference maps. Tile cache is per precision |
| `ERRAPP_TILE_CACHE_GB` | `1.0` | LRU cap of served tiles |
| `ERRAPP_BATCH` | `200000` | pixels per forward. 50k/100k/200k gave identical maps; lower it if the shared GPU runs out of memory |

## Endpoints (CORS allowed for localhost / 127.0.0.1 origins)

- `GET /tile_at?lon=&lat=` -> tile id, zone, UTM and lon/lat bounds, north-up transform, status.
- `GET /tile/{id}` (also `HEAD`, and `Range` requests: served with `FileResponse`) -> a real COG (IFD first, 256 px blocks, deflate, band-interleaved, overviews; north-up, 10 m, 11 uint8 bands, nodata 255):
  1 nine-class code, 2 four-class code, 3-11 nine-class posterior x 250. Response headers
  `X-Tile-Cache: hit|miss`, `X-Tile-Timings` (fetch/prep/gpu/write s). Serving a tile queues its
  8 neighbours at low priority.
- `GET /tile/{id}/status` -> `cached | queued | running | absent | error`.
- `GET /legend` -> code -> label and colour for both reads, band list, `model`, `model_sha256` and `precision` (the viewer stamps these on every mark; before a restart it takes `precision` from `/health`). Codes follow the sorted
  class list (nine) / `LEVEL` order (four); `Nature -> Logged` is folded into `Nature -> Nature`.
- `GET /health`.

Tile id: `<epsg>_<cog west x>_<cog south y>_r<block row>_c<block col>`; rows count from the
south edge (the source COG is south-up) but the served raster is north-up.

## Tests and bench

```bash
python -m pytest tests/test_errapp_server.py -q -s     # geometry units + parity gate (GPU + network)
python -m errapp.server.bench                           # writes bench_results.json; see BENCH.md
```
