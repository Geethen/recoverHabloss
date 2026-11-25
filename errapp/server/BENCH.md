# errapp M0 latency (measured 2026-11-25)

Machine: RTX Pro 6000 Blackwell vGPU slice (**11.7 GB**, shared: another job used 3-5 GB during
development; these runs were on a quiet GPU), torch 2.11.0+cu128, W1ac25 seeds 0-4 (15 networks),
batch 200,000 px. **Default precision is now fp16 (members under autocast; combination, chain rule
and argmax in fp32), see the trial below; `ERRAPP_PRECISION=fp32` is the bit-exact path.**
Raw data: `bench_results_fp16.json`, `bench_results_fp32.json`, `fp16_trial_results.json`.
Reproduce: `python -m errapp.server.bench [--precision fp32|fp16]` (uses throw-away cache dirs, so
every tile is genuinely cold, and aborts if a "cold" tile is a cache hit).

| item | measured |
| --- | --- |
| one-time fit + save (3 members x 5 seeds, class-wise weights) | **16.4 s**; pickle 110 MB (training-only state dropped) |
| model load from disk | **0.4-1.7 s**; warmup 0.2 s |
| cached tile, HTTP over loopback (3.7 MB COG) | **2.5 ms** median |

## Cold tile, 1,048,576 px, both years fetched, 7 distinct tiles (seconds)

### fp16 (default)
| tile | fetch | CPU prep | GPU | write COG | total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Oslo | 1.84 | 0.82 | 4.32 | 0.31 | 7.29 |
| Bergen | 2.68 | 0.78 | 4.14 | 0.33 | 7.94 |
| Tromso | 1.98 | 0.78 | 4.20 | 0.31 | 7.27 |
| Trondheim | 2.66 | 0.77 | 4.16 | 0.35 | 7.95 |
| Denver | 1.93 | 0.78 | 4.11 | 0.29 | 7.11 |
| Kenya | 2.29 | 0.78 | 4.15 | 0.37 | 7.60 |
| Altiplano | 4.51 | 0.80 | 4.18 | 0.37 | 9.87 |

### fp32
| tile | fetch | CPU prep | GPU | write COG | total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Oslo | 1.85 | 0.77 | 5.04 | 0.32 | 7.99 |
| Bergen | 2.64 | 0.77 | 4.98 | 0.33 | 8.73 |
| Tromso | 2.15 | 0.79 | 5.10 | 0.30 | 8.35 |
| Trondheim | 2.53 | 0.79 | 5.15 | 0.35 | 8.82 |
| Denver | 2.72 | 0.78 | 5.01 | 0.29 | 8.81 |
| Kenya | 2.80 | 0.78 | 5.04 | 0.37 | 8.99 |
| Altiplano | 6.50 | 0.79 | 5.12 | 0.37 | 12.79 |

fetch = 2018 + 2024 blocks (~80 MB compressed, 64 ranges per year). The Altiplano fetch is a slow
outlier in both runs. The **spec's <= 3 s target is still missed**: fp16 cuts GPU from ~5.05 to
~4.15 s (-18%), so a cold tile is 7.1-9.9 s (fp32 8.0-12.8 s). The model is 15 networks (10 of them
1024-wide siamese + FIIM); GPU time did not scale with matmul precision, so most of it is not matmul.
Remaining options: fewer seeds (changes the map), a 512 px crop, pre-rendering the queue.

## fp16 trial (acceptance: <= 0.1% pixels differ on both reads AND change-IoU >= 0.999 on every tile)

Autocast fp16 around each member's forward only; fp32 vs fp16 on the same fetched data,
warm GPU timing. Change = not a stable class (nine: from != to; four: loss or gain).

| tile | GPU fp32 s | GPU fp16 s | four-class px differ | nine-class px differ | change-IoU four | change-IoU nine | max abs dP x250 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Oslo | 5.05 | 4.10 | 0.0027% | 0.0026% | 0.99976 | 0.99947 | 1 |
| Bergen | 4.96 | 4.06 | 0.0014% | 0.0013% | 0.99960 | 1.00000 | 1 |
| Tromso | 5.21 | 4.27 | 0.0020% | 0.0018% | 0.99957 | 0.99950 | 1 |
| Trondheim | 5.10 | 4.22 | 0.0035% | 0.0029% | 0.99966 | 0.99949 | 1 |
| Denver | 5.05 | 4.15 | 0.0022% | 0.0024% | 0.99905 | 0.99946 | 1 |
| Nairobi | 5.08 | 4.19 | 0.0059% | 0.0056% | 0.99952 | 0.99956 | 1 |
| Altiplano | 5.13 | 4.21 | 0.0010% | 0.0006% | 0.99954 | 0.99958 | 1 |
| cov_p0026 | 5.20 | 4.14 | 0.0021% | 0.0000% | 0.99975 | 1.00000 | 1 |
| cov_p0070 | 5.00 | 4.10 | 0.0064% | 0.0048% | 0.99945 | 0.99973 | 1 |

**Decision: accepted** (worst: 0.0064% / 0.0056% pixels, min change-IoU 0.99905, max |dP x250| = 1). Denver's four-class IoU (0.99905) is the closest to the bound. Against the *reference tifs*
the fp16 path differs on 13 / 1 (four / nine, cov_p0026) and 54 / 34 (cov_p0070) of ~0.8 M pixels,
posterior x 250 within +-1. The pytest asserts fp32 exactly and fp16 within these bounds.

## Prefetch overlap (one prefetch in flight; a second worker serves requests only)

| precision | centre tile cold (s) | neighbour asked 15 s later, still queued (s) | ring of 8 done after centre (s, incl. 15 s think) |
| --- | ---: | ---: | ---: |
| fp16 | 8.5 | 10.3 | 73.3 |
| fp32 | 9.2 | 11.4 | 79.0 |

Prefetch is GPU-bound (~4-5 s/tile), so it readies the ring ~1 min after a visit, but a pan to a
neighbour before its turn costs a cold tile.

## Disk

`/var/tmp` is on the **16 GB `/var` partition with ~2.7 GB free**, not the 92 GB root (not
writable). Caches are LRU-capped: raw blocks `ERRAPP_RAW_CACHE_GB` (1.5, ~18 tiles) and output tiles
`ERRAPP_TILE_CACHE_GB` (1.0, ~250 tiles at 3-6 MB, files touched in the last 30 s are never evicted).
Orphaned `*.tmp.tif` / `*.part` files are swept at startup.

## fp16 against the seed floor (2026-11-25)

The seed floor is W1ac25 seeds 0-4 against seeds 5-9, from the existing maps
(`nature4_20261119_10{2433,2855}_*`, `nature4_20261118_14{2447,2645}_*`). The
four-class floors reproduce EXTERNAL_POOLS §XP (0.933 / 0.899 / 0.907). Change is
loss or gain at four classes, and from != to at nine.

| read | seed floor: px differ | seed floor: change-IoU | fp16 vs fp32: px differ | fp16 vs fp32: change-IoU |
| --- | --- | --- | --- | --- |
| four-class | 0.37-3.41% (5 AOIs) | 0.801-0.933 | <= 0.0064% (9 tiles) | >= 0.9990 |
| nine-class | 0.60-5.12% (oslo, xian_slide4) | 0.865-0.920 | <= 0.0056% | >= 0.9995 |

fp16 moves the map 60-800x less than changing the seed block does, so it is well
inside the floor.
