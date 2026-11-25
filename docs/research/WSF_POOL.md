# WSF Tracker as an automatic `-> Artificial` pool

Ledger entry, 2026-10-06/07. Verdict: **negative** as automatic training labels.
Not yet tried: WSF as a source of candidates for human labelling (the user's
"1a"), deliberately deferred.

## W0. What the product is

`source.coop/mindearth/wsf`, `World_WSF_20160701-20260101.zarr` (Zarr v3, EPSG:4326,
8.98e-5 deg, sharded 8192² / 256² chunks, blosc-zstd int8). **One band: the first
biannual epoch a pixel was detected as built-up** (1 = 2016-07 … 16 = 2024-01 …
20 = 2026-01, 0 = never). Nothing records a pixel *leaving* built-up, so it is
silent on `Artificial -> *` by construction. It can only ever supply the half of
"to and from Artificial" that we already hold most of (383 + 333 plots, against
46 + 123 for the other direction).

Two properties found before any fit:

* **High-latitude timing is annual at best.** Oslo puts 2–4× more onsets on the
  January epochs than on July ones (Lagos also shows it, more weakly); winter
  detections are deferred to the next epoch. Windows therefore
  carry a full year of margin: OLD 1–4, NEW 7–16, ambiguous 5–6 and 17–20.
* **The shard index is a free global map.** The tail of each shard lists its
  1,024 chunks' compressed sizes, and size tracks built-up content (no chunk
  < 100 B holds any new built-up; 36% at 400–800 B; all above 2 kB). All 92,120
  shards scanned in 161 s → 9.2 M chunks present in 26,280 shards
  (`data/wsf/wsf_chunk_index.parquet`). Same trick as §AB's kerchunk index.

## W1. The pool

`src/wsf_pool.py draw --cells 1400 --seed 0` → 1,399 cells, 93 blocks, 868 chunks
read. Unit = the snapped S2 10 m cell (`label_cell`). Accept: the cell is majority
NEW with zero OLD pixels, and the 3×3-cell neighbourhood is majority NEW with
≤ 25% ambiguous. Allocation √(built-up bytes) per 20° block, chunks PPS on bytes,
≤ 4 cells per chunk ≥ 200 m apart. Onsets are flat over 2019–2024; 53 cells are
north of 60°.

Features:

* **AlphaEarth** from source.coop through aef_loader_plus
  (`src/aef_points_sourcecoop.py`), about 5.5 min for 1,399 points (GDAL took
  13.8 s per pixel: the COGs store bands separately, so one pixel = 64 blocks).
  Parity on 12 base plots: 10 exact, 2 match the *adjacent* pixel exactly in both
  years while sitting mid-pixel. The Earth Engine extraction picked a neighbour
  through its resampling grid. Same product.
* **Sentinel-2** via `extract_s2_points.py` (331 min, 128 workers,
  latency-bound) → 99.7% both-year coverage.

**Model-free warning, read before any fit.** The AlphaEarth 2018→2024 cosine
distance at WSF cells (median 0.134) sits between our labelled conversions (0.19
N→A, 0.25 C→A) and stable vegetation (0.065 / 0.111). The share above the
stable-vegetation p90 is 0.20 against 0.40 for labelled conversions. Only the
purest third by neighbourhood purity looks like labelled conversions (0.20).
That fixed the `B_wsf_pure` arm before any result was seen.

## W2. Refit (`src/wsf_refit.py`, 5 seeds, base folds, base test rows, paired)

Pool rows are merged2-only: placeholder coarse3 class plus
`fit(..., fine_known=False)`, so they train the gate and merged levels and not
the fine level (`tests/test_fine_known_mask.py`). Block-leakage rule as round one.

| arm | rows/fold | change-F1 | precision | recall | art_stable_recall | art_stable_as_change |
|---|---:|---|---|---|---|---|
| A_base (deployed) | 0 | 0.6584 | 0.5978 | 0.7329 | 0.6396 | 0.1673 |
| B_wsf, all | 1,122 | **−0.036** (0/5) | −0.067 | +0.018 | **−0.119** | **+0.121** |
| B_wsf_pure, top third | 374 | −0.002 (1/5) | −0.017 | +0.021 | −0.046 (0/5) | +0.043 |
| B_wsf_rand, random third | 374 | −0.009 (0/5) | −0.032 | +0.029 | −0.062 | +0.065 |
| C_dup, density control | 1,122 | −0.012 (0/5) | −0.020 | +0.002 | −0.020 | +0.017 |
| **B_wsf − C_dup** | | **−0.025** (0/5) | −0.047 | +0.016 | −0.099 | +0.104 |

* The pool is **worse than duplicating rows we already have**, by 0.025
  change-F1 in 5/5 seeds. New locations from WSF are worth less than nothing.
* **The cost is stable built-up read as change.** It scales with dose (random
  third +0.065, full pool +0.121) and shrinks with purity (+0.043). This is
  the error the user judges maps on ([[aef-only-is-the-stable-artificial-benchmark]]).
* `Nature -> Artificial` recall rises +0.04 to +0.06 in every arm, and its F1
  does not move: the gain is bought with precision.
* The pure third is inside the 0.016 paired floor on change-F1 and still costs
  0.046 stable built-up recall in 5/5 seeds. No arm is a candidate.

## W3. Why: about 40% of the "new" cells were already built in 2018

The deployed model, fitted on all base rows (2 seeds), reads the pool as
**52% `Vegetation -> Artificial`, 39% `Artificial -> Artificial`, 9% stable
Vegetation**. The `Artificial -> Artificial` share is 48% for the earliest onset
(2019-07) against 30–37% for 2023–24, and **52% in chunks with the most old
settlement** against 29% where there is almost none. That pattern fits WSF
*catching up* on existing built-up at settlement edges: the pixel was built in
2018, WSF detected it later, and the product records the detection as an onset.
Every such row teaches "built in both years = became built", which is exactly
the `art_stable_as_change` rise in W2. The base test set is human-labelled, so
it, not WSF, decides which reading is right.

The only arm with a remotely tolerable cost was the pure one, and the
model-free read predicted that.

## W4. What this does and does not close

Closed: WSF onset cells, sampled as above, as **automatic** merged2 labels for
the deployed recipe. It is the same family as the other external pools
(GLanCE, LUCAS, SwissCrop25): an external product's label boundary is not ours.

Not closed:

* **WSF as a source of candidates for human labelling (1a).** A human resolves
  exactly the ambiguity in W3. Two filters are suggested by W2/W3: low old
  settlement within ~2.5 km (greenfield) and high neighbourhood purity, plus
  2023–24 onsets for the largest visible change. The "from Artificial" half
  needs a different source; when 1a is run it will use our own model's 2024
  state read against WSF's 2018 built-up (the user's call).
* A pool filtered by the deployed model's own 2018 state read. Not run: it is
  self-training, it would remove precisely the rows where WSF and the model
  disagree, and it would need its own density control.

Artefacts: `data/wsf/` (index, pool cells, AlphaEarth and Sentinel-2 tables, logs,
`deployed_read_of_pool_s0.csv`), `data/analysis_results/wsf_refit_s0/`.

## W5. The other half: WSF built-by-2018 as stable built-up (2026-10-07)

The user's follow-up: read WSF values 1–4 (built by 2018-01) as **stable**
`Artificial -> Artificial`. WSF cannot record removal, so this assumes no
demolition, which is rare. The coarse3 class is fully known, so these rows are
**not** masked. `wsf_pool.py draw --kind old --cells 1400` uses the mirror rule:
the cell majority OLD with no NEW pixel, and the 30 m neighbourhood majority OLD
with ≤ 25% NEW or ambiguous. 1,398 cells after AlphaEarth.

Model-free read, as for the onset pool: AlphaEarth 2018→2024 change at these
cells is *lower* than at labelled stable built-up (median 0.048 against 0.062),
and the deployed model reads **87% as `Artificial -> Artificial`** (52% agreement
on the onset pool), 9% as stable Vegetation. The disagreement concentrates in
sparse-built chunks (20%) and south of the equator (20%), which is where the
model's known stable-built-up-as-vegetation error lives.

Refit (`wsf_refit.py --tag s0 --old-tag old_s0`, 5 seeds, base folds, base test
rows, paired; ~1,122 rows per fold after the block rule):

| arm | change-F1 | recall | precision | art_stable_recall | art_stable_as_veg | veg_stable_as_art |
|---|---|---|---|---|---|---|
| A_base | 0.6584 | 0.7329 | 0.5978 | 0.6396 | 0.1931 | 0.0349 |
| **D_old** (WSF stable) | −0.0007 (2/3) | −0.018 (0/5) | +0.011 | **+0.021** (4/1) | −0.011 (1/4) | +0.007 (5/0) |
| D_dup (density control) | **−0.019** (0/5) | −0.058 | +0.010 | +0.055 (5/0) | −0.026 | +0.014 |
| E_old_pure (+ pure onset) | −0.003 (1/4) | −0.017 | +0.007 | −0.006 | −0.008 | +0.004 |
| D_old − D_dup | **+0.018** (5/0) | +0.040 | +0.001 | −0.034 | +0.015 | −0.007 |

* **D_old is the first WSF arm that is not negative.** Change-F1 is flat
  (−0.0007, inside the 0.016 floor), stable built-up recall +0.021 in 4/5 seeds,
  and the share of built-up read as vegetation falls 0.011.
* **It is a ratio trade, not a free gain.** Change recall −0.018 (0/5) for
  precision +0.011, and stable vegetation read as built-up +0.007 in **5/5**.
  That is the bare-ground direction of §AL-T, so WSF commission on bright bare
  surfaces is a candidate cause.
* **Against its density control it is not "more of the same".** Duplicating
  base `Artificial -> Artificial` rows buys more built-up (+0.055) at −0.019
  change-F1 in 5/5. WSF rows buy less built-up for almost no change cost, so
  D_old − D_dup is +0.018 change-F1 in 5/5. The control is not dose-matched
  on the built-up gain, though: half the duplicates might buy +0.02 for
  −0.008. That comparison is the open question.
* Adding the pure onset third back (E) cancels the built-up gain: those rows
  push the other way, as in W2.

**Not yet a win** under the ledger rules: change-F1 is flat, the built-up gain
is 4/5 rather than 5/5, and it has a measured price in 5/5. Owed before anything
moves: (1) a D_dup dose sweep matched on `art_stable_recall`, to ask whether
WSF rows beat plain up-weighting at *equal* built-up gain; (2) 10 more seeds;
(3) the Oslo map, judged by eye as before ([[aef-only-is-the-stable-artificial-benchmark]]),
including whether the bare-ground direction shows on mountains.

### W5a. Sentinel-2 extraction, measured

* **The "slow" extraction was the cache on CIFS.** `extract_s2_points.py` keeps
  its COG headers and STAC responses in `--cache-dir`, which defaulted to
  `<out-dir>/cache` on `/data`. Moving it to `~/.cache/s2_e84` took a 256-point
  shard from ~4,000 s to 111 s. **At that speed 128 workers tripped Element 84's
  rate limit** (HTTP 403 for this IP, lifted within ~1 h), and the extractor
  turns a refused search into "no scenes": a 30%-coverage shard was written
  silently. 16 workers: 27 min for 1,399 points, 99.6% coverage. Use a local
  cache and ≤ 16 workers, and check per-shard coverage.
* **CDSE (`src/extract_s2_points_cdse.py`) works but does not fit this job.**
  Tuned from the forest-monitoring reader (`Geethen_forests/operational/`: ~14
  connections is CDSE's optimum, `GDAL_NUM_THREADS=2`), it measured
  **20.8 s per 64² window** at 14 connections with the CPU idle, about 14 h for this
  pool. Parity on 20 base plots: **2024 exact** (median 0 DN in 14/20; the rest
  picked a different scene), so the +1000 offset handling is right; **2018 not
  exact anywhere** (median per-plot difference −145 to +142 DN, up to about 1.5%
  reflectance), because CDSE holds only the 2021+ reprocessing (N0500) of 2018
  while Element 84 serves the original. CDSE 2018 rows would differ
  radiometrically from every base row. Fine for 2022 onwards.
* CDSE STAC refuses the `query` extension with a WAF 429. Use the CQL2 `filter`.
* CDSE S3 keys expire. The August pair returned `InvalidAccessKeyId`.

## W6. Review, dose sweeps, matched controls (2026-10-07)

An external read-only review (agy CLI, `--mode plan`) of W0–W5 and the code.
Findings acted on:

* **A1 (real, no effect on results):** `extract_s2_points_cdse.py` cast harmonised
  reflectance to uint16 without clipping, so dark pixels below 0 would wrap to
  ~65,530. Clipped. No CDSE pixel had entered any fit.
* **A2 (real):** the onset rule never bounded *old* built-up in the 30 m halo.
  Measured on the W1 pool: cells read as built in 2018 are 31% at `box_old` = 0,
  46% at (0.05, 0.15], 64% at (0.15, 0.3], 71% above. Now `--max-box-old`.
  **No filter makes onsets clean**: `box_old = 0` with purity > 0.678 still has 32%
  read as built in 2018. That residual is not edge catch-up (sites probably
  already cleared or under construction in 2018), and WSF cannot see it.
* **A3/A4 (real, no effect):** `crt_epochs` added to the `fine_known` refusal list;
  the AlphaEarth tile preference now uses the MGRS zone (32V, Svalbard).
* **Design:** the pure arm had no control of its own size; all seeds shared one
  pool draw; the W5 "+0.018 over D_dup" mostly measured how badly a 2.4×
  over-duplication did. Hence `src/wsf_dose.py`: fresh draws (seed 1), a fixed
  nested order over each pool, and **a duplicate control matched row-for-row per
  fold at every dose**, scored on all nine coarse3 classes.
* Sentinel-2 stays on Element 84 only: at 0.7 windows/s, CDSE would add ~2% to
  Element 84's ~34 windows/s, and it would bring in its 2018 gap (W5a).

Operational notes from the sweep: the extractor crashed on an Element 84 item
with **no `scl` asset** (`KeyError`; scenes with a missing asset are now skipped),
and the chain built features from the 9 shards that existed. The first stable
sweep ran with 488 cells lacking Sentinel-2 and was discarded
(`wsf_dose_old_s1_partialS2`). `wsf_dose.py` now refuses a pool with > 1% of
cells missing a Sentinel-2 row.

### W6a. Onset, filtered and pure (`pure_s1`: `box_old = 0`, `box_new > 0.678`), 1,398 cells

5 seeds, paired; P = pool, D = matched duplicate control (fine-masked, like the pool).

| | P700−A | P700−D700 | P1398−A | P1398−D1398 |
|---|---|---|---|---|
| change-F1 | −0.013 (0/5) | −0.005 | −0.024 (0/5) | −0.013 (0/5) |
| macro F1, 9 classes | −0.000 | +0.002 | −0.006 (0/5) | −0.003 |
| `Nature -> Artificial` F1 | **+0.012 (4/5)** | +0.018 (5/5) | −0.003 | +0.006 |
| stable built-up read as change | +0.064 (5/5) | +0.053 (5/5) | +0.085 (5/5) | +0.067 (5/5) |
| `Artificial -> Artificial` F1 | −0.012 (0/5) | −0.008 | −0.022 (0/5) | −0.017 (0/5) |
| `Nature -> Cropland` F1 | −0.015 (0/5) | −0.012 | −0.027 (0/5) | −0.021 (0/5) |

It replicates W2 on a fresh draw: a small `Nature -> Artificial` gain at about
half the pool, gone at the full pool, and a stable built-up cost that grows with
dose. **Closed: more WSF onset cells, filtered or not, do not help.**

### W6b. Stable (built by 2018 → `Artificial -> Artificial`), `old_s1`, 2,792 cells

| | P350−A | P700−A | P1400−A | P2792−A |
|---|---|---|---|---|
| rows/fold | 281 | 562 | 1,124 | 2,241 |
| change-F1 | −0.001 (1/5) | −0.001 (3/5) | −0.001 (3/5) | −0.007 (1/5) |
| macro F1, 9 classes | +0.000 | −0.001 | −0.002 | −0.002 |
| **stable built-up recall** | **+0.023 (5/5)** | **+0.034 (5/5)** | +0.033 (5/5) | +0.023 (5/5) |
| built-up read as vegetation | −0.016 (5/5 better) | **−0.019 (5/5)** | −0.022 (5/5) | +0.011 (5/5 worse) |
| vegetation read as built-up | +0.004 (5/5 worse) | +0.008 (5/5) | +0.009 (5/5) | +0.004 (5/5) |
| `Artificial -> Artificial` F1 | +0.003 | −0.001 | −0.003 | +0.003 |
| `Nature -> Nature` F1 | −0.005 (0/5) | −0.011 (0/5) | −0.014 (0/5) | −0.016 (0/5) |
| change recall | −0.010 (0/5) | −0.017 (0/5) | −0.018 (0/5) | −0.064 (0/5) |

Against the matched control (P − D): change-F1 +0.000 / +0.002 (5/5) / +0.016
(5/5) / +0.019 (5/5), 9-class macro +0.002 / +0.004 / +0.007 / +0.017 (all ≥ 4/5),
`Artificial -> Artificial` F1 +0.006 / +0.011 / +0.017 / +0.030 (all 5/5). The control
buys *more* stable built-up recall from 700 up and pays far more for it.

Reading:

* **The W5 effect replicates on a fresh draw and survives a matched control.**
  Stable built-up recall +0.023 to +0.034 in 5/5 at every dose ≤ 1,400, and the
  built-up-as-vegetation error (the one the user judges maps on) down
  0.016–0.022 in 5/5, with change-F1 flat (≤ 0.001) and the 9-class macro flat.
  **It saturates at ~560 rows/fold** and turns over at 2,241, where built-up read
  as vegetation gets *worse*.
* **It is a ratio trade, not a classifier gain.** `Artificial -> Artificial` F1 does
  not rise at any dose: recall is bought with precision. The price is paid in
  5/5 seeds: stable vegetation read as built-up +0.004–0.009 (the bare-ground
  direction, §AL-T) and `Nature -> Nature` F1 −0.005 to −0.016. That is the same
  family as class weighting ([[class-weighting-moves-built-up]]) and Mondrian
  conformal (+0.036 built-up, free), not a better model.
* Beyond ~700 cells, WSF rows are a better way to buy built-up recall than
  up-weighting existing rows, mainly because up-weighting hurts change and
  the other classes more.

**Verdict.** Onsets: closed, negative. Stable cells: a reproducible, cheap
built-up/vegetation ratio lever at P700 (≈560 rows/fold: +0.034 built-up recall,
−0.019 built-up read as vegetation, change-F1 −0.001, vegetation read as built-up
+0.008). It needs comparing with the free conformal lever before anything moves,
then the Oslo map. Ledger rule: 5 seeds is enough to call it "replicated", not to
deploy it.

### W6c. Oslo map with the P700 stable cells (2026-10-08)

`infer_s2.py --models s2off_centre_m3s3_bf --seeds 5 --extra-aef
data/wsf/aef_wsf_old_s1_p700.parquet --extra-s2 data/wsf/s2_features_wsf_old_s1_p700.parquet
--extra-tag wsfold700`: the deployed recipe trained on the base plots plus the
same 700 stable cells as arm P700, served unchanged (gate off).
→ `data/inference/s2_20261008_084025/` (`*__wsfold700_coarse3/merged2/change.tif`, with
`.qml`), plus a paired deployed run through the same code,
`s2_20261008_084055/`, and `oslo_wsfold700_vs_deployed_coarse3_diff.tif`.
Run against the **committed** `twotower_lab.py` (staged ahead of `src/`), because
the working-tree copy had lost `s2_base_columns` and `infer_s2.py` could not
import.

* Change-pixel IoU against the deployed map is **0.73** (coarse3) / 0.73
  (merged2), below the ~0.84 5-seed self-IoU floor, so the maps really differ.
  Change pixels 17,225 → 19,221 (+11.6%).
* coarse3: `Nature -> Nature` −94k px (−5.2%), `Artificial -> Artificial` +92k (+8.4%),
  `Artificial -> Nature` +31%, `Cropland -> Artificial` +31%, `Nature -> Artificial` −4%.
* **Where the new built-up goes:** 97k px turn `Nature -> Nature` into
  `Artificial -> Artificial`; **80% lie within 10 m of the deployed map's built-up
  and 98% within 30 m**, in 23k patches (median 2 px). It is a ~1-pixel dilation of
  every built-up edge, not new isolated built-up (no mountain or forest blobs).
  That is the ratio trade of W6b made visible: built-up wins the mixed edge
  pixels. Oslo has no labelled plots; whether those edges should be built-up
  under the majority-of-a-pixel rule is the user's call by eye.
