# recoverHabloss — agent notes

## THE FINAL MODEL (settled 2026-07-27, by the user, on visual inspection)

**`s2off_centre_m3s3_bf`** in `src/infer_s2.py:fit_models`. Do not re-open this
choice, do not substitute a different recipe in a comparison "for convenience",
and do not quote an older model as the deployed one. The earlier candidates
(`mc_s2_drop0.7`, `aef_builtfrac`, `baseline_aef`, `mc_dropout_scalars`,
`s2off_deploy`, `s2off_slim`) are **superseded** — they survive in the code and
the ledger as the record of how this was arrived at, not as options.

Reproduce the deployed map:

```bash
# geo pixi env; the project .venv is broken and `uv run` does not work
/home/geethen.singh/.pixi/envs/geo/bin/python src/infer_s2.py \
    --aois oslo --models s2off_centre_m3s3_bf --seeds 5
```

**What it is.** A hierarchical two-tower network over AlphaEarth 2018/2024
embeddings, trained with a Sentinel-2 detail tower as *privileged information*
and **served AlphaEarth-only with the detail gate forced off**. Sentinel-2 is
never read at inference — the composite fetch and the sliding-window features are
skipped entirely, and `probs_aef_only_matrix` never builds or runs the detail
tower.

**Detail tower = 78 columns.** Seven Sentinel-2 channels (blue, green, red, NIR,
NDVI, NDWI, brightness) at the plot centre, plus their mean and standard
deviation in a 3×3 window, plus built fraction at five radii — for 2018, 2024 and
their difference. 7×3 + 5 = 26 per year, ×3 = 78. Defined in
`twotower_lab.S2_SUBSETS["centre_m3s3_bf"]`; that dict is the single definition,
shared by the training ladder and the inference recipes so they cannot drift.

The feature table now carries **eleven** 10 m channels (S19 added EVI2, GRVI,
BSI, CI) and a subset is a choice on three axes — families, channels, years.
`s2_subset_columns` defaults the channel filter to `CHANNELS_BASE` and the year
filter to all three blocks, which is the *only* thing holding this recipe at 78
rather than 114. Anything reading the whole stat block instead of a named subset
must call `s2_base_columns`. `tests/test_s2_subset_axes.py` guards both.

**Two output reads, and they are not interchangeable.** `*_merged2.tif` is the
four-transition map and is the read for **whether** change occurred;
`*_coarse3.tif` is the nine-transition map and answers **what kind**. They
disagree on ~15% of change pixels because arg-max does not commute with the group
sum — this is expected, not a bug (S15). Class codes follow the *sorted* class
list, never the palette order: read the code→label mapping from the `.qml`
sidecar. Getting this wrong once counted stable Vegetation as change.

## Before you compare two maps

**A 5-seed ensemble reproduces itself at only ~0.84 change-class IoU** across
disjoint seed draws (0.8402 merged2 / 0.8362 coarse3 for the full-feature model
on Oslo). Compute that floor before reading any disagreement between two maps as
a real difference. Doing this wrong in the obvious direction — comparing model A
against model B across seed blocks without asking what each does against itself —
produced a false "this subset does not replicate" verdict in S18. Compare each
model's **self**-IoU first.

Change-pixel counts are a usable run fingerprint but are themselves a draw: they
move ±5% between seed blocks. Quote paper numbers from a replicated run.

## Environment

- Use `/home/geethen.singh/.pixi/envs/geo/bin/python` for anything with torch.
  The checkout's `.venv/` is empty, so `uv run` fails even though the README is
  written that way.
- **geo's torch is now 2.11.0+cu128 (2026-10-07), so the GPU works again.** The
  card is an RTX Pro 6000 Blackwell (**sm_120**); geo's old torch 2.5.1+cu121
  covered sm_50–sm_90 only and `infer_s2.py` died on the first op with *"no
  kernel image is available"*. It was upgraded in place with
  `pip install --no-cache-dir --upgrade torch torchvision --index-url
  https://download.pytorch.org/whl/cu128` (set `TMPDIR` off `/tmp` and `/home`
  — the 820 MB wheel fills both). The reproduce command above works as written:
  a 5-seed Oslo run is ~20 s. The separate cu128 venv (`phoenix-test`) is gone.
  `torchsort` is built against the old torch and no longer imports; nothing in
  `src/` uses it.
- **Never rewrite a large parquet at its existing path.** `/data/P-Prosjekter2`
  is CIFS. Rewriting `s2_features_habloss_recover.parquet` in place left the path
  permanently unreadable — `open`/`stat`/`unlink` all return EIO while `ls` still
  shows it — twice, and an identical file under a new name was fine. The S2 table
  is therefore `s2_features_habloss_recover_10m.parquet` (S19) with the
  seven-channel one kept as `..._c7_backup.parquet`. Write a new name.
- pandas is 3.x: parquet round-trips floats as nullable extension dtypes that
  reach sklearn as object arrays. Cast with `.astype("float64")` before fitting.

## The labelling deployment — the split is what a browser can see

`app/apps_script/Code.gs` and `app/config.js` are **source, not the running
deployment**, and reading them to decide whether the campaign is configured is
the mistake this section exists to stop. The script that answers `/exec` is a
*copy* pasted into the Sheet's Apps Script editor. What may be committed is
decided by one test — **does every browser that opens the app already have it?**

- **committed, and correctly so** (2026-09-04, the user's call): the `/exec`
  URL, the submit token and the expert roster, in `app/config.js`. The page
  downloads that file, so anyone who can open the app has all three; keeping
  them out of a public repo hid them from nobody and cost a dragged-in copy of
  `app/` that did not work. Neither is a credential: `/exec` has only the powers
  `Code.gs` grants it (append a row, read this campaign's rows, mint a one-hour
  read-only EE token), and the token is **anti-spam, not authentication** — it
  stops junk rows from whoever finds the URL and draws no line between experts.
  Rotate it in Script Properties and in `config.js` together.
- **never committed**: the Earth Engine **service-account key**, in that
  script's *Project Settings ▸ Script Properties* as `EE_SERVICE_ACCOUNT_KEY`.
  It is never in git and cannot be in the page — the SDK refuses a browser-side
  private key, which is the whole reason the token broker exists.
- Pages still overwrites `config.js` from the `LABEL_APP_CONFIG_JS` Actions
  secret at build time (`.github/workflows/pages.yml`), and a missing secret
  still fails the build. So the committed file governs a local serve and a
  dragged-in copy; the secret governs the published app, and **the two must be
  kept in step by hand.**

**So the file says what the source says, not what is deployed. Ask the
deployment, which is the only thing that can answer:**

```bash
curl '<exec-url>?action=ping'     # -> "token_required":…, "ee_service_account":…
/home/geethen.singh/.pixi/envs/geo/bin/python src/check_ee_service.py \
    --url '<exec-url>'            # 6 steps: mint, compute, maps, tile, dw24
```

`check_ee_service.py` exits non-zero unless every step passes; the `/exec` URL
and the submit token are in `app/config.js`. **Verified green 2026-08-28**:
`habloss-labelling@ee-gsingh.iam.gserviceaccount.com` mints, computes, creates
maps and renders `dw24` tiles — but only after `roles/earthengine.writer`,
because `roles/earthengine.viewer` grants `earthengine.computations.create` and
**not** `earthengine.maps.create`. Note what writer widens: the token this app
hands to every browser can then write assets in `ee-gsingh`, which holds the
RECOVER, nyvest and EWT folders. A custom role of `computations.create` +
`maps.create` restores the bound `Code.gs` assumed — every panel layer is a
public dataset, so the account needs no asset access at all.

## Where the reasoning lives

`docs/research/` is a ledger, not documentation — every entry is an experiment
with its verdict, including the negative ones. Read the foot of
`TWOTOWER_RESEARCH.md` before proposing an idea; the tested-negative list is long
and specific (MoE, noise injection, G-H sampling, distillation, endpoint
supervision, guided filtering, dot/normalised-difference features).

- `S2_DETAIL_RESEARCH.md` — the Sentinel-2 line and the final model (S16–S18).
  **S19 closes the channel axis**: four more 10 m indices (EVI2, GRVI, BSI, CI)
  are flat at 15 seeds and invisible on the map. What *does* move is the year
  axis — a detail tower given only the 2024−2018 differences drops stable
  built-up-read-as-vegetation by 0.012 in 14/15 paired seeds, in all four
  diff-only arms and no state-carrying arm — but it is a **ratio trade** (stable
  vegetation read as built-up rises) and, when built fraction is kept as a state
  to get the most of it, costs 18% of map edge density. `diff10_centre_m3s3_bf`
  (38 cols) reproduces the deployed map inside its own seed floor and is the
  arm to reach for if the detail block ever has to shrink.
- `CONFORMAL_TORCHCP.md` — the TorchCP method comparison. Two facts before
  touching conformal anything: **ECE/Brier/CRPS cannot distinguish conformal
  methods** (measured sd exactly 0.0 across 96 score×predictor×alpha cells — they
  score the posterior, which a set constructor does not touch), and **the
  marginal `SplitPredictor` covers `Cropland -> Nature` 13% of the time at a
  nominal 90%** while its marginal coverage reads a perfect 0.8999. LAC+Mondrian
  is confirmed as the right choice and reproduces `nested_conformal` to four
  decimals; Clustered and RC3P are tested-negative at K=9.
- `SPECIALIST_SPLIT_RESEARCH.md` — section V, and the one place N0's "that class
  is a labelling ask" is amended: a specialist trained on the four rare classes
  alone, composed with the base by the chain rule, takes `Artificial -> Cropland`
  from 0.000 to F1 0.314 at precision 0.52, on two bases, with a flat free
  control. Costs `Artificial -> Nature` recall and a second network at serving.
- `NOISY_LABEL_RESEARCH.md` — section T, closed and negative throughout. Before
  proposing any sample-selection method (co-teaching in any form, DivideMix,
  JoCoR): a small-loss criterion ranks **rarity**, not noise, on this target —
  a 10% forget budget drops 76% of the 46-plot transition and 1.3% of the
  4,200-plot one — and correcting that still loses to dropping rows at random.
- `../land_cover_change_model_report.md` — the shareable, collaborator-facing
  write-up of the deployed model (was `COARSE3_METHODS.md`). Rewritten
  2026-07-28 against `s2off_centre_m3s3_bf`; it is current, it is sent outside
  the project, and it must stay free of repo-internal names. Keep it in step if
  a number moves.
- `STATE_PRETRAIN_RESEARCH.md` — the pretraining *phase* on its own, validated
  LLTO (`src/statepre/`). Three things to know before touching it: **`block` is
  not a substitute for a location+spatial holdout here** — it reads 0.024 high
  and reverses the external-vs-endogenous ordering; **`siam_state_source="both"`
  wins the state read by +0.023 and LOSES the transition read by −0.019
  change-F1** (P7i, 5 seeds), so the pretrain pool stays `"external"` and this
  section is the standing example of a plot-level gain that does not transfer;
  and **the dataset axis is closed** (section V) —
  LUCAS is negative because it returns 66% of RECOVER's Cropland and 50% of its
  Artificial as Nature, and no reweighting, density control or fold count
  recovers it. Fold geometry is now cut on a fixed reference cloud
  (`fold_ref="reference"`); rows written before 2026-07-31 are `"union"` and are
  not paired against the newer ones. **§AA closes S2GAIA** (Zenodo 21883467) and
  is the template for vetting any new public dataset: it ships **no
  georeferencing at all** — the authors' own repo
  (`github.com/eugeniapapathe/S2GAIA`) says so in three files, and writes its
  `crs`/`tile`/`row_offset` manifest columns as empty strings — so nothing keyed
  on a point, every pool here and the deployed model's own AlphaEarth block
  included, can be built from it; and its multi-year labels are one frozen map
  plus an annual burn overlay, with **0** pixels in 279 M entering any built
  class, so not one instance of the commissioned transitions. Check both before costing an
  extraction. `src/probe_s2gaia.py` settles it over HTTP Range without
  downloading the 92 GB archive, which is the reusable trick.
  **§AB closes SwissCrop25** (HF `EOA-team/SwissCrop25`) and is the other half
  of the rule: it clears every bar S2GAIA failed — georeferenced on
  **EPSG:32632 at 10 m**, the deployed raster's own grid, pixel-aligned across
  2019–2025, fractional cover that reproduces our majority-of-a-pixel labelling
  unit — and is still negative, because its non-crop frame is a **swissTLM3D
  base map**: over six years the Artificial share moves +56 px in 1.34 M while
  340 px move the *wrong way*, so ~85% of its `-> Artificial` events are map
  edits. Its real signal is `Grassland <-> Arable Land` crop rotation, which is
  `Cropland -> Cropland` here. A register records what is farmed; developed land
  *leaves* it rather than changing class. **Two method rules from AB**: fix the
  pixel set before comparing year pairs — the confounded form of that test claims
  8.45x accumulation on data whose built-up class is flat (`--stage consistency`,
  never `--stage gap`); and a **kerchunk index is a random-access map** to an
  archive too big to fetch (4.76 TB probed with ~1 GB of Range reads, one read
  per tile because a tile's entries are contiguous).
  **§AC then ran SwissCrop25 as a *state* pool anyway** — AB's verdict is about
  transitions, and a base map is a poor change record but an ordinary state
  label, so the state question was run rather than inferred. Also **negative**:
  11,910 rows (within 4% of LUCAS), 20 and 50 folds, 5 seeds, and it **ties its
  own density control** (−0.0016 at 46/100 folds, +0.0017 at 125/250) — worth
  what duplicating GLanCE's existing rows in the same block is worth — while
  returning **63% of RECOVER's Cropland as Nature**, against LUCAS's 66%. Two
  unrelated European products failing identically is the strongest evidence yet
  that the Cropland/Nature boundary is **ours**, not theirs. AC3 is the new part:
  the grassland mapping is an arm on *identical rows*, worth +0.05 internally
  (Nature beats Cropland) and still negative in the union — and **dropping the
  ambiguous class is the worst arm of all** (82% of Cropland read as Nature), so
  on this boundary an ambiguous class is load-bearing.
- `PATCH_SAMPLING.md` → `ACTIVE_LEARNING.md` — the labelling campaign.
  `PATCH_SAMPLING` sizes round two at ≈1,250 patches; `ACTIVE_LEARNING` is the
  design **plus sections AL0–AL5**, the replay lab (`src/al_lab.py`, 25 arms,
  5 seeds × 5 spatial folds, read paired by `src/al_report.py`).
  **The paired floor on change-F1 is 0.016 — measure it before believing any
  acquisition result, most of them are smaller than that.** Four settled
  verdicts: the acquisition function is worth ≤ +0.02 change-F1 and decays to
  nothing by a 3,000-plot start, so **it is not the lever — more labels is**
  (+0.026 per doubling); **coverage and change-F1 are decoupled** (AL3 recovers
  1,202 withheld steep/bare/wet plots and moves change-F1 by nothing);
  **one-shot uncertainty sampling is worth exactly zero** and needs ≥4 batches
  (AL4); and chasing rare-class *retrieval* wrecks the model (`proto_sim`
  −0.046). Also: `Artificial -> Cropland`'s posterior never exceeds 0.191 in
  21 M pixels, so every model-in-the-loop score is blind to it by construction.
  Metrics in `src/acquisition.py` (numpy only, no torch).
  **Round one is drawn (2026-08-25)**: `cal_teach001`/`cal_qualify001` (25 each,
  `src/build_calibration_candidates.py`), `cov001` (75,
  `src/build_coverage_candidates.py` — deficit x *stable-class confusion* rate,
  novelty-ranked within stratum, Vendi 26.4 vs 18.9 random) and `rar001` (75,
  `src/build_rare_class_candidates.py` — weighted to scarcity, 20 each on the two
  classes the deployed map cannot reach). **They are separate batches on
  purpose**: coverage and retrieval move `natStab_as_art` in opposite directions,
  so one mixed batch cannot be attributed. `b001` is the equal-area **control**
  and was not redrawn — only its "demo" wording needs correcting.
  **`rar001`'s `Artificial -> Cropland` points come from `siam_s2off_state_pre`,
  not the deployed model**: on identical patches the deployed model returns 0
  patches holding a labellable hectare and the state-pretrained siamese returns
  12. A candidate generator is not a product and this does not re-open the
  deployed model. **§AL7 is the labelling instrument** — `app/label_app.html` (MapLibre + Esri Wayback, one
  file, Google Sheet backend), `src/build_label_batches.py`,
  `src/build_batch_evidence.py`, `src/label_rounds.py`, `app/README.md`. Batch
  size 100 and no schedule parameter are AL4/AL5, not defaults; the posterior
  renders collapsed because the errors being fixed are confident ones; `random`
  is a first-class channel because the 2x falsification test needs an equal-area
  arm in the same round.
  **Calibration batches come before any real labelling**, in two stages
  (`--stage teach` then `--stage qualify`) — reference answers never shown
  before the call, agreement read per **expert** *with the confusion pairs*,
  which is the only defence against three people labelling to three standards.
  **§AL8 made it safe for two experts**, and four of its findings are load-
  bearing. The annotation key is `(campaign, batch_id, point_id, expert_id)` end
  to end, and `expert_id` comes from the roster in `config.js`: a typed name in
  that key makes "Ann"/"ann"/"Ann " three experts and the agreement number reads
  a clean 100% over nothing. `tests/test_label_app.py` mocked the *documented*
  key while `Code.gs` implemented a shorter one, so the suite was green while
  production overwrote every second reading — the tests for this parse `Code.gs`
  itself, and a Python double cannot police a contract the JavaScript disagrees
  with. Overlap is a property of the batch file (`--experts e1,e2`), never a
  checkbox. Evidence is **baked at build time** because hosting is static and the
  loop must work with Earth Engine never signed in; only the S2 chips are live,
  and `growingSeason()` in the app must keep mirroring `growing_season()` in the
  builder or the filmstrip and the chart are two different seasons. **Every
  dataset in the UI shows its end year** — that rule is what caught Hansen
  `v1_11` (`lossyear` stops at 23) answering a question about 2024.
  §AL12 also: the chip scene cap counted **granules**, so a point in a tile or
  orbit overlap spent two of its twelve slots on one overpass —
  `distinct('DATATAKE_IDENTIFIER')` between the sort and the limit, both sides.
  And the view is addressable: `?point=&scheme=&w=` opens a colleague on the
  same point under the same stretch, rewritten by `goTo`/`applyChipVis`, with
  `expert` never added — that id is the other reader's.
  Two Earth Engine facts the builder cost three failed runs to learn:
  **EE evaluates in tiles**, so spatially clustered points batch and
  widely-spread ones must be mapped over independently — this draw is global, so
  batching 100 *or 20* of its points into one S2 request is `User memory limit
  exceeded` either way, and lowering the chunk does not fix a cost that is the
  spread. The unit is one request per (point, year); budget a 100-point bake at
  **~36 min**, not the ~2 the per-request timing predicts (EE rate-limits
  `getInfo`, so the thread pool buys little). And **`reduceRegions` names a
  single-band output `first`**, not by band name — that silently returned "no
  data" for six of the sixteen point-value rows. The Earth
  Engine panel is `earthengine` scope only and passes the
  project as `ee.initialize`'s **sixth** argument: `ee.data.setProject` does not
  exist in the SDK, and `cloud-platform` drags the app into restricted-scope
  verification for capabilities it never uses. It asks whoever signs in for the
  **project only**; the OAuth client id is a per-deployment constant with a box
  in the panel and a home in `config.js`, and **it cannot be borrowed** — not
  from GeoLibre's published default, not from anywhere. A Web client validates
  the JavaScript origin exactly, and an unregistered origin comes back as
  *silence*: the SDK sets no `error_callback`, so Google prints
  `origin_mismatch` inside the popup and it reads exactly like a blocked one.
  **§AL9 is the chip-latency and evidence work**, and two of its findings stop a
  re-litigation. The DIST-ALERT inspector this panel was ported from is **not
  fast on a cold pixel** — `c2c_ts_server.py`'s own docstring says "nothing is
  computed before a click; the cache fills lazily". It feels fast because
  somebody already paid: a previous click, or `scripts/warm_ts_cache.py` walking
  the pixel list **through the running server** before a review session. So the
  target is "do not make it a first look", and the technique — pay Earth Engine
  before the human does — is available to a static app and is what the prefetch
  now does. Measured: one mosaicked filmstrip request is **negative** (loses
  on 4 of 5 points — EE parallelises nine separate requests better than one big
  one), a cheaper cloud mask is inside the noise, and both arms of everything
  pile up at a ~35 s **concurrency throttle**. What works is a 12-scene cap
  (wins 9/10 points, 216 s vs 323 s, for a median 0.002 relative reflectance
  difference at the plot), prefetching the image **bytes** rather than only
  minting the URL, and colouring the chart dots and chip cells from the
  reflectance the batch **already bakes** — which needs no Earth Engine at all.
  Also: `.body` was both the flex layout row and the legend's inner text, so
  "What counts as what" had been rendering as three squashed columns since the
  layout landed; and class *names* use the `-ink` colours, never the 9 px swatch
  ones. ESRI annual land cover now runs to **2025** and `EVIDENCE_VERSION` is
  `ev2`, so batches baked before 2026-08-27 carry the older row set.
  **`src/build_batch_chips.py` is the `warm_ts_cache.py` analogue**: it bakes
  each point's nine years into one sprite (~3 MB per 100-point batch per scheme)
  so a point costs one static file and no Earth Engine. Note the inversion — one
  mosaicked request LOST live, because EE parallelises nine requests better than
  one, and is exactly right baked, because a static file has no scheduler.
  Everything degrades to the live path (no bake, unbaked scheme, different
  width, unknown `version`, 404), and `parseBatch` is an **allow-list**, so any
  new batch-level key must be added to it or it is dropped silently.
  **§AL10 is the display ramp**, and it is the answer to "why is the chip one
  colour". The fixed `min:0,max:3500` is one ramp for a **global** draw and it
  saturates: 55 of 900 cells more than half-saturated, 38 more than half-floored,
  101 more at sd<6, median 98th percentile **252 of 255**. The ramp is now
  measured per point (`chips.stretch`, p2–p98) and read by **both** sides —
  `combo_bounds()` in Python renders the sprite, `comboBounds()` in JS paints the
  tint and mints the live request; `tests/test_chip_ramp.py` runs the JS in node
  against the Python. Two tested-negative: **per-band bounds** (a decorrelation
  stretch — moves hue, which the legend teaches as a convention, and turned
  green fields magenta) and any **narrow** ramp (turns inter-year atmospheric
  drift into full-scale colour swings — an unchanging desert cycled through six
  colours; a filmstrip that manufactures change is worse than a flat one). One
  affine transform on all three channels, shared by the nine years. Also §AL10:
  all four three-band schemes are baked, the **whole batch** is warmed rather
  than a window (a window is a *quota* compromise and the wrong shape for a
  static file — it never covers stepping backwards), and the **dense series is
  baked too** (`src/build_batch_dense.py`, ~10 KB/point sidecar) and on by
  default. The panel now leads with the spectral profile and the index series,
  and the other products are **collapsed at the foot**: the labels are training
  data for a 10 m model, so twenty-three rows of somebody else's confident
  classification at the top of the panel is an anchor.
  **The same silence had two more instances, both now closed.** A re-bake writes
  new pixels to the SAME paths, so `chips.built`/`dense.built` is stamped on the
  URL as `?v=` — without it a warm browser or CDN serves the old sprites and it
  looks exactly like the re-bake failing. And six conditions drop the chip strip
  to live EE, all producing an identical strip of flat tints: `chipBakeMiss()`
  names which. For the **Earth Engine overlays**, `getMapId` validates the
  *request* — a bad band name, an empty collection, a memory limit or a rotated
  token all mint fine and fail per **tile**, which MapLibre reports on
  `map.on('error')` and the app sent to `console.warn` and nowhere else.
  `eeTileError()` reports it and `eeTileReason()` GETs one tile to recover EE's
  own sentence (MapLibre loads rasters as images, so `AJAXError.body` is empty).
  Note when debugging that `dwbuilt`/`obtemporal` are **masked differences** — a
  transparent result is the correct answer at a stable point; use `dw18`/`dw24`
  to test whether overlays work at all.
  **§AL11 is the pre-pilot pass (2026-08-31), and one item in it changes what a
  label MEANS.** The unit is **majority cover of one Sentinel-2 10 m pixel** —
  the rule the original sampling used. The brief said the opposite ("judge the
  point, not the whole square") and *nothing drew a footprint*: the marker was a
  2.6 px dot in screen pixels, identical at every zoom. **§AL12 then fixed the
  geometry**: a 10 m square *centred on the point* is not a pixel of anything —
  it straddles four and covers none — so the definition is now the **snapped
  pixel**, `src/label_cell.py` (UTM of the MGRS zone, floored to a multiple of
  10 m; the 32V and Svalbard exceptions matter, the study area is Norway).
  That grid is not a choice: the deployed raster is written on it
  (EPSG:32632, 10 m, origin an exact multiple of 10). `s2Cell()` in the app is
  the same definition in JS, checked against Python in node by
  `tests/test_label_cell.py`; a batch bakes its cells (`cell`, and
  `parseBatch`/`normalisePoints` are allow-lists) and the baked one wins.
  Everything that reads the cell must move together — map layer, brief, chip
  marker, and the dense series, which is now `reduceRegion` over the **point**
  at scale 10 (the containing pixel, no geometry to get wrong; bake
  **`dense2` → `dense3`**). The chip's red ring was `max(width_m*0.02, 6)` m —
  6× the cell's area and it moved with the width slider; it is now a white
  locator with the red cell painted inside. The centre **dot is gone**: it said
  "judge this point" in the only language a map has. **b001's bakes predate all
  of this and must be re-run.** **Confidence (1/2/3) is now required** to save
  a real call — those keys were always bound and merely untaught — but not on the
  `uninterpretable` path. Four silent losses closed: dropping an **export** back
  in ran `adoptBatch` and replaced the batch's points with only the labelled ones
  (it now restores, branching on content); the outbox dropped acks **by key**, so
  a correction made mid-flight was deleted and marked synced (`add()` replaces
  the object, so identity *is* the revision check — no wire protocol needed);
  progress divided by `S.points.length` rather than the expert's own workload;
  and "second readings" claimed another expert had already called the point,
  which nothing knows. Also: the map's ⓘ did nothing because the app's
  **`details > summary`** element selector was restyling MapLibre's compact
  attribution control; chart dots are now the colour that year's **chip cell**
  is (reversing AL10 — see AL11.5 for why); EOX **Sentinel-2 cloudless 2018 and
  2024** are basemaps, being the model's own sensor and pixel at exactly the two
  years called; Carto Positron removed. **b001 was re-baked onto `dense3` and
  `chip3` on 2026-09-04** and the deploy workflow now checks the bake *version*
  against the constant the app reads, not just that the directory exists — the
  gap that shipped `ev1`/ESRI-2023 against an `ev2`/ESRI-2025 builder. That
  re-bake also found a bug worth knowing: `build_batch_chips.py` bakes the four
  schemes in one process and carries the batch between them for the cached
  ramp, so **scheme one's meta stamped the new version and schemes two to four
  read their own old sprites as current** — a batch stamped `chip3` with three
  quarters of its pixels drawn by `chip2`, which the app cannot detect because
  the stamp is all it can check. `main()` now reads staleness once, before the
  loop, and `tests/test_chip_ramp.py` holds it — with Earth Engine stubbed,
  because `--dry-run` returns before the stamp is carried and cannot see it.
  **Still open**: index filmstrips are offered in the scheme picker but not
  baked, so NDVI/NDMI/NBR drop all nine years to live EE.
  **§AL13 is the filmstrip and the capture date (2026-09-11), both from the
  user using the app.** The lightbox is now a **frame stack on a fixed square
  stage** — one decoded `<img>` per year, kept, over the baked sprite — with a
  **play button** (Space/`P`, 0.2–2.0 s, a year ruler). Every step used to
  blank the img, swap in the sprite *at a different size*, and then reveal the
  new img on `src =` rather than on decode: four repaints and two reflows per
  arrow press, and re-run in full when stepping back. None of it was Earth
  Engine. Play is a `setTimeout` **chain**, not an interval (an interval runs
  ahead of its pictures), prefetches two at a time in play order, and skips
  years with no composite — EE renders those black, which reads as broken.
  The nine prefetched frames are the **12-scene capped** composite and only the
  year being read is upgraded to uncapped — nine uncapped ones cost minutes of
  EE per open for AL9's median 0.002 reflectance difference, so the old
  "an enlarged year is waiting on purpose" rule holds for one year and not nine. And
  **"no capture date" was Esri's 15 m global base being reported as one**:
  `hits.find(Boolean)` took the first metadata sublayer that answered, and the
  base layer answers *everywhere* with a null date, so it beat the dated scene
  in a band that was never probed (nothing finer than the working zoom ever
  was, and band 12 was skipped). Now: two waves, dated rows only, band nearest
  the working zoom, and `{date: null, base: true}` recorded as *"no dated
  survey"* — which is an answer, not a failure. Measured 5 of 120 reads on
  round one's draw, all genuine Arctic base-map points.
  `tests/test_wayback_meta.py` runs the app's own JS in node against rows
  recorded from the live service.
  **§AL13.4: the basemap picker, the Wayback switch and the Earth Engine layer
  buttons are now MUTUALLY EXCLUSIVE** (`useMapSource`, re-entrancy guarded;
  Wayback is switched through `wb.setOn`, which goes through the checkbox's own
  handler rather than duplicating its teardown). Fixing the z-order earlier made
  it *predictable* which layer covered which and did not stop one covering
  another: choosing `Sentinel-2 cloudless 2018` with the archive on changed
  nothing on screen, because Wayback is opaque and above every basemap. All
  three cards now carry the same **"on the map:"** read-out naming the Wayback
  *release*, because the fault is working in one card and not being told another
  owns the map. The one case that cannot be literally satisfied and is stated
  instead: there is no "no basemap" state, so an EE layer is still drawn over
  the basemap (it is a semi-transparent, often masked prior) — picking one turns
  the *archive* off.
  **§AL13.5: the panel width is a share of the window** (`panelBounds()`, 32%
  preferred, floored 320, capped at 46% and 680; `--panel-w` is also declared in
  CSS as `clamp(320px, 32vw, 680px)` so the FIRST PAINT is already adaptive —
  the two are one contract). A stored width is **clamped, not overwritten**, so
  undocking does not lose the width chosen for the dock. And **turning the
  archive on now opens the swipe split at the two endpoints for that location**
  (`wbSnapToTargets`, both stages, so `wbSnapRefine` moves each side to the
  release whose *capture* date at that point is nearest its target); it used to
  give one release — the NEWEST, serving 2025/2026 against a 2018 question.
  **Test-method note**: the first version of those tests seeded `wb.releases`
  from the test and was a race against `wb.warm()`'s real fetch, which usually
  won. Route the request and let `ensureLoaded` build the list. Seeding state
  the code under test also fetches is a coin toss, not a stub.
  **§AL13.6 fixes what using that found.** The swipe's two date labels were
  **behind the furniture**: `.wb-swipe-label` is a child of `#map`, which is
  FULL WIDTH (the panel is a layer over it), so `right: 10px` put the right-hand
  date under the panel and `bottom: 34px` put the left one under the filmstrip —
  reported as "the right side does not show up", which is what it was. The
  obvious repair also fails: `#ctrl-right` spans x 651-951 over almost the map's
  full height, so there is **no free space in the right half** while the Map
  controls card is open. Both dates are now one row at **top-left** with ◀/▶
  carrying the side, z-index 3 (under the panel — outranking it turns "hidden"
  into "a pill over the form"). Also: **`wb-local` is checked by default** (196
  releases → 14 with distinct local imagery at b001/p0000), and it runs in two
  passes with the snap — snap by release date (instant), walk the tilemap, snap
  again inside what survives, because the filter decides what `wb.view` holds
  and `wbNearestRelease` picks out of `wb.view`. The dates MOVE a few seconds
  after switch-on and that is correct. **AL13.4's "on the map:" read-out is
  removed** by the user's call — the diagnosis was right, the remedy was one
  thing too many; the exclusivity stays.
- `LABEL_POLICY_RESEARCH.md` — how to turn the double-read audit and round one
  into training labels, tested on the **four-class Nature ensemble**
  (`infer_nature4.py`, read at nine and four classes), 15 seeds, fixed test
  labels. **No label policy moves either read**: agreement filters cost the rare
  nine-class transitions (S6 −0.014), grouping and vote weights are flat. Its
  one large effect — `Artificial -> Cropland` 0.02 → 0.30 under "single-label
  points at 0.5" — is **class weighting**, proven by a 2×2 (W1um reproduces it
  with no agreement information, U50cm kills it with the class mix held).
  Dosed on its own, `A->C` x2.5 (**W1ac25**) takes it to F1 0.53 / AP 0.46 with
  every other class and the four-class read flat, beats the O3 cost gate and
  composes with it. **It replicates on a fresh seed block** (+0.059 macro-9,
  15/15) and is the candidate, awaiting the user's map read:
  `infer_nature4.py --arm 20261118b/W1ac25` (S0 through `--arm` reproduces
  `nature4_20261012_120317` pixel for pixel) puts ~2.5% of `xian_slide4` and
  0.03% of Oslo into `A->C`, mostly out of `C->C`, self-IoU ~0.8. The same dose on
  `Cropland -> Nature` is **negative** — a recall/precision trade with no AP rise
  that costs four-class gain F1 0.01–0.05. `fit(sample_weight=, known=)` carries row weights and a known-level mask
  through every loss term; the ensemble's gate is Nature change (loss/gain) vs
  not, so `Cropland -> Artificial` is on the stable side.
- `EXTERNAL_POOLS.md` — section XP: every tested external dataset (EU land take,
  the LUCAS panel, WSF old cells, Tyukavina) added to W1ac25 one
  (pool, class) cell at a time, under the harm rule at 15 seeds. **Stable
  Cropland/Nature cells fail from every pool, even mix-neutral**; this is the
  boundary conflict again. Passing cells **do not compose** when each keeps its
  own dose (C11: loss −0.017), because the cost tracks a class's total added
  weight. **`Cq11_05`**, with one budget per class at 0.05, is the only
  composition that passes. It costs −0.004 macro-4 and buys 1.9 points of global
  coverage, mostly built-up. Coverage (`src/coverage_metric.py`, independent
  sample s1): 10.0% of land is uncovered; all 28k external rows bring that to
  7.7%. The remainder is water/ice and desert/bare/mountain, where no pool has
  rows.
  **XP5/XP6**: the failed stable cells at `known = 0` (gate only):
  - Stable Nature passes.
  - Stable Cropland still fails, so that conflict is about change (regrowth that
    a register still records as farmed), not the class definition.
  - `Cq11_05G50` (Cq11_05 plus gate-only stable Nature) scores best: macro-9
    +0.004, 9-class clean accuracy +0.010.
  - But on uncovered patches it moves the map beyond the seed floor: Colorado
    10% N→N becomes A→A. Cq11_05 stays inside the floor except on Altiplano
    (−28% Nature loss).
  - Patch AOIs are `cov_p00xx` in `infer_nature4.EXTRA_AOIS`.
  - **The CIFS share is case-insensitive**: arm names that differ only in case
    (`Cq11_05G`/`Cq11_05g`) are the same file.
  **XP7** (the user's map read): Arizona `cov_p0026` loss is all false.
  - Hard negatives from it (`build_hard_negatives.py`, 480 rows) at **weight
    0.1 on W1ac25 (`H_a10_W1ac25`)** pass, erase it (48k → 10 px), and stay at
    the seed floor elsewhere.
  - At weight 1 they fail. On Cq11_05 they fail at every dose.
  - Cq11_05's Altiplano loss cut removed *correct* loss, so the external pools
    are out of the candidate.
  - River banks and missed small changes go through `--polygons` marks.
  **XP8** (more map reads): the **new best is `H_p47ra05` served with
  `infer_nature4.py --sharpen 1.0`** (read the `*_sharp.tif` maps).
  - The model is `H_a10_W1ac25` plus user-judged false change from random
    patches p0004 and p0007, the latter a bare river bed, each at weight 0.05.
  - `--sharpen` is a stable-only unsharp decode: `A->A` <-> `N->N` swaps only,
    change pixels never touched. An unrestricted one inflates change by 25–47%.
  - ZCA whitening of AlphaEarth is negative, worse when calibrated on
    confident rows.
  - Hard-negative rows fix only their own landscape: p0011's river is cosine
    ~0.4 from p0007's (`src/embedding_similarity.py`). Each added patch costs a
    little gain and `A->A`.
- `WSF_POOL.md` — the WSF Tracker (source.coop `mindearth/wsf`) as an automatic
  `-> Artificial` pool. **Negative**: −0.036 change-F1 and −0.119 stable built-up
  recall (5/5), and −0.025 below its own density control. ~40% of WSF "onsets"
  are read by the deployed model as already built in 2018 (WSF catching up at
  settlement edges). WSF stores only the first-detection epoch, so it can never
  supply `Artificial -> *`. Human-candidate use (1a) is still open. **W5: WSF
  built-by-2018 as stable `Artificial -> Artificial` is the first non-negative
  arm**. **W6** (after an external review, fresh draws, controls matched per dose):
  onsets are closed (even filtered: −0.013/−0.024 change-F1 at 560/1,120 rows/fold);
  stable cells replicate as a **ratio lever**: +0.034 built-up recall and −0.019
  built-up read as vegetation at ~560 rows/fold (5/5), change-F1 and 9-class macro
  flat, paid by +0.008 vegetation read as built-up (5/5); it saturates there and
  turns over at 2,241. Compare with Mondrian conformal before anything moves. Sentinel-2 extraction: keep `--cache-dir` OFF the CIFS drive (36x)
  and ≤ 16 workers (Element 84 bans at 128); CDSE is 2018-inconsistent with the
  base table (reprocessed N0500) and ~20 s per window.
  `fit(..., fine_known=)` (merged2-only rows) and `src/aef_points_sourcecoop.py`
  (AlphaEarth at points from source.coop, parity-checked) came out of it.
- The two stable-class map errors — mountains read as `Artificial -> Artificial`,
  wetlands as `Cropland -> Cropland` — are diagnosed in `ACTIVE_LEARNING.md`
  §AL-T. **The mountain one is a bare-ground error, not a slope error**: the
  misread rate *falls* with slope (0.096 at 0–1° → 0.022 above 12°) and rises
  3.1× on WorldCover `bare`, where the model is more confident when wrong. Bare
  land is 17.4% of the globe and 6.6% of the label set. `change_f1` cannot see
  either error — both sides of both are stable classes.
- `AUTORESEARCH.md` — the rules the ledger is kept under. **3 seeds minimum
  before any verdict, 5 before calling a win.** Sub-1pt differences at 1 seed are
  noise, and verdicts on this model have reversed between 3 and 5 seeds, between
  5 and 15, and between seed blocks.

## Things that are settled and cost time to relitigate

- The AlphaEarth `diff` block is **not** redundant despite being a linear
  function of the 2018/2024 blocks — removing it costs −0.048 change-F1.
- 30 epochs is a floor, not a budget: 20/15/10 give −0.028/−0.044/−0.048.
- `tower_dim` is not the serving cost; the hard-coded 1024/512 hidden widths in
  `_TwoTowerTrunk.tower` are.
- Spatial smoothing of the output raster — gates, fusion, guided filtering —
  removes change pixels first, every time. Fix inputs or uncertainty instead.
- Oslo has **zero** labelled plots inside the AOI. Nothing about that map can be
  scored; structure metrics and IoU are all that is available there.
