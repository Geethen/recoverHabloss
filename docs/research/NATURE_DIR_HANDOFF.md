# Handoff: raise class-wise accuracy of the four-class Nature-direction level

Read `CLAUDE.md` first (final model, environment, CIFS rule), then the foot of
`docs/research/TWOTOWER_RESEARCH.md` (the tested-negative list), then this.

## The problem

A first level for the hierarchy that asks about direction relative to Nature,
read from the 2018/2024 AlphaEarth pair:

| class | transitions (coarse3) | base-plot count |
|---|---|---:|
| loss | Nature -> Cropland, Nature -> Artificial | 626 |
| gain | Cropland -> Nature, Artificial -> Nature | 237 |
| stable | Nature -> Nature | 2,532 |
| other | no Nature at either date (Cropland/Artificial stable or swapped) | 3,019 |

Goal: raise **class-wise** accuracy (recall and precision per class), above all
the two change classes, without giving up stable/other. "Accuracy" alone is
dominated by stable + other (95% of plots) and hides the problem.

## Harness (already built, working)

`src/nature_dir_lab.py` — `python src/nature_dir_lab.py --seeds 3` (geo env:
`/home/geethen.singh/.pixi/envs/geo/bin/python`; `uv run` does not work).

* The level is **read off the deployed network's nine-class posterior** by
  summing the classes in each group. There is no dedicated head yet.
* Test rows: all 6,414 base plots, out-of-fold on the lab's own spatial folds
  (`load_context().view("full").folds`). Training arm = base train rows + a pool;
  a pool row joins fold k only if its 20 deg `block_id` is not a test block of
  fold k (round1_refit's rule).
* Model: the deployed recipe, `s2off_centre_m3s3_bf` (AlphaEarth + 78-column
  detail tower as privileged information, gate forced off at test).
* Output: `data/analysis_results/nature_dir_lab/per_seed.csv`. Metrics per class
  (`rec_*`, `prec_*`, `n_*`), `acc`, `bal_acc`, `macro_f1`, and `dir_acc` (loss
  vs gain among plots that truly are one of them).
* Arms: `base`, `b1` (round-one, 144 Dina-adjudicated points), `b1_ty`
  (b1 + Tyukavina pool), `b1_pasture`, `b1_na`.

## Baseline (base arm, 3 seeds, mean)

| class | recall | precision | F1 |
|---|---:|---:|---:|
| other | 0.882 | 0.680 | 0.768 |
| stable | 0.628 | 0.845 | 0.720 |
| loss | 0.355 | 0.473 | 0.406 |
| gain | 0.243 | 0.401 | 0.303 |

accuracy 0.707, balanced accuracy 0.527, macro-F1 0.549. Seed sd of per-class
recall is 0.005-0.035. **Direction is not the weak part**: among plots that are
truly loss or gain, loss-vs-gain is right 87.5% of the time (863 plots). The
weakness is *detecting* change: loss/gain plots are mostly absorbed by `other`
(and stable Nature by `other` too, the Cropland/Nature boundary).

Dropping `other` (3-way on the 3,395 plots that involve Nature) gives accuracy
0.786 and loss recall 0.72 — a different, easier question; do not mix the two.

## What the training pools did (this session)

Pools: round-one batch (144), and the Tyukavina et al. 2026 tree-loss-driver
pool (`docs/research/TYUKAVINA_DRIVERS.md`, files in
`data/external/tyukavina2025_drivers/pool/`): 200 settlement/commercial cells
confirmed built by the WSF Tracker (Nature -> Artificial) and 1,065
forest -> pasture cells (Nature -> Nature; pasture is LUCAS grassland = Nature,
the user's call).

* Effects on the four-class read are **at or below seed noise** except: the two
  pasture-containing arms cost accuracy (-0.005/-0.006, 0/3 seeds better),
  lower stable recall by ~0.03 and raise gain precision by ~0.04.
* On Oslo the full pool flips ~113 k pixels stable Nature -> stable built-up
  (change IoU 0.73 vs a 0.84 self-floor). Unscored; cause is likely a
  distribution shift from 1,265 mostly tropical rows against ~6.5 k base rows.
* Data is not the lever here. Prior ledger result: **more labels is, +0.026
  change-F1 per doubling**; pools from other products have all been negative
  (LUCAS, SwissCrop25, S2GAIA, WSF onsets).

## Rules that bind

* 3 seeds minimum before any verdict, 5 before calling a win; read **paired**
  deltas; measure the self-floor first (AUTORESEARCH.md). Verdicts here have
  reversed between 3 and 5, and 5 and 15 seeds. This session's numbers are 3
  seeds and have **no density control**.
* Fold geometry: use the lab's folds (`fold_ref="reference"`); `block` CV reads
  0.024 high and reverses orderings. Quote the fold count.
* Do not substitute another recipe for the deployed one in a comparison, and do
  not re-open the deployed model. The first level is a **new head/readout**;
  the deployed map and the two-read rule (merged2 for whether, coarse3 for what)
  stay as they are.
* Never rewrite a large parquet at its existing path on /data (CIFS poisons the
  path); write a new filename. Cast pandas extension floats with
  `.astype("float64")` before sklearn.
* The working-tree `src/twotower_lab.py` was restored to HEAD this session (the
  1 Oct edit had undone S19 and lacked `s2_base_columns`; the old copy is in the
  session scratchpad). `s2_subset_columns` must give 78 columns for the
  deployed recipe — `tests/test_s2_subset_axes.py` guards it.

## Ideas, ranked, with what the ledger already says

Untried, most promising first:

1. **A dedicated four-class head** (or a first level inserted ahead of the
   existing hierarchy) trained with its own loss, instead of summing the nine
   classes. Compare against the summed read at equal seeds.
2. **Per-class decision costs / thresholds on the four-class posterior**, fitted
   with nested CV. This is the lever that has worked on this model: the O3
   coarse3 cost gate breaks a dead class for free, and the stable-Artificial
   cost gate lifts recall +0.035 free. Also Mondrian (per-class) conformal; the
   marginal `SplitPredictor` hides rare-class failure (13% coverage on
   `Cropland -> Nature` at a nominal 90%).
3. **Class-balanced / `cb_focal` weighting** — moves the ratio of errors, not the
   sum, and set the best stable-built-up number in the ledger.
4. **A tail specialist** for loss and gain, composed by the chain rule (took
   `Artificial -> Cropland` from 0.000 to F1 0.314 at precision 0.52).
5. The `other` sink: loss/gain/stable all leak into it. A binary
   "involves Nature?" stage ahead of the direction split is a cheap thing to
   test; the leak is the Cropland/Nature boundary, so expect a label-noise
   ceiling there (experts split ~10%; see `cropland-nature-label-noise`).

Tested negative — do not repeat: mixture-of-experts, noise injection, G-H
sampler, distillation, endpoint supervision, guided filtering/any output
smoothing, dot/normalised-difference features, bigger encoders (capacity is not
a lever), small-loss noisy-label selection (co-teaching, DivideMix, JoCoR),
cRT / prototype head, extra S2 channels (EVI2, GRVI, BSI, CI are flat), `block`
CV, `siam_state_source="both"`, and every external-dataset pool above. The
differenced-S2 year axis (`diff10_centre_m3s3_bf`, 38 columns) is a ratio trade,
not a free gain.

## Suggested first moves

1. Add the nine-class-summed read to the ledger as the baseline with 5 seeds, and
   record its self-floor across disjoint seed blocks.
2. Fit per-class costs for the four-class posterior with nested CV (idea 2);
   it is the cheapest and has the best track record here.
3. Only then train a dedicated head (idea 1) and compare paired.
4. Report per-class recall AND precision every time; a gain in one class that
   comes from over-calling it shows up as precision falling.

## Results — loop of 2026-10-09 (`src/nature4_lab.py`, `src/nature4_equal.py`)

15 seeds per trained arm (5 for the rescored `hier_lab`/`combo_lab`/
`single_model_lab` caches), the lab's 5 spatial folds, gate-off read. Outputs in
`data/analysis_results/nature4_lab/`; the page is built by
`src/build_nature4_artifact.py` from `paired_s15.csv`, `paired_ens_s15.csv` and
the hand-written `experiments.json`. A freshly trained `base` seed 0 is
bit-identical to the cached `hier_lab/deployed_seed0`, so cached and trained
seeds are one recipe.

* **Floor**: `base_b` (seeds 100–114) −0.002 macro-F1 per seed, −0.004 as 5-seed
  ensembles; two base networks averaged = one (−0.001).
* **Win, one network**: `middle="natother"` — the four-class level *is* the
  natother middle level. +0.008 macro-F1, 15/15, no class worse; holds at equal
  network count (+0.008, 14/15). Middle weight 2x/3x adds nothing.
* **Best, two networks**: average the four-class posteriors of natother and
  `flat4` (a network trained on the four-class target). +0.015 per seed (15/15),
  +0.017 on ensembles (3/3), F1 loss +0.022, gain +0.016, stable +0.028, other
  +0.001. Beats each recipe doubled (+0.008/+0.012) — recipe diversity, not
  network count. Mechanism: recall moves out of `other` into the Nature classes
  (loss 0.36→0.42, gain 0.24→0.29, stable 0.63→0.71), precision of those dips,
  other's precision rises.
* **Ratio trades, not wins**: nested per-class costs (+0.014, but other −0.013
  every time; guarded so other/stable may not fall it keeps +0.002); fine-level
  class weighting (`cb_levels="fine"`, cb_focal or weighted CE); `flat4` alone.
* **Negative**: cb_focal on all levels (−0.033, 0/15), a separate
  "involves Nature?" stage (−0.019), unweighted logistic recalibration (gain F1
  −0.22), loss/gain block head, and every rescored cached arm.
* **Epochs**: natother at 45 is +0.010 but gain flat; 60/80 epochs lose gain
  (−0.018/−0.024). 30 stays.
* Stopped after three rounds (epochs, fine-level weighting, 3-network stacks)
  failed to beat natother+flat4 — the AUTORESEARCH stop rule.

## Round 2–3 — data, imbalance, modern architectures, LUCAS panel (2026-10-09)

Target set by the user: F1 >= 0.65 per class. New code: `src/nature4_zoo.py`
(TabPFN / CatBoost / LightGBM / kNN members), `src/nature4_pool.py` (extracted
pools + synthetic transitions; null check with zero pool rows is bit-identical to
the lab), `src/nature4_cmp.py` (paired comparison of any stack; `classw:` prefix =
nested per-class member weights; log in `nature4_lab/cmp_log.csv`),
`src/lucas_panel.py` (LUCAS 2018->2022 panel and its pool).

* **Ceiling first**: on the 76 double-labelled plots two labellers agree on the
  transition 54% of the time (RECOVER-only 35%); inter-labeller F1 on gain is
  0.36 (29 pairs). Gain at 0.65 is above what these labels can measure.
* **Win, one network**: the section-N siamese encoder with the natother level
  (`siam_s2off_kwargs(..., siam_cos_weight=0.3, siam_cos_margin=0.3,
  middle="natother")`): +0.020 macro-F1 vs two base networks, 15/15, no class
  worse. With the vegart middle level it loses loss F1 −0.06.
* **Win, two networks**: siamese + plain flat4, 0.580, +0.006 over two siamese
  networks (15/15). A siamese flat4 is worse — the diversity is the encoder pair.
* **Best**: `classw:siamcos_nat+flat4+siamstate_base`, 0.589, +0.009 over the
  two-network stack, 15/15; loss 0.488, gain 0.337, stable 0.764, other 0.767.
  Plain averaging of the same three is −0.004 (1/15).
* **Negative/flat**: TabPFN (best stable/other, weak gain), GBMs and kNN (gain F1
  0.05–0.11), WSF/Tyukavina/round-one pools (≤ +0.003, −0.002 on the siamese
  stack), synthetic transitions by embedding recombination (gain −0.04/−0.07).
* **LUCAS panel (closed, negative)**: JRC harmonised 2018 joined to Eurostat
  2022 microdata on POINT_ID gives 111,747 twice-observed points (2,203 loss,
  1,842 gain). Note: 2022 fills `SURVEY_LC1_PERC` only for cropland — filtering
  on it silently drops every non-crop point. Model-free check: median AlphaEarth
  |diff| at LUCAS change points 0.30–0.45 vs 0.29 stable (RECOVER change
  0.54–0.62). As training rows every tier is 0/5 vs the stack, gain −0.04 to
  −0.19; filtering to embedding-visible changes is still 0/5. In Europe gain
  precision collapses (0.25→0.09), elsewhere gain recall falls.

## Round 4 — hierarchy ensembles, MoE gate, LUCAS tested on LUCAS (2026-10-09)

* **Hierarchy ensembles**: equal averaging over Vegetation/Artificial, Natural/
  Other, direction and flat dilutes (0/5); class-wise with `direction` added is
  0.593 vs 0.591 — saturated.
* **MoE gate** (input-dependent weights over member networks, nested): best
  0.584, below class-wise 0.591; per-plot gating overfits. Negative.
* **LUCAS transfer test** (`src/lucas_transfer.py`; LUCAS folds on a 2° grid,
  RECOVER on the lab folds, 3 seeds). LUCAS predicts held-out LUCAS at macro
  0.54 (loss 0.57 / gain 0.42) — it is internally consistent — while a
  RECOVER-trained model finds loss 0.03 / gain 0.00 of LUCAS change and a
  LUCAS-trained model scores 0.35 on RECOVER. Definition mismatch, not quality.
* **Land-use legend** (`lucas_panel.py --legend lu`: grassland under U111/U112/
  U113 -> Cropland). Closes ~2/3 of the damage (0.530 -> 0.549 on RECOVER) and
  makes states agree (Copernicus `other` F1 0.44 -> 0.82 for a RECOVER model),
  but change still does not transfer. 69% of LUCAS 2018 grassland is U111.
* **Copernicus polygons** (both years: 2018 `COPERNICUS_CLEANED` ∩ 2022
  `POINT_COPERNICUS`, 20,955 points; AEF for 2,201): same pattern; 200 of 233
  losses are Nature->Cropland (rotation), median |diff| 0.47 vs 0.43 for stable
  cropland. The 2022 radpoly CSV does not parse with pandas (WKT breaks rows) —
  use the Eurostat flag or the gpkg.
* **LUCAS as a separate expert** (`src/lucas_expert.py`): −0.003 to −0.006 (1/5).

## Round 5 — the campaign cribsheet (2026-10-09)

The labelling app's "Full definitions" link (Google Doc
1tofoeCzcGfMgpGNCG296d0eoi5a6TuqzoXpDJkNVOA8) says labels follow the LUCAS
typology and that habitat loss **includes loss of forest cover from logging**;
Cropland includes B55 temporary grassland; Artificial includes A22 roads;
grassland and bare land are Nature.

* **The level above was defined against the campaign.** 189 RECOVER plots are
  `Nature - forest -> Nature - other` (logging) and were scored stable.
  `src/nature4_crib.py` (`NATURE4_DEF=crib`) relabels them `Nature -> Logged`
  (loss). Training to that target lifts loss F1 ~+0.10; best under the
  cribsheet: class-wise siamese + flat4 + natother, macro 0.599 (loss 0.552,
  gain 0.343, stable 0.736, other 0.765). **Use this definition from now on.**
* **LUCAS was mapped against the campaign too.** The drop list inherited from
  `build_state_labels` (A22, B55, E30, F40, bare land, water) is wrong here.
  `lucas_panel.py --legend crib` maps every code; `--legend crib2` also sends
  F40/E30 under U111/U112 use to Cropland and drops B55<->E flips. With crib2,
  a RECOVER model finds Copernicus LUCAS loss at F1 0.43 (0.04 before) and the
  stable classes agree; gain never transfers (25% of LUCAS gain is a field
  caught bare/fallow, 12% B55->E20).
* **Every pool test before this conflated label conflict with class-prior
  shift.** Adding many no-gain rows lowers gain's prior; compare pools under
  the nested cost read. Cleaned Copernicus LUCAS without gain rows is then
  about neutral (natother 0.581 -> 0.582, siamese 0.599 -> 0.586), and not
  positive in Europe alone.
* Gotcha: `pgrep -f <script>` inside an until-loop matches the loop's own
  command line; match the python process instead.

## Round 6 — under the cribsheet: S2 differences, sweep, pretraining, context (2026-10-10)

Arms are composable in `nature4_lab.py`: `<recipe>__s2=<subset>__<kwarg>=<val>`,
`statepre_<glance|lucas|both>[_flat]__...`, `__ctx=5`. All `NATURE4_DEF=crib`.

* **S2 index differences as privileged info** (user's proposal): +0.008 to
  +0.016 at 5 seeds on the siamese network, nothing on natother; at 15 seeds on
  the wide siamese the 48-col diff+bf-state subset adds +0.001. Not a lever.
* **Sweep**: head `siam_hidden=(1024,512)` +0.012 (15/15) — the one capacity
  setting that helps under the new target. `siam_combine="diff"` breaks
  training. Everything else flat.
* **State pretraining**: GLanCE +0.010 (13/15). New LUCAS-cribsheet state pool
  (`data/external/lucas_panel/state_pool_lucas_crib2.parquet`, 25,323 samples)
  ≈ GLanCE; together not additive.
* **Best**: single network `statepre_glance__siam_hidden=(1024,512)__s2=
  diff10_bfstate_centre_m3s3` 0.593 (15/15); class-wise stack of it + flat4 +
  wide siamese 0.604 (loss 0.565, gain 0.338, stable 0.739, other 0.772), 15/15.
* **AEF 5x5 context** (`aef_points_sourcecoop.py --window 5`, 30 min/year for
  the global base set; de-duplicate PLOTIDs first): negative on every recipe.

## Round 7 — datasets and design decisions revisited under the cribsheet (2026-10-10)

* **Transition pools, prior shift corrected** (cost read): WSF onsets still the
  worst (natother −0.007, siamese −0.013); Tyukavina N->A, round one, all pools
  +0.002 on natother, slightly negative on the siamese. WSF's issue is timing
  (~40% already built by 2018), not typology.
* **Pretraining pools** (`data/external/state_pools/`): stable-years negative
  (−0.018 to −0.024); hcropland, SwissCrop-grassland-as-Nature flat;
  SwissCrop without grassland +0.002 (10/15). Keep GLanCE.
* **Modules rerun on the new base**: CRFE, set loss, cb_focal(fine), gain block
  head, state source "both" flat/negative; GCE/SCE kill gain; per-year adapter
  is INERT in the two-tower siamese trunk (bit-identical outputs) — untested.
  Deep supervision + FIIM(cross) + Dice(fine) together: best single network
  0.597 (+0.005, 14/15); ensemble 0.606 vs 0.604 — plateau.
* **Privileged S2 tower = map detail.** Judge it on `map_detail_metrics`, not F1.
  S19 already did, for the user's difference proposal: differences-only within
  the map's seed floor at −6% edge density; with bf state −18% edge density.
  The four-class recipes are not yet wired into `infer_s2.py`, so their maps
  (and their S2 subsets) have not been measured.
* Gotcha: `pkill -f <pattern>` / `pgrep -f` inside a Bash call matches that
  call's own command line.

## Oslo map of the best four-class ensemble (2026-10-10)

`src/infer_nature4.py --aois oslo --seeds 5 --batch 40000` (batch 200k OOMs on
the wide FIIM head; `expandable_segments` is unsupported on this vGPU) ->
`data/inference/nature4_20261010_233304/`. Members M1/M2/M3 (see the script),
5 seeds each, fitted on all plots; one global class-wise weight set from the
cached OOF posteriors (in-sample 0.601 -> 0.612; nested estimate 0.606). Served
AlphaEarth-only. Oslo: loss 0.76%, gain 0.22%, stable 59.5%, other 39.5%, against
the deployed coarse3 grouped the same way 0.37% / 0.18% / 61.0% / 38.4% — the
loss difference is mostly logging, which the deployed legend cannot express.
Edge density 0.0973 (deployed coarse3 0.0986, 7 classes), median segment 7 px.
Unscored: Oslo has no labelled plots.

## Round 8 — Cayley-Encoder over the annual AlphaEarth series (2026-10-12)

Ulanovski et al. 2026 (arXiv 2603.22665, "Inter-Layer Geometry") pool L LLM
layer vectors with a GIN over a Cayley graph of SL(2, Z_n) (4-regular, log
diameter; spare nodes virtual, pool the real ones). Transcribed with **years in
place of layers**: the seven AlphaEarth years 2018-2024 (`embeddings_habloss_
recover_annual.parquet`; merges 1:1 after PLOTID de-dup, endpoints bit-equal to
the frame) as nodes on the 24-node SL(2, Z_3) graph, 2 GIN layers, year
embedding, pooled 64-d vector into the siamese mixer, zero-initialised.
`src/year_graph.py`, `siam_years=cayley|fc|deepset` in `model_zoo`, arm key
`__yrs=` in `nature4_lab._oof_state` (`flat` = the 2019-2023 columns as plain
extra columns, the data-only control). With `siam_years` off the best arm
reproduces its cached seed-0 posterior exactly. Base: the best single network
`statepre_glance__siam_hidden=(1024,512)__deep_sup_weight=0.3__siam_fiim=cross
__dice_weight=0.3__dice_level=fine`. 15 seeds, paired, same read:

| arm (on BEST)          | argmax Δmacro | up/15 | cost Δmacro vs BEST cost |
|------------------------|---------------|-------|--------------------------|
| flat 2019-2023         | −0.0053       | 2     | +0.0001                  |
| cayley                 | −0.0052       | 1     | −0.0055                  |
| cayley, no year emb.   | −0.0061       | 1     | −0.0029                  |
| fc (complete graph)    | −0.0155       | 0     | −0.0124                  |
| deepset (no edges)     | −0.0012       | 6     | −0.0028                  |

**Negative.** Two findings. (1) The intermediate years carry nothing the
endpoints and their difference do not: as flat columns they tie under the cost
read and lose under arg-max. (2) Among the graph readers, *more edges is worse*:
deepset > cayley > fc, monotone in edge density. Cayley's advantage in the paper
is over-squashing at large L; at L = 7 a 2-layer GNN already reaches every
node, so the sparse graph is just a partial fully-connected one, and mixing the
years before pooling costs loss and gain F1. Not run: as a stack member.

## Round 9 — Europe's land take reference sample (Zenodo 17713897, 2026-10-12)

Venter et al. (NINA), *Europe's land take: revealing loss of nature and cropland
to artificial surfaces* (Nat Commun 2026). Two products. The `land_take_vector`
polygons (2.37 M, 12,692 km², Dynamic World built-probability slope 2018→2023,
user's accuracy 59%, **no pre-change class**) are the WSF family and were not
used. The **reference sample** in `data.zip` was: 9,786 stratified 10 m pixels
interpreted on VHR imagery (Google/Esri Wayback), each with the 2018 baseline
cover, land take yes/no 2018–2023 and its driver. Coordinates are encoded in the
`PLOTID` (`a8-188_47-551` = lon 8.188, lat 47.551). Recon notes:
`data/external/eu_landtake/RECON.md`; builder `src/probe_eu_landtake.py`
(`points aef score pool`), pools `lt_NA/CA/NN/CC/AA` in `nature4_pool.py`.

Mapping (rows whose baseline contradicts `r` dropped, 399): nature loss on a
nature baseline → `Nature -> Artificial` (922), cropland loss on cropland →
`Cropland -> Artificial` (849), (buffer) nature stable → `Nature -> Nature`
(4,102), crop/built stable → `Cropland -> Cropland` (2,302) / `Artificial ->
Artificial` (1,212). "Stable" there means only *no land take* — logging and
Nature→Cropland were never asked. All rows are European (12–13 of the 20° blocks).

**Pre-flight passed, unlike LUCAS.** Median AlphaEarth |diff| at N→A is 0.60
and at C→A 0.67 — the size of RECOVER's own change (0.54–0.62), against 0.30 at
their N→N. The deployed model reads their N→A as N→A only **24%** of the time:
27% A→A (already built in 2018), 28% C→A (pre-state wrong), 9% N→N. C→A is read
right 66%. So the change is visible and the disagreement is the **2018 state**.

**Training on it is negative at every dose.** Best single network (round 6/7),
pool rows joined by the block rule, detail gate 0 for pool rows; 15 seeds,
paired, vs BEST arg-max 0.5973 / cost 0.6026:

| arm | rows | Δ arg-max (up/15) | cost read | Δ loss F1 |
|---|---:|---|---:|---:|
| N→A, ~200/fold | 200 | −0.004 (1) | 0.5955 | −0.003 |
| N→A + C→A, ~200 each | 400 | −0.003 (2) | 0.5986 | −0.001 |
| N→A | 922 | −0.016 (0) | 0.5865 | −0.032 |
| N→A + C→A | 1,771 | −0.010 (0) | 0.5923 | −0.019 |
| N→A + N→N | 5,024 | −0.024 (0) | 0.5798 | −0.042 |
| all five, ~500 each | 2,500 | +0.001 (7) | 0.5977 | +0.001 |
| all five | 9,387 | −0.029 (0) | 0.5902 | −0.030 |

**Where it breaks**: on the 1,060 European base plots the full N→A arm lifts
loss recall 0.58 → 0.74 and drops loss precision 0.62 → 0.36 — the model learns
to call RECOVER's European `other`/stable plots loss. Outside Europe nothing
moves. That is the same definition conflict the deployed read shows: what NINA's
interpreters call 2018 nature (much of it peri-urban grass, bare and shrub —
478 of 922 are grass/wetland, 162 bare) RECOVER's labellers call Artificial or
Cropland often enough that the rows teach the wrong pre-state. The paper's own
CLC+ pre-state is wrong for 20–25% of true land take, so this boundary is hard
for them too. Prior shift is not the cause: the cost read keeps the loss.

**Closed.** Not a training pool. Still possibly useful: (a) as an **external
test set** for `-> Artificial` in Europe (Norway has ~50 land-take points —
too few alone); (b) its 922 N→A points as **labelling-campaign candidates**,
where a RECOVER expert's 2018 call would settle which side of the boundary is
right. Plumbing kept: `_oof_state` now trains on `data.train_rows`, so any
`statepre_*` arm takes a pool via `nature4_pool.py --recipes statepre_...`
(null check with zero pool rows is bit-identical to the cached arm).

**Round 9b — the C→A rows on the nine-class read** (user's question, same day).
`Cropland -> Artificial` is not a dead class: the deployed recipe scores it F1
0.585 (P 0.51, R 0.69, 333 plots) out of fold; the dead ones are
`Artificial -> Cropland` (0.000, 46) and `Cropland -> Nature` (0.007, 114), which
a land-take sample cannot supply. Pool on the deployed recipe
(`nature4_pool.py --recipes deployed`, `nopool` bit-identical to the cached
`hier_lab` OOF), 5 seeds, paired:

| arm | rows | Δ macro-9 (up/5) | Δ C→A F1 (up/5) | Δ C→A P / R |
|---|---:|---|---|---|
| C→A ~200/fold | 200 | −0.003 (1) | −0.012 (0) | −0.027 / +0.018 |
| C→A | 849 | −0.005 (1) | −0.042 (0) | −0.054 / −0.013 |
| N→A + C→A | 1,771 | −0.013 (0) | −0.032 (0) | −0.016 / −0.057 |

Their C→A rows make the model call C→A more often and less correctly —
precision is what falls. Same conclusion as the four-class read: closed.

**Round 9c — the two dead classes under every pool arm** (deployed recipe, 5
seeds). The pool holds no example of either, so the question is whether the
added rows move their boundaries. Average precision (AP) is the read that can
see a class arg-max never picks; prevalence is 0.0072 (A→C) and 0.0178 (C→N).

| arm | A→C F1 | A→C AP (Δ, up/5) | C→N F1 | C→N AP (Δ, up/5) | macro-9 |
|---|---:|---|---:|---|---:|
| nopool | 0.000 | 0.188 | 0.007 | 0.044 | 0.438 |
| C→A ~200 | 0.000 | +0.009 (4) | 0.007 | −0.001 (0) | 0.435 |
| C→A | 0.000 | −0.012 (2) | 0.007 | −0.001 (3) | 0.433 |
| N→A | 0.000 | −0.004 (2) | 0.007 | +0.002 (3) | — |
| N→A + C→A | 0.000 | −0.009 (3) | 0.007 | −0.004 (0) | 0.425 |
| N→A + N→N | 0.039 | −0.033 (1) | 0.000 | −0.010 (0) | 0.419 |
| all five ~500 | 0.000 | −0.049 (0) | 0.014 | +0.001 (4) | 0.435 |
| all five | 0.075 | −0.077 (0) | 0.000 | −0.013 (0) | 0.435 |

Neither class is broken. The two arms that make arg-max pick A→C at all
(~5 and ~10 calls in 6,414, precision 0.12/0.14) do it while *ranking* A→C
worse (AP −0.033/−0.077): the added stable rows pull probability off the
competing classes, not onto the right plots. C→N AP stays at ~2.5x chance in
every arm. Closed for the dead classes too; the levers on record remain the
tail specialist (A→C F1 0.314) and the O3 coarse3 cost gate.
