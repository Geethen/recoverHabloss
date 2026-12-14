# Semi-supervised single-date state model — section XP12

**Question** (user, 2026-11-25): train a semi-supervised model on all *agreed*
samples one time step at a time; collapse stable Nature into Nature at 2018 and
2024; pseudo-label uncertain pixels; keep only conformal singleton predictions;
for stable plots with annual AlphaEarth use every intermediate year (as Nature,
etc.).

**Verdict: negative, as a standalone model and as a pretrain pool. Nothing here
is a candidate and the deployed model and `H_a10_W1ac25` stay as they were.**
- A pure state model with its two dates paired by the chain rule loses
  **−0.086 macro-4 / −0.040 macro-9 / −0.058 change-9** (S0 vs `H_a10_W1ac25`, below it
  in 15/15 seeds; S1/S2 −0.086 to −0.089). Independent per-date errors, as Section P said.
- Conformal singleton selection **does beat its density control** (+0.008
  macro-4, 13/15 seeds, +0.010 macro-9, 12/15 at alpha 0.2; +0.0045, 10/15 at
  alpha 0.1) — but only because the control, random pool rows carrying the
  teacher's argmax, is *harmful*. Singleton pseudo-labels do **not** beat no
  pseudo-labels (S2 − S1 = +0.0017, 8/15 at alpha 0.2 and −0.0029, 6/15 at
  alpha 0.1).
- The intermediate-year sampler is neutral to negative (S1 − S0 = −0.002 macro-4,
  4/15; `Artificial -> Cropland` −0.020, 4/15). As rows it is −0.018 (S1rows).
- Served as extra pretrain rows for M1/M3 (S3): endogenous rows are negative
  (−0.010 to −0.017 macro, `A->C` −0.09), pseudo-labels alone are a **tie** with
  the matching `_wmb` base (+0.0003 macro, 10/15; passes the harm rule against
  it, fails it against plain `H_a10_W1ac25` on `A->C` −0.028, 11/15), and its map
  read does not fix the river bed it was meant for.

Code: `src/semisup_lab.py` (data, conformal, trainer, arms, S3, landscapes,
pool builder), `src/semisup_report.py` (paired report + harm rule),
`tests/test_semisup_state.py` (9 tests). One opt-in flag in
`src/infer_nature4.py`: `--extra-state-pool PARQUET` (module `EXTRA_STATE_POOL`,
default `None`, no change to any default). Results: `data/analysis_results/semisup/`.

## 1 Design

**Labelled set.** `label_points_20261118b.consensus`: the file label for the 5,963
single-read base plots, the agreed audit label for the double-read ones
(`confirmed` 203, `corrected` 80), and round one's `agreed` 101 + `resolved`
25. `disputed` (186) gives no rows. 6,246 plots carry a label (6,558 in the
frame incl. round one and plots with features). Scoring uses the lab's fixed
`test_label` and the same 5 spatial folds as `label_policy_lab`; round-one plots
join a fold's training only outside its test 20-degree blocks.
**Strict** variant = status in {confirmed, corrected, agreed}, **384 plots**:
`S0strict`.

**State rows** (`expand_state_rows`). Each `X -> Y` gives `(AEF 2018, X)` and
`(AEF 2024, Y)`; `Nature -> Logged` gives only the 2018 row (cleared forest is not
one of the three states). The label set has only Nature/Cropland/Artificial, so
"collapse stable Nature" is already done: `Nature -> Nature` is Nature at both
dates. **12,305 endpoint rows** (Nature 5,653, Cropland 3,918, Artificial 2,734).

**Intermediate years** (`stable_year_rows`): the 4,920 stable plots with annual
AlphaEarth give 2019-2023 rows (**24,600**: Nature 11,695, Cropland 8,135,
Artificial 4,770), same label. Used as a **sampler** (`SemiMLP(sampler="loc")`:
one row per location per epoch, uniform over years — a stable plot has one vote,
not seven; prior work: STATE_PRETRAIN U1/U2), compared with the row version
(`S1rows`). Standardisation and the class balance are weighted by the expected
per-epoch draw, for the same reason.

**Model.** statepre's `mlp` (64-512-256-128, BN/GELU/dropout .4, linear head,
AdamW 2e-3 OneCycle, 30 epochs), one network shared by both dates. Transitions =
the product `P(2018) x P(2024)` (nine joint states; independent errors), then the
**same** class-wise four-class weights, nine-class rescale by the weighted
four-class posterior, O3 cost gate and clean-test reads as `score_arm`
(`score_pairs`). Four-class q is refitted on the other folds per fold.

**Pseudo-labels** (`pseudo_pool`), per fold, inside the fold's training plots:
teacher = 3 seeds trained on 2/3 of the plots (stratified by transition);
Mondrian LAC (`mondrian_lac`: per-class quantile, `inf` when a class has too few
calibration rows) on the other 1/3's endpoint rows; unlabelled pool = the
42,123 finite points of the global random AlphaEarth sample `s0`
(`data/coverage/aef_global_points_s0.parquet`; 7,877 of its 50,000 rows are NaN
and are dropped), each pixel at 2018 and 2024 as separate single-date rows,
outside the fold's test 20-degree blocks. A row is kept iff its set is a
singleton **and that class is the arg-max** (`singleton_select`); classes are then
capped at `mult` x the fold's labelled endpoint rows of that class
(`apply_quota`, so Nature cannot swamp the pool; section T). Pseudo rows carry
weight w and **one location per (pixel, date)** — so a singleton arm and its
control draw the same number of pseudo-locations per epoch (review 2: with a
location per pixel the arm's rows co-occur at both dates and the control
injected 17-39% more effective rare-class weight). Cal plots return to student training.
Evaluation patches' pixels are not in the pool (global random sample; the river
landscapes below are report-only).

**Arms** (`ARMS`, `S3_ARMS`):

| arm | what |
|---|---|
| `S0` | endpoints only, sampler (one date per plot per epoch) |
| `S0r` | endpoints, all rows every epoch |
| `S0strict` | S0 on 384 multi-reader plots |
| `S1` | S0 + stable plots' 2019-2023 through the sampler |
| `S1rows` | S1's rows as plain rows |
| `S2_a{05,10,20}_w{01,03}` | S1 + conformal singletons at alpha, weight w, quota 1x |
| `S2h` / `S2c` / `S2q` | alpha .1 w .3: *hard* (lowest-confidence singletons first) / *consistent* (same singleton at 2018 and 2024, quota at pair level) / 3x quota |
| `C2_*` | **density control** for `S2_*`: same per-class count, rows drawn at random from the pool with the teacher's arg-max, same weight |
| `H_s3a_endo` | M1/M3 pretrain pool + fold's endpoint rows + one random intermediate year per stable plot |
| `H_s3b_pseudo` | pool + singletons (alpha .1, per-class cap 0.3x labelled endpoint rows; the pool is unweighted so dose = row count) |
| `H_s3c_endopseudo` | both |
| `H_s3d_endo_ctl` / `H_s3e_pseudo_ctl` | controls for c / b |

S3 rides on the `H_a10_W1ac25_wmb` table and recipe (M2 has no state pool and is
copied from that arm, so only M1 and M3 differ), and is paired against both
`H_a10_W1ac25` and `H_a10_W1ac25_wmb`.

## 2 Prior work this builds on, and what it expected

- STATE_PRETRAIN U1/U2: stable years as rows −0.015 to −0.024 (vote distortion);
  as a sampler it is the only form that is positive. Expected: S1 >= S0 by a hair.
  **Observed: no gain** (below).
- Section P: single-date paths need independent errors; the state-pair read loses
  to the siamese ensemble. Confirmed, at −0.09 macro-4.
- NOISY_LABEL §T: confidence ranks rarity, not noise: hence Mondrian and quotas.
  Per-class quantiles give very unequal singleton rates at alpha .1:
  Nature 0.93 of its arg-max pixels, Artificial and Cropland only 0.42 each.
- CONFORMAL_TORCHCP: LAC + Mondrian, split at 1/3. Used as written.
- LABEL_POLICY / EXTERNAL_POOLS: paired seeds, harm rule, seed floor, `_wmb`.

## 3 Dataset counts

| | |
|---|---|
| plots in frame / labelled | 6,558 / 6,246 |
| agreed (multi-reader) / strict | 384 (`confirmed` 203, `corrected` 80, `agreed` 101) |
| endpoint state rows | 12,305 |
| intermediate-year rows (4,920 stable plots) | 24,600 |
| unlabelled pool (s0, finite) | 42,123 pixels = 84,246 pixel-dates |

Pseudo rows per training fold (mean of 5 seeds x 5 folds; pool 67,396
pixel-dates per fold after the test-block cut; classes Artificial / Cropland /
Nature), `pseudo_counts.json`:

| arm | singleton rate | singletons A / C / N | kept A / C / N | mean top-class prob |
|---|---|---|---|---|
| alpha .05 | 0.644 | 957 / 3,510 / 38,890 | 957 / 3,093 / 4,678 | 0.957 |
| alpha .10 | 0.793 | 1,445 / 4,608 / 47,362 | 1,445 / 3,168 / 4,678 | 0.921 |
| alpha .20 | 0.914 | 2,105 / 6,876 / 52,632 | 1,974 / 3,168 / 4,678 | 0.872 |
| `S2h` (hard) | 0.793 | same | same | 0.796 |
| `S2c` (consistent) | 0.740 | 1,043 / 3,969 / 44,867 | 1,043 / 3,168 / 4,677 | 0.932 |

The Nature cap binds everywhere (4,678 of 47,000-52,000), Artificial rarely.

## 4 Results (OOF, 5 folds, fixed test labels, paired by seed)

Means; `d` = paired difference, `n/15` = seeds where it is positive.
State arms 15 seeds unless marked (S0r, S0strict, S1rows, S2h/c/q, alpha .05,
w .1 = 5 seeds). Reference rows are the same cached OOF, 15 seeds.

| arm | macro-4 | macro-9 | change-9 | A->C F1 | state acc 2018 / 2024 |
|---|---|---|---|---|---|
| `H_a10_W1ac25` (ref) | 0.6096 | 0.5356 | 0.6155 | 0.558 | — |
| `H_a10_W1ac25_wmb` (ref) | 0.6123 | 0.5350 | 0.6179 | 0.541 | — |
| `S0` | 0.5233 | 0.4955 | 0.5573 | 0.417 | 0.7635 / 0.7610 |
| `S1` | 0.5214 | 0.4909 | 0.5563 | 0.397 | 0.7634 / 0.7620 |
| `S2_a10_w03` | 0.5185 | 0.4835 | 0.5493 | 0.388 | 0.7595 / 0.7599 |
| `S2_a20_w03` | 0.5231 | 0.4870 | 0.5545 | 0.385 | 0.7610 / 0.7620 |
| `C2_a10_w03` (control) | 0.5140 | 0.4765 | 0.5425 | 0.376 | 0.7512 / 0.7533 |
| `C2_a20_w03` (control) | 0.5153 | 0.4773 | 0.5419 | 0.373 | 0.7536 / 0.7556 |
| `S0strict` (5) | 0.4687 | 0.4144 | 0.5063 | 0.242 | 0.7194 / 0.7171 |
| `S1rows` (5) | 0.5037 | 0.4438 | 0.5196 | 0.263 | 0.7480 / 0.7556 |

Paired differences (15 seeds):

| contrast | macro-4 | macro-9 | change-9 | A->C | note |
|---|---|---|---|---|---|
| S1 − S0 (intermediate years) | −0.0019 (4/15) | −0.0045 (4/15) | −0.0010 | −0.0201 (4/15) | neutral/negative |
| S2_a10_w03 − S1 | −0.0029 (6/15) | −0.0074 (4/15) | −0.0035 (7/15) | −0.0091 | pseudo-labels do not help |
| S2_a20_w03 − S1 | +0.0017 (8/15) | −0.0040 (3/15) | −0.0017 (8/15) | −0.0124 | ditto |
| **S2_a10_w03 − C2_a10_w03** | **+0.0045 (10/15)** | +0.0071 (13/15) | +0.0068 (11/15) | +0.0124 | selection beats control |
| **S2_a20_w03 − C2_a20_w03** | **+0.0078 (13/15)** | +0.0097 (12/15) | +0.0126 (15/15) | +0.0115 | ditto |
| S0 / S1 / S2(a10) − `H_a10_W1ac25` | −0.086 / −0.088 / −0.089 | −0.040 / −0.045 / −0.053 | −0.058 / −0.059 / −0.067 | −0.14 to −0.18 | below in 15/15 seeds |

Reading it:
- **Pairing loses**, as expected; the state-pair model's 0.76 state accuracy is
  the same as the statepre probe's.
- **The strict arm (384 plots) is −0.053 macro-4 against S0**; too small to
  train from. agreement filters that drop plots were already negative in LABEL_POLICY
  (S6); this is the same finding at the state level.
- **Conformal selection vs control**: positive and replicated, because random
  pool rows are labelled with the teacher's *errors* (the pool is global:
  bare ground and ice read as Artificial, Cropland/Nature boundary) and the
  student learns them. Singleton filtering removes most of that harm and
  **no more**: it only gets back to about S1.
- Alpha 0.2 >= 0.1 (macro-4 0.5231 vs 0.5185). `S2h` (the boundary-side
  singletons the user's "uncertain pixels" suggests, 5 seeds) is not better than
  random singletons on macro-4 (0.5185 vs 0.5185) and worse on `A->C` (0.365 vs
  0.388), though it has the best state accuracy (0.7654 / 0.7633). `S2c`
  (consistent across 2018/2024) ties plain singletons on macro-4 and is lower on
  change-9 (0.5385 vs 0.5493). `S2q` (3x quota, Nature-heavy) is the worst
  (−0.007 vs S0, `A->C` 0.325): the quota is doing real work.
- **Year 2018 vs 2024 are equally accurate** (0.7635 / 0.7610), so there is no
  time-specific bias for pseudo-labels to fix.

### S3: the best single-date ingredient as a pretrain pool for M1/M3

15 seeds for `H_s3b_pseudo` and its control; 3 seeds for the endogenous arms
(they were clearly negative at 3 and were not extended).

| arm | vs | macro-4 | macro-9 | gain | A->C | harm rule |
|---|---|---|---|---|---|---|
| `H_s3a_endo` (3) | `H_a10_W1ac25` | −0.0101 | −0.0150 | −0.0252 | −0.087 | would fail |
| `H_s3c_endopseudo` (3) | `H_a10_W1ac25` | −0.0084 | −0.0165 | −0.0220 | −0.087 | would fail |
| `H_s3d_endo_ctl` (3) | `H_a10_W1ac25` | −0.0114 | −0.0201 | −0.0235 | −0.100 | would fail |
| **`H_s3b_pseudo`** | `H_a10_W1ac25_wmb` | +0.0003 (10/15) | −0.0021 (6/15) | +0.0040 | −0.011 (6/15) | **pass** |
| `H_s3b_pseudo` | `H_a10_W1ac25` | +0.0030 (10/15) | −0.0026 (6/15) | +0.0082 | −0.028 (3/15) | **fail**: `A->C` 11/15 |
| `H_s3e_pseudo_ctl` | `H_a10_W1ac25_wmb` | −0.0023 (3/15) | −0.0054 (3/15) | +0.0011 | −0.023 | fail: `C->A` −0.013 (13/15) |
| `H_s3b_pseudo` − `H_s3e_pseudo_ctl` | — | +0.0026 (10/15) | +0.0033 (12/15) | +0.0020 | +0.012 | selection > control, again |

So: the endogenous rows hurt (the same direction as `siam_state_source="both"`
in STATE_PRETRAIN), and the singleton pool is a tie with its matching base. The
honest read is *no gain*; the +0.003 against plain `H_a10_W1ac25` is `_wmb`'s
own gain (the two references differ by +0.0027 macro-4 and −0.017 `A->C`) rather than the pool's.

### Maps (`H_s3b_pseudo` pool built on all labelled plots and all pool pixels, `--extra-state-pool`)

Nine-class sharpened (`--sharpen 1.0`), 5 seeds, vs `H_a10_W1ac25_wmb` at the
same seed block; the seed floor is `base_wmb_s5 / base_wmb_s0`.

| read | s3b / base, s0 | s3b / base, s5 | floor (base s5 / s0) |
|---|---|---|---|
| `C->C` oslo / p0000 / p0011 / p0096 | 0.97 / 1.02 / **0.88** / 1.02 | 0.96 / 1.02 / **0.87** / 0.93 | 1.01 / 1.03 / 1.00 / 0.90 |
| `C->C` p0027 / p0002 / p0018 / p0066 | **0.88** / 0.91 / 0.96 / 0.95 | 0.91 / 0.95 / 1.00 / 0.95 | 0.93 / 0.92 / 0.92 / 0.99 |
| `A->A` oslo / p0000 / p0011 / p0096 | 1.00 / 1.01 / 1.07 / 0.97 | 1.02 / 1.03 / 1.09 / 0.96 | 1.00 / 0.99 / 0.99 / 0.95 |
| `A->A` p0027 / p0002 / p0018 / p0066 | 1.04 / 1.02 / 0.94 / **1.15** | 1.05 / 1.05 / 0.96 / **1.13** | 0.99 / 0.96 / 0.89 / 1.00 |
| `A->A` p0088 / p0030 | 1.05 / 1.13 | 1.03 / 1.12 | 1.02 / 1.06 |
| p0096 river `A->A` px | 23,530 vs 24,292 | 22,071 vs 22,951 | not fixed |
| p0053 `A->A` px (Patagonia, should be ~0) | **60,796 vs 50,987** | **65,402 vs 51,319** | worse by 19-27% |
| p0007 non-NN px / p0013 / cov_p0026 | 2,249 vs 2,197 / 259 vs 376 / 368 vs 330 | 2,751 vs 3,071 / 299 vs 327 / 386 vs 350 | |

`C->C` is outside the seed floor on p0011 (−12%) in **both** blocks, p0027 on
one; `A->A` on p0053 grows. Not a map candidate. Run dirs
(`data/inference/nature4_20261125_<time>_20261118b_H_a10_W1ac25_wmb_s<block>`;
the dir name is the *base* arm, the pool is `semisup_H_s3b_pseudo_s0.parquet`):
s0 `090757` (main) / `091140` (p0011), s5 `091233` / `091559`. Counts:
`data/analysis_results/semisup/map_counts.json`.

### The hard landscapes (`landscapes.json`; report-only, nothing trains on them)

One teacher + calibration on all labelled plots. Singleton rate (2024), and the
class of those singletons (A / C / N):

| set | argmax A / C / N | alpha .05 | alpha .10 | alpha .20 |
|---|---|---|---|---|
| global s0 (42,123) | 2,564 / 7,396 / 32,163 | 0.69 | 0.81 | 0.90 |
| global s1 (independent) | 2,048 / 4,691 / 35,256 | 0.79 | 0.88 | 0.95 |
| river r40c (1,354) | 196 / 227 / 931 | 0.33 | **0.59**: 24 / 16 / 760 | 0.76 |
| river r11c (9,005) | 1,176 / 1,735 / 6,094 | 0.37 | **0.59**: 152 / 185 / 4,982 | 0.77 |
| river r12c (18,788) | 2,546 / 3,113 / 13,129 | 0.40 | **0.62**: 276 / 370 / 10,995 | 0.80 |
| river r80nc (787) | 135 / 98 / 554 | 0.37 | 0.60: 13 / 17 / 441 | 0.80 |

Mean set size on the river beds is 1.4 at alpha .1 against 1.2 globally: the
conformal sets do widen where the model is unsure. **But the singletons that
survive on a river bed are 95% Nature, and only 12% of its `A`-read pixels
(24 of 196) are singletons.** The pixels the user wants fixed are, by
construction, the ones this filter throws away; the pseudo-labels it keeps teach
the model nothing about them. That is the tension the brief named, and it
resolves against the method: **a singleton is where the model is already sure,
so it can only reinforce what it knows.** The `S2h` arm (lowest-confidence
singletons) and the quota-removed arm tried to bend it and both lose.
Consistency across 2018 and 2024 keeps 0.77 (global) / 0.49 (river) of pixels at
alpha .1, almost all Nature.

## 5 Open issues and what was not done

- **The stable-year-consistency route over 2019-2023** for unlabelled pixels was
  *not* run: the global samples hold 2018 and 2024 only. `S2c` is its two-date
  form. Extracting the five intermediate years for ~10k pool pixels from
  source.coop (`aef_points_sourcecoop.py`) is the missing step.
- **One self-training round only**; a second (student as teacher with a fresh
  calibration split) is not wired in. Given S2 ≈ S1 after one, it is not worth
  it unless the first round changes.
- **Sparse mountain vegetation patches** were not used: no AlphaEarth points
  exist for them on disk (the maps fetch AEF on the fly). River beds are
  report-only: the pool's `river_*_train` split is not in any arm, so XP10's
  holdout reaches stay clean.
- **S3 endogenous arms stop at 3 seeds** (screening verdict: clearly negative).
- S3 endogenous rows enter M1/M3's pretrain pool as `state_frame` rows, which the
  model's *internal* early-stopping split cannot exclude (agy review): it
  touches training plots only, never a test fold, but the early-stop epoch may
  be mildly optimistic for those arms. The singleton-only arm (`H_s3b`) has no
  labelled rows in its pool and is unaffected.
- The state-pair arms are scored with *one* member's class-wise weights; the
  reference ensemble has three. This favours the references slightly, but not
  by anything near 0.09.
- Pseudo-label rows have no weight in M1/M3's pretrain (the pool is unweighted),
  so S3 doses by row count (cap 0.3x). A weighted pool would need a model_zoo
  change; not made.

## 6 Reviews (agy, gemini-4-neon-high)

Review 1 (data pipeline), real bugs found **and fixed** before any number above
was produced:
1. round-one plots were dropped from every training set (`test_label` is `None`
   for them): labels now come from `consensus`.
2. 7,877 of the pool's 50,000 rows are NaN; `P.argmax` of a NaN row is class 0, so
   the control arms trained on NaN and were all-NaN. Non-finite rows are dropped.
3. `singleton_select` returned a lone *non*-arg-max survivor (and an uncalibrated
   `inf`-quantile class as a singleton). It now requires arg-max and finite
   `qhat`; `conf` reads `P[idx, cls]`.
4. the `consist` quota broke 2018/2024 pairs; it is now applied at pair level.
5. the quota base counted 7x intermediate rows; now endpoint rows only. Pseudo
   `loc` is now per (pixel, date) (review 2 corrected the first fix; see below).
6. `SemiMLP` class weights, standardisation: now weighted by the per-epoch draw;
   `OneCycle` step count matched to skipped one-row batches; finite assert.
7. `score_pairs` scored the nine-class read on the unweighted product; it is now
   rescaled by the weighted four-class posterior as `compose_nine` does.

Outer-fold isolation was checked by the review as clean (block ids equal
`F.blocks` on 6,558 of 6,558; no overlapping blocks across folds).

Review 2 (metrics and pairing), after the S3 and 15-seed runs:
- **Fixed, and the S2/C2 arms re-run**: the density control was not dose-matched
  under the location sampler, because a singleton pixel is kept at both dates and
  shares one location while random control rows do not. The control got
  +17% to +39% more effective Artificial/Cropland weight and more pseudo-locations
  per epoch, which inflated `S2 − C2`. Pseudo rows are now one location each.
  Old caches are in `semisup/_superseded_loc_per_pixel/`. Effect: the
  singleton-over-control margin fell from +0.0106 to +0.0078 macro-4 (alpha .2)
  and from +0.0056 to +0.0045 (alpha .1); the verdict stands. S3 is unaffected
  (the pretrain pool is flat over rows) and `H_s3b_pseudo` vs its control
  carries the same per-class row dose.
- **Fixed**: `infer_nature4.py` now writes `extra_state_pool` into every AOI's
  json and asserts that the pool carries every `A*`/`state` column (a missing
  column would be silently NaN-filled to 0 by the model). `semisup_report.py`
  skips a control that does not exist; `S2c`'s logged `single_by_class` is now
  the pre-quota count.
- **Not fixed, and it matters for the comparison with the references**
  (reviewer's seed-0 numbers, not re-derived here): the state-pair model has no
  `Nature -> Logged` class, so the 187 logged test plots (24% of `loss`) are
  scored as `loss` by `truth4` yet can only be called `N->N`, `N->A` or `N->C`;
  `S0` calls 160 of 187 `stable`. Leaving them out narrows the seed-0 `f1_loss`
  deficit from −0.166 to −0.065 and macro-4 from −0.097 to −0.067. **So part of
  the −0.086 is this structural handicap, not independent errors; the verdict
  (negative at ~ −0.07) does not change.** Also the four-class weights are fitted
  from a one-member `(1, n, 4)` array (max ratio 6x), the reference's from a
  three-member one (18x).
- Not fixed: `EXTRA_STATE_POOL` is a module global set by `main()`, so in-process
  reuse after setting it would leak into later fits (the CLI is unaffected); the
  exported pool parquet has `block_id = "semisup"`, so `label_policy_lab`'s block
  filter would drop it if loaded there (the CV path appends it after the filter).
- The reviewer verified: masks (6,246 / 138), truth labels and `NINE` order equal
  `score_arm`'s; `member_oof_s3` equals `member_oof` (`wmb`) on every fit kwarg and
  M2 is bit-identical to the reference's across 15 seeds; no test-block or
  test-plot row reaches a fold's training, teacher, calibration or pool.

## 7 Reproduce

```bash
G=/home/geethen.singh/.pixi/envs/geo/bin/python
$G src/semisup_lab.py --counts
$G src/semisup_lab.py --arms S0 S1 S2_a10_w03 C2_a10_w03 S2_a20_w03 C2_a20_w03 --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14
$G src/semisup_lab.py --s3 H_s3b_pseudo H_s3e_pseudo_ctl --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14
$G src/semisup_lab.py --report --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14
$G src/semisup_report.py --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 --s3
$G src/semisup_lab.py --landscapes
$G src/semisup_lab.py --build-pool H_s3b_pseudo 0          # -> data/external/state_pools/semisup_H_s3b_pseudo_s0.parquet
$G src/infer_nature4.py --arm 20261118b/H_a10_W1ac25_wmb --weights-arm H_a10_W1ac25 --seeds 5 --nine --sharpen 1.0 \
   --extra-state-pool data/external/state_pools/semisup_H_s3b_pseudo_s0.parquet ...
```

Files: `per_seed.csv` (state arms), `all_scores.csv` (everything, seed-level),
`paired.csv`, `harm_vs_*.csv`, `counts.json`, `pseudo_counts.json`,
`landscapes.json`, `map_counts.json`, per-arm `state_seed<k>.npz` (OOF 2018/2024
posteriors + per-fold pseudo-label stats), logs in `logs/`. S3 OOF caches are
under `label_policy_lab/20261118b/H_s3*/` with `pseudo_stats_*.json`.
