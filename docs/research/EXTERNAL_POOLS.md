# External datasets into the nature4 model — section XP

**Question** (user, 2026-11-18): add data from every tested dataset to the final
model as long as no class-wise score falls significantly. The hypothesis is that
RECOVER's labels do not cover the prediction distribution, so extra rows could
help in ways the tracked metrics cannot show.

**Base**: the nature4 ensemble on `W1ac25` labels (`LABEL_POLICY_RESEARCH.md`).
**Harness**: `label_policy_lab.py --extra`, with five spatial folds and fixed
test labels (6,246 plots). Class weights and O3 costs are refitted per arm.
External rows join a fold by the 20° block rule. **The external frame leaves S0
bit-identical** (M1/M2 max |dp| = 0.0).

**Harm rule** (agreed with the user 2026-11-18): a class fails if its F1 falls
by more than 0.01 on average **and** falls in at least 11 of 15 paired seeds
against W1ac25. The bound is 0.02 for `Artificial -> Cropland`, which has 35
test plots. The rule applies at both the four-class and nine-class levels.
`src/external_screen_report.py` applies it. **5 seeds are not enough**: the
paired seed noise of one class's F1 is 0.013–0.025, and most of the dose-0.5
verdicts at 5 seeds did not survive 15.

## XP1 — the pools (28,516 rows, crib2 labels)

| pool | source | rows |
|---|---|---|
| `lt` | EU land take VHR reference (Zenodo 17713897) | 9,387 |
| `lucas` | LUCAS 2018→2022 panel, crib2 | 15,072 |
| `wsfold` | WSF built-by-2018 stable cells | 2,792 |
| `typast` | Tyukavina drivers, pasture | 1,065 |
| `tyna` | Tyukavina N→A confirmed by WSF | 200 |

Left out: S2GAIA (no georeferencing), SwissCrop25 (a base-map frame, and
negative as a state pool), GLanCE/hcropland (pretraining pools, not transition
rows) and WSF onsets (closed in W6).

## XP2 — one cell at a time

A cell is the rows of one pool carrying one class. Each cell is added at dose
`f`: its total weight is f × W1ac25's weight on that class, spread evenly over
every row, with known = 2. Arms are named `X_<pool>_<code>_<f×100>`
(`src/build_external_arms.py`). Results at 15 seeds:

- **Pass at f = 0.1**: lt AA/CA/NA, lucas AA/AC/CA/NA/NL, tyna NA, typast NN and
  wsfold AA. lt AA and lucas AC also pass at f = 0.5.
- **Fail**: every **stable Cropland/Nature cell** (lt_CC −0.032 C→N 15/15,
  lucas_CC −0.037, lt_NN and lucas_NN both on A→C), and lucas AN/CN/NC and
  NL_50.
- **Mix-neutral weighting does not rescue the stable cells.** Mix-neutral means
  each class is rescaled back to W1ac25's total weight; lt_CC_10m still costs
  −0.030 C→N (14/15). The damage comes from the **definition** conflict on the
  Cropland/Nature boundary, not from class balance. This is the same boundary on
  which LUCAS and SwissCrop25 failed as state pools (§V, §AC).

## XP3 — composing the passing cells

| arm | how | verdict |
|---|---|---|
| C11 | all 11 passing cells, each at its own dose | **fail**: loss −0.017 (15/15), C→A −0.018, N→A −0.013 |
| C11m / Call_m | mix-neutral (11 cells / all 18) | fail |
| C_AA, C_AA_NA, C9, C8 | subsets | fail on gain or C→A |
| **Cq11_05** | 11 cells, **one budget per class**, 0.05 | **pass** — worst class loss −0.007 |
| Cq11_10 | same, 0.1 | pass, barely: loss −0.009 (15/15), C→A −0.010 (10/15) |
| Cq9_10 | Cq11 without typast_NN and lucas_NA | fail: gain −0.015 (14/15) |

- **The cost tracks a class's total added weight, not the number of sources.**
  Stacked per-cell doses add up: C11's loss cost (−0.017) is the sum of its
  cells' costs, mostly typast_NN at −0.009 and lucas_NA at −0.005.
  `compose_per_class` fixes the problem by giving each class one budget of
  dose × base weight, shared by every source. Every location is kept, only at a
  lower weight per row.
- **typast_NN is load-bearing in the per-class composition.** Removing it
  (Cq9_10) moves gain from −0.006 to −0.015. Its stable-Nature rows offset the
  gain cost of the added `-> Artificial` mass. Removing a cell for its
  individual cost changes what the remaining cells cost.
- Cq11_05 against W1ac25, mean over 15 seeds (seeds where the class fell):

| measure | change |
|---|---|
| A→C F1 | +0.026 (3) |
| C→N F1 | +0.016 (4) |
| loss F1 | −0.007 (12) |
| macro-4 | −0.004 (12) |
| macro-9 | +0.003 (6) |
| clean accuracy, 9-class | +0.002 |

  It **passes the rule, but it is not free**: the four-class read is slightly
  down in most seeds.

## XP4 — coverage

The tracked metrics are scored on RECOVER's own plots, so they cannot see
coverage at all. Coverage is measured directly by `src/coverage_metric.py`:

- **Sample**: an independent global sample s1, 100 equal-area 5 × 5 km patches
  with about 42k land pixels. It is not s0: round one was drawn inside s0's
  patches.
- **Space**: AlphaEarth 2018 + 2024 (128-D).
- **Uncovered**: a pixel whose nearest training row is farther than τ = 0.972.
  τ is the 95th percentile of the base plots' nearest-neighbour distance.

| training set | rows | uncovered |
|---|---|---|
| base | 6,414 | 10.0% |
| + round one | 6,558 | 9.5% |
| + lt | 15,801 | 9.1% |
| + lucas | 21,486 | 9.3% |
| + wsfold | 9,206 | 9.4% (A→A pixels 11% → 4%) |
| + all pools | 35,074 | 7.7% |
| C11 / Cq11 (same rows) | | 8.1% (A→A 3.8%) |

- **28k external rows close about a fifth of the gap. Round one's 144 points
  close half as much as LUCAS's 15k.**
- What stays uncovered is concentrated: 12 of the 86 patches hold 80% of it.
  These are water and ice (Lake Superior, the Greenland ice sheet, coasts), then
  desert, bare and mountain land (Altiplano, Turkmenistan, Arizona, Namaqualand,
  Rockies, Caucasus, Mongolia), plus Mindanao and Vietnam.
- **None of the external pools is there.** They are European (lt, lucas) or
  built-up (wsfold). The hole is the bare-ground gap of §AL-T, and labels, not
  pools, are what close it.

## XP5 — gate-only rows for the failed stable cells

The failed stable cells are tried again at `known = 0`
(`build_external_arms.py --gate-only`, arms `G_<pool>_<code>_<dose>`). Each row
then teaches the gate only that there is no Nature loss or gain, which is true
whichever side of the Cropland/Nature boundary the pool puts the land on.
`known = 1` would not have been enough, because stable Cropland is `other` and
stable Nature is `stable` at the four-class level. Results at 15 seeds:

- **Stable Nature passes**, from both lt and lucas at both doses. The worst
  class is N→C, −0.007 to −0.012. A→C *rises* by +0.018 to +0.029; with full
  labels these cells had failed on A→C.
- **Stable Cropland still fails** at both doses (C→N −0.026 to −0.036, 12–14/15).
  **So for stable Cropland the conflict is not the class definition.** Points the
  pools call stable Cropland look like RECOVER's `Cropland -> Nature` plots
  (regrowth on land a register still records as farmed), and labelling them "no
  change" removes the C→N signal. Stable Cropland from external pools is closed.

**Cq11_05G50** is Cq11_05 plus the gate-only stable Nature rows of lt and lucas
at 0.5: 8,633 rows, 24,494 in total. It **passes** and is the best composition
on the nine-class read:

| measure | change vs W1ac25 | seeds down |
|---|---|---|
| macro-9 | +0.004 | 4/15 |
| clean accuracy, 9-class | +0.010 | 2/15 |
| macro-4 | −0.003 | 12/15 |
| N→C | −0.0096 | 11/15, at the line |

Its coverage is **7.7%** uncovered, the same as adding every pool. **Cq11_05G10
fails** (loss −0.011, N→C −0.016), so these verdicts are close to the noise:
the larger dose passing while the smaller one fails is not a dose response.

## XP6 — the maps on uncovered land

The test is four s1 patches the training set does not reach, 5 seeds each
(`infer_nature4.py --aois cov_p0002 cov_p0034 cov_p0070 cov_p0026`; bboxes in
`EXTRA_AOIS`). The **seed floor** is W1ac25 seeds 0–4 against seeds 5–9.
Change-class IoU is whether-change: Nature loss or gain.

| patch | uncovered (base) | self-IoU | W1ac25 vs Cq11_05 | W1ac25 vs Cq11_05G50 |
|---|---|---|---|---|
| Altiplano p0002 | 51% | 0.907 | **0.653** (−28% loss px) | 0.819 (loss px restored) |
| Turkmenistan p0034 | 41% | (7 change px) | — | — |
| Colorado p0070 | 46% | 0.899 | 0.839 | **0.767** |
| Arizona p0026 | 31% | 0.933 | 0.920 | **0.786** (+27% loss px) |

- **The metrics cannot see this, and it is outside the seed floor.** The
  external rows move the map on uncovered land, as the user's hypothesis
  predicted. Whether each move is a fix is a question for the imagery.
- **Altiplano**: only the Tyukavina pasture rows get near it (uncovered 51% →
  46%; lt/lucas/wsfold change nothing). The likely cause of Cq11_05's −28%
  Nature loss is grazed puna read as stable Nature. The gate-only rows undo it.
- **Colorado** (the edge of Pueblo) at nine classes: W1ac25 and Cq11_05 agree
  (N→N 0.60/0.59, A→A 0.37/0.38). **G50 turns 10% of the patch from N→N into
  A→A.** That is the direction of the known bare-ground error (§AL-T, bare land
  read as built-up), and it is the reason G50 is **not** recommended over
  Cq11_05 despite its better metrics. This has not been checked against
  imagery.
- Maps: `data/inference/nature4_20261119_*_20261118b_{W1ac25,Cq11_05,Cq11_05G50}_s{0,5}/`.
  The `110528`/`110643`/`110802` runs carry the nine-class rasters for Colorado
  and Arizona.

## XP7 — hard negatives from the user's map read (2026-11-19)

**The user's read of the Cq11_05G50 maps:**
- `cov_p0026` (Arizona): "the nature loss here is all false".
- The other patches "capture the nature loss correctly", but miss small
  changes.
- River banks come up as loss because of exposed sand banks.

**This retires Cq11_05's one map argument.** Its −28% Nature loss on Altiplano
removed loss that the user calls correct.

**Rows.** The false loss is one blob in the south-west of the patch (61,049 of
61,203 px west of the midline). `src/build_hard_negatives.py`:
- samples one loss pixel per 150 m cell;
- labels it `Nature -> Nature`;
- reads AlphaEarth from source.coop.

This gives 480 rows (pool `hna`), plus 251 for the holdout (`hnw`, west of the
blob's own median column). Arms are `H_<w|a><dose>_<base>`
(`build_external_arms.py --hard-neg`).

**Holdout.** On the east half of the blob, which was never trained on, false
loss falls from ~26k px to ≤22 px on every base. That is the same blob, so
this shows the fix covers the whole feature, not that it generalises.

| arm (rows at weight w) | harm rule (15 seeds) | Arizona loss px | Altiplano IoU | Colorado IoU (change px) |
|---|---|---|---|---|
| H_a_W1ac25 (w 1) | fail: N→C −0.020 | 48,310 → 4 | 0.82 | 0.59 (28k → 46k) |
| H_a25_W1ac25 (w 0.25) | pass | → 6 | 0.89 | 0.74 (→ 38k) |
| **H_a10_W1ac25** (w 0.1) | **pass** (worst gain −0.006) | **→ 10** | **0.91** | **0.87** (→ 32k) |
| H_a_Cq11_05 (w 1) | fail: loss −0.017 | 47,915 → 0 | 0.85 | 0.73 |
| H_a10_Cq11_05 (w 0.1) | **fail**: loss −0.015 (15/15) | → 32 | 0.92 | 0.80 |

The seed floor is 0.91 on Altiplano and 0.90 on Colorado.

- **At weight 1 the rows fail.** 480 rows from one place add ~20% to stable
  Nature's mass, and the model learns "this loss-like signature is stable",
  which costs real loss on the test plots. **At weight 0.1** (48 row-equivalents)
  the rows still erase the Arizona error and pass.
- **On Cq11_05 they fail at every dose**: the external rows and the hard
  negatives do not compose on loss F1.
- **On W1ac25 at 0.1**, the change Colorado gains is modest:
  - 3,949 px, 63% of it adjacent to existing change (it extends edges);
  - the rest is 1-px speckle on grass/bare;
  - plus 4.8k px of Other → stable Nature.
- **Part of the w = 1 Colorado swing is the class-wise weight refit, not the
  rows.** The M2 loss weight went 0.5 → 2.0 on W1ac25+H, while Cq11_05+H kept
  its weights. Read a map A/B with that in mind.
- **River banks are not found automatically.** Within 30–50 m of water:
  - JRC GSW occurrence flags 1–2.5% of the loss px;
  - WorldCover water/wetland flags 0.5–6%.

  WorldCover bare holds 11k of Colorado's 24k loss px, but that mixes sand bars
  with construction, and elongated components are < 4%. The route is the
  user's marks: `build_hard_negatives.py --polygons marks.gpkg` with a `label`
  column. Stable labels sample only the pixels the map calls change; change
  labels (missed small changes) sample every pixel.

## XP8 — p0003/p0004 as stable Nature, whitening, and the probability bands (2026-11-19)

User, on the `H_a10_W1ac25` maps of the 100-patch random pilot: p0003 (boreal
Canada) and p0004 contain false change and "should all be stable Nature".

**Hard negatives.**
- Rows: every pixel the map calls loss, gain or Other, thinned one per 150 m
  (`build_hard_negatives.py --codes 0,1,3`). That gives p0003 128 rows and p0004
  621.
- Pools `hpw` (west of the bad pixels' median column) and `hpa` (all).
- Arms on `H_a10_W1ac25`: `H_pw10`, `H_pa10`, `H_pa05`.
- Scores against `H_a10_W1ac25`, 15 paired seeds: all three pass the harm rule.
  - `H_pa05`: macro-9 +0.003 (12/15 up), `C->N` +0.020 (13/15 up), every class
    within 0.004.
  - `H_pa10`: `A->A` −0.005 (13/15 down).

Pixels that should be stable Nature:

| patch | H_a10_W1ac25 | H_pw10 | H_pa10 | H_pa05 |
|---|---|---|---|---|
| p0004 | 16,194 | 585 (east half 8,151 → 572, unseen) | 224 | 319 |
| p0003 | 7,490 | 6,414 | 4,354 | 5,712 |

Change IoU against `H_a10_W1ac25` (seed floor: Altiplano 0.907, Colorado 0.899):

| AOI | H_pw10 | H_pa10 | H_pa05 |
|---|---|---|---|
| Altiplano | 0.767 | 0.910 | 0.914 |
| Colorado | 0.897 | 0.841 | 0.907 |
| Oslo | 0.904 | 0.852 | 0.885 |

- Arizona stays clean (≤ 53 px).
- `H_pa05` reduces Oslo gain from 6,002 to 5,142 px (−14%).

Readings:
- p0004 generalises: its unseen east half clears.
- p0003 barely moves. Its false loss is mostly nine-class `N->N` read as
  four-class loss, i.e. the logging rule. It has 128 rows from a 0.75 km² area.
- **Candidate `H_pa05`**, pending the user's map read. p0003 needs finer
  thinning or its own dose.

**Whitening (tested negative).** ZCA on the AlphaEarth 64-D space, fitted per
training fold on 2018 and 2024 pooled, with a 1e-3 ridge (the spectrum runs
6.8x to 0.016x its mean). It was applied to both endpoints, the diff and the
state pool (`label_policy_lab.WHITEN`).
- Calibrated on all rows (`H_zall`):
  - fails `C->A` (−0.022, 14/15 down) and `N->C` (−0.036, 14/15 down);
  - macro-9 −0.007 (14/15 down).
- Calibrated on the confident rows only (`H_zconf`: M2 OOF right and above the
  median confidence):
  - worse. It fails `A->C` −0.028, `C->A` −0.023 (15/15 down) and `N->C` −0.029;
  - macro-9 −0.010 (15/15 down), clean acc9 −0.026.
- Decorrelating the axes costs the rare transitions. Calibrating on easy rows
  fits the covariance to the classes that are already separable. The
  per-column standardisation the networks already do is the right amount.

**Probability bands vs the class map (Oslo).**
- The nine-class map is the band arg-max on 99.95% of pixels. No gate or cost
  step removes detail.
- The road and urban-green detail is sub-0.5: 17% of `N->N` pixels have
  P(Artificial 2024) ≥ 0.2, and 69% of `A->A` pixels have P(Nature) ≥ 0.2.
  These are mixed pixels, and the labelling unit is majority cover.
- An unsharp-mask decode on all nine bands inflates change by 25–47%.
- Restricted to `A->A` ↔ `N->N` swaps (`oslo_nature4_nine_sharp05/10.tif`,
  change untouched), edge density rises 17–33%. But the median new component
  is 1 px, and only 3–14% of swapped pixels sit in components of 10 px or more.
  That is speckle.
- **Route**:
  - ship P(Artificial 2024) and P(Nature 2024) as a cover-fraction layer;
  - mark majority-cover roads and parks the map misses as polygons.

**XP8b — the user's further reads (2026-11-19).**
- p0003's loss is real forest loss: the model was right and those 128 rows
  were wrong labels. The forest loss still mapped correctly with them in.
- `H_pa05` reads better on the maps, and the Oslo `sharp10` decode is better
  than the plain arg-max. It is now `infer_nature4.py --sharpen 1.0`, which
  writes `*_sharp.tif` beside the plain maps. Only `A->A` <-> `N->N` swaps
  (Other <-> Stable at four classes); change pixels are never touched.
- p0007 (bare river bed read as Other / `A->A`) and p0008 (dried-up rivers read
  as Other, nine-class mostly `C->C`) are stable Nature.

Arms, each built on the previous one, all at weight 0.05:
- `H_p4a05`: `H_a10_W1ac25` + p0004's 621 rows (p0003 dropped).
- `H_p47w05` / `H_p47a05`: + p0007, 163 rows from the west half / 357 from all
  of it, 50 m thinning.
- `H_p478a05`: + p0008's 743 rows at 150 m (50 m gave 3,186).

Scores against `H_a10_W1ac25`, 15 paired seeds:

| arm | macro-4 | macro-9 | clean acc9 | largest falls |
|---|---|---|---|---|
| H_p4a05 | +0.001 | +0.002 | −0.006 | A->A −0.003 |
| H_p47w05 | +0.000 | +0.003 | −0.006 | A->A −0.003 |
| H_p47a05 | −0.001 | +0.003 | −0.000 | A->A −0.005 (12/15), other −0.004 (14/15) |
| H_p478a05 | −0.002 | −0.001 | −0.009 (12/15) | A->A −0.005, C->C −0.005, other −0.005 (12/15 each) |

- All pass the harm rule. But each patch adds a small cost on the stable
  classes the rows push against (Other, `C->C`, `A->A`), and
  `H_p478a05` is the first in which no class gains.
- The maps were not run (user's call). Whether p0007's unseen east half
  clears, and whether river banks clear on Colorado and Altiplano, is still
  unread.

- **p0007 leftovers.** `H_p47a05` leaves 66 px of Other on p0007 (from 2,810)
  where the channel moved. They go back in unthinned at 0.05 as `H_p47ra05`:
  - p0007 drops to 16 px;
  - harm rule passes, but `A->A` −0.006 (14/15 down) and gain −0.007
    (11/15 down) are the largest stable/gain costs of any arm so far;
  - p0011 loss is 8,258, between `H_a10_W1ac25`'s 6,955 and `H_p47a05`'s 9,800.
- **p0011's river** (user: a moving channel read as Other and as gain) is
  neither in JRC GSW (0–2% of the pixels) nor near p0007 in AlphaEarth.
  - `src/embedding_similarity.py` scores p0011 against p0007's 2,810 problem
    pixels (max cosine, both years): p0011 Other median 0.39, against 0.80
    for p0007's own unrelated stable pixels. The patch maximum is 0.68.
  - So river-bed rows teach their own river, not river beds in general. That is
    why p0011 did not move.
  - The top tail is still nearly all Other (1,169 of 1,170 px above 0.60),
    pending the user's read of whether it traces the river:
    `data/inference/similarity/p0011_sim_p0007.tif`.

- **p0013** (user, 2026-11-19: its Other is stable Nature).
  - On the served `H_p47ra05` maps p0013 has 28 Other plain and 264 sharpened.
    The 236 sharpening adds sit at median P(`A->A`) 0.35 against 0.016 for
    stable pixels.
  - All 264 went in unthinned at 0.05 as `H_p13a05`. Sharpened Other falls
    264 → 7 on p0013 and 59 → 49 on p0007, and loss falls 234 → 145.
  - Harm rule passes. `A->A` −0.007 (14/15 down) and `C->C` −0.004 (14/15
    down) keep creeping; `C->N` +0.014, macro-9 +0.002, clean acc9 +0.002.
  - p0011: loss 7,482, gain 3,686.

## XP9 — the Cropland regression (2026-11-24)

Question: the hard-negative rows fixed river beds and sparse mountain
vegetation, but `H_w10p53` (the arm that adds p0053 to `H_w10`) maps less
Cropland and built-up than `H_a10_W1ac25`. Where does it come from, and can it
be removed without un-fixing the patches?

Setup. Every map is 5 seeds, `--nine --sharpen 1.0`, read on the sharpened
maps unless noted; the reference is `H_a10_W1ac25` (seeds 0-4) on oslo and the
patches p0000/p0011/p0096 (retention) and p0004/p0007/p0013/p0053/`cov_p0026`
(cleanliness). OOF is 15 paired seeds against `H_a10_W1ac25` (macro-4 0.6096,
macro-9 0.5356), harm rule as in XP2. Every run, with its counts, is in
`data/external/hard_negatives/memory_xp9/xp9_results.json`; the code is opt-in and the default path is
unchanged (the baseline plain maps reproduce pixel for pixel; tests in
`tests/test_base_stats.py` and `tests/test_xp9_flags.py`).

**XP9.0 — the seed floor (E0).** `H_a10_W1ac25` at seeds 5-9 over seeds 0-4:

| ratio s5/s0 | oslo | p0000 | p0011 | p0096 |
|---|---|---|---|---|
| `C->C` | 1.008 | 1.031 | 1.001 | **0.906** |
| `A->A` | 0.998 | 1.000 | 0.993 | 0.960 |

- p0096 is the noisy one (`C->C` 61.6k vs 55.8k). A ratio of 0.90 there is the
  floor, not a regression. `cov_p0026` loss reads 10 vs 42 px: counts that small
  are a draw.
- Cleanliness at the baseline (sharp, non-NN px, p0004/p0007/p0013/p0053):
  20,091 / 3,260 / 354 / 51,077. Those are the errors the hard negatives fix.

**XP9.1 — frozen weights (E1).** `--weights-arm H_a10_W1ac25`, map `C->C` /
`A->A` ratios (oslo, p0000, p0011, p0096):

| map | `C->C` | `A->A` | non-NN p0004/p0007/p0013/p0053 | `cov_p0026` loss |
|---|---|---|---|---|
| `H_w10p53`, own weights | 0.78 0.91 0.79 0.43 | 0.88 0.94 0.93 0.92 | 3 / 0 / 4 / 0 | n/a |
| `H_w10p53`, frozen | 0.92 0.96 0.89 0.80 | 1.00 0.99 1.01 1.11 | 30 / 13 / 6 / 0 | n/a |
| `H_w10`, frozen | 0.95 0.95 0.92 0.94 | 0.98 1.01 0.98 1.11 | 301 / 14 / 8 / 19,999 | 30 |
| `H_w20`, frozen | 0.94 0.97 0.95 0.89 | 0.97 1.00 0.98 1.10 | 139 / 0 / 7 / 12,529 | 15 |

- The non-monotonicity (`w20` keeping more Cropland than `w10`) is gone: both
  lose 3-8% once the weights are held. The own-weights refit was the larger
  part of the regression (oslo `C->C` 0.78 → 0.92, p0096 0.43 → 0.80).
- **It was not all of it.** Frozen `H_w10p53` is still 8-11% short on oslo and
  p0011 and 20% on p0096, outside the floor (1.01 / 1.00 / 0.91).
- `H_w10` and `H_w20` are not cleaning p0053 (they do not hold its rows);
  `H_w10p53` does.
- The weight imbalance is a draw of the 5-seed average. Stable/other column sums
  at 5 seeds: `H_w10p53` 4/3, `H_w10` 3/2.5, `H_w20` 2.5/2.5, base 3/3. At 15
  seeds the free fit gives `H_w10p53` 2.5/3 and `H_w10` 3/3.

**XP9.2 — stable/other parity in the refit (E3).**
`fit_weights(parity=True)` keeps `sum W[:, stable] == sum W[:, other]`. A literal
"skip any move that breaks equality" can never move either column, so those two
move as a pair. 15 seeds, nested weights per fold:

| arm | macro-4 | macro-9 | `C->C` | harm rule |
|---|---|---|---|---|
| `H_w10p53` | 0.6069 | 0.5372 | −0.0095 (2/15 up) | pass |
| `H_w10p53` + parity | 0.6079 | 0.5368 | −0.0104 (2/15 up) | **fail** (`C->C` 13/15) |
| `H_w10` | 0.6069 | 0.5337 | −0.0070 | pass |
| `H_w10` + parity | 0.6084 | 0.5363 | −0.0031 | pass |
| `H_a10_W1ac25` + parity | 0.6111 | 0.5351 | +0.0002 | pass |

- Parity costs nothing (inside 0.002 of the free fit) and does not change the
  base arm's weights. But the **map** is the frozen-weights map: `C->C`
  0.92 1.00 0.90 0.78, `A->A` 1.00 0.97 1.01 1.05, clean 30/13/6/0. The weights
  were never the residual.
- Verdict: negative for the regression, kept as the `--weights-parity` flag.

**XP9.3 — base-only statistics (E2).** `fit(base_stats=mask, base_bn=...)`; the
deployed members are `arch="two_tower"`, whose standardisation had to be wired
separately (the first run was not, so its standardisation change was inert).
Arm suffixes on the parent arm's table: `_wst` standardisation only, `_wbn`
plus BN running-stat recalibration on base rows, `_wmb` plus a **training-mode
BatchNorm that normalises the whole batch with the base rows' statistics**
(train and eval then agree). 15 seeds:

| arm | macro-4 | macro-9 | `C->C` | `A->C` | harm rule |
|---|---|---|---|---|---|
| `H_w10p53_wst` | 0.6061 | 0.5333 | −0.0102 (14/15 down) | −0.017 | fail (`C->C`) |
| `H_w10p53_wbn` | 0.5988 | 0.5026 | −0.0185 | −0.088 | fail (10 classes) |
| BN recalibration only | 0.6004 | 0.5039 | −0.0167 | −0.098 | fail (8 classes) |
| **`H_w10p53_wmb`** | **0.6110** | 0.5307 | **+0.0002** (8/15 up) | **−0.0218 (11/15 down)** | **fail** (`A->C`, `C->A` −0.010, 12/15) |

- **Standardisation is not the cause**: `_wst` equals `H_w10p53` within noise.
  **Recalibrating the running statistics alone is catastrophic** (oslo `C->C`
  0.57): training normalised by whole-batch statistics and serving by base-only
  statistics is a train/eval mismatch the network does not survive.
- Making the training statistics base-only too (`_wmb`) removes the Cropland
  cost in OOF (`C->C` −0.0095 → +0.0002, other, stable, N->N all non-negative)
  and pays on the two rare classes (`A->C`, `C->A`).
- **Map, frozen W, seeds 0-4** (ratios against `H_a10_W1ac25`):

| map | `C->C` oslo / p0000 / p0011 / p0096 | `A->A` | non-NN p0004/p0007/p0013/p0053 | `cov_p0026` loss |
|---|---|---|---|---|
| `H_w10p53_wmb` | 1.02 / 1.05 / 1.04 / 0.89 | 0.99 / 0.98 / 1.01 / 1.06 | 6 / 0 / 5 / 0 | 46 |
| `H_w10p53_wmb`, **seeds 5-9** vs base s5 | 1.02 / 1.05 / n/a / 0.92 | 1.00 / 0.96 / n/a / 1.03 | 10 / 0 / 5 / 0 | 59 |
| `H_w10p53_wbn` | 0.57 / 0.58 / 0.70 / 0.22 | 0.58 / 1.12 / 0.95 / 1.24 | 0 / 0 / 0 / 0 | 0 |

  - `_wmb` is **inside the seed floor on all four retention AOIs and keeps
    the hard-negative patches clean**, on both seed blocks (p0011 on the s5
    block ran out of GPU memory and was not repeated).
  - The OOF harm-rule failure is on the two classes with the fewest plots
    (`A->C` is the class `W1ac25` exists for). Map pixel counts of `A->C` move
    +28% (oslo, 896 → 1,146), −11% and −67% (p0096, 12 → 4 px): not a
    conclusion either way.
  - `NA` falls 15% on oslo and `NC` 26-45%: some Nature change goes the way of
    the stable class. Unread by the user.

**XP9.4 — mix-neutral (E5) and the known split (E6).**

| arm | macro-4 | macro-9 | `C->C` OOF | map `C->C` (4 AOIs) | clean | note |
|---|---|---|---|---|---|---|
| `H_w10p53_mn` (frozen W) | 0.6063 | 0.5370 | −0.0094 | 0.96 0.98 0.92 0.90 | 40/14/7/0 | passes; helps the map, not the OOF |
| `H_w10p53_mn_wmb` | 0.6099 | 0.5317 | +0.0019 (11/15) | 1.05 1.04 1.06 0.93 | 6/0/5/0 | `A->C` −0.028 (13/15): fails |
| `H_w10p53_k01` (E6) | 0.6073 | 0.5375 | −0.0077 | 0.94 0.95 0.87 0.81 | **47,943**/41/19/19 | passes OOF, **fails the map** |

- `mn` rescales every class to the base arm's total weight (`N->N` 2,769 →
  2,468, including the base rows). It recovers half of the map gap and none of
  the OOF one.
- The known split (false change at `known = 0`, false Other at `known = 1`)
  makes the false-change rows stop teaching the stable class: p0004 returns
  (47,943 px) and Arizona's loss returns (12,362). The gate-only rows were
  doing the work. Negative.

**XP9.5 — a local, cosine-gated hard-negative memory (E4).**
`infer_nature4.py --hardneg-mem data/external/hard_negatives/memory_xp9/{all,west}_p00*.parquet --mem-tau 0.80
--mem-width 0.10`: `s` = max cosine of a pixel's unit-norm `[2018 | 2024] /
sqrt(2)` AlphaEarth vector to any memory vector, `g = clip((s - tau) / width,
0, 1)`, and the four-class posterior is blended toward stable by `g` before the
chain rule (so the nine-class map moves to `N->N` consistently). **No
retraining**; applied to `H_a10_W1ac25` with the p0004/p0007/p0013/p0053 pools
(2,587 vectors).

- **Fraction of pixels with `g > 0`: 0.0000 on oslo, p0000, p0011 and p0096.**
  Retention is therefore exactly 1.000 and Oslo is bit-identical to the baseline.
- **Holdout** (memory from the west rows of each pool only, split at the pool's
  median column; east = pixels east of it). Non-NN pixels, sharpened maps:

| patch half | baseline | memory, west only (tau 0.80) | tau 0.90 / width 0.05 | memory, all rows |
|---|---|---|---|---|
| p0004 east | 9,171 | **809** | 1,121 | 0 |
| p0007 east | 1,632 | **17** | 116 | 0 |
| p0013 east | 168 | **0** | 0 | 0 |
| p0053 east | 25,165 | **63** | 2,929 | 0 |

- Over 89 patches (west memory, seeds 0-4, plain) `g > 0` appears on 8: the four
  source patches, and p0042 (0.01% of px), p0070 (3.7%; −444 of 141,849 non-NN:
  −47 `C->C`, −395 `A->A`), p0081 (0.00%) and p0095 (7.1%; −161 of 810). Totals
  over the 89 patches against the baseline: `C->C` ×1.000, `A->A` ×0.983
  (source patches), every other class 1.000. **p0070 and p0095 are the only
  places the memory removes change nobody labelled and need a look.**
- What it does not do: it removes errors that look like ones already judged, in
  AlphaEarth space. A new landscape with a new false-change type is untouched
  (p0011's river has `g = 0`). Its price is a stored parquet and one matrix product per AOI.
- It composes with any base arm; the retention it gives is that of the base arm
  by construction, which `_wmb` has to earn in training.

**Verdicts**

| experiment | verdict |
|---|---|
| E0 floor | `C->C` 0.906-1.031, `A->A` 0.96-1.00 s5/s0; p0096 is noisy |
| E1 frozen weights | removes ~half of the regression; non-monotonicity gone; not enough |
| E2 `_wst` / `_wbn` | negative; BN recalibration alone destroys the map |
| E2 `_wmb` | **map win (floor-level retention, clean), OOF harm-rule fail on `A->C`/`C->A`** |
| E3 parity | free (macro-4 +0.001) but changes nothing on the map |
| E4 memory | **win by construction and on the holdout; zero global drift; a local fix** |
| E5 mix-neutral | helps the map half-way, no OOF effect; with `_wmb` fails on `A->C` |
| E6 known split | negative (the gate-only rows were the fix) |

- Not run: p0011 on the `_wmb` s5 block and `_wbn`-style variants at a second
  seed block. Map verdicts are 5 seeds; `_wmb` replicated on one further block
  (3 of 4 retention AOIs), so it is "a win" only by the project's own bar of 5
  seeds, not a settled one.
- Plan claims checked: the weight imbalance (4/3, 3/2.5) is real at 5 seeds and
  not at 15; the BatchNorm contamination is real but the **fix as written
  (recalibrate running stats) is the worst arm here**; the cosine separation is
  confirmed (g = 0 on all four retention AOIs).
- **The two ways forward need the user's map read**: `H_w10p53_wmb` with
  `--weights-arm H_a10_W1ac25` (a trained fix, costs `A->C`/`C->A` in OOF), or
  `H_a10_W1ac25` (or `H_p47ra05`) plus `--hardneg-mem` (an inference fix that
  cannot touch Cropland on landscapes it has never seen).

## XP10 — river beds from channel-belt x water-transition agreement (2026-11-25)

Question: user-marked hard negatives fix only their own landscape (AlphaEarth
cosine across rivers ~0.2). Does a pool of **many** river reaches, sampled
globally where two public datasets agree, remove the river-bed error on
landscapes it never saw, **without** reverting other land cover? Base is
`H_a10_W1ac25`, every map with `--weights-arm H_a10_W1ac25` (XP9: refitted weights
are a confound), 5 seeds, `--nine --sharpen 1.0`, nine-class sharpened counts.
Every number is in `data/external/river_beds/river_results.json`; code is opt-in,
defaults unchanged (`tests/test_river_bed_pool.py`, `tests/test_river_gate.py`).

**The pool (`src/build_river_bed_pool.py`).**
- Agreement mask, 30 m: Nyberg 2023 `Env` in {2, 3} AND Nagel 2025 SWT `b1` or `b2`
  unmasked AND no WorldCover-2021 built (50) within 30 m, no WorldCover cropland (40),
  Dynamic World built < 0.2. Label `Nature -> Nature`, `known = 2`.
- Reaches: 3 km discs round seeds chosen by 30-degree block round-robin; 25% bare-seeded
  (WorldCover 60), ~30% braided (GRMM >= 50). 64 seeds -> 51 reaches with >= 20 points
  (36 train / 15 holdout, 1,481 points, 50 m thinning). Holdout reaches are >= 200 km from
  any train reach and >= 470 km from every evaluation patch; the three-way split is by reach.
- **Filtered pool `r40c` (the one trained on): 33 train reaches / 929 rows, 15 holdout
  reaches / 425 rows.** Two filters came from the agy review and were verified: Dynamic
  World `crops` >= 0.3 (26 points; the base reads only 31% of them as N->N, i.e. they are
  mostly fields) and SWT flips in 2018+ (52 points; forest -> bare/water is
  `Nature -> Logged` = loss in the crib legend, so N->N is not safe for them; the base reads
  79% as N->N). Composition: WorldCover water 28%, tree 25%, grass 20%, **bare 13%**,
  wetland 11%; 96% `Env` 3 (migration zone), 50% braided, 18% Dynamic World bare > 0.3.
- Candidate seeds came from a 1 km `stratifiedSample` whose image still had `b1`/`b2`
  masked on one side, so seeds sit where **both** advance and recession occur nearby (a
  bias to actively migrating reaches). Points were then sampled correctly at 30 m (after
  `unmask(-1)` sentinels; `sample` drops a pixel if any band is masked). Two 30-degree
  blocks (Greenland, north Atlantic) failed with *User memory limit exceeded*.

**Size of the prize (R0, point read, nine-class, unsharpened).** The base reads
**82%** of the river-bed points as N->N (86% train / 83% holdout reaches after filtering).
Errors: `C->C` 7.7%, `A->A` 5.2% of the unfiltered pool. By WorldCover: **bare 65% N->N,
grass 67%**, water 93%, tree 93%, wetland 98%; Dynamic World bare > 0.3: 64%. The four-class
read is lower (stable 75%) because arg-max does not commute with the group sum. **Three
reaches carry 67% of the holdout errors** (`rv005` Cagayan valley 0.08 N->N and immovable
in every arm; `rv010`, `rv024`). The pool is mostly easy land.

**Arms** (OOF 15 paired seeds vs `H_a10_W1ac25`, macro-4 0.6096 / macro-9 0.5356; maps 5 seeds):

| arm | what | OOF macro-4 / macro-9 | `C->C` / `A->C` F1 delta | harm rule |
|---|---|---|---|---|
| R2 `H_rvr40c_05` | rows N->N at 0.05 | 0.6108 / 0.5362 | -0.0011 / -0.0090 | pass |
| R2 `H_rvr40c_10` | rows at 0.10 | 0.6115 / 0.5363 | -0.0002 / -0.0085 | pass |
| **R3 `H_rvr40c_05_wmb`** | 0.05 + base-only BatchNorm | **0.6131** / 0.5353 | **+0.0014** / -0.0141 | pass |
| R3 `H_rvr40c_10_wmb` | 0.10 + wmb | 0.6129 / 0.5343 | +0.0024 / -0.0157 | pass |
| R5 `..r80nc_03` | 61 reaches, mass-matched (0.03) | 0.6107 / 0.5348 | -0.0039 / -0.0135 | pass |
| R5 `..r80nc_05` | 61 reaches at 0.05 | 0.6098 / 0.5351 | -0.0043 / -0.0146 | pass |

`A->C` falls 0.009-0.016 in **every** river arm (7/15 seeds up at best) without failing the
harm rule; it is the class `W1ac25` exists for and `_wmb` makes it slightly worse, as in XP9.

**(a) Generalisation.**

| arm | holdout reaches N->N (point read) | holdout bare/grass/DW-bare subset (n=186) | p0008 `C->C` | p0007 non-NN | p0011 channel non-NN (66 px) |
|---|---|---|---|---|---|
| R0 base | 0.828 | 0.688 | 23,888 (s5 block: **14,553**) | 3,260 (s5: 4,021) | 40 (s5: 41) |
| R1 memory t0.80 | 0.862* | n/a | **56** | 3,260 | 40 |
| R1 memory t0.85 | 0.841* | n/a | 19,680 | 3,260 | 40 |
| R2 rows 0.05 | 0.842 | 0.699 | 16,297 | 3,076 | 29 |
| R2 rows 0.10 | 0.859 | 0.726 | 8,692 | 3,098 | 19 |
| **R3 wmb 0.05** | 0.852 | 0.710 | **6,830** (s5: 5,114 vs 14,553) | **2,344** (s5: 2,919 vs 4,021) | **24** (s5: 21 vs 41) |
| R3 wmb 0.10 | 0.859 | 0.720 | 3,064 | 2,316 | 15 |
| R4 probe gate | 31% of holdout errors fixed at point level | n/a | 23,843 | 3,260 | 40 |

(*memory is scored on the unfiltered `r40` holdout, 0.821 base.)
- **p0007, p0096 are not covered by the Channel Belt Map or by SWT** (`Env` is background
  everywhere; p0096 has 126 lake px and 69 SWT px). They are the true "unseen kind of
  river" test. p0008's `C->C` error is also **outside** the belt (23,583 of 23,888 px are
  `Env` 1), so the channel mask is the wrong yardstick there and whole-patch counts are
  the read; the p0011 mask is 66 px and is only supporting evidence.
- **The seed floor is large here.** The base at seeds 5-9 is p0008 `C->C` 14,553 vs 23,888
  (-39%) and p0007 non-NN 4,021 vs 3,260 (+23%) (that block also refits the class-wise
  weights, agy review 2 #1). R2 at 0.05 is **inside** that envelope on p0008 and p0007;
  R2 at 0.10 and R3 are below it. Only R3 0.05 was repeated on the second block: p0008
  -71% / -65%, p0007 -28% / -27%, p0011 channel 40 -> 24 / 41 -> 21 on blocks 0 and 5.
- On the holdout reaches the gain is small: +0.024 (R3) to +0.031 (R2 0.10) N->N, carried
  by 2-4 of 15 reaches (`rv048` 0.59 -> 0.86, `rv006` 0.70 -> 0.78-0.81); the bare/grass
  subset moves 0.688 -> 0.71-0.73. **Memory is the only arm that clears p0008 entirely.**

**(b) Reversion.**

| arm | `C->C` ratio, min over oslo/p0000/p0011/p0027/p0002/p0018/p0066/p0088/p0030 | p0096 `C->C` | p0066 `C->C` | clean p0004 / p0053 (base 20,091 / 51,077) |
|---|---|---|---|---|
| floor, base s5/s0 | 0.912 (p0002) | **0.906** | 1.000 | 12,541 / 49,917 |
| R1 memory t0.80 (r40 and r40c) | **0.19-0.23 (p0066)** | 0.958 | **0.19-0.23** | 20,091 / 39,058 |
| R1 memory t0.85 | 0.745-0.777 (p0066) | 1.000 | 0.745-0.777 | 20,091 / 50,156 |
| R2 0.05 / 0.10 | 0.937 / 0.928 (p0011) | 0.993 / 0.976 | 0.996 / 0.987 | 16,843 / 44,082; 16,163 / 40,385 |
| R3 wmb 0.05 (blocks 0 / 5) | 0.956 / 0.957 | **0.860 / 0.883** | 0.999 / 0.962 | 18,678 / 41,270; 14,971 / 49,577 |
| R3 wmb 0.10 | 0.937 | **0.836** | 0.988 | 18,209 / 38,228 |
| R4 probe gate | 0.971 | 1.000 | 0.971 | 19,769 / 51,073 |

- `A->A`, `C->N`, `N->A`, `A->N` ratios are inside the floor for R2/R3 wherever counts
  are large (`C->N` falls 12-42% on every `_wmb` AOI, as in XP9; counts are small).
  Oslo `C->C` 1.00, `A->A` 1.03. `cov_p0026` four-class loss 56-71 px vs 10 / 42 (a draw).
- **R3's only breach is p0096** (Irrawaddy, Myanmar): `C->C` 0.86 and 0.88 against a floor of
  0.906, and 0.836 at dose 0.10. p0096 is itself one of the user's "river read as stable
  Artificial" patches, so some of the drop may be river read as `C->C` going to N->N;
  nothing here can say which. **This needs the user's map read.**
- **Memory is rejected on reversion.** At the XP9 default (t 0.80, width 0.10) the cosine
  gate fires on 6% of labelled `A->A`, 12% of `C->C`, 10% of `C->N`, 15% of `A->N` and 12%
  of `N->C` base plots (`mem_sweep.json`), and p0066 (northern Tunisia, cropland) loses 77-81%
  of its `C->C`. t0.85 still loses 22-25% there and no longer fixes p0008; t0.90 does
  nothing (holdout 0.821). The crops filter did not change it; adding the old four patch
  memories changed nothing but p0053. Local memory does not become safe by adding reaches.

**(R4) Learned gate: negative as implemented.** `src/river_probe.py` (logistic, 128-d unit
AlphaEarth, river rows vs labelled `A->A`/`C->C` plots, threshold = 1% of out-of-fold
`A->A`) fixes 31% of the holdout points read as Other at the point level (1.6% of `C->C` fire).
`infer_nature4 --river-gate` fires only where the four-class arg-max is Other, and on maps
it does **nothing** on p0007/p0008/p0011/p0096 and fires 1.3% of p0066 and 0.8% of p0027.
Cause (verified): most four-class Other pixels it fires on are already nine-class N->N (602
of 650 on p0008), and the A->A/N->N unsharp decode then turns 156 non-fired neighbours of
p0008 into `A->A` (a `-1` spike in the A->A minus N->N margin). A gate on the nine-class
read, after sharpening, was not tried. Not a candidate.

**(R5) Reach-count slope: none detectable.** Point read on the 15 holdout reaches, rows at 0.05:
k = 0, 8, 16, 32, 33, 61 reaches -> 0.828, 0.828-0.833, 0.831-0.833, 0.838-0.842, 0.842,
**0.857**. But total weight grows with k at a fixed row weight (11.7, 22.4, 45.6, 46.5,
85.8), and **mass-matched pairs are flat**: 33 reaches at 0.05 (mass 46.5) 0.842 vs 61 at
0.03 (51.5) 0.845; 33 at 0.10 (92.9) 0.859 vs 61 at 0.05 (85.8) 0.857. The gain tracks the
**dose**, not the number of reaches. The holdout cannot resolve a slope anyway: 73 errors, 3
reaches carry 67%, `rv005` never moves, ~49 movable errors. The OOF cost grows with the
added mass (`C->C` -0.0011 at 33 reaches -> -0.0043 at 61 reaches, both at 0.05). No map was run for the 61-reach pools.

**Verdict.**
- **Generalisation: partial.** Rows at weight 0.05-0.10 with `_wmb` clear 65-87% of
  p0008's `C->C` and ~28% of p0007's non-NN (two seed blocks for 0.05), but leave most of the
  holdout error (the 0.85 ceiling is set by reaches that look like cropland to AlphaEarth)
  and do nothing for a river the pool has no analogue of. Only memory clears p0008 fully.
- **Reversion: not clean.** Memory fails (p0066). Rows pass everywhere except p0096 (R3) and
  sit at the floor edge on p0011/p0027/p0002 (R2).
- **OOF: pass at 15 seeds** for every rows arm, with a consistent `A->C` cost.
- So **no arm is a win** on all three. `H_rvr40c_05_wmb` is the candidate that has the
  best generalisation for the least dose and is awaiting the user's read of p0096 and p0008.
  H_a10_W1ac25 stays the deployed base. Dose, not diversity, is the lever seen here; the
  next lever is probably better yardsticks (the user's marks on a new river, not 15 reaches).

**Agy review 1 (before training; 13 findings, checked against code and CSVs).**
- **Real and fixed:** candidates were drawn from a masked-band image (documented above);
  `focalMax(10 m)` at a 30 m scale is a no-op (documented, harmless); `rvh_*` pools would
  have become `X_rvh_*` training arms in `build_external_arms.py` default mode (now filtered);
  cropland / SWT-2018+ contamination (added the `filter` stage, above); the "unsharpened point
  read is an upper bound" docstring was wrong, sharpening can add `A->A` (corrected);
  antimeridian `thin()` and un-clipped haversine (fixed, not triggered).
- **Real, not fixed:** holdout reaches share 30-degree blocks with train reaches (7/15) —
  distance, not block, was the criterion (>= 200 km, verified); `pick()` resets its block
  counters per stratum, so braided share is 44% rather than 30%; 20-degree OOF block
  exclusion drops 8-47% of the river rows per fold (an unequal dose, as for every pool);
  WorldCover MODE-downsampling at 30 m can hide narrow built-up; Dynamic World `max` masks
  high-latitude pixels.
- **Not a defect / overstated:** "holdout 46% cosine >= 0.80 to a train point" is real and
  explains why memory looks better on holdout than it is (the easy forest/water points);
  `nn_frac + aa_or_other_frac > 1` is the four-class vs nine-class mismatch, both read.
**Agy review 2 (after results, before this section; 12 findings).**
- **Real:** the base seed-block floor includes a refit of the class-wise weights; the p0008 /
  p0007 claims for R2 0.05 are not supported against the floor (stated above); `points.R0` in
  the first results file was the unfiltered pool (replaced); the slope is confounded with
  mass (confirmed by the matched pairs); the holdout cannot show a slope; the p0008 error
  is outside the channel belt and `belt_any` includes real built-up and fields on p0011; the
  gate/sharpen interaction (verified on p0008 and p0027); the probe's threshold ignores
  `C->C`, its CV keeps all positives in every fold and its fold models differ from the final
  one (1% cap is nominal; irrelevant to a verdict that is negative on maps).
- **Verified clean:** no holdout PLOTID in any arm table; probe never sees the holdout;
  PLOTID renaming has no collisions; patch masks sit on the map grids with no nodata.
- Review 2 was run before R3 0.10 and the second seed block finished; neither changes it.

**Not done / limits.** Köppen not used (30-degree blocks); Greenland and the north Atlantic
block returned nothing; no 61-reach map; no Cropland-regression read of R3 against R2 on a
third seed block; R4 on the nine-class read after sharpening; p0096 cannot be delineated by
either dataset, so its read is whole-patch; the user has not read any of these maps.
Files: `data/external/river_beds/` (points, reaches, scores, probe, `river_results.json`),
`data/external/hard_negatives/aef_hardneg_river_{r40,r40c,r80nc}_*.parquet`, arms
`H_rvr40c_{05,10}[_wmb]`, `H_rvr40c_r80nc_{03,05}`, `H_rvk{08,16,32}d{0,1}_05`.

## XP11 — only the river beds the base already reads as built-up (2026-11-25)

Question (user): would adding **only** the river-bed points that the base model reads as stable
`Artificial -> Artificial` beat XP10's all-points pool? XP10 found the gain tracked total added weight, not
reach diversity, so most of its 929 rows were probably dilution. Base `H_a10_W1ac25`; maps `--weights-arm
H_a10_W1ac25 --nine --sharpen 1.0 --batch 50000`, 5 seeds; OOF 15 paired seeds; seed blocks s0 (seeds 0-4)
and s5 (5-9). Every number is in `data/external/river_beds/xp11_results.json` (+ `xp11_arm_points.json`,
`xp11_memory_eval.json`, `xp11_pool.json`, `xp11_oof_vs_base_wmb.json`, map counts `xp11_map_counts.json`).
Code is opt-in, defaults unchanged (`tests/test_misread_arms.py`).

**The bigger pool** (`build_river_bed_pool.py --stage big`, same filters as XP10 incl. Dynamic World crops < 0.3
and SWT flips before 2018 only). 3,145 candidate seeds (`candidates.csv`; a 60-block `candidates_big.csv` run
with 500 per block was stopped, it needs hours of Earth Engine); r11 = 450 seeds at 25 km spacing with a
clustered reach-level holdout (new train and holdout reaches >= 200 km apart), r12 = 900 further train-only
seeds at 10 km spacing; 3 km discs, 30 points per reach, 50 m thinning. **29,934 points in 1,060 reaches scored**
(r40c 1,354 + r80nc 787 + r11c 9,005 + r12c 18,788); holdout 2,358 points in 83 reaches (15 XP10 + 68 new), train
27,576 points. `eligible_reaches` drops training reaches within 200 km of any holdout reach (XP10's own
old-train/old-holdout minimum was **112 km**, not 200: r80n reaches only enforced 100) -> 27,496 train points in 974 reaches.

**Base read of the pool** (5 seeds, frozen weights, nine-class arg-max, unsharpened, `xp11_pool.json`):

| pool / split | points | reaches | N->N | A->A | C->C | other |
|---|---|---|---|---|---|---|
| r40c train (XP10) | 929 | 33 | 0.882 | 0.013 | 0.085 | 0.020 |
| r80nc train | 787 | 28 | 0.891 | 0.038 | 0.048 | 0.023 |
| r11c train | 7,072 | 250 | 0.847 | 0.032 | 0.092 | 0.030 |
| r12c train | 18,788 | 666 | 0.873 | 0.027 | 0.075 | 0.025 |
| r40c holdout | 425 | 15 | 0.828 | 0.054 | 0.075 | 0.042 |
| r11c holdout | 1,933 | 68 | 0.920 | 0.016 | 0.050 | 0.014 |

The A->A hit rate is **2.8%**, below XP10's 5.2% (its filters removed some). **767 eligible train A->A rows over
217 reaches** (the prize; 53 holdout A->A reads over 23 reaches, holdout N->N 0.904); eligible C->C misreads 2,174 rows /
309 reaches. The rows concentrate: top 10 reaches hold 20% of them. Holdout reaches are an easier draw than train (new
holdout: no bare-seeded reaches, 3.5% bare points vs 10.7% in train; agy review 1).

**Arms** (`build_misread_arms.py`; base + rows as N->N, `known = 2`, all `_wmb`; R3 total weight = 929 x 0.05 = 46.45).
Controls take the same row count and weight: T2 random from the whole eligible train pool (`rd*`), T2s
land-cover-stratified (WorldCover class x Dynamic World bare > 0.3) from **non-A->A** rows (`rds100`), T2r same
per-reach multiplicity profile from non-A->A rows (`rdr100`), T1nb A->A rows with Dynamic World built <= 0.10
(`aanb100`), T3 A->A + C->C misreads (2,941 rows) vs its random control.

**The reference has to be `H_a10_W1ac25_wmb`, not the plain base.** Every arm here and in XP10 is trained with
`_wmb`, so every arm-vs-R0 ratio contains the `_wmb` effect. The row-free `_wmb` base (new, 15 OOF seeds, maps s0/s5,
points) alone: OOF `A->C` -0.017 (the "`A->C` -0.009..-0.016 in every river arm" of XP10 is `_wmb`, not the rows),
p0008 `C->C` 23,888 -> 15,115 (-37%), p0007 non-NN 3,260 -> 2,197 (-33%), **p0096 `C->C` 0.908 and p0066 `A->A`
0.906** (the "R3 breach" at p0096 in XP10, 0.86, is mostly `_wmb`), cov_p0026 loss 10 -> 35. **R3's p0007 gain over
`_wmb` alone is nil** (2,344 vs 2,197). Below, map ratios are against the `_wmb` base on the same seed block, with
that base's own s5/s0 floor (CC 0.902-1.033, A->A 0.891-1.055; p0066 A->A 0.996, p0096 `C->C` 0.902).

Point read on the **holdout reaches** (2,358 points; `xp11_arm_points.py`), s0 / own-block s5. "fixed" = share of the
base's own holdout A->A reads now N->N (53 s0 / 45 s5 points; the base with seeds 5-9 alone moves 19% of the
seeds-0-4 reads, which is the noise floor of that measure):

| arm (total weight) | holdout N->N s0 | A->A fixed s0 | A->A fixed s5 | old 15 reaches N->N | labelled A->A recall (in-sample) |
|---|---|---|---|---|---|
| base / `_wmb` base | 0.904 / 0.908 | 0 / 4% | 0 / 7% | 0.828 / 0.828 | 0.672 / 0.672 |
| XP10 R3 (46.45) | 0.937 | 45% | - | 0.852 | 0.669 |
| `aaq25` (11.6) | 0.934 | 57% | 58% | 0.857 | 0.666 |
| `aaq50` (23.2) | 0.950 | 77% | - | - | - |
| `aa05` (38.4) | 0.961 | 89% | - | - | - |
| **`aaq100` (46.45)** | **0.964** | **91%** | **91%** | **0.904** | 0.658 |
| `aanb100` (46.45) | 0.965 | 92% | - | - | - |
| control random `rdq25` / `rdq50` / `rdq100` | 0.920 / 0.928 / 0.939 | 23% / 32% / 47% | 16% / - / 47% | 0.847 (rdq100) | 0.669 |
| control stratified `rds100` | 0.947 | 51% | 51% | 0.859 | 0.668 |
| control reach-matched `rdr100` | 0.935 | 42% | 47% | - | - |
| T3 `acq50` / control `rdc50` (23.2) | 0.950 / 0.930 | 49% / 30% | - | - | - |

**Targeting vs dose.** Both matter and they are separable. At every dose the A->A-targeted arm fixes about twice as
many holdout A->A reads as the dose-matched random control (23 -> 57%, 32 -> 77%, 47 -> 91%), and the land-cover- and reach-matched controls
(non-A->A rows) sit at the random control's level (42-51%), so it is **not** bare-bar enrichment or reach concentration.
Dose: 1/4 of R3's weight on A->A rows (57%) already beats R3's all-points pool (45%); the
p0007 / p0053 / p0004 contrasts below agree. It is **not free**: the same weight costs stable built-up elsewhere.

Maps against the `_wmb` base, same seed block (`xp11_results.json: vs_base_wmb`), s0 / s5:

| arm | p0007 non-NN (base 2,197 / 3,071) | p0053 non-NN (base 50,991 / 51,333) | p0004 non-NN (21,637 / 14,085) | p0008 `C->C` (15,115 / 9,579) | p0096 `A->A` ratio | p0066 `A->A` ratio (floor 0.99) | oslo / p0000 `A->A` | min `C->C` ratio (p0096) |
|---|---|---|---|---|---|---|---|---|
| XP10 R3 | 2,344 / 2,919 | 41,270 / 49,577 | 18,678 / 14,971 | 6,830 / 5,114 | 1.00 / 1.02 | 0.98 / 0.99 | 1.013 / 1.010; 1.027 / 0.982 | 0.948 / 0.961 |
| **`aaq100`** | **684 / 1,176** | **8,321 / 12,040** | **9,815 / 7,830** | 9,050 / 6,085 | 0.954 / 0.953 | **0.814 / 0.835** | 1.004 / 0.992; 1.007 / 0.963 | 0.944 / 0.954 |
| control `rdq100` | 2,074 / 2,638 | 43,172 / 49,099 | 18,731 / 14,714 | 11,054 / 6,669 | 1.005 / 1.006 | 0.973 / 0.999 | 1.003 / 1.013; 1.016 / 0.983 | 0.956 / 0.974 |
| `aaq25` | 1,730 / 2,313 | 30,824 / 36,606 | 15,466 / 12,068 | 14,902 / 9,450 | 0.993 / 0.993 | 0.925 / 0.953 | 1.003 / 1.007; 1.013 / 0.978 | 0.967 / 0.970 |
| control `rdq25` | 2,248 / - | 46,945 / - | 19,119 / - | 16,043 / - | 1.012 / - | 0.978 / - | 1.004 / 1.015 | 0.976 / - |
| `rds100` (stratified) | 1,975 | 43,952 | 17,524 | 8,926 | 1.005 | 0.964 | 1.007 / 1.013 | 0.946 |
| `rdr100` (reach-matched) | 2,178 | 45,280 | 19,278 | 10,419 | 1.008 | 0.971 | 1.001 / 1.012 | 0.953 |
| `aanb100` | 672 | 9,231 | 10,211 | 7,511 | 0.964 | 0.818 | 1.008 / 0.988 | 0.942 |
| `aa05` (38.4) | 835 | 11,002 | 10,628 | 10,000 | 0.960 | 0.832 | 1.003 / 0.994 | 0.951 |
| T3 `acq50` / control `rdc50` | 1,899 / 2,175 | 38,944 / 45,645 | 16,535 / 18,175 | 8,464 / 10,318 | 0.985 / 0.993 | 0.944 / 0.980 | 1.006 / 1.004 vs 1.004 / 1.009 | 0.987 / 1.003 |

- **Target errors: only the A->A-targeted arms move them**, by 3-8x the control: p0007 -69% (s0) / -62% (s5) from the
  `_wmb` base (control -6% / -14%), p0053 -84% / -77% (control -15% / -4%), p0004 -55% / -44% (control -13% / +4%).
  p0053 and p0004 are the user's stable-Nature patches read as built-up, so those are real removals (the user's read is open).
- **Costs the control does not pay.** (1) p0066 (northern Tunisia, cropland) loses 17-19% of its `A->A` against a
  0.99 floor (`aaq25`: 5-8%); the control and R3 lose 0-3%. Whether that is built-up or a greenhouse/field edge is a map question. (2) OOF `A->A`
  F1 -0.0080 (0/15 seeds up) at R3's mass and -0.0078 at 38.4, -0.0027 (5/15) at 11.6, against -0.0009..-0.0036 for the
  controls; the harm rule passes everywhere but `rdq25` (`A->C` -0.021, 11/15; the control, a knife-edge, `A->C`
  is also -0.017 for the row-free `_wmb` base). In-sample labelled `A->A` recall 0.672 -> 0.658. (3) `A->A` on true built-up
  elsewhere stays inside the floor: Oslo 1.004 / 1.007, p0000 0.99 / 0.96 (s5 floor 0.994-1.00 on p0000; **0.963 is below it, one block**).
- **Not fixed: the user's p0096.** Its `A->A` pixels fall by 4.6% (24,292 -> 23,180; `_wmb` floor 0.945-1.0) and
  p0096 `C->C` is at -2..-6% (same as R3 and the controls): **targeting A->A rows does not clear a river read as built-up on a
  landscape the pool has no analogue of** (84.9% of holdout A->A points have cosine >= 0.80 to a train A->A point
  and p0096 is outside GCBM/SWT coverage). p0008 (`C->C`) is also not helped beyond the dose: R3's all-points pool (6,830) beats
  `aaq100` (9,050), and the T3 arm (`C->C` rows included) 8,464 vs its control 10,318.
- **Weights.** Served with its own refit class-wise weights, `aaq100` loses far more: `C->C` min 0.768 vs the `_wmb` base
  (p0096; p0011 0.864), `A->A` min 0.644 (p0066), p0008 `C->C` 2,277, whereas its control stays at 0.903 / 0.942.
  The targeted rows must be served with the frozen base weights (XP9 E1 again).
- **OOF harm rule** (15 paired seeds vs `H_a10_W1ac25`, `xp11_score_arms.py`): all 12 targeted and control arms pass
  except `rdq25`; macro-4 is +0.000..+0.005 for every arm and macro-9 -0.003..+0.001. Against the `_wmb` base the
  targeted arms' `A->A` F1 is the only separation (table in `xp11_oof_vs_base_wmb.json`).

**T4 — memory built from the A->A rows, applied only where the base decodes `A->A`** (`--hardneg-mem
--hardneg-mem-only-from AA`, restricts to nine-class A->A **and** four-class Other **and** valid; no training).
- By construction it cannot touch Cropland: **`C->C` ratio exactly 1.000 in all ten retention patches, every tau**, and
  on 6,414 labelled plots it touches 0.12% of `C->C` (unconditional: 8.0% of true `C->C` at tau 0.80, 1.0% at 0.85).
- Point level (holdout, n = 53 base A->A reads): tau 0.80 fixes **79%** of them (random-row memory of the same size 53%),
  0.85 57% (25%), 0.90 21% (11%); it also turns **6.4% / 2.4% / 0.4%** of labelled true `A->A` plots into Nature (random
  memory 3.2% / 0.9% / 0.1%). Fixed per harmed plot is the same as the random memory (12 vs 17, 24 vs 27): **no targeting gain**.
- Maps: it does nothing where it matters. p0007 3,260 -> 3,260, p0008 `C->C` 23,888 -> 23,888, p0096 `A->A` 24,364 -> 24,364,
  p0004 unchanged, p0053 51,077 -> 48,036 (tau 0.80) / 50,970 (0.85); tau 0.80 costs p0066 `A->A` -18% (0.821), Oslo 0.998, p0000 0.990;
  tau 0.85 is within 0.980 everywhere; tau 0.90 a no-op. Random-row memory is no different (p0066 0.966 at tau 0.80).
  agy review 2 reports a `restrict_gate x sharpen` halo (+567 Oslo / +1,388 p0066 `N->A` flips at tau 0.80, net `A->A` still ~1.0);
  not independently verified. **Negative: harmless, ineffective.**

**Verdict.**
- **Pool size: not too small.** 767 A->A train rows over 217 reaches (>= 500 target), 53 holdout reads over 23 reaches.
- **Targeting beats dose on the target and costs `A->A` elsewhere.** At R3's total weight (46.45) the A->A-only pool fixes 91% of
  the holdout A->A reads (R3 45%, three matched controls 42-51%) and removes 62-84% of p0007 / p0053 / p0004's false non-Nature (controls
  <= 15%); at 1/4 of the weight it already matches or beats R3. It is a **ratio lever** (rivers-as-built-up down, p0066 `A->A` -8..-19%, OOF
  `A->A` F1 -0.003..-0.008, labelled `A->A` recall -0.6..-1.4 points), not free, and **it does not reach p0096** or help p0008 beyond dose.
- **Recommended: none replaces the deployed base.** The efficient candidate for the user's map read is **`H_aaq25_wmb`**
  (served `--weights-arm H_a10_W1ac25`; 767 rows at 0.0151, total weight 11.6): both seed blocks, OOF `A->A` -0.0027 and p0066 0.925 / 0.953
  (the largest cost); `H_aaq100_wmb` if the user wants p0007 / p0053 cleared and accepts p0066 -17%.
  Memory (T4) is not recommended. Open: p0066 and p0053 need the user's read; a post-sharpen gate; a `_wmb`-free way to train
  the same rows (the base weights are the confound XP9 found).
- **Correction to XP10:** its `A->C` cost, the p0096 `C->C` "breach" and R3's p0007 gain are `_wmb`, not the river rows; compare
  to `H_a10_W1ac25_wmb`.

**Agy reviews (Gemini neon).** *Review 1 (pool)*, fixed: phantom holdout centres with `--holdout-share 0` (r12 lost
coverage, no leakage); cumulative braided/bare stratum targets; `restrict_gate` four-class and validity conditions; a
`--hardneg-mem-only-from` without memory now errors; the unfiltered `rvt_r40` pool in `pool_of`; the missing controls
(stratified, reach-matched, built-up-clean, own seed block). Unfixed (documented above): clustered, easier holdout (22 clusters + 15
reaches, no bare reaches in r11 holdout); `candidates.csv` reused; the 200 km buffer is centre-to-centre (25 train points in 2 reaches
at 197.7-200 km); 85% of holdout A->A points are cosine >= 0.80 to a train A->A point; selection on seeds 0-4 and enrichment of Dynamic World built > 0.10
(11% vs 3.3%; `aanb100` shows it does not drive the result). *Review 2 (results)*, fixed: stale/incomplete results file (OOM-failed
p0030 / p0096 reruns), no `_wmb` base (added, see above), refit-weights maps, dead test line, stratified top-up, reach-matched docstring.
Unfixed: gate x sharpen halo, in-sample labelled reads, `rdq*` vs `rd05` different draws, R3 keeps `rv021` (125 km from a holdout reach),
s0 vs s5 differ in seeds and refit weights (compare only within a block), per-fold dose differs under 20-degree block exclusion.
*Honest limits*: map OOMs on p0008 / p0030 / p0096 when two GPU jobs overlapped (rerun alone at `--batch 10000`; counts identical in kind);
five patches are the user's read, not a score.

**Run dirs** (all `data/inference/nature4_20261125_<time>_20261118b_<arm>_s<block>`; read `*_nature4_nine_sharp.tif`; three dirs per run = main patches / p0011 / p0008 (and p0030+p0096 for the T3 arms)): `H_aaq100_wmb` s0 20261125_013059/20261125_013427/20261125_030108, s5 20261125_014827/20261125_015149/20261125_015241; `H_aaq25_wmb` s0 20261125_022211/20261125_022529/20261125_022621, s5 20261125_025134/20261125_025458/20261125_025549; `H_rdq100_wmb` s0 20261125_013518/20261125_013843/20261125_030159, s5 20261125_015332/20261125_015656/20261125_015749; `H_a10_W1ac25_wmb` s0 20261125_033020/20261125_033343, s5 20261125_033435/20261125_033755; memory tau 0.80 20261125_013936/20261125_014305, 0.85 20261125_014354/20261125_014731 (plain base arm dirs); refit-weights `aaq100` 20261125_031331/20261125_031651/20261125_031742/20261125_031834. `xp11_map_counts.json` lists every run. Reproduce: `build_river_bed_pool.py --stage big|points|filter|aef`,
`score_aef_points.py --save-rows`, `xp11_pool_report.py`, `build_misread_arms.py`, `label_policy_lab.py --arms H_aaq100_wmb ... --seeds 0..14`,
`xp11_score_arms.py --verdict`, `xp11_arm_points.py`, `xp11_memory_eval.py`, `xp11_rmap.sh` / `xp11_rsum.py` / `xp11_assemble.py`.

## Verdict

- **New best (user's map read, 2026-11-19): `H_p47ra05` served with
  `--sharpen 1.0`.**
  - It is `H_a10_W1ac25` plus, each at weight 0.05, p0004's 621 rows, p0007's
    357 river-bed rows and the 66 p0007 leftovers. p0003 is dropped: its loss
    is real.
  - Its scores and maps are in XP8b.
  - Reproduce: `NATURE4_DEF=crib infer_nature4.py --arm 20261118b/H_p47ra05
    --seeds 5 --nine --sharpen 1.0`, then read the `*_sharp.tif` maps.
  - Open: p0011's river (needs its own rows), p0008 (`H_p478a05` is built and
    scored on the older base, not mapped), and the accumulating gain/`A->A`
    cost of further hard negatives.
- **XP9 candidates (2026-11-24), awaiting the user's map read; none replaces the
  entry above yet.** `H_w10p53` loses 8-20% of Cropland on oslo/p0011/p0096 even
  with frozen weights. Two ways remove it while keeping the hard-negative patches
  clean: `H_w10p53_wmb` (base-only training-mode BatchNorm, frozen weights;
  fails the OOF harm rule on `A->C`/`C->A`), and `--hardneg-mem` on
  `H_a10_W1ac25` (zero retention cost by construction, unseen east halves
  cleaned 91-100%).
- *Superseded*, the earlier candidate **`H_a10_W1ac25`.** It is W1ac25 plus the 480 Arizona hard
  negatives at weight 0.1.
  - It passes the harm rule, removes the false loss the user found, and stays at
    the seed floor on Altiplano and close to it on Colorado.
  - The external pools drop out: Cq11_05's map change was the wrong way
    (Altiplano), and its rows do not compose with the hard negatives.
- External stable Cropland is closed at every level. External stable Nature is
  usable only gate-only.
- **Next**: the user's polygons (river banks, missed small changes) through the
  same route, at the same low dose.

## Superseded verdict (XP5/XP6)

- Candidate `Cq11_05`; `Cq11_05G50` only if Colorado's new built-up is right.
  Superseded by XP7.

## Superseded verdict (before XP5/XP6)


- **Cq11_05 is the only composition that passes.** It adds 9,303 external rows
  at 0.05 of each class's base weight. It costs −0.004 macro-4 (12/15 seeds),
  gains +0.003 macro-9, and buys 1.9 points of coverage, almost all of it in
  built-up classes.
- **Stable Cropland and Nature rows from any external pool are closed.**
- Whether that coverage is worth a slightly lower four-class read is a map
  question, not a metric question. The only evidence able to show it is the map
  on uncovered terrain; Oslo and Xi'an are both covered.

**Open**:

- **Partial labels** through the known-level mask: lucas/lt stable rows at
  known = 1, the level that does not depend on the Cropland/Nature boundary.
- A second-source **agreement filter** on lt/lucas.
- **Coverage-targeted** row selection: keep only the external rows nearest the
  uncovered pixels.
- An `infer_nature4.py --arm 20261118b/Cq11_05` map pair on a bare or desert
  AOI.
