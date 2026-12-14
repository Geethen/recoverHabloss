# Label policies from the audit and round one (2026-11-18)

**Question.** Every audit batch (`aud_reg*`, read by e1/e2; `aud_sup*`, read by
e3/e4) and round one (cov001/rar001, read by e1/e2) is now double-read. Which way
of turning those readings into training labels -- agreement filters, grouping
ambiguous cases, vote weights -- improves the model?

**Model under test**: the four-class Nature ensemble of
`data/inference/nature4_20261012_120317` (`infer_nature4.py`, M1/M2/M3,
class-wise weights), read at **both** its levels: four-class
(loss/gain/stable/other) and nine-class (chain-rule composition). Not the
deployed `s2off_centre_m3s3_bf`.

**Verdict.** No label policy moves either read. Its class weighting, dosed on
`Artificial -> Cropland` alone (**W1ac25**), is a replicated single-class win;
the same dose on `Cropland -> Nature` is negative.

Original verdict: no label policy moves either read. The one large effect found --
`Artificial -> Cropland` woken from F1 0.02 to 0.30 -- is **class weighting**, not
label quality: it reproduces with no agreement information at all (W1um) and
vanishes when the class mix is held fixed (U50cm).

## What the readings say (inputs)

Latest call per expert only (`label_rounds.dedupe`; the sheet upserts on
campaign/batch/point/expert and has no repeated keys).

* 451 audited base plots: 203 confirmed, 80 relabelled (69 two-reader
  corrections + 11 twice-labelled plots settled on the label that was not the
  training target), 168 disputed. Round one: 101 agreed, 28 settled by e3/e4,
  21 disputed.
* Readers agree with each other 67% (reg, kappa 0.61) and 56% (sup, kappa 0.48);
  a reading matches the file 64% of the time (blind 60%).
* Four-class agreement with the file on the random set: stable 0.82, other 0.82,
  **loss 0.49, gain 0.44** -- the two classes the ensemble is weakest on.
  Change is read as stable (29% of change readings) far more than the reverse
  (17%). Disputes concentrate on rare classes (`Cropland -> Nature` 56%).

## Protocol

* `src/build_label_policies.py` -> `data/label_pool/label_points_20261118b.parquet`
  (one row per point, every reading, consensus, fixed test label) and
  `arms_20261118b/<arm>.parquet` (PLOTID, label, weight, known).
* `src/label_policy_lab.py`: the lab's five spatial folds over 6,414 base plots;
  round-one rows join a fold by the 20-degree block rule; state pools cut to the
  fold's training blocks. **S0 through this harness reproduces nature4_lab's
  cached OOF posteriors for M1, M2 and M3 with max |dp| = 0.0.**
* **Test labels fixed across arms**: agreed label where both audit readers agree,
  file elsewhere; the 168 disputed plots unscored in every arm (6,246 scored).
  Logged forest is loss at four classes, Nature -> Nature at nine.
* Class-wise member weights refitted per arm, seed and fold against the fixed
  labels. 15 seeds, paired against S0. Floor: S0 at seeds 100-114 (S0b).
* `fit(sample_weight=, known=)` (model_zoo) carries row weights and a known-level
  mask (2 nine, 1 four, 0 the gate) through the main loss, deep supervision,
  Dice and the siamese cosine term; `tests/test_label_policy_weights.py`.
* **The ensemble's gate is Nature change (loss/gain) vs not**, not the nine-class
  change flag: `Cropland -> Artificial` sits on the stable side with
  `Cropland -> Cropland` (natother middle / `natother4`). The S4 grouping is
  defined on that gate.
* Rules settled with the user: logged forest keeps its file label when readers
  say Nature -> Nature, any other agreed call replaces it; the file label gets
  one vote in W1/W2 (confidence 2 in W2); class-reliability weighting held back.

## Results (15 seeds, paired vs S0)

S0: four-class macro-F1 0.612 (loss 0.560, gain 0.366), nine-class macro-F1
0.477, `A->C` F1 0.024 / AP 0.284, `C->N` F1 0.126. Floor (S0b - S0): -0.0005 /
-0.0021, per-seed sd 0.006 on both macro-F1s, 0.016 on gain F1, ~0.015-0.02 on
the 138 agreed random points.

| arm | rule | d macro-4 (up) | d macro-9 (up) | notable |
|---|---|---|---|---|
| S1 | + round one as read (e1, else e2) | -0.002 (4) | -0.002 (3) | |
| S2 | consensus, disputed dropped | +0.000 (8) | -0.005 (4) | gain +0.006 (12) |
| S3 | S2's control: random drop, class-matched | -0.000 (7) | -0.012 (0) | |
| S4 | S2 + disputed at finest agreed level (20 four-class, 40 gate) | +0.000 (6) | -0.003 (4) | gain +0.007 (12) |
| S5 | corrections only, disputed at file label | -0.000 (6) | -0.003 (5) | |
| S6 | S2 minus confidence-1 / unsure / mixed | -0.002 (6) | **-0.014 (0)** | `C->N` F1 -0.080 |
| W1 | vote shares | +0.001 (8) | +0.001 (7) | `A->C` AP +0.029 (13) |
| W2 | vote shares x confidence | +0.001 (9) | -0.001 (6) | |
| U50 | W1, single-label points at 0.5 | -0.002 (6) | **+0.031 (15)** | `A->C` F1 +0.276, AP +0.090 |
| U50cm | U50, each class rescaled to W1's mix | -0.000 (7) | +0.000 (9) | |
| W1um | W1, each class rescaled to U50's mix | -0.001 (4) | **+0.037 (15)** | `A->C` F1 +0.320, AP +0.085 |

* **Agreement filtering is neutral at best.** Dropping rows costs the rare
  nine-class transitions (S2, S6), the section-T result again; but disputed rows
  are worth less than random rows -- S2 beats its control S3 by +0.007 macro-9
  (11/15) and +0.045 `C->N` F1 (10/15).
* **Grouping and vote weights are flat.** S4/W1's gain-F1 lift (+0.006-0.007,
  11-12/15) is inside the floor's spread.
* **The clean random set cannot separate arms**: four-class accuracy +0.010-0.013
  for S2/S4/W1/U50 against a per-seed sd of 0.018.
* **U50 is class weighting.** Down-weighting single-label points raises
  `A->C`'s share of the training mass 0.0072 -> 0.0114 (its plots are
  disproportionately double-read: rar001 and the hard audit set). The 2x2:
  U50 - U50cm = +0.031 macro-9 (15/15); W1um - W1 = +0.036 (15/15); U50cm - W1 =
  -0.001; U50 - W1um = -0.006 (2/15). The within-class weighting contributes
  nothing; the class mix contributes all of it. U50 predicts `A->C` 14x per seed
  at precision 0.53, recall 0.22 (S0: 2x, 0.23, 0.01) -- comparable to the tail
  specialist (F1 0.314 at precision 0.52) with no second network, and the AP rise
  says the ranking improved, not only the prior.

## The `Artificial -> Cropland` weight as a lever (same day)

W1um isolated to the one class (`build_label_policies.py --controls`, `DOSES`):
W1's rows with `A->C`'s total weight x1.6 / x2.5 / x4; the no-new-data version
(S0's original labels, x1.6); and the O3 coarse3 cost gate
(`label_policy_lab.nested_cost9`: nested multipliers on the four commissioned
transitions, maximising nine-class macro-F1 on the other folds) as the free
decision-rule alternative, applied to every arm. 15 seeds, paired. `A->C` has 35
scored plots, so its F1 is a small-sample number; every row below is 14-15/15.

| arm | macro-9 | `A->C` F1 (P / R) | `A->C` AP | macro-4 | cost-gated macro-9 |
|---|---:|---|---:|---:|---:|
| S0 | 0.477 | 0.02 (0.15 / 0.01) | 0.284 | 0.612 | 0.503 |
| S0ac16 (original labels) | 0.503 | 0.24 (0.48 / 0.17) | 0.331 | 0.612 | 0.521 |
| W1ac16 | 0.511 | 0.32 (0.53 / 0.24) | 0.367 | 0.614 | 0.524 |
| **W1ac25** | **0.534** | **0.53 (0.56 / 0.51)** | **0.458** | 0.614 | 0.529 |
| W1ac40 | 0.532 | 0.52 (0.48 / 0.56) | 0.463 | 0.613 | 0.528 |

* **It is a single-class lever with no visible trade.** The macro-9 rise is the
  `A->C` F1 rise / 9. Four-class macro-F1, `A->A` (0.698-0.700), `A->N`,
  `C->C`, `C->N` and gain/loss F1 are all within the floor at every dose.
  Precision does not fall until x4 (0.56 -> 0.48), where recall still rises:
  the dose peaks near x2.5.
* **It beats the free cost gate and composes with it.** The gate on S0 reaches
  `A->C` F1 0.27 / macro-9 0.503; W1ac25 unweighted reaches 0.53 / 0.534. The
  gate cannot move AP (a per-class multiplier does not reorder a class's
  column) and the weight moves it 0.284 -> 0.458, so the network is ranking the
  class better, not only predicting it more. Gated on top: W1ac16 cost - S0 cost
  = +0.021 macro-9 (15/15).
* **The new labels matter once the class is weighted.** W1ac16 - S0ac16 =
  +0.008 macro-9 (12/15), `A->C` AP +0.037 (14/15): the audit and round one take
  `A->C` from 46 to 64 training rows (rar001 retrieval and the hard audit set),
  and unweighted those rows were invisible (W1 vs S0: AP +0.029, F1 +0.012).
* Not compared directly: the tail specialist (F1 0.314 at P 0.52) was measured on
  the deployed model's folds and test labels, not on this ensemble's.

## Replicate, the `Cropland -> Nature` dose, and the maps (same day)

**Seed-block replicate.** W1ac25 at seeds 100-114 (`W1ac25b`), paired against S0
at the same seeds (`S0b`): macro-9 +0.059 (15/15), `A->C` F1 +0.50 (P 0.54 /
R 0.49), AP +0.163 (15/15), cost-gated macro-9 +0.027 (15/15), macro-4 +0.001.
Block one read +0.057 / +0.51 / +0.174. **It replicates.**

**`Cropland -> Nature` dose (W1cn16/25/40, and W1ac25cn25).** Negative. `C->N`
recall rises (+0.05 / +0.07 / +0.09, 14-15/15) but precision falls by about as
much (0/15 at x2.5 and x4), so `C->N` F1 gains +0.015-0.019 and **AP does not
move** (+0.000-0.005): the network has no better ranking of the class to give,
unlike `A->C`. The extra `C->N` calls come out of four-class gain: gain F1 -0.013 /
-0.042 / -0.052 (0-2/15), macro-4 -0.003 / -0.012 / -0.015. Stacked on W1ac25 the
same: macro-9 +0.003 (8/15), macro-4 -0.014 (0/15). `C->N` is the class the
readers dispute most (56%), so a weight on it amplifies the noisiest labels.

**Maps.** `infer_nature4.py --arm TAG/ARM [--seed-start k]` trains the members
on an arm's rows/weights/known levels and fits the class-wise weights on that
arm's cached OOF against the fixed test labels. **S0 through it reproduces
`nature4_20261012_120317` (xian_slide4) pixel for pixel at both levels.** Two
seed blocks per arm (0-4, 5-9), `src/label_policy_maps.py`:

| AOI | `A->C` px S0 | `A->C` px W1ac25 | self-IoU W1ac25 | taken from (S0's read) |
|---|---:|---:|---:|---|
| xian_slide4 (263 k px) | 2 / 0 | 5,888 / 7,450 | 0.79 | `C->C` 55%, `A->N` 43% |
| oslo (3.0 M px) | 0 / 0 | 986 / 1,041 | 0.82 | `C->C` 79%, `A->N` 22% |

* The new class is **coherent, not speckle** -- it reproduces across seed blocks
  at an IoU near the other established classes'. Whether 2.5% of Xi'an is
  plausibly built-up turned to cropland is a map read for the user
  (`cropland-must-grow-from-nature`), not something the plots can score.
* Elsewhere W1ac25 moves the nine-class Xi'an map more than its own floor:
  `A->N` +38% / +25% (cross-IoU 0.65-0.69 vs self 0.90-0.93), `C->C` -21%. Part
  of this is the **class-wise weights**, which are refitted per seed block and
  differ between blocks for both arms (W1ac25 block 0: M1 gain x3, the source of
  its 41.8 k four-class gain vs 33.5 k in block 1); the four-class Xi'an map's
  self-IoU on gain is 0.80 for W1ac25 against 0.92 for S0. Oslo moves less
  (four-class cross-IoU 0.78-0.98, inside or near both floors).
* Maps: `data/inference/nature4_20261118_14*_20261118b_{S0,W1ac25}_s{0,5}/`;
  tables in `data/analysis_results/label_policy_lab/logs/maps_{xian,oslo}.txt`.

## What is open

* **W1ac25 is the candidate** -- W1's vote-share labels with `A->C` weighted
  x2.5 -- a change to the nature4 ensemble's training, not to the deployed
  model. It replicates; what remains is the user's read of the `A->C` pixels on
  the Xi'an and Oslo maps. `C->N` is not reachable by the same lever.
* The class-wise member weights are refitted per seed block and move the
  four-class Xi'an map more than the network does; fixing them once (e.g. on 15
  seeds' OOF) would make map A/Bs cleaner.
* The labels themselves: 80 relabels and 168 disputes are ~4% of rows, too few to
  move a 6,414-plot score. The audit's own error estimate (12%, 25% counting
  half the disputes) says the frame is noisier than that; the binding constraint
  is still how many plots have been re-read, not how the readings are combined.

Files: `data/analysis_results/label_policy_lab/20261118b/` (`per_seed.csv`,
`summary.csv`, cached OOF per arm/member/seed), logs in `../logs/`.
