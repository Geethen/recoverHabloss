# Tyukavina et al. (2026) tree-cover-loss drivers as a change pool

Zenodo 17652509, Science 10.1126/science.adz9042, CC-BY-4.0. 600 stratified
5 km blocks (439 with loss), 2018 tree-cover loss mapped at ~2.8 m in
EPSG:4326 and attributed to a driver from three years of post-loss imagery.
Raster values 1-6 are a **per-block index** into the Drivers sheet
(InitialTreeCoverX / DisturbanceTypeX / DriverX), not a global code. No
per-pixel date beyond "2018". Data in `data/external/tyukavina2025_drivers/`,
probe in `src/probe_tyukavina.py` (needs openpyxl on PYTHONPATH; geo lacks it).

## TY0. The vetting bars (the §AA/§AB template)

Georeferenced: yes (all 7,272 sampled cells fall inside their block's stated
bounds). Commissioned transitions present: `Nature -> Artificial` and
`Nature -> Cropland` only, so it can never supply `Artificial -> *` or
`Cropland -> *`. Fennoscandia has 4 blocks, Europe 33, and the
`Nature -> Artificial` drivers are 108 pure ~10 m cells in all of Europe.

## TY1. What the deployed model calls it (2026-10-08)

Pure ~10 m cells (a 4 x kx window of 2.8 m pixels, all one driver index),
capped per block; AlphaEarth 2018/2024 from source.coop; deployed
`s2off_centre_m3s3_bf`, 5 seeds, coarse3 arg-max (ungated). Shares are per
block, then averaged over blocks.

| group (drivers) | cells | blocks | read as the label | read as change | 2018 already the target | 2024 is the target |
|---|---:|---:|---:|---:|---:|---:|
| N->A (settlement, mining, road, commercial, energy) | 2,081 | 63 | 0.212 | 0.295 | 0.140 | 0.355 |
| N->C (cropland) | 1,078 | 77 | 0.178 | 0.249 | 0.167 | 0.339 |
| N->C tree crop (palm, non-timber) | 885 | 38 | 0.008 | 0.071 | 0.301 | 0.282 |
| N->N pasture (LUCAS E grassland = Nature) | 1,065 | 67 | 0.740 | **0.187** | – | 0.743 |
| N->N hard neg (clearcut, plantation, logging, fire, insects, windthrow, flood) | 2,163 | 194 | 0.865 | 0.057 | – | 0.891 |

**The WSF failure is not the dominant one here.** Only 14% of the
`Nature -> Artificial` onset cells read as already Artificial in 2018, against
WSF's 39%. The 2018 endpoint holds up better than feared, even though the loss
falls inside the 2018 annual embedding.

**The failure is at the 2024 end.** 44% of the onset cells are read as
`Nature -> Nature`: roads 68%, mining 26%, settlement 28%. That is either the
model missing real change (its own out-of-sample `Nature -> Artificial` F1 is
0.47) or the label going stale between the 2019-2021 attribution and 2024:
forest tracks regrow, and a "settlement" clearing is not built at 10 m yet.
Nothing here separates the two. An independent 2024 read can: Dynamic World or
ESRI 2024 at the same cells, or a human look.

**The hard negatives have little headroom.** The model already calls 94% of
non-change loss stable (Europe 96.4%, 307 cells / 24 blocks). The residual sits
in timber plantation (11.2%) and windthrow (11.7%, 5 blocks); clearcuts are
4.8%. A stable pool can only fix that ~5%, and change-F1 cannot see it. This
was the arm proposed as "more promising" before the read; the read says
otherwise.

Tree crops are not usable as `Nature -> Cropland`: 30% read as Cropland
already in 2018 (plantation-on-plantation rotation) and 66% as stable Nature.

**Pasture is Nature** (the user's call, 2026-10-08: RECOVER follows the LUCAS
typology, and pasture is LUCAS E grassland), so forest -> pasture is a stable
`Nature -> Nature`. Read that way, it is the stable group the model gets most
wrong: 18.7% read as change, almost all of it `Nature -> Cropland` (17.7% of
cells), three times the other hard negatives. It is the only stable group with
real headroom, and 537 k cells in 67 blocks are available. **The caveat is
measured, not hypothetical**: LUCAS and SwissCrop25 both returned ~2/3 of
RECOVER's *labelled* Cropland as Nature (§AC), so the labelled set does not
consistently apply grassland-as-Nature, and a pool that does would pull that
boundary away from the test labels. A pasture arm has to be read on
`cropland_as_nature`, not only on false change.

## Verdict so far

Not closed. Two candidate arms: pasture as stable `Nature -> Nature` (TY1
above, with the boundary caveat), and
`Nature -> Artificial` from settlement/mining/commercial (~45 k cells, 63
blocks, almost none in Europe), which waits on TY2: an independent 2024 check
of whether the onset cells are actually Artificial in 2024. If most are, the
model is missing them and the pool has something to teach. If most are not,
the labels are stale and the pool closes like WSF onsets.

## TY2. The 2024 end checked against the WSF Tracker (2026-10-08)

`probe_tyukavina.wsf_at`: first-built epoch at each cell's 3x3 WSF window
(`wsf_pool` encoding; old = 1-4, 2018 = 5-6, new = 7-17, i.e. by 2024-07).
Verdict per cell: `built_by_2018` if >= 1/3 of the window is old,
`became_built` if new + 2018 >= 1/2, `partly_built` if anything is built by
2024, else `not_built_2024`.

| driver | became built | built by 2018 | partly | not built by 2024 |
|---|---:|---:|---:|---:|
| Settlement | 123 | 21 | 112 | 282 |
| Commercial construction | 77 | 4 | 67 | 95 |
| Mining | 5 | 0 | 12 | 345 |
| Road | 0 | 0 | 12 | 909 |
| Energy infrastructure | 0 | 0 | 0 | 17 |

WSF maps settlement, so it is a check on settlement and commercial cells only.
For roads and mines "not built" is WSF's remit, not evidence. On settlement +
commercial cells, **26% are confirmed** (200 of 781, 14 of 29 blocks), 48% are
not built by 2024 in WSF, and only 3% were built before 2018.

**The model and WSF agree.** On the cells WSF confirms, the deployed model
reads 54% `Nature -> Artificial`, 20% `Cropland -> Artificial` and 23%
`Artificial -> Artificial`; only 2% stable Nature. On cells WSF says are not
built by 2024, it reads 53% stable Nature. TY1's "44% read as stable Nature" is
therefore mostly **stale driver labels** (a clearing attributed to settlement
in 2019-21 that is not built at 10 m by 2024), not the model missing change.
The driver label alone is not a `Nature -> Artificial` label; WSF-confirmed
cells are.

Hard negatives, pasture and cropland cells are >= 97% `not_built_2024` in WSF,
as they should be.

## TY3. The pool

`probe_tyukavina.build_pool`, points snapped to the S2 10 m cell centre:

* 200 `Nature -> Artificial`: settlement/commercial, WSF `became_built`, 14 blocks.
* 1,065 `Nature -> Nature`: forest -> pasture, 67 blocks.

`data/external/tyukavina2025_drivers/pool/`. Batch 1 (round one, the
Dina-adjudicated 144 points, as in the `__batch1` refit) is added alongside it
for the Oslo map.

## TY4. Oslo refit with batch 1 (2026-10-08)

`infer_s2.py --models s2off_centre_m3s3_bf --seeds 5 --extra-aef/--extra-s2`,
seed block 0..4, gate-off read. Batch 1 = the Dina-adjudicated 144 round-one
points, exactly as in the `__batch1` run.

| extra rows | change px | A->A | N->N | N->A | C->C | output |
|---|---:|---:|---:|---:|---:|---|
| batch 1 only | 17,097 | 1,101,114 | 1,797,734 | 11,114 | 39,340 | `s2_20261008_090009` |
| + pool (200 N->A + 1,065 pasture) | 13,831 | 1,216,564 | 1,679,165 | 7,660 | 45,005 | `s2_20261008_112653` |
| + pasture only | 20,195 | 1,173,927 | 1,718,577 | 13,576 | 42,675 | `s2_20261008_112754` |
| + WSF-confirmed N->A only | 13,113 | 1,163,387 | 1,736,855 | 7,515 | 41,137 | `s2_20261008_112817` |

Change-class IoU (merged2) of the full pool against batch 1 is **0.728**, and
against the deployed map 0.731. That is well below the 0.84 seed-block floor,
so the map moved for real. Batch 1 against deployed is 0.940 on the same seed
block.

The move is **stable Nature -> stable `Artificial -> Artificial`**: 112,832 px
(6.3% of Oslo's stable Nature). Both halves do it (+73 k pasture, +62 k N->A)
and they roughly add. Nature rows pushing pixels *toward* Artificial is not a
label effect, so it reads as a distribution shift: 1,265 mostly tropical
rows (LAM/SEAS/NEAS) against ~6.5 k base rows.

Whether that is a fix or a fault cannot be read from Oslo, which has no
labelled plots. The deployed model's known error *under*-calls built-up
(`art_stable_as_veg` ~0.19), so more A->A is the direction a fix would move.
But it also reads as the vegetation-as-built-up direction W6 paid for, and it
cuts change pixels. Next: the paired plot-level CV (`wsf_dose.py`-style, with
a matched density control) on `art_stable_as_veg`, `veg_as_art`,
`cropland_as_nature` and change-F1, and/or an independent built-up layer (ESRI
or WorldCover 2024) over the 112 k flipped pixels.
