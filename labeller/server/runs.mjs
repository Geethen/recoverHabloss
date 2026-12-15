// Which inference runs the labeller lists, and how it labels them. Plain JS with no node imports: shared by
// server/maps.mjs (the dev/preview server's glob) and src/patchmap/local.ts (the folder picker on the
// published site, which reads the same files from a folder the user selects on the project drive).

/** The served run: XPc2rNo_rv02 (2026-12-10), the latest candidate: XPc2rNf + Indonesian oil-palm state rows
 *  + river sand banks as stable Nature @0.02. Passes 15 seeds. */
export const RUN_RE = /^nature4_20261210_154801_20261118b_XPc2rNo_rv02_s(0)$/;
/** Runs shown beside it for visual comparison: run name -> the picker's block label (must differ from "s0").
 *  Per the user (2026-12-11) only the first and the latest versions are kept; the versions in between were
 *  deleted to free the project drive (data/inference/_deleted_runs_20261211.txt). */
export const EXTRA_RUNS = {
  nature4_20261120_000419_20261118b_H_p13a05_s0: "H_p13a05 (first full patch set)·s0",
  // XPc2rNo_c2 (2026-12-11): XPc2rNf + oil palm + MapBiomas pasture state rows + mountain tops @0.05 + river wb2 @0.005
  // + the user's round-8 grazing polygons. Passes 15 seeds; awaiting the user's map read (cropland loss on p0062/p0063).
  nature4_20261211_014612_20261118b_XPc2rNo_c2_s0: "XPc2rNo_c2 + grazing polygons, pasture, mountain, river — newest·s0",
  // Round two of the random patches (300, p0100-p0457, seed 0, 2026-12-15) with the same XPc2rNo_c2 ensemble as the
  // Norway / South Africa maps: inferenceengine --patches (UTM-seam patches by infer_nature4.py), not sharpened.
  // Split 100 / 100 / 100, one set per labeller, balanced on change share, built-up, cropland and latitude
  // (data/patches/patches_r2_labeller_sets.csv; each folder's _labeller_build.json lists its patches).
  nature4_20261215_patches_r2_XPc2rNo_c2_s0_set1: "Round two, set 1 (XPc2rNo_c2)·s0",
  nature4_20261215_patches_r2_XPc2rNo_c2_s0_set2: "Round two, set 2 (XPc2rNo_c2)·s0",
  nature4_20261215_patches_r2_XPc2rNo_c2_s0_set3: "Round two, set 3 (XPc2rNo_c2)·s0",
  // c2 without the round-8 grazing polygons, for comparison (passes 15 seeds).
  nature4_20261211_021014_20261118b_XPc2rNo_c1_s0: "XPc2rNo_c1 = c2 without the grazing polygons·s0",
};
/** The nine-class map. Only the plain arg-max: the stable-only sharpened version (`*_nature4_nine_sharp.tif`,
 *  `infer_nature4.py --sharpen`) is never listed, even when a run folder holds one (the user, 2026-12-15: the app
 *  must not use sharpened maps). */
export const NINE_RE = /^(.+)_nature4_nine\.tif$/;

/** The picker's block label for a run, or null for a run this list does not know. */
export function blockFor(run) {
  const m = RUN_RE.exec(run);
  if (m) return `s${m[1]}`;
  return Object.hasOwn(EXTRA_RUNS, run) ? EXTRA_RUNS[run] : null;
}
