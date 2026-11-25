"""Can SwissCrop25's class transitions help this model? (section AB, STATE_PRETRAIN_RESEARCH.md)

SwissCrop25 (huggingface.co/datasets/EOA-team/SwissCrop25, arXiv 2608.09497) is
a national Swiss benchmark: Sentinel-2 time series, daily GDD, and parcel-level
labels for seven seasons 2019-2025, 12.6 M labelled parcel-years over 163,185
cubes of 128x128 at 10 m, on a 73-crop + 5-non-crop taxonomy with an 8-class
top level (``Crop_Label_lv3``).  Two of those eight are ``Built-up`` and
``Arable Land``, so on the face of it the dataset can express the commissioned
transitions -- which is why it is worth probing rather than dismissing.

Unlike S2GAIA (section AA) it clears the first bar comfortably: the labels are
**fully georeferenced** on this project's own grid.  Every tile carries ``lat``
and ``lon`` coordinate arrays, ``lnf_code/.zattrs`` names ``grid: EPSG:32632``,
and the coordinates are exact multiples of 10 m -- the same CRS, resolution and
origin convention as the deployed raster and as ``src/label_cell.py``.  An
AlphaEarth vector *can* be built for any pixel here.  So the verdict turns on
what the transitions are, not on whether they can be located.

Why a probe and not a download
------------------------------
The repository is 4.76 TB, and the label tars alone are ~25 GB (1.5 GB for 2019
rising to 4.0 GB for 2025).  None of that needs downloading.  Each year ships a
**kerchunk** index (``labels/{year}.tar.json``, 27-69 MB) mapping every zarr key
to a (tar, offset, length) triple, and HuggingFace honours HTTP Range -- so one
tile-year is two or three ranged reads of a few hundred KB.  The whole verdict
below rests on ~1 GB of ranged reads against 4.76 TB left untouched.

The label cube is (band, 128, 128) float32 where ``band`` lists the LNF codes
present in that tile-year and the value is that code's **fractional cover** of
the 10 m pixel.  A hard label is the arg-max over bands with code 0 (the
declared "missing data fill value") dropped; requiring the winning fraction to
be >= 0.5 makes the unit *majority cover of one Sentinel-2 pixel*, which is this
project's own labelling unit (AL11/AL12).

The findings
------------
1. **The transitions are real and derivable, but they are crop rotation.**  The
   grid is fixed and pixel-aligned across years, so differencing two years needs
   no matching step at all.  Over 2019->2024, 1.9% of lv3-labelled pixels change
   class -- and two thirds of that is ``Grassland <-> Arable Land``, i.e. ley
   rotation inside the agricultural register.  Real signal; in this project's
   legend it is ``Cropland -> Cropland``, a stable class that ``change_f1``
   cannot see and that nobody commissioned.

2. **The non-crop classes are a base map, not an observation.**  Every non-crop
   code is ``swissTLM3D`` (codes 19xx) -- the Swiss national topographic
   landscape model, backfilled around the declared agricultural parcels.
   ``Built-up`` is roads (1921), railway (1922), buildings (1923), sports fields
   (1924), traffic and usage areas (1926/1927/1930).  On 1.34 M pixels labelled
   in *every* one of 2019/2023/2024/2025 the Artificial share is **flat** --
   3.3221% -> 3.3222% -> 3.3291% -> 3.3263%, a net +56 pixels in six years -- and
   it moves symmetrically: 396 pixels enter Artificial over 2019->2025 and 340
   leave it, and 2024->2025 is net *negative* (71 in, 108 out).  Land does not
   un-build at 86% of the rate it builds.  So ~85% of every "into Artificial"
   event here is a map edit, and a pool of ``-> Artificial`` examples drawn from
   this dataset would be mostly mislabelled.

   Note the trap: the *naive* version of this test (``--stage gap``, one
   co-labelled mask per year pair) appears to show change accumulating with the
   gap, 8.45x for a >=5x longer gap.  It is confounded -- each pair scores a
   different denominator on a different subset, and it reports 2019->2025 at
   nearly twice 2019->2024 plus 2024->2025, which no monotone process can do.
   Both stages are kept: ``gap`` is the one that misleads, ``consistency`` is the
   one that answers, and the difference between them is the method.

3. **Cropland <-> Artificial is empty, and the register churn that might hold it
   carries no class.**  ``Arable Land`` and ``Built-up`` barely exchange pixels
   in either direction (31 px of 1.34 M for ``Artificial -> Cropland``).  Land
   that is actually developed does not become Built-up here -- it *leaves the
   agricultural register* and becomes fill value 0.  That churn is 352x every
   Artificial transition combined, and an unlabelled pixel is not a transition
   label.

4. **The Grassland row is the LUCAS failure mode, quantified.**  20 declaration
   codes (intensive/extensive meadow, pasture, alpine pasture, ley) have no clean
   home in a three-class legend.  Mapping Grassland to Cropland gives 502,618
   Cropland pixels; mapping it to Nature gives 219,775.  **56% of the Cropland
   mass is decided by that one arbitrary choice** -- which is exactly why LUCAS
   was negative as a pretrain pool (section V: 66% of RECOVER's Cropland came
   back as Nature).  Every headline number below is therefore reported both ways.

Verdict: **negative for the transition task**, on a dataset that -- unlike
S2GAIA -- is georeferenced on this project's own grid and could have been
extracted cheaply.  It is a crop-rotation benchmark whose land-cover frame is a
frozen base map.

Usage
-----
    /home/geethen.singh/.pixi/envs/geo/bin/python src/probe_swisscrop25.py --stage all

Tile hard labels are cached under ``--cache`` (~32 KB per tile-year); re-runs
are offline.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re

import numpy as np

BASE = "https://huggingface.co/datasets/EOA-team/SwissCrop25/resolve/main"
YEARS = (2019, 2020, 2021, 2022, 2023, 2024, 2025)

# lv3 -> the RECOVER coarse3 legend.  Grassland is the one genuinely arguable
# row (managed meadow/pasture reads as agriculture; alpine pasture reads as
# nature), so it is a parameter and every headline number is reported both ways.
LV3_TO_COARSE3 = {
    "Built-up": "Artificial",
    "Arable Land": "Cropland",
    "Permanent": "Cropland",
    "Forest": "Nature",
    "Water": "Nature",
    "Wetland": "Nature",
    "Unproductive Area": "Nature",
}
FOCUS = ("Nature -> Artificial", "Cropland -> Artificial",
         "Artificial -> Nature", "Artificial -> Cropland")


def _session():
    import requests
    s = requests.Session()
    a = requests.adapters.HTTPAdapter(pool_maxsize=32, max_retries=3)
    s.mount("https://", a)
    return s


class Labels:
    """Ranged reader over one year's label tar, driven by its kerchunk index."""

    def __init__(self, year, cache, session):
        self.year, self.cache, self.s = year, cache, session
        p = os.path.join(cache, f"{year}.tar.json")
        if not os.path.exists(p):
            r = self.s.get(f"{BASE}/labels/{year}.tar.json", timeout=600)
            r.raise_for_status()
            open(p, "wb").write(r.content)
        self.refs = json.load(open(p))["refs"]
        self.tiles = {}
        for k in self.refs:
            if k.endswith("/.zgroup"):
                n = k.split("/")[0]
                m = re.match(r"S2_(\d+)_(\d+)_", n)
                if m:
                    self.tiles[(int(m.group(1)), int(m.group(2)))] = n
        # A tile's zarr entries are contiguous in the tar, so one ranged read of
        # [min offset, max offset+len) lifts the whole tile.  That is ~22x fewer
        # HTTP requests than fetching each chunk, which is the difference between
        # finishing and being 429'd off the host.
        self._keys = collections.defaultdict(list)
        for k, v in self.refs.items():
            if not isinstance(v, str):
                self._keys[k.split("/")[0]].append(k)

    def _span(self, name):
        """One ranged read covering every chunk of one tile; returns (base, buf)."""
        ks = self._keys[name]
        lo = min(self.refs[k][1] for k in ks)
        hi = max(self.refs[k][1] + self.refs[k][2] for k in ks)
        return lo, self._range(lo, hi - lo)

    def _range(self, off, ln):
        import time
        for attempt in range(10):
            r = self.s.get(f"{BASE}/labels/{self.year}.tar",
                           headers={"Range": f"bytes={off}-{off + ln - 1}"}, timeout=600)
            if r.status_code == 429:
                time.sleep(min(2 ** attempt, 60) * (0.5 + random.random()))
                continue
            r.raise_for_status()
            return r.content
        r.raise_for_status()

    def _bytes(self, key, span=None):
        v = self.refs[key]
        if isinstance(v, str):
            if v.startswith("base64:"):
                import base64
                return base64.b64decode(v[7:])
            return v.encode()
        _, off, ln = v
        if span is not None:
            base, buf = span
            return buf[off - base:off - base + ln]
        return self._range(off, ln)

    def hard(self, key, thr=0.5):
        """Majority-cover hard label for one tile, as an int32 (128,128) of LNF codes."""
        cp = os.path.join(self.cache, "tiles", f"{self.year}_{key[0]}_{key[1]}.npy")
        if os.path.exists(cp):
            return np.load(cp)
        import numcodecs
        codec = numcodecs.Blosc()
        name = self.tiles[key]
        span = self._span(name)
        band = np.frombuffer(codec.decode(self._bytes(f"{name}/band/0", span)), dtype="<i8")
        za = json.loads(self._bytes(f"{name}/lnf_code/.zarray", span))
        shp, ch, dt = za["shape"], za["chunks"], np.dtype(za["dtype"])
        arr = np.zeros(shp, dtype=dt)
        nc = [-(-shp[i] // ch[i]) for i in range(3)]
        for ci in range(nc[0]):
            for cj in range(nc[1]):
                for ck in range(nc[2]):
                    k = f"{name}/lnf_code/{ci}.{cj}.{ck}"
                    if k not in self.refs:
                        continue
                    c = np.frombuffer(codec.decode(self._bytes(k, span)), dtype=dt).reshape(ch)
                    sl = tuple(slice(a * b, min(a * b + b, s))
                               for a, b, s in zip((ci, cj, ck), ch, shp))
                    arr[sl] = c[tuple(slice(0, s.stop - s.start) for s in sl)]
        zero = np.where(band == 0)[0]
        if len(zero):
            arr[zero[0]] = 0.0
        idx = arr.argmax(0)
        out = np.where(arr.max(0) >= thr, band[idx], 0).astype(np.int32)
        os.makedirs(os.path.dirname(cp), exist_ok=True)
        np.save(cp, out)
        return out


def load_taxonomy(cache, session):
    import pandas as pd
    p = os.path.join(cache, "crop_classes.csv")
    if not os.path.exists(p):
        r = session.get(f"{BASE}/metadata/crop_classes.csv", timeout=300)
        r.raise_for_status()
        open(p, "wb").write(r.content)
    d = pd.read_csv(p)
    return d, dict(zip(d.LNF_code, d.Crop_Label_lv3))


def to_coarse3(codes, lv3, grassland):
    """Vectorised LNF code -> coarse3, with 0 (unlabelled) preserved as ''."""
    lut = {}
    for c, l in lv3.items():
        lut[int(c)] = LV3_TO_COARSE3.get(l, "Nature" if l != "Grassland" else grassland)
    lut = {c: (grassland if lv3[c] == "Grassland" else LV3_TO_COARSE3.get(lv3[c], "?"))
           for c in map(int, lv3)}
    out = np.empty(codes.shape, dtype=object)
    out[:] = ""
    for c in np.unique(codes):
        if c == 0:
            continue
        out[codes == c] = lut.get(int(c), "?")
    return out


def stage_layout(args, s):
    print("=" * 78)
    print("LAYOUT / GEOREFERENCING")
    print("=" * 78)
    d, lv3 = load_taxonomy(args.cache, s)
    print(f"taxonomy: {len(d)} LNF codes, "
          f"{d.Crop_Label_lv1.nunique()} lv1 / {d.Crop_Label_lv2.nunique()} lv2 / "
          f"{d.Crop_Label_lv3.nunique()} lv3")
    print("\nlv3 classes and their swissTLM3D share (codes >= 1900 are the base map):")
    for l3, g in d.groupby("Crop_Label_lv3"):
        tlm = int((g.LNF_code >= 1900).sum())
        print(f"  {l3:<20s} {len(g):3d} codes, {tlm:3d} from swissTLM3D "
              f"-> coarse3 {LV3_TO_COARSE3.get(l3, 'Grassland: parameter')}")
    lab = Labels(2019, args.cache, s)
    k = sorted(lab.tiles)[0]
    print(f"\n2019 tiles: {len(lab.tiles)}; example {lab.tiles[k]}")
    import numcodecs
    c = numcodecs.Blosc()
    name = lab.tiles[k]
    at = json.loads(lab._bytes(f"{name}/lnf_code/.zattrs"))
    lat = np.frombuffer(c.decode(lab._bytes(f"{name}/lat/0")), dtype="<f8")
    lon = np.frombuffer(c.decode(lab._bytes(f"{name}/lon/0")), dtype="<f8")
    print(f"  grid attr        : {at.get('grid')}")
    print(f"  fill value       : {at.get('missing data fill value')}")
    print(f"  lat (northing)   : {lat[0]:.0f} .. {lat[-1]:.0f} step {lat[1]-lat[0]:.0f}")
    print(f"  lon (easting)    : {lon[0]:.0f} .. {lon[-1]:.0f} step {lon[1]-lon[0]:.0f}")
    print(f"  origin multiple of 10 m: {float(lat[0]) % 10 == 0 and float(lon[0]) % 10 == 0}")
    print("  => georeferenced on the deployed raster's own grid (EPSG:32632, 10 m).")


def pair_matrix(args, s, y0, y1, keys, lv3, grassland):
    a = Labels(y0, args.cache, s)
    b = Labels(y1, args.cache, s)
    cnt = collections.Counter()
    churn = collections.Counter()
    per_tile_built = []
    from concurrent.futures import ThreadPoolExecutor

    def one(k):
        return a.hard(k), b.hard(k)

    with ThreadPoolExecutor(args.workers) as ex:
        for h0, h1 in ex.map(one, keys):
            c0 = to_coarse3(h0, lv3, grassland)
            c1 = to_coarse3(h1, lv3, grassland)
            m = (h0 != 0) & (h1 != 0)
            churn["both"] += int(m.sum())
            churn["left"] += int(((h0 != 0) & (h1 == 0)).sum())
            churn["entered"] += int(((h0 == 0) & (h1 != 0)).sum())
            churn["neither"] += int(((h0 == 0) & (h1 == 0)).sum())
            u, v = c0[m], c1[m]
            nb = 0
            for x, y in zip(u, v):
                cnt[(x, y)] += 1
                if x != y and (x == "Artificial" or y == "Artificial"):
                    nb += 1
            per_tile_built.append(nb)
    return cnt, churn, np.array(per_tile_built)


def show_matrix(cnt, title):
    labs = ["Artificial", "Cropland", "Nature"]
    tot = sum(cnt.values())
    print(f"\n{title}  (co-labelled px {tot:,})")
    print("  %-12s" % "2019\\2024", "".join("%12s" % l for l in labs))
    for x in labs:
        print("  %-12s" % x, "".join("%12d" % cnt.get((x, y), 0) for y in labs))
    chg = sum(v for (x, y), v in cnt.items() if x != y)
    print(f"  changed {chg:,} ({100*chg/max(tot,1):.3f}%)")
    print("  commissioned transitions:")
    for f in FOCUS:
        x, y = f.split(" -> ")
        n = cnt.get((x, y), 0)
        print(f"    {f:<26s} {n:8d}   {1e6*n/max(tot,1):8.2f} per million co-labelled px")
    return tot


def stage_transitions(args, s):
    print("\n" + "=" * 78)
    print("TRANSITIONS 2019 -> 2024")
    print("=" * 78)
    _, lv3 = load_taxonomy(args.cache, s)
    a, b = Labels(2019, args.cache, s), Labels(2024, args.cache, s)
    common = sorted(set(a.tiles) & set(b.tiles))
    print(f"tiles: 2019 {len(a.tiles):,}  2024 {len(b.tiles):,}  common {len(common):,} "
          "(identical fixed grid -- no matching step needed)")
    random.seed(args.seed)
    keys = random.sample(common, min(args.tiles, len(common)))
    for gl in ("Cropland", "Nature"):
        cnt, churn, built = pair_matrix(args, s, 2019, 2024, keys, lv3, gl)
        tot = show_matrix(cnt, f"coarse3, Grassland -> {gl}")
        if gl == "Cropland":
            n = churn["both"] + churn["left"] + churn["entered"] + churn["neither"]
            print(f"\n  register churn over the same {len(keys)} tiles ({n:,} px):")
            print(f"    labelled both years   {churn['both']:9,} ({100*churn['both']/n:5.2f}%)")
            print(f"    LEFT the register     {churn['left']:9,} ({100*churn['left']/n:5.2f}%)")
            print(f"    ENTERED the register  {churn['entered']:9,} ({100*churn['entered']/n:5.2f}%)")
            print(f"    unlabelled both       {churn['neither']:9,} ({100*churn['neither']/n:5.2f}%)")
            allbuilt = sum(v for (x, y), v in cnt.items()
                           if x != y and "Artificial" in (x, y))
            print(f"    -> churn is {(churn['left']+churn['entered'])/max(allbuilt,1):.0f}x "
                  "every Artificial transition combined, and carries no class")
            nz = int((built > 0).sum())
            print(f"\n  spatial concentration: {nz} of {len(keys)} tiles hold any "
                  f"Artificial transition; top tile holds {built.max()} of {built.sum()}")


def stage_gap(args, s):
    """Does built-up entry accumulate with the year gap?  Real land take does."""
    print("\n" + "=" * 78)
    print("GAP TEST -- is Built-up change conversion, or base-map revision?")
    print("=" * 78)
    _, lv3 = load_taxonomy(args.cache, s)
    labs = {y: Labels(y, args.cache, s) for y in (2019, 2023, 2024, 2025)}
    common = sorted(set.intersection(*[set(l.tiles) for l in labs.values()]))
    random.seed(args.seed)
    keys = random.sample(common, min(args.tiles, len(common)))
    print(f"{len(keys)} tiles common to 2019/2023/2024/2025\n")
    print("  %-14s %5s %14s %14s %14s" % ("pair", "gap", "->Artificial", "Artificial->",
                                          "per Myr px"))
    rows = []
    for y0, y1 in ((2024, 2025), (2023, 2024), (2019, 2024), (2019, 2025)):
        cnt, churn, _ = pair_matrix(args, s, y0, y1, keys, lv3, "Cropland")
        tot = sum(cnt.values())
        into = sum(v for (x, y), v in cnt.items() if y == "Artificial" and x != y)
        outof = sum(v for (x, y), v in cnt.items() if x == "Artificial" and y != x)
        rate = 1e6 * into / max(tot, 1)
        rows.append((y1 - y0, rate))
        print("  %-14s %5d %14d %14d %14.1f"
              % (f"{y0}->{y1}", y1 - y0, into, outof, rate))
    r1 = np.mean([r for g, r in rows if g == 1])
    r5 = np.mean([r for g, r in rows if g >= 5])
    print(f"\n  1-year rate {r1:.1f} vs >=5-year rate {r5:.1f} per million px "
          f"-- ratio {r5/max(r1,1e-9):.2f}x for a >=5x longer gap.")
    print("\n  *** THIS STAGE IS THE CONFOUNDED ONE. It is kept as the cautionary")
    print("  test, not as evidence. It reads like real land take accumulating with")
    print("  the gap, but every pair scores a DIFFERENT denominator on a DIFFERENT")
    print("  pixel subset. The arithmetic gives it away: 2019->2025 comes out near")
    print("  twice 2019->2024 plus 2024->2025, which no monotone process can do.")
    print("  Run --stage consistency, which fixes the pixel set: there the")
    print("  accumulation vanishes, additivity closes, and Built-up is flat. ***")


def stage_consistency(args, s):
    """The gap test, done on ONE fixed pixel set -- and the reversion test.

    The naive version of this (one co-labelled mask per year pair) is confounded:
    every pair scores a different denominator on a different subset, and it
    reported 2019->2025 at nearly twice 2019->2024 plus 2024->2025, which no
    monotone physical process can do.  Restricting to pixels labelled in *all*
    four years makes the pairs additive-comparable and exposes what is really
    happening.
    """
    print("\n" + "=" * 78)
    print("CONSISTENCY -- one fixed pixel set, all four years")
    print("=" * 78)
    _, lv3 = load_taxonomy(args.cache, s)
    yrs = (2019, 2023, 2024, 2025)
    labs = {y: Labels(y, args.cache, s) for y in yrs}
    common = sorted(set.intersection(*[set(l.tiles) for l in labs.values()]))
    random.seed(args.seed)
    keys = random.sample(common, min(args.tiles, len(common)))
    from concurrent.futures import ThreadPoolExecutor

    def one(k):
        return {y: labs[y].hard(k) for y in yrs}

    stacks = []
    with ThreadPoolExecutor(args.workers) as ex:
        for d in ex.map(one, keys):
            m = np.ones((128, 128), bool)
            for y in yrs:
                m &= d[y] != 0
            if not m.any():
                continue
            stacks.append(np.stack([to_coarse3(d[y], lv3, "Cropland")[m] for y in yrs]))
    A = np.concatenate(stacks, axis=1)          # (4, N) coarse3 strings
    n = A.shape[1]
    print(f"{len(keys)} tiles; {n:,} pixels labelled in ALL of {yrs}\n")

    print("  per-year Artificial share (real built-up grows monotonically):")
    for i, y in enumerate(yrs):
        f = (A[i] == "Artificial").mean()
        print(f"    {y}   {100*f:7.4f}%   ({int((A[i]=='Artificial').sum()):6d} px)")

    print("\n  pair rates on the SAME pixels (per million):")
    tot = 0
    for i in range(len(yrs)):
        for j in range(i + 1, len(yrs)):
            into = int(((A[i] != "Artificial") & (A[j] == "Artificial")).sum())
            out = int(((A[i] == "Artificial") & (A[j] != "Artificial")).sum())
            print(f"    {yrs[i]}->{yrs[j]}  gap {yrs[j]-yrs[i]}   into {into:5d} "
                  f"({1e6*into/n:7.1f})   out {out:5d} ({1e6*out/n:7.1f})")
    a = int(((A[0] != "Artificial") & (A[2] == "Artificial")).sum())
    b = int(((A[2] != "Artificial") & (A[3] == "Artificial")).sum())
    c = int(((A[0] != "Artificial") & (A[3] == "Artificial")).sum())
    print(f"\n  additivity: 2019->2024 ({a}) + 2024->2025 ({b}) = {a+b} "
          f"vs 2019->2025 direct ({c})")

    print("\n  reversion -- urbanisation is irreversible over 6 years:")
    ever = (A == "Artificial").any(0)
    always = (A == "Artificial").all(0)
    flick = ever & ~always
    print(f"    ever Artificial      {int(ever.sum()):6d}")
    print(f"    Artificial all years {int(always.sum()):6d}")
    print(f"    changed state        {int(flick.sum()):6d} "
          f"({100*flick.sum()/max(ever.sum(),1):.1f}% of ever-Artificial)")
    left = A[0] == "Artificial"
    right = A[-1] == "Artificial"
    print(f"    Artificial 2019 but not 2025  {int((left & ~right).sum()):6d}  <- un-built")
    print(f"    Artificial 2025 but not 2019  {int((~left & right).sum()):6d}  <- built")
    nst = np.array([len(set(A[:, i])) for i in np.where(flick)[0]]) if flick.any() else np.array([])
    if nst.size:
        print(f"    distinct states among the flickering: mean {nst.mean():.2f}, "
              f">=3 states {int((nst >= 3).sum())}")
    print("\n  A class that un-builds at a comparable rate to building, on pixels")
    print("  labelled every year, is a map being re-cut -- not land being converted.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all",
                    choices=["layout", "transitions", "gap", "consistency", "all"])
    ap.add_argument("--tiles", type=int, default=120)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/swisscrop25_probe"))
    args = ap.parse_args()
    os.makedirs(args.cache, exist_ok=True)
    s = _session()
    if args.stage in ("layout", "all"):
        stage_layout(args, s)
    if args.stage in ("transitions", "all"):
        stage_transitions(args, s)
    if args.stage in ("gap", "all"):
        stage_gap(args, s)
    if args.stage in ("consistency", "all"):
        stage_consistency(args, s)


if __name__ == "__main__":
    main()
