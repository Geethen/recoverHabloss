"""Is S2GAIA usable for this project? (section AA, STATE_PRETRAIN_RESEARCH.md)

S2GAIA (Zenodo 21883467, doi:10.5281/zenodo.21883467) is 34,030 Sentinel-2
patches over Greece, 256x256 at 10 m, 28 spectral-temporal channels (7 bands x 4
seasons) per year for 2017-2024, with dense pixel labels on a 22-class taxonomy.
On the face of it that is a multi-year, pixel-dense, 10 m land-cover dataset with
a change story -- which is this project's exact shape.

This probe answers two questions and both answers are negative. It exists so
that the next person to propose S2GAIA does not re-download 92 GB to find out.

Why a probe and not a download
------------------------------
The record is a *single* 92 GB zip and the disk here has ~22 GB, so there is no
version of this that starts with "unzip". Zenodo honours HTTP Range, though, and
the archive is ZIP64 with 68,085 entries, so the central directory (9.5 MB, two
requests) and any individual member are reachable without the other 92 GB.
Better still, the mask entries are *contiguous* per year -- one ranged read of
~15 MB per year lifts every label in the dataset, 112 MB for all eight years
against 125 GB of imagery that is never touched.

The two findings
----------------
1. **There is no georeferencing, anywhere.** No metadata file, no sidecar, no
   zip comment, and the ``.npy`` headers carry only dtype and shape. The
   authors' own reference implementation says so outright
   (``github.com/eugeniapapathe/S2GAIA``): ``raster_io.py`` -- "there is no
   CRS/transform"; ``manifest.py`` writes ``tile``, ``row_offset``,
   ``col_offset``, ``crs`` and ``transform_hash`` as empty strings; and
   ``splitting.py`` -- "no spatial metadata, so sub-year spatial grouping is
   impossible". The
   deployed model (``infer_s2.fit_models``, ``s2off_centre_m3s3_bf``) is served
   ``deploy="aef_only"`` and its AlphaEarth block is read out of rasters by
   geographic bounds (``rasterio.warp.transform_bounds`` /
   ``windows.from_bounds``). A patch with no coordinates cannot be given an
   AlphaEarth vector, so **the deployed model cannot be run on this dataset at
   all** -- not slowly, not approximately. This is a property of the release,
   not of our tooling.

2. **The annotation is static; the only inter-year change is fire.** 96.4% of
   2018 masks appear *byte-identically* somewhere in 2024 (96.2% even at the
   2017->2024 gap). Aligning the two years properly (below) and differencing
   them: 0.62% of pixels change class, 88 patches of 4,263 are involved, and
   every changed pixel goes ``X -> 22``. Exactly **one** pixel in 279 million
   moves between two classes neither of which is 22. Class 22 is the annual
   burned area -- it is 2.95% of pixels in 2021 and 2.93% in 2023, the Evia and
   Evros fire seasons, and near zero otherwise, so it is per-year and not
   cumulative.

   Class 22 is ``burned_areas`` and class 21 ``photovoltaic_units`` (the repo's
   ``data/metadata/classes.yaml``). Pixels entering any of the five built
   classes between 2018 and 2024: **0** of 279.4 M -- no urbanisation, no new
   road, not one new PV unit. So the multi-year structure is one frozen
   land-cover map plus a burn overlay, and S2GAIA supplies **zero** examples of
   any of the four commissioned transitions
   (``twotower_lab.FOCUS_TRANSITIONS``).

How the alignment is trusted
----------------------------
Patch ids are per-year and the counts differ (4,331 in 2018, 4,387 in 2024), so
``patch_2018_0nnnn`` is not ``patch_2024_0nnnn`` past the first insertion. The
mask hashes give the correspondence instead: unique-hash matches form anchors,
the anchor chain is kept strictly increasing, and the 102 gaps where the offset
is locally constant are interpolated. 4,263 of 4,331 patches align.

The verdict does not rest on that alignment being right -- it is *checked* by it.
A wrong alignment pairs unrelated patches and scatters mass all over the 22x22
transition matrix. What comes back is one column. A misalignment cannot produce
that, so the alignment is right and the labels really are frozen.

Usage
-----
    /home/geethen.singh/.pixi/envs/geo/bin/python src/probe_s2gaia.py --stage all

Masks are cached under ``--cache`` (~108 MB); re-runs are offline.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import os
import struct
import urllib.request
import zipfile
import zlib
from pathlib import Path

import numpy as np

RECORD = "21883467"
URL = f"https://zenodo.org/api/records/{RECORD}/files/S2GAIA_dataset.zip/content"
DEFAULT_CACHE = Path("scratchpad/s2gaia/masks")
YEARS = tuple(range(2017, 2025))


class HTTPFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range, so ``zipfile`` can walk a
    92 GB remote archive without a 92 GB disk."""

    BLOCK = 1 << 20

    def __init__(self, url: str):
        self.url = url
        self._pos = 0
        self._blocks: dict[int, bytes] = {}
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req) as response:
            self.size = int(response.headers["Content-Length"])

    def _fetch(self, start: int, end: int) -> bytes:
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req) as response:
            return response.read()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        self._pos = (offset if whence == 0 else
                     self._pos + offset if whence == 1 else self.size + offset)
        return self._pos

    def tell(self) -> int:
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.size - self._pos
        size = min(size, self.size - self._pos)
        if size <= 0:
            return b""
        # A big sequential read is one request; only small scattered reads
        # (the central directory walk) are worth blocking and caching.
        if size > 8 * self.BLOCK:
            data = self._fetch(self._pos, self._pos + size - 1)
            self._pos += len(data)
            return data
        out = bytearray()
        while size > 0:
            idx = self._pos // self.BLOCK
            if idx not in self._blocks:
                if len(self._blocks) > 64:
                    self._blocks.clear()
                start = idx * self.BLOCK
                self._blocks[idx] = self._fetch(start, min(start + self.BLOCK, self.size) - 1)
            block = self._blocks[idx]
            off = self._pos - idx * self.BLOCK
            take = min(size, len(block) - off)
            out += block[off:off + take]
            self._pos += take
            size -= take
        return bytes(out)


def fetch_masks(cache: Path) -> None:
    """Lift every mask, one contiguous ranged read per year."""
    cache.mkdir(parents=True, exist_ok=True)
    missing = [y for y in YEARS if not (cache / f"masks_{y}.npz").exists()]
    if not missing:
        print(f"masks cached in {cache}")
        return

    handle = HTTPFile(URL)
    archive = zipfile.ZipFile(handle)
    groups: dict[str, list[zipfile.ZipInfo]] = collections.defaultdict(list)
    for info in archive.infolist():
        if "/masks/" in info.filename and info.filename.endswith(".npy"):
            groups[info.filename.split("/")[1]].append(info)

    for year in missing:
        entries = sorted(groups[str(year)], key=lambda i: i.header_offset)
        lo = entries[0].header_offset
        last = entries[-1]
        hi = (last.header_offset + 30 + len(last.filename) + len(last.extra)
              + last.compress_size + 64)
        handle.seek(lo)
        blob = handle.read(hi - lo)

        names, arrays = [], []
        for info in entries:
            p = info.header_offset - lo
            _, _, _, method, _, _, _, _, _, nlen, elen = struct.unpack("<IHHHHHIIIHH", blob[p:p + 30])
            start = p + 30 + nlen + elen
            raw = blob[start:start + info.compress_size]
            data = zlib.decompress(raw, -15) if method == 8 else raw
            names.append(os.path.basename(info.filename)[:-4])
            arrays.append(np.load(io.BytesIO(data)))
        np.savez_compressed(cache / f"masks_{year}.npz",
                            names=np.array(names), masks=np.stack(arrays))
        print(f"{year}: {len(arrays)} masks -> masks_{year}.npz")


def _hashes(masks: np.ndarray) -> list[str]:
    return [hashlib.md5(m.tobytes()).hexdigest() for m in masks]


def align(h_from: list[str], h_to: list[str]) -> np.ndarray:
    """Monotonic patch alignment between two years, from unique mask hashes.

    Anchors are hashes unique on both sides; the chain is forced strictly
    increasing, and a gap is filled only where the offset is identical at both
    ends (so a block insertion is never bridged).
    """
    index: dict[str, list[int]] = {}
    for i, h in enumerate(h_to):
        index.setdefault(h, []).append(i)

    chain: list[tuple[int, int]] = []
    for i, h in enumerate(h_from):
        if h in index and len(index[h]) == 1:
            j = index[h][0]
            while chain and chain[-1][1] >= j:
                chain.pop()
            chain.append((i, j))

    anchors = np.array(chain)
    pairs = []
    for i in range(len(h_from)):
        k = int(np.searchsorted(anchors[:, 0], i))
        if k < len(anchors) and anchors[k, 0] == i:
            pairs.append((i, int(anchors[k, 1])))
            continue
        if 0 < k < len(anchors):
            lo, hi = anchors[k - 1], anchors[k]
            if (hi[0] - lo[0]) == (hi[1] - lo[1]):
                pairs.append((i, int(lo[1] + (i - lo[0]))))
    return np.array(pairs)


def report(cache: Path) -> None:
    data = {y: np.load(cache / f"masks_{y}.npz")["masks"] for y in YEARS}
    hashes = {y: _hashes(m) for y, m in data.items()}

    print("\n=== 1. the annotation is static ===")
    set24 = set(hashes[2024])
    for year in YEARS:
        overlap = len(set(hashes[year]) & set24)
        print(f"  {year} masks appearing byte-identically in 2024: "
              f"{overlap:5d} / {len(set(hashes[year])):5d}  ({overlap / len(set(hashes[year])):.1%})")

    print("\n=== 2. the only change is fire ===")
    pairs = align(hashes[2018], hashes[2024])
    a, b = data[2018][pairs[:, 0]], data[2024][pairs[:, 1]]
    changed = a != b
    print(f"  aligned patches: {len(pairs)} of {len(data[2018])}   pixels: {a.size / 1e6:.1f} M")
    print(f"  pixels changing class: {changed.sum():,} ({changed.mean():.4%})")
    print(f"  patches with any change: {changed.reshape(len(pairs), -1).any(1).sum()}")

    matrix = np.zeros((23, 23), dtype=np.int64)
    np.add.at(matrix, (a.ravel(), b.ravel()), 1)
    np.fill_diagonal(matrix, 0)
    order = np.dstack(np.unravel_index(np.argsort(matrix.ravel())[::-1], matrix.shape))[0]
    print("  transitions, largest first:")
    for r, c in order[:6]:
        if matrix[r, c] == 0:
            break
        print(f"    {r:2d} -> {c:2d}   {matrix[r, c]:10,}")
    non22 = matrix.sum() - matrix[:, 22].sum()
    print(f"  pixels moving between two classes neither of which is 22: {non22}")

    # The commissioned transitions all end in a built class, so this one number
    # is the whole verdict: dense/sparse urban, industrial, roads, photovoltaic.
    built = [1, 2, 3, 4, 21]
    print(f"  pixels entering ANY built class {built}: {matrix[:, built].sum()}")
    print(f"  pixels leaving one: {matrix[built, :].sum()} "
          f"(to burned: {matrix[built, 22].sum()})")

    print("\n=== 3. class 22 is the annual burned area ===")
    for year in YEARS:
        print(f"  {year}: {(data[year] == 22).mean():.4%} of pixels, "
              f"{(data[year] == 22).any((1, 2)).sum():4d} patches")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE,
                        help="where the per-year mask npz files live (~108 MB)")
    parser.add_argument("--stage", choices=["fetch", "report", "all"], default="all")
    args = parser.parse_args()

    if args.stage in ("fetch", "all"):
        fetch_masks(args.cache)
    if args.stage in ("report", "all"):
        report(args.cache)


if __name__ == "__main__":
    main()
