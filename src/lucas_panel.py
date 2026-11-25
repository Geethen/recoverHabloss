"""LUCAS as a panel: observed 2018 -> 2022 land-cover transitions at the same point.

LUCAS revisits the same ``POINT_ID`` every survey, so a point read in 2018 and
again in 2022 is an observed transition, not a single-date state. This builds
that panel from the open tables (no Earth Engine needed):

* 2015, 2018 -- JRC harmonised LUCAS (``LUCAS_harmonised/1_table``,
  d'Andrimont et al. 2020), ``data/external/lucas_panel/lucas_harmo_uf_*.zip``
* 2022 -- Eurostat LUCAS 2022 microdata, one CSV per country,
  ``data/external/lucas_panel/2022/*_LUCAS_2022.csv``

LC1 is mapped onto the project legend exactly as ``build_state_labels`` maps
LUCAS: A -> Artificial, B -> Cropland, C/D/E/H -> Nature, F (bare) and G (water)
dropped, and the ambiguous codes it drops (A22, B55, E30, F40) dropped here too;
LC1 cover must be >= 50% (2022 records it only for cropland, so elsewhere it is unfiltered). Each row carries quality flags so a pool
can be cut by strictness rather than once:

``insitu``    observed in the field both years (not office photo-interpretation)
``persist``   the 2018 class was also the 2015 class (for change rows: the change
              is not a one-survey flicker back from 2015; NaN when 2015 is absent)
``near``      2018 and 2022 recorded positions within 100 m

The epoch is 2018 -> 2022 while the model's is 2018 -> 2024; a point that
changes in 2023-24 is labelled stable here. Written to
``data/external/lucas_panel/lucas_panel_2018_2022.parquet`` (a new file).

    python src/lucas_panel.py
"""
from __future__ import annotations

import glob
import zipfile

import numpy as np
import pandas as pd

from nature_dir_lab import first_level
from project_paths import project_data_dir

DIR = project_data_dir("external", "lucas_panel")
DROP = {"A22", "B55", "E30", "F40"}


#: Legend: "cover" (build_state_labels' LC1-only mapping, grassland = Nature),
#: "lu" (grassland under agricultural use U111/U112/U113 -> Cropland) or "lu2"
#: (lu, plus grassland under residential / transport / community use -> Artificial).
#: Set from ``--legend``; outputs carry the suffix so the cover files stay put.
LEGEND = "cover"
AGRI_LU = ("U111", "U112", "U113")
URBAN_LU = ("U31", "U35", "U36", "U37")


def to_state(lc1: pd.Series, lu1: pd.Series | None = None) -> pd.Series:
    c = lc1.astype(str).str.strip().str.upper()
    st = pd.Series(np.nan, index=c.index, dtype=object)
    if LEGEND in ("crib", "crib2"):
        # The campaign cribsheet: every LUCAS code has a class, none dropped.
        # B55 temporary grassland is Cropland, A22 roads are Artificial, bare
        # land / water / permanent grassland are Nature. Woodland stays distinct
        # so forest -> other nature (logging) can be scored as loss.
        st[c.str[0] == "A"] = "Artificial"
        st[c.str[0] == "B"] = "Cropland"
        st[c.str[0] == "C"] = "Nature - forest"
        st[c.str[0].isin(list("DEFGH"))] = "Nature - other"
        if LEGEND == "crib2" and lu1 is not None:
            # Bare soil (F40) or spontaneous re-vegetation (E30) on land under
            # agricultural or fallow use is a cultivated field caught bare on the
            # survey day -- Cropland by the cribsheet, not "bare land".
            u = lu1.astype(str).str.strip().str.upper()
            st[c.isin(["F40", "E30"]) & u.isin(["U111", "U112"])] = "Cropland"
        return st
    st[c.str[0] == "A"] = "Artificial"
    st[c.str[0] == "B"] = "Cropland"
    st[c.str[0].isin(list("CDEH"))] = "Nature"
    if LEGEND in ("lu", "lu2") and lu1 is not None:
        u = lu1.astype(str).str.strip().str.upper()
        grass = c.str[0] == "E"
        st[grass & u.isin(AGRI_LU)] = "Cropland"
        if LEGEND == "lu2":
            st[grass & u.str[:3].isin(URBAN_LU)] = "Artificial"
    st[c.isin(DROP)] = np.nan
    return st


def level_of(a: str, b: str) -> str:
    """Four-class level; forest -> other nature is loss (cribsheet: logging)."""
    if a == "Nature - forest" and b == "Nature - other":
        return "loss"
    co = lambda s: "Nature" if str(s).startswith("Nature") else s  # noqa: E731
    return first_level(f"{co(a)} -> {co(b)}")


def sfx() -> str:
    return "" if LEGEND == "cover" else f"_{LEGEND}"


def harmonised(year: int) -> pd.DataFrame:
    z = zipfile.ZipFile(DIR / f"lucas_harmo_uf_{year}.zip")
    d = pd.read_csv(z.open(f"lucas_harmo_uf_{year}.csv"), low_memory=False,
                    usecols=["point_id", "obs_type", "lc1", "lu1", "lc1_perc", "obs_dist",
                             "th_lat", "th_long", "gps_lat", "gps_long"])
    d = d[d.lc1_perc.astype(str).str.strip().isin(["> 75 %", "50 - 75 %"])]
    out = pd.DataFrame({
        "point_id": d.point_id.astype("int64"),
        f"lc1_{year}": d.lc1.astype(str),
        f"state_{year}": to_state(d.lc1, d.lu1),
        f"insitu_{year}": d.obs_type.astype(str).str.startswith("In situ"),
        f"lat_{year}": pd.to_numeric(d.gps_lat, errors="coerce").fillna(d.th_lat),
        f"lon_{year}": pd.to_numeric(d.gps_long, errors="coerce").fillna(d.th_long),
        "th_lat": d.th_lat, "th_lon": d.th_long,
    })
    return out.dropna(subset=[f"state_{year}"]).drop_duplicates("point_id")


def lucas_2022() -> pd.DataFrame:
    cols = ["POINT_ID", "SURVEY_OBS_TYPE", "SURVEY_LC1", "SURVEY_LU1", "SURVEY_LC1_PERC",
            "POINT_LAT", "POINT_LONG"]
    d = pd.concat([pd.read_csv(f, usecols=cols, low_memory=False)
                   for f in sorted(glob.glob(str(DIR / "2022" / "*_LUCAS_2022.csv")))],
                  ignore_index=True)
    # 2022 fills LC1_PERC only for cropland (and some bare land); blank elsewhere,
    # so the >= 50% rule applies where the field exists and is not read as 0.
    perc = pd.to_numeric(d.SURVEY_LC1_PERC, errors="coerce")
    d = d[perc.isna() | (perc >= 50)]
    out = pd.DataFrame({
        "point_id": d.POINT_ID.astype("int64"),
        "lc1_2022": d.SURVEY_LC1.astype(str),
        "state_2022": to_state(d.SURVEY_LC1, d.SURVEY_LU1),
        "insitu_2022": d.SURVEY_OBS_TYPE == 1,
        "lat_2022": d.POINT_LAT, "lon_2022": d.POINT_LONG,
    })
    return out.dropna(subset=["state_2022"]).drop_duplicates("point_id")


def build_pool() -> None:
    """Raw AlphaEarth at the panel points -> a pool table nature4_pool can read.

    Tiers (boolean columns): ``tier_all`` every row; ``tier_insitu`` field-observed
    both years and <= 100 m apart; ``tier_strict`` that plus the 2018 class
    confirmed by 2015.
    """
    from twotower_lab import S2_FEATURES
    from wsf_pool import block_id
    p = pd.read_parquet(DIR / f"lucas_panel_2018_2022{sfx()}.parquet")
    raws = [pd.read_parquet(DIR / "aef_raw_lucas_panel.parquet")]
    for extra in ("aef_raw_lucas_cop.parquet",            # Copernicus top-up
                  "aef_raw_lucas_crib.parquet"):          # cribsheet-legend changes
        if (DIR / extra).exists():
            raws.append(pd.read_parquet(DIR / extra))
    raw = pd.concat(raws, ignore_index=True).drop_duplicates("pid")
    raw["point_id"] = raw.pid.str.replace("lucas_", "").astype("int64")
    df = raw.merge(p[["point_id", "lc_2018", "lc_2024", "insitu", "near", "persist"]],
                   on="point_id", how="inner")
    acols = [c for c in raw.columns if c[:1] == "A" and c[1:3].isdigit()]
    df = df.dropna(subset=acols)
    df["PLOTID"] = df.pid
    df["source"] = "lucas_panel"
    df["block_id"] = [block_id(lo, la) for lo, la in zip(df.lon, df.lat)]
    df["tier_all"] = True
    df["tier_insitu"] = df.insitu & df.near
    df["tier_strict"] = df.tier_insitu & (df.persist == 1)
    # Copernicus module in both years: homogeneous plots (2018 COPERNICUS_CLEANED,
    # 2022 POINT_COPERNICUS), the polygon-quality subset.
    cop = DIR / "copernicus_both_ids.csv"
    df["tier_cop"] = (df.point_id.isin(set(pd.read_csv(cop).point_id))
                      if cop.exists() else False)
    df[["PLOTID", "lon", "lat", "lc_2018", "lc_2024", "source", "block_id",
        "tier_all", "tier_insitu", "tier_strict", "tier_cop"] + acols].to_parquet(
        DIR / f"aef_lucas_panel{sfx()}.parquet")
    s2 = pd.read_parquet(project_data_dir("embeddings", S2_FEATURES)).iloc[:0]
    s2.to_parquet(DIR / "s2_empty.parquet")
    print(f"pool {len(df):,} rows, {len(acols)} AEF cols")
    for t in ("tier_all", "tier_insitu", "tier_strict", "tier_cop"):
        print(t, pd.Series([level_of(a, b) for a, b in zip(df[df[t]].lc_2018, df[df[t]].lc_2024)]
                           ).value_counts().to_dict())


def main() -> None:
    import sys
    global LEGEND
    if "--legend" in sys.argv:  # cover | coverc | lu | lu2 | crib
        LEGEND = sys.argv[sys.argv.index("--legend") + 1]
    if "--pool" in sys.argv:
        return build_pool()
    h18, h15, l22 = harmonised(2018), harmonised(2015), lucas_2022()
    p = h18.merge(l22, on="point_id", how="inner")
    p = p.merge(h15[["point_id", "state_2015"]], on="point_id", how="left")
    p["lc_2018"], p["lc_2024"] = p.state_2018, p.state_2022   # project column names
    p["transition"] = p.lc_2018 + " -> " + p.lc_2024
    p["level"] = [level_of(a, b) for a, b in zip(p.lc_2018, p.lc_2024)]
    if LEGEND == "crib2":
        # Temporary (B55) vs permanent (E) grassland cannot be told apart in one
        # visit or from space: drop points that only flip between the two.
        a_, b_ = p.lc1_2018.str.strip().str.upper(), p.lc1_2022.str.strip().str.upper()
        flip = ((a_ == "B55") & b_.str.startswith("E")) | (a_.str.startswith("E") & (b_ == "B55"))
        p = p[~flip].copy()
    p["insitu"] = p.insitu_2018 & p.insitu_2022
    p["persist"] = np.where(p.state_2015.isna(), np.nan,
                            (p.state_2015 == p.state_2018).astype(float))
    dlat = np.radians(p.lat_2022 - p.lat_2018)
    dlon = np.radians(p.lon_2022 - p.lon_2018) * np.cos(np.radians(p.lat_2018))
    p["move_m"] = 6371000 * np.hypot(dlat, dlon)
    p["near"] = p.move_m <= 100
    p["lat"], p["lon"] = p.th_lat, p.th_lon
    out = DIR / f"lucas_panel_2018_2022{sfx()}.parquet"
    p.drop(columns=["th_lat", "th_lon"]).to_parquet(out)
    print(f"2018 {len(h18):,} | 2022 {len(l22):,} | 2015 {len(h15):,} | panel {len(p):,} -> {out}")
    tiers = {"all": p.index == p.index,
             "insitu": p.insitu,
             "insitu+near": p.insitu & p.near,
             "insitu+near+persist": p.insitu & p.near & (p.persist == 1)}
    rows = []
    for t, m in tiers.items():
        vc = p[m].level.value_counts()
        tr = p[m & (p.level.isin(["loss", "gain"]))].transition.value_counts()
        rows.append({"tier": t, **vc.to_dict(), **{k: v for k, v in tr.items()}})
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).fillna(0).astype({c: int for c in pd.DataFrame(rows).columns if c != "tier"}).to_string(index=False))


if __name__ == "__main__":
    main()
