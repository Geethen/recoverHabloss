"""A country's land plus a sea buffer, as one multipolygon: ``--region`` for
``inferenceengine.country``.

    python src/build_country_land.py --iso ZAF --crs EPSG:32735 --buffer 2000 \
        --out data/external/south_africa_boundary/za_land2km.gpkg

Region = (OSM land polygons, simplified 25 m, buffered BUFFER) ∩ (Natural Earth
10m admin-0 outline of ISO, buffered BUFFER). The Natural Earth buffer covers
its coarse coastline, so the map also spills up to BUFFER over land borders.
2 km, not 500 m: the 500 m file cut real South African coast (2026-12-15).
Parts whose centre lies below ``--min-lat`` are dropped (ZAF: Prince Edward Islands).
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

import geopandas as gpd
import shapely

LAND = Path("data/external/osm_land/land-polygons-split-4326_20261211.zip")
NE = Path("data/external/south_africa_boundary/src/ne_10m_admin_0_countries.zip")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--iso", required=True, help="Natural Earth ADM0_A3, e.g. ZAF")
    p.add_argument("--crs", required=True)
    p.add_argument("--buffer", type=float, default=2000.0)
    p.add_argument("--min-lat", type=float, default=-90.0)
    p.add_argument("--land", type=Path, default=LAND)
    p.add_argument("--ne", type=Path, default=NE)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)

    ne = gpd.read_file(a.ne)
    ne = ne[ne["ADM0_A3"] == a.iso]
    if ne.empty:
        raise SystemExit(f"{a.iso} not in {a.ne}")
    parts = [g for g in shapely.get_parts(ne.geometry.union_all()) if g.centroid.y >= a.min_lat]
    outline = shapely.multipolygons(parts)
    w, s, e, n = outline.bounds
    pad = 0.1
    src = str(a.land)
    if src.endswith(".zip"):                 # the shapefile sits in a folder inside the zip
        shp = next(m for m in zipfile.ZipFile(a.land).namelist() if m.endswith(".shp"))
        src = f"/vsizip/{a.land.resolve()}/{shp}"
    land = gpd.read_file(src, bbox=(w - pad, s - pad, e + pad, n + pad))
    land = land.clip((w - pad, s - pad, e + pad, n + pad)).to_crs(a.crs)
    outline = gpd.GeoSeries([outline], crs=4326).to_crs(a.crs).iloc[0]

    land = shapely.union_all(shapely.buffer(
        shapely.make_valid(land.geometry.simplify(25).values), a.buffer + 25, quad_segs=4))
    region = shapely.make_valid(land.simplify(20)).intersection(outline.buffer(a.buffer, quad_segs=4))
    region = shapely.multipolygons([g for g in shapely.get_parts(region) if g.geom_type == "Polygon" and g.area > 0])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    # a GeoPackage is SQLite: it cannot start a transaction on the CIFS share, so
    # write it on local disk and copy it over (to a new name, never in place)
    with tempfile.TemporaryDirectory(dir=Path.home() / ".cache") as tmp:
        local = Path(tmp) / a.out.name
        gpd.GeoDataFrame(geometry=[region], crs=a.crs).to_file(local)
        shutil.copyfile(local, a.out)
    print(f"{a.out}: {region.area / 1e6:,.0f} km2 ({region.area / 1e11:.2f} Gpx at 10 m)")


if __name__ == "__main__":
    main()
