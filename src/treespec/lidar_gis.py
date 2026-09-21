"""Stage A GIS deliverables: crown polygons with change attributes, and delta CHM rasters.

prompt3 §7 asks every stage to ship PNG + GeoTIFF + GPKG. This module produces the two
spatial ones from artefacts that already exist, so nothing is recomputed:

  output/gis/crown_growth_2020_2025.gpkg   crown polygons + delta metrics + QC flags
  output/gis/chm_delta_<district>.tif      0.5 m delta CHM, mosaicked per district

THE RASTER CARRIES A HEALTH WARNING IN ITS OWN METADATA. A per-pixel CHM difference is
much noisier than the per-crown statistics: a crown percentile pools hundreds of returns
while a pixel pools a handful, so the pixel-level noise floor is far above the per-crown
one measured in A3. The raster is a LOOKING tool for adjudicating individual trees, not a
measurement surface, and the GeoTIFF tags say so, because a raster detached from its
report will otherwise be read as if it were one.
"""
import os, glob
import numpy as np

from treespec.lidar_chm import WORK, GRID, TILE, LIDAR_CRS

QC_COLUMNS = ["core_panel", "split_across_tiles", "cls", "edge_dist", "overlaps",
              "n_canopy_2020", "n_canopy_2025", "tier", "agree"]
DELTA_COLUMNS = ["d_p95", "d_p50", "d_p99", "d_hmean", "d_cover", "d_gapfrac",
                 "d_rumple", "d_volume", "d_crown_depth"]


def write_crown_gpkg(delta_csv, out_path):
    """Join the change table onto the crown polygons and write one GeoPackage."""
    import pandas as pd, geopandas as gpd
    from treespec.lidar_chm import load_crowns
    d = pd.read_csv(delta_csv)
    g = load_crowns()[["lab", "geometry"]]
    keep = ["lab", "tile", "sp_list", "genus", "leaf_habit", "district", "area_m2",
            "p95_2020", "p95_2025"]
    cols = [c for c in keep + DELTA_COLUMNS + QC_COLUMNS if c in d.columns]
    out = g.merge(d[cols], on="lab", how="inner")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out.to_file(out_path, driver="GPKG", layer="crown_growth_2020_2025")
    return len(out), out_path


def _tile_origin(key):
    e, n = key.split("_")
    return float(e), float(n)


def write_delta_rasters(chm_dir, delta_csv, out_dir, min_tiles=1):
    """Per-district mosaics of the 0.5 m delta CHM, built from the cached per-tile arrays."""
    import pandas as pd, rasterio
    from rasterio.transform import from_origin
    os.makedirs(out_dir, exist_ok=True)
    d = pd.read_csv(delta_csv, usecols=["tile", "district"]).dropna()
    # a tile can host crowns from more than one district; assign it to the district that
    # holds most of its crowns, so every tile lands in exactly one mosaic
    tile_district = (d.groupby(["tile", "district"]).size().rename("n").reset_index()
                     .sort_values("n").groupby("tile").tail(1).set_index("tile").district)
    written = []
    for dist, tiles in tile_district.groupby(tile_district).groups.items():
        keys = [t for t in tiles
                if os.path.exists(f"{chm_dir}/chm_{t}_2020.npy")
                and os.path.exists(f"{chm_dir}/chm_{t}_2025.npy")]
        if len(keys) < min_tiles:
            continue
        xs = [_tile_origin(k)[0] for k in keys]; ys = [_tile_origin(k)[1] for k in keys]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs) + TILE, max(ys) + TILE
        n = int(TILE / GRID)
        W_ = int((x1 - x0) / GRID); H_ = int((y1 - y0) / GRID)
        mosaic = np.full((H_, W_), np.nan, np.float32)
        for k in keys:
            a = np.load(f"{chm_dir}/chm_{k}_2020.npy")
            b = np.load(f"{chm_dir}/chm_{k}_2025.npy")
            delta = (b - a).astype(np.float32)
            # both epochs report 0 where nothing was returned; a 0-to-0 cell is "no data",
            # not "no change", and leaving it as 0 would spike the histogram at zero
            delta[(a == 0) & (b == 0)] = np.nan
            ex, ny = _tile_origin(k)
            col = int((ex - x0) / GRID)
            row = int((y1 - (ny + TILE)) / GRID)
            mosaic[row:row + n, col:col + n] = delta
        safe = str(dist).replace(" ", "_").replace("/", "_")
        path = f"{out_dir}/chm_delta_{safe}.tif"
        prof = dict(driver="GTiff", height=H_, width=W_, count=1, dtype="float32",
                    crs=LIDAR_CRS, transform=from_origin(x0, y1, GRID, GRID),
                    nodata=np.nan, compress="deflate", tiled=True)
        with rasterio.open(path, "w", **prof) as f:
            f.write(mosaic, 1)
            f.update_tags(
                title=f"Apparent CHM change 2020->2025, {dist}",
                CAUTION=("PER-PIXEL DIFFERENCE — NOT A MEASUREMENT SURFACE. A crown "
                         "percentile pools hundreds of returns; a 0.5 m pixel pools a "
                         "handful, so the pixel noise floor is far above the per-crown "
                         "noise floor reported in the Stage A error budget. Use this "
                         "raster to LOOK at individual trees, not to compute statistics."),
                flight_2020="13 Apr - 6 May (DOY 104-127), mid-autumn",
                flight_2025="17-21 Feb (DOY 48-52), late summer",
                phenology_warning=("Deciduous crowns are partly defoliated in 2020 and "
                                   "fully leafed in 2025, so canopy-density change is "
                                   "confounded with leaf habit. Evergreens are unaffected."),
                density_matching="each epoch thinned per tile to the sparser epoch's density",
                tiles=str(len(keys)))
        written.append((str(dist), len(keys), path))
    return written
