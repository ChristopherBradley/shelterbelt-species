"""Suburb (ACT Division) canopy cover from the per-tile height rasters.

For every year (2020, 2025) x resolution (0.5 m, 1 m) x band (veg, nonground) x threshold, count per Division
the cells whose centre falls in the Division and the cells at or above the height threshold.
Canopy % = canopy cell area / Division polygon area (the report's "% of total land area").

Usage: python suburb_stats.py divisions.gpkg chmdir out.csv
"""
import glob, os, sys
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize

div_path, chm, out = sys.argv[1:4]
div = gpd.read_file(div_path).to_crs(7855).reset_index(drop=True)
div["id"] = np.arange(1, len(div) + 1)
nd = len(div) + 1
THRESH = [200, 300, 500]  # cm
rows = []
for year in (2020, 2025):
    for rdir, r in (("r050", 0.5), ("r100", 1.0)):
        files = sorted(glob.glob(f"{chm}/{year}/{rdir}/*.tif"))
        tot = np.zeros(nd); empty = np.zeros(nd)
        can = {(b, t): np.zeros(nd) for b in (1, 2) for t in THRESH}
        for f in files:
            with rasterio.open(f) as src:
                arr = src.read(); tr = src.transform; shp = (src.height, src.width)
            sub = div.cx[tr.c:tr.c + 1000, tr.f - 1000:tr.f]
            if sub.empty: continue
            lab = rasterize(zip(sub.geometry, sub.id), out_shape=shp, transform=tr, fill=0, dtype="int32").ravel()
            tot += np.bincount(lab, minlength=nd)
            nodata = arr[0].ravel() == 65535
            empty += np.bincount(lab, weights=nodata, minlength=nd)
            for b in (1, 2):
                v = arr[b - 1].ravel()
                for t in THRESH:
                    can[(b, t)] += np.bincount(lab, weights=(v >= t) & ~nodata, minlength=nd)
        print(year, rdir, len(files), "tiles", flush=True)
        for _, d in div.iterrows():
            i = d.id
            rec = dict(year=year, res=r, suburb=d.DIVISION_NAME, poly_km2=d.geometry.area / 1e6,
                       cells_km2=tot[i] * r * r / 1e6, empty_cells_pct=100 * empty[i] / max(tot[i], 1))
            for (b, t), v in can.items():
                rec[f"{'veg' if b == 1 else 'nonground'}_{t // 100}m_km2"] = v[i] * r * r / 1e6
            rows.append(rec)
pd.DataFrame(rows).to_csv(out, index=False)
print("Saved:", out)
