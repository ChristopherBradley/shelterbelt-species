"""List the 1 km lidar tiles (2020 and 2025) that intersect the ACT Divisions, and split them into job chunks.

Usage: python make_tile_lists.py divisions.gpkg outdir [--chunk 20]
Writes outdir/tiles_{2020,2025}.csv (x0, y0, path) and outdir/chunks/{year}_{i:03d}.txt
"""
import argparse, glob, os, re
import geopandas as gpd
from shapely.geometry import box

ap = argparse.ArgumentParser()
ap.add_argument("divisions"); ap.add_argument("outdir"); ap.add_argument("--chunk", type=int, default=20)
a = ap.parse_args()
div = gpd.read_file(a.divisions).to_crs(7855).union_all()

def idx2020(p):
    m = re.search(r"_(\d{3})(\d{4})_55_", os.path.basename(p)); return int(m[1]) * 1000, int(m[2]) * 1000
def idx2025(p):
    m = re.search(r"_(\d{6})_(\d{7})_1k", os.path.basename(p)); return int(m[1]), int(m[2])

src = {2020: (glob.glob("/scratch/xe2/cb8590/elvis-shelterbelts/ACT2020/*.laz"), idx2020),
       2025: (glob.glob("/scratch/xe2/cb8590/ACTGOV_LiDAR_2025/LAZ/*/*.laz"), idx2025)}
os.makedirs(f"{a.outdir}/chunks", exist_ok=True)
for yr, (files, f) in src.items():
    seen = {}
    for p in sorted(files):
        xy = f(p)
        if box(xy[0], xy[1], xy[0] + 1000, xy[1] + 1000).intersects(div):
            if xy in seen: print(yr, "duplicate tile", xy, p, seen[xy])
            seen.setdefault(xy, p)
    rows = sorted(seen.items())
    with open(f"{a.outdir}/tiles_{yr}.csv", "w") as fh:
        fh.write("x0,y0,path\n"); [fh.write(f"{x},{y},{p}\n") for (x, y), p in rows]
    for i in range(0, len(rows), a.chunk):
        with open(f"{a.outdir}/chunks/{yr}_{i // a.chunk:03d}.txt", "w") as fh:
            [fh.write(p + "\n") for _, p in rows[i:i + a.chunk]]
    print(yr, len(files), "tiles on disk,", len(rows), "intersect the Divisions")
