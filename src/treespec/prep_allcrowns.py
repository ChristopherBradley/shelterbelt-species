"""Rasterise EVERY 2020 LiDAR crown polygon (labelled or not, ~5M ACT-wide) onto a fixed 3 m grid per PlanetScope
order footprint, for ring-exclusion masks. Uses bbox-filtered reads of the 2.6 GB GeoPackage. Idempotent.
Usage: python -m treespec.prep_allcrowns SITE PREFIX
"""
import os, sys, time
import numpy as np, rasterio, geopandas as gpd
from rasterio import features
from rasterio.transform import from_origin
from treespec import paths

ALL_CROWNS = os.path.join(paths.ACTTREES, "ACTGOV_Mature_Trees_2020_sppID.gpkg")   # 4,990,784 crowns, EPSG:7855


def main(site, prefix):
    os.makedirs(paths.CROWNS_DIR, exist_ok=True)
    out = os.path.join(paths.CROWNS_DIR, f"allcrowns_{site}_{prefix}.tif")
    if os.path.exists(out):
        print(f"exists: {out}", flush=True); return out
    t0 = time.time()
    d = paths.order_dir(site, prefix); sr = sorted(f for f in os.listdir(d) if f.endswith("SR_8b_clip.tif"))
    # union of scene bounds (scenes of one order share an AOI but grids differ slightly)
    b = None
    for f in sr[::max(1, len(sr) // 20)]:
        with rasterio.open(os.path.join(d, f)) as s:
            bb = s.bounds; b = bb if b is None else (min(b[0], bb.left), min(b[1], bb.bottom), max(b[2], bb.right), max(b[3], bb.top))
    pad = 60.0
    left, bottom, right, top = b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad
    # bbox in EPSG:7855 ~ EPSG:32755 (datum offset < 1 m; pad covers it)
    g = gpd.read_file(ALL_CROWNS, bbox=(left, bottom, right, top), columns=["crownID"])
    print(f"{site}/{prefix}: {len(g)} crowns in bbox, read {time.time()-t0:.0f}s", flush=True)
    g = g.to_crs(paths.PS_CRS)
    W = int(np.ceil((right - left) / 3.0)); H = int(np.ceil((top - bottom) / 3.0))
    transform = from_origin(left, top, 3.0, 3.0)
    mask = features.rasterize(((geom, 1) for geom in g.geometry.values), out_shape=(H, W), transform=transform, fill=0, dtype="uint8", all_touched=False)
    tmp = out + ".tmp.tif"
    with rasterio.open(tmp, "w", driver="GTiff", height=H, width=W, count=1, dtype="uint8", crs=paths.PS_CRS, transform=transform, compress="deflate") as dst:
        dst.write(mask, 1)
    os.replace(tmp, out)
    print(f"Saved: {out} ({H}x{W}, crown pixels {int(mask.sum())}, {time.time()-t0:.0f}s)", flush=True)
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
