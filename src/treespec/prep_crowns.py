"""Prepare the labelled crown polygons once: reproject to the PlanetScope CRS, add area/centroid,
assign an integer label index, and save to scratch. Idempotent (skips if output exists)."""
import os, sys, time
import numpy as np, pandas as pd, geopandas as gpd
from treespec import paths


def main(force: bool = False) -> str:
    os.makedirs(paths.CROWNS_DIR, exist_ok=True)
    out = os.path.join(paths.CROWNS_DIR, "singles_2020_32755.gpkg")
    csv = os.path.join(paths.CROWNS_DIR, "singles_2020_attrs.csv")
    if os.path.exists(out) and os.path.exists(csv) and not force:
        print(f"exists: {out}", flush=True); return out
    t0 = time.time()
    g = gpd.read_file(paths.SINGLES_2020)
    print(f"read {len(g)} crowns in {time.time()-t0:.0f}s crs={g.crs}", flush=True)
    g = g[g["sp_list"].notna() & (g["n_sp"] == 1)].copy()
    g["area_m2"] = g.geometry.area            # in EPSG:7855 metres
    g = g.to_crs(paths.PS_CRS)
    c = g.geometry.centroid
    g["cx"], g["cy"] = c.x, c.y
    g["max_height"] = g["max_height"].astype("float32")
    g = g.sort_values("crownID").reset_index(drop=True)
    g["lab"] = np.arange(1, len(g) + 1, dtype=np.int32)   # 0 = background in label rasters
    tmp = out + ".tmp.gpkg"
    g.to_file(tmp, driver="GPKG"); os.replace(tmp, out)
    g.drop(columns="geometry").to_csv(csv + ".tmp", index=False); os.replace(csv + ".tmp", csv)
    print(f"Saved: {out} ({len(g)} crowns, {time.time()-t0:.0f}s)", flush=True)
    return out


if __name__ == "__main__":
    main(force="--force" in sys.argv)
