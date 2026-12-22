"""Step 10: what a 10 m Sentinel-2 pixel (and a 3 m PlanetScope pixel) contains for every sampled crown.

own      share of the pixel area that is the crown itself, averaged over the crown's pixels with the extraction weights
same     share covered by register crowns of the same class (the crown itself included)
canopy   share covered by any lidar canopy (2025, at least 3 m high)
Writes features/mixed.parquet."""
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

import config as C
import grids
from s02_sample import species_class


def main():
    s = grids.load_sample(); a = gpd.read_file(f'{C.WORK}/labels/crowns_all.gpkg').to_crs(32755); a['species'] = a.sp_list.map(species_class)
    a = a[a.species.isin(s.species.unique()) & (a.canopy2025 >= .6)].reset_index(drop=True); out = s[['row']].copy()
    with rasterio.open(f'{C.WORK}/cache/canopy2025_1m.tif') as r:
        X0, Y1 = int(r.transform.c), int(r.transform.f); c1 = r.read(1) == 1
    for res in (10, 3):
        H, Wd = grids.shape(res); W = grids.weights(s, res, 1. if res == 10 else .5); A = res * res; tot = np.asarray(W.sum(1)).ravel()
        out[f'own{res}'] = np.asarray(W.multiply(W).sum(1)).ravel() / A / tot; out[f'npix{res}'] = np.diff(W.indptr); out[f'best{res}'] = np.asarray(W.max(1).todense()).ravel() / A
        big = np.zeros((H, Wd), np.float32)                             # canopy share per cell from the 1 m raster
        x = C.GX0 + (np.arange(Wd * res) + .5); y = C.GY1 - (np.arange(H * res) + .5); ix, iy = np.floor(x - X0).astype(int), np.floor(Y1 - y).astype(int)
        okx, oky = (ix >= 0) & (ix < c1.shape[1]), (iy >= 0) & (iy < c1.shape[0]); f = np.zeros((H * res, Wd * res), bool); f[np.ix_(oky, okx)] = c1[np.ix_(iy[oky], ix[okx])]
        big = f.reshape(H, res, Wd, res).mean((1, 3)).astype(np.float32); del f
        out[f'canopy{res}'] = (W @ big.ravel()) / tot; same = np.full(len(s), np.nan)
        for sp in s.species.unique():
            q = grids.weights(a[a.species == sp], res, 1. if res == 10 else .5); m = (s.species == sp).values
            same[m] = (W[np.nonzero(m)[0]] @ np.minimum(np.asarray(q.sum(0)).ravel() / A, 1)) / tot[m]
        out[f'same{res}'] = same
    out.to_parquet(f'{C.WORK}/features/mixed.parquet'); print(out.describe().round(3).to_string())


if __name__ == '__main__':
    main()
