"""Step 1: every single-species crown inside the PlanetScope footprint, with lidar checks and candidate classes.

For each crown: 2020 and 2025 lidar canopy (1 m cells, vegetation at least 3 m high) inside the polygon, so that crowns
removed or heavily cut between the 2020 crown map and the 2024-2025 imagery can be dropped. Writes crowns_all.gpkg.
"""
import glob
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import features
from rasterio.transform import from_origin

import config as C

X0, Y0, X1, Y1 = 679000, 6074000, 701000, 6112000                 # EPSG:7855 mosaic of the 1 m lidar tiles


def mosaic(year):
    a = np.full((Y1 - Y0, X1 - X0), 65535, np.uint16)
    n = 0
    for f in glob.glob(f'{C.CHM}/{year}/r100/*.tif'):
        x, y = (int(v) for v in os.path.basename(f)[:-4].split('_'))
        if X0 <= x < X1 and Y0 <= y < Y1:
            with rasterio.open(f) as r:
                b = r.read(1)
            top = Y1 - (y + 1000)
            a[top:top + 1000, x - X0:x - X0 + 1000] = b
            n += 1
    print(year, n, 'tiles', flush=True)
    return a


def main():
    att = pd.read_parquet(f'{C.WORK}/cache/singles_attrs.parquet').rename(columns={'cx': 'ux', 'cy': 'uy'})   # EPSG:32755 centres
    g = gpd.read_file(C.SINGLES)[['crownID', 'geometry']]
    assert len(g) == len(att)
    g = g.merge(att, on='crownID', validate='1:1')
    cov = np.zeros(len(g), bool)
    for x0, y0, x1, y1 in C.PS_SITE_BOX.values():
        cov |= (g.ux.between(x0 + 30, x1 - 30) & g.uy.between(y0 + 30, y1 - 30)).values
    g = g[cov].reset_index(drop=True)
    g['cid'] = np.arange(1, len(g) + 1)
    print(len(g), 'crowns inside the PlanetScope boxes', flush=True)
    tr = from_origin(X0, Y1, 1, 1)
    lab = features.rasterize(zip(g.geometry, g.cid), out_shape=(Y1 - Y0, X1 - X0), transform=tr, dtype='int32')
    m = lab > 0
    ids = lab[m]; n = len(g) + 1
    cnt = np.bincount(ids, minlength=n)[1:]
    for year in (2020, 2025):
        h = mosaic(year)
        v = h[m]; ok = v != 65535; can = ok & (v >= 300)
        g[f'seen{year}'] = np.bincount(ids[ok], minlength=n)[1:] / np.maximum(cnt, 1)
        g[f'canopy{year}'] = np.bincount(ids[can], minlength=n)[1:] / np.maximum(np.bincount(ids[ok], minlength=n)[1:], 1)
        top = np.zeros(n, np.uint16); np.maximum.at(top, ids[ok], v[ok]); g[f'top{year}'] = top[1:] / 100
        if year == 2025:
            can8 = np.where(h == 65535, 255, (h >= 300).astype(np.uint8)).astype(np.uint8)
            with rasterio.open(f'{C.WORK}/cache/canopy2025_1m.tif', 'w', driver='GTiff', height=h.shape[0], width=h.shape[1],
                               count=1, dtype='uint8', crs='EPSG:7855', transform=tr, nodata=255, compress='deflate', tiled=True) as d:
                d.write(can8, 1)
        del h
    g.to_file(f'{C.WORK}/labels/crowns_all.gpkg', driver='GPKG')
    pd.DataFrame(g.drop(columns='geometry')).to_parquet(f'{C.WORK}/labels/crowns_all.parquet')
    print(g[['seen2020', 'canopy2020', 'top2020', 'seen2025', 'canopy2025', 'top2025']].describe().to_string())


if __name__ == '__main__':
    main()
