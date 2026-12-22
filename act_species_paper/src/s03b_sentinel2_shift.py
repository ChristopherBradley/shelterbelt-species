"""Step 3b: the PlanetScope scenes are shifted onto the crown layer before the crown means are taken (s04), so Sentinel-2 gets the
same treatment. For every scene the crown layer is moved in 3 m steps up to 9 m east-west and north-south, and the move with the
highest correlation between NDVI and the canopy share of the 10 m pixels is kept. The crown means are then taken with the crowns
moved by that amount. Writes features/s2_scenes_reg.npz and s2_monthly_reg.npz (same layout as s03) and results/s2_offsets.csv."""
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio import features
from rasterio.transform import from_origin

import config as C
import grids
import s03_sentinel2 as S2

SH = [(dx, dy) for dy in range(-9, 10, 3) for dx in range(-9, 10, 3)]
G = {}


def cover():
    """Canopy share of every 10 m pixel for the crown layer moved by each shift (1 m cells), and the pixels near a crown."""
    a = gpd.read_file(f'{C.WORK}/labels/crowns_all.gpkg', columns=['cid']).to_crs(32755); H, W = grids.shape(1)
    m = features.rasterize(((g, 1) for g in a.geometry), out_shape=(H, W), transform=from_origin(C.GX0, C.GY1, 1, 1), dtype='uint8'); out = []
    for dx, dy in SH:                                                  # east dx, north dy
        s = np.zeros_like(m); ys, yd = slice(max(dy, 0), H + min(dy, 0)), slice(max(-dy, 0), H + min(-dy, 0)); xs, xd = slice(max(-dx, 0), W + min(-dx, 0)), slice(max(dx, 0), W + min(dx, 0))
        s[yd, xd] = m[ys, xs]; out.append(np.add.reduceat(np.add.reduceat(s, np.arange(0, H, 10), 0, dtype=np.float32), np.arange(0, W, 10), 1) / 100)
    near = np.maximum.reduce(out) > 0
    return np.stack([o[near] for o in out]), near


def weights(k):
    g = grids.load_sample(); g['geometry'] = g.geometry.translate(*SH[k]); return grids.weights(g, 10, sub=1.0)


def one(item):
    (date, sat), parts = item; H, W = grids.shape(10); bands = np.zeros((10, H, W), np.float32); valid = np.zeros((H, W), bool)
    for tile, d in parts:
        try:
            fm, _ = S2.read(glob.glob(d + '/*_fmask.tif')[0]); use = (fm == 1) & ~valid
            if not use.any():
                continue
            co, _ = S2.read(glob.glob(d + '/*nbart-contiguity.tif')[0]); use &= co == 1
            if not use.any():
                continue
            for i, b in enumerate(C.S2_FILES):
                a, nd = S2.read(glob.glob(d + f'/*nbart*_{b}.tif')[0]); use &= a != nd; bands[i][use] = a[use]
            valid |= use
        except Exception as e:
            print('FAILED', date, sat, tile, repr(e)[:150], flush=True)
    v = valid[G['near']]
    if v.sum() < 20000:
        return date, sat, np.full((G['W'][0].shape[0], 10), np.nan, np.float32), 0., np.nan, np.nan, np.nan, np.nan
    n = (bands[6] - bands[2]) / np.maximum(bands[6] + bands[2], 1); n = n[G['near']][v]; n = (n - n.mean()) / n.std(); F = G['F'][:, v]
    r = ((F - F.mean(1, keepdims=True)) * n).mean(1) / F.std(1); k = int(r.argmax())
    if max(map(abs, SH[k])) == 9:                                       # a peak on the edge of the search window is not trusted
        k = SH.index((0, 0))
    m, share = grids.crown_means(G['W'][k], bands, valid); m[share < .9] = np.nan
    return date, sat, m / 10000, float((share >= .9).mean()), *SH[k], float(r.max()), float(r[SH.index((0, 0))])


def main():
    nw = int(os.environ.get('NW', 12)); G['F'], G['near'] = cover(); print('cover done', G['F'].shape, flush=True)
    with ProcessPoolExecutor(nw) as ex:
        G['W'] = list(ex.map(weights, range(len(SH)))); print('weights done', flush=True)
    with ProcessPoolExecutor(nw) as ex:                                 # forked, so F and the weights are shared
        R = list(ex.map(one, S2.scenes()))
    R = [r for r in R if r[3] > 0]; X = np.stack([r[2] for r in R]).astype(np.float32); dates = np.array([r[0] for r in R])
    here = os.path.dirname(os.path.abspath(__file__)); o = pd.DataFrame([(r[0], r[1], r[3], *r[4:]) for r in R], columns=['date', 'sat', 'clear', 'east', 'north', 'r_best', 'r_unshifted']).round(4); o.to_csv(f'{here}/../results/s2_offsets.csv', index=False)
    np.savez_compressed(f'{C.WORK}/features/s2_scenes_reg.npz', X=X, dates=dates, sats=np.array([r[1] for r in R]), bands=C.S2_BANDS); ym = np.array([d[:7] for d in dates])
    M = np.stack([np.nanmedian(X[ym == m], 0) if (ym == m).any() else np.full(X.shape[1:], np.nan) for m in C.MONTHS], 1); np.savez_compressed(f'{C.WORK}/features/s2_monthly_reg.npz', X=M.astype(np.float32), months=C.MONTHS, bands=C.S2_BANDS)
    print(len(R), 'scenes'); print(pd.crosstab(o.east, o.north)); print(o[['east', 'north', 'r_best', 'r_unshifted']].describe().round(3))


if __name__ == '__main__':
    main()
