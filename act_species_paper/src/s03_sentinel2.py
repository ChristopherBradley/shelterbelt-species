"""Step 3: Sentinel-2 (DEA Collection 3 NBART) crown means for every scene of 2024-2025, read straight from the files on
/g/data/ka08 (no database). Clear pixels are fmask 1 with full contiguity. A scene counts for a crown when at least 90 % of
the crown area is clear. Writes features/s2_scenes.npz (scene x crown x band) and features/s2_monthly.npz (monthly medians)."""
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import from_bounds

import config as C
import grids


def scenes():
    out = {}
    for sat in ('ga_s2am_ard_3', 'ga_s2bm_ard_3', 'ga_s2cm_ard_3'):
        for tile in ('HFA', 'HFB'):                                     # the northern edge of HFA is at 6,100,000 m
            for y in (2024, 2025):
                for d in glob.glob(f'{C.S2_ARD}/{sat}/55/{tile}/{y}/*/*/*'):
                    if not glob.glob(d + '/*nbart*band02.tif'):
                        continue
                    p = d.split('/')
                    out.setdefault((f'{p[-4]}-{p[-3]}-{p[-2]}', sat[3:6]), []).append((tile, d))
    return sorted(out.items())


def read(path, res=10, resampling=Resampling.nearest):
    H, W = grids.shape(res)
    with rasterio.open(path) as r:
        w = from_bounds(C.GX0, C.GY0, C.GX1, C.GY1, r.transform)
        return r.read(1, window=w, out_shape=(H, W), boundless=True, fill_value=r.nodata if r.nodata is not None else 0,
                      resampling=resampling), r.nodata


W10 = None


def init():
    global W10
    W10 = grids.weights(grids.load_sample(), 10, sub=1.0)


def one(item):
    (date, sat), parts = item
    H, W = grids.shape(10)
    bands = np.zeros((10, H, W), np.float32); valid = np.zeros((H, W), bool)
    for tile, d in parts:
        try:
            fm, _ = read(glob.glob(d + '/*_fmask.tif')[0])
            use = (fm == 1) & ~valid
            if not use.any():
                continue
            co, _ = read(glob.glob(d + '/*nbart-contiguity.tif')[0]); use &= co == 1
            if not use.any():
                continue
            for i, b in enumerate(C.S2_FILES):
                a, nd = read(glob.glob(d + f'/*nbart*_{b}.tif')[0])
                use &= a != nd
                bands[i][use] = a[use]
            valid |= use
        except Exception as e:                                       # a damaged file costs one tile of one date; reported
            print('FAILED', date, sat, tile, repr(e)[:150], flush=True)
    m, share = grids.crown_means(W10, bands, valid)
    m[share < .9] = np.nan
    return date, sat, m / 10000, float((share >= .9).mean())


def main():
    S = scenes(); print(len(S), 'dates x satellite', S[0][0], S[-1][0], flush=True)
    with ProcessPoolExecutor(int(os.environ.get('NW', 4)), initializer=init) as ex:
        R = []
        for r in ex.map(one, S):
            R.append(r)
            if len(R) % 20 == 0:
                print(len(R), r[0], round(r[3], 2), flush=True)
    R = [r for r in R if r[3] > 0]
    X = np.stack([r[2] for r in R]).astype(np.float32)
    dates = np.array([r[0] for r in R]); sats = np.array([r[1] for r in R])
    np.savez_compressed(f'{C.WORK}/features/s2_scenes.npz', X=X, dates=dates, sats=sats, bands=C.S2_BANDS)
    ym = np.array([d[:7] for d in dates])
    M = np.stack([np.nanmedian(X[ym == m], 0) if (ym == m).any() else np.full(X.shape[1:], np.nan) for m in C.MONTHS], 1)
    n = np.stack([np.isfinite(X[ym == m][..., 0]).sum(0) if (ym == m).any() else np.zeros(X.shape[1]) for m in C.MONTHS], 1)
    np.savez_compressed(f'{C.WORK}/features/s2_monthly.npz', X=M.astype(np.float32), n=n, months=C.MONTHS, bands=C.S2_BANDS)
    print('scenes with data', len(R), 'monthly', M.shape, 'missing share', np.isnan(M[..., 0]).mean(0).round(3).tolist())


if __name__ == '__main__':
    main()
