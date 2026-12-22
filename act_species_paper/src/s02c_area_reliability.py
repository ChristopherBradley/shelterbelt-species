"""Step 2c: are wrong register names concentrated in some areas?

amp      summer minus winter NDVI of every crown in the crown table (all register genera with a known leaf habit), from PlanetScope
         NDVI averaged over the eight clearest scenes of January-February and of July-August at each site (amp_<site>.npz, `rasters`)
near     share of the 30 nearest other crowns whose leaf habit agrees with their own register name, and `kappa`, the same share
         corrected for the agreement expected by chance from the local mix of names. The crown itself is never included.
Writes labels/area_reliability.parquet (one row per sampled crown). Usage: s02c_area_reliability.py rasters | near"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio import features
from rasterio.transform import from_origin
from scipy.spatial import cKDTree

import config as C
import s04_planet as P

DEC = ('Quercus Ulmus Fraxinus Platanus Prunus Pyrus Malus Acer Betula Populus Liquidambar Gleditsia Robinia Zelkova Pistacia Celtis Tilia Liriodendron Crataegus '
       'Styphnolobium Sophora Salix Koelreuteria Nyssa Ginkgo Melia Lagerstroemia').split()
EVE = 'Eucalyptus Corymbia Angophora Casuarina Allocasuarina Acacia Callistemon Melaleuca Pinus Cupressus Cedrus Cupressocyparis Brachychiton Hesperocyparis Sequoia Araucaria'.split()
K = 30


def raster(site):
    z = np.load(f'{C.WORK}/features/ps_{site}.npz'); st = z['stems']; sh = z['shift']; cov = np.isfinite(z['X3'][..., 0]).mean(1); dirs = dict(P.list_scenes(site))
    x0, y0, x1, y1 = P.site_window(site); P.G.update(site=site, H=(y1 - y0) // 3, W=(x1 - x0) // 3); M = []
    for mm in (('01', '02'), ('07', '08')):
        use = [n for n in np.argsort(-cov) if st[n][4:6] in mm][:8]; a = np.zeros((P.G['H'], P.G['W']), np.float32); c = a.copy()
        for n in use:
            d = dirs[str(st[n])]; b = P.read_scene(str(st[n]), d, 'sr')[[5, 7]].astype(np.float32); v = (P.read_scene(str(st[n]), d, 'udm')[0] == 1) & (b > 0).all(0)
            q = np.where(v, (b[1] - b[0]) / np.maximum(b[1] + b[0], 1), 0); dx, dy = int(sh[n][0]), int(sh[n][1]); a += P.roll(q, dx, dy); c += P.roll(v.astype(np.float32), dx, dy)
        M.append(np.where(c > 0, a / np.maximum(c, 1), np.nan))
    np.savez(f'{C.WORK}/cache/amp_{site}.npz', amp=M[0] - M[1], summer=M[0], box=(x0, y0, x1, y1)); return site


def near():
    from s02b_name_quality import best_threshold
    g = gpd.read_file(f'{C.WORK}/labels/crowns_all.gpkg', columns=['crownID', 'sp_list', 'cid', 'canopy2020', 'canopy2025']).to_crs(32755); gen = g.sp_list.str.split('_').str[0]
    g['dec'] = np.where(gen.isin(DEC), 1, np.where(gen.isin(EVE), 0, -1)); amp = np.full(len(g), np.nan)
    for site in C.PS_SITE_BOX:
        z = np.load(f'{C.WORK}/cache/amp_{site}.npz'); A = z['amp']; x0, y0, x1, y1 = z['box']
        ids = features.rasterize(((q, i + 1) for i, q in enumerate(g.geometry)), out_shape=A.shape, transform=from_origin(x0, y1, 3, 3), dtype='int32'); m = (ids > 0) & np.isfinite(A)
        n = np.bincount(ids[m], minlength=len(g) + 1)[1:]; v = np.bincount(ids[m], A[m], len(g) + 1)[1:] / np.maximum(n, 1); amp = np.where(np.isnan(amp) & (n >= 5), v, amp)
    g['amp'] = amp; s = pd.read_parquet(f'{C.WORK}/labels/sample.parquet'); q = pd.read_parquet(f'{C.WORK}/labels/name_quality.parquet'); here = os.path.dirname(os.path.abspath(__file__)) + '/../results/'
    pos = pd.Series(np.arange(len(g)), index=g.crownID).reindex(s.crownID).values.astype(int); k = pd.read_csv(f'{C.WORK}/labels/check_key.csv'); k['call'] = [x for r in pd.read_csv(here + 'label_check_calls.csv').calls for x in r.split()]
    k = k[k.call != 'X']; t = best_threshold(np.nan_to_num(amp[pos][k.row]), (k.call == 'D').values); print('threshold', round(t, 4), 'agreement with round 1', ((amp[pos][k.row] > t) == (k.call == 'D')).mean(), 'correlation with the monthly series', np.corrcoef(np.nan_to_num(amp[pos]), q.amp.fillna(0))[0, 1])
    ok = (g.dec >= 0) & np.isfinite(amp) & (g.canopy2020 >= .6) & (g.canopy2025 >= .6); u = g[ok]; xy = np.c_[u.geometry.centroid.x, u.geometry.centroid.y]; right = ((u.amp > t) == (u.dec == 1)).values; print(len(u), 'crowns with a known leaf habit, names that agree', right.mean().round(4))
    c = g.geometry.iloc[pos].centroid; d, i = cKDTree(xy).query(np.c_[c.x, c.y], k=K + 1); own = u.crownID.values[i] == s.crownID.values[:, None]; own[~own.any(1), -1] = True          # drop the crown itself
    w = ~own; a = (right[i] * w).sum(1) / K; p = ((u.dec.values == 1)[i] * w).sum(1) / K; o = ((u.amp.values > t)[i] * w).sum(1) / K; e = p * o + (1 - p) * (1 - o)
    r = pd.DataFrame(dict(row=s.row, near=a, expected=e, kappa=np.where(e < .999, (a - e) / np.maximum(1 - e, 1e-6), np.nan), near_dist=(d * w).max(1), named_deciduous=p)); r.to_parquet(f'{C.WORK}/labels/area_reliability.parquet')
    x = r.assign(checked=q.checked, deciduous=q.deciduous); print(x.groupby(pd.cut(x.near, [0, .5, .6, .7, .8, .9, 1.01], right=False)).checked.agg(['mean', 'size'])); print(x.groupby(pd.cut(x.kappa.fillna(0), [-1, .1, .2, .4, .6, .8, 1.01], right=False)).checked.agg(['mean', 'size']))
    f = here + 'label_check_pine.csv'
    if os.path.exists(f):
        k = pd.read_csv(f)[['row', 'name', 'call']].merge(x, on='row'); k = k[(k.name == 'P') & (k.call != 'X')]; print(k.groupby('call')[['near', 'kappa']].describe().round(2).T.to_string()); print(pd.crosstab(pd.cut(k.near, [0, .7, .8, .9, 1.01], right=False), k.call))


if __name__ == '__main__':
    if sys.argv[1] == 'rasters':
        with ProcessPoolExecutor(4) as ex:
            print(list(ex.map(raster, C.PS_SITE_BOX)))
    else:
        near()
