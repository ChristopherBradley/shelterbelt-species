"""Step 4b: the image networks see a 24 m window around each crown, so the satellite networks are also trained with the mean of the pixels
around the crown (the same 24 m window without the crown itself). Uses the scenes and the scene shifts of s03b and s04. Writes
features/s2_monthly_ctx.npz and ps_monthly_ctx.npz (crown x month x band)."""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from shapely.geometry import box

import config as C
import grids
import s03_sentinel2 as S2
import s04_planet as P

G = {}
HERE = os.path.dirname(os.path.abspath(__file__))


def rings(dx=0, dy=0):
    g = grids.load_sample(); c = g.geometry.centroid; g['geometry'] = [box(x - 12, y - 12, x + 12, y + 12).difference(p.buffer(0)) for x, y, p in zip(c.x, c.y, g.geometry)]
    e = g.geometry.is_empty; g.loc[e, 'geometry'] = [box(x - 12, y - 12, x + 12, y + 12) for x, y in zip(c.x[e], c.y[e])]; g['geometry'] = g.geometry.translate(dx, dy); return g


def s2_weights(k):
    return k, grids.weights(rings(*k), 10, sub=1.0)


def s2_one(item):
    (date, sat), parts, k = item; H, W = grids.shape(10); b10 = np.zeros((10, H, W), np.float32); valid = np.zeros((H, W), bool)
    for tile, d in parts:
        fm, _ = S2.read(glob.glob(d + '/*_fmask.tif')[0]); co, _ = S2.read(glob.glob(d + '/*nbart-contiguity.tif')[0]); use = (fm == 1) & (co == 1) & ~valid
        if use.any():
            for i, b in enumerate(C.S2_FILES):
                a, nd = S2.read(glob.glob(d + f'/*nbart*_{b}.tif')[0]); use &= a != nd; b10[i][use] = a[use]
            valid |= use
    m, share = grids.crown_means(G['W'][k], b10, valid); m[share < .9] = np.nan; return date[:7], m / 1e4


def s2(nw):
    o = pd.read_csv(f'{HERE}/../results/s2_offsets.csv', dtype={'date': str, 'sat': str}); key = {(r.date, r.sat): (int(r.east), int(r.north)) for r in o.itertuples()}; it = [(k, p, key[k]) for k, p in S2.scenes() if k in key]; print(len(it), 'of', len(o), 'scenes', flush=True)
    with ProcessPoolExecutor(nw) as ex:
        G['W'] = dict(ex.map(s2_weights, sorted(set(key.values()))))
    with ProcessPoolExecutor(nw) as ex:
        R = list(ex.map(s2_one, it))
    save('s2', [r[0] for r in R], np.stack([r[1] for r in R]))


def ps_one(it):
    stem, d, (dx, dy) = it; b = P.read_scene(stem, d, 'sr').astype(np.float32); valid = (P.read_scene(stem, d, 'udm')[0] == 1) & (b > 0).all(0)
    b, valid = P.roll(b, int(dx), int(dy)), P.roll(valid, int(dx), int(dy)); m, share = grids.crown_means(P.G['WR'], b, valid); m[share < .9] = np.nan; return m / 1e4


def ps(nw):
    ym, X = [], []; g = rings(); n = len(g)
    for site in C.PS_SITE_BOX:
        z = np.load(f'{C.WORK}/features/ps_{site}.npz'); D = dict(P.list_scenes(site)); x0, y0, x1, y1 = P.site_window(site); P.G.update(site=site, H=(y1 - y0) // 3, W=(x1 - x0) // 3); W = grids.weights(g.iloc[z['rows']], 3, .5).tocoo()
        fw = grids.shape(3)[1]; r, c = W.row, W.col; a, b = c // fw - int((C.GY1 - y1) / 3), c % fw - int((x0 - C.GX0) / 3); ok = (a >= 0) & (a < P.G['H']) & (b >= 0) & (b < P.G['W'])
        from scipy import sparse
        P.G['WR'] = sparse.csr_matrix((W.data[ok], (r[ok], (a * P.G['W'] + b)[ok])), shape=(W.shape[0], P.G['H'] * P.G['W']))
        with ProcessPoolExecutor(nw) as ex:
            R = list(ex.map(ps_one, [(s, D[s], q) for s, q in zip(z['stems'], z['shift'])]))
        f = np.full((len(R), n, 8), np.nan, np.float32); f[:, z['rows']] = np.stack(R); X.append(f); ym += [f'{s[:4]}-{s[4:6]}' for s in z['stems']]; print(site, len(R), flush=True)
    save('ps', ym, np.concatenate(X))


def save(k, ym, X):
    ym = np.array(ym); M = np.stack([np.nanmedian(X[ym == m], 0) if (ym == m).any() else np.full(X.shape[1:], np.nan) for m in C.MONTHS], 1).astype(np.float32)
    np.savez_compressed(f'{C.WORK}/features/{k}_monthly_ctx.npz', X=M, months=C.MONTHS); print(k, M.shape, 'missing', np.isnan(M[..., 0]).mean().round(4), flush=True)


if __name__ == '__main__':
    globals()[sys.argv[1]](int(os.environ.get('NW', 8)))
