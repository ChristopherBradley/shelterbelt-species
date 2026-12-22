"""Step 4: PlanetScope 8-band surface reflectance crown means, 2024-2025, at 3 m and block-averaged to the 10 m lattice.

For each site and month the MAX_PER_MONTH scenes with the most clear labelled-crown area are kept (screened on the UDM2 mask at reduced size).
Each scene is shifted by whole pixels (up to 2) to the position with the largest NDVI contrast between all labelled crowns
and their surroundings, the same rule as tree-species-full-nora. Recipes:
  ps3   area-weighted crown mean of the 3 m pixels, and the standard deviation of the pixels at least half inside the crown
  ps10  the scene averaged to the 10 m Sentinel-2 lattice, then the Sentinel-2 recipe (isolates pixel size)
Usage: s04_planet.py extract SITE ; s04_planet.py merge
"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import geopandas as gpd
import numpy as np
import rasterio
from rasterio import features
from rasterio.transform import from_origin
from scipy import ndimage, sparse
from scipy.signal import fftconvolve

import config as C
import grids

MAX_PER_MONTH = 8
SUF = '_3B_AnalyticMS_SR_8b_clip.tif'
G = {}


def list_scenes(site):
    out = {}
    for s, pre in C.PS_ORDERS:
        if s != site:
            continue
        d = glob.glob(f'{C.PLANET}/{site}/{pre}*/PSScene')[0]
        for f in os.listdir(d):
            if f.endswith(SUF) and f'{f[:4]}-{f[4:6]}' in C.MONTHS:
                out[f[:-len(SUF)]] = d
    return sorted(out.items())


def site_window(site):
    x0, y0, x1, y1 = C.PS_SITE_BOX[site]
    x0 = C.GX0 + (x0 - C.GX0) // 30 * 30; y0 = C.GY0 + (y0 - C.GY0) // 30 * 30
    x1 = C.GX0 + -(-(x1 - C.GX0) // 30) * 30; y1 = C.GY0 + -(-(y1 - C.GY0) // 30) * 30
    return x0, y0, x1, y1


def init(site):
    G['site'] = site
    x0, y0, x1, y1 = site_window(site)
    G['H'], G['W'] = (y1 - y0) // 3, (x1 - x0) // 3
    s = grids.load_sample()
    inside = (s.ux.between(C.PS_SITE_BOX[site][0] + 20, C.PS_SITE_BOX[site][2] - 20)
              & s.uy.between(C.PS_SITE_BOX[site][1] + 20, C.PS_SITE_BOX[site][3] - 20)).values
    G['rows'] = np.nonzero(inside)[0]; s = s[inside]

    def sub(W, res):                                                 # full-lattice columns -> site-window columns
        full_w = grids.shape(res)[1]; coo = W.tocoo(); r, c = coo.col // full_w, coo.col % full_w
        r = r - int((C.GY1 - y1) / res); c = c - int((x0 - C.GX0) / res)
        h, w = int((y1 - y0) / res), int((x1 - x0) / res)
        ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        return sparse.csr_matrix((coo.data[ok], (coo.row[ok], (r * w + c)[ok])), shape=(W.shape[0], h * w))
    G['W3'] = sub(grids.weights(s, 3, .5), 3); G['W10'] = sub(grids.weights(s, 10, 1.), 10)
    half = G['W3'].copy(); half.data = (half.data >= 4.5).astype(np.float32); half.eliminate_zeros(); G['P3'] = half
    a = gpd.read_file(f'{C.WORK}/labels/crowns_all.gpkg', columns=['cid']).to_crs(32755)
    m = features.rasterize(((g, 1) for g in a.geometry), out_shape=(G['H'], G['W']), transform=from_origin(x0, y1, 3, 3), dtype='uint8') > 0
    d = ndimage.distance_transform_cdt(~m, metric='chessboard')
    G['crown'], G['ring'] = m, (d > 1) & (d <= 4)


def read_scene(stem, d, what):
    """Array on the site window; pixels outside the clip are 0."""
    x0, y0, x1, y1 = site_window(G['site'])
    p = f'{d}/{stem}{SUF}' if what == 'sr' else f'{d}/{stem}_3B_udm2_clip.tif'
    with rasterio.open(p) as r:
        c0, r0 = int(round((r.transform.c - x0) / 3)), int(round((y1 - r.transform.f) / 3))
        a = r.read() if what == 'sr' else r.read(1)[None]
    out = np.zeros((a.shape[0], G['H'], G['W']), a.dtype)
    H, W = a.shape[1:]
    sr0, sc0 = max(0, -r0), max(0, -c0); h = min(H, G['H'] - r0) - sr0; w = min(W, G['W'] - c0) - sc0
    if h > 0 and w > 0:
        out[:, r0 + sr0:r0 + sr0 + h, c0 + sc0:c0 + sc0 + w] = a[:, sr0:sr0 + h, sc0:sc0 + w]
    return out


def screen(it):
    stem, d = it
    try:
        c = read_scene(stem, d, 'udm')[0] == 1
        return stem, d, float((c & G['crown']).sum() / G['crown'].sum())
    except Exception as e:
        print('FAILED screen', stem, repr(e)[:120], flush=True)
        return stem, d, 0.


def shift_of(ndvi, valid, m=3):
    x = np.where(valid, ndvi, 0).astype(np.float32); v = valid.astype(np.float32); cy, cx = G['H'] // 2, G['W'] // 2
    sl = (slice(cy - m, cy + m + 1), slice(cx - m, cx + m + 1))

    def mean(t):
        k = t.astype(np.float32)[::-1, ::-1]
        return fftconvolve(x, k, 'same')[sl] / np.maximum(fftconvolve(v, k, 'same')[sl], 1)
    s = mean(G['crown']) - mean(G['ring'])
    # the centre of 'same' differs by one pixel for even sizes: with a reversed template of size n the zero shift is at (n - 1) - (n - 1) // 2
    oy, ox = (G['H'] - 1) - (G['H'] - 1) // 2 - cy, (G['W'] - 1) - (G['W'] - 1) // 2 - cx
    iy, ix = np.unravel_index(np.argmax(s), s.shape)
    return ix - m - ox, iy - m - oy, float(s.max())


def roll(a, dx, dy):
    """Move the image so that the crown layer at shift (dx, dy) lines up with the unshifted crown grid."""
    out = np.zeros_like(a); H, W = a.shape[-2:]
    ys, yd = slice(max(dy, 0), H + min(dy, 0)), slice(max(-dy, 0), H + min(-dy, 0))
    xs, xd = slice(max(dx, 0), W + min(dx, 0)), slice(max(-dx, 0), W + min(-dx, 0))
    out[..., yd, xd] = a[..., ys, xs]
    return out


def one(it):
    stem, d, share = it
    try:
        b = read_scene(stem, d, 'sr').astype(np.float32); clear = read_scene(stem, d, 'udm')[0] == 1
        valid = clear & (b > 0).all(0)
        ndvi = (b[7] - b[5]) / np.maximum(b[7] + b[5], 1)
        dx, dy, con = shift_of(ndvi, valid)
        if max(abs(dx), abs(dy)) >= 3:                               # a peak on the edge of the search window is not trusted
            dx = dy = 0
        b, valid = roll(b, dx, dy), roll(valid, dx, dy)
        m3, s3 = grids.crown_means(G['W3'], b, valid); m3[s3 < .9] = np.nan
        mp, _ = grids.crown_means(G['P3'], b, valid); mq, _ = grids.crown_means(G['P3'], b ** 2, valid)
        sd = np.sqrt(np.maximum(mq - mp ** 2, 0)); sd[s3 < .9] = np.nan
        # 3 m -> 10 m: every 3 m pixel is split into 1 m cells, which nest in both lattices
        x = np.where(valid, b, 0); H1, W1 = G['H'] * 3, G['W'] * 3
        def to10(a):
            r = np.add.reduceat(np.repeat(a, 3, 0), np.arange(0, H1, 10), 0)
            return np.add.reduceat(np.repeat(r, 3, 1), np.arange(0, W1, 10), 1)
        n10 = to10(valid.astype(np.float32)); v10 = n10 >= 90
        b10 = np.stack([to10(y) for y in x]) / np.maximum(n10, 1)
        m10, s10 = grids.crown_means(G['W10'], b10, v10); m10[s10 < .9] = np.nan
        return stem, m3 / 1e4, sd.astype(np.float32) / 1e4, m10 / 1e4, (dx, dy), con
    except Exception as e:
        print('FAILED', stem, repr(e)[:200], flush=True)
        return None


def extract(site):
    S = list_scenes(site); nw = int(os.environ.get('NW', 4))
    print(site, len(S), 'scenes', flush=True)
    with ProcessPoolExecutor(nw, initializer=init, initargs=(site,)) as ex:
        sc = list(ex.map(screen, S, chunksize=4))
        keep = []
        for m in C.MONTHS:
            c = sorted((x for x in sc if f'{x[0][:4]}-{x[0][4:6]}' == m and x[2] > .05), key=lambda x: -x[2])
            keep += c[:MAX_PER_MONTH]
        print('kept', len(keep), 'scenes', flush=True)
        R = []
        for r in ex.map(one, keep):
            if r is not None:
                R.append(r)
                if len(R) % 20 == 0:
                    print(len(R), r[0], 'shift', r[4], round(r[5], 3), flush=True)
    init(site)
    np.savez_compressed(f'{C.WORK}/features/ps_{site}.npz', rows=G['rows'], stems=[r[0] for r in R], X3=np.stack([r[1] for r in R]),
                        SD3=np.stack([r[2] for r in R]), X10=np.stack([r[3] for r in R]), shift=np.array([r[4] for r in R]),
                        contrast=np.array([r[5] for r in R]))
    print('Saved', site, len(R), flush=True)


def merge():
    n = len(grids.load_sample()); acc = {k: [] for k in ('X3', 'SD3', 'X10')}; ym = []
    for site in C.PS_SITE_BOX:
        z = np.load(f'{C.WORK}/features/ps_{site}.npz'); ym += [f'{s[:4]}-{s[4:6]}' for s in z['stems']]
        for k in acc:
            f = np.full((len(z['stems']), n, 8), np.nan, np.float32); f[:, z['rows']] = z[k]; acc[k].append(f)
    ym = np.array(ym); out = {}
    for k in acc:
        X = np.concatenate(acc[k]); acc[k] = None
        out[k] = np.stack([np.nanmedian(X[ym == m], 0) for m in C.MONTHS], 1).astype(np.float32)
        if k == 'X3':
            out['n'] = np.stack([np.isfinite(X[ym == m][..., 0]).sum(0) for m in C.MONTHS], 1)
    np.savez_compressed(f'{C.WORK}/features/ps_monthly.npz', months=C.MONTHS, bands=C.PS_BANDS, **out)
    print('monthly', out['X3'].shape, 'missing share', np.isnan(out['X3'][..., 0]).mean(0).round(3).tolist())


if __name__ == '__main__':
    extract(sys.argv[2]) if sys.argv[1] == 'extract' else merge()
