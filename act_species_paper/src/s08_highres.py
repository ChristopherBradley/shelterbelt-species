"""Step 8: from high-resolution chips to registered crowns, crown statistics and network inputs.

register  offset of every Wayback release against the ACT aerial capture of 2024-11: gradient images are matched chip by
          chip and the match surfaces of the 40 nearest crowns with the same capture date are summed before the peak is read.
features  per crown and capture: mean red, green, blue inside the crown (the common recipe), texture statistics inside the
          crown, and for the aerial captures the crown mean after averaging the image to 3 m and 10 m cells.
tensors   24 m x 24 m windows centred on the crown (224 px for the aerial captures, 112 px for Esri) and the crown mask.
Usage: s08_highres.py register features:esri tensors:esri        (torch env: needs cv2)
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import chips
import config as C
import grids
from s05_tiles import RES, WB

cv2.setNumThreads(1)
NW = int(os.environ.get('NW', 8)); CAPS = {'act': C.ACT_DATES, 'esri': list(WB)}
MPP = {'act': RES, 'esri': 40075016.686 / 2 ** 19 / 256 * np.cos(np.radians(35.3))}
G = {}


def grad(im, s):
    g = cv2.GaussianBlur(im.astype(np.float32).mean(2) if im.ndim == 3 else im, (0, 0), s)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def init(kind, cap):
    G['g'] = grids.load_sample(7855); G['c'] = chips.Chips(kind, cap); G['kind'], G['cap'] = kind, cap
    if kind == 'esri':
        G['ref'] = chips.Chips('act', '2024-11')
        f = f'{C.WORK}/features/esri_offsets.npz'
        if os.path.exists(f):
            G['off'] = np.load(f)['offset'][:, CAPS['esri'].index(cap)]


def match(i):
    """41 x 41 surface of normalised correlation between the Esri chip and the aerial chip drawn in the same frame."""
    e, a = G['c'], G['ref']
    if e.state[i] != 1 or a.state[i] != 1:
        return np.zeros((41, 41), np.float32)
    from pyproj import Transformer
    if 'tf' not in G:
        G['tf'] = Transformer.from_crs(4326, 7855, always_xy=True)
    uv = np.float64([[20, 20], [148, 20], [20, 148]]); p = uv + [e.x0[i], e.y0[i]]; n = 2 ** 19 * 256
    lon = p[:, 0] / n * 360 - 180; lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * p[:, 1] / n))))
    q = chips.to_pixels('act', np.c_[G['tf'].transform(lon, lat)]) - [a.x0[i], a.y0[i]]
    M = cv2.getAffineTransform(np.float32(uv - 20), np.float32(q))
    t = cv2.warpAffine(cv2.GaussianBlur(a.image(i).astype(np.float32).mean(2), (0, 0), 1.6), M, (128, 128), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
    return np.nan_to_num(cv2.matchTemplate(grad(e.image(i), 1.).astype(np.float32), grad(t, 1.).astype(np.float32), cv2.TM_CCOEFF_NORMED))


def register():
    s = grids.load_sample(7855); xy = np.c_[s.ux, s.uy]; d = pd.read_parquet(f'{C.WORK}/labels/esri_captures.parquet')
    off = np.zeros((len(s), len(WB), 2), np.float32); peak = np.zeros((len(s), len(WB)), np.float32); filled = np.zeros(len(WB), int)
    for k, cap in enumerate(WB):
        with ProcessPoolExecutor(NW, initializer=init, initargs=('esri', cap)) as ex:
            S = np.stack(list(ex.map(match, range(len(s)), chunksize=100)))
        date = d[d.release == cap].sort_values('row').SRC_DATE.fillna(0).values
        for v in np.unique(date):
            m = np.nonzero(date == v)[0]; _, nb = cKDTree(xy[m]).query(xy[m], k=min(40, len(m)))
            nb = nb.reshape(len(m), -1)
            for j, i in enumerate(m):
                Q = S[m[nb[j]]].mean(0); r, c = np.unravel_index(Q.argmax(), Q.shape); peak[i, k] = Q.max()
                off[i, k] = c - 20, r - 20
            edge = m[np.abs(off[m, k]).max(1) == 20]; good = np.setdiff1d(m, edge)          # no peak inside the search window: median of the nearest crowns with one
            if len(edge) and len(good):
                nb = cKDTree(xy[good]).query(xy[edge], k=min(40, len(good)))[1].reshape(len(edge), -1); off[edge, k] = np.median(off[good[nb], k], 1)
            filled[k] += len(edge)
        m = np.hypot(*off[:, k].T) * MPP['esri']
        print(cap, 'median offset m', (np.median(off[:, k], 0) * MPP['esri']).round(2).tolist(), 'length p50 p90 max', np.percentile(m, [50, 90, 100]).round(2).tolist(),
              'peak', np.median(peak[:, k]).round(3), 'taken from neighbours', filled[k], flush=True)
    np.savez_compressed(f'{C.WORK}/features/esri_offsets.npz', offset=off, peak=peak, filled=filled, captures=list(WB))


def crown_mask(i):
    c = G['c']; o = G['off'][i] if 'off' in G else (0, 0)
    return chips.mask(c.polygon(i, G['g'].geometry[i]), c.size, o)


def stats(i):
    c = G['c']; nt = 17
    if c.state[i] != 1:
        return np.full(3, np.nan), np.full(nt, np.nan), np.full((2, 3), np.nan)
    im = c.image(i).astype(np.float32); m = crown_mask(i)
    if m.sum() < 50:
        return np.full(3, np.nan), np.full(nt, np.nan), np.full((2, 3), np.nan)
    v = im[m]; mean = v.mean(0); g = im.mean(2); gm = g[m]; tot = v.sum(1) + 1e-3
    tex = [*v.std(0), *np.percentile(gm, [10, 50, 90]), *(np.std(v / tot[:, None], 0)), grad(im, .7)[m].mean()]
    base = .15 if G['kind'] == 'act' else .3; prev = cv2.GaussianBlur(g, (0, 0), base / 2 / MPP[G['kind']])
    for k in range(1, 7):                                             # contrast in bands of increasing size, m
        cur = cv2.GaussianBlur(g, (0, 0), base * 1.7 ** k / 2 / MPP[G['kind']]); tex.append((prev - cur)[m].std()); prev = cur
    tex.append((gm < .5 * np.median(gm)).mean())                      # share of deep shade inside the crown
    co = np.full((2, 3), np.nan)
    if G['kind'] == 'act':                                             # cells of the EPSG:7855 lattice, the image averaged in linear order
        X = 657000. + (c.x0[i] + np.arange(c.size) + .5) * RES; Y = 6113000. - (c.y0[i] + np.arange(c.size) + .5) * RES
        for q, r in enumerate((3, 10)):
            a, b = (X // r).astype(int), (Y // r).astype(int); a -= a.min(); b -= b.min(); id_ = (b[:, None] * (a.max() + 1) + a[None]).ravel()
            n = np.bincount(id_); area = np.bincount(id_, m.ravel(), len(n))
            co[q] = [np.sum(area * np.bincount(id_, im[..., z].ravel()) / n) / area.sum() for z in range(3)]
    return mean, np.array(tex), co


def features(kind):
    n = len(grids.load_sample()); M, T, Q = [], [], []
    for cap in CAPS[kind]:
        with ProcessPoolExecutor(NW, initializer=init, initargs=(kind, cap)) as ex:
            r = list(ex.map(stats, range(n), chunksize=100))
        M.append(np.stack([x[0] for x in r])); T.append(np.stack([x[1] for x in r])); Q.append(np.stack([x[2] for x in r]))
        print(kind, cap, 'missing', np.isnan(M[-1][:, 0]).mean().round(4), flush=True)
    d = dict(mean=np.stack(M, 1).astype(np.float32), tex=np.stack(T, 1).astype(np.float32), captures=CAPS[kind])
    if kind == 'act':
        q = np.stack(Q, 1).astype(np.float32); d.update(mean_3m=q[:, :, 0], mean_10m=q[:, :, 1])
    np.savez_compressed(f'{C.WORK}/features/{kind}_crown.npz', **d)


def window(i):
    c = G['c']; size = 224 if G['kind'] == 'act' else 112
    if c.state[i] != 1:
        return np.zeros((size, size, 3), np.uint8), np.zeros((size, size), bool)
    w = 24. / MPP[G['kind']]; o = G['off'][i] if 'off' in G else (0, 0); p = c.polygon(i, G['g'].geometry[i]); f = size / w
    cen = np.array([c.size / 2 + o[0], c.size / 2 + o[1]]); M = np.float32([[f, 0, size / 2 - f * cen[0]], [0, f, size / 2 - f * cen[1]]])
    im = c.image(i)
    if G['kind'] == 'act':
        im = cv2.GaussianBlur(im, (0, 0), .6)
    a = cv2.warpAffine(im, M, (size, size), flags=cv2.INTER_LINEAR if G['kind'] == 'act' else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    return a, chips.mask((p + o - cen) * f + size / 2, size)


def tensors(kind):
    n = len(grids.load_sample()); size = 224 if kind == 'act' else 112; D = len(CAPS[kind])
    A = np.lib.format.open_memmap(f'{C.WORK}/chips/{kind}_win.npy', 'w+', np.uint8, (n, D, size, size, 3))
    B = np.lib.format.open_memmap(f'{C.WORK}/chips/{kind}_mask.npy', 'w+', np.uint8, (n, D, size, size // 8))
    ok = np.zeros((n, D), bool)
    for k, cap in enumerate(CAPS[kind]):
        with ProcessPoolExecutor(NW, initializer=init, initargs=(kind, cap)) as ex:
            for i, (a, m) in enumerate(ex.map(window, range(n), chunksize=50)):
                A[i, k], B[i, k], ok[i, k] = a, np.packbits(m, 1), a.any()
        print(kind, cap, 'windows', ok[:, k].mean().round(4), flush=True)
    A.flush(); B.flush(); np.save(f'{C.WORK}/chips/{kind}_ok.npy', ok)


if __name__ == '__main__':                                            # steps in order: register, features:act, tensors:esri ...
    for a in sys.argv[1:]:
        q, *k = a.split(':'); {'register': register, 'features': features, 'tensors': tensors}[q](*k)
