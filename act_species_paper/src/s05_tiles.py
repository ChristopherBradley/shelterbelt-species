"""Step 5: crown chips from the two high-resolution archives, packed into one HDF5 file per capture.

act   ACT Government aerial captures of 2024-2025: hosted tile caches, EPSG:7855, 512 px JPEG tiles, 0.0746 m.
esri  Esri World Imagery Wayback: eight releases whose imagery over Canberra was captured by satellite between 2018 and
      2025, zoom 19 (0.24 m on the ground), Web Mercator, 256 px JPEG tiles.
Each chip is centred on the crown centroid in the archive's own pixel grid (no resampling) and stored as JPEG bytes, with
the pixel coordinates of its corner so that crown polygons can be drawn in the same frame. A chip with a missing tile is
left empty. Tiles are fetched in spatial order and reused between neighbouring crowns; nothing but the chips is kept.
Usage: s05_tiles.py act|esri [capture ...] [--limit N] [--threads T]      (login node smoke test or copyq)
"""
import argparse
import io
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import requests
from PIL import Image

import config as C
import grids

RES = 0.0746455354119
ACT_URL = 'https://tiles.arcgis.com/tiles/E5n4f1VY84i0xSjy/arcgis/rest/services/{s}/MapServer/tile/13/{y}/{x}'
WB_URL = 'https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/{s}/19/{y}/{x}'
# Wayback release number for each release date used (capture dates differ by place; see s06_wayback_dates.py)
WB = {'2018-10-17': 18820, '2020-03-23': 16062, '2020-10-14': 119, '2022-03-16': 10321, '2022-06-08': 44710,
      '2023-05-03': 46399, '2024-05-09': 52930, '2026-04-30': 49059}
SPEC = {'act': dict(tile=512, size=448, url=ACT_URL), 'esri': dict(tile=256, size=168, url=WB_URL)}
_loc = threading.local()


def pixel_xy(kind, gdf7855):
    """Global pixel coordinates (float x, y) of points for an archive."""
    p = gdf7855.geometry.centroid
    if kind == 'act':
        return (p.x.values - 657000.) / RES, (6113000. - p.y.values) / RES
    q = p.to_crs(4326); n = 2 ** 19 * 256
    lat = np.radians(q.y.values)
    return (q.x.values + 180) / 360 * n, (1 - np.log(np.tan(lat) + 1 / np.cos(lat)) / math.pi) / 2 * n


def get(url, tries=5):
    if not hasattr(_loc, 's'):
        _loc.s = requests.Session(); _loc.s.headers['User-Agent'] = C.UA
    for k in range(tries):
        try:
            r = _loc.s.get(url, timeout=60)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 ** k)
    return 'error'


def fetch(kind, service, key):
    b = get(SPEC[kind]['url'].format(s=service, x=key[0], y=key[1]))
    if b is None or b == 'error':
        return key, b
    try:
        im = Image.open(io.BytesIO(b))
        a = np.asarray(im.convert('RGBA'))
        return key, None if (a[..., 3] == 0).mean() > .02 else a[..., :3]
    except Exception:
        return key, 'error'


def run(kind, cap, service, limit, threads):
    sp = SPEC[kind]; T, S = sp['tile'], sp['size']
    g = grids.load_sample(7855); px, py = pixel_xy(kind, g)
    x0 = np.round(px - S / 2).astype(np.int64); y0 = np.round(py - S / 2).astype(np.int64)
    ty = (py // (T * 4)).astype(int); tx = (px // (T * 4)).astype(int)
    order = np.lexsort((np.where(ty % 2, -tx, tx), ty))               # snake through 4 x 4 tile cells so tiles are reused
    if limit:
        order = order[:limit]
    out = f'{C.WORK}/chips/{kind}_{cap}.h5'
    with h5py.File(out, 'a') as h:
        if 'jpg' not in h:
            h.create_dataset('jpg', (len(g),), dtype=h5py.vlen_dtype(np.uint8)); h.create_dataset('state', data=np.zeros(len(g), np.int8))
            h['x0'], h['y0'] = x0, y0; h.attrs.update(kind=kind, capture=cap, service=str(service), size=S)
        st = h['state'][:]; todo = order[st[order] == 0]; cache = {}; nt = 0; t0 = time.time(); miss = err = 0
        print(kind, cap, len(todo), 'chips to do', flush=True)
        with ThreadPoolExecutor(threads) as ex:
            for b in range(0, len(todo), 200):
                part = todo[b:b + 200]
                need = {i: [(x, y) for x in range(x0[i] // T, (x0[i] + S - 1) // T + 1) for y in range(y0[i] // T, (y0[i] + S - 1) // T + 1)] for i in part}
                keys = {k for v in need.values() for k in v}
                cache = {k: v for k, v in cache.items() if k in keys}
                new = [k for k in keys if k not in cache]; nt += len(new)
                cache.update(ex.map(lambda k: fetch(kind, service, k), new))
                for i in part:
                    im = np.zeros((S, S, 3), np.uint8); ok = 1
                    for (x, y) in need[i]:
                        t = cache[(x, y)]
                        if t is None:
                            ok = 2; break                               # no imagery here in this capture
                        if isinstance(t, str):
                            ok = 0; break                               # network error: left for a rerun
                        r0, c0 = y * T - y0[i], x * T - x0[i]
                        a, b2 = max(r0, 0), max(c0, 0); e, f = min(r0 + T, S), min(c0 + T, S)
                        im[a:e, b2:f] = t[a - r0:e - r0, b2 - c0:f - c0]
                    if ok == 1:
                        o = io.BytesIO(); Image.fromarray(im).save(o, 'JPEG', quality=90, subsampling=0)
                        h['jpg'][i] = np.frombuffer(o.getvalue(), np.uint8)
                    miss += ok == 2; err += ok == 0; h['state'][i] = ok
                if b // 200 % 10 == 0:
                    print(f'  {b + len(part)}/{len(todo)} chips, {nt} tiles, {nt / (time.time() - t0):.0f} tiles/s, no imagery {miss}, errors {err}', flush=True)
                h.flush()
        s = h['state'][:]
        print(f'DONE {kind} {cap}: ok {(s == 1).sum()}, no imagery {(s == 2).sum()}, not done {(s == 0).sum()}, {nt} tiles, {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['act', 'esri']); ap.add_argument('captures', nargs='*')
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--threads', type=int, default=12)
    a = ap.parse_args(); src = C.ACT_SERVICES if a.kind == 'act' else WB
    os.makedirs(f'{C.WORK}/chips', exist_ok=True)
    for c in a.captures or src:
        run(a.kind, c, src[c], a.limit, a.threads)
