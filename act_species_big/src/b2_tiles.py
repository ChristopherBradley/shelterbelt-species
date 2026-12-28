"""Step 2: the raw 512 px JPEG tiles of the seven ACT aerial surveys of 2024-2025, one HDF5 file per survey.  copyq (internet).
    b2_tiles.py 2025-05 2024-09 ... [--threads 12] [--limit N]      restartable; state 1 = stored, 2 = no image there, 0 = still to do"""
import argparse, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import h5py, numpy as np, requests
sys.path.insert(0, '/home/147/cb8590/Projects/shelterbelt-species/act_species_paper/src')
import config as C                                       # noqa: E402
W = '/scratch/xe2/cb8590/act_species_big'; URL = 'https://tiles.arcgis.com/tiles/E5n4f1VY84i0xSjy/arcgis/rest/services/{s}/MapServer/tile/13/{y}/{x}'; L = threading.local()


def get(a):
    s, x, y = a
    if not hasattr(L, 's'):
        L.s = requests.Session(); L.s.headers['User-Agent'] = C.UA
    for k in range(6):
        try:
            r = L.s.get(URL.format(s=s, x=x, y=y), timeout=60)
            if r.status_code == 200 and len(r.content) > 100:
                return r.content
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 ** k)
    return 0


ap = argparse.ArgumentParser(); ap.add_argument('caps', nargs='+'); ap.add_argument('--threads', type=int, default=12); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args(); os.makedirs(f'{W}/tiles', exist_ok=True); z = np.load(f'{W}/labels/tiles.npz'); x, y = z['x'], z['y']; bad = 0
for cap in a.caps:
    with h5py.File(f'{W}/tiles/{cap}.h5', 'a') as h, ThreadPoolExecutor(a.threads) as ex:
        if 'jpg' not in h:
            h.create_dataset('jpg', (len(x),), dtype=h5py.vlen_dtype(np.uint8)); h['x'], h['y'] = x, y; h.create_dataset('state', data=np.zeros(len(x), np.int8)); h.attrs['service'] = C.ACT_SERVICES[cap]
        assert (h['x'][:] == x).all() and (h['y'][:] == y).all()
        todo = np.flatnonzero(h['state'][:] == 0); todo = todo[:a.limit] if a.limit else todo; t0 = time.time(); nb = 0; print(cap, len(todo), 'tiles to do', flush=True)
        for i in range(0, len(todo), 600):
            j = todo[i:i + 600]; r = list(ex.map(get, [(C.ACT_SERVICES[cap], x[k], y[k]) for k in j])); st = np.array([1 if isinstance(v, bytes) else 2 if v is None else 0 for v in r], np.int8)
            for k, v in zip(j, r):
                if isinstance(v, bytes):
                    h['jpg'][k] = np.frombuffer(v, np.uint8); nb += len(v)
            h['state'][j] = st; h.flush()
            if i // 600 % 10 == 0:
                print(f'  {i + len(j)}/{len(todo)}  {(i + len(j)) / (time.time() - t0):.0f} tiles/s  {nb / 1e9:.1f} GB  errors {(st == 0).sum()}', flush=True)
            if (st == 0).mean() > .5:
                print('too many errors: stopping so the server is left alone', flush=True); sys.exit(1)
        s = h['state'][:]; bad += int((s == 0).sum()); print(f'DONE {cap}: stored {(s == 1).sum()}, no image {(s == 2).sum()}, not done {(s == 0).sum()}, {nb / 1e9:.1f} GB, {(time.time() - t0) / 60:.0f} min', flush=True)
sys.exit(1 if bad and not a.limit else 0)
