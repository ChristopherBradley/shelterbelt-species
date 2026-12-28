"""Step 3: windows of the named crowns as JPEG stores.
    b3_windows.py old            the paper's 20,135 crowns (24 m, 224 px, from act_win.npy): to test the network before the tiles are here
    b3_windows.py new [caps]     every named crown, 27.4 m at 256 px, from the raw tiles
win/<set>/<survey>.bin, masks.npy (packed bits), meta.json (metres, px, rows of labels/named.parquet)"""
import collections, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np, pandas as pd
import store
O = '/scratch/xe2/cb8590/act_species_paper'; W = '/scratch/xe2/cb8590/act_species_big'; RES, T, NW = 0.0746455354119, 512, int(os.environ.get('PBS_NCPUS', 8))
CAPS = ['2024-02', '2024-09', '2024-11', '2025-03', '2025-05', '2025-08', '2025-12']; PX, METRES, Q = 256, 24. * 256 / 224, 95; G = {}


class Cutter:
    """A window of any size from the tile store of one survey, the picture smoothed as in the paper (0.6 px) before it is made smaller."""
    def __init__(self, cap, keep=400):
        import h5py
        self.h = h5py.File(f'{W}/tiles/{cap}.h5', 'r'); s = self.h['state'][:] == 1; self.i = {(int(a), int(b)): k for k, (a, b, c) in enumerate(zip(self.h['x'][:], self.h['y'][:], s)) if c}; self.c = collections.OrderedDict(); self.keep = keep

    def tile(self, x, y):
        k = (x, y)
        if k in self.c:
            self.c.move_to_end(k); return self.c[k]
        j = self.i.get(k); a = None if j is None else cv2.imdecode(self.h['jpg'][j], cv2.IMREAD_COLOR); self.c[k] = a
        if len(self.c) > self.keep:
            self.c.popitem(last=False)
        return a

    def cut(self, X, Y, metres=METRES, px=PX):
        cx, cy = (X - 657000.) / RES, (6113000. - Y) / RES; w = metres / RES; x0, y0 = int(cx - w / 2) - 3, int(cy - w / 2) - 3; n = int(w) + 8; a = np.zeros((n, n, 3), np.uint8); f = px / w
        for tx in range(x0 // T, (x0 + n - 1) // T + 1):
            for ty in range(y0 // T, (y0 + n - 1) // T + 1):
                t = self.tile(tx, ty)
                if t is not None:
                    u0, v0, u1, v1 = max(x0, tx * T), max(y0, ty * T), min(x0 + n, tx * T + T), min(y0 + n, ty * T + T); a[v0 - y0:v1 - y0, u0 - x0:u1 - x0] = t[v0 - ty * T:v1 - ty * T, u0 - tx * T:u1 - tx * T]
        ok = a.any(2).mean() > .6; a = cv2.GaussianBlur(a, (0, 0), .6); return cv2.warpAffine(a, np.float32([[f, 0, px / 2 - f * (cx - x0)], [0, f, px / 2 - f * (cy - y0)]]), (px, px), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), ok


def mask(geom, X, Y, metres=METRES, px=PX):
    g = max(geom.geoms, key=lambda p: p.area) if geom.geom_type == 'MultiPolygon' else geom; c = np.asarray(g.exterior.coords)[:, :2]; f = px / metres; m = np.zeros((px, px), np.uint8)
    cv2.fillPoly(m, [np.int32(np.round(np.c_[(c[:, 0] - X) * f + px / 2, (Y - c[:, 1]) * f + px / 2] * 16))], 1, shift=4); return m


def enc(bgr):
    return cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, Q])[1].tobytes()


def init(cap):
    G['c'] = Cutter(cap)


def one(a):
    im, ok = G['c'].cut(*a); return enc(im) if ok else b''


def old_one(a):
    i, d = a
    if 'A' not in G:
        G['A'] = np.load(f'{O}/chips/act_win.npy', mmap_mode='r')
    return enc(G['A'][i, d][..., ::-1])


if __name__ == '__main__':
    mode = sys.argv[1]; D = f'{W}/win/{mode}'; os.makedirs(D, exist_ok=True); g = pd.read_parquet(f'{W}/labels/named.parquet'); t0 = time.time()
    if mode == 'old':
        r = g[g.paper_row >= 0].sort_values('paper_row').row.values; ok = np.load(f'{O}/chips/act_ok.npy'); assert len(r) == len(ok)
        M = np.load(f'{O}/chips/act_mask.npy', mmap_mode='r'); first = ok.argmax(1); np.save(f'{D}/masks.npy', np.stack([M[i, first[i]] for i in range(len(r))])); meta = dict(metres=24., px=224)
        for d, cap in enumerate(CAPS):
            with ProcessPoolExecutor(NW) as ex:
                off = store.write(f'{D}/{cap}', (b if ok[i, d] else b'' for i, b in enumerate(ex.map(old_one, ((i, d) for i in range(len(r))), chunksize=64))), len(r))
            print(cap, f'{off[-1] / 1e9:.1f} GB', f'{time.time() - t0:.0f} s', flush=True)
    else:
        import geopandas as gpd
        q = gpd.read_file(f'{W}/labels/named.gpkg'); assert (q.row.values == g.row.values).all(); r = g.row.values; o = np.lexsort((g.x // 38, g.y // 38)); back = np.argsort(o); meta = dict(metres=METRES, px=PX)
        np.save(f'{D}/masks.npy', np.stack([np.packbits(mask(a, x, y), 1) for a, x, y in zip(q.geometry, g.x, g.y)]))
        for cap in sys.argv[2:] or CAPS:
            if os.path.exists(f'{D}/{cap}_off.npy'):
                continue
            with ProcessPoolExecutor(NW, initializer=init, initargs=(cap,)) as ex:
                L = list(ex.map(one, zip(g.x.values[o], g.y.values[o]), chunksize=256))
            off = store.write(f'{D}/{cap}', (L[i] for i in back), len(r)); print(cap, 'windows', round(np.mean(np.diff(off) > 0), 4), f'{off[-1] / 1e9:.1f} GB', f'{time.time() - t0:.0f} s', flush=True)
    json.dump(dict(**meta, rows=r.tolist(), caps=CAPS), open(f'{D}/meta.json', 'w')); print('DONE', mode, len(r))
