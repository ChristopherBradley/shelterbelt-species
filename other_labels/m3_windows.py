"""Melbourne test, step 3: the 27.4 m window (256 px) and mask of every tree outline from the May 2018 picture, stored as for the ACT trees.  PBS, some minutes.
    m3_windows.py      -> melbourne_trees/win/2018-05.bin, _off.npy, masks.npy, look.jpg (24 trees with outline and name)"""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np, pandas as pd, rasterio, shapely
from rasterio.windows import from_bounds
sys.path.insert(0, '/home/147/cb8590/Projects/shelterbelt-species/act_species_big/src')
import store                                                          # noqa: E402
from b3_windows import METRES, PX, enc, mask                          # noqa: E402
W = '/scratch/xe2/cb8590/melbourne_trees'; G = {}


def one(a):
    x, y = a
    if 'r' not in G:
        G['r'] = rasterio.open(f'{W}/p2018.vrt')
    r = G['r']; h = METRES / 2 + .5; w = from_bounds(x - h, y - h, x + h, y + h, r.transform); w = w.round_offsets('floor').round_lengths('ceil'); m = r.read(window=w, boundless=True).transpose(1, 2, 0)[..., ::-1]; f = PX * .1 / METRES
    if (m.max(2) > 0).mean() < .95:
        return b''
    cx, cy = ~r.transform * (x, y); return enc(cv2.warpAffine(m, np.float32([[f, 0, PX / 2 - f * (cx - w.col_off)], [0, f, PX / 2 - f * (cy - w.row_off)]]), (PX, PX), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))


if __name__ == '__main__':
    t = time.time(); o = pd.read_parquet(f'{W}/crowns.parquet'); os.makedirs(f'{W}/win', exist_ok=True); g = shapely.from_wkb(o.wkb.values); M = np.stack([mask(q, x, y) for q, x, y in zip(g, o.x, o.y)]); np.save(f'{W}/win/masks.npy', np.stack([np.packbits(m, 1) for m in M]))
    with ProcessPoolExecutor(int(os.environ.get('PBS_NCPUS', 4))) as ex:
        off = store.write(f'{W}/win/2018-05', ex.map(one, zip(o.x.values, o.y.values), chunksize=64), len(o))
    print(len(o), 'trees, with a picture', round(float((np.diff(off) > 0).mean()), 4), f'{off[-1] / 1e9:.1f} GB {time.time() - t:.0f} s'); S = store.Store(f'{W}/win/2018-05'); T = []
    for i in o[(o.kind != '') & (np.diff(off) > 0)].sample(24, random_state=2).index:
        a = S.get(i)[..., ::-1].copy(); b = a.copy(); cv2.drawContours(b, cv2.findContours(M[i], 0, 2)[0], -1, (0, 255, 255), 1); q = o.loc[i]; f = PX / METRES; cv2.circle(b, (int((q.tx - q.x) * f + PX / 2), int((q.y - q.ty) * f + PX / 2)), 3, (0, 0, 255), -1); z = np.hstack([a, b])
        for c, w in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(z, q['name'], (4, 14), 0, .45, c, w)
        T.append(z)
    cv2.imwrite(f'{W}/win/look.jpg', np.vstack([np.hstack(T[i:i + 4]) for i in range(0, 24, 4)]))
