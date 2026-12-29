"""Melbourne test, step 3: the 27.4 m window (256 px) and mask of every tree outline from one picture, stored as for the ACT trees.  PBS, some minutes.
    m3_windows.py 2018-05|2019-02|2020-05      -> melbourne_trees/win/<picture>.bin, _off.npy, masks.npy, look_<picture>.jpg (24 trees with outline and name)"""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np, pandas as pd, rasterio, shapely
from pyproj import Transformer
from rasterio.windows import Window
sys.path.insert(0, '/home/147/cb8590/Projects/shelterbelt-species/act_species_big/src')
import store                                                          # noqa: E402
from b3_windows import METRES, PX, enc, mask                          # noqa: E402
W = '/scratch/xe2/cb8590/melbourne_trees'; G = {}; PIC = {'2018-05': 'p2018.vrt', '2019-02': 'raw/p2019.tif', '2020-05': 'p2020.vrt'}; EPSG = {'2020-05': 7855}      # the others are in MGA55 on GDA94, like the outlines


def one(a):
    x, y, pic = a
    if 'r' not in G:
        G['r'] = rasterio.open(f'{W}/{PIC[pic]}')
    r = G['r']; res = r.transform.a; cx, cy = ~r.transform * (x, y); n = int(METRES / res) + 8; x0, y0 = int(cx) - n // 2, int(cy) - n // 2; m = r.read(window=Window(x0, y0, n, n), boundless=True).transpose(1, 2, 0)[..., ::-1]; f = PX * res / METRES
    if (m.max(2) > 0).mean() < .95 or (m.min(2) > 252).mean() > .4:                             # outside the picture: black, or plain white in 2019
        return b''
    return enc(cv2.warpAffine(m, np.float32([[f, 0, PX / 2 - f * (cx - x0)], [0, f, PX / 2 - f * (cy - y0)]]), (PX, PX), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))


if __name__ == '__main__':
    t = time.time(); pic = sys.argv[1]; o = pd.read_parquet(f'{W}/crowns.parquet'); os.makedirs(f'{W}/win', exist_ok=True); g = shapely.from_wkb(o.wkb.values); M = np.stack([mask(q, x, y) for q, x, y in zip(g, o.x, o.y)]); np.save(f'{W}/win/masks.npy', np.stack([np.packbits(m, 1) for m in M]))
    X, Y = Transformer.from_crs(28355, EPSG.get(pic, 28355), always_xy=True).transform(o.x.values, o.y.values)
    with ProcessPoolExecutor(int(os.environ.get('PBS_NCPUS', 4))) as ex:
        off = store.write(f'{W}/win/{pic}', ex.map(one, zip(X, Y, [pic] * len(o)), chunksize=64), len(o))
    print(len(o), 'trees, with a picture', round(float((np.diff(off) > 0).mean()), 4), f'{off[-1] / 1e9:.1f} GB {time.time() - t:.0f} s'); S = store.Store(f'{W}/win/{pic}'); T = []
    for i in o[(o.kind != '') & (np.diff(off) > 0)].sample(24, random_state=2).index:
        a = S.get(i)[..., ::-1].copy(); b = a.copy(); cv2.drawContours(b, cv2.findContours(M[i], 0, 2)[0], -1, (0, 255, 255), 1); q = o.loc[i]; f = PX / METRES; cv2.circle(b, (int((q.tx - q.x) * f + PX / 2), int((q.y - q.ty) * f + PX / 2)), 3, (0, 0, 255), -1); z = np.hstack([a, b])
        for c, w in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(z, q['name'], (4, 14), 0, .45, c, w)
        T.append(z)
    cv2.imwrite(f'{W}/win/look_{pic}.jpg', np.vstack([np.hstack(T[i:i + 4]) for i in range(0, 24, 4)]))
