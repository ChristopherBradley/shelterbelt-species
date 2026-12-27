"""Per-tile and ACT-wide summary of the tracked trees: counts, consistency, height change, crown cover per survey."""
import glob, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import pyogrio

E = ['2015', '2020', '2025']
BINS = np.arange(-40, 40.01, 0.05)
cols = ['n_det', 'n_present'] + [f'{p}_{e}' for e in E for p in ('present', 'nodata', 'h', 'area')] + ['dh_2015_2020', 'dh_2020_2025']


def one(f):
    stub = os.path.basename(f).replace('_trees.gpkg', '')
    e0, n0 = map(int, stub.split('_'))
    t = pyogrio.read_dataframe(f, layer='trees', columns=cols, read_geometry=False)
    r = dict(e=e0, n=n0, trees=len(t))
    if not len(t):
        return r, np.zeros((2, len(BINS) - 1))
    hmax = t[[f'h_{e}' for e in E]].max(axis=1)
    big = hmax >= 5
    full = ~t[[f'nodata_{e}' for e in E]].any(axis=1)
    all3 = t.n_present == 3
    r.update(ge5=int(big.sum()), ge5_full=int((big & full).sum()), all3_ge5=int((all3 & big & full).sum()),
             det3_ge5=int(((t.n_det == 3) & big & full).sum()),
             nodata2015=round(t.nodata_2015.mean(), 3),
             only2015=int((t.present_2015 & ~t.present_2020 & ~t.present_2025 & full & big).sum()),
             only2025=int((~t.present_2015 & ~t.present_2020 & t.present_2025 & full & big).sum()))
    for e in E:
        r[f'cover_{e}'] = round(t[f'area_{e}'].sum() / 1e6, 4)
    for k in ('dh_2015_2020', 'dh_2020_2025'):
        d = t[k][all3 & big]
        r[f'{k}_med'] = round(d.median(), 2) if len(d) else np.nan
        r[f'{k}_gt3'] = int((d.abs() > 3).sum())
        r[f'{k}_n'] = len(d)
    hist = np.stack([np.histogram(t[k][all3 & big].dropna().clip(-39.99, 39.99), BINS)[0] for k in ('dh_2015_2020', 'dh_2020_2025')])
    return r, hist


def hist_median(h):
    c = np.cumsum(h)
    return BINS[np.searchsorted(c, c[-1] / 2)] + 0.025


if __name__ == '__main__':
    base = sys.argv[1]
    files = sorted(glob.glob(f'{base}/trees/*_trees.gpkg'))
    with ProcessPoolExecutor(int(os.environ.get('WORKERS', 24))) as ex:
        res = list(ex.map(one, files, chunksize=8))
    tiles = pd.DataFrame([r for r, _ in res])
    hist = sum(h for _, h in res)
    tiles.to_csv(f'{base}/ACT_tile_summary.csv', index=False)
    s = tiles.sum(numeric_only=True)
    print(f'tiles {len(tiles)}  trees {int(s.trees):,}  trees >=5 m {int(s.ge5):,}')
    print(f'of trees >=5 m where all three surveys have data ({int(s.ge5_full):,}): '
          f'{s.all3_ge5 / s.ge5_full:.1%} have a crown in all three, {s.det3_ge5 / s.ge5_full:.1%} a detected top in all three')
    print(f'only in 2015: {int(s.only2015):,}  only in 2025: {int(s.only2025):,}')
    for i, k in enumerate(('dh_2015_2020', 'dh_2020_2025')):
        print(f'{k}: median {hist_median(hist[i]):+.2f} m over {int(hist[i].sum()):,} trees, |dh|>3 m {s[k + "_gt3"] / s[k + "_n"]:.1%}')
    for e in E:
        print(f'crown cover {e}: {s["cover_" + e]:.1f} km2')
