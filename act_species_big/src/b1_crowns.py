"""Bigger ACT tree species model, step 1: every usable named crown, the folds of the paper, and the list of image tiles.  (28 Dec 2026)

labels/named.parquet  all crowns with one register name at species level and canopy in 2020 and 2025 (no cap per class), with
    cls       the 24 classes of the paper ('' for other species), species as in s02_sample.species_class
    fold      the fold of its 2 km block in the paper; blocks the paper did not use go to the fold with the fewest crowns. dist6: held-out district
    paper_row row in the paper's sample (-1 if it was not in it), so scores can be compared on the same crowns
    checked   the leaf habit of the name fits the summer minus winter NDVI of the crown (rasters of s02c, threshold on the same visual calls)
labels/predict.parquet  the 2025 suburb crowns to label (at least 5 m tall and 12 m2), from the shared crown file
labels/tiles.npz        the 512 px tiles of the ACTmapi tile caches that any of those 24 m windows touches
Reads the paper's files and writes only to the new folder."""
import json, os, sys
import geopandas as gpd, numpy as np, pandas as pd
from rasterio import features
from rasterio.transform import from_origin
O = '/scratch/xe2/cb8590/act_species_paper'; W = '/scratch/xe2/cb8590/act_species_big'; sys.path.insert(0, '/home/147/cb8590/Projects/shelterbelt-species/act_species_paper/src'); os.environ['ASP_WORK'] = O
import config as C                                       # noqa: E402
from s02_sample import species_class                     # noqa: E402
from s02b_name_quality import best_threshold             # noqa: E402
from s02c_area_reliability import DEC, EVE               # noqa: E402
RES, T, HALF = 0.0746455354119, 512, 176                 # half a 24 m window is 161 px; a few more for turning and shifting
os.makedirs(f'{W}/labels', exist_ok=True)

g = gpd.read_file(f'{O}/labels/crowns_all.gpkg'); n0 = len(g); gu = g.to_crs(32755)
amp = np.full(len(g), np.nan)
for s in C.PS_SITE_BOX:
    z = np.load(f'{O}/cache/amp_{s}.npz'); A = z['amp']; x0, y0, x1, y1 = z['box']
    ids = features.rasterize(((q, i + 1) for i, q in enumerate(gu.geometry)), out_shape=A.shape, transform=from_origin(x0, y1, 3, 3), dtype='int32'); m = (ids > 0) & np.isfinite(A)
    n = np.bincount(ids[m], minlength=len(g) + 1)[1:]; v = np.bincount(ids[m], A[m], len(g) + 1)[1:] / np.maximum(n, 1); amp = np.where(np.isnan(amp) & (n >= 5), v, amp)
g['amp'] = amp; p = pd.read_parquet(f'{O}/labels/sample.parquet'); q = pd.read_parquet(f'{O}/labels/name_quality.parquet')
pos = pd.Series(np.arange(len(g)), index=g.crownID).reindex(p.crownID).values.astype(int); k = pd.read_csv(f'{O}/labels/check_key.csv'); r = pd.read_csv('/home/147/cb8590/Projects/shelterbelt-species/act_species_paper/results/label_check_calls.csv')
k['call'] = [x for c in r.calls for x in c.split()]; k = k[k.call != 'X']; t = best_threshold(np.nan_to_num(amp[pos][k.row]), (k.call == 'D').values)
g['species'] = g.sp_list.map(species_class); g = g[g.species.notna()]; n1 = len(g)
g = g[(g.canopy2020 >= .6) & (g.canopy2025 >= .6) & (g.top2020 >= 5) & (g.top2025 >= 5) & (g.seen2020 > .9) & (g.seen2025 > .9) & (g.bot_purity >= .999)].reset_index(drop=True)
g['genus'] = g.species.str.split('_').str[0]; g['cls'] = np.where(g.species.isin(set(p.species)), g.species, ''); g['block'] = (g.ux // 2000).astype(int) * 10000 + (g.uy // 2000).astype(int)
g['dist6'] = g.district.replace({'Hall': 'Gungahlin', 'Majura': 'Canberra Central', 'Jerrabomberra': 'Canberra Central', 'Molonglo Valley': 'Weston Creek'})
f = p.drop_duplicates('block').set_index('block').fold; g['fold'] = g.block.map(f).fillna(-1).astype(int); size = g[g.fold >= 0].fold.value_counts().reindex(range(5), fill_value=0)
for b, c in g[g.fold < 0].block.value_counts().items():
    i = int(size.idxmin()); g.loc[g.block == b, 'fold'] = i; size[i] += c
hab = np.where(g.genus.isin(DEC), 1, np.where(g.genus.isin(EVE), 0, -1)); g['habit'] = hab; g['checked'] = np.where(hab >= 0, (g.amp > t).astype(int) == hab, True) & g.amp.notna()
g['paper_row'] = g.crownID.map(pd.Series(p.row.values, index=p.crownID)).fillna(-1).astype(int); g['row'] = np.arange(len(g)); c = g.geometry.centroid; g['x'], g['y'] = c.x, c.y
u = g[g.paper_row >= 0]; same = q.checked.values[u.paper_row]; print('usable named crowns', len(g), 'of', n1, 'named and', n0, '| in the 24 classes', (g.cls != '').sum(), '| checked', g.checked.sum(), '| threshold', round(t, 4), '| check agrees with the paper on', round((u.checked.values == same).mean(), 4), 'of its', len(u), 'crowns')
assert len(u) == len(p) and (u.fold.values == p.fold.values[u.paper_row]).all() and (u.dist6.values == p.dist6.values[u.paper_row]).all()
g.to_file(f'{W}/labels/named.gpkg', driver='GPKG'); pd.DataFrame(g.drop(columns='geometry')).to_parquet(f'{W}/labels/named.parquet')
n = g.groupby('species').agg(n=('row', 'size'), checked=('checked', 'sum'), blocks=('block', 'nunique'), habit=('habit', 'first')).sort_values('n', ascending=False); n.to_csv(f'{W}/labels/species.csv'); print(n.head(60).to_string())

a = gpd.read_file('/scratch/xe2/cb8590/act_tree_crowns_share/act_urban_tree_crowns_2020_2025.gpkg', layer='crowns_2025', where='height_m >= 5 AND area_m2 >= 12', engine='pyogrio'); c = a.geometry.centroid; a['x'], a['y'] = c.x, c.y
pd.DataFrame(a.drop(columns='geometry')).to_parquet(f'{W}/labels/predict.parquet'); print(len(a), 'suburb crowns to label')
X = np.r_[g.x, a.x]; Y = np.r_[g.y, a.y]; px, py = (X - 657000.) / RES, (6113000. - Y) / RES; S = set()
for dx in (-HALF, HALF):
    for dy in (-HALF, HALF):
        S.update(np.unique(((px + dx) // T).astype(np.int64) * 100000 + ((py + dy) // T).astype(np.int64)).tolist())
S = np.array(sorted(S)); tx, ty = S // 100000, S % 100000; o = np.lexsort((np.where((ty // 8) % 2, -tx, tx), ty // 8)); np.savez(f'{W}/labels/tiles.npz', x=tx[o], y=ty[o]); print(len(S), 'tiles per survey', flush=True)
json.dump(dict(named=len(g), predict=len(a), tiles=len(S), threshold=t), open(f'{W}/labels/b1.json', 'w'))
