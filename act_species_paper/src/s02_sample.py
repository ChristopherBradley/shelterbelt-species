"""Step 2: classes, the shared crown sample and the spatial folds.

Class rule: a register name kept at species level (Platanus and Cupressus at genus level, because the register splits them
inconsistently; Fraxinus oxycarpa is a subspecies of F. angustifolia) with at least 600 usable crowns in at least 20
blocks of 2 km and at least 20 crowns in at least 4 districts.
Usable crown: lidar canopy covers at least 60 % of the polygon in both 2020 and 2025, and the top is at least 5 m in both.
Sample: at most CAP crowns per class, taken by filling the 2 km blocks evenly (the largest blocks are cut first).
Folds: (a) five folds of whole 2 km blocks, (b) leave one district out. Coordinates are used only here.
"""
import json

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config as C

CAP, MIN_N, MIN_BLK, MIN_DIST = 900, 600, 20, 4
MERGE = {'Fraxinus_oxycarpa': 'Fraxinus_angustifolia'}
GENUS_LEVEL = ['Platanus', 'Cupressus']


def species_class(s):
    s = MERGE.get(s, s); gen = s.split('_')[0]
    if gen in GENUS_LEVEL:
        return gen + '_spp'
    return None if s.endswith('sp.') or gen == 'Unknown' else s


def fill_blocks(counts, cap):
    """Largest per-block limit m such that sum(min(count, m)) <= cap."""
    if counts.sum() <= cap:
        return counts.max()
    lo, hi = 0, counts.max()
    while lo < hi:
        m = (lo + hi + 1) // 2
        lo, hi = (m, hi) if np.minimum(counts, m).sum() <= cap else (lo, m - 1)
    return lo


def main():
    g = gpd.read_file(f'{C.WORK}/labels/crowns_all.gpkg')
    flow = {'in_planet_boxes': len(g)}
    g['species'] = g.sp_list.map(species_class)
    g = g[g.species.notna()]; flow['named_to_species'] = len(g)
    ok = (g.canopy2020 >= .6) & (g.canopy2025 >= .6) & (g.top2020 >= 5) & (g.top2025 >= 5) & (g.seen2020 > .9) & (g.seen2025 > .9)
    g = g[ok]; flow['canopy_in_2020_and_2025'] = len(g)
    g = g[g.bot_purity >= .999]; flow['one_register_name'] = len(g)
    g['genus'] = g.species.str.split('_').str[0]
    nat = g.genus.isin(['Eucalyptus', 'Casuarina', 'Corymbia', 'Acacia', 'Brachychiton', 'Grevillea', 'Callistemon', 'Melaleuca'])
    print('native flag vs genus', pd.crosstab(g.native, nat).to_dict())
    g['origin'] = np.where(g.native == 'NATIVE', 'native', 'exotic')
    g['block'] = (g.ux // 2000).astype(int) * 10000 + (g.uy // 2000).astype(int)
    g['dist6'] = g.district.replace({'Hall': 'Gungahlin', 'Majura': 'Canberra Central', 'Jerrabomberra': 'Canberra Central',
                                     'Molonglo Valley': 'Weston Creek'})
    t = g.groupby('species').agg(n=('cid', 'size'), blocks=('block', 'nunique'),
                                 districts=('dist6', lambda s: int((s.value_counts() >= 20).sum())), origin=('origin', 'first'),
                                 genus=('genus', 'first'), area=('area_m2', 'median'), knn=('knn_purity', 'median')).sort_values('n', ascending=False)
    keep = t[(t.n >= MIN_N) & (t.blocks >= MIN_BLK) & (t.districts >= MIN_DIST)]
    print(t.head(45).to_string()); print('kept', len(keep), 'classes')
    g = g[g.species.isin(keep.index)]; flow['in_kept_classes'] = len(g)
    rng = np.random.default_rng(C.SEED)
    parts = []
    for sp, d in g.groupby('species'):
        d = d.sample(frac=1, random_state=int(rng.integers(1 << 31)))
        m = fill_blocks(d.block.value_counts().values, CAP)
        parts.append(d.groupby('block').head(m))
    s = pd.concat(parts).sort_values('cid').reset_index(drop=True); flow['sample'] = len(s)
    k = StratifiedGroupKFold(5, shuffle=True, random_state=C.SEED)
    s['fold'] = -1
    for i, (_, te) in enumerate(k.split(s, s.species, s.block)):
        s.loc[te, 'fold'] = i
    s['row'] = np.arange(len(s))
    s.to_file(f'{C.WORK}/labels/sample.gpkg', driver='GPKG')
    pd.DataFrame(s.drop(columns='geometry')).to_parquet(f'{C.WORK}/labels/sample.parquet')
    keep.join(s.species.value_counts().rename('sample')).to_csv(f'{C.WORK}/labels/classes.csv')
    json.dump(flow, open(f'{C.WORK}/labels/flow.json', 'w'), indent=1)
    print(flow); print(pd.crosstab(s.species, s.dist6).to_string()); print(pd.crosstab(s.species, s.fold).to_string())
    print('blocks', s.block.nunique(), s.groupby('fold').block.nunique().to_dict())


if __name__ == '__main__':
    main()
