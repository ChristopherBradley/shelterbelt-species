"""Per pilot block: trees present per survey, single-survey trees and their size."""
import sys, os, numpy as np, pandas as pd, geopandas as gpd
d = sys.argv[1]
blocks = {'cal woodland': (692000, 6038000), 'urban Civic': (692000, 6094000), 'east': (704000, 6090000), 'Namadgi': (676000, 6054000), 'Uriarra': (680000, 6092000)}
S = ['2015', '2020', '2025']
for name, (e0, n0) in blocks.items():
    t = pd.concat([gpd.read_file(f'{d}/trees/{e}_{n}_trees.gpkg', layer='trees') for e in (e0, e0 + 1000) for n in (n0, n0 + 1000)])
    pres = t[[f'present_{s}' for s in S]].astype(bool).values
    only = {s: pres[:, i] & (pres.sum(1) == 1) for i, s in enumerate(S)}
    msg = [f'{name:13s} n={len(t):6d} present ' + '/'.join(str(pres[:, i].sum()) for i in range(3))]
    for i, s in enumerate(S):
        o = t[only[s]]; h = o[f'h_{s}']; a = o[f'area_{s}']
        slim = (a < np.pi * (0.15 * h) ** 2).mean() * 100 if len(o) else 0
        msg.append(f'  only{s}={len(o)} h_p50={h.median():.1f} area_p50={a.median():.1f} ge5m={int((h >= 5).sum())} slim%={slim:.0f}')
    all3 = pres.all(1); h = t.loc[all3, 'h_2025']; a = t.loc[all3, 'area_2025']
    msg.append(f'  all3 slim%={(a < np.pi * (0.15 * h) ** 2).mean() * 100:.1f}')
    dh = t.dh_2020_2025[all3]; big = (dh.abs() > 3)
    msg.append(f'  all3 |dh2025|>3: n={big.sum()} of which h2020>=15: {(t.h_2020[all3][big] >= 15).sum()}, dh<-3: {(dh < -3).sum()}, dh>3: {(dh > 3).sum()}')
    print('\n'.join(msg))
