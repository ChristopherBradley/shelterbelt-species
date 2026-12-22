"""Step 2b: how reliable the register names are, crown by crown.

strict   from the register alone: exactly one register tree in the crown, within 45 % of the crown's equivalent radius of
         the crown centre.
checked  the leaf habit of the register name (evergreen or deciduous) agrees with the seasonal change of the crown: the summer
         minus winter NDVI of the PlanetScope series (`amp`). The threshold is set on the blind visual calls of round 1
         of the label check (s12) and tested on round 2. The same change from Sentinel-2 (`amp_s2`) and the greenness change
         between the aerial surveys (`amp_act`, when the chips exist) give two alternative checks for the sensitivity test.
Writes labels/name_quality.parquet and results/name_check_rule.csv."""
import os

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config as C

SUMMER, WINTER = [0, 1, 11, 12, 13, 23], [6, 7, 18, 19]                # months of 2024-2025: Dec-Feb and Jul-Aug
EVERGREEN = ('Eucalyptus', 'Casuarina', 'Pinus', 'Cupressus')


def ndvi_change(X, nir, red):
    v = (X[..., nir] - X[..., red]) / (X[..., nir] + X[..., red]); return np.nanmean(v[:, SUMMER], 1) - np.nanmean(v[:, WINTER], 1)


def best_threshold(a, dec):
    t = np.unique(np.quantile(a, np.linspace(.02, .98, 200))); acc = [(((a > v) == dec)[dec].mean() + ((a > v) == dec)[~dec].mean()) / 2 for v in t]; return float(t[int(np.argmax(acc))])


def main():
    s = gpd.read_file(f'{C.WORK}/labels/sample.gpkg'); r = gpd.read_file(f'{C.ACTTREES}/ACTGOV_Tree_Assets.gpkg', columns=['BOTANICAL_NAME']).to_crs(s.crs)
    j = gpd.sjoin(r, s[['row', 'geometry']], predicate='within'); c = s.geometry.centroid
    j['d'] = np.hypot(j.geometry.x.values - c.x.values[j.row], j.geometry.y.values - c.y.values[j.row]); f = j.groupby('row').d.agg(['min', 'size'])
    q = pd.DataFrame(dict(row=s.row, n_register=f['size'].reindex(s.row).values, centre_offset=(f['min'].reindex(s.row).values / np.sqrt(s.area_m2 / np.pi)).round(4)))
    q['strict'] = (q.n_register == 1) & (q.centre_offset <= .45); q['deciduous'] = ~s.genus.isin(EVERGREEN).values
    q['amp'] = ndvi_change(np.load(f'{C.WORK}/features/ps_monthly.npz')['X3'], 7, 5); q['amp_s2'] = ndvi_change(np.load(f'{C.WORK}/features/s2_monthly_reg.npz')['X'], 6, 2); f = f'{C.WORK}/features/act_crown.npz'
    if os.path.exists(f):                                            # excess green, late spring 2024 minus winter 2025
        m = np.load(f)['mean']; g = (2 * m[..., 1] - m[..., 0] - m[..., 2]) / m.sum(-1); q['amp_act'] = g[:, C.ACT_DATES.index('2024-11')] - g[:, C.ACT_DATES.index('2025-08')]
    R = []; here = os.path.dirname(os.path.abspath(__file__)) + '/../results/'
    calls = [pd.read_csv(f'{C.WORK}/labels/{k}').assign(call=[x for r_ in pd.read_csv(here + v).calls for x in r_.split()]) for k, v in (('check_key.csv', 'label_check_calls.csv'), ('check_key2.csv', 'label_check_calls_round2.csv'))]
    calls = [k[k.call != 'X'] for k in calls]
    for a, col in (('amp', 'checked'), ('amp_s2', 'checked_s2'), ('amp_act', 'checked_act')):
        if a in q:
            v = q[a].fillna(q[a].median()).values; t = best_threshold(v[calls[0].row], (calls[0].call == 'D').values); q[col] = ((v > t) == q.deciduous) & q[a].notna()
            for n, k in enumerate(calls):
                d = (k.call == 'D').values; R.append(dict(rule=a, threshold=round(t, 4), round=n + 1, n=len(k), auc=round(float(roc_auc_score(d, v[k.row])), 4), agrees_with_call=round(((v[k.row] > t) == d).mean(), 4),
                                                         names_right_all=round(((k.call == 'D').values == q.deciduous.values[k.row]).mean(), 4), names_right_checked=round((d == q.deciduous.values[k.row])[q[col].values[k.row]].mean(), 4)))
            R[-1]['kept'] = int(q[col].sum())
    q.to_parquet(f'{C.WORK}/labels/name_quality.parquet'); pd.DataFrame(R).to_csv(here + 'name_check_rule.csv', index=False)
    print(pd.DataFrame(R).to_string()); print('strict', q.strict.sum(), 'checked', q.checked.sum(), 'both', (q.strict & q.checked).sum()); print(q[q.checked].groupby(s.species.values[q.checked]).size().to_string())


if __name__ == '__main__':
    main()
