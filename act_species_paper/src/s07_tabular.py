"""Step 7: the common classifier (gradient boosted trees, one fixed setting) on crown means from every source, controls,
and the ablations that separate pixel size, spectral bands and dates.

Every feature set is a list of columns per crown; missing values stay missing (the trees handle them). Fixed settings for
all runs: LightGBM, 200 rounds, learning rate 0.08, 31 leaves, 63 histogram bins, 40 crowns minimum per leaf, 0.3 of the columns per tree,
0.8 of the crowns, classes weighted to equal totals. Nothing is tuned on the held-out folds.
Usage: s07_tabular.py RUNSET [--schemes block lodo]
"""
import argparse
import json
import os

import numpy as np

import config as C
import evalu as E

F = f'{C.WORK}/features'
NT = int(os.environ.get('NT', 8))
PAR = dict(objective='multiclass', learning_rate=.08, num_leaves=31, max_bin=63, min_data_in_leaf=40, feature_fraction=.3, bagging_fraction=.8,
           bagging_freq=1, lambda_l2=1., verbosity=-1, num_threads=NT, seed=C.SEED, deterministic=True, force_row_wise=True)


def indices(X, b):
    """NDVI, green NDVI, red-edge NDVI, NDMI and simple colour ratios where the bands exist; X is (crown, date, band)."""
    d = {k: X[..., i] for i, k in enumerate(b)}; out = []
    nd = lambda a, c: (d[a] - d[c]) / (d[a] + d[c] + 1e-6)
    re = 'rededge' if 'rededge' in d else 're1'
    for a, c in (('nir', 'red'), ('nir', 'green'), ('nir', re), (re, 'red'), ('nir', 'swir1'), ('green', 'red'), ('green', 'blue'), ('red', 'blue')):
        if a in d and c in d:
            out.append(nd(a, c))
    return np.stack(out, -1)


def flat(X, bands, idx=True):
    X = np.concatenate([X, indices(X, bands)], -1) if idx else X
    return X.reshape(len(X), -1)


def fit_predict(X, s, scheme, rounds=200, seed=0):
    import lightgbm as lgb                                          # conda env `species`; the torch env's LightGBM import is broken
    sp = np.array(sorted(s.species.unique())); y = np.searchsorted(sp, s.species); g = E.groups(s, scheme)
    P = np.zeros((len(s), len(sp)))
    for k in np.unique(g):
        tr, te = (g != k) & E.train_mask(s), g == k
        n = np.bincount(y[tr], minlength=len(sp)); w = (n.sum() / len(sp) / np.maximum(n, 1))[y[tr]]
        m = lgb.train({**PAR, 'num_class': len(sp), 'seed': PAR['seed'] + seed}, lgb.Dataset(X[tr], y[tr], weight=w, free_raw_data=False), rounds)
        P[te] = m.predict(X[te], num_threads=NT)
    return P


def months(cap, years=(2024, 2025)):
    return C.MONTHS.index(cap)


def nearest_filled(X, i):
    """Month i, filled from the neighbouring months where a crown has no clear scene."""
    out = X[:, i].copy()
    for d in (1, -1, 2, -2):
        if 0 <= i + d < X.shape[1]:
            m = np.isnan(out); out[m] = X[:, i + d][m]
    return out


def feature_sets():
    s2 = np.load(f'{F}/s2_monthly_reg.npz')['X']; pf = f'{F}/ps_monthly.npz'
    p3, sd3, p10 = (np.load(pf)[k] for k in ('X3', 'SD3', 'X10')) if os.path.exists(pf) else (np.full((len(s2), 24, 8), np.nan, np.float32),) * 3
    S, P = C.S2_BANDS, C.PS_BANDS
    fs = {'s2_all': lambda: flat(s2, S), 'ps_all': lambda: flat(p3, P), 'ps10_all': lambda: flat(p10, P),
          's2_unshifted': lambda: flat(np.load(f'{F}/s2_monthly.npz')['X'], S)}                # before the scenes are moved onto the crown layer (s03b)
    hr = {}
    for k in ('act', 'esri'):
        if os.path.exists(f'{F}/{k}_crown.npz'):
            z = np.load(f'{F}/{k}_crown.npz'); hr[k] = {q: z[q] for q in z.files}
    rgb = ['red', 'green', 'blue']
    s2rgb, psrgb, ps10rgb = (np.stack([a[..., b.index(c)] for c in rgb], -1) for a, b in ((s2, S), (p3, P), (p10, P)))
    act_m = [C.MONTHS.index(d) for d in C.ACT_DATES]
    at = lambda a: np.stack([nearest_filled(a, i) for i in act_m], 1)
    # same months as the ACT captures: true colour only, then all bands
    fs.update({'s2_rgb_actdates': lambda: flat(at(s2rgb), rgb_), 'ps_rgb_actdates': lambda: flat(at(psrgb), rgb_), 'ps10_rgb_actdates': lambda: flat(at(ps10rgb), rgb_),
               's2_ms_actdates': lambda: flat(at(s2), S), 'ps_ms_actdates': lambda: flat(at(p3), P), 'ps10_ms_actdates': lambda: flat(at(p10), P),
               's2_rgb_all': lambda: flat(s2rgb, rgb_), 'ps_rgb_all': lambda: flat(psrgb, rgb_),
               's2_vnir_all': lambda: flat(s2[..., [0, 1, 2, 3, 6]], ['blue', 'green', 'red', 're1', 'nir']),
               'ps_vnir_all': lambda: flat(p3[..., [1, 3, 5, 6, 7]], ['blue', 'green', 'red', 'rededge', 'nir']),
               'ps_all_sd': lambda: np.c_[flat(p3, P), sd3.reshape(len(sd3), -1)]})
    for k, z in hr.items():
        fs[f'{k}_mean'] = lambda z=z: flat(z['mean'], rgb_)                               # the common recipe: crown means
        fs[f'{k}_tex'] = lambda z=z: np.c_[flat(z['mean'], rgb_), z['tex'].reshape(len(z['tex']), -1)]
        for r in ('3m', '10m'):
            if f'mean_{r}' in z:
                fs[f'{k}_mean_{r}'] = lambda z=z, r=r: flat(z[f'mean_{r}'], rgb_)
    return fs, hr, dict(s2=s2, p3=p3, p10=p10)


rgb_ = ['red', 'green', 'blue']


def controls(s):
    rng = np.random.default_rng(C.SEED)
    return {'ctl_xy': np.c_[s.ux, s.uy], 'ctl_crown_shape': np.c_[s.area_m2, s.top2020, s.canopy2020], 'ctl_noise': rng.normal(size=(len(s), 5))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('runset'); ap.add_argument('--schemes', nargs='*', default=['block', 'lodo']); ap.add_argument('--only', nargs='*'); a = ap.parse_args()
    s = E.sample(); os.makedirs(f'{C.WORK}/preds', exist_ok=True); res = f'{C.WORK}/preds/scores_{a.runset}{"_" + a.only[0] if a.only else ""}{E.SUFFIX}.json'; R = json.load(open(res)) if os.path.exists(res) else {}
    if a.runset == 'controls':
        sets = {k: (lambda v=v: v) for k, v in controls(s).items()}
        u = np.array(sorted(s.species.unique()))
        for sch in a.schemes:                                          # majority class of each training fold
            g = E.groups(s, sch); P = np.zeros((len(s), len(u)))
            for k in np.unique(g):
                P[np.ix_(g == k, [np.searchsorted(u, s.species[(g != k) & E.train_mask(s)].value_counts().idxmax())])] = 1
            R[f'ctl_majority__{sch}'] = E.save('ctl_majority', P, s, sch)
    elif a.runset == 'dates':                                          # score against number of dates, all bands of each source
        _, hr, series = feature_sets(); order = [3, 9, 0, 6, 1, 7, 4, 10, 2, 8, 5, 11]
        sets = {}
        for k, bands in (('s2', C.S2_BANDS), ('p3', C.PS_BANDS)):
            for n in (1, 2, 4, 6, 12):
                m = sorted(order[:n]); sets[f'dates_{k}_{n}'] = lambda k=k, m=m, b=bands: flat(np.stack([nearest_filled(series[k], 12 + i) for i in m], 1), b)
        for k, o in (('act', [4, 0, 5, 1, 2, 3, 6]), ('esri', [2, 7, 0, 1, 5, 4, 6, 3])):
            if k in hr:
                for n in (1, 2, 4, len(o)):
                    sets[f'dates_{k}_{n}'] = lambda k=k, m=sorted(o[:n]): flat(hr[k]['mean'][:, m], rgb_)
    else:
        fs, _, _ = feature_sets()
        pick = {'main': ['s2_all', 'ps_all', 'act_mean', 'esri_mean', 'act_tex', 'esri_tex', 'ps_all_sd'], 'ablate': None}[a.runset]
        sets = {k: v for k, v in fs.items() if (k in pick if pick else k not in ('s2_all', 'ps_all', 'act_mean', 'esri_mean', 'act_tex', 'esri_tex', 'ps_all_sd'))}
    for k, f in sets.items():
        if a.only and k not in a.only:
            continue
        X = f()
        for sch in a.schemes:
            if f'{k}__{sch}' not in R:
                R[f'{k}__{sch}'] = {**E.save(k, fit_predict(X, s, sch), s, sch), 'ncol': int(X.shape[1]), 'missing': round(float(np.isnan(X).mean()), 4)}
                json.dump(R, open(res, 'w'), indent=1)
    json.dump(R, open(res, 'w'), indent=1)


if __name__ == '__main__':
    main()
