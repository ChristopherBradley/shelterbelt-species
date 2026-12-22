"""Step 11: one table of scores with block-bootstrap intervals for every prediction file, paired differences, fusion of
sources, per-class scores, and accuracy against crown size and Sentinel-2 pixel purity. Writes results/*.csv in the repo folder.
Usage: s11_evaluate.py [scores] [paired] [fusion] [classes] [purity]"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

import config as C
import evalu as E

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'); os.makedirs(OUT, exist_ok=True)
SOURCES = ['s2', 'ps', 'act', 'esri']


def load(name, sch):
    return np.load(f'{C.WORK}/preds/{name}__{sch}.npz')['P'].astype(float)


def names(sch):
    return sorted(os.path.basename(f)[:-len(f'__{sch}.npz')] for f in glob.glob(f'{C.WORK}/preds/*__{sch}.npz'))


def scores(s):
    R = []
    for sch in ('block', 'lodo'):
        L = {n: E.to_levels(load(n, sch), s) for n in names(sch)}
        for lev in E.LEVELS:
            p = {n: v[lev] for n, v in L.items()}; B = E.bootstrap(p, s, lev)
            u, y = np.unique(s[lev], return_inverse=True)
            for n in p:
                R.append(dict(model=n, split=sch, level=lev, macro_f1=E.macro_f1_counts(y, np.searchsorted(u, p[n]), len(u)), lo=np.percentile(B[n], 2.5), hi=np.percentile(B[n], 97.5),
                              accuracy=(p[n] == s[lev].values).mean(), balanced_accuracy=np.mean([(p[n][y == k] == u[k]).mean() for k in range(len(u))])))
    d = pd.DataFrame(R).round(4); d.to_csv(f'{OUT}/scores.csv', index=False); print(d[d.level == 'species'].to_string())


def fusion(s):
    """Average of the class probabilities of the best model of each source, for every combination of sources. Weights are equal."""
    import itertools
    best = json.load(open(f'{OUT}/best_models.json'))
    for sch in ('block', 'lodo'):
        P = {k: load(v, sch) for k, v in best.items() if os.path.exists(f'{C.WORK}/preds/{v}__{sch}.npz')}
        for r in range(2, len(P) + 1):
            for c in itertools.combinations(P, r):
                E.save('fuse_' + '+'.join(c), sum(P[k] for k in c) / r, s, sch)


PAIRS = [('ps_all', 's2_all'), ('act_mean', 's2_all'), ('esri_mean', 's2_all'), ('act_mean', 'ps_all'), ('esri_mean', 'act_mean'), ('ps10_all', 'ps_all'), ('ps10_all', 's2_all'),
         ('act_mean_3m', 'act_mean'), ('act_mean_10m', 'act_mean'), ('ps_rgb_actdates', 'act_mean'), ('ps_rgb_actdates', 'act_mean_3m'), ('s2_rgb_actdates', 'act_mean_10m'), ('ps_ms_actdates', 'ps_rgb_actdates'),
         ('s2_ms_actdates', 's2_rgb_actdates'), ('ps_all', 'ps_ms_actdates'), ('s2_all', 's2_ms_actdates'), ('ps_rgb_all', 'ps_rgb_actdates'), ('s2_vnir_all', 's2_all'), ('ps_vnir_all', 's2_vnir_all'),
         ('act_ft', 'ps_tcnn'), ('act_ft', 's2_tcnn'), ('esri_ft', 'act_ft'), ('ps_tcnn', 's2_tcnn'), ('ps_tcnn', 'ps_all'), ('s2_tcnn', 's2_all'), ('act_ft', 'act_mean'), ('esri_ft', 'esri_mean'), ('act_ft', 'act_dino_crown'),
         ('esri_ft', 'ps_tcnn'), ('esri_ft', 's2_tcnn'), ('act_dino_crown', 'act_dino_outside'), ('esri_dino_crown', 'esri_dino_outside'), ('act_tex', 'act_mean'), ('esri_tex', 'esri_mean')]


def paired(s):
    R = []
    for sch in ('block', 'lodo'):
        have = set(names(sch)); fuse = [n for n in have if n.startswith('fuse_')]
        best = json.load(open(f'{OUT}/best_models.json')) if os.path.exists(f'{OUT}/best_models.json') else {}
        pr = [(a, b) for a, b in PAIRS if a in have and b in have] + [(f, best[k]) for f in fuse for k in ('act',) if best.get(k) in have]
        use = {x for p in pr for x in p}; L = {n: E.to_levels(load(n, sch), s) for n in use}
        for lev in E.LEVELS:
            u, y = np.unique(s[lev], return_inverse=True); B = E.bootstrap({n: L[n][lev] for n in use}, s, lev)
            f = lambda n: E.macro_f1_counts(y, np.searchsorted(u, L[n][lev]), len(u))
            for a, b in pr:
                d = B[a] - B[b]; R.append(dict(a=a, b=b, split=sch, level=lev, diff=f(a) - f(b), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
    d = pd.DataFrame(R).round(4); d.to_csv(f'{OUT}/paired_differences.csv', index=False); print(d[(d.level == 'species')].to_string())


def classes(s):
    best = json.load(open(f'{OUT}/best_models.json')); R = []
    for sch in ('block', 'lodo'):
        for src, n in list(best.items()) + [(k + '_common', v) for k, v in zip(SOURCES, ('s2_all', 'ps_all', 'act_mean', 'esri_mean'))]:
            if not os.path.exists(f'{C.WORK}/preds/{n}__{sch}.npz'):
                continue
            L = E.to_levels(load(n, sch), s)
            for lev in E.LEVELS:
                d = E.per_class(s[lev].values, L[lev]); d['model'], d['source'], d['split'], d['level'] = n, src, sch, lev; R.append(d)
                if lev != 'origin' and not src.endswith('common'):
                    u = np.unique(s[lev]); pd.DataFrame(confusion_matrix(s[lev], L[lev], labels=u), u, u).to_csv(f'{OUT}/confusion_{src}_{sch}_{lev}.csv')
    pd.concat(R).round(4).to_csv(f'{OUT}/per_class.csv', index=False)


def purity(s):
    """Species and genus recall (class-balanced) by quintile of crown area and of the crown's share of its 10 m pixels, plus the same
    quintiles split by how much of the rest of the pixel is the same class."""
    m = pd.read_parquet(f'{C.WORK}/features/mixed.parquet'); s = s.merge(m, on='row'); s['other_canopy'] = s.canopy10 - s.same10; s['neighbour_same'] = s.same10 - s.own10; R = []
    use = [n for n in ('s2_all', 'ps_all', 'ps10_all', 'act_mean', 'esri_mean', 's2_tcnn', 'ps_tcnn', 'act_ft', 'esri_ft', 'act_mean_10m', 'act_mean_3m') if os.path.exists(f'{C.WORK}/preds/{n}__block.npz')]
    b, bi = np.unique(s.block, return_inverse=True); rng = np.random.default_rng(C.SEED); W = [np.bincount(rng.integers(len(b), size=len(b)), minlength=len(b))[bi] for _ in range(500)]
    cw = (1 / s.groupby('species').row.transform('size')).values
    for var in ('area_m2', 'own10', 'neighbour_same', 'other_canopy', 'knn_purity'):
        # quintiles inside each class, so every bin has the same class mix
        q = s.groupby('species')[var].transform(lambda v: pd.qcut(v.rank(method='first'), 5, labels=False)).values
        for n in use:
            L = E.to_levels(load(n, 'block'), s)
            for lev in ('species', 'genus', 'origin'):
                ok = (L[lev] == s[lev].values).astype(float)
                for k in range(5):
                    i = q == k; w = cw * i; bs = [np.sum(w * v * ok) / np.sum(w * v) for v in W]
                    R.append(dict(variable=var, bin=k, bin_median=s[var][i].median(), model=n, level=lev, balanced_accuracy=np.sum(w * ok) / w.sum(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), n=int(i.sum())))
    pd.DataFrame(R).round(4).to_csv(f'{OUT}/purity_bins.csv', index=False)


if __name__ == '__main__':
    s = E.sample()
    for a in sys.argv[1:] or ['scores', 'paired', 'classes', 'purity']:
        globals()[a](s)
