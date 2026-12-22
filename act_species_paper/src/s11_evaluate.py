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


def subsets(s):
    """Main test set: `checked`, the crowns whose name passes the leaf habit check (s02b). The others test how much the results
    depend on that check: only areas where at least 90 % of the neighbouring names pass as well (s02c), the check made with
    Sentinel-2 or the aerial images, all crowns."""
    d = {'checked': s.checked.values, 'checked_area': (s.checked & (s.near >= .9)).values, 'checked_s2': s.checked_s2.values}
    if 'checked_act' in s:
        d['checked_act'] = s.checked_act.values
    return {**d, 'all': np.ones(len(s), bool)}


def scores(s0):
    R = []
    for sch, (sub, m) in ((a, b) for a in ('block', 'lodo', 'random') for b in subsets(s0).items()):
        s = s0[m].reset_index(drop=True); L = {n: {k: v[m] for k, v in E.to_levels(load(n, sch), s0).items()} for n in names(sch)}
        for lev in E.LEVELS:
            p = {n: v[lev] for n, v in L.items()}; B = E.bootstrap(p, s, lev)
            u, y = np.unique(s[lev], return_inverse=True)
            for n in p:
                R.append(dict(model=n, split=sch, test=sub, level=lev, macro_f1=E.macro_f1_counts(y, np.searchsorted(u, p[n]), len(u)), lo=np.percentile(B[n], 2.5), hi=np.percentile(B[n], 97.5),
                              accuracy=(p[n] == s[lev].values).mean(), balanced_accuracy=np.mean([(p[n][y == k] == u[k]).mean() for k in range(len(u))])))
    d = pd.DataFrame(R).round(4); d.to_csv(f'{OUT}/scores.csv', index=False); print(d[(d.level == 'species') & (d.test == 'checked')].to_string())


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
         ('act_ft', 'ps_tcnn'), ('act_ft', 's2_tcnn'), ('act_ft', 'esri_ft'), ('ps_tcnn', 's2_tcnn'), ('ps_tcnn', 'ps_all'), ('s2_tcnn', 's2_all'), ('act_ft', 'act_mean'), ('esri_ft', 'esri_mean'), ('act_ft', 'act_dino_crown'),
         ('esri_ft', 'ps_tcnn'), ('esri_ft', 's2_tcnn'), ('act_dino_crown', 'act_dino_outside'), ('esri_dino_crown', 'esri_dino_outside'), ('act_tex', 'act_mean'), ('esri_tex', 'esri_mean'), ('act_dino_crown', 'esri_dino_crown'), ('act_tex', 'esri_tex'), ('act_dino_crown', 'ps_tcnn'), ('act_dino_outside', 'esri_dino_outside'), ('s2_tcnn_ctx', 's2_tcnn'), ('ps_tcnn_ctx', 'ps_tcnn'), ('act_ft', 'ps_tcnn_ctx'), ('act_ft', 's2_tcnn_ctx'), ('esri_ft', 'ps_tcnn_ctx'), ('esri_ft', 's2_tcnn_ctx'), ('ps_tcnn_ctx', 's2_tcnn_ctx')]


def paired(s0):
    R = []
    for sch, (sub, m) in ((a, b) for a in ('block', 'lodo') for b in subsets(s0).items()):
        s = s0[m].reset_index(drop=True)
        have = set(names(sch)); fuse = [n for n in have if n.startswith('fuse_')]
        best = json.load(open(f'{OUT}/best_models.json')) if os.path.exists(f'{OUT}/best_models.json') else {}
        pr = [(a, b) for a, b in PAIRS if a in have and b in have] + [(f, best[k]) for f in fuse for k in ('act',) if best.get(k) in have]
        use = {x for p in pr for x in p}; L = {n: {k: v[m] for k, v in E.to_levels(load(n, sch), s0).items()} for n in use}
        for lev in E.LEVELS:
            u, y = np.unique(s[lev], return_inverse=True); B = E.bootstrap({n: L[n][lev] for n in use}, s, lev)
            f = lambda n: E.macro_f1_counts(y, np.searchsorted(u, L[n][lev]), len(u))
            for a, b in pr:
                d = B[a] - B[b]; R.append(dict(a=a, b=b, split=sch, test=sub, level=lev, diff=f(a) - f(b), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
    d = pd.DataFrame(R).round(4); d.to_csv(f'{OUT}/paired_differences.csv', index=False); print(d[(d.level == 'species') & (d.test == 'checked')].to_string())


def classes(s0):
    s = s0[s0.checked].reset_index(drop=True); m = s0.checked.values
    best = json.load(open(f'{OUT}/best_models.json')); R = []
    for sch in ('block', 'lodo'):
        for src, n in list(best.items()) + [(k + '_common', v) for k, v in zip(SOURCES, ('s2_all', 'ps_all', 'act_mean', 'esri_mean'))]:
            if not os.path.exists(f'{C.WORK}/preds/{n}__{sch}.npz'):
                continue
            L = {k: v[m] for k, v in E.to_levels(load(n, sch), s0).items()}
            for lev in E.LEVELS:
                d = E.per_class(s[lev].values, L[lev]); d['model'], d['source'], d['split'], d['level'] = n, src, sch, lev; R.append(d)
                if lev != 'origin' and not src.endswith('common'):
                    u = np.unique(s[lev]); pd.DataFrame(confusion_matrix(s[lev], L[lev], labels=u), u, u).to_csv(f'{OUT}/confusion_{src}_{sch}_{lev}.csv')
    pd.concat(R).round(4).to_csv(f'{OUT}/per_class.csv', index=False)
    d = pd.concat(R); d = d[(d.split == 'block') & (d.level == 'species') & d.source.isin(SOURCES)].pivot(index='label', columns='source', values='f1').idxmax(axis=1).value_counts(); d.rename('classes').rename_axis('source').to_csv(f'{OUT}/best_source_counts.csv')
    confusion_summary()


def confusion_summary():
    """Largest confusions of each best model, and the share of the wrong eucalypt predictions that are another eucalypt."""
    T = []
    for k in SOURCES:
        f = f'{OUT}/confusion_{k}_block_species.csv'
        if os.path.exists(f):
            m = pd.read_csv(f, index_col=0); a = m.values.astype(float); eu = m.index.str.startswith('Eucalyptus'); hit = np.diag(a)[eu].sum()
            T += [dict(source=k, item='eucalypts_named_eucalypt', share=a[np.ix_(eu, eu)].sum() / a[eu].sum()), dict(source=k, item='wrong_eucalypts_named_other_eucalypt', share=(a[np.ix_(eu, eu)].sum() - hit) / (a[eu].sum() - hit)),
                  dict(source=k, item='n', share=a.sum())]
            v = a / a.sum(1, keepdims=True); v[np.diag_indices(len(v))] = 0
            T += [dict(source=k, item=f'{m.index[i]}->{m.index[j]}', share=v[i, j]) for i, j in zip(*np.unravel_index(np.argsort(-v, axis=None)[:12], v.shape))]
    T = pd.DataFrame(T).round(4); T.to_csv(f'{OUT}/confusion_summary.csv', index=False); print(T.to_string())


def purity(s0):
    """Species and genus recall (class-balanced) by quintile of crown area and of the crown's share of its 10 m pixels, plus the same
    quintiles split by how much of the rest of the pixel is the same class."""
    m = pd.read_parquet(f'{C.WORK}/features/mixed.parquet'); s = s0.merge(m, on='row'); keep = s.checked.values; s = s[keep].reset_index(drop=True); s['other_canopy'] = s.canopy10 - s.same10; s['neighbour_same'] = s.same10 - s.own10; R = []
    pd.DataFrame([dict(item=k, mean=s[k].mean(), median=s[k].median(), whole_pixel_share=(s[k] >= .99).mean()) for k in ('own10', 'same10', 'canopy10', 'own3', 'area_m2')]).round(4).to_csv(f'{OUT}/mixed_summary.csv', index=False)
    use = [n for n in ('s2_all', 'ps_all', 'ps10_all', 'act_mean', 'esri_mean', 's2_tcnn', 'ps_tcnn', 'act_ft', 'esri_ft', 'act_mean_10m', 'act_mean_3m', 'act_dino_crown', 'act_dino_outside') if os.path.exists(f'{C.WORK}/preds/{n}__block.npz')]
    b, bi = np.unique(s.block, return_inverse=True); rng = np.random.default_rng(C.SEED); W = [np.bincount(rng.integers(len(b), size=len(b)), minlength=len(b))[bi] for _ in range(1000)]
    cw = (1 / s.groupby('species').row.transform('size')).values
    for var in ('area_m2', 'own10', 'neighbour_same', 'other_canopy', 'knn_purity'):
        # quintiles inside each class, so every bin has the same class mix
        q = s.groupby('species')[var].transform(lambda v: pd.qcut(v.rank(method='first'), 5, labels=False)).values
        for n in use:
            L = {k: v[keep] for k, v in E.to_levels(load(n, 'block'), s0).items()}
            for lev in ('species', 'genus', 'origin'):
                ok = (L[lev] == s[lev].values).astype(float)
                for k in range(5):
                    i = q == k; w = cw * i; bs = [np.sum(w * v * ok) / np.sum(w * v) for v in W]
                    R.append(dict(variable=var, bin=k, bin_median=s[var][i].median(), model=n, level=lev, balanced_accuracy=np.sum(w * ok) / w.sum(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), n=int(i.sum())))
    pd.DataFrame(R).round(4).to_csv(f'{OUT}/purity_bins.csv', index=False)
    # change from the lowest to the highest fifth, and how much larger that change is than for the aerial model of the same kind
    T = []; ref = {'act_mean': ('s2_all', 'ps_all', 'ps10_all', 'esri_mean', 'act_mean_10m', 'act_mean_3m'), 'act_ft': ('s2_tcnn', 'ps_tcnn', 'esri_ft')}
    for var in ('area_m2', 'own10', 'neighbour_same', 'other_canopy', 'knn_purity'):
        q = s.groupby('species')[var].transform(lambda v: pd.qcut(v.rank(method='first'), 5, labels=False)).values; D = {}
        for n in use:
            ok = (E.to_levels(load(n, 'block'), s0)['species'][keep] == s.species.values).astype(float); f = lambda w: [np.sum(w * cw * (q == k) * ok) / np.sum(w * cw * (q == k)) for k in (0, 4)]
            a = f(1.); b_ = np.array([f(v) for v in W]); D[n] = a[1] - a[0], b_[:, 1] - b_[:, 0]; T.append(dict(variable=var, model=n, minus='', change=D[n][0], lo=np.percentile(D[n][1], 2.5), hi=np.percentile(D[n][1], 97.5)))
        for r, ms in ref.items():
            for n in ms:
                if r in D and n in D:
                    T.append(dict(variable=var, model=n, minus=r, change=D[n][0] - D[r][0], lo=np.percentile(D[n][1] - D[r][1], 2.5), hi=np.percentile(D[n][1] - D[r][1], 97.5)))
    T = pd.DataFrame(T).round(4); T.to_csv(f'{OUT}/purity_change.csv', index=False); print(T.to_string())


EVERGREEN = ('Eucalyptus', 'Casuarina', 'Pinus', 'Cupressus')


def calls():
    """Blind leaf habit calls (E evergreen, D deciduous, X unclear or tree gone) of the two label check rounds, with the register name."""
    R = []
    for rnd, k, f in ((1, 'check_key.csv', 'label_check_calls.csv'), (2, 'check_key2.csv', 'label_check_calls_round2.csv')):
        if os.path.exists(f'{OUT}/{f}'):
            q = pd.read_csv(f'{C.WORK}/labels/{k}'); q['call'] = [x for r in pd.read_csv(f'{OUT}/{f}').calls for x in r.split()]; q['round'] = rnd; R.append(q)
    q = pd.concat(R, ignore_index=True); q['habit'] = np.where(q.species.str.split('_').str[0].isin(EVERGREEN), 'E', 'D')
    return q


def habit(s):
    """Leaf habit: the register, and every model, against the blind calls."""
    q = calls(); q = q.merge(s[['row', 'strict', 'block']], on='row'); q.to_csv(f'{OUT}/label_check.csv', index=False); u = q[q.call != 'X'].reset_index(drop=True); R = []
    print(pd.crosstab([q['round'], q.strict, q.habit], q.call))
    rng = np.random.default_rng(C.SEED); b, bi = np.unique(u.block, return_inverse=True); W = np.stack([np.bincount(rng.integers(len(b), size=len(b)), minlength=len(b))[bi] for _ in range(2000)]).astype(float)
    sp, gen, _ = E.classes(s); ev = np.isin(gen, EVERGREEN)
    def add(name, sch, ok, test):
        m = u.strict.values if test == 'strict' else np.ones(len(u), bool); v = (W[:, m] * ok[m]).sum(1) / W[:, m].sum(1); R.append(dict(model=name, split=sch, test=test, n=int(m.sum()), agree=ok[m].mean(), lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5)))
    for test in ('strict', 'all'):
        add('register', '', (u.habit == u.call).values.astype(float), test)
        for sch in ('block', 'lodo'):
            for n in names(sch):
                add(n, sch, (np.where(load(n, sch)[u.row][:, ev].sum(1) > .5, 'E', 'D') == u.call.values).astype(float), test)
    d = pd.DataFrame(R).round(4); d.to_csv(f'{OUT}/leaf_habit_check.csv', index=False); print(d[d.split != 'lodo'].to_string())
    q = pd.read_csv(f'{C.WORK}/labels/check_key3.csv'); q['call'] = [x for r in pd.read_csv(f'{OUT}/label_check_calls_round3.csv').calls for x in r.split()]    # round 3: pine or eucalypt
    q['name'] = np.where(q.species == 'Pinus_radiata', 'P', 'E'); q.to_csv(f'{OUT}/label_check_pine.csv', index=False); print(pd.crosstab(q['name'], q.call)); u = q[q.call != 'X']; T = [dict(model='register', n=len(u), agree=(u['name'] == u.call).mean())]
    for n in names('block'):
        P = load(n, 'block')[u.row]; T.append(dict(model=n, n=len(u), agree=(np.where(P[:, np.isin(gen, ('Pinus', 'Cupressus'))].sum(1) > P[:, gen == 'Eucalyptus'].sum(1), 'P', 'E') == u.call).mean()))
    T = pd.DataFrame(T).round(4); T.to_csv(f'{OUT}/pine_check.csv', index=False); print(T.to_string())


def agreement(s):
    """Share of screened test crowns where two models (or a model and the register) give the same class, with block-bootstrap intervals."""
    import itertools
    m = s.checked.values; best = json.load(open(f'{OUT}/best_models.json')); R = []; q = s[m]; b, bi = np.unique(q.block, return_inverse=True); rng = np.random.default_rng(C.SEED); W = np.stack([np.bincount(rng.integers(len(b), size=len(b)), minlength=len(b)) for _ in range(1000)]); n = np.bincount(bi)
    for sch in ('block', 'lodo'):
        L = {k: E.to_levels(load(v, sch), s) for k, v in best.items() if os.path.exists(f'{C.WORK}/preds/{v}__{sch}.npz')}
        for lev in E.LEVELS:
            z = {k: v[lev][m] for k, v in L.items()}; z['register'] = q[lev].values
            for a, c in itertools.combinations(z, 2):
                e = np.bincount(bi, z[a] == z[c], len(b)); v = (W @ e) / (W @ n); R.append(dict(a=a, b=c, split=sch, level=lev, agree=(z[a] == z[c]).mean(), lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5)))
    d = pd.DataFrame(R).round(4); d.to_csv(f'{OUT}/model_agreement.csv', index=False); print(d[(d.split == 'block') & (d.level != 'origin')].to_string())


def distance(s):
    """Species score of the screened test crowns by distance to the nearest training crown (streets can cross the edge of a held-out block)."""
    from scipy.spatial import cKDTree
    xy = s[['ux', 'uy']].values; ck = s.checked.values; d = np.zeros(len(s)); best = json.load(open(f'{OUT}/best_models.json')); R = []
    for k in range(5):
        te = (s.fold == k).values; d[te] = cKDTree(xy[~te & ck]).query(xy[te])[0]
    y = np.unique(s.species, return_inverse=True)[1]
    for lo, hi in ((0, 100), (100, 200), (200, 400), (400, 9999), (200, 9999), (0, 9999)):
        m = ck & (d >= lo) & (d < hi)
        for n in ['s2_all', 'ps_all', 'act_mean', 'esri_mean', *best.values()]:
            if os.path.exists(f'{C.WORK}/preds/{n}__block.npz'):
                R.append(dict(band=f'{lo}-{hi}', model=n, n=int(m.sum()), macro_f1=E.macro_f1_counts(y[m], load(n, 'block')[m].argmax(1), 24)))
    R = pd.DataFrame(R).round(4); R.to_csv(f'{OUT}/distance_to_training.csv', index=False); print(R.pivot(index='model', columns='band', values='macro_f1'))


def evergreen_origin(s):
    """Native or exotic among the evergreen crowns only (the screening is based on leaf habit, which makes origin easy for the other crowns)."""
    m = (s.checked & ~s.deciduous).values; best = json.load(open(f'{OUT}/best_models.json')); y = (s.origin[m] == 'exotic').values.astype(int); R = []
    for n in ['s2_all', 'ps_all', 'act_mean', 'esri_mean', *best.values()]:
        if os.path.exists(f'{C.WORK}/preds/{n}__block.npz'):
            p = (E.to_levels(load(n, 'block'), s)['origin'][m] == 'exotic').astype(int); R.append(dict(model=n, n=int(m.sum()), exotic=int(y.sum()), macro_f1=E.macro_f1_counts(y, p, 2), exotic_recall=p[y == 1].mean(), native_recall=1 - p[y == 0].mean()))
    R = pd.DataFrame(R).round(4); R.to_csv(f'{OUT}/origin_evergreen.csv', index=False); print(R.to_string())


def names_summary(s):
    """Counts used in the text on register names: contradicted names per checked set, pass rates of the screening by area."""
    q = calls().merge(s[['row', 'checked']], on='row'); q = q[q.call != 'X']; q['wrong'] = q.habit != q.call; R = []
    for k, m in (('first', q['round'] == 1), ('second', q['round'] == 2), ('second_kept', (q['round'] == 2) & q.checked), ('both', q['round'] > 0), ('first_evergreen_names', (q['round'] == 1) & (q.habit == 'E')), ('first_deciduous_names', (q['round'] == 1) & (q.habit == 'D'))):
        R.append(dict(item=k, n=int(m.sum()), wrong=int(q.wrong[m].sum()), share=q.wrong[m].mean(), right=1 - q.wrong[m].mean()))
    p = pd.read_csv(f'{C.WORK}/labels/check_key3.csv'); p['call'] = [x for r in pd.read_csv(f'{OUT}/label_check_calls_round3.csv').calls for x in r.split()]; p['pine'] = p.species == 'Pinus_radiata'; p = p[p.call != 'X']
    for k, m in (('pine_names', p.pine), ('eucalypt_names', ~p.pine)):
        w = (p.call[m] == 'P') != p.pine[m]; R.append(dict(item=k, n=int(m.sum()), wrong=int(w.sum()), share=w.mean(), right=1 - w.mean()))
    for k, m in (('screened_all', s.near >= 0), ('screened_near_90', s.near >= .9), ('screened_near_below_50', s.near < .5), ('screened_native', s.origin == 'native'), ('screened_exotic', s.origin == 'exotic')):
        R.append(dict(item=k, n=int(m.sum()), wrong=int((~s.checked[m]).sum()), share=(~s.checked[m]).mean(), right=s.checked[m].mean()))
    R.append(dict(item='kept', n=int(s.checked.sum()), wrong=0, share=0, right=1)); d = pd.DataFrame(R).round(4); d.to_csv(f'{OUT}/names_summary.csv', index=False); print(d.to_string())


if __name__ == '__main__':
    s = E.sample()
    for a in sys.argv[1:] or ['scores', 'paired', 'classes', 'purity']:
        globals()[a](s) if a != 'confusion_summary' else confusion_summary()
