#!/usr/bin/env python3
"""Supplementary pilot analyses (post-hoc, declared): (a) weak-label width curve with 5 km block-bootstrap CIs (binary pine vs
broadleaf, and 3-class); (b) conformal coverage drop calibrate-in-A -> test-in-B; (c) leave-one-block-out on gold pines;
(d) weak-source vs gold reliability table.  usage: python supplementary_analyses.py FEAT LIDAR LABELS VLM_JOINED OUT_JSON"""
import sys, json, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, balanced_accuracy_score
import xgboost as xgb
feat, lidar, labels, vlmj, out = sys.argv[1:6]
df = pd.read_parquet(feat).merge(pd.read_parquet(lidar), on='pid', how='left')
lab = pd.read_parquet(labels).drop(columns='geometry')[['pid', 'label_cls', 'provenance', 'label_conf']]
df = df.drop(columns=[c for c in ['label_cls', 'provenance', 'label_conf'] if c in df.columns]).merge(lab, on='pid', how='left')
vj = pd.read_csv(vlmj); vj['cls'] = vj.cls.astype(str).str.lower()
gold = vj[(vj.split == 'GOLD') & (vj.confidence == 3) & vj.cls.isin(['pine', 'broadleaf'])].set_index('pid')['cls']
df['gold_cls'] = df.pid.map(gold); df['blk'] = (np.floor(df.cxm / 5000).astype(int).astype(str) + '_' + np.floor(df.cym / 5000).astype(int).astype(str))
df['wbin3'] = pd.cut(df.width_px, [0, 3.0, 5.4, 1e9], labels=['B1', 'B2', 'B3']).astype(str)
S2 = [c for c in df.columns if c.startswith('s2_') and not c.endswith('_npx') and 'nobs' not in c]; LID = [c for c in df.columns if c.startswith('lidar_') and c not in ('lidar_has', 'lidar_npx')]
GEOM = ['area', 'perimeter', 'ellipse_length', 'ellipse_width', 'orientation_degrees', 'skeleton_width', 'skeleton_length']; FC = S2 + LID + GEOM
mk = lambda: xgb.XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.6, tree_method='hist', n_jobs=8, random_state=0)
def boot(fn, y, p, blk, n=1000):
    rng = np.random.default_rng(0); ub = np.unique(blk); v = []
    for _ in range(n):
        idx = np.concatenate([np.where(blk == b)[0] for b in rng.choice(ub, len(ub), replace=True)])
        if len(np.unique(y[idx])) < 2: continue
        v.append(fn(y[idx], p[idx]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else [None, None]
res = {}
# (a) weak-label width curve, binary pine vs broadleaf, S2+LIDAR+GEOM, 5 km GroupKFold
w = df[df.provenance.isin(['ABARES_soft_interior', 'ABARES_soft_edge', 'SVTM_eucalypt_PCT']) & np.isfinite(df[S2[:5]].astype('float32').values).all(1)].copy()
y = w.provenance.str.startswith('ABARES').astype(int).values; X = w[FC].astype('float32').values; cw = {1: len(y) / (2 * y.sum()), 0: len(y) / (2 * (1 - y).sum())}; sw = w.label_conf.values * np.array([cw[v] for v in y])
oof = np.zeros(len(w))
for tr, te in GroupKFold(5).split(X, y, w.blk.values):
    m = mk(); m.fit(X[tr], y[tr], sample_weight=sw[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
p = (oof >= 0.5).astype(int); f1 = lambda a, b: f1_score(a, b, zero_division=0)
res['weak_binary_width_curve'] = {'n': int(len(w)), 'overall': {'f1_pine': float(f1(y, p)), 'ci': boot(f1, y, p, w.blk.values), 'bal_acc': float(balanced_accuracy_score(y, p))}, 'by_bin': {}}
for wb in ['B1', 'B2', 'B3']:
    m = (w.wbin3 == wb).values; res['weak_binary_width_curve']['by_bin'][wb] = {'n': int(m.sum()), 'n_pine': int(y[m].sum()), 'f1_pine': float(f1(y[m], p[m])), 'ci': boot(f1, y[m], p[m], w.blk.values[m]), 'bal_acc': float(balanced_accuracy_score(y[m], p[m])) if len(np.unique(y[m])) > 1 else None}
for wb5, m in w.groupby('width_bin').groups.items():
    mm = w.index.isin(m); res['weak_binary_width_curve'].setdefault('by_bin5', {})[wb5] = {'n': int(mm.sum()), 'n_pine': int(y[mm].sum()), 'f1_pine': float(f1(y[mm], p[mm])), 'ci': boot(f1, y[mm], p[mm], w.blk.values[mm], n=500)}
print('weak width curve:', {k: (v['n'], round(v['f1_pine'], 3), [round(x, 3) for x in v['ci']]) for k, v in res['weak_binary_width_curve']['by_bin'].items()}, flush=True)
# gold agreement of that OOF-trained protocol: refit per fold predicting gold in held-out blocks
g = df[df.gold_cls.notna()].copy(); yg = (g.gold_cls == 'pine').astype(int).values; pg = np.full(len(g), np.nan)
blocks = np.array(sorted(set(w.blk) | set(g.blk))); rng = np.random.default_rng(0); rng.shuffle(blocks)
for te_b in np.array_split(blocks, 5):
    trm = ~w.blk.isin(te_b).values; tem = g.blk.isin(te_b).values
    if trm.sum() < 50 or tem.sum() == 0: continue
    m = mk(); m.fit(X[trm], y[trm], sample_weight=sw[trm]); pg[tem] = m.predict_proba(g[FC].astype('float32').values[tem])[:, 1]
ok = np.isfinite(pg); res['gold_check_S2LIDARGEOM'] = {'n': int(ok.sum()), 'n_pine': int(yg[ok].sum()), 'f1_pine': float(f1(yg[ok], (pg[ok] >= 0.5).astype(int))), 'ci': boot(f1, yg[ok], (pg[ok] >= 0.5).astype(int), g.blk.values[ok]),
    'by_bin': {wb: {'n': int(((g.wbin3 == wb).values & ok).sum()), 'n_pine': int(yg[(g.wbin3 == wb).values & ok].sum()), 'f1_pine': float(f1(yg[(g.wbin3 == wb).values & ok], (pg[(g.wbin3 == wb).values & ok] >= 0.5).astype(int)))} for wb in ['B1', 'B2', 'B3']}}
print('gold check:', res['gold_check_S2LIDARGEOM']['n'], res['gold_check_S2LIDARGEOM']['f1_pine'], res['gold_check_S2LIDARGEOM']['by_bin'], flush=True)
# (c) leave-one-block-out for gold pines: is each gold pine recovered when its whole block is held out?
gp = g[g.gold_cls == 'pine']; rec = []
for b in gp.blk.unique():
    trm = (w.blk != b).values; m = mk(); m.fit(X[trm], y[trm], sample_weight=sw[trm]); tem = (gp.blk == b).values
    rec += list((m.predict_proba(gp[FC].astype('float32').values[tem])[:, 1] >= 0.5).astype(int))
res['gold_pine_LOBO'] = {'n_gold_pine': int(len(gp)), 'n_blocks': int(gp.blk.nunique()), 'recall': float(np.mean(rec)) if rec else None}
print('gold pine LOBO recall:', res['gold_pine_LOBO'], flush=True)
# (b) conformal drop: calibrate in box A (OOF weak scores), test coverage on box B gold, nominal 0.90
wa = (w.box == 'A').values; qa = {}
for c in [0, 1]:
    nc = 1 - np.where(c == 1, oof[wa & (y == c)], 1 - oof[wa & (y == c)]); n = len(nc); qa[c] = float(np.quantile(nc, min(1.0, np.ceil((n + 1) * 0.9) / n))) if n else 1.0
def cov(pp, yy): in0 = pp <= qa[0]; in1 = (1 - pp) <= qa[1]; return float(np.where(yy == 1, in1, in0).mean()), float(((in0.astype(int) + in1.astype(int)) != 1).mean())
gb = (g.box == 'B').values & ok; ga = (g.box == 'A').values & ok
res['conformal_A_to_B'] = {'q_A': qa, 'coverage_gold_A': cov(pg[ga], yg[ga]) if ga.sum() else None, 'coverage_gold_B': cov(pg[gb], yg[gb]) if gb.sum() else None, 'n_gold_A': int(ga.sum()), 'n_gold_B': int(gb.sum()), 'note': '(coverage, abstention) at nominal 0.90; calibrated on box-A weak OOF scores'}
print('conformal A->B:', res['conformal_A_to_B'], flush=True)
# (d) weak-source vs gold reliability (all VLM conf-3 chips with a weak label, GOLD split only)
j = vj[(vj.split == 'GOLD') & (vj.confidence == 3)].merge(lab, on='pid', how='left', suffixes=('', '_lab'))
tab = pd.crosstab(j.provenance.fillna('none'), j.cls); res['weak_source_reliability_vs_gold'] = {k: v for k, v in tab.to_dict('index').items()}
print('reliability:', res['weak_source_reliability_vs_gold'], flush=True)
json.dump(res, open(out, 'w'), indent=2, default=float); print('wrote', out)
