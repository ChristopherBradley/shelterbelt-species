#!/usr/bin/env python3
"""Pilot evaluation: spatially blocked CV of XGBoost on feature blocks; metrics by width bin, provenance, box; interior->edge shift; bootstrap CIs.
usage: python pilot_eval.py FEATURES_PARQUET [LIDAR_PARQUET] OUT_DIR
"""
import sys, os, json, time, re
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report
import xgboost as xgb
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
GEOM = ['area', 'perimeter', 'ellipse_length', 'ellipse_width', 'orientation_degrees', 'skeleton_width', 'skeleton_length']

def blocks(df, size=5000):
    return (np.floor(df.cxm / size).astype(int).astype(str) + '_' + np.floor(df.cym / size).astype(int).astype(str)).values

def fit_predict(X, y, w, groups, n_splits=5, seed=0):
    classes = np.unique(y); cmap = {c: i for i, c in enumerate(classes)}; yi = np.array([cmap[c] for c in y])
    pred = np.full(len(y), -1); proba = np.zeros((len(y), len(classes)))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, yi, groups):
        clf = xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.6, tree_method='hist', n_jobs=8, random_state=seed, objective='multi:softprob', num_class=len(classes))
        clf.fit(X[tr], yi[tr], sample_weight=w[tr]); p = clf.predict_proba(X[te]); proba[te] = p; pred[te] = p.argmax(1)
    return classes[pred], proba, classes

def metrics(y, p, classes):
    return dict(n=int(len(y)), oa=float(accuracy_score(y, p)), macro_f1=float(f1_score(y, p, average='macro', labels=classes, zero_division=0)),
                weighted_f1=float(f1_score(y, p, average='weighted', labels=classes, zero_division=0)),
                per_class_f1={c: float(f1_score(y, p, average=None, labels=[c], zero_division=0)[0]) for c in classes},
                confusion={'labels': list(classes), 'matrix': confusion_matrix(y, p, labels=classes).tolist()})

def boot_ci(y, p, groups, stat, n=300, seed=0):
    rng = np.random.default_rng(seed); ug = np.unique(groups); vals = []
    for _ in range(n):
        gs = rng.choice(ug, len(ug), replace=True); idx = np.concatenate([np.where(groups == g)[0] for g in gs])
        vals.append(stat(y[idx], p[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

def main():
    feats = sys.argv[1]; lidar = sys.argv[2] if len(sys.argv) > 3 else None; out = sys.argv[-1]; os.makedirs(out, exist_ok=True)
    df = pd.read_parquet(feats)
    if lidar: df = df.merge(pd.read_parquet(lidar), on='pid', how='left')
    lab = df[df.label_cls.isin(['pine', 'eucalypt', 'mixed', 'other'])].copy()
    vc = lab.label_cls.value_counts(); keep = vc[vc >= 30].index.tolist(); lab = lab[lab.label_cls.isin(keep)]
    log('labelled rows', len(lab), vc.to_dict(), 'classes kept', keep)
    cols = df.columns
    BLOCKS = {'GEOM': GEOM,
              'S2': [c for c in cols if c.startswith('s2_') and not c.endswith('_npx') and 'nobs' not in c],
              'TES': [c for c in cols if c.startswith('tes_') and (c.endswith('_mean') or c.endswith('_median'))],
              'TESCORE': [c for c in cols if c.startswith('tescore_')],
              'LIDAR': [c for c in cols if c.startswith('lidar_') and c not in ('lidar_has', 'lidar_npx')]}
    BLOCKS['S2+GEOM'] = BLOCKS['S2'] + GEOM; BLOCKS['TES+GEOM'] = BLOCKS['TES'] + GEOM
    BLOCKS['S2+TES'] = BLOCKS['S2'] + BLOCKS['TES']; BLOCKS['S2+LIDAR'] = BLOCKS['S2'] + BLOCKS['LIDAR']; BLOCKS['ALL'] = BLOCKS['S2'] + BLOCKS['TES'] + BLOCKS['LIDAR'] + GEOM
    BLOCKS = {k: v for k, v in BLOCKS.items() if len(v) > 0}
    res = {'n_labelled': int(len(lab)), 'class_counts': {k: int(v) for k, v in lab.label_cls.value_counts().items()}, 'blocks': {}}
    grp = blocks(lab); y = lab.label_cls.values
    cw = {c: len(y) / (len(keep) * (y == c).sum()) for c in keep}; w = np.array([cw[c] for c in y]) * lab.label_conf.values
    preds = {}
    for name, fc in BLOCKS.items():
        X = lab[fc].astype('float32').values
        ok = np.isfinite(X).mean(1) > 0.5
        if ok.sum() < 60 or len(np.unique(y[ok])) < 2: log('skip', name, int(ok.sum())); continue
        Xo = np.where(np.isfinite(X), X, np.nan)[ok]
        p, proba, classes = fit_predict(Xo, y[ok], w[ok], grp[ok])
        m = metrics(y[ok], p, classes); m['macro_f1_ci'] = boot_ci(y[ok], p, grp[ok], lambda a, b: f1_score(a, b, average='macro', zero_division=0))
        m['n_features'] = len(fc)
        sub = lab[ok].assign(pred=p)
        m['by_width_bin'] = {wb: metrics(s.label_cls.values, s.pred.values, classes) | {'n': int(len(s))} for wb, s in sub.groupby('width_bin') if len(s) >= 15}
        m['by_provenance'] = {pv: {'n': int(len(s)), 'acc': float((s.label_cls == s.pred).mean())} for pv, s in sub.groupby('provenance')}
        m['by_box'] = {b: metrics(s.label_cls.values, s.pred.values, classes) for b, s in sub.groupby('box') if len(s) >= 15}
        m['by_category'] = {c: {'n': int(len(s)), 'acc': float((s.label_cls == s.pred).mean())} for c, s in sub.groupby('category_name')}
        res['blocks'][name] = m; preds[name] = sub[['pid', 'pred']].assign(block=name)
        log(f"{name:9s} n={m['n']} feats={len(fc)} OA={m['oa']:.3f} macroF1={m['macro_f1']:.3f} CI={m['macro_f1_ci']} perclass={ {k: round(v,3) for k,v in m['per_class_f1'].items()} }")
        log('   by width:', {k: round(v['macro_f1'], 3) for k, v in m['by_width_bin'].items()}, '| by prov acc:', {k: round(v['acc'], 3) for k, v in m['by_provenance'].items()})
    # interior -> edge transfer (pine label geometry shift proxy): train on interior pine + non-ABARES others, test on edge pine
    if 'S2' in BLOCKS and (lab.provenance == 'ABARES_soft_edge').sum() >= 20:
        fc = BLOCKS['S2+GEOM']; tr = lab[lab.provenance != 'ABARES_soft_edge']; te = lab[lab.provenance == 'ABARES_soft_edge']
        Xtr = tr[fc].astype('float32').values; Xte = te[fc].astype('float32').values
        ytr = tr.label_cls.values; classes = np.unique(ytr); cmap = {c: i for i, c in enumerate(classes)}
        clf = xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.6, tree_method='hist', n_jobs=8, objective='multi:softprob', num_class=len(classes))
        wtr = np.array([cw.get(c, 1) for c in ytr]) * tr.label_conf.values
        clf.fit(np.where(np.isfinite(Xtr), Xtr, np.nan), [cmap[c] for c in ytr], sample_weight=wtr)
        pe = classes[clf.predict_proba(np.where(np.isfinite(Xte), Xte, np.nan)).argmax(1)]
        res['interior_to_edge'] = {'n_edge': int(len(te)), 'pine_recall_on_edge': float((pe == 'pine').mean()), 'by_width_bin': {wb: float((pe[te.width_bin.values == wb] == 'pine').mean()) for wb in np.unique(te.width_bin)}}
        log('interior->edge pine recall:', res['interior_to_edge'])
        # adjacent candidates (unscored): prediction distribution
        adj = df[df.adjacent_pine_candidate & (df.label_cls == 'unlabelled')]
        if len(adj):
            Xa = adj[fc].astype('float32').values; pa = classes[clf.predict_proba(np.where(np.isfinite(Xa), Xa, np.nan)).argmax(1)]
            res['adjacent_candidates_pred'] = {'n': int(len(adj)), 'pred_dist': {c: int((pa == c).sum()) for c in classes}}
            log('adjacent-candidate predictions:', res['adjacent_candidates_pred'])
    json.dump(res, open(os.path.join(out, 'pilot_results.json'), 'w'), indent=2)
    if preds: pd.concat(preds.values()).to_parquet(os.path.join(out, 'pilot_predictions.parquet'))
    log('wrote', out)

if __name__ == '__main__':
    main()
