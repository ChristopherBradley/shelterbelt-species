#!/usr/bin/env python3
"""Train a multi-class genus model at natural prevalence on region-native open labels and label every patch.
Classes: pine / eucalypt / other_exotic  (acacia n=3, not trainable -> folded into the abstention scheme)
Validation: 5 km-blocked GroupKFold OOF + independent VLM conf-3 gold (binary pine-vs-rest, never in training).
Delivery: Mondrian split-conformal at nominal 0.90; non-singleton or feature-missing -> other-unknown.
usage: python train_deploy_v2.py --feat F.parquet --labels L.parquet --vlm vlm.csv --out DIR [--block S2+GEOM]
"""
import argparse, os, json, time, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (f1_score, balanced_accuracy_score, confusion_matrix, precision_score,
                             recall_score, accuracy_score, classification_report)
import xgboost as xgb
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
GEOM = ['area','perimeter','ellipse_length','ellipse_width','orientation_degrees','skeleton_width','skeleton_length']
CLASSES = ['eucalypt','other_exotic','pine']     # alphabetical -> stable integer coding

def block_cols(cols, block):
    B = {'GEOM': GEOM,
         'S2': [c for c in cols if c.startswith('s2_') and not c.endswith('_npx') and 'nobs' not in c],
         'LIDAR': [c for c in cols if c.startswith('lidar_') and c not in ('lidar_has','lidar_npx')]}
    out = []
    for p in block.split('+'): out += B[p]
    return list(dict.fromkeys(out))

def per_class(y, p, classes):
    return {c: dict(n=int((y==i).sum()),
                    precision=float(precision_score(y, p, labels=[i], average='micro', zero_division=0)),
                    recall=float(recall_score(y, p, labels=[i], average='micro', zero_division=0)),
                    f1=float(f1_score(y, p, labels=[i], average='micro', zero_division=0)))
            for i, c in enumerate(classes)}

def metrics(y, p, classes):
    return dict(n=int(len(y)), oa=float(accuracy_score(y,p)), bal_acc=float(balanced_accuracy_score(y,p)),
                macro_f1=float(f1_score(y,p,average='macro',zero_division=0)),
                weighted_f1=float(f1_score(y,p,average='weighted',zero_division=0)),
                per_class=per_class(y,p,classes),
                confusion=confusion_matrix(y,p,labels=range(len(classes))).tolist(),
                confusion_note=f"rows=true {classes}, cols=pred {classes}")

def boot_macro(y, p, blk, n=1000, seed=0):
    rng = np.random.default_rng(seed); ub = np.unique(blk); v=[]
    for _ in range(n):
        idx = np.concatenate([np.where(blk==b)[0] for b in rng.choice(ub, len(ub), replace=True)])
        if len(np.unique(y[idx]))<2: continue
        v.append(f1_score(y[idx], p[idx], average='macro', zero_division=0))
    return [float(np.percentile(v,2.5)), float(np.percentile(v,97.5))] if v else [None,None]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feat', required=True); ap.add_argument('--labels', required=True)
    ap.add_argument('--vlm'); ap.add_argument('--out', required=True); ap.add_argument('--block', default='S2+GEOM')
    ap.add_argument('--nominal', type=float, default=0.90); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cap-source', default=None, help='PROVENANCE=N  subsample that provenance to N rows, spread across 5 km blocks')
    ap.add_argument('--chips', default=None, help='independent photo-interpreted chip labels CSV (pid,cls,confidence)')
    ap.add_argument('--exclude-pids', default=None, help='CSV with a pid column: hold ALL of these out of training (the full pre-selected chip frame, labelled or not, so later labelling cannot leak)')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    import geopandas as gpd
    lab = gpd.read_parquet(a.labels).drop(columns='geometry')
    df = pd.read_parquet(a.feat)
    keep = ['pid','label_cls','provenance','label_conf']
    df = df.drop(columns=[c for c in keep[1:] if c in df.columns]).merge(lab[keep], on='pid', how='left')
    df['blk'] = (np.floor(df.cxm/5000).astype(int).astype(str)+'_'+np.floor(df.cym/5000).astype(int).astype(str))
    df['wbin3'] = pd.cut(df.width_px, [0,3.0,5.4,1e9], labels=['B1','B2','B3']).astype(str)
    # independent gold (VLM conf-3): binary pine vs rest, never trained on
    gold = pd.Series(dtype=object)
    if a.vlm and os.path.exists(a.vlm):
        v = pd.read_csv(a.vlm); v['cls'] = v.cls.astype(str).str.lower()
        gold = v[(v.confidence==3) & v.cls.isin(['pine','broadleaf'])].drop_duplicates('pid').set_index('pid')['cls']
    df['gold'] = df.pid.map(gold)
    fc = block_cols(df.columns, a.block)
    pool = df[df.label_cls.isin(CLASSES) & df.gold.isna()].copy()
    if a.exclude_pids and os.path.exists(a.exclude_pids):   # whole chip frame held out, not just what is labelled yet
        ex = set(pd.read_csv(a.exclude_pids).pid); n0 = len(pool); pool = pool[~pool.pid.isin(ex)]
        log(f'held out the full chip frame from training: {n0-len(pool)} rows ({len(ex)} chip pids)')
    if a.chips and os.path.exists(a.chips):     # chip-labelled patches are evaluation only
        ch = pd.read_csv(a.chips); pool = pool[~pool.pid.isin(set(ch.pid))]
    if a.cap_source:
        prov, n = a.cap_source.split('='); n = int(n)
        sub = pool[pool.provenance == prov]
        if len(sub) > n:      # spread the cap evenly across 5 km blocks so geographic coverage is kept
            per = max(1, n // max(sub.blk.nunique(), 1))
            # NB: do NOT use groupby.apply here - pandas 2.x drops the grouping column, which silently
            # produced NaN block ids and broke GroupKFold. Shuffle + per-block cumcount keeps every column.
            shuf = sub.sample(frac=1.0, random_state=a.seed)
            keep = shuf[shuf.groupby('blk').cumcount() < per]
            if len(keep) < n:
                keep = pd.concat([keep, shuf[~shuf.pid.isin(keep.pid)].head(n - len(keep))])
            pool = pd.concat([pool[pool.provenance != prov], keep.head(n)], ignore_index=True)
            assert pool.blk.notna().all(), 'NaN block ids after capping'
            log(f'capped {prov}: {len(sub)} -> {min(n,len(keep))} rows across {sub.blk.nunique()} blocks')
    X = pool[fc].astype('float32').values
    ok = np.isfinite(X).mean(1) > 0.5
    pool, X = pool[ok], X[ok]
    y = np.array([CLASSES.index(c) for c in pool.label_cls])
    w = pool.label_conf.values.astype(float)        # provenance confidence only — NO class balancing
    log('training pool', len(pool), dict(zip(CLASSES, np.bincount(y, minlength=3))), '| features', len(fc), '| blocks', pool.blk.nunique())
    mk = lambda: xgb.XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8,
                                   colsample_bytree=0.6, tree_method='hist', n_jobs=8, random_state=a.seed,
                                   objective='multi:softprob', num_class=len(CLASSES))
    oof = np.zeros((len(pool), len(CLASSES)))
    for tr, te in GroupKFold(n_splits=5).split(X, y, pool.blk.values):
        m = mk(); m.fit(X[tr], y[tr], sample_weight=w[tr]); oof[te] = m.predict_proba(X[te])
    p = oof.argmax(1)
    res = {'block': a.block, 'n_features': len(fc), 'classes': CLASSES,
           'train_pool': {'n': int(len(pool)), 'by_class': {c: int((y==i).sum()) for i,c in enumerate(CLASSES)},
                          'by_provenance': pool.provenance.value_counts().to_dict(), 'n_blocks': int(pool.blk.nunique())},
           'cv_oof_5km_blocked': metrics(y, p, CLASSES)}
    res['cv_oof_5km_blocked']['macro_f1_ci'] = boot_macro(y, p, pool.blk.values)
    log('CV OOF:', {k: (round(v,3) if isinstance(v,float) else v) for k,v in res['cv_oof_5km_blocked'].items() if k in ('n','oa','bal_acc','macro_f1','weighted_f1')})
    log('  per class:', {c: {k: round(x,3) for k,x in d.items() if k!='n'} for c,d in res['cv_oof_5km_blocked']['per_class'].items()})
    log('  macro-F1 CI:', res['cv_oof_5km_blocked']['macro_f1_ci'])
    log('  confusion:', res['cv_oof_5km_blocked']['confusion'])
    sub = pool.assign(pred=p, ytrue=y)
    res['cv_by_width_bin'] = {b: metrics(s.ytrue.values, s.pred.values, CLASSES) for b, s in sub.groupby('wbin3') if len(s)>=30}
    res['cv_by_provenance'] = {q: {'n': int(len(s)), 'acc': float((s.pred==s.ytrue).mean())} for q, s in sub.groupby('provenance')}
    res['cv_by_category'] = {q: {'n': int(len(s)), 'acc': float((s.pred==s.ytrue).mean())} for q, s in sub.groupby('category_name')}
    log('  by width bin macro-F1:', {k: round(v['macro_f1'],3) for k,v in res['cv_by_width_bin'].items()})
    log('  by provenance acc:', {k: round(v['acc'],3) for k,v in res['cv_by_provenance'].items()})
    # Mondrian conformal quantiles from OOF
    q = {}
    for i in range(len(CLASSES)):
        nc = 1 - oof[y==i, i]; n = len(nc)
        q[i] = float(np.quantile(nc, min(1.0, np.ceil((n+1)*a.nominal)/n))) if n else 1.0
    res['conformal'] = {'nominal': a.nominal, 'q_by_class': {CLASSES[i]: q[i] for i in q}}
    inset = np.stack([(1-oof[:,i]) <= q[i] for i in range(len(CLASSES))], 1)
    size = inset.sum(1); covered = inset[np.arange(len(y)), y]
    res['conformal'].update(oof_coverage=float(covered.mean()), frac_singleton=float((size==1).mean()),
                            acc_on_singletons=float((p[size==1]==y[size==1]).mean()) if (size==1).any() else None,
                            frac_abstain=float((size!=1).mean()))
    log('  conformal:', res['conformal'])
    # final model + independent gold check
    final = mk(); final.fit(X, y, sample_weight=w); final.save_model(os.path.join(a.out,'final_model.json'))
    pd.Series(final.feature_importances_, index=fc).sort_values(ascending=False).head(40).to_csv(os.path.join(a.out,'feature_importance_top40.csv'))
    gsub = df[df.gold.notna()].copy()
    if len(gsub):
        Xg = gsub[fc].astype('float32').values; okg = np.isfinite(Xg).mean(1)>0.5
        pg = final.predict_proba(Xg[okg]); gp = pg.argmax(1)
        ytrue_bin = (gsub[okg].gold=='pine').astype(int).values; pred_bin = (gp==CLASSES.index('pine')).astype(int)
        res['gold_binary_pine_vs_rest'] = dict(n=int(okg.sum()), n_pine=int(ytrue_bin.sum()),
            oa=float(accuracy_score(ytrue_bin,pred_bin)), f1_pine=float(f1_score(ytrue_bin,pred_bin,zero_division=0)),
            precision_pine=float(precision_score(ytrue_bin,pred_bin,zero_division=0)),
            recall_pine=float(recall_score(ytrue_bin,pred_bin,zero_division=0)),
            bal_acc=float(balanced_accuracy_score(ytrue_bin,pred_bin)),
            confusion=confusion_matrix(ytrue_bin,pred_bin,labels=[0,1]).tolist(),
            confusion_note='rows=true [rest,pine], cols=pred [rest,pine]',
            pred_breakdown={c: int((gp==i).sum()) for i,c in enumerate(CLASSES)})
        log('GOLD (binary pine vs rest):', {k:(round(v,3) if isinstance(v,float) else v) for k,v in res['gold_binary_pine_vs_rest'].items() if k not in ('confusion','confusion_note','pred_breakdown')})
        log('  gold confusion:', res['gold_binary_pine_vs_rest']['confusion'], '| preds:', res['gold_binary_pine_vs_rest']['pred_breakdown'])
    if a.chips and os.path.exists(a.chips):
        ch = pd.read_csv(a.chips); ch['cls'] = ch.cls.astype(str).str.lower()
        ch = ch[ch.cls.isin(CLASSES) & (ch.confidence >= 2)]
        cd = df[df.pid.isin(set(ch.pid))].merge(ch[['pid','cls','confidence']], on='pid', how='inner')
        if len(cd):
            Xc = cd[fc].astype('float32').values; okc = np.isfinite(Xc).mean(1) > 0.5
            pc = final.predict_proba(Xc[okc]).argmax(1)
            yc = np.array([CLASSES.index(c) for c in cd[okc].cls])
            res['independent_chip_eval'] = metrics(yc, pc, CLASSES)
            res['independent_chip_eval']['note'] = 'photo-interpreted Wayback chips, confidence>=2, never used in training'
            log('INDEPENDENT CHIP EVAL:', {k:(round(v,3) if isinstance(v,float) else v) for k,v in res['independent_chip_eval'].items() if k in ('n','oa','bal_acc','macro_f1')})
            log('  per class:', {c:{k:round(x,3) for k,x in d_.items()} for c,d_ in res['independent_chip_eval']['per_class'].items()})
            log('  confusion:', res['independent_chip_eval']['confusion'])
    # deploy to every patch
    Xa = df[fc].astype('float32').values; has = np.isfinite(Xa).mean(1)>0.5
    proba = np.full((len(df), len(CLASSES)), np.nan); proba[has] = final.predict_proba(Xa[has])
    inset = np.stack([(1-proba[:,i]) <= q[i] for i in range(len(CLASSES))], 1) & has[:,None]
    size = inset.sum(1); arg = np.where(has, np.nan_to_num(proba).argmax(1), -1)
    cls = np.where(~has, 'other-unknown', np.where(size!=1, 'other-unknown', np.array(CLASSES + ['other-unknown'])[arg.astype(int)]))
    df['species_group'] = cls
    df['p_pine'] = proba[:, CLASSES.index('pine')]; df['p_eucalypt'] = proba[:, CLASSES.index('eucalypt')]
    df['p_other_exotic'] = proba[:, CLASSES.index('other_exotic')]
    df['confidence'] = np.where(has, np.nanmax(proba, axis=1), 0.0); df['conf_set_size'] = size
    df['species_code'] = df.species_group.map({'pine':1,'eucalypt':2,'other_exotic':3,'other-unknown':4}).fillna(4).astype(int)
    res['deploy'] = {'n': int(len(df)), 'n_with_features': int(has.sum()),
                     'class_counts': df.species_group.value_counts().to_dict(),
                     'by_category': {k: s.species_group.value_counts().to_dict() for k,s in df.groupby('category_name')},
                     'by_width_bin': {k: s.species_group.value_counts().to_dict() for k,s in df.groupby('width_bin')}}
    log('DEPLOYED:', res['deploy']['class_counts'])
    cols = [c for c in ['pid','tile','label','box','category_id','category_name','width_px','width_bin','cxm','cym',
                        'abares_soft_frac','provenance','label_cls','p_pine','p_eucalypt','p_other_exotic',
                        'confidence','conf_set_size','species_group','species_code'] if c in df.columns]
    df[cols].to_parquet(os.path.join(a.out,'predictions.parquet')); df[cols].to_csv(os.path.join(a.out,'predictions.csv'), index=False)
    json.dump(res, open(os.path.join(a.out,'deploy_metrics.json'),'w'), indent=2, default=float)
    pool.assign(**{f'oof_p_{c}': oof[:,i] for i,c in enumerate(CLASSES)}, pred=p)[['pid','provenance','label_cls','pred','blk']+[f'oof_p_{c}' for c in CLASSES]].to_csv(os.path.join(a.out,'train_pool_oof.csv'), index=False)
    log('wrote', a.out)

if __name__ == '__main__':
    main()
