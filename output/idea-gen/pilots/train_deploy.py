#!/usr/bin/env python3
"""Stage-2 deployment: train the final binary pine/broadleaf model and label EVERY patch in the target table.

usage: python train_deploy.py --train-feat FEAT_AB.parquet --train-labels labels_v1_frozen.parquet --train-lidar lidar_pilot.parquet
                              --vlm vlm_labels.csv --deploy-feat FEAT_REGION.parquet --deploy-lidar lidar_region.parquet
                              --out OUT_DIR [--block S2+LIDAR+GEOM] [--nominal 0.90]
Training pool = weak labels (ABARES pine / SVTM broadleaf, weighted by label_conf) + conf-3 VLM gold (weight 1.0).
Out-of-fold (5 km blocked) probabilities on the training pool give the conformal calibration scores (Mondrian by class).
Emitted scheme: pine | broadleaf | broadleaf-unresolved | other-unknown (conformal set size != 1 or missing features).
Outputs: predictions parquet/GPKG/CSV, confusion matrices (weak OOF + gold), metrics JSON, per-patch QGIS attributes.
"""
import argparse, os, json, time, numpy as np, pandas as pd, geopandas as gpd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, balanced_accuracy_score, confusion_matrix, precision_score, recall_score, accuracy_score
import xgboost as xgb
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
GEOM = ['area', 'perimeter', 'ellipse_length', 'ellipse_width', 'orientation_degrees', 'skeleton_width', 'skeleton_length']
WEAK_PINE = {'ABARES_soft_interior', 'ABARES_soft_edge'}; WEAK_BROAD = {'SVTM_eucalypt_PCT'}

def block_cols(cols, block):
    B = {'GEOM': GEOM, 'S2': [c for c in cols if c.startswith('s2_') and not c.endswith('_npx') and 'nobs' not in c],
         'LIDAR': [c for c in cols if c.startswith('lidar_') and c not in ('lidar_has', 'lidar_npx')], 'PCOV': [c for c in cols if c.startswith('lidar_pcover')]}
    out = []
    for part in block.split('+'): out += B[part]
    return list(dict.fromkeys(out))

def metr(y, p):
    return dict(n=int(len(y)), n_pine=int(y.sum()), oa=float(accuracy_score(y, p)), bal_acc=float(balanced_accuracy_score(y, p)) if len(np.unique(y)) > 1 else None,
                f1_pine=float(f1_score(y, p, zero_division=0)), precision_pine=float(precision_score(y, p, zero_division=0)), recall_pine=float(recall_score(y, p, zero_division=0)),
                f1_broadleaf=float(f1_score(1 - y, 1 - p, zero_division=0)), precision_broadleaf=float(precision_score(1 - y, 1 - p, zero_division=0)), recall_broadleaf=float(recall_score(1 - y, 1 - p, zero_division=0)),
                macro_f1=float(f1_score(y, p, average='macro', zero_division=0)), confusion=confusion_matrix(y, p, labels=[0, 1]).tolist(), confusion_note='rows=true [broadleaf,pine], cols=pred [broadleaf,pine]')

def main():
    ap = argparse.ArgumentParser()
    for k in ['train-feat', 'train-labels', 'train-lidar', 'vlm', 'deploy-feat', 'deploy-lidar', 'out']: ap.add_argument('--' + k, required=k not in ('train-lidar', 'deploy-lidar'))
    ap.add_argument('--gold-split-csv'); ap.add_argument('--add-region-pine', action='store_true'); ap.add_argument('--block', default='S2+LIDAR+GEOM'); ap.add_argument('--nominal', type=float, default=0.90); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    # ---- training table ----
    tr = pd.read_parquet(a.train_feat)
    if a.train_lidar: tr = tr.merge(pd.read_parquet(a.train_lidar), on='pid', how='left')
    lab = pd.read_parquet(a.train_labels).drop(columns='geometry')[['pid', 'label_cls', 'provenance', 'label_conf']]
    tr = tr.drop(columns=[c for c in ['label_cls', 'provenance', 'label_conf'] if c in tr.columns]).merge(lab, on='pid', how='left')
    vlm = pd.read_csv(a.vlm); vlm['cls'] = vlm.cls.str.strip().str.lower(); gold = vlm[(vlm.confidence >= 3) & vlm.cls.isin(['pine', 'broadleaf'])].set_index('pid')['cls']
    tr['gold_cls'] = tr.pid.map(gold)
    tr['y'] = np.where(tr.gold_cls.notna(), (tr.gold_cls == 'pine').astype(float), np.where(tr.provenance.isin(WEAK_PINE), 1.0, np.where(tr.provenance.isin(WEAK_BROAD), 0.0, np.nan)))
    tr['w'] = np.where(tr.gold_cls.notna(), 1.0, tr.label_conf.fillna(0))
    tr['src'] = np.where(tr.gold_cls.notna(), 'gold', tr.provenance.fillna(''))
    if a.gold_split_csv and os.path.exists(a.gold_split_csv):
        gs = pd.read_csv(a.gold_split_csv); calib = set(gs[gs.split == 'CALIB'].pid); tr.loc[tr.pid.isin(calib) & (tr.src == 'gold'), 'src'] = 'gold_calib'
    pool = tr[tr.y.notna()].copy(); fc = block_cols(pool.columns, a.block)
    log('training pool', len(pool), 'pine', int(pool.y.sum()), 'gold', int((pool.src == 'gold').sum()), 'features', len(fc), 'block', a.block)
    pool['blk'] = (np.floor(pool.cxm / 5000).astype(int).astype(str) + '_' + np.floor(pool.cym / 5000).astype(int).astype(str))
    y = pool.y.values.astype(int); cw = {1: len(y) / (2 * max(y.sum(), 1)), 0: len(y) / (2 * max((1 - y).sum(), 1))}; w = pool.w.values * np.array([cw[v] for v in y])
    X = pool[fc].astype('float32').values
    mk = lambda: xgb.XGBClassifier(n_estimators=500, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.6, tree_method='hist', n_jobs=8, random_state=a.seed)
    # ---- out-of-fold probabilities (5 km blocks) for honest CV metrics + conformal calibration ----
    oof = np.full(len(pool), np.nan)
    for trn, te in GroupKFold(n_splits=5).split(X, y, pool.blk.values):
        m = mk(); m.fit(X[trn], y[trn], sample_weight=w[trn]); oof[te] = m.predict_proba(X[te])[:, 1]
    p = (oof >= 0.5).astype(int)
    res = {'block': a.block, 'n_features': len(fc), 'train_pool': {'n': int(len(pool)), 'n_pine': int(y.sum()), 'by_src': pool.src.value_counts().to_dict()},
           'cv_oof_all_pool_5km_blocked': metr(y, p)}
    g = pool.src == 'gold'
    if g.sum() >= 10: res['cv_oof_gold_only'] = metr(y[g], p[g])
    for wb, s in pool.assign(pred=p).groupby('wbin3' if 'wbin3' in pool.columns else pd.cut(pool.width_px, [0, 3.0, 5.4, 1e9], labels=['B1', 'B2', 'B3']).astype(str)):
        res.setdefault('cv_oof_by_width_bin', {})[str(wb)] = metr(s.y.values.astype(int), s.pred.values)
    res['cv_oof_by_src'] = {sname: {'n': int(len(s)), 'acc': float((s.pred == s.y).mean())} for sname, s in pool.assign(pred=p).groupby('src')}
    # conformal quantiles (Mondrian) from OOF scores
    q = {}
    for c in [0, 1]:
        nc = 1 - np.where(c == 1, oof[y == c], 1 - oof[y == c]); n = len(nc); q[c] = float(np.quantile(nc, min(1.0, np.ceil((n + 1) * a.nominal) / n))) if n else 1.0
    in0, in1 = oof <= q[0], (1 - oof) <= q[1]; size = in0.astype(int) + in1.astype(int); covered = np.where(y == 1, in1, in0)
    res['conformal'] = {'nominal': a.nominal, 'q_broadleaf': q[0], 'q_pine': q[1], 'oof_coverage_all': float(covered.mean()), 'oof_coverage_gold': float(covered[g].mean()) if g.any() else None,
                        'frac_singleton': float((size == 1).mean()), 'acc_on_singletons': float((p[size == 1] == y[size == 1]).mean()) if (size == 1).any() else None, 'frac_abstain': float((size != 1).mean())}
    log('CV OOF all:', {k: round(v, 3) if isinstance(v, float) else v for k, v in res['cv_oof_all_pool_5km_blocked'].items() if k not in ('confusion', 'confusion_note')})
    if 'cv_oof_gold_only' in res: log('CV OOF gold:', {k: round(v, 3) if isinstance(v, float) else v for k, v in res['cv_oof_gold_only'].items() if k not in ('confusion', 'confusion_note')})
    log('conformal:', res['conformal'])
    # ---- deployment-domain weak-label check (pilot-trained model vs region ABARES softwood patches) ----
    dp0 = pd.read_parquet(a.deploy_feat)
    if a.deploy_lidar: dp0 = dp0.merge(pd.read_parquet(a.deploy_lidar), on='pid', how='left')
    for c in fc:
        if c not in dp0.columns: dp0[c] = np.nan
    rp = dp0[dp0.provenance.isin(WEAK_PINE)] if 'provenance' in dp0.columns else dp0.iloc[0:0]
    if len(rp):
        pilot_model = mk(); pilot_model.fit(X, y, sample_weight=w)
        Xr = rp[fc].astype('float32').values; okr = np.isfinite(Xr).mean(1) > 0.5
        pr = pilot_model.predict_proba(Xr[okr])[:, 1]
        res['deployment_domain_check'] = {'n_region_abares_pine': int(okr.sum()), 'pilot_model_pine_recall': float((pr >= 0.5).mean()),
            'by_provenance': {pv: float((pilot_model.predict_proba(rp[fc].astype('float32').values[(rp.provenance == pv).values & okr])[:, 1] >= 0.5).mean()) for pv in rp.provenance.unique() if ((rp.provenance == pv).values & okr).sum()}}
        log('deployment-domain check (pilot model on region ABARES pine):', res['deployment_domain_check'])
        if a.add_region_pine:
            add = rp[okr].copy(); add['y'] = 1.0; add['w'] = add.label_conf.fillna(0.9).values; add['src'] = 'region_' + add.provenance
            Xa = add[fc].astype('float32').values; ya = np.ones(len(add), int); wa = add.w.values * cw[1]
            X = np.vstack([X, Xa]); y = np.concatenate([y, ya]); w = np.concatenate([w, wa]); res['train_pool']['added_region_pine'] = int(len(add)); log('added region ABARES pine to final pool:', len(add))
    # ---- final model on the full pool ----
    final = mk(); final.fit(X, y, sample_weight=w); final.save_model(os.path.join(a.out, 'final_model.json'))
    imp = pd.Series(final.feature_importances_, index=fc).sort_values(ascending=False); imp.head(40).to_csv(os.path.join(a.out, 'feature_importance_top40.csv')); res['top_features'] = imp.head(15).round(4).to_dict()
    # ---- deploy ----
    dp = pd.read_parquet(a.deploy_feat)
    if a.deploy_lidar: dp = dp.merge(pd.read_parquet(a.deploy_lidar), on='pid', how='left')
    for c in fc:
        if c not in dp.columns: dp[c] = np.nan
    Xd = dp[fc].astype('float32').values; has = np.isfinite(Xd).mean(1) > 0.5
    prob = np.full(len(dp), np.nan); prob[has] = final.predict_proba(Xd[has])[:, 1]
    in0, in1 = prob <= q[0], (1 - prob) <= q[1]; size = np.where(has, in0.astype(int) + in1.astype(int), 0)
    cls = np.where(~has, 'other-unknown', np.where(size != 1, 'other-unknown', np.where(prob >= 0.5, 'pine', 'broadleaf-unresolved')))
    dp['p_pine'] = prob; dp['conf_set_size'] = size; dp['species_group'] = cls; dp['confidence'] = np.where(has, np.abs(prob - 0.5) * 2, 0.0)
    dp['species_code'] = dp.species_group.map({'pine': 1, 'broadleaf-unresolved': 2, 'other-unknown': 3})
    res['deploy'] = {'n': int(len(dp)), 'n_with_features': int(has.sum()), 'class_counts': dp.species_group.value_counts().to_dict(),
                     'by_category': {k: s.species_group.value_counts().to_dict() for k, s in dp.groupby('category_name')},
                     'by_width_bin': {k: s.species_group.value_counts().to_dict() for k, s in dp.groupby('width_bin')}}
    log('deployed:', res['deploy']['class_counts'])
    keep = ['pid', 'tile', 'label', 'box', 'category_id', 'category_name', 'width_px', 'width_bin', 'cxm', 'cym', 'abares_soft_frac', 'provenance', 'p_pine', 'conf_set_size', 'confidence', 'species_group', 'species_code']
    keep = [k for k in keep if k in dp.columns]
    dp[keep].to_parquet(os.path.join(a.out, 'predictions.parquet')); dp[keep].to_csv(os.path.join(a.out, 'predictions.csv'), index=False)
    json.dump(res, open(os.path.join(a.out, 'deploy_metrics.json'), 'w'), indent=2, default=float)
    pool.assign(oof_p=oof, pred=p)[['pid', 'src', 'y', 'oof_p', 'pred', 'blk']].to_csv(os.path.join(a.out, 'train_pool_oof.csv'), index=False)
    log('wrote', a.out)

if __name__ == '__main__':
    main()
