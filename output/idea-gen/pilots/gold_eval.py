#!/usr/bin/env python3
"""Pre-registered gold-set evaluation (PREREGISTRATION.md).
Train on WEAK labels (ABARES pine / SVTM broadleaf) in blocks not held out; score ONLY gold (VLM confidence-3) patches
in the held-out 5 km blocks; per width-bin F1 with block bootstrap; ±1 px shift envelope; conformal coverage (S6).

usage: python gold_eval.py --feat feat_shift0.parquet [--feat-x feat_shiftx.parquet --feat-y feat_shifty.parquet]
                           [--lidar lidar.parquet] --labels labels.parquet --vlm vlm_labels.csv --out OUT_DIR [--box A]
"""
import argparse, json, os, time, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, balanced_accuracy_score, confusion_matrix, precision_score, recall_score, accuracy_score
import xgboost as xgb
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
GEOM = ['area', 'perimeter', 'ellipse_length', 'ellipse_width', 'orientation_degrees', 'skeleton_width', 'skeleton_length']
WEAK_PINE = {'ABARES_soft_interior', 'ABARES_soft_edge'}; WEAK_BROAD = {'SVTM_eucalypt_PCT'}

def load(a):
    df = pd.read_parquet(a.feat)
    if a.lidar: df = df.merge(pd.read_parquet(a.lidar), on='pid', how='left')
    lab = pd.read_parquet(a.labels).drop(columns='geometry') if a.labels else None
    if lab is not None:  # refresh label columns from (possibly newer) labels file
        keep = [c for c in ['label_cls', 'provenance', 'label_conf', 'ala_pinus_n30', 'ala_eucalyptus_n30', 'ala_acacia_n30', 'adjacent_pine_candidate', 'dist_soft_m', 'soft_depth_m'] if c in lab.columns]
        df = df.drop(columns=[c for c in keep if c in df.columns]).merge(lab[['pid'] + keep], on='pid', how='left')
    vlm = pd.read_csv(a.vlm) if a.vlm and os.path.exists(a.vlm) else pd.DataFrame(columns=['pid', 'cls', 'confidence'])
    vlm['cls'] = vlm['cls'].astype(str).str.strip().str.lower()
    gold = vlm[(vlm.confidence >= 3) & vlm.cls.isin(['pine', 'broadleaf'])].drop_duplicates('pid').set_index('pid')['cls']
    if a.gold_split_csv and os.path.exists(a.gold_split_csv):
        gs = pd.read_csv(a.gold_split_csv); keep_p = set(gs[gs.split == 'GOLD'].pid); gold = gold[gold.index.isin(keep_p)]; log('gold restricted to GOLD split:', len(gold))
    df['gold_cls'] = df.pid.map(gold)
    df['weak_cls'] = np.where(df.provenance.isin(WEAK_PINE), 'pine', np.where(df.provenance.isin(WEAK_BROAD), 'broadleaf', None))
    df['wbin3'] = pd.cut(df.width_px, [0, 3.0, 5.4, 1e9], labels=['B1', 'B2', 'B3']).astype(str)
    df['blk'] = (np.floor(df.cxm / 5000).astype(int).astype(str) + '_' + np.floor(df.cym / 5000).astype(int).astype(str))
    if a.box: df = df[df.box == a.box]
    return df

def blocks_for(df):
    cols = df.columns
    B = {'GEOM': GEOM,
         'S2': [c for c in cols if c.startswith('s2_') and not c.endswith('_npx') and 'nobs' not in c],
         'TES': [c for c in cols if c.startswith('tes_') and c.endswith('_mean')],
         'TESMED': [c for c in cols if c.startswith('tes_') and c.endswith('_median')],
         'TESCORE': [c for c in cols if c.startswith('tescore_')],
         'TESSTATS': [c for c in cols if c.startswith('tes_') and c.endswith('_mean')] + [c for c in cols if c.startswith('tesstat_')],
         'LIDAR': [c for c in cols if c.startswith('lidar_') and c not in ('lidar_has', 'lidar_npx')],
         'PCOV': [c for c in cols if c.startswith('lidar_pcover')]}
    B['S2+PCOV'] = B['S2'] + B['PCOV']; B['S2+GEOM'] = B['S2'] + GEOM; B['S2+LIDAR'] = B['S2'] + B['LIDAR']
    B['TES+GEOM'] = B['TES'] + GEOM; B['S2+TES'] = B['S2'] + B['TES']; B['ALL'] = B['S2'] + B['TES'] + B['LIDAR'] + GEOM
    return {k: v for k, v in B.items() if len(v) > 0}

def heads(seed=0):
    return {'xgb': lambda: xgb.XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.6, tree_method='hist', n_jobs=8, random_state=seed),
            'logit': lambda: make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=0.5, max_iter=2000, class_weight='balanced')),
            'mlp': lambda: make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-2, max_iter=600, random_state=seed))}

def gold_cv(df, fc, head, n_splits=5):
    """GroupKFold over 5 km blocks: train on weak rows outside held-out blocks, predict gold rows inside them."""
    weak = df[df.weak_cls.notna()]; gold = df[df.gold_cls.notna()]
    if len(gold) < 10 or weak.weak_cls.nunique() < 2: return None
    blocks = np.array(sorted(set(weak.blk) | set(gold.blk))); rng = np.random.default_rng(0); rng.shuffle(blocks)
    folds = np.array_split(blocks, n_splits)
    prob = pd.Series(np.nan, index=gold.index); wprob = pd.Series(np.nan, index=weak.index)
    for te_blocks in folds:
        te_b = set(te_blocks); tr = weak[~weak.blk.isin(te_b)]; te = gold[gold.blk.isin(te_b)]; tew = weak[weak.blk.isin(te_b)]
        if len(te) == 0 and len(tew) == 0: continue
        if tr.weak_cls.nunique() < 2: continue
        X = tr[fc].astype('float32').values; y = (tr.weak_cls == 'pine').astype(int).values
        w = tr.label_conf.values * np.where(y == 1, len(y) / (2 * max(y.sum(), 1)), len(y) / (2 * max((1 - y).sum(), 1)))
        clf = head()
        try: clf.fit(X, y, **({'sample_weight': w} if isinstance(clf, xgb.XGBClassifier) else {}))
        except TypeError: clf.fit(X, y)
        if len(te): prob.loc[te.index] = clf.predict_proba(te[fc].astype('float32').values)[:, 1]
        if len(tew): wprob.loc[tew.index] = clf.predict_proba(tew[fc].astype('float32').values)[:, 1]
    return prob, wprob

def metr(y, p):
    if len(y) == 0: return {}
    return dict(n=int(len(y)), n_pine=int(y.sum()), f1_pine=float(f1_score(y, p, zero_division=0)), bal_acc=float(balanced_accuracy_score(y, p)) if len(np.unique(y)) > 1 else None,
                oa=float(accuracy_score(y, p)), precision_pine=float(precision_score(y, p, zero_division=0)), recall_pine=float(recall_score(y, p, zero_division=0)),
                f1_broadleaf=float(f1_score(1 - y, 1 - p, zero_division=0)), confusion=confusion_matrix(y, p, labels=[0, 1]).tolist())

def boot(y, p, blk, n=1000, seed=0):
    rng = np.random.default_rng(seed); ub = np.unique(blk); v = []
    for _ in range(n):
        bs = rng.choice(ub, len(ub), replace=True); idx = np.concatenate([np.where(blk == b)[0] for b in bs])
        if len(np.unique(y[idx])) < 2: continue
        v.append(f1_score(y[idx], p[idx], zero_division=0))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else [None, None]

def evaluate(df, name, fc, head_name, head):
    r = gold_cv(df, fc, head)
    if r is None: return None
    prob, wprob = r; g = df.loc[prob.dropna().index]; y = (g.gold_cls == 'pine').astype(int).values; p = (prob.loc[g.index].values >= 0.5).astype(int)
    out = {'overall': metr(y, p), 'f1_ci': boot(y, p, g.blk.values), 'by_bin': {}}
    for wb in ['B1', 'B2', 'B3']:
        m = (g.wbin3 == wb).values
        if m.sum() >= 5: out['by_bin'][wb] = metr(y[m], p[m]) | {'f1_ci': boot(y[m], p[m], g.blk.values[m])}
    out['by_provenance'] = {pv: {'n': int(len(s)), 'acc': float((( (s.gold_cls == 'pine').astype(int)) == (prob.loc[s.index] >= 0.5).astype(int)).mean())} for pv, s in g.groupby(g.provenance.fillna('none'))}
    # conformal (S6): calibrate on out-of-fold weak scores, test coverage on gold at nominal 0.90, Mondrian by class
    wk = df.loc[wprob.dropna().index]; sc = wprob.loc[wk.index].values; yw = (wk.weak_cls == 'pine').astype(int).values
    if len(wk) > 50:
        q = {}
        for c in [0, 1]:
            nc = 1 - np.where(c == 1, sc[yw == c], 1 - sc[yw == c]); n = len(nc)
            q[c] = float(np.quantile(nc, min(1.0, np.ceil((n + 1) * 0.90) / n))) if n else 1.0
        pg = prob.loc[g.index].values
        in0 = pg <= q[0]; in1 = (1 - pg) <= q[1]   # nonconformity = 1 - p(class); class in set iff nonconformity <= class quantile
        size = in0.astype(int) + in1.astype(int); covered = np.where(y == 1, in1, in0)
        single = size == 1; acc_single = float((p[single] == y[single]).mean()) if single.any() else None
        out['conformal_090'] = {'q_broadleaf': q[0], 'q_pine': q[1], 'gold_coverage': float(covered.mean()), 'mean_set_size': float(size.mean()),
                                'frac_singleton': float(single.mean()), 'acc_on_singletons': acc_single, 'frac_abstain': float((size != 1).mean())}
    log(f"{name:9s}/{head_name:5s} gold n={out['overall']['n']} F1pine={out['overall']['f1_pine']:.3f} CI={out['f1_ci']} bal_acc={out['overall']['bal_acc']} bins={ {k: round(v['f1_pine'],3) for k,v in out['by_bin'].items()} }" + (f" conf_cov={out['conformal_090']['gold_coverage']:.3f} abst={out['conformal_090']['frac_abstain']:.2f}" if 'conformal_090' in out else ''))
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--feat', required=True); ap.add_argument('--feat-x'); ap.add_argument('--feat-y'); ap.add_argument('--lidar'); ap.add_argument('--labels'); ap.add_argument('--vlm'); ap.add_argument('--gold-split-csv', help='vlm_labels_joined.csv: restrict gold to split==GOLD (pre-registered random draw)'); ap.add_argument('--out', required=True); ap.add_argument('--box'); ap.add_argument('--heads', default='xgb,logit,mlp'); ap.add_argument('--only-blocks', help='comma list to restrict feature blocks')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    df = load(a); B = blocks_for(df); H = heads()
    if a.only_blocks: keep = set(a.only_blocks.split(',')); B = {k: v for k, v in B.items() if k in keep}
    ng = int(df.gold_cls.notna().sum()); log('rows', len(df), 'weak', int(df.weak_cls.notna().sum()), 'gold', ng, 'gold by bin', df[df.gold_cls.notna()].wbin3.value_counts().to_dict(), 'gold pine', int((df.gold_cls == 'pine').sum()))
    res = {'n_gold': ng, 'gold_by_bin': df[df.gold_cls.notna()].wbin3.value_counts().to_dict(), 'blocks': {}}
    for name, fc in B.items():
        for hn in a.heads.split(','):
            r = evaluate(df, name, fc, hn, H[hn])
            if r: res['blocks'][f'{name}/{hn}'] = r
    # shift envelope
    for tag, path in [('shift_x', a.feat_x), ('shift_y', a.feat_y)]:
        if not path: continue
        a2 = argparse.Namespace(**vars(a)); a2.feat = path; d2 = load(a2); B2 = blocks_for(d2); res[tag] = {}
        for name in ['S2', 'TES', 'S2+LIDAR']:
            if name in B2:
                r = evaluate(d2, name + '@' + tag, B2[name], 'xgb', H['xgb'])
                if r: res[tag][name] = {'overall_f1': r['overall']['f1_pine'], 'by_bin': {k: v['f1_pine'] for k, v in r['by_bin'].items()}}
    json.dump(res, open(os.path.join(a.out, 'gold_eval.json'), 'w'), indent=2); log('wrote', a.out)

if __name__ == '__main__':
    main()
