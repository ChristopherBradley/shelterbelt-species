#!/usr/bin/env python3
"""Reduced Idea 8 — pre-registered acacia separability bound.
usage: python acacia_separability.py FEATURES_PARQUET OUT_JSON [--gold CSV]
Acacia-associated set: ala_acacia_n30 >= 1 (and, if --gold given, VLM acacia_present == 'yes' at confidence >= 2).
Pure-eucalypt set: SVTM_eucalypt_PCT & ala_acacia_n30 == 0 & dist_soft_m > 200 (and VLM acacia_present == 'no' if gold given).
For every (month x index) pair: AUC (acacia vs eucalypt) and Jeffries-Matusita distance; block-bootstrap CI on the max AUC.
"""
import sys, json, re, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
feats, out = sys.argv[1], sys.argv[2]; gold = sys.argv[4] if len(sys.argv) > 4 and sys.argv[3] == '--gold' else None
df = pd.read_parquet(feats)
aca = (df.ala_acacia_n30 >= 1)
euc = (df.provenance == 'SVTM_eucalypt_PCT') & (df.ala_acacia_n30 == 0) & (df.dist_soft_m > 200)
if gold:
    gd = pd.read_csv(gold); gd = gd[gd.confidence >= 2]
    aca = aca | df.pid.isin(gd[gd.acacia_present.str.lower() == 'yes'].pid)
    euc = euc & ~df.pid.isin(gd[gd.acacia_present.str.lower() == 'yes'].pid)
idx_cols = [c for c in df.columns if re.match(r's2_m\d\d_(ndvi|ndre1|ndyi|nbr|ndmi|cire|evi2)$', c)]
A, E = df[aca], df[euc]
res = {'n_acacia': int(len(A)), 'n_eucalypt': int(len(E)), 'pairs': {}}
if len(A) < 5 or len(E) < 20 or not idx_cols:
    res['verdict'] = 'INSUFFICIENT (n_acacia < 5 or no features)'; json.dump(res, open(out, 'w'), indent=2); print(res); sys.exit(0)
def jm(a, b):
    ma, mb, va, vb = a.mean(), b.mean(), a.var() + 1e-9, b.var() + 1e-9
    bh = 0.125 * (ma - mb) ** 2 / ((va + vb) / 2) + 0.5 * np.log(((va + vb) / 2) / np.sqrt(va * vb)); return float(2 * (1 - np.exp(-bh)))
best = None
for c in idx_cols:
    a, e = A[c].dropna(), E[c].dropna()
    if len(a) < 5 or len(e) < 20: continue
    y = np.r_[np.ones(len(a)), np.zeros(len(e))]; x = np.r_[a.values, e.values]
    auc = roc_auc_score(y, x); auc = max(auc, 1 - auc)
    res['pairs'][c] = {'auc': float(auc), 'jm': jm(a.values, e.values), 'n_a': int(len(a)), 'n_e': int(len(e))}
    if best is None or auc > best[1]: best = (c, auc)
# block bootstrap on the best pair (5 km blocks)
c = best[0]; blk = (np.floor(df.cxm / 5000).astype(int).astype(str) + '_' + np.floor(df.cym / 5000).astype(int).astype(str))
sub = pd.concat([A.assign(y=1), E.assign(y=0)]); sub['blk'] = blk.reindex(sub.index).values; sub = sub[[c, 'y', 'blk']].dropna()
rng = np.random.default_rng(0); ub = sub.blk.unique(); vals = []
for _ in range(500):
    bs = rng.choice(ub, len(ub), replace=True); s = pd.concat([sub[sub.blk == b] for b in bs])
    if s.y.nunique() < 2: continue
    v = roc_auc_score(s.y, s[c]); vals.append(max(v, 1 - v))
ci = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [None, None]
res['best'] = {'pair': c, 'auc': float(best[1]), 'ci95': ci}
res['verdict'] = ('MIXED CLASS NOT TRAINED (max AUC < 0.65 with CI excluding 0.75, or n_acacia < 30)' if (best[1] < 0.65 and (ci[1] is None or ci[1] < 0.75)) or len(A) < 30 else 'MIXED CLASS ELIGIBLE FOR 3-CLASS RUN')
json.dump(res, open(out, 'w'), indent=2); print(json.dumps({k: v for k, v in res.items() if k != 'pairs'}, indent=1))
