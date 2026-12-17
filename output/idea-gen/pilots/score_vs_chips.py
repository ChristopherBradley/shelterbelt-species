#!/usr/bin/env python3
"""Score any deploy's predictions against the photo-interpreted chip test set.
Lets v4b, v5 and v6 be compared on exactly the same rows, rather than on whatever
test set happened to exist when each was trained.
usage: python score_vs_chips.py CHIPS_CSV NAME=predictions.parquet [NAME=... ...]
"""
import sys, os, numpy as np, pandas as pd, geopandas as gpd
from sklearn.metrics import confusion_matrix
CL=['eucalypt','other_exotic','pine']
args=[a for a in sys.argv[1:] if not a.startswith('--')]
opts=dict(a[2:].split('=',1) for a in sys.argv[1:] if a.startswith('--'))
ch=pd.read_csv(args[0])
ch=ch[ch.cls.isin(CL)&(pd.to_numeric(ch.confidence,errors='coerce')>=2)][['pid','cls']]
print(f"chip test set: {len(ch)} rows -> {ch.cls.value_counts().to_dict()}")
# Optional spatial buffer: drop test chips lying within R metres of any training label in the given
# file. 13% of the v6 photo-interp labels sit within 1 km of a chip, which can inflate the test.
if 'buffer-from' in opts:
    R=float(opts.get('buffer-m', 1000))
    g=gpd.read_parquet(opts.get('patches','/g/data/xe2/cb8590/shelterbelt_species/data/labels/region_patches_canberra.parquet'))[['pid','cxm','cym']].set_index('pid')
    tr=pd.read_csv(opts['buffer-from'])
    T=g.reindex(tr.pid).dropna(); C=g.reindex(ch.pid).dropna()
    d=np.sqrt((C.cxm.values[:,None]-T.cxm.values[None,:])**2+(C.cym.values[:,None]-T.cym.values[None,:])**2)
    keep=set(C.index[d.min(axis=1)>=R])
    before=len(ch); ch=ch[ch.pid.isin(keep)]
    print(f"spatial buffer {R:.0f} m from {os.path.basename(opts['buffer-from'])}: dropped {before-len(ch)}, kept {len(ch)} -> {ch.cls.value_counts().to_dict()}")
print()
rows=[]
for spec in args[1:]:
    name,path=spec.split('=',1)
    p=pd.read_parquet(path)
    col='species_group' if 'species_group' in p.columns else ('pred' if 'pred' in p.columns else None)
    if col is None:
        pr=p[['p_eucalypt','p_other_exotic','p_pine']].values
        p['_pred']=[CL[i] for i in pr.argmax(1)]; col='_pred'
    m=ch.merge(p[['pid',col]],on='pid',how='inner')
    m=m[m[col].isin(CL)]
    if len(m)==0: print(f"{name}: no overlap"); continue
    y,yh=m.cls.values,m[col].values
    oa=(y==yh).mean()
    per={}
    for c in CL:
        tp=((y==c)&(yh==c)).sum(); fp=((y!=c)&(yh==c)).sum(); fn=((y==c)&(yh!=c)).sum()
        pre=tp/(tp+fp) if tp+fp else 0.0; rec=tp/(tp+fn) if tp+fn else 0.0
        f1=2*pre*rec/(pre+rec) if pre+rec else 0.0
        per[c]=(int((y==c).sum()),pre,rec,f1)
    mf1=np.mean([per[c][3] for c in CL])
    rows.append((name,len(m),oa,mf1,per))
    print(f"=== {name}  n={len(m)}  OA={oa:.3f}  macro-F1={mf1:.3f}")
    print(f"{'class':<14}{'n':>4}{'prec':>8}{'rec':>8}{'F1':>8}")
    for c in CL:
        n,pre,rec,f1=per[c]; print(f"{c:<14}{n:>4}{pre:>8.3f}{rec:>8.3f}{f1:>8.3f}")
    print("confusion (rows=true, cols=pred, order "+",".join(CL)+"):")
    print(confusion_matrix(y,yh,labels=CL))
    print()
if len(rows)>1:
    print("=== comparison on identical rows ===")
    print(f"{'model':<10}{'n':>5}{'OA':>8}{'macroF1':>9}" + "".join(f"{c[:9]+'F1':>12}" for c in CL))
    for name,n,oa,mf1,per in rows:
        print(f"{name:<10}{n:>5}{oa:>8.3f}{mf1:>9.3f}" + "".join(f"{per[c][3]:>12.3f}" for c in CL))
