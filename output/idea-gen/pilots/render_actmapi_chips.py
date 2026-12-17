#!/usr/bin/env python3
"""Render ACTmapi aerial chips (0.075 m, ACT Government ImageServer) for ACT patches, with the patch outline.
Used to photo-interpret ACT-crown-labelled patches at ~3x the resolution of Esri Wayback.
usage: python render_actmapi_chips.py LABELS_PARQUET OUT_DIR [--n 140] [--capture 2021_12_full_75mm] [--seed 5]
"""
import os, sys, io, time, argparse, numpy as np, pandas as pd, geopandas as gpd, requests, pyproj
from PIL import Image, ImageDraw
from shapely.ops import transform as stransform
t0=time.time(); log=lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
BASE="https://data4.actmapi.act.gov.au/arcgis/rest/services/ACT_IMAGERY_MGA2020/{cap}/ImageServer/exportImage"
ap=argparse.ArgumentParser(); ap.add_argument('labels'); ap.add_argument('out')
ap.add_argument('--n',type=int,default=140); ap.add_argument('--capture',default='2021_12_full_75mm'); ap.add_argument('--seed',type=int,default=5)
ap.add_argument('--half',type=float,default=80.0)
a=ap.parse_args(); os.makedirs(os.path.join(a.out,'chips'),exist_ok=True)
S=requests.Session(); S.headers['User-Agent']='shelterbelt-species/0.3'
g=gpd.read_parquet(a.labels); g=g[g.skeleton_length>=5]
# ACT extent in EPSG:3577 (approximate bbox of the ACT)
to3577=pyproj.Transformer.from_crs(4326,3577,always_xy=True)
ax0,ay0=to3577.transform(148.75,-35.92); ax1,ay1=to3577.transform(149.40,-35.12)
inact=(g.cxm.between(min(ax0,ax1),max(ax0,ax1)))&(g.cym.between(min(ay0,ay1),max(ay0,ay1)))
cand=g[inact].copy(); log("patches inside ACT bbox:",len(cand),"| by provenance:",cand.provenance.value_counts().to_dict())
# stratify: ACT crown classes + ABARES pine + unlabelled, across width bins
strata={'crown_eucalypt':cand[(cand.provenance=='ACT_crown')&(cand.label_cls=='eucalypt')],
        'crown_exotic':  cand[(cand.provenance=='ACT_crown')&(cand.label_cls=='other_exotic')],
        'crown_pine':    cand[(cand.provenance=='ACT_crown')&(cand.label_cls=='pine')],
        'register':      cand[cand.provenance=='ACT_register'],
        'abares_pine':   cand[cand.provenance.str.startswith('ABARES')],
        'unlabelled':    cand[cand.label_cls=='unlabelled']}
rows=[]; per=max(1,a.n//max(len([s for s in strata.values() if len(s)]),1))
for nm,sub in strata.items():
    if len(sub)==0: continue
    take=sub.sample(min(per,len(sub)),random_state=a.seed)
    rows+=[(nm,p) for p in take.pid]
rng=np.random.default_rng(a.seed); rng.shuffle(rows)
sel=cand.set_index('pid').loc[[p for _,p in rows]].copy(); sel['stratum']=[s for s,_ in rows]
log("sampled",len(sel),"|",sel.stratum.value_counts().to_dict())
to7855=pyproj.Transformer.from_crs(3577,7855,always_xy=True).transform
ipath=os.path.join(a.out,'chip_index.csv')
done=set(pd.read_csv(ipath).pid) if os.path.exists(ipath) else set()
PIX=0.15; n=0
for stratum,pid in rows:
    if pid in done: continue
    r=sel.loc[pid]
    if isinstance(r,pd.DataFrame): r=r.iloc[0]
    foot=stransform(to7855,r.geometry); cx,cy=foot.centroid.x, foot.centroid.y
    bbox=f"{cx-a.half},{cy-a.half},{cx+a.half},{cy+a.half}"
    size=int(2*a.half/PIX)
    fn=os.path.join(a.out,'chips',pid.replace(':','_')+'.png')
    ok=False
    if os.path.exists(fn) and os.path.getsize(fn)>2000: ok=True
    else:
        for att in range(3):
            try:
                resp=S.get(BASE.format(cap=a.capture),params={'bbox':bbox,'bboxSR':7855,'imageSR':7855,'size':f"{size},{size}",
                           'format':'png','interpolation':'RSP_BilinearInterpolation','f':'image'},timeout=90)
                if resp.status_code==200 and len(resp.content)>2000:
                    im=Image.open(io.BytesIO(resp.content)).convert('RGB')
                    d=ImageDraw.Draw(im)
                    def px(X,Y): return ((X-(cx-a.half))/PIX, ((cy+a.half)-Y)/PIX)
                    for gm in getattr(foot,'geoms',[foot]):
                        d.line([px(*c) for c in gm.exterior.coords],fill=(255,255,0),width=2)
                    sb=int(20/PIX); d.line([(12,im.height-14),(12+sb,im.height-14)],fill=(255,255,255),width=4)
                    d.text((14,im.height-34),'20 m',fill=(255,255,255))
                    im.save(fn); ok=True; break
            except Exception: time.sleep(2*(att+1))
    row=dict(pid=pid,stratum=stratum,weak_label=r.label_cls,provenance=r.provenance,width_px=float(r.width_px),
             width_bin=r.width_bin,category_name=r.category_name,capture=a.capture,pixel_m=PIX,png=fn if ok else '')
    pd.DataFrame([row]).to_csv(ipath,mode='a',header=not os.path.exists(ipath),index=False); n+=1
    if n%20==0: log("rendered",n,"ok so far",sum(1 for _ in open(ipath))-1)
log("done; index rows",len(pd.read_csv(ipath)),"chips on disk",len(os.listdir(os.path.join(a.out,'chips'))))
