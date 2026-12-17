#!/usr/bin/env python3
"""Render Esri Wayback chips for a stratified sample of REGION patches (independent validation set).
Strata are chosen from label provenance (independent of the model) so the draw is not circular.
usage: python render_region_chips.py LABELS_PARQUET OUT_DIR [--n-per 50] [--seed 7]
"""
import os, sys, io, math, time, argparse, numpy as np, pandas as pd, geopandas as gpd, requests, pyproj
from PIL import Image, ImageDraw
from shapely.ops import transform as stransform
t0=time.time(); log=lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
TILE="https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/{rel}/{z}/{y}/{x}"
CFG="https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
S=requests.Session(); S.headers['User-Agent']='shelterbelt-species/0.2'
ap=argparse.ArgumentParser(); ap.add_argument('labels'); ap.add_argument('out'); ap.add_argument('--n-per',type=int,default=50); ap.add_argument('--seed',type=int,default=7)
ap.add_argument('--pids',default=None,help='CSV with pid+stratum columns; bypasses the built-in strata')
a=ap.parse_args(); os.makedirs(os.path.join(a.out,'chips'),exist_ok=True)
g=gpd.read_parquet(a.labels); g=g[g.skeleton_length>=5]
strata={
 'pine_abares':   g[g.provenance.isin(['ABARES_soft_interior','ABARES_soft_edge'])],
 'euc_actcrown':  g[(g.provenance=='ACT_crown')&(g.label_cls=='eucalypt')],
 'exotic_actcrown':g[(g.provenance=='ACT_crown')&(g.label_cls=='other_exotic')],
 'euc_svtm':      g[g.provenance=='SVTM_eucalypt_PCT'],
 'unlabelled_farm':g[(g.label_cls=='unlabelled')&(g.category_name.isin(['Trees next to Roads','Linear Patches','Trees in Gullies']))],
 'unlabelled_other':g[(g.label_cls=='unlabelled')&(g.category_name=='Non-linear Patches')],
}
rng=np.random.default_rng(a.seed); rows=[]
if a.pids:
    # explicit frame (used for the generalisation test set outside the training region)
    fr=pd.read_csv(a.pids)
    have=set(g.pid); fr=fr[fr.pid.isin(have)]
    rows=[(st,wb,p) for st,wb,p in zip(fr.stratum, fr.width_bin, fr.pid)]
    log("explicit frame:",len(rows),"of",len(pd.read_csv(a.pids)),"pids found in the labels file")
else:
    for nm,sub in strata.items():
        if len(sub)==0: continue
        # spread across width bins within each stratum
        for wb,s2 in sub.groupby('width_bin'):
            k=max(1,a.n_per//max(sub.width_bin.nunique(),1))
            take=s2.sample(min(k,len(s2)),random_state=a.seed)
            rows+= [(nm,wb,p) for p in take.pid]
sel=g.set_index('pid').loc[[p for _,_,p in rows]].copy(); sel['stratum']=[s for s,_,_ in rows]
idx_list=[(s,w,p) for s,w,p in rows]; rng.shuffle(idx_list)   # label in an order uninformative of stratum
log("sampled",len(sel),"| by stratum:",sel.stratum.value_counts().to_dict())
cfg=S.get(CFG,timeout=60).json(); rel=int(max(cfg.items(),key=lambda kv: kv[1]['itemTitle'].split('Wayback ')[-1].rstrip(')'))[0])
log("wayback release",rel)
def ll2t(lon,lat,z):
    n=2**z; x=(lon+180)/360*n
    y=(1-math.log(math.tan(math.radians(lat))+1/math.cos(math.radians(lat)))/math.pi)/2*n
    return x,y
def fetch(rel,z,x,y):
    for att in range(4):
        try:
            r=S.get(TILE.format(rel=rel,z=z,y=y,x=x),timeout=60)
            if r.status_code==404: return None
            if r.status_code!=200 or len(r.content)<200: raise IOError()
            return Image.open(io.BytesIO(r.content)).convert('RGB')
        except Exception: time.sleep(1.2*(att+1))
    return None
def render(rel,lon,lat,half_m,foot):
    for z in (19,18,17):
        mpp=156543.034/2**z*math.cos(math.radians(lat)); hp=int(half_m/mpp)
        cx,cy=ll2t(lon,lat,z); cpx,cpy=cx*256,cy*256
        x0,y0=int((cpx-hp)//256),int((cpy-hp)//256); x1,y1=int((cpx+hp)//256),int((cpy+hp)//256)
        mos=Image.new('RGB',((x1-x0+1)*256,(y1-y0+1)*256)); ok=0
        for tx in range(x0,x1+1):
            for ty in range(y0,y1+1):
                im=fetch(rel,z,tx,ty)
                if im is not None: mos.paste(im,((tx-x0)*256,(ty-y0)*256)); ok+=1
        if ok==0: continue
        left,top=cpx-hp-x0*256, cpy-hp-y0*256
        chip=mos.crop((int(left),int(top),int(left+2*hp),int(top+2*hp))); d=ImageDraw.Draw(chip)
        def px(xm,ym):
            n=2**z; X=(xm+20037508.342789244)/(2*20037508.342789244)*n*256; Y=(20037508.342789244-ym)/(2*20037508.342789244)*n*256
            return X-(cpx-hp), Y-(cpy-hp)
        for gm in getattr(foot,'geoms',[foot]):
            d.line([px(*c) for c in gm.exterior.coords],fill=(255,255,0),width=1)
        sb=int(50/mpp); d.line([(10,chip.height-10),(10+sb,chip.height-10)],fill=(255,255,255),width=3); d.text((12,chip.height-24),'50 m',fill=(255,255,255))
        return chip,z,mpp
    return None,None,None
to4326=pyproj.Transformer.from_crs(3577,4326,always_xy=True); to3857=pyproj.Transformer.from_crs(3577,3857,always_xy=True).transform
ipath=os.path.join(a.out,'chip_index.csv')
done=set(pd.read_csv(ipath).pid) if os.path.exists(ipath) else set()
n=0
for stratum,wb,pid in idx_list:
    if pid in done: continue
    r=sel.loc[pid]
    if isinstance(r,pd.DataFrame): r=r.iloc[0]
    lon,lat=to4326.transform(r.cxm,r.cym); foot=stransform(to3857,r.geometry)
    fn=os.path.join(a.out,'chips',pid.replace(':','_')+'.png')
    if os.path.exists(fn) and os.path.getsize(fn)>1000: chip,z,mpp=True,np.nan,np.nan
    else:
        chip,z,mpp=render(rel,lon,lat,80,foot)
        if chip is not None: chip.save(fn)
    row=dict(pid=pid,stratum=stratum,width_bin=wb,width_px=float(r.width_px),category_name=r.category_name,
             weak_label=r.label_cls,provenance=r.provenance,lon=lon,lat=lat,zoom=z,ground_m_per_px=mpp,
             release=rel,png=fn if chip is not None else '')
    pd.DataFrame([row]).to_csv(ipath,mode='a',header=not os.path.exists(ipath),index=False); n+=1
    if n%25==0: log("rendered",n)
log("done; index rows",len(pd.read_csv(ipath)),"chips on disk",len(os.listdir(os.path.join(a.out,'chips'))))
