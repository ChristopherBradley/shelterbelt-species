#!/usr/bin/env python3
"""Fetch street-level views of roadside woody patches from Mapillary for VLM genus labelling.
Selects patches the current label sources reach poorly (farmland roadside, no ACT crown/register label),
finds Mapillary images within RADIUS whose camera is roughly facing the patch, and downloads one image each.
usage: python mapillary_labels.py LABELS_PARQUET OUT_DIR [--n 300] [--radius 60] [--seed 0]
Token read from /g/data/xe2/cb8590/.mapillary_token (never logged).
"""
import sys, os, json, math, time, argparse, requests, numpy as np, pandas as pd, geopandas as gpd
t0=time.time(); log=lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
TOK = open('/g/data/xe2/cb8590/.mapillary_token').read().strip()
API = "https://graph.mapillary.com/images"
ap = argparse.ArgumentParser(); ap.add_argument('labels'); ap.add_argument('out')
ap.add_argument('--priority-cls', default=None)
ap.add_argument('--act-only', action='store_true', help='target ACT_crown/ACT_register patches instead of excluding them')
ap.add_argument('--n', type=int, default=300); ap.add_argument('--radius', type=float, default=60); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args(); os.makedirs(os.path.join(a.out,'img'), exist_ok=True)
g = gpd.read_parquet(a.labels)
act = g.provenance.isin(['ACT_crown','ACT_register'])
if a.act_only:
    cand = g[act & (g.skeleton_length>=5)].copy()
    log("ACT-source candidates:", len(cand), "| current labels:", cand.label_cls.value_counts().to_dict())
else:
    cand = g[(g.category_name=='Trees next to Roads') & ~act & (g.skeleton_length>=5)].copy()
    log("roadside candidates outside ACT sources:", len(cand), "| current labels:", cand.label_cls.value_counts().to_dict())
cen = gpd.GeoDataFrame(geometry=cand.geometry.centroid, crs=3577).to_crs(4326)
cand['lon']=cen.geometry.x.values; cand['lat']=cen.geometry.y.values
# stratify by width bin x current label so the draw spans the space we are weakest in
cand['stratum'] = (cand.provenance.astype(str)+'|'+cand.label_cls.astype(str)) if a.act_only else (cand.width_bin.astype(str) + '|' + cand.label_cls.astype(str))
rng = np.random.default_rng(a.seed)
per = max(1, a.n // max(cand.stratum.nunique(),1))
# NB: pandas 2.x groupby.apply drops the grouping column and silently lost every 'pine' row
# on the first ACT run. Shuffle + per-stratum cumcount keeps all columns and all strata.
_sh = cand.sample(frac=1.0, random_state=a.seed)
sel = _sh[_sh.groupby('stratum').cumcount() < per]
if a.priority_cls:
    _p = cand[cand.label_cls.isin(a.priority_cls.split(','))]
    sel = pd.concat([_p, sel[~sel.pid.isin(_p.pid)]], ignore_index=True)
    log('priority classes forced in first:', _p.label_cls.value_counts().to_dict())
if len(sel) < a.n:
    extra = cand[~cand.pid.isin(sel.pid)].sample(min(a.n-len(sel), len(cand)-len(sel)), random_state=a.seed); sel = pd.concat([sel, extra])
sel = sel.head(a.n)
log("sampled", len(sel), "| by stratum:", sel.stratum.value_counts().to_dict())
def bearing(lon1,lat1,lon2,lat2):
    dl=math.radians(lon2-lon1); y=math.sin(dl)*math.cos(math.radians(lat2))
    x=math.cos(math.radians(lat1))*math.sin(math.radians(lat2))-math.sin(math.radians(lat1))*math.cos(math.radians(lat2))*math.cos(dl)
    return (math.degrees(math.atan2(y,x))+360)%360
rows=[]; S=requests.Session()
for i,(_,r) in enumerate(sel.iterrows()):
    d = a.radius/111320.0
    bbox = f"{r.lon-d/math.cos(math.radians(r.lat)):.6f},{r.lat-d:.6f},{r.lon+d/math.cos(math.radians(r.lat)):.6f},{r.lat+d:.6f}"
    try:
        resp = S.get(API, params={'access_token':TOK,'fields':'id,thumb_1024_url,computed_geometry,compass_angle,captured_at,is_pano','bbox':bbox,'limit':20}, timeout=45)
        data = resp.json().get('data',[]) if resp.status_code==200 else []
    except Exception as e:
        data=[]
    best=None
    for im in data:
        gm = im.get('computed_geometry') or {}
        if gm.get('type')!='Point': continue
        ilon,ilat = gm['coordinates']
        dist = math.hypot((ilon-r.lon)*math.cos(math.radians(r.lat))*111320, (ilat-r.lat)*110540)
        if dist > a.radius: continue
        ca = im.get('compass_angle')
        br = bearing(ilon,ilat,r.lon,r.lat)
        off = min(abs(br-ca), 360-abs(br-ca)) if ca is not None else 999
        facing = im.get('is_pano') or off < 55
        score = (0 if facing else 1, dist)
        if best is None or score < best[0]: best=(score, im, dist, off, ilon, ilat)
    if best is None:
        rows.append(dict(pid=r.pid, has_image=0)); continue
    _, im, dist, off, ilon, ilat = best
    url = im.get('thumb_1024_url')
    fn = os.path.join(a.out,'img', r.pid.replace(':','_')+'.jpg')
    okimg=0
    if url:
        try:
            b = S.get(url, timeout=60)
            if b.status_code==200 and len(b.content)>5000: open(fn,'wb').write(b.content); okimg=1
        except Exception: pass
    rows.append(dict(pid=r.pid, has_image=okimg, img=fn if okimg else '', mly_id=im.get('id'), dist_m=round(dist,1),
                     facing_off_deg=round(off,1) if off!=999 else None, is_pano=bool(im.get('is_pano')),
                     captured_at=im.get('captured_at'), lon=r.lon, lat=r.lat, width_px=float(r.width_px),
                     width_bin=r.width_bin, stratum=r.stratum, weak_label=r.label_cls, provenance=r.provenance))
    if (i+1)%40==0: log(f"{i+1}/{len(sel)} processed, images so far {sum(x.get('has_image',0) for x in rows)}")
df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out,'mapillary_index.csv'), index=False)
log("done. patches queried:", len(df), "| with image:", int(df.has_image.sum()), f"({100*df.has_image.mean():.1f}%)")
if df.has_image.sum(): log("median dist(m):", float(df[df.has_image==1].dist_m.median()), "| panos:", int(df[df.has_image==1].is_pano.sum()))
