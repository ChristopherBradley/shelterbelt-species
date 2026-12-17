#!/usr/bin/env python3
"""Region-wide NSW SVTM PCT lookup for every patch centroid. Fast (sjoin on centroids, no overlay),
resumable (appends per-cell results to a CSV), and safe to re-run.
usage: python svtm_region.py PATCHES_PARQUET OUT_CSV"""
import sys, os, json, time, requests, numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import box as sbox
t0=time.time(); log=lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
SVTM="https://mapprod3.environment.nsw.gov.au/arcgis/rest/services/VIS/SVTM_NSW_Extant_PCT/MapServer/3/query"
inp, out = sys.argv[1], sys.argv[2]
g = gpd.read_parquet(inp)
cen = gpd.GeoDataFrame({'pid': g.pid.values}, geometry=g.geometry.centroid, crs=3577).to_crs(4326)
cen['lon'] = cen.geometry.x; cen['lat'] = cen.geometry.y
log("patch centroids", len(cen))
lo0, la0, lo1, la1 = cen.lon.min(), cen.lat.min(), cen.lon.max(), cen.lat.max()
STEP = 0.1
lons = np.arange(np.floor(lo0/STEP)*STEP, lo1+STEP, STEP); lats = np.arange(np.floor(la0/STEP)*STEP, la1+STEP, STEP)
done = set()
if os.path.exists(out):
    prev = pd.read_csv(out); done = set(prev.cell.unique()); log("resuming; cells already done:", len(done))
else:
    pd.DataFrame(columns=['cell','pid','PCTID','PCTName']).to_csv(out, index=False)
ncell = 0
for i, lo in enumerate(lons):
    for k, la in enumerate(lats):
        cell = f"{i}_{k}"
        if cell in done: continue
        sel = cen[(cen.lon>=lo)&(cen.lon<lo+STEP)&(cen.lat>=la)&(cen.lat<la+STEP)]
        if len(sel)==0: continue
        polys, off, failed = [], 0, False
        while True:
            p = {"where":"1=1","geometry":json.dumps({"xmin":lo,"ymin":la,"xmax":lo+STEP,"ymax":la+STEP,"spatialReference":{"wkid":4326}}),
                 "geometryType":"esriGeometryEnvelope","inSR":4326,"spatialRel":"esriSpatialRelIntersects",
                 "outFields":"PCTID,PCTName","returnGeometry":"true","outSR":4326,
                 "maxAllowableOffset":0.00005,"geometryPrecision":6,
                 "resultOffset":off,"resultRecordCount":1000,"f":"geojson"}
            fc=None
            for attempt in range(3):
                try:
                    r=requests.get(SVTM, params=p, timeout=120); r.raise_for_status(); fc=r.json(); break
                except Exception: time.sleep(3)
            if fc is None: log(f"cell {cell} offset {off} FAILED after retries"); failed=True; break
            feats = fc.get("features", [])
            if not feats: break
            polys.append(gpd.GeoDataFrame.from_features(feats, crs=4326)); off += len(feats)
            if len(feats) < 1000 and not fc.get("properties",{}).get("exceededTransferLimit",False): break
            if off > 20000: log(f"cell {cell} offset cap hit"); break
        if failed: continue          # leave unmarked so a re-run retries this cell
        if not polys:
            pd.DataFrame([{'cell':cell,'pid':None,'PCTID':None,'PCTName':None}]).to_csv(out, mode='a', header=False, index=False); continue
        sv = pd.concat(polys, ignore_index=True)
        sv = gpd.GeoDataFrame(sv, geometry='geometry', crs=4326)
        sv = sv[sv.PCTID.fillna(0).astype(int) > 0]
        if len(sv)==0:
            pd.DataFrame([{'cell':cell,'pid':None,'PCTID':None,'PCTName':None}]).to_csv(out, mode='a', header=False, index=False); continue
        j = gpd.sjoin(sel[['pid','geometry']], sv[['PCTID','PCTName','geometry']], how='inner', predicate='within')
        j = j.drop_duplicates('pid')
        rec = pd.DataFrame({'cell':cell,'pid':j.pid.values,'PCTID':j.PCTID.values,'PCTName':j.PCTName.values}) if len(j) else pd.DataFrame([{'cell':cell,'pid':None,'PCTID':None,'PCTName':None}])
        rec.to_csv(out, mode='a', header=False, index=False)
        ncell += 1
        if ncell % 10 == 0: log(f"cell {cell}: patches {len(sel)} polys {len(sv)} matched {len(j)} | cells done {ncell}")
log("FINISHED; cells processed this run:", ncell)
tot = pd.read_csv(out); tot = tot[tot.pid.notna()]
log("total patches with a PCT:", tot.pid.nunique())
