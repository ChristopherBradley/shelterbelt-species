#!/usr/bin/env python3
"""Region-native weak labels: query NSW SVTM per sub-envelope and join to region patches WITHOUT holding all polygons.
Adds SVTM broadleaf/other labels to region_patches_canberra.parquet (which already carries ABARES pine).
usage: python build_region_labels.py IN_PARQUET OUT_PARQUET"""
import sys, json, time, requests, numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import box as sbox
t0=time.time(); log=lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
SVTM="https://mapprod3.environment.nsw.gov.au/arcgis/rest/services/VIS/SVTM_NSW_Extant_PCT/MapServer/3/query"
inp, out = sys.argv[1], sys.argv[2]
g = gpd.read_parquet(inp); log("region patches", len(g))
x0, y0, x1, y1 = g.total_bounds
NX, NY = 9, 11
xs = np.linspace(x0, x1, NX+1); ys = np.linspace(y0, y1, NY+1)
assign = {}   # pid -> (PCTID, PCTName)
for i in range(NX):
    for k in range(NY):
        cell = sbox(xs[i], ys[k], xs[i+1], ys[k+1])
        sub = g[g.geometry.intersects(cell)]
        if len(sub) == 0: continue
        env = gpd.GeoSeries([cell], crs=3577).to_crs(4326).total_bounds
        polys, off = [], 0
        while True:
            p = {"where":"1=1","geometry":json.dumps({"xmin":env[0],"ymin":env[1],"xmax":env[2],"ymax":env[3],"spatialReference":{"wkid":4326}}),
                 "geometryType":"esriGeometryEnvelope","inSR":4326,"spatialRel":"esriSpatialRelIntersects",
                 "outFields":"PCTID,PCTName","returnGeometry":"true","outSR":4326,"resultOffset":off,"resultRecordCount":1000,"f":"geojson"}
            fc=None
            for attempt in range(3):
                try:
                    r=requests.get(SVTM, params=p, timeout=180); r.raise_for_status(); fc=r.json(); break
                except Exception: time.sleep(4)
            if fc is None: log(f"cell {i}{k} offset {off} FAILED"); break
            feats=fc.get("features",[])
            if not feats: break
            polys.append(gpd.GeoDataFrame.from_features(feats, crs=4326)); off += len(feats)
            if not fc.get("properties",{}).get("exceededTransferLimit",False) and len(feats)<1000: break
        if not polys: continue
        sv = pd.concat(polys, ignore_index=True); sv = gpd.GeoDataFrame(sv, geometry="geometry", crs=4326).to_crs(3577)
        sv = sv[sv.PCTID.fillna(0).astype(int) > 0]
        if len(sv)==0: continue
        j = gpd.overlay(gpd.GeoDataFrame({"pid": sub.pid}, geometry=sub.geometry.values, crs=3577), sv[["PCTID","PCTName","geometry"]], how="intersection", keep_geom_type=False)
        if len(j)==0: continue
        j["a"]=j.area; j=j.sort_values("a",ascending=False).drop_duplicates("pid")
        for pid,pctid,nm in zip(j.pid, j.PCTID, j.PCTName): assign[pid]=(pctid,nm)
        log(f"cell {i}{k}: patches {len(sub)} polys {len(sv)} matched {len(j)} | cum {len(assign)}")
        del sv, polys, j
g["PCTID"]=g.pid.map(lambda p: assign.get(p,(np.nan,None))[0]); g["PCTName"]=g.pid.map(lambda p: assign.get(p,(np.nan,None))[1])
nm=g.PCTName.fillna("").str.lower()
g["svtm_group"]=np.select([nm.str.contains(r"acacia|wattle|blackwood"),
    nm.str.contains(r"eucalypt|gum|box|stringybark|peppermint|ironbark|ash|bloodwood|mallee|woodland|forest|apple"),
    nm.str.contains(r"casuarina|she-oak|sheoak|callitris|cypress|pine|rainforest|grassland|wetland|swamp|heath|shrubland|rock|riparian|sedge")],
    ["acacia_named","eucalypt_community","other_community"], default="")
far=(g.dist_soft_m>200).values
m=(g.svtm_group=="eucalypt_community").values & far & (g.label_cls=="unlabelled").values
g.loc[m,["label_cls","provenance","label_conf"]]=["broadleaf","SVTM_eucalypt_PCT",0.6]
m2=(g.svtm_group=="other_community").values & far & (g.label_cls=="unlabelled").values
g.loc[m2,["label_cls","provenance","label_conf"]]=["other","SVTM_other_PCT",0.5]
g.loc[g.label_cls=="pine","label_cls"]="pine"
log("LABELS:", g.label_cls.value_counts().to_dict()); log("PROVENANCE:", g.provenance.value_counts().to_dict())
g.to_parquet(out); log("wrote", out, len(g))
