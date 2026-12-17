#!/usr/bin/env python3
"""Build a combined patch table for a list of product tiles and define S2 sub-boxes covering them.
usage: python build_scaleup_patches.py OUT_PARQUET OUT_SUBBOX_JSON TILE [TILE ...]
Sub-boxes are ~55x55 km in EPSG:3577, snapped to 10 m, and only emitted where patches actually exist.
"""
import sys, json, numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import box as sbox, Point
out_pq, out_js = sys.argv[1], sys.argv[2]; tiles = sys.argv[3:]
IDX="/g/data/xe2/cb8590/shelterbelt_outputs/barra_trees_s4_ag_noxy_df_4326_2025/indices"
ABARES="/g/data/xe2/cb8590/shelterbelt_species/data/raw/abares_plantations/Australia's plantations 2020_21/Plantations_2020_21.shp"
STEP=55000.0
frames=[]
for t in tiles:
    g=gpd.read_file(f"{IDX}/{t}_centrelines.gpkg").to_crs(3577)
    g["tile_name"]=t; g["tile"]=g["tile"].astype(str)
    g["pid"]=t+":"+g["tile"]+":"+g["label"].astype(int).astype(str)
    frames.append(g); print(t, len(g), flush=True)
g=pd.concat(frames, ignore_index=True); g=gpd.GeoDataFrame(g, geometry="geometry", crs=3577)
g["cxm"]=g.geometry.centroid.x; g["cym"]=g.geometry.centroid.y
print("combined patches:", len(g), flush=True)
x0,y0,x1,y1=g.total_bounds
xs=np.arange(np.floor(x0/STEP)*STEP, x1+STEP, STEP); ys=np.arange(np.floor(y0/STEP)*STEP, y1+STEP, STEP)
boxes={}; g["box"]=""
for i,x in enumerate(xs[:-1]):
    for k,y in enumerate(ys[:-1]):
        m=(g.cxm>=x)&(g.cxm<x+STEP)&(g.cym>=y)&(g.cym<y+STEP)
        n=int(m.sum())
        if n < 200: continue                      # skip near-empty sub-boxes
        name=f"S{i:02d}{k:02d}"; g.loc[m,"box"]=name
        boxes[name]=(int(np.floor(x/10)*10), int(np.ceil((x+STEP)/10)*10), int(np.floor(y/10)*10), int(np.ceil((y+STEP)/10)*10))
g=g[g.box!=""].copy()
print("sub-boxes:", len(boxes), "| patches kept:", len(g), flush=True)
json.dump({"subboxes":boxes,"tiles":tiles}, open(out_js,"w"), indent=1)
g["halfw_m"]=(g["skeleton_width"].clip(lower=1)*10/2).astype(float); foot=g.geometry.buffer(g["halfw_m"], cap_style=2)
ab=gpd.read_file(ABARES).to_crs(3577); ab=ab[ab.intersects(sbox(*g.total_bounds))]
soft=ab[ab.PLANT_TYPE=="Softwood"].union_all() if len(ab) else None
if soft is not None and not soft.is_empty:
    g["abares_soft_frac"]=(foot.intersection(soft).area/foot.area.replace(0,np.nan)).fillna(0).values
    g["dist_soft_m"]=foot.distance(soft).values
else:
    g["abares_soft_frac"]=0.0; g["dist_soft_m"]=np.inf
g["abares_hard_frac"]=0.0
g["label_cls"]="unlabelled"; g["provenance"]=""; g["label_conf"]=0.0
g.loc[g.abares_soft_frac>=0.7,["label_cls","provenance","label_conf"]]=["pine","ABARES_soft_interior",0.95]
g.loc[(g.abares_soft_frac>=0.1)&(g.abares_soft_frac<0.7),["label_cls","provenance","label_conf"]]=["pine","ABARES_soft_edge",0.75]
g["adjacent_pine_candidate"]=((g.dist_soft_m<50)&(g.abares_soft_frac<0.1)).values
g["width_px"]=g["skeleton_width"].astype(float)
g["width_bin"]=pd.cut(g.width_px,[0,2,3,5,10,1e9],labels=["<=2px","2-3px","3-5px","5-10px",">10px"]).astype(str)
keep=["pid","tile","tile_name","label","box","category_id","category_name","area","perimeter","ellipse_length","ellipse_width",
      "orientation_degrees","skeleton_width","skeleton_length","width_px","width_bin","cxm","cym","abares_soft_frac",
      "abares_hard_frac","dist_soft_m","label_cls","provenance","label_conf","adjacent_pine_candidate"]
gpd.GeoDataFrame(g[keep], geometry=foot.values, crs=3577).to_parquet(out_pq)
print("ABARES pine:", int((g.label_cls=="pine").sum()), "| wrote", out_pq, flush=True)
