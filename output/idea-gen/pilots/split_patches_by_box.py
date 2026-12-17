#!/usr/bin/env python3
"""Split scaleup_patches.parquet into one parquet per sub-box.

Feature extraction over 1.36 M patches x 792 rasters is ~50 h serially, but each box's patches only
need that box's own 12 composites, so it parallelises perfectly. Splitting once up front means each
extraction job loads a small file instead of the 1.89 GB table (which needs ~12 GB RAM).

usage: python split_patches_by_box.py SUBBOX_JSON OUT_DIR
"""
import sys, os, json, geopandas as gpd, numpy as np
src='/g/data/xe2/cb8590/shelterbelt_species/data/labels/scaleup_patches.parquet'
boxes=dict(json.load(open(sys.argv[1]))['subboxes']); out=sys.argv[2]
os.makedirs(out, exist_ok=True)
g=gpd.read_parquet(src); print("loaded", len(g), flush=True)
cx, cy = g.cxm.values, g.cym.values
n=0
for code,(x0,x1,y0,y1) in boxes.items():
    m=(cx>=x0)&(cx<x1)&(cy>=y0)&(cy<y1)
    if m.sum()==0: continue
    g[m].to_parquet(os.path.join(out,f"patches_{code}.parquet"))
    n+=1
    if n%25==0: print(f"  {n} boxes written", flush=True)
print(f"wrote {n} per-box patch files to {out}", flush=True)
