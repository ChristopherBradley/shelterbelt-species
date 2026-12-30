#!/usr/bin/env python3
"""S3 reduced: fraction of Canberra-region woody patches with 1 m LiDAR CHM coverage, by category and width bin."""
import glob, json, sys, re, numpy as np, pandas as pd, geopandas as gpd, rasterio
from shapely.geometry import box as sbox
# lidar canopy WITH the crown rim (rim_audit 30 Dec 2026)
L="/g/data/xe2/cb8590/shelterbelt_outputs/lidar_merged"; I="/g/data/xe2/cb8590/shelterbelt_outputs/barra_trees_s4_ag_noxy_df_4326_2025/indices"
out=sys.argv[1]
g=gpd.read_file(f"{I}/lat_34_lon_148_centrelines.gpkg").to_crs(3577); g4=g.to_crs(4326)
box=(148.6,-35.9,149.8,-34.6); g=g.loc[g4.cx[box[0]:box[2], box[1]:box[3]].index]
print("Canberra-region patches:", len(g), flush=True)
fps=[]
for f in glob.glob(f"{L}/*_merged_chm_crowns_res1_uint8.tif"):
    with rasterio.open(f) as s: fps.append(gpd.GeoSeries([sbox(*s.bounds)], crs=s.crs).to_crs(3577).iloc[0])
lid=gpd.GeoDataFrame(geometry=fps, crs=3577); print("LiDAR tiles:", len(lid), flush=True)
c=gpd.GeoDataFrame(geometry=g.geometry.centroid, crs=3577)
j=gpd.sjoin(c, lid, how='left', predicate='within'); g['lidar_cov']=j.groupby(level=0)['index_right'].first().notna().reindex(g.index).values
g['width_px']=g.skeleton_width.astype(float); g['wbin3']=pd.cut(g.width_px,[0,3.0,5.4,1e9],labels=['B1','B2','B3']).astype(str)
res={'n_patches':int(len(g)),'n_lidar_tiles':int(len(lid)),'frac_covered':float(g.lidar_cov.mean()),
     'by_category':{k:{'n':int(len(s)),'frac':float(s.lidar_cov.mean())} for k,s in g.groupby('category_name')},
     'by_width_bin':{k:{'n':int(len(s)),'frac':float(s.lidar_cov.mean())} for k,s in g.groupby('wbin3')},
     'pilot_boxes':{}}
for b,(x0,x1,y0,y1) in {"A":(1470060,1490070,-3938620,-3918610),"B":(1536280,1567810,-3940870,-3911430)}.items():
    cx,cy=c.geometry.x,c.geometry.y; m=(cx>=x0)&(cx<x1)&(cy>=y0)&(cy<y1)
    res['pilot_boxes'][b]={'n':int(m.sum()),'frac':float(g.lidar_cov[m.values].mean()) if m.sum() else None}
json.dump(res,open(out,'w'),indent=2); print(json.dumps(res,indent=1))
