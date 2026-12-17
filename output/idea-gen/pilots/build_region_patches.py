#!/usr/bin/env python3
"""Deployment patch table for the Canberra-region box: every patch whose centroid falls in the region (EPSG:3577),
with footprint proxy, width bins, ABARES softwood fractions and sub-box id. No SVTM/ALA calls (deployment, not training).
usage: python build_region_patches.py OUT_PARQUET"""
import sys, json, numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import box as sbox, Point
TILE = "lat_34_lon_148"; YEAR = "2025"
IDX = f"/g/data/xe2/cb8590/shelterbelt_outputs/barra_trees_s4_ag_noxy_df_4326_{YEAR}/indices"
ABARES = "/g/data/xe2/cb8590/shelterbelt_species/data/raw/abares_plantations/Australia's plantations 2020_21/Plantations_2020_21.shp"
cfg = json.load(open("output/idea-gen/pilots/canberra_subboxes.json")); x0, x1, y0, y1 = cfg["region"]
g = gpd.read_file(f"{IDX}/{TILE}_centrelines.gpkg").to_crs(3577)
g["tile"] = g["tile"].astype(str); g["pid"] = TILE + ":" + g["tile"] + ":" + g["label"].astype(int).astype(str)
g["cxm"] = g.geometry.centroid.x; g["cym"] = g.geometry.centroid.y
g = g[(g.cxm >= x0) & (g.cxm < x1) & (g.cym >= y0) & (g.cym < y1)].copy().reset_index(drop=True)
print("region patches:", len(g), flush=True)
g["box"] = ""
for k, (bx0, bx1, by0, by1) in cfg["subboxes"].items():
    m = (g.cxm >= bx0) & (g.cxm < bx1) & (g.cym >= by0) & (g.cym < by1); g.loc[m, "box"] = k
g["halfw_m"] = (g["skeleton_width"].clip(lower=1) * 10 / 2).astype(float); foot = g.geometry.buffer(g["halfw_m"], cap_style=2)
ab = gpd.read_file(ABARES).to_crs(3577); ab = ab[ab.intersects(sbox(x0, y0, x1, y1))]
soft = ab[ab.PLANT_TYPE == "Softwood"].union_all() if len(ab) else None
if soft is not None and not soft.is_empty:
    inter = foot.intersection(soft).area; g["abares_soft_frac"] = (inter / foot.area.replace(0, np.nan)).fillna(0).values
    g["dist_soft_m"] = foot.distance(soft).values
else:
    g["abares_soft_frac"] = 0.0; g["dist_soft_m"] = np.inf
g["abares_hard_frac"] = 0.0
g["label_cls"] = "unlabelled"; g["provenance"] = ""; g["label_conf"] = 0.0
g.loc[g.abares_soft_frac >= 0.7, ["label_cls", "provenance", "label_conf"]] = ["pine", "ABARES_soft_interior", 0.95]
g.loc[(g.abares_soft_frac >= 0.1) & (g.abares_soft_frac < 0.7), ["label_cls", "provenance", "label_conf"]] = ["pine", "ABARES_soft_edge", 0.75]
g["adjacent_pine_candidate"] = ((g.dist_soft_m < 50) & (g.abares_soft_frac < 0.1)).values
g["width_px"] = g["skeleton_width"].astype(float)
g["width_bin"] = pd.cut(g.width_px, [0, 2, 3, 5, 10, 1e9], labels=["<=2px", "2-3px", "3-5px", "5-10px", ">10px"]).astype(str)
keep = ["pid", "tile", "label", "box", "category_id", "category_name", "area", "perimeter", "ellipse_length", "ellipse_width", "orientation_degrees",
        "skeleton_width", "skeleton_length", "width_px", "width_bin", "cxm", "cym", "abares_soft_frac", "abares_hard_frac", "dist_soft_m", "label_cls", "provenance", "label_conf", "adjacent_pine_candidate"]
out = gpd.GeoDataFrame(g[keep], geometry=foot.values, crs=3577); out.to_parquet(sys.argv[1])
print("wrote", sys.argv[1], len(out), "| by sub-box:", out.box.value_counts().to_dict(), "| ABARES pine:", int((out.label_cls == "pine").sum()), flush=True)
