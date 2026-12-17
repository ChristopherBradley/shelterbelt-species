#!/usr/bin/env python3
"""Merge all open label sources into one provenance-coded region label table (RESEARCH_PLAN.md step 1).
Sources, highest confidence first:
  ACT_crown     species-level LiDAR crowns (>=2 crowns, >=80% pure)      conf 0.90
  ACT_register  ACT tree register genus points (>=2 pts, >=80% pure)     conf 0.80
  ABARES_soft_interior / _edge  national plantation inventory -> pine    conf 0.95 / 0.75
  SVTM_eucalypt_PCT  NSW state veg map eucalypt communities -> eucalypt  conf 0.60
Classes: pine | eucalypt | other_exotic | acacia | (unlabelled)
usage: python merge_labels_v2.py OUT_PARQUET
"""
import sys, numpy as np, pandas as pd, geopandas as gpd
L = "/g/data/xe2/cb8590/shelterbelt_species/data/labels"
out = sys.argv[1]
g = gpd.read_parquet(f"{L}/region_patches_canberra.parquet")
print("region patches:", len(g), flush=True)
g["cls2"] = None; g["prov2"] = None; g["conf2"] = 0.0

def apply(mask, cls, prov, conf):
    m = mask & g.cls2.isna()
    g.loc[m, ["cls2", "prov2", "conf2"]] = [cls, prov, conf]
    return int(m.sum())

# 1. ACT crowns (species level, LiDAR-derived) — highest quality
cr = pd.read_csv(f"{L}/act_crown_patch_all.csv")
cr = cr[(cr.n_crowns >= 2) & (cr.purity >= 0.8)]
cmap = dict(zip(cr.pid, cr.dominant))
dom = g.pid.map(cmap)
n_cr = {}
for c in ["pine", "eucalypt", "other_exotic", "acacia"]:
    n_cr[c] = apply(dom.eq(c).values, c, "ACT_crown", 0.90)
print("ACT_crown:", n_cr, flush=True)

# 2. ACT register (genus points)
rg = pd.read_csv(f"{L}/act_register_patch_all.csv")
rg = rg[(rg.n_pts >= 2) & (rg.purity >= 0.8)]
rmap = dict(zip(rg.pid, rg.dominant)); domr = g.pid.map(rmap)
n_rg = {}
for c in ["pine", "eucalypt", "other_exotic", "acacia"]:
    n_rg[c] = apply(domr.eq(c).values, c, "ACT_register", 0.80)
print("ACT_register:", n_rg, flush=True)

# 3. ABARES plantation inventory -> pine (already on the table as label_cls/provenance)
n_ab_i = apply((g.provenance == "ABARES_soft_interior").values, "pine", "ABARES_soft_interior", 0.95)
n_ab_e = apply((g.provenance == "ABARES_soft_edge").values, "pine", "ABARES_soft_edge", 0.75)
print("ABARES: interior", n_ab_i, "edge", n_ab_e, flush=True)

# 4. NSW SVTM from the pilot run (box B lies inside the region; box A does not)
pil = gpd.read_parquet(f"{L}/labels_v1_frozen.parquet").drop(columns="geometry")
sv = pil[pil.provenance == "SVTM_eucalypt_PCT"]
n_sv = apply(g.pid.isin(set(sv.pid)).values, "eucalypt", "SVTM_eucalypt_PCT", 0.60)
so = pil[pil.provenance == "SVTM_other_PCT"]
n_so = apply(g.pid.isin(set(so.pid)).values, "other_exotic", "SVTM_other_PCT", 0.50)
print("SVTM (pilot box B inside region): eucalypt", n_sv, "other", n_so, flush=True)

g["label_cls"] = g.cls2.fillna("unlabelled"); g["provenance"] = g.prov2.fillna(""); g["label_conf"] = g.conf2
g = g.drop(columns=["cls2", "prov2", "conf2"])
print("\nTOTAL labelled:", int((g.label_cls != "unlabelled").sum()), "of", len(g), flush=True)
print("by class:", g.label_cls.value_counts().to_dict(), flush=True)
print("by provenance:", g.provenance.value_counts().to_dict(), flush=True)
lab = g[g.label_cls != "unlabelled"]
print("\nlabelled by width bin:", pd.crosstab(lab.width_bin, lab.label_cls).to_dict(), flush=True)
print("labelled by category:", pd.crosstab(lab.category_name, lab.label_cls).to_dict(), flush=True)
blk = (np.floor(lab.cxm/5000).astype(int).astype(str)+"_"+np.floor(lab.cym/5000).astype(int).astype(str))
print("\ndistinct 5km blocks per class:", {c: int(blk[lab.label_cls.values==c].nunique()) for c in lab.label_cls.unique()}, flush=True)
g.to_parquet(out); print("wrote", out, flush=True)
