#!/usr/bin/env python3
"""v5 region label merge. Confidences are set from MEASURED precision, not assumed priority.

Changes from v3, each traceable to a measurement made on 2026-09-26/27 (see output/PROGRESS_REPORT.md):

 1. ACT_crown and ACT_register collapse into one provenance `ACT_treedata`. Joining all 118,375
    sppID crowns to the tree register gave precision 1.000 for every genus on a sample equal to the
    full crown count: the crown layer IS the register, so they were never independent.
 2. ACT confidences come from blind street-level photo-interpretation rather than a flat 0.90:
    eucalypt 0.75 (n=8), pine 0.46 (n=24), other_exotic 0.44 (n=9).
 3. ACT confidence is modulated by CROWN COVERAGE, the fraction of the patch footprint the labelling
    crowns actually occupy (median 14.7%, 27.5% of patches under 10%). A patch whose label speaks for
    almost none of its canopy is down-weighted, and below COVER_FLOOR it is dropped entirely.
 4. ABARES_soft_interior drops 0.95 -> 0.85, its measured precision on 0.15m ACTmapi imagery (n=13).
    It is now the most reliable source in the pool, above the ACT data.
 5. SVTM_eucalypt_PCT rises 0.60 -> 0.70. It scored 6/6 on Wayback here and 9/9 in the earlier audit.

usage: python merge_labels_v5.py OUT_PARQUET [--cover-floor 0.05]
"""
import sys, argparse, numpy as np, pandas as pd, geopandas as gpd
ap=argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--cover-floor',type=float,default=0.05)
ap.add_argument('--cover-full',type=float,default=0.30)
ap.add_argument('--photointerp',default=None,help='CSV of direct photo-interpretation labels, applied first')
a=ap.parse_args()
L="/g/data/xe2/cb8590/shelterbelt_species/data/labels"
# measured precisions
ACT_CONF={"eucalypt":0.75,"pine":0.46,"other_exotic":0.44,"acacia":0.44}
ABARES_INT, ABARES_EDGE, SVTM_EUC = 0.85, 0.65, 0.70

g=gpd.read_parquet(f"{L}/region_patches_canberra.parquet"); print("region patches:",len(g),flush=True)
g["cls2"]=None; g["prov2"]=None; g["conf2"]=0.0
def apply(mask,cls,prov,conf):
    m=np.asarray(mask) & g.cls2.isna().values
    g.loc[m,"cls2"]=cls; g.loc[m,"prov2"]=prov; g.loc[m,"conf2"]=conf
    return int(m.sum())

# ---- direct photo-interpretation (highest priority: someone actually looked at the vegetation) ---
# 356 interpretations made 2026-09-26/27 across ACTmapi 0.15m nadir and Mapillary street-level.
# Single observer, no independent check, so treat as high-confidence but not ground truth.
# None of these pids are in the held-out Wayback chip frame, so the independent test stays clean.
if a.photointerp:
    pi=pd.read_csv(a.photointerp)
    for c in ["pine","eucalypt","other_exotic"]:
        sub=pi[pi.cls==c]
        idx=np.where(g.pid.isin(sub.pid).values & g.cls2.isna().values)[0]
        if len(idx)==0: continue
        cm=dict(zip(sub.pid,sub.label_conf))
        g.iloc[idx, g.columns.get_loc("cls2")]=c
        g.iloc[idx, g.columns.get_loc("prov2")]="photointerp"
        g.iloc[idx, g.columns.get_loc("conf2")]=g.pid.iloc[idx].map(cm).values
    print("photointerp applied:",int((g.prov2=="photointerp").sum()),
          g.loc[g.prov2=="photointerp","cls2"].value_counts().to_dict(),flush=True)

# ---- ACT tree data (crowns + register are one source) -------------------------------------------
cov=pd.read_csv(f"{L}/act_crown_coverage.csv").set_index("pid")
cover=g.pid.map(cov["cover"])
GEN={"Pinus":"pine","Eucalyptus":"eucalypt","Acacia":"acacia"}
dom_gen=g.pid.map(cov["dom"])
dom=dom_gen.map(lambda x: GEN.get(x,"other_exotic") if isinstance(x,str) else None)
low=(cover < a.cover_floor) & dom.notna()
print(f"ACT patches dropped, crown coverage < {a.cover_floor}: {int(low.sum())}",flush=True)
# scale: half confidence at zero coverage, full at cover_full
scale=(0.5 + 0.5*np.clip(cover.fillna(0)/a.cover_full, 0, 1))
n_act={}
for c in ["pine","eucalypt","other_exotic","acacia"]:
    m=(dom==c) & ~low & cover.notna()
    idx=np.where(np.asarray(m) & g.cls2.isna().values)[0]
    if len(idx)==0: n_act[c]=0; continue
    g.iloc[idx, g.columns.get_loc("cls2")]=c
    g.iloc[idx, g.columns.get_loc("prov2")]="ACT_treedata"
    g.iloc[idx, g.columns.get_loc("conf2")]=(ACT_CONF[c]*scale).values[idx]
    n_act[c]=len(idx)
print("ACT_treedata:",n_act,flush=True)

# ---- ABARES softwood, with the winter-NDVI standing-canopy filter from v3 -----------------------
ndvi=pd.read_parquet(f"/g/data/xe2/cb8590/shelterbelt_species/data/features/feat_region_s2_shift0_0.parquet",
                     columns=["pid","s2_ndvi_JJA"]).set_index("pid")["s2_ndvi_JJA"]
veg=(g.pid.map(ndvi).fillna(0) >= 0.439).values
print("ABARES pine dropped as cleared (winter NDVI<0.439):",
      int(((g.provenance.isin(["ABARES_soft_interior","ABARES_soft_edge"])).values & ~veg).sum()),flush=True)
print("ABARES interior:",apply((g.provenance=="ABARES_soft_interior").values & veg,"pine","ABARES_soft_interior",ABARES_INT),
      "edge:",apply((g.provenance=="ABARES_soft_edge").values & veg,"pine","ABARES_soft_edge",ABARES_EDGE),flush=True)

# ---- SVTM eucalypt communities ------------------------------------------------------------------
sv=pd.read_csv(f"{L}/svtm_region_pct.csv"); sv=sv[sv.pid.notna()].drop_duplicates("pid")
nm=sv.PCTName.fillna("").str.lower()
euc=nm.str.contains(r"eucalypt|gum|box|stringybark|peppermint|ironbark|ash|bloodwood|mallee|apple|woodland|forest")
aca=nm.str.contains(r"acacia|wattle|blackwood")
euc_pids=set(sv.pid[euc & ~aca])
print("SVTM eucalypt applied:",
      apply(g.pid.isin(euc_pids).values & (g.dist_soft_m>200).values,"eucalypt","SVTM_eucalypt_PCT",SVTM_EUC),flush=True)
# SVTM 'other communities' still NOT used: native non-eucalypt, scored 0.31 in v2.

g["label_cls"]=g.cls2.fillna("unlabelled"); g["provenance"]=g.prov2.fillna(""); g["label_conf"]=g.conf2.astype(float)
g=g.drop(columns=["cls2","prov2","conf2"])
lab=g[g.label_cls!="unlabelled"]
print("\nTOTAL labelled:",len(lab),"of",len(g),flush=True)
print("by class:",g.label_cls.value_counts().to_dict(),flush=True)
print("by provenance:",g.provenance.value_counts().to_dict(),flush=True)
print("mean conf by provenance:",lab.groupby("provenance").label_conf.mean().round(3).to_dict(),flush=True)
blk=(np.floor(lab.cxm/5000).astype(int).astype(str)+"_"+np.floor(lab.cym/5000).astype(int).astype(str))
print("5km blocks per class:",{c:int(blk[lab.label_cls.values==c].nunique()) for c in lab.label_cls.unique()},flush=True)
g.to_parquet(a.out); print("wrote",a.out,flush=True)
