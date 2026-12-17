#!/usr/bin/env python3
"""v3 region label merge: adds the region-wide SVTM lookup and drops the SVTM 'other communities'
mislabel (those are native non-eucalypt communities, not planted exotics; they scored 0.31 accuracy in v2).
Priority: ACT_crown (0.90) > ACT_register (0.80) > ABARES interior (0.95)/edge (0.75) > SVTM eucalypt (0.60).
usage: python merge_labels_v3.py OUT_PARQUET"""
import sys, numpy as np, pandas as pd, geopandas as gpd
L="/g/data/xe2/cb8590/shelterbelt_species/data/labels"; out=sys.argv[1]
g=gpd.read_parquet(f"{L}/region_patches_canberra.parquet"); print("region patches:",len(g),flush=True)
g["cls2"]=None; g["prov2"]=None; g["conf2"]=0.0
def apply(mask,cls,prov,conf):
    m=mask & g.cls2.isna(); g.loc[m,["cls2","prov2","conf2"]]=[cls,prov,conf]; return int(m.sum())
cr=pd.read_csv(f"{L}/act_crown_patch_all.csv"); cr=cr[(cr.n_crowns>=2)&(cr.purity>=0.8)]
dom=g.pid.map(dict(zip(cr.pid,cr.dominant)))
print("ACT_crown:",{c:apply(dom.eq(c).values,c,"ACT_crown",0.90) for c in ["pine","eucalypt","other_exotic","acacia"]},flush=True)
rg=pd.read_csv(f"{L}/act_register_patch_all.csv"); rg=rg[(rg.n_pts>=2)&(rg.purity>=0.8)]
domr=g.pid.map(dict(zip(rg.pid,rg.dominant)))
print("ACT_register:",{c:apply(domr.eq(c).values,c,"ACT_register",0.80) for c in ["pine","eucalypt","other_exotic","acacia"]},flush=True)
# sanity filter: an ABARES softwood polygon whose patch has almost no vegetation signal in 2024 is a
# harvested/replanted coupe, not standing pine (~6% of interiors). Verified on chips + NDVI distribution.
# Winter-NDVI filter. A photo-interpretation audit of 23 ABARES-softwood chips found only 11 carried standing
# pine canopy; 10 were harvested coupes. Annual NDVI barely separates them (AUC 0.53-0.71) because coupes regrow
# grass, but WINTER NDVI does (AUC 0.807; evergreen pine 0.51 vs dry grass 0.36). Threshold 0.439 = best balanced
# accuracy (0.809) on those 21 verified chips. CAVEAT: fitted on n=21; those chips are logged in DEVIATIONS.
ndvi=pd.read_parquet("/g/data/xe2/cb8590/shelterbelt_species/data/features/feat_region_s2_shift0_0.parquet",
                     columns=["pid","s2_ndvi_JJA"]).set_index("pid")["s2_ndvi_JJA"]
veg=g.pid.map(ndvi).fillna(0) >= 0.439
print("ABARES pine dropped as cleared (winter NDVI<0.439):",
      int(((g.provenance.isin(["ABARES_soft_interior","ABARES_soft_edge"])) & ~veg).sum()),flush=True)
print("ABARES interior:",apply(((g.provenance=="ABARES_soft_interior")&veg).values,"pine","ABARES_soft_interior",0.95),
      "edge:",apply(((g.provenance=="ABARES_soft_edge")&veg).values,"pine","ABARES_soft_edge",0.75),flush=True)
sv=pd.read_csv(f"{L}/svtm_region_pct.csv"); sv=sv[sv.pid.notna()].drop_duplicates("pid")
nm=sv.PCTName.fillna("").str.lower()
euc=nm.str.contains(r"eucalypt|gum|box|stringybark|peppermint|ironbark|ash|bloodwood|mallee|apple|woodland|forest")
aca=nm.str.contains(r"acacia|wattle|blackwood")
euc_pids=set(sv.pid[euc & ~aca]); aca_pids=set(sv.pid[aca])
print("SVTM region rows:",len(sv),"| eucalypt-community pids:",len(euc_pids),"| acacia-named pids:",len(aca_pids),flush=True)
print("SVTM eucalypt applied:",apply(g.pid.isin(euc_pids).values & (g.dist_soft_m>200).values,"eucalypt","SVTM_eucalypt_PCT",0.60),flush=True)
# NOTE: SVTM 'other communities' deliberately NOT used as a class (native non-eucalypt, mislabelled as exotic in v2)
g["label_cls"]=g.cls2.fillna("unlabelled"); g["provenance"]=g.prov2.fillna(""); g["label_conf"]=g.conf2
g=g.drop(columns=["cls2","prov2","conf2"])
lab=g[g.label_cls!="unlabelled"]
print("\nTOTAL labelled:",len(lab),"of",len(g),flush=True)
print("by class:",g.label_cls.value_counts().to_dict(),flush=True)
print("by provenance:",g.provenance.value_counts().to_dict(),flush=True)
blk=(np.floor(lab.cxm/5000).astype(int).astype(str)+"_"+np.floor(lab.cym/5000).astype(int).astype(str))
print("5km blocks per class:",{c:int(blk[lab.label_cls.values==c].nunique()) for c in lab.label_cls.unique()},flush=True)
print("labelled by width bin:",pd.crosstab(lab.width_bin,lab.label_cls).to_dict(),flush=True)
g.to_parquet(out); print("wrote",out,flush=True)
