#!/usr/bin/env python3
"""QGIS deliverables + figures for the multi-class species product.
usage: python make_outputs_v2.py PRED_PARQUET GEOM_PARQUET METRICS_JSON VLM_JOINED CHIP_DIR OUT_DATA OUT_FIG
Writes: GeoPackage (+ .qml style), 10 m GeoTIFF (band1 class code, band2 confidence x100, band3 p_pine x100),
quick-look PNGs with legend, confusion-matrix figures (CV multiclass + gold binary), failure gallery, class summary CSV.
"""
import sys, os, json, shutil, numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio import features as rfeat
from rasterio.transform import from_origin
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image, ImageDraw
pred_p, geom_p, metrics_p, vlm_p, chip_dir, out_data, out_fig = sys.argv[1:8]
os.makedirs(out_data, exist_ok=True); os.makedirs(out_fig, exist_ok=True)
CODE = {'pine':1,'eucalypt':2,'other_exotic':3,'other-unknown':4}
COL  = {'pine':(0.09,0.29,0.55),'eucalypt':(0.24,0.62,0.30),'other_exotic':(0.85,0.55,0.15),'other-unknown':(0.75,0.75,0.75)}
pred = pd.read_parquet(pred_p); geom = gpd.read_parquet(geom_p)[['pid','geometry']]
gdf = gpd.GeoDataFrame(geom.merge(pred, on='pid', how='inner'), geometry='geometry', crs=3577)
print("patches:", len(gdf), gdf.species_group.value_counts().to_dict(), flush=True)
gdf.to_file(os.path.join(out_data,'species_groups.gpkg'), driver='GPKG', layer='species_groups')
# QGIS style for the vector layer
cats = "".join(f'<category render="true" symbol="{i}" value="{k}" label="{k}"/>' for i,k in enumerate(CODE))
syms = "".join(f'<symbol name="{i}" type="fill"><layer class="SimpleFill"><Option type="Map">'
               f'<Option name="color" type="QString" value="{int(COL[k][0]*255)},{int(COL[k][1]*255)},{int(COL[k][2]*255)},255"/>'
               f'<Option name="outline_style" type="QString" value="no"/></Option></layer></symbol>' for i,k in enumerate(CODE))
open(os.path.join(out_data,'species_groups.qml'),'w').write(
 f'<!DOCTYPE qgis><qgis version="3.34"><renderer-v2 attr="species_group" type="categorizedSymbol">'
 f'<categories>{cats}</categories><symbols>{syms}</symbols></renderer-v2></qgis>')
# raster
b = gdf.total_bounds; x0=np.floor(b[0]/10)*10; y1=np.ceil(b[3]/10)*10
W=int((np.ceil(b[2]/10)*10-x0)/10); H=int((y1-np.floor(b[1]/10)*10)/10); tr=from_origin(x0,y1,10,10)
print("raster", W, "x", H, flush=True)
shapes = lambda vals: ((g,int(v)) for g,v in zip(gdf.geometry, vals))
code = rfeat.rasterize(shapes(gdf.species_code.fillna(4)), out_shape=(H,W), transform=tr, fill=0, dtype='uint8')
conf = rfeat.rasterize(shapes((gdf.confidence.fillna(0)*100).round()), out_shape=(H,W), transform=tr, fill=255, dtype='uint8')
ppine= rfeat.rasterize(shapes((gdf.p_pine.fillna(0)*100).round()), out_shape=(H,W), transform=tr, fill=255, dtype='uint8')
prof=dict(driver='GTiff',height=H,width=W,count=3,dtype='uint8',crs='EPSG:3577',transform=tr,compress='deflate',tiled=True,blockxsize=512,blockysize=512,nodata=255)
with rasterio.open(os.path.join(out_data,'species_groups_10m.tif'),'w',**prof) as dst:
    dst.write(code,1); dst.write(conf,2); dst.write(ppine,3)
    dst.set_band_description(1,'species 1=pine 2=eucalypt 3=other_exotic 4=other-unknown 0=nopatch')
    dst.set_band_description(2,'confidence x100'); dst.set_band_description(3,'p_pine x100')
    dst.update_tags(**{f'VALUE_{v}':k for k,v in CODE.items()}, VALUE_0='no woody patch')
# summary table
summ = gdf.groupby(['category_name','species_group']).size().unstack(fill_value=0)
summ.to_csv(os.path.join(out_data,'class_summary_by_category.csv'))
gdf.groupby(['width_bin','species_group']).size().unstack(fill_value=0).to_csv(os.path.join(out_data,'class_summary_by_width.csv'))
# quick-looks
handles=[Patch(facecolor=COL[k],label=k) for k in CODE]
wins={}
pin=gdf[gdf.species_group=='pine']
if len(pin): c=pin.geometry.centroid; wins['pine_dense']=(float(c.x.median()),float(c.y.median()))
euc=gdf[gdf.species_group=='eucalypt']
if len(euc): c=euc.geometry.centroid; wins['eucalypt_dense']=(float(c.x.median()),float(c.y.median()))
wins['canberra']=(1550000.0,-3955000.0); wins['region_centre']=(float((b[0]+b[2])/2),float((b[1]+b[3])/2))
for name,(cx,cy) in wins.items():
    sub=gdf.cx[cx-7000:cx+7000, cy-7000:cy+7000]
    if len(sub)==0: continue
    fig,ax=plt.subplots(figsize=(8.5,8.5))
    sub.plot(ax=ax,color=[COL.get(v,(0.5,0.5,0.5)) for v in sub.species_group],linewidth=0)
    ax.set_aspect('equal'); ax.set_xlabel('EPSG:3577 easting (m)'); ax.set_ylabel('northing (m)')
    ax.set_title(f"{name} — 14 km window, centre ({cx:.0f}, {cy:.0f})\n{len(sub)} woody patches")
    ax.legend(handles=handles,loc='lower right',fontsize=8,framealpha=0.9)
    fig.savefig(os.path.join(out_fig,f'quicklook_{name}.png'),dpi=140,bbox_inches='tight'); plt.close(fig)
# confusion matrices
M=json.load(open(metrics_p)); figs=[]
if 'cv_oof_5km_blocked' in M: figs.append(('5 km-blocked CV (weak labels)', M['cv_oof_5km_blocked'], M['classes']))
if 'gold_binary_pine_vs_rest' in M: figs.append(('independent VLM gold (binary)', M['gold_binary_pine_vs_rest'], ['rest','pine']))
if figs:
    fig,axes=plt.subplots(1,len(figs),figsize=(6*len(figs),5)); axes=np.atleast_1d(axes)
    for ax,(title,m,labels) in zip(axes,figs):
        cm=np.array(m['confusion']); ax.imshow(cm,cmap='Blues')
        ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels,rotation=30,ha='right'); ax.set_yticklabels(labels)
        ax.set_xlabel('predicted'); ax.set_ylabel('true')
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j,i,f"{cm[i,j]}\n({cm[i,j]/max(cm[i].sum(),1):.2f})",ha='center',va='center',fontsize=8,
                        color='white' if cm[i,j]>cm.max()/2 else 'black')
        sub = f"n={m['n']}" + (f" OA={m['oa']:.3f} macroF1={m['macro_f1']:.3f}" if 'macro_f1' in m else f" OA={m['oa']:.3f} F1pine={m['f1_pine']:.3f}")
        ax.set_title(f"{title}\n{sub}",fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out_fig,'confusion_matrices.png'),dpi=140); plt.close(fig)
# failure gallery vs VLM gold
if os.path.exists(vlm_p):
    v=pd.read_csv(vlm_p); v['cls']=v.cls.astype(str).str.lower()
    v=v[(v.confidence==3)&v.cls.isin(['pine','broadleaf'])]
    j=v.merge(pred[['pid','species_group','p_pine','confidence']].rename(columns={'confidence':'model_conf'}),on='pid',how='inner')
    j['pred_bin']=np.where(j.species_group=='pine','pine',np.where(j.species_group=='other-unknown','abstain','broadleaf'))
    fails=j[j.pred_bin!=j.cls].sort_values('p_pine'); gal=os.path.join(out_fig,'failure_gallery'); os.makedirs(gal,exist_ok=True)
    rows=[]
    for _,r in fails.head(24).iterrows():
        src=os.path.join(chip_dir,r.pid.replace(':','_')+'.png')
        if not os.path.exists(src): continue
        im=Image.open(src).convert('RGB'); d=ImageDraw.Draw(im); d.rectangle([0,0,im.width,15],fill=(0,0,0))
        d.text((3,2),f"gold={r.cls} pred={r.species_group} p_pine={r.p_pine:.2f}",fill=(255,255,0))
        im.save(os.path.join(gal,f"{r.cls}_as_{r.pred_bin}_{r.pid.replace(':','_')}.png"))
        rows.append(dict(pid=r.pid,gold=r.cls,pred=r.species_group,p_pine=r.p_pine))
    pd.DataFrame(rows).to_csv(os.path.join(gal,'failure_gallery_index.csv'),index=False)
    print("gold vs deployed:",pd.crosstab(j.cls,j.pred_bin).to_dict(),"| failure chips:",len(rows),flush=True)
    ev=os.path.join(out_fig,'evidence_chips'); os.makedirs(ev,exist_ok=True)
    ok=j[j.pred_bin==j.cls]
    for cls_ in ['pine','broadleaf']:
        for _,r in ok[ok.cls==cls_].head(6).iterrows():
            src=os.path.join(chip_dir,r.pid.replace(':','_')+'.png')
            if os.path.exists(src): shutil.copy(src,os.path.join(ev,f"{cls_}_{r.pid.replace(':','_')}.png"))
print("done",flush=True)
