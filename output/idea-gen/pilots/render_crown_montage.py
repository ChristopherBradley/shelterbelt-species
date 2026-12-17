#!/usr/bin/env python3
"""Render a labelled montage of individual ACT LiDAR crowns on ACTmapi imagery.
Used to calibrate photo-interpretation against the ACT tree register genus.
usage: python render_crown_montage.py OUT.png --genus Pinus --n 12 [--crownids a,b,c] [--cols 4]
"""
import os, io, time, argparse, numpy as np, geopandas as gpd, requests
from PIL import Image, ImageDraw
t0=time.time(); log=lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
BASE="https://data4.actmapi.act.gov.au/arcgis/rest/services/ACT_IMAGERY_MGA2020/{cap}/ImageServer/exportImage"
CR="/g/data/xe2/John/Data/ACTtrees/ACTGOV_Mature_Trees_2020_sppID_singles.gpkg"
ap=argparse.ArgumentParser(); ap.add_argument('out')
ap.add_argument('--genus',default=None); ap.add_argument('--crownids',default=None)
ap.add_argument('--n',type=int,default=12); ap.add_argument('--cols',type=int,default=4)
ap.add_argument('--half',type=float,default=15.0); ap.add_argument('--pix',type=float,default=0.075)
ap.add_argument('--capture',default='2021_12_full_75mm'); ap.add_argument('--seed',type=int,default=3)
ap.add_argument('--outline',action='store_true'); ap.add_argument('--label',default='')
a=ap.parse_args()
S=requests.Session(); S.headers['User-Agent']='shelterbelt-species/0.3'
cr=gpd.read_file(CR, columns=['crownID','sp_list','max_height'])
cr["gen"]=cr.sp_list.astype(str).str.split("_").str[0]
if a.crownids: sel=cr[cr.crownID.isin([int(x) for x in a.crownids.split(',')])].copy()
else:          sel=cr[cr.gen.eq(a.genus)].sample(a.n,random_state=a.seed).copy()
log("crowns:",len(sel),sel.gen.value_counts().to_dict())
T=int(2*a.half/a.pix); tiles=[]
for _,r in sel.iterrows():
    c=r.geometry.centroid; cx,cy=c.x,c.y
    bbox=f"{cx-a.half},{cy-a.half},{cx+a.half},{cy+a.half}"
    im=None
    for att in range(3):
        try:
            resp=S.get(BASE.format(cap=a.capture),params={'bbox':bbox,'bboxSR':7855,'imageSR':7855,
                       'size':f"{T},{T}",'format':'png','interpolation':'RSP_BilinearInterpolation','f':'image'},timeout=90)
            if resp.status_code==200 and len(resp.content)>2000:
                im=Image.open(io.BytesIO(resp.content)).convert('RGB'); break
        except Exception as e: log("retry",r.crownID,e)
        time.sleep(2)
    if im is None: log("FAILED",r.crownID); continue
    d=ImageDraw.Draw(im)
    if a.outline:
        for gm in getattr(r.geometry,'geoms',[r.geometry]):
            pts=[((X-(cx-a.half))/a.pix, ((cy+a.half)-Y)/a.pix) for X,Y in gm.exterior.coords]
            d.line(pts+[pts[0]], fill=(255,255,0), width=2)
    txt=f"{r.gen} {r.max_height:.0f}m"
    d.rectangle([0,0,len(txt)*7+8,18], fill=(0,0,0)); d.text((4,4), txt, fill=(255,255,0))
    d.line([(10,T-12),(10+int(5/a.pix),T-12)], fill=(255,255,255), width=3)  # 5 m bar
    tiles.append(im)
cols=a.cols; rows=(len(tiles)+cols-1)//cols
sheet=Image.new('RGB',(cols*T, rows*T),(20,20,20))
for i,im in enumerate(tiles): sheet.paste(im,((i%cols)*T,(i//cols)*T))
sheet.save(a.out); log("wrote",a.out,sheet.size)
