#!/usr/bin/env python3
"""Blind contact sheets from a chip_index.csv (ACTmapi / Wayback nadir chips).
Tiles carry a short code only; key.csv holds code -> pid/stratum for the join afterwards.
usage: python make_chip_sheets.py CHIP_INDEX OUT_DIR [--per 6] [--cols 3] [--max 150] [--prefix N] [--exclude CSV]
"""
import os, argparse, pandas as pd
from PIL import Image, ImageDraw
ap=argparse.ArgumentParser(); ap.add_argument('index'); ap.add_argument('out')
ap.add_argument('--per',type=int,default=6); ap.add_argument('--cols',type=int,default=3)
ap.add_argument('--max',type=int,default=150); ap.add_argument('--prefix',default='N')
ap.add_argument('--seed',type=int,default=5); ap.add_argument('--tile',type=int,default=700)
ap.add_argument('--exclude',default=None,help='CSV with a pid column to leave out (already interpreted)')
a=ap.parse_args(); os.makedirs(os.path.join(a.out,'sheets'),exist_ok=True)
d=pd.read_csv(a.index)
if a.exclude and os.path.exists(a.exclude):
    ex=set(pd.read_csv(a.exclude).pid); d=d[~d.pid.isin(ex)]; print("excluded",len(ex),"already-interpreted pids")
d=d.sample(min(a.max,len(d)),random_state=a.seed).reset_index(drop=True)
d['code']=[f"{a.prefix}{i+1:03d}" for i in range(len(d))]
T=a.tile; cols=a.cols
for s in range((len(d)+a.per-1)//a.per):
    grp=d.iloc[s*a.per:(s+1)*a.per]; rows=(len(grp)+cols-1)//cols
    sheet=Image.new('RGB',(cols*T,rows*T),(15,15,15))
    for i,(_,r) in enumerate(grp.iterrows()):
        try: im=Image.open(r.png).convert('RGB').resize((T,T))
        except Exception: continue
        dr=ImageDraw.Draw(im); t=r.code
        dr.rectangle([0,0,len(t)*11+14,26],fill=(0,0,0)); dr.text((6,7),t,fill=(255,255,0))
        sheet.paste(im,((i%cols)*T,(i//cols)*T))
    sheet.save(os.path.join(a.out,'sheets',f"sheet_{s+1:02d}.png"))
keep=[c for c in ['code','pid','stratum','weak_label','provenance','width_px','category_name','png'] if c in d.columns]
d[keep].to_csv(os.path.join(a.out,'key.csv'),index=False)
print("sheets:",(len(d)+a.per-1)//a.per,"chips:",len(d),"->",a.out)
