#!/usr/bin/env python3
"""Assemble blind 2x2 contact sheets of Mapillary street-level images for photo-interpretation.
Tiles carry a short code only (no weak label) so interpretation is not anchored by the label under audit.
usage: python make_svi_sheets.py INDEX_CSV OUT_DIR [--per 4] [--max 120] [--prefix M]
Writes sheets/sheet_NN.png and key.csv (code -> pid, img, weak_label) for the join afterwards.
"""
import os, argparse, pandas as pd
from PIL import Image, ImageDraw
ap=argparse.ArgumentParser(); ap.add_argument('index'); ap.add_argument('out')
ap.add_argument('--per',type=int,default=4); ap.add_argument('--max',type=int,default=120)
ap.add_argument('--prefix',default='M'); ap.add_argument('--seed',type=int,default=7)
a=ap.parse_args(); os.makedirs(os.path.join(a.out,'sheets'),exist_ok=True)
d=pd.read_csv(a.index); d=d[d.has_image==True].copy()
d=d.sample(min(a.max,len(d)),random_state=a.seed).reset_index(drop=True)
d['code']=[f"{a.prefix}{i+1:03d}" for i in range(len(d))]
cols=2; W,H=1024,576
for s in range((len(d)+a.per-1)//a.per):
    grp=d.iloc[s*a.per:(s+1)*a.per]
    rows=(len(grp)+cols-1)//cols
    sheet=Image.new('RGB',(cols*W, rows*H),(15,15,15))
    for i,(_,r) in enumerate(grp.iterrows()):
        try: im=Image.open(r.img).convert('RGB').resize((W,H))
        except Exception: continue
        dr=ImageDraw.Draw(im); t=r.code
        dr.rectangle([0,0,len(t)*11+14,26],fill=(0,0,0)); dr.text((6,7),t,fill=(255,255,0))
        sheet.paste(im,((i%cols)*W,(i//cols)*H))
    sheet.save(os.path.join(a.out,'sheets',f"sheet_{s+1:02d}.png"))
d[['code','pid','img','weak_label','provenance','dist_m','facing_off_deg','is_pano']].to_csv(
    os.path.join(a.out,'key.csv'),index=False)
print("sheets:",(len(d)+a.per-1)//a.per,"images:",len(d),"->",a.out)
