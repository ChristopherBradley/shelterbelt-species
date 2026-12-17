#!/usr/bin/env python3
"""Assemble a captioned figure panel from named image files, for the report.
usage: python make_figure.py OUT.png "path|caption" "path|caption" ... [--cols 3] [--tile 640] [--title T]
"""
import sys, argparse
from PIL import Image, ImageDraw, ImageFont
ap=argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('items',nargs='+')
ap.add_argument('--cols',type=int,default=3); ap.add_argument('--tile',type=int,default=640)
ap.add_argument('--title',default=''); ap.add_argument('--cap',type=int,default=54)
a=ap.parse_args()
def fnt(sz):
    for p in ["/usr/share/fonts/dejavu/DejaVuSans.ttf","/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf"]:
        try: return ImageFont.truetype(p,sz)
        except Exception: pass
    return ImageFont.load_default()
F=fnt(17); FT=fnt(26)
T=a.tile; C=a.cap; cols=a.cols
items=[i.split('|',1) for i in a.items]
rows=(len(items)+cols-1)//cols
top=44 if a.title else 0
sheet=Image.new('RGB',(cols*T, top+rows*(T+C)),(18,18,20))
d0=ImageDraw.Draw(sheet)
if a.title: d0.text((12,10), a.title, fill=(255,255,255), font=FT)
for i,(p,cap) in enumerate(items):
    try: im=Image.open(p).convert('RGB')
    except Exception as e: print("skip",p,e); continue
    w,h=im.size; s=min(w,h); im=im.crop(((w-s)//2,(h-s)//2,(w-s)//2+s,(h-s)//2+s)).resize((T,T))
    x=(i%cols)*T; y=top+(i//cols)*(T+C)
    sheet.paste(im,(x,y))
    d=ImageDraw.Draw(sheet)
    words=cap.split(); lines=[]; cur=""
    for wd in words:
        t=(cur+" "+wd).strip()
        if d.textlength(t,font=F) > T-16: lines.append(cur); cur=wd
        else: cur=t
    lines.append(cur)
    for j,ln in enumerate(lines[:2]):
        d.text((x+8, y+T+6+j*22), ln, fill=(235,235,235), font=F)
sheet.save(a.out); print("wrote",a.out,sheet.size)
