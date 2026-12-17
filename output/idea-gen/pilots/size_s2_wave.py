#!/usr/bin/env python3
"""Size the S2 scale-up wave to the remaining SU budget, and pick sub-boxes spread across the tiles.

Sub-boxes are chosen by farthest-point sampling on their centroids so that whatever fraction of the
69 we can afford still spans all four tiles, rather than covering one corner densely. Regional stats
computed from a spatially spread sample are the point of the exercise.

usage: python size_s2_wave.py --min-per-box 20 --ncpus 4 --spent 220 [--ceiling 2000] [--reserve 250]
"""
import json, argparse, numpy as np
ap=argparse.ArgumentParser()
ap.add_argument('--min-per-box',type=float,required=True,help='measured wall minutes per sub-box')
ap.add_argument('--ncpus',type=int,required=True)
ap.add_argument('--spent',type=float,required=True)
ap.add_argument('--ceiling',type=float,default=2000)
ap.add_argument('--reserve',type=float,default=250,help='SU held back for feature extraction, training and deploy')
ap.add_argument('--safety',type=float,default=1.35,help='multiplier on the measured cost, for variance and queue slop')
ap.add_argument('--out',default='/g/data/xe2/cb8590/shelterbelt_species/data/labels/scaleup_codes_wave.txt')
a=ap.parse_args()
J="/g/data/xe2/cb8590/shelterbelt_species/data/labels/scaleup_subboxes.json"
d=dict(json.load(open(J))["subboxes"]); codes=sorted(d)
su_box = (a.min_per_box/60.0) * a.ncpus * 2.0 * a.safety
avail  = a.ceiling - a.spent - a.reserve
n = int(max(0, min(len(codes), np.floor(avail/su_box))))
print(f"measured {a.min_per_box:.1f} min/box at ncpus={a.ncpus}  ->  {su_box:.2f} SU/box (incl {a.safety}x safety)")
print(f"budget: ceiling {a.ceiling:.0f} - spent {a.spent:.0f} - reserve {a.reserve:.0f} = {avail:.0f} SU available")
print(f"affordable sub-boxes: {n} of {len(codes)}")
if n==0: raise SystemExit("cannot afford any sub-box at this cost; reduce scope another way")
cen={c:(( d[c][0]+d[c][1])/2.0, (d[c][2]+d[c][3])/2.0) for c in codes}
pts=np.array([cen[c] for c in codes])
sel=[int(np.argmin(pts[:,0]+pts[:,1]))]          # deterministic start
for _ in range(n-1):
    dist=np.min(np.linalg.norm(pts[:,None,:]-pts[None,sel,:],axis=2),axis=1)
    dist[sel]=-1; sel.append(int(np.argmax(dist)))
chosen=[codes[i] for i in sel]
open(a.out,'w').write("\n".join(chosen)+"\n")
area=n*3025
print(f"selected {n} sub-boxes, {area:,} km2 ({100*n/len(codes):.0f}% of the planned 208,725 km2)")
print(f"estimated wave cost: {n*su_box:.0f} SU  -> projected total {a.spent + n*su_box:.0f} of {a.ceiling:.0f}")
print("wrote",a.out)
