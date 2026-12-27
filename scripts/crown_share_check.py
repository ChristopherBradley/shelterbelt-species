"""Contact sheets of random removed (or new) crowns over ACT Government aerial imagery, to read by eye.

Each row: one crown, outlined on the April 2020, November 2024 and December 2025 captures (lidar: April-May 2020, February 2025).
Imagery comes from the public ACTmapi services (imagery.py of the tree-mortality repo).

Usage: python crown_share_check.py share.gpkg outdir --layer removed_2020_2025 --where "suburb IS NOT NULL" --n 40 --seed 1 --name urban
"""
import argparse, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyogrio
import shapely
sys.path.insert(0, os.path.expanduser("~/Projects/tree-mortality/src"))
import imagery as I

CAPS = ("2020-04", "2024-11", "2025-12")
ap = argparse.ArgumentParser()
ap.add_argument("gpkg"); ap.add_argument("outdir"); ap.add_argument("--layer", default="removed_2020_2025")
ap.add_argument("--where", default=None); ap.add_argument("--n", type=int, default=40); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--name", default="sample"); ap.add_argument("--half", type=float, default=16)
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
ids = pyogrio.read_dataframe(a.gpkg, layer=a.layer, where=a.where, columns=[], read_geometry=False, fid_as_index=True).index.values
pick = np.sort(np.random.default_rng(a.seed).choice(ids, min(a.n, len(ids)), replace=False))
d = pyogrio.read_dataframe(a.gpkg, layer=a.layer, fids=pick, fid_as_index=True)
print(len(ids), "crowns in the layer selection;", len(d), "drawn")
d.drop(columns="geometry").assign(x=d.centroid.x.round(1), y=d.centroid.y.round(1)).to_csv(f"{a.outdir}/{a.name}.csv")
PER = 10
for s in range(0, len(d), PER):
    p = d.iloc[s:s + PER]
    fig, ax = plt.subplots(3, len(p), figsize=(1.9 * len(p), 6.1), squeeze=False)
    for j, (i, r) in enumerate(p.iterrows()):
        c = r.geometry.centroid; h = max(a.half, 0.9 * np.sqrt(r.area_m2))
        b = (c.x - h, c.y - h, c.x + h, c.y + h)
        for k, cap in enumerate(CAPS):
            q = ax[k, j]; q.set_xticks([]); q.set_yticks([])
            try:
                im = I.act_window(cap, *b, 0.15)
            except Exception as err:
                im = None; print(i, cap, repr(err)[:80])
            if im is not None:
                q.imshow(im, extent=(b[0], b[2], b[1], b[3]))
            for g in shapely.get_parts(r.geometry):
                q.plot(*g.exterior.xy, color="#ffe100", lw=0.9)
            q.set_xlim(b[0], b[2]); q.set_ylim(b[1], b[3])
            if j == 0: q.set_ylabel(cap)
        ax[0, j].set_title(f"{s + j + 1}: {r.height_m:.0f} m, {r.area_m2:.0f} m²", fontsize=8)
    fig.tight_layout(pad=0.4); fig.savefig(f"{a.outdir}/{a.name}_{s // PER + 1}.png", dpi=110); plt.close(fig)
print("Saved:", a.outdir)
