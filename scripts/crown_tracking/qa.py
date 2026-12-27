"""QA figure per tile: each survey's CHM with its crowns (same colour = same tree), for a 250 m window."""
import sys, os, numpy as np, geopandas as gpd, rasterio
from rasterio.windows import from_bounds
from shapely.geometry import box
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
trees_dir, chm_dir, out_dir = sys.argv[1:4]; tiles = [l.strip().split(',') for l in open(sys.argv[4]) if l.strip()]
os.makedirs(out_dir, exist_ok=True)
S = ['2015', '2020', '2025']
for e, n in tiles:
    e, n = int(float(e)), int(float(n)); stub = f'{e}_{n}'; f = f'{trees_dir}/{stub}_trees.gpkg'
    if not os.path.exists(f): continue
    t = gpd.read_file(f, layer='trees'); cr = gpd.read_file(f, layer='crowns')
    rng = np.random.default_rng(0); col = {i: rng.random(3) * 0.8 + 0.2 for i in t.tree_id}
    b = (e + 375, n + 375, e + 625, n + 625); bx = box(*b)
    fig, ax = plt.subplots(1, 3, figsize=(21, 7.3))
    for a, s in zip(ax, S):
        with rasterio.open(f'{chm_dir}/{s}.vrt') as src:
            w = from_bounds(*b, transform=src.transform); img = src.read(1, window=w, boundless=True, fill_value=-9999)
        a.imshow(np.where(img < -1, np.nan, img), extent=[b[0], b[2], b[1], b[3]], cmap='Greys_r', vmin=0, vmax=30)
        c = cr[(cr.survey == s) & cr.intersects(bx)]
        for _, r in c.iterrows(): gpd.GeoSeries([r.geometry]).boundary.plot(ax=a, color=col.get(r.tree_id, 'w'), lw=0.8)
        a.set_xlim(b[0], b[2]); a.set_ylim(b[1], b[3]); a.set_xticks([]); a.set_yticks([])
        a.set_title(f'{stub} {s}: {int(t[f"present_{s}"].sum())} trees in tile')
    plt.tight_layout(); plt.savefig(f'{out_dir}/{stub}_qa.png', dpi=60); plt.close()
    print('qa', stub, flush=True)
