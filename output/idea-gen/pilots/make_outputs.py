#!/usr/bin/env python3
"""QGIS deliverables + figures from deployment predictions.
usage: python make_outputs.py PRED_PARQUET PATCH_GEOM_PARQUET VLM_JOINED_CSV CHIP_DIR METRICS_JSON OUT_DATA OUT_FIG
Writes: species GeoPackage (patch footprints + attributes), 10 m GeoTIFF (band1 species_code 1=pine 2=broadleaf-unresolved
3=other-unknown 0=no patch; band2 p_pine*100; band3 confidence*100), PNG quick-looks, confusion-matrix figure, failure gallery.
"""
import sys, os, json, numpy as np, pandas as pd, geopandas as gpd, rasterio, shutil
from rasterio import features as rfeat
from rasterio.transform import from_origin
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
pred_p, geom_p, vlm_p, chip_dir, metrics_p, out_data, out_fig = sys.argv[1:8]; os.makedirs(out_data, exist_ok=True); os.makedirs(out_fig, exist_ok=True)
pred = pd.read_parquet(pred_p); geom = gpd.read_parquet(geom_p)[['pid', 'geometry']]
gdf = geom.merge(pred, on='pid', how='inner'); gdf = gpd.GeoDataFrame(gdf, geometry='geometry', crs=3577)
print('patches with predictions:', len(gdf), gdf.species_group.value_counts().to_dict(), flush=True)
gdf.to_file(os.path.join(out_data, 'species_groups_canberra_region.gpkg'), driver='GPKG', layer='species_groups')
# raster
b = gdf.total_bounds; x0, y1 = np.floor(b[0] / 10) * 10, np.ceil(b[3] / 10) * 10; W, H = int((np.ceil(b[2] / 10) * 10 - x0) / 10), int((y1 - np.floor(b[1] / 10) * 10) / 10)
tr = from_origin(x0, y1, 10, 10); print('raster', W, 'x', H, flush=True)
code = rfeat.rasterize(((g, int(v)) for g, v in zip(gdf.geometry, gdf.species_code.fillna(3))), out_shape=(H, W), transform=tr, fill=0, dtype='uint8')
pp = rfeat.rasterize(((g, int(round(v * 100))) for g, v in zip(gdf.geometry, gdf.p_pine.fillna(0))), out_shape=(H, W), transform=tr, fill=255, dtype='uint8')
cf = rfeat.rasterize(((g, int(round(v * 100))) for g, v in zip(gdf.geometry, gdf.confidence.fillna(0))), out_shape=(H, W), transform=tr, fill=255, dtype='uint8')
prof = dict(driver='GTiff', height=H, width=W, count=3, dtype='uint8', crs='EPSG:3577', transform=tr, compress='deflate', tiled=True, blockxsize=512, blockysize=512, nodata=255)
with rasterio.open(os.path.join(out_data, 'species_groups_canberra_region_10m.tif'), 'w', **prof) as dst:
    dst.write(code, 1); dst.write(pp, 2); dst.write(cf, 3); dst.set_band_description(1, 'species_code 1=pine 2=broadleaf-unresolved 3=other-unknown 0=nopatch'); dst.set_band_description(2, 'p_pine x100'); dst.set_band_description(3, 'confidence x100')
    dst.update_tags(1, VALUE_1='pine', VALUE_2='broadleaf-unresolved', VALUE_3='other-unknown', VALUE_0='no woody patch')
# quick-look PNGs: 3 windows (pine-dense, broadleaf farmland, mixed)
cmap = {1: (0.10, 0.25, 0.60), 2: (0.35, 0.65, 0.25), 3: (0.75, 0.75, 0.75)}
wins = {}
pine = gdf[gdf.species_group == 'pine']
if len(pine): c = pine.geometry.centroid; wins['pine_dense'] = (c.x.median(), c.y.median())
wins['murrumbateman'] = (1552000, -3926000); wins['region_centre'] = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
for name, (cx, cy) in wins.items():
    sub = gdf.cx[cx - 6000: cx + 6000, cy - 6000: cy + 6000]
    if len(sub) == 0: continue
    fig, ax = plt.subplots(figsize=(8, 8)); sub.plot(ax=ax, color=[cmap.get(int(v), (0.5, 0.5, 0.5)) for v in sub.species_code.fillna(3)], linewidth=0)
    ax.set_title(f'{name}: pine (blue) / broadleaf-unresolved (green) / other-unknown (grey)\ncentre EPSG:3577 ({cx:.0f}, {cy:.0f}), 12 km window'); ax.set_aspect('equal'); ax.set_xlabel('E (m)'); ax.set_ylabel('N (m)')
    fig.savefig(os.path.join(out_fig, f'quicklook_{name}.png'), dpi=130, bbox_inches='tight'); plt.close(fig)
# confusion matrices from metrics
M = json.load(open(metrics_p)); items = [(k, M[k]) for k in ['cv_oof_all_pool_5km_blocked', 'cv_oof_gold_only'] if k in M]
fig, axes = plt.subplots(1, len(items), figsize=(5 * len(items), 4.5))
axes = np.atleast_1d(axes)
for ax, (k, m) in zip(axes, items):
    cm = np.array(m['confusion']); ax.imshow(cm, cmap='Blues'); ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(['broadleaf', 'pine']); ax.set_yticklabels(['broadleaf', 'pine']); ax.set_xlabel('predicted'); ax.set_ylabel('true')
    for i in range(2):
        for j in range(2): ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / max(cm[i].sum(), 1):.2f})", ha='center', va='center', color='black' if cm[i, j] < cm.max() / 2 else 'white')
    ax.set_title(f"{k}\nn={m['n']} OA={m['oa']:.2f} F1pine={m['f1_pine']:.2f} F1broad={m['f1_broadleaf']:.2f}", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(out_fig, 'confusion_matrices.png'), dpi=130); plt.close(fig)
# failure gallery: gold chips whose deployed prediction disagrees
v = pd.read_csv(vlm_p); v['cls'] = v.cls.astype(str).str.lower(); v = v[(v.confidence == 3) & v.cls.isin(['pine', 'broadleaf'])]
j = v.merge(pred[['pid', 'species_group', 'p_pine']], on='pid', how='inner'); j['pred2'] = np.where(j.species_group == 'pine', 'pine', np.where(j.species_group == 'broadleaf-unresolved', 'broadleaf', 'abstain'))
fails = j[(j.pred2 != j.cls)].sort_values('p_pine'); gal = os.path.join(out_fig, 'failure_gallery'); os.makedirs(gal, exist_ok=True)
rows = []
for _, r in fails.head(24).iterrows():
    src = os.path.join(chip_dir, r.pid.replace(':', '_') + '.png')
    if not os.path.exists(src): continue
    im = Image.open(src).convert('RGB'); d = ImageDraw.Draw(im); d.rectangle([0, 0, im.width, 14], fill=(0, 0, 0)); d.text((3, 2), f"gold={r.cls} pred={r.pred2} p_pine={r.p_pine:.2f}", fill=(255, 255, 0))
    im.save(os.path.join(gal, f"{r.cls}_as_{r.pred2}_{r.pid.replace(':', '_')}.png")); rows.append(dict(pid=r.pid, gold=r.cls, pred=r.pred2, p_pine=r.p_pine, rationale=r.rationale))
pd.DataFrame(rows).to_csv(os.path.join(gal, 'failure_gallery_index.csv'), index=False)
print('gold vs deployed:', pd.crosstab(j.cls, j.pred2).to_dict(), '| failures written:', len(rows), flush=True)
# copy a few chips of correct predictions as evidence
ok = j[j.pred2 == j.cls]; ev = os.path.join(out_fig, 'evidence_chips'); os.makedirs(ev, exist_ok=True)
for cls_ in ['pine', 'broadleaf']:
    for _, r in ok[ok.cls == cls_].head(6).iterrows():
        src = os.path.join(chip_dir, r.pid.replace(':', '_') + '.png')
        if os.path.exists(src): shutil.copy(src, os.path.join(ev, f"{cls_}_{r.pid.replace(':', '_')}.png"))
print('done', flush=True)
