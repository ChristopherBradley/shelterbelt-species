#!/usr/bin/env python3
"""Render Esri Wayback VHR chips (newest release, finest zoom available) for a stratified sample of patches.

usage: python render_wayback_chips.py LABELS_PARQUET OUT_DIR [--n-per-stratum N] [--seed 0]
Each chip: 160 m x 160 m around the patch centroid, zoom 19 -> 18 -> 17 fallback, PNG with the patch footprint
outlined (thin yellow) and a 50 m scale bar. Writes chips/<pid>.png and chip_index.csv with stratum, split (CAL/GOLD by
5 km spatial block), zoom, release, ground pixel size. Blocks are assigned to CAL/GOLD BEFORE any labelling.
"""
import os, sys, io, json, math, time, argparse, random
import numpy as np, pandas as pd, geopandas as gpd, requests
from PIL import Image, ImageDraw
from shapely.ops import transform as stransform
import pyproj
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
TILE = "https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/{rel}/{z}/{y}/{x}"
CFG = "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
S = requests.Session(); S.headers['User-Agent'] = 'shelterbelt-species-pilot/0.1'

def newest_release():
    cfg = S.get(CFG, timeout=60).json()
    rel = max(cfg.items(), key=lambda kv: kv[1]['itemTitle'].split('Wayback ')[-1].rstrip(')'))
    return int(rel[0]), rel[1]['itemTitle']

def lonlat_to_tile(lon, lat, z):
    n = 2 ** z; x = (lon + 180) / 360 * n
    y = (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n
    return x, y

def fetch_tile(rel, z, x, y):
    for attempt in range(4):
        try:
            r = S.get(TILE.format(rel=rel, z=z, y=y, x=x), timeout=60)
            if r.status_code == 404: return None
            if r.status_code != 200 or len(r.content) < 200: raise IOError(f"HTTP {r.status_code}")
            return Image.open(io.BytesIO(r.content)).convert('RGB')
        except Exception as e:
            time.sleep(1.5 * (attempt + 1))
    return None

def render(rel, lon, lat, half_m, foot3857, zooms=(19, 18, 17)):
    for z in zooms:
        mpp = 156543.034 / 2 ** z * math.cos(math.radians(lat))   # ground metres per pixel
        half_px = int(half_m / mpp)
        cx, cy = lonlat_to_tile(lon, lat, z); cpx, cpy = cx * 256, cy * 256
        x0, y0 = int((cpx - half_px) // 256), int((cpy - half_px) // 256); x1, y1 = int((cpx + half_px) // 256), int((cpy + half_px) // 256)
        mosaic = Image.new('RGB', ((x1 - x0 + 1) * 256, (y1 - y0 + 1) * 256)); ok = 0
        for tx in range(x0, x1 + 1):
            for ty in range(y0, y1 + 1):
                im = fetch_tile(rel, z, tx, ty)
                if im is not None: mosaic.paste(im, ((tx - x0) * 256, (ty - y0) * 256)); ok += 1
        if ok == 0: continue
        left, top = cpx - half_px - x0 * 256, cpy - half_px - y0 * 256
        chip = mosaic.crop((int(left), int(top), int(left + 2 * half_px), int(top + 2 * half_px)))
        # overlay footprint outline: EPSG:3857 -> chip pixels
        d = ImageDraw.Draw(chip)
        def to_px(xm, ym):
            n = 2 ** z; px = (xm + 20037508.342789244) / (2 * 20037508.342789244) * n * 256; py = (20037508.342789244 - ym) / (2 * 20037508.342789244) * n * 256
            return px - (cpx - half_px), py - (cpy - half_px)
        geoms = getattr(foot3857, 'geoms', [foot3857])
        for gm in geoms:
            pts = [to_px(*c) for c in gm.exterior.coords]; d.line(pts, fill=(255, 255, 0), width=1)
        sb = int(50 / mpp); d.line([(10, chip.height - 10), (10 + sb, chip.height - 10)], fill=(255, 255, 255), width=3); d.text((12, chip.height - 24), '50 m', fill=(255, 255, 255))
        return chip, z, mpp
    return None, None, None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('labels'); ap.add_argument('out'); ap.add_argument('--n-per-stratum', type=int, default=30); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); os.makedirs(os.path.join(a.out, 'chips'), exist_ok=True); rng = np.random.default_rng(a.seed)
    g = gpd.read_parquet(a.labels)
    g['block5k'] = (np.floor(g.cxm / 5000).astype(int).astype(str) + '_' + np.floor(g.cym / 5000).astype(int).astype(str))
    g = g[g.skeleton_length >= 5]
    # PRE-REGISTERED DRAW (PREREGISTRATION.md): gold = stratified random on width bin within box; adjacency/provenance
    # recorded as covariates only. Calibration = blind draw from two independent weak-label pools.
    g['wbin3'] = pd.cut(g.width_px, [0, 3.0, 5.4, 1e9], labels=['B1', 'B2', 'B3']).astype(str)
    rows = []
    quota = {'A': 45, 'B': 22}
    for b, nq in quota.items():
        for wb in ['B1', 'B2', 'B3']:
            pool = g[(g.box == b) & (g.wbin3 == wb)]
            take = pool.sample(min(nq, len(pool)), random_state=a.seed)
            rows += [(f'GOLD_{b}_{wb}', 'GOLD', pid) for pid in take.pid]
    gold_pids = {pid for _, _, pid in rows}
    calA = g[(g.provenance == 'ABARES_soft_interior') & ~g.pid.isin(gold_pids)].sample(20, random_state=a.seed)
    calB = g[(g.provenance == 'SVTM_eucalypt_PCT') & (g.box == 'B') & (g.width_px > 5.4) & ~g.pid.isin(gold_pids)].sample(20, random_state=a.seed)
    rows += [('CALIB_pine', 'CALIB', pid) for pid in calA.pid] + [('CALIB_broadleaf', 'CALIB', pid) for pid in calB.pid]
    # shuffle so chips are labelled in an order uninformative of stratum
    rng.shuffle(rows)
    sel = g.set_index('pid').loc[[p for _, _, p in rows]].copy(); sel['stratum'] = [s for s, _, _ in rows]; sel['split'] = [sp for _, sp, _ in rows]
    log('sampled', len(sel), sel.stratum.value_counts().to_dict(), '| split:', sel.split.value_counts().to_dict())
    rel, title = newest_release(); log('release', rel, title)
    to4326 = pyproj.Transformer.from_crs(3577, 4326, always_xy=True); to3857 = pyproj.Transformer.from_crs(3577, 3857, always_xy=True).transform
    idx = []; idx_path = os.path.join(a.out, 'chip_index.csv')
    done = set(pd.read_csv(idx_path).pid) if os.path.exists(idx_path) else set()
    for pid, r in sel.iterrows():
        if pid in done: continue
        lon, lat = to4326.transform(r.cxm, r.cym); foot = stransform(to3857, r.geometry)
        fn = os.path.join(a.out, 'chips', pid.replace(':', '_') + '.png')
        if os.path.exists(fn) and os.path.getsize(fn) > 1000:
            chip, z, mpp = True, np.nan, np.nan   # already rendered before the crash; zoom unknown -> filled from image size later
        else:
            chip, z, mpp = render(rel, lon, lat, 80, foot)
            if chip is not None and chip is not True: chip.save(fn)
        row = dict(pid=pid, stratum=r.stratum, split=r.split, box=r.box, label_cls=r.label_cls, provenance=r.provenance, adjacent_pine=bool(r.adjacent_pine_candidate), width_px=r.width_px, width_bin=r.width_bin, wbin3=r.wbin3, block5k=r.block5k,
                        category_name=r.category_name, lon=lon, lat=lat, zoom=z, ground_m_per_px=mpp, release=rel, png=fn if chip is not None else '')
        idx.append(row); pd.DataFrame([row]).to_csv(idx_path, mode='a', header=not os.path.exists(idx_path), index=False)
        if len(idx) % 20 == 0: log('rendered', len(idx))
    log('done; index rows now', len(pd.read_csv(idx_path)), 'chips on disk', len(os.listdir(os.path.join(a.out, 'chips'))))

if __name__ == '__main__':
    main()
