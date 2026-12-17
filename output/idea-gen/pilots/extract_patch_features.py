#!/usr/bin/env python3
"""Per-patch zonal features from raster stacks (S2 monthly composites, Tessera embeddings, LiDAR percent cover).

usage: python extract_patch_features.py LABELS_PARQUET OUT_PARQUET [--s2 DIR] [--tessera DIR] [--pcover GLOB]
Patch footprints (EPSG:3577 polygons) are rasterised onto each raster's own grid (no raster resampling),
so registration is exact for the S2 stack (EPSG:3577, 10 m) and Tessera tiles (UTM, 10 m).
Features: per band mean/median/std/count; S2 monthly indices (NDVI, NDRE1, NDYI, NBR, NDMI, CIre, EVI2);
seasonal (DJF/MAM/JJA/SON) medians and annual amplitude; Tessera mean + median (128-d each) + core-only mean.
"""
import sys, os, glob, re, argparse, time
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio import features as rfeat
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)

S2B = ['blue', 'green', 'red', 're1', 're2', 're3', 'nir1', 'nir2', 'swir2', 'swir3', 'nobs']

def zonal(raster, gdf, band_names=None, stats=('mean', 'median', 'std', 'count'), prefix='', erode_m=0.0, nodata=None, scale=1.0):
    """Zonal stats of every band of `raster` over gdf polygons. Returns DataFrame indexed by gdf.index."""
    with rasterio.open(raster) as src:
        g = gdf.to_crs(src.crs)
        if erode_m > 0:
            g = g.copy(); g['geometry'] = g.geometry.buffer(-erode_m); g = g[~g.geometry.is_empty]
        b = g.total_bounds
        win = rasterio.windows.from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
        win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        if win.width <= 0 or win.height <= 0: return pd.DataFrame(index=gdf.index)
        tr = src.window_transform(win)
        arr = src.read(window=win).astype('float32')
        nd = src.nodata if nodata is None else nodata
        if nd is not None: arr[arr == nd] = np.nan
        arr *= scale
        names = band_names or [f'b{i+1}' for i in range(src.count)]
    ids = rfeat.rasterize(((geom, i + 1) for i, geom in enumerate(g.geometry.values)), out_shape=(int(win.height), int(win.width)), transform=tr, fill=0, dtype='int32', all_touched=False)
    m = ids > 0
    if m.sum() == 0: return pd.DataFrame(index=gdf.index)
    df = pd.DataFrame(arr[:, m].T, columns=names); df['_id'] = ids[m]
    gb = df.groupby('_id')
    outs = []
    for s in stats:
        if s == 'count': o = gb[names[0]].count().rename(f'{prefix}npx'); outs.append(o); continue
        o = getattr(gb, s)(); o.columns = [f'{prefix}{c}_{s}' for c in o.columns]; outs.append(o)
    out = pd.concat(outs, axis=1)
    out.index = g.index[out.index.values - 1]
    return out.reindex(gdf.index)

def s2_indices(df, months):
    """Derived indices from per-patch monthly band medians."""
    f = {}
    for m in months:
        b = lambda n: df[f's2_{m}_{n}_median']
        eps = 1e-6
        f[f's2_{m}_ndvi'] = (b('nir1') - b('red')) / (b('nir1') + b('red') + eps)
        f[f's2_{m}_ndre1'] = (b('nir1') - b('re1')) / (b('nir1') + b('re1') + eps)
        f[f's2_{m}_ndyi'] = (b('green') - b('blue')) / (b('green') + b('blue') + eps)
        f[f's2_{m}_nbr'] = (b('nir1') - b('swir3')) / (b('nir1') + b('swir3') + eps)
        f[f's2_{m}_ndmi'] = (b('nir1') - b('swir2')) / (b('nir1') + b('swir2') + eps)
        f[f's2_{m}_cire'] = b('re3') / (b('re1') + eps) - 1
        f[f's2_{m}_evi2'] = 2.5 * (b('nir1') - b('red')) / (b('nir1') + 2.4 * b('red') + 1 + eps)
    return pd.DataFrame(f, index=df.index)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('labels'); ap.add_argument('out'); ap.add_argument('--s2'); ap.add_argument('--tessera'); ap.add_argument('--pcover'); ap.add_argument('--tessera-stats', action='store_true', help='also min/max/std pooling of embeddings (Corley et al. 2026 stats pooling)'); ap.add_argument('--shift', nargs=2, type=float, default=(0.0, 0.0), help='translate footprints by dx dy metres (registration sensitivity)')
    a = ap.parse_args()
    g = gpd.read_parquet(a.labels); log('patches', len(g))
    if a.shift != (0.0, 0.0) and tuple(a.shift) != (0.0, 0.0):
        from shapely.affinity import translate
        g = g.copy(); g['geometry'] = g.geometry.apply(lambda gm: translate(gm, xoff=a.shift[0], yoff=a.shift[1])); log('applied footprint shift', a.shift)
    feats = [g.drop(columns='geometry')]
    if a.s2:
        months = []; permonth = {}
        for f in sorted(glob.glob(os.path.join(a.s2, '*', 's2_box*_20??-??.tif')) + glob.glob(os.path.join(a.s2, 's2_box*_20??-??.tif'))):
            mm = re.search(r'(\d{4})-(\d{2})\.tif$', f); m = f'm{int(mm.group(2)):02d}'
            # box code was hardcoded to the pilot names (A, B, C00-C23); scale-up codes like
            # S0307q00 did not match and crashed on None.group(1). Accept any code, and when the
            # patch file is already box-specific (its `box` column holds the parent 55 km code)
            # just use every patch in it.
            bm = re.search(r'box([A-Za-z0-9]+)_\d{4}-\d{2}\.tif$', f)
            box = bm.group(1) if bm else None
            sub = g[g.box == box] if (box is not None and (g.box == box).any()) else g
            if len(sub) == 0: continue
            z = zonal(f, sub, band_names=S2B, stats=('mean', 'median', 'std', 'count'), prefix=f's2_{m}_', nodata=-999, scale=1e-4)
            z[f's2_{m}_nobs_median'] *= 1e4  # undo reflectance scaling on the obs-count band
            # rows are disjoint across boxes: merge same-month tiles instead of appending duplicate columns
            permonth[m] = z if m not in permonth else permonth[m].combine_first(z)
            months.append(m); log('S2', os.path.basename(f), 'patches with px:', int(z[f's2_{m}_npx'].notna().sum()))
        months = sorted(set(months))
        for m in months: feats.append(permonth[m].reindex(g.index))
        if months:
            df = pd.concat(feats, axis=1)
            idx = s2_indices(df, months); feats.append(idx)
            # seasonal medians of NDVI/NDRE/NDYI and amplitude
            seas = {'DJF': ['m12', 'm01', 'm02'], 'MAM': ['m03', 'm04', 'm05'], 'JJA': ['m06', 'm07', 'm08'], 'SON': ['m09', 'm10', 'm11']}
            sd = {}
            for ix in ['ndvi', 'ndre1', 'ndyi', 'nbr', 'cire']:
                cols = [f's2_{m}_{ix}' for m in months]
                sd[f's2_{ix}_annmed'] = idx[cols].median(axis=1); sd[f's2_{ix}_amp'] = idx[cols].max(axis=1) - idx[cols].min(axis=1)
                for s, ms in seas.items():
                    c = [f's2_{m}_{ix}' for m in ms if m in months]
                    if c: sd[f's2_{ix}_{s}'] = idx[c].median(axis=1)
            for bn in S2B[:-1]:
                cols = [f's2_{m}_{bn}_median' for m in months]
                sd[f's2_{bn}_annmed'] = df[cols].median(axis=1); sd[f's2_{bn}_amp'] = df[cols].max(axis=1) - df[cols].min(axis=1)
            feats.append(pd.DataFrame(sd, index=g.index))
    if a.tessera:
        tiles = sorted(glob.glob(os.path.join(a.tessera, '**', 'grid_*_2024.tiff'), recursive=True)); log('tessera tiles', len(tiles))
        parts = []
        for f in tiles:
            with rasterio.open(f) as src: bb = gpd.GeoSeries([__import__('shapely').geometry.box(*src.bounds)], crs=src.crs).to_crs(3577).iloc[0]
            sub = g[g.geometry.intersects(bb)]
            if len(sub) == 0: continue
            names = [f'e{i:03d}' for i in range(128)]
            z1 = zonal(f, sub, band_names=names, stats=('mean', 'median', 'count'), prefix='tes_')
            z2 = zonal(f, sub, band_names=names, stats=('mean',), prefix='tescore_', erode_m=10)
            z3 = zonal(f, sub, band_names=names, stats=('min', 'max', 'std'), prefix='tesstat_') if a.tessera_stats else pd.DataFrame(index=sub.index)
            parts.append(pd.concat([z1, z2, z3], axis=1)); log('tessera', os.path.basename(f), 'patches:', int(z1['tes_npx'].notna().sum()))
        if parts:
            tz = pd.concat(parts).groupby(level=0).mean()  # patches spanning two tiles: average
            feats.append(tz.reindex(g.index))
    if a.pcover:
        parts = []
        for f in sorted(glob.glob(a.pcover)):
            with rasterio.open(f) as src: bb = gpd.GeoSeries([__import__('shapely').geometry.box(*src.bounds)], crs=src.crs).to_crs(3577).iloc[0]
            sub = g[g.geometry.intersects(bb)]
            if len(sub) == 0: continue
            parts.append(zonal(f, sub, band_names=['pcover'], stats=('mean', 'count'), prefix='lidar_'))
        if parts: feats.append(pd.concat(parts).groupby(level=0).mean().reindex(g.index))
    out = pd.concat(feats, axis=1); out = out.loc[:, ~out.columns.duplicated()]
    out.to_parquet(a.out); log('wrote', a.out, out.shape)

if __name__ == '__main__':
    main()
