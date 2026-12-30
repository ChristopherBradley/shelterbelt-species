#!/usr/bin/env python3
"""Per-patch LiDAR structural + row-periodicity features from 1 m CHM tiles (uint8 metres, nodata 255).

usage: python lidar_structure_features.py LABELS_PARQUET CENTRELINES_GPKG OUT_PARQUET
Windowed reads per patch (tiles are ~1 GB each; never loaded whole). Patches without CHM coverage get NaN + lidar_has=0.
"""
import sys, os, glob, re, time
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio import features as rfeat
from scipy import signal, stats as sstats, ndimage
from skimage.feature import peak_local_max
from shapely.geometry import box as sbox, LineString, MultiLineString
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
# lidar canopy WITH the crown rim (rim_audit 30 Dec 2026)
L = "/g/data/xe2/cb8590/shelterbelt_outputs/lidar_merged"
# LIDAR_NO_RIM=1: canopy maps without the rim (31 Dec 2026); older captures first, so the newer value stays where two overlap
NO_RIM = [f"/g/data/xe2/cb8590/lidar_canopy_maps_no_rim/mosaics/z55_{d}_chm.vrt" for d in ("gda94", "gda2020")]

def densify(line, step=1.0):
    if isinstance(line, MultiLineString): line = max(line.geoms, key=lambda l: l.length)
    n = max(int(line.length / step), 4)
    return np.array([line.interpolate(d).coords[0] for d in np.linspace(0, line.length, n)])

def periodicity(series):
    s = series[np.isfinite(series)]
    if len(s) < 24: return dict(per_wl=np.nan, per_prom=np.nan, per_flat=np.nan, per_acf=np.nan)
    s = signal.detrend(s.astype(float))
    if s.std() < 1e-3: return dict(per_wl=np.nan, per_prom=0.0, per_flat=1.0, per_acf=0.0)
    f, p = signal.welch(s, fs=1.0, nperseg=min(64, len(s)))
    band = (f >= 1/12) & (f <= 1/2)   # wavelengths 2-12 m
    if band.sum() < 3: return dict(per_wl=np.nan, per_prom=np.nan, per_flat=np.nan, per_acf=np.nan)
    pb, fb = p[band], f[band]
    i = np.argmax(pb); prom = pb[i] / (np.median(pb) + 1e-9)
    flat = np.exp(np.mean(np.log(pb + 1e-12))) / (np.mean(pb) + 1e-12)
    ac = np.correlate(s, s, mode='full')[len(s)-1:]; ac = ac / (ac[0] + 1e-9)
    lag = ac[2:13]; acpk = float(np.max(lag)) if len(lag) else np.nan
    return dict(per_wl=float(1/fb[i]), per_prom=float(prom), per_flat=float(flat), per_acf=acpk)

def main():
    labels, clines, out = sys.argv[1:4]
    g = gpd.read_parquet(labels)
    cl = gpd.read_file(clines)
    cl['pid'] = cl['tile'].astype(str).radd(os.path.basename(clines).split('_centrelines')[0] + ':') + ':' + cl['label'].astype(int).astype(str)
    cl = cl.set_index('pid').geometry.to_crs(3577); cl = cl.reindex(g.pid.values)
    tiles = NO_RIM if os.environ.get('LIDAR_NO_RIM') else sorted(glob.glob(f"{L}/*_merged_chm_crowns_res1_uint8.tif"))
    foot = gpd.GeoDataFrame({'pid': g.pid.values}, geometry=g.geometry.values, crs=3577)
    rows = {pid: {} for pid in g.pid.values}
    covered = set()
    for tf in tiles:
        with rasterio.open(tf) as src:
            bb = gpd.GeoSeries([sbox(*src.bounds)], crs=src.crs).to_crs(3577).iloc[0]
            sub = foot[foot.intersects(bb)]
            if len(sub) == 0: continue
            subt = sub.to_crs(src.crs); clt = cl.reindex(sub.pid.values).to_crs(src.crs)
            log(os.path.basename(tf), 'patches', len(sub))
            for pid, geom, line in zip(subt.pid.values, subt.geometry.values, clt.values):
                b = geom.buffer(5).bounds
                win = rasterio.windows.from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
                win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
                if win.width < 3 or win.height < 3: continue
                a = src.read(1, window=win).astype('float32'); a[(a == 255) | (a == src.nodata)] = np.nan
                tr = src.window_transform(win)
                m = rfeat.rasterize([(geom, 1)], out_shape=a.shape, transform=tr, fill=0, dtype='uint8').astype(bool)
                v = a[m]; v = v[np.isfinite(v)]
                if len(v) < 10: continue
                covered.add(pid)
                r = dict(lidar_npx=len(v), lidar_h_mean=float(v.mean()), lidar_h_p50=float(np.percentile(v, 50)), lidar_h_p95=float(np.percentile(v, 95)),
                         lidar_h_max=float(v.max()), lidar_h_std=float(v.std()), lidar_h_cv=float(v.std() / (v.mean() + 1e-6)),
                         lidar_frac_gt2=float((v > 2).mean()), lidar_frac_gt5=float((v > 5).mean()), lidar_frac_gt15=float((v > 15).mean()),
                         lidar_h_skew=float(sstats.skew(v)) if v.std() > 0 else 0.0,
                         lidar_rugosity=float(np.nanstd(np.hypot(*np.gradient(np.where(m, a, np.nan))))) )
                # crown maxima
                sm = ndimage.gaussian_filter(np.nan_to_num(a, nan=0.0), 1.0)
                pk = peak_local_max(sm, min_distance=3, threshold_abs=3.0, labels=m.astype(int), exclude_border=False)
                area_m2 = m.sum()
                r['lidar_crown_density'] = float(len(pk) / area_m2 * 100) if area_m2 else np.nan   # crowns per 100 m2
                if len(pk) >= 3:
                    from scipy.spatial import cKDTree
                    d, _ = cKDTree(pk).query(pk, k=2); nn = d[:, 1]
                    r['lidar_nn_mean'] = float(nn.mean()); r['lidar_nn_cv'] = float(nn.std() / (nn.mean() + 1e-6)); r['lidar_crown_h_mean'] = float(sm[pk[:, 0], pk[:, 1]].mean())
                # periodicity along centreline
                if line is not None and not line.is_empty:
                    pts = densify(line, 1.0)
                    rr, cc = rasterio.transform.rowcol(tr, pts[:, 0], pts[:, 1])
                    rr, cc = np.asarray(rr), np.asarray(cc); ok = (rr >= 0) & (rr < a.shape[0]) & (cc >= 0) & (cc < a.shape[1])
                    r.update(periodicity(a[rr[ok], cc[ok]]) if ok.sum() >= 24 else {})
                rows[pid].update(r)
    df = pd.DataFrame.from_dict(rows, orient='index'); df.index.name = 'pid'; df['lidar_has'] = df.index.isin(covered).astype(int)
    df.reset_index().to_parquet(out); log('wrote', out, df.shape, 'covered', len(covered), 'of', len(g))

if __name__ == '__main__':
    main()
