"""Per-tile canopy height rasters at 0.5 m and 1 m from a classified 1 km laz tile.

For each tile:
  1. ground model: mean z of class-2 points per 0.5 m cell, empty cells filled from the nearest ground cell;
  2. height above ground (HAG) of every point = z - ground of its 0.5 m cell;
  3. for each resolution (0.5 m, 1 m) write a 2-band uint16 GeoTIFF (centimetres):
       band 1 "veg":   max HAG of vegetation points (classes 3, 4, 5); 0 = no vegetation point in the cell
       band 2 "other": max HAG of classes 1, 3, 4, 5 (unclassified included);       0 = none
     65535 in both bands = no lidar return of any class in the cell.
Canopy is later taken as band 1 >= 300 cm (vegetation above 3 m, as in the ACT report).

Usage: python process_tiles.py <list of laz paths, one per line> <year> <outdir> [--limit N]
Writes <outdir>/<year>/r050/<x0>_<y0>.tif and <outdir>/<year>/r100/<x0>_<y0>.tif; skips tiles already done.
"""
import argparse, os, re, resource, time
import laspy
import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy import ndimage

ap = argparse.ArgumentParser()
ap.add_argument("tilelist"); ap.add_argument("year", type=int); ap.add_argument("outdir")
ap.add_argument("--limit", type=int, default=None)
a = ap.parse_args()
RES = {"r050": 0.5, "r100": 1.0}
NODATA = 65535


def origin(p):
    b = os.path.basename(p)
    m = re.search(r"_(\d{3})(\d{4})_55_", b) if a.year == 2020 else re.search(r"_(\d{6})_(\d{7})_1k", b)
    return (int(m[1]) * 1000, int(m[2]) * 1000) if a.year == 2020 else (int(m[1]), int(m[2]))


def read(p, x0, y0):
    xs, ys, zs, cs = [], [], [], []
    with laspy.open(p) as fh:
        for ch in fh.chunk_iterator(5_000_000):
            x = (np.asarray(ch.x) - x0).astype(np.float32); y = (np.asarray(ch.y) - y0).astype(np.float32)
            k = (x >= 0) & (x < 1000) & (y >= 0) & (y < 1000)
            xs.append(x[k]); ys.append(y[k]); zs.append(np.asarray(ch.z)[k].astype(np.float32))
            cs.append(np.asarray(ch.classification)[k].astype(np.uint8))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(zs), np.concatenate(cs)


def cellidx(x, y, r):
    n = int(round(1000 / r))
    col = np.minimum((x / r).astype(np.int32), n - 1); row = np.minimum(((1000 - y) / r).astype(np.int32), n - 1)
    return row * n + col, n


def write(path, arr, x0, y0, r):
    tmp = path + ".part"
    prof = dict(driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=2, dtype="uint16", crs="EPSG:7855",
                transform=from_origin(x0, y0 + 1000, r, r), nodata=NODATA, compress="deflate", predictor=2,
                tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(tmp, "w", **prof) as dst:
        dst.write(arr); dst.set_band_description(1, "veg_maxhag_cm"); dst.set_band_description(2, "nonground_maxhag_cm")
    os.replace(tmp, path)


paths = [l.strip() for l in open(a.tilelist) if l.strip()][: a.limit]
for d in RES: os.makedirs(f"{a.outdir}/{a.year}/{d}", exist_ok=True)
for p in paths:
    x0, y0 = origin(p)
    outs = {d: f"{a.outdir}/{a.year}/{d}/{x0}_{y0}.tif" for d in RES}
    if all(os.path.exists(o) for o in outs.values()):
        print("Exists:", x0, y0, flush=True); continue
    t = time.time()
    try:
        x, y, z, c = read(p, x0, y0)
        g = c == 2
        gi, n = cellidx(x[g], y[g], 0.5)
        s = np.bincount(gi, weights=z[g], minlength=n * n); k = np.bincount(gi, minlength=n * n)
        dtm = np.full(n * n, np.nan, np.float32); m = k > 0; dtm[m] = s[m] / k[m]; dtm = dtm.reshape(n, n)
        if not m.any():
            raise ValueError("no ground points")
        ind = ndimage.distance_transform_edt(~m.reshape(n, n), return_distances=False, return_indices=True)
        dtm = dtm[tuple(ind)].ravel()
        ii, _ = cellidx(x, y, 0.5)
        hag = np.clip(np.round((z - dtm[ii]) * 100), 0, 65000).astype(np.uint16)
        del dtm, ii
        veg = np.isin(c, (3, 4, 5)); oth = veg | (c == 1)
        for d, r in RES.items():
            idx, nn = cellidx(x, y, r)
            anyret = np.bincount(idx, minlength=nn * nn) > 0
            out = np.zeros((2, nn * nn), np.uint16)
            np.maximum.at(out[0], idx[veg], hag[veg]); np.maximum.at(out[1], idx[oth], hag[oth])
            out[:, ~anyret] = NODATA
            write(outs[d], out.reshape(2, nn, nn), x0, y0, r)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        print(f"Saved: {x0}_{y0} {len(z) / 1e6:.1f} Mpts ground {m.mean():.3f} {time.time() - t:.0f}s maxrss {rss:.2f} GB",
              flush=True)
    except Exception as e:
        print(f"TILE FAILED {p}: {e!r}", flush=True)
