"""prompt5 — census of large stand-alone trees per 1 km tile from the existing 1 m CHM products.

The tier-1 tiles (chosen for grassy vegetation) hold only 164 large stand-alone trees (~8 per tile),
far short of the targets. Before spending point-cloud passes, count where such trees are, using the
per-tile 1 m CHMs already produced for both epochs:
  2020: /scratch/xe2/cb8590/ACT2020_products/ACT2020-12ppm-C3-AHD_<EEE><NNNN>_55_0001_0001_chm_crowns_res1_uint8.tif
  2025: /scratch/xe2/cb8590/ACT2025_products/ACT-16ppm_2025_SW_<E>_<N>_1k_class_AHD_chm_crowns_res1_uint8.tif
Same rules as p5_segment, at 1 m: canopy = CHM > 2 m (closing, holes filled); crown = connected
component; large = 2020 max >= 12 m and area >= 100 m2; stand-alone = no other canopy within 3 m in
either epoch; single = <= 3 apices >= 0.7 H (5 m window). 255 is treated as no data.
This is a SCREEN for choosing tiles; every candidate is re-measured by p5_canopy from the point
clouds at 0.5 m. NO PLANETSCOPE is read here.

Usage: python -m treespec.p5_census --tiles-file FILE --out CSV [--procs 8]
"""
import argparse, os
import numpy as np, pandas as pd

P20 = "/scratch/xe2/cb8590/ACT2020_products/ACT2020-12ppm-C3-AHD_{e3}{n4}_55_0001_0001_chm_crowns_res1_uint8.tif"
P25 = "/scratch/xe2/cb8590/ACT2025_products/ACT-16ppm_2025_SW_{e}_{n}_1k_class_AHD_chm_crowns_res1_uint8.tif"


def read(p):
    import rasterio
    if not os.path.exists(p):
        return None
    with rasterio.open(p) as r:
        a = r.read(1).astype(np.float32)
    a[a == 255] = 0
    return a


def census_tile(tile, clear_m=3.0):
    from scipy import ndimage
    e, n = (int(v) for v in tile.split("_"))
    c20 = read(P20.format(e3=f"{e // 1000:03d}", n4=f"{n // 1000:04d}"))
    c25 = read(P25.format(e=e, n=n))
    if c20 is None or c25 is None or c20.shape != c25.shape:
        return dict(tile=tile, ok=False)
    def mask(c):
        m = ndimage.binary_closing(c > 2, structure=np.ones((3, 3)))
        return ndimage.binary_fill_holes(m)
    m20, m25 = mask(c20), mask(c25)
    lab, k = ndimage.label(m20, structure=np.ones((3, 3)))
    if k == 0:
        return dict(tile=tile, ok=True, n_large=0, n_alone=0, n_single=0)
    idx = np.arange(1, k + 1)
    area = ndimage.sum(np.ones_like(c20), lab, idx); hmax = ndimage.maximum(c20, lab, idx)
    big = idx[(area >= 100) & (hmax >= 12)]
    allcan = m20 | m25
    r = int(clear_m)
    disk = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r
    mx = ndimage.maximum_filter(c20, size=5)
    objs = ndimage.find_objects(lab)
    n_alone = n_single = 0; hs = []
    for c in big:
        sl = objs[c - 1]
        y0, y1 = max(sl[0].start - r - 1, 0), min(sl[0].stop + r + 1, c20.shape[0])
        x0, x1 = max(sl[1].start - r - 1, 0), min(sl[1].stop + r + 1, c20.shape[1])
        f = lab[y0:y1, x0:x1] == c
        f = f | (m25[y0:y1, x0:x1] & ndimage.binary_dilation(f, iterations=2))   # 2025 growth into the margin
        if (ndimage.binary_dilation(f, structure=disk) & allcan[y0:y1, x0:x1] & ~f).any():
            continue
        n_alone += 1
        h = c20[y0:y1, x0:x1]; H = hmax[c - 1]
        pk = (h == mx[y0:y1, x0:x1]) & (lab[y0:y1, x0:x1] == c) & (h >= 0.7 * H)
        # integer (1 m, uint8) heights make flat tops: count connected peak regions, not pixels
        if ndimage.label(pk, structure=np.ones((3, 3)))[1] <= 3:
            n_single += 1; hs.append(H)
    return dict(tile=tile, ok=True, n_large=int(big.size), n_alone=n_alone, n_single=n_single,
                median_h_single=float(np.median(hs)) if hs else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles-file", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=int(os.environ.get("NCPUS", 4)))
    a = ap.parse_args()
    tiles = pd.read_csv(a.tiles_file).tile.tolist()
    from multiprocessing import Pool
    with Pool(a.procs) as p:
        rows = p.map(census_tile, tiles, chunksize=4)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    ok = df[df.ok]
    print(f"{len(ok)}/{len(df)} tiles read; large {int(ok.n_large.sum()):,}; stand-alone {int(ok.n_alone.sum()):,}; "
          f"stand-alone single {int(ok.n_single.sum()):,}")


if __name__ == "__main__":
    main()
