"""Per-crown 2025 canopy height from the ACT 2025 16 ppm LiDAR, for pilot stage 5.

The 2020 inventory already carries `max_height` per crown (from the 2020 12 ppm LiDAR), so the
missing half of a 2020 -> 2025 structural-change measurement is a 2025 height on the SAME crown
polygons. This module supplies it directly from the point cloud rather than via a gridded CHM:
for every crown polygon that falls inside a delivered 1 km LAZ tile it reports the height
distribution of the points inside the polygon, normalised to ground with DTM_fullACT.tif.

Only 87 tiles were delivered (2 AOIs), so this covers roughly 3k of the 118k labelled crowns; the
tiles that contain no labelled crown are skipped. Coverage is reported, not assumed.

Per crown: n_pts, and height percentiles p50/p75/p90/p95/p99/max over first-return-ish points, plus
the count of points above 2 m (a crude cover proxy). Heights come out in metres above ground.

Environment: needs laspy, which lives in the shelterbelts conda env, not geospatenv.

Usage: python -m treespec.chm2025 --out /scratch/.../chm2025
"""
import argparse, glob, json, os, re, sys, time
import numpy as np, pandas as pd

LAZ_ROOT = "/scratch/xe2/cb8590/ACTGOV_LiDAR_2025/LAZ"
DTM = "/scratch/xe2/cb8590/ACTGOV_LiDAR_2025/DTM/DTM_fullACT.tif"
LIDAR_CRS = "EPSG:7855"           # GDA2020 / MGA zone 55, as the tile names and DTM are gridded
PCTS = (50, 75, 90, 95, 99)


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def tile_index():
    """[(easting, northing, path)] for every delivered 1 km tile."""
    out = []
    for p in glob.glob(os.path.join(LAZ_ROOT, "*", "*.laz")):
        m = re.search(r"_SW_(\d+)_(\d+)_1k", os.path.basename(p))
        if m:
            out.append((int(m.group(1)), int(m.group(2)), p))
    return sorted(out)


def crowns_in_lidar_crs():
    from treespec import paths
    import geopandas as gpd
    g = gpd.read_file(paths.SINGLES_2020)
    g = g[g["sp_list"].notna() & (g["n_sp"] == 1)].copy()
    g = g.sort_values("crownID").reset_index(drop=True)
    g["lab"] = np.arange(1, len(g) + 1, dtype=np.int32)      # same rule as prep_crowns.main
    if str(g.crs).upper() not in ("EPSG:7855",):
        g = g.to_crs(LIDAR_CRS)
    return g


def tile_heights(path, crowns_sub, dtm_src, res=0.5):
    """Height percentiles per crown for one tile. Rasterising the crowns at `res` and binning points
    into cells is ~30x faster than a point-in-polygon join at 16 ppm, and at 0.5 m the cell error is
    far below the polygon error we are already living with."""
    import laspy
    from rasterio import features as rfeatures
    from rasterio.transform import from_origin
    e, n = crowns_sub.attrs["tile"]
    tr = from_origin(e, n + 1000, res, res)
    shape = (int(1000 / res), int(1000 / res))
    lab_r = rfeatures.rasterize(((geom, int(l)) for geom, l in zip(crowns_sub.geometry, crowns_sub["lab"])),
                                out_shape=shape, transform=tr, fill=0, dtype="int32", all_touched=False)
    if not lab_r.any():
        return None
    with laspy.open(path) as fh:
        las = fh.read()
    x = np.asarray(las.x, np.float64); y = np.asarray(las.y, np.float64); z = np.asarray(las.z, np.float64)
    cls = np.asarray(las.classification, np.uint8)
    keep = ~np.isin(cls, (7, 9, 18))              # drop noise and water
    x, y, z = x[keep], y[keep], z[keep]
    col = ((x - e) / res).astype(np.int64); row = ((n + 1000 - y) / res).astype(np.int64)
    ok = (col >= 0) & (col < shape[1]) & (row >= 0) & (row < shape[0])
    x, y, z, col, row = x[ok], y[ok], z[ok], col[ok], row[ok]
    lab = lab_r[row, col]
    sel = lab > 0
    if not sel.any():
        return None
    x, y, z, lab = x[sel], y[sel], z[sel], lab[sel]
    ground = np.fromiter((v[0] for v in dtm_src.sample(np.c_[x, y])), dtype=np.float32, count=len(x))
    h = z - ground
    h[~np.isfinite(h)] = np.nan
    good = np.isfinite(h) & (h > -2) & (h < 90)
    h, lab = h[good], lab[good]
    rows = []
    order = np.argsort(lab, kind="stable")
    h, lab = h[order], lab[order]
    bounds = np.flatnonzero(np.diff(lab)) + 1
    for a, b in zip(np.r_[0, bounds], np.r_[bounds, len(lab)]):
        hh = h[a:b]
        if len(hh) < 10:
            continue
        q = np.percentile(hh, PCTS)
        rows.append(dict(lab=int(lab[a]), n_pts=int(len(hh)),
                         **{f"h2025_p{p}": float(v) for p, v in zip(PCTS, q)},
                         h2025_max=float(hh.max()), frac_above2m=float((hh > 2).mean())))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/scratch/xe2/cb8590/tree-species-full-nora/chm2025")
    p.add_argument("--res", type=float, default=0.5)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import rasterio
    tiles = tile_index()
    log(f"{len(tiles)} delivered LAZ tiles")
    crowns = crowns_in_lidar_crs()
    cx = crowns.geometry.centroid.x.values; cy = crowns.geometry.centroid.y.values
    tkey = list(zip((cx // 1000 * 1000).astype(int), (cy // 1000 * 1000).astype(int)))
    crowns["tile_e"] = [t[0] for t in tkey]; crowns["tile_n"] = [t[1] for t in tkey]
    have = {(e, n) for e, n, _ in tiles}
    crowns = crowns[[(e, n) in have for e, n in zip(crowns.tile_e, crowns.tile_n)]]
    log(f"{len(crowns)} labelled crowns inside the delivered footprint, "
        f"{crowns.groupby(['tile_e','tile_n']).ngroups} tiles with crowns")
    dtm_src = rasterio.open(DTM)
    done, frames = 0, []
    for e, n, path in tiles:
        sub = crowns[(crowns.tile_e == e) & (crowns.tile_n == n)]
        if len(sub) == 0:
            continue
        outp = os.path.join(a.out, f"tile_{e}_{n}.csv")
        if os.path.exists(outp):
            frames.append(pd.read_csv(outp)); done += 1; continue
        t0 = time.time()
        sub = sub.copy(); sub.attrs["tile"] = (e, n)
        try:
            df = tile_heights(path, sub, dtm_src, a.res)
        except Exception as ex:
            log(f"  tile {e}_{n} FAILED: {type(ex).__name__}: {ex}"); continue
        if df is None or len(df) == 0:
            log(f"  tile {e}_{n}: no crown points"); continue
        df.to_csv(outp + ".tmp", index=False); os.replace(outp + ".tmp", outp)
        frames.append(df); done += 1
        log(f"  tile {e}_{n}: {len(df)} crowns, {time.time()-t0:.0f}s")
        if a.limit and done >= a.limit:
            break
    if not frames:
        log("no output"); return
    all_ = pd.concat(frames, ignore_index=True).drop_duplicates("lab")
    out = os.path.join(a.out, "crown_h2025.csv")
    all_.to_csv(out, index=False)
    log(f"Saved {out}: {len(all_)} crowns with 2025 height")
    json.dump({"n_crowns": int(len(all_)), "n_tiles": done, "res_m": a.res},
              open(os.path.join(a.out, "summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
