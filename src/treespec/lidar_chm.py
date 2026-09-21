"""Per-tile LiDAR processing for the 2020 -> 2025 structural change study (prompt3 Stage A2).

Each 1 km tile is processed independently and identically in both epochs:

  1. GROUND MODEL from that epoch's own class-2 returns. The 2025 delivery includes a
     ready-made DTM_fullACT.tif, but using it for 2025 while deriving 2020's own ground
     would put a systematic offset straight into the height difference, which is the one
     quantity this study is trying to measure. Each epoch gets its own ground model built
     the same way.
  2. HEIGHT NORMALISATION by subtracting the ground model at each point's cell.
  3. DENSITY MATCHING. Measured densities are 19.4 pts/m2 (2020) and 42.3 pts/m2 (2025) —
     the denser survey has a better chance of hitting a crown's true apex, so without this
     step 2025 reports taller trees for the same tree and the bias is the same size as the
     signal. Thinning drops whole PULSES (points sharing a gps_time), not individual
     returns, so return_number / number_of_returns semantics survive.
  4. PER-CROWN STATISTICS straight from the points, plus a CHM raster. Computing the stats
     from points rather than from the raster avoids a resampling step between the
     measurement and the number.

Crown polygons are the FIXED ACTGOV 2020 singles layer in both epochs (see the
pre-registration): re-segmenting 2025 would let delineation differences look like growth.

Usage:  python -m treespec.lidar_chm --tiles 693000_6039000,... [--epochs 2020,2025]
"""
import argparse, os, time, glob, re
import numpy as np

from treespec import paths

LAZ_2020 = "/scratch/xe2/cb8590/elvis-shelterbelts/ACT2020"
LAZ_2025 = "/scratch/xe2/cb8590/ACTGOV_LiDAR_2025/LAZ"
WORK = os.environ.get("TREESPEC_LIDAR_WORK", "/scratch/xe2/jb5097/tree-species-full-nora")
LIDAR_CRS = "EPSG:7855"          # GDA2020 / MGA zone 55 — both epochs
GRID = 0.5                       # m, ground model and CHM resolution
TILE = 1000                      # m
GROUND_CLASS = 2
BUILDING_CLASS = 6
VEG_CLASSES = (3, 4, 5)
CANOPY_MIN_H = 2.0               # m, above this counts as canopy
STRATA = [(0, 2), (2, 5), (5, 10), (10, 15), (15, 20), (20, 100)]


def tile_path(epoch, key):
    """`key` is 'E_N' with full metre coordinates, e.g. '693000_6039000'."""
    e, n = key.split("_")
    if epoch == 2020:
        p = f"{LAZ_2020}/ACT2020-12ppm-C3-AHD_{e[:3]}{n[:4]}_55_0001_0001.laz"
        return p if os.path.exists(p) else None
    hits = glob.glob(f"{LAZ_2025}/**/ACT-16ppm_2025_SW_{e}_{n}_1k_class_AHD.laz", recursive=True)
    return hits[0] if hits else None


def read_tile(path):
    import laspy
    las = laspy.read(path)
    return (np.asarray(las.x), np.asarray(las.y), np.asarray(las.z),
            np.asarray(las.classification), np.asarray(las.gps_time),
            np.asarray(las.return_number), np.asarray(las.number_of_returns),
            np.asarray(las.intensity))


def ground_model(x, y, z, cls, x0, y0, grid=GRID, n=int(TILE / GRID)):
    """Minimum-Z ground surface on a `grid` m lattice, holes filled by nearest ground cell.

    Minimum rather than mean because a ground-classified point above the true surface is a
    misclassification, whereas one below it is rare; taking the minimum is the conservative
    choice for a surface that gets subtracted from everything above it.
    """
    from scipy import ndimage
    g = cls == GROUND_CLASS
    dtm = np.full((n, n), np.nan, np.float32)
    if g.sum():
        ix = np.clip(((x[g] - x0) / grid).astype(np.int32), 0, n - 1)
        iy = np.clip(((y[g] - y0) / grid).astype(np.int32), 0, n - 1)
        flat = iy.astype(np.int64) * n + ix
        order = np.argsort(flat, kind="stable")
        flat, zs = flat[order], z[g][order]
        first = np.concatenate(([True], flat[1:] != flat[:-1]))
        # zs is not sorted within a cell, so take a true per-cell minimum
        mins = np.minimum.reduceat(zs, np.flatnonzero(first))
        cells = flat[first]
        dtm.reshape(-1)[cells] = mins
    hole = np.isnan(dtm)
    if hole.any() and (~hole).any():
        idx = ndimage.distance_transform_edt(hole, return_distances=False, return_indices=True)
        dtm = dtm[tuple(idx)]
    return dtm


def normalise(x, y, z, dtm, x0, y0, grid=GRID, n=int(TILE / GRID)):
    ix = np.clip(((x - x0) / grid).astype(np.int32), 0, n - 1)
    iy = np.clip(((y - y0) / grid).astype(np.int32), 0, n - 1)
    return z - dtm[iy, ix]


def thin_to_density(gps, target_frac, seed=0):
    """Randomly drop whole pulses until `target_frac` of them remain.

    Pulses, not returns: points sharing a gps_time came from one laser shot, and splitting
    them would corrupt return_number / number_of_returns and therefore every porosity
    statistic derived from them.
    """
    if target_frac >= 1.0:
        return np.ones(gps.shape, bool)
    uniq, inv = np.unique(gps, return_inverse=True)
    rng = np.random.default_rng(seed)
    keep_pulse = rng.random(uniq.size) < target_frac
    return keep_pulse[inv]


def crown_labels(gdf, x0, y0, grid=GRID, n=int(TILE / GRID)):
    """Rasterise crown polygons to a label grid (0 = no crown)."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    if not len(gdf):
        return np.zeros((n, n), np.int32)
    tr = from_origin(x0, y0 + n * grid, grid, grid)
    return rasterize(((geom, int(lab)) for geom, lab in zip(gdf.geometry, gdf.lab)),
                     out_shape=(n, n), transform=tr, fill=0, dtype=np.int32)


def per_crown_stats(lab_of_point, h, rn, nr, inten, labs):
    """Structural statistics per crown, computed from points.

    Returns a dict of arrays aligned to `labs`. Canopy metrics use returns above
    CANOPY_MIN_H; cover and gap fraction are declared phenology-sensitive in the
    pre-registration because a leaf-off crown passes far more pulses to the ground.
    """
    out = {k: np.full(labs.size, np.nan, np.float32) for k in (
        "p10 p25 p50 p75 p90 p95 p99 hmean hsd hskew hkurt hmax "
        "cover gapfrac crown_depth volume rumple n_returns density "
        "mean_returns_per_pulse intensity_mean intensity_sd").split()}
    out["n_returns"] = np.zeros(labs.size, np.float32)
    idx = {int(l): i for i, l in enumerate(labs)}
    order = np.argsort(lab_of_point, kind="stable")
    ls = lab_of_point[order]
    bounds = np.flatnonzero(np.concatenate(([True], ls[1:] != ls[:-1])))
    bounds = np.append(bounds, ls.size)
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        lb = int(ls[b0])
        if lb == 0 or lb not in idx:
            continue
        sl = order[b0:b1]
        i = idx[lb]
        hh, rr, nn_, ii = h[sl], rn[sl], nr[sl], inten[sl]
        can = hh >= CANOPY_MIN_H
        out["n_returns"][i] = sl.size
        out["cover"][i] = can.mean()
        out["gapfrac"][i] = 1.0 - can.mean()
        out["mean_returns_per_pulse"][i] = nn_.mean()
        out["intensity_mean"][i], out["intensity_sd"][i] = ii.mean(), ii.std()
        if can.sum() >= 10:
            c = hh[can]
            q = np.percentile(c, [10, 25, 50, 75, 90, 95, 99])
            for k, v in zip("p10 p25 p50 p75 p90 p95 p99".split(), q):
                out[k][i] = v
            m, s = c.mean(), c.std()
            out["hmean"][i], out["hsd"][i], out["hmax"][i] = m, s, c.max()
            if s > 0:
                out["hskew"][i] = ((c - m) ** 3).mean() / s ** 3
                out["hkurt"][i] = ((c - m) ** 4).mean() / s ** 4
            out["crown_depth"][i] = q[6] - q[0]
    return out


def strata_profile(lab_of_point, h, labs):
    """Proportion of returns in each height stratum — the vertical density profile."""
    prof = {f"strat_{a}_{b}": np.full(labs.size, np.nan, np.float32) for a, b in STRATA}
    idx = {int(l): i for i, l in enumerate(labs)}
    order = np.argsort(lab_of_point, kind="stable")
    ls = lab_of_point[order]
    bounds = np.flatnonzero(np.concatenate(([True], ls[1:] != ls[:-1])))
    bounds = np.append(bounds, ls.size)
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        lb = int(ls[b0])
        if lb == 0 or lb not in idx:
            continue
        hh = h[order[b0:b1]]
        i = idx[lb]
        for a, b in STRATA:
            prof[f"strat_{a}_{b}"][i] = ((hh >= a) & (hh < b)).mean()
    return prof


def chm_and_rumple(lab_grid, lab_of_point, h, ix, iy, labs, n=int(TILE / GRID), grid=GRID):
    """0.5 m CHM (max height per cell) and per-crown rumple = canopy surface / planar area."""
    chm = np.zeros((n, n), np.float32)
    np.maximum.at(chm, (iy, ix), np.maximum(h, 0))
    rump = np.full(labs.size, np.nan, np.float32)
    idx = {int(l): i for i, l in enumerate(labs)}
    dzx = np.abs(np.diff(chm, axis=1))
    dzy = np.abs(np.diff(chm, axis=0))
    # surface area of each cell approximated from its forward height gradients
    surf = np.sqrt(1 + (np.pad(dzx, ((0, 0), (0, 1))) / grid) ** 2
                     + (np.pad(dzy, ((0, 1), (0, 0))) / grid) ** 2)
    for lb, i in idx.items():
        m = lab_grid == lb
        if m.sum() >= 4:
            rump[i] = float(surf[m].mean())
    return chm, rump


def process_tile(key, epoch, crowns_gdf, thin_frac=1.0, seed=0):
    """One tile, one epoch -> (per-crown stats dict, CHM array, diagnostics dict)."""
    p = tile_path(epoch, key)
    if p is None:
        return None, None, {"tile": key, "epoch": epoch, "status": "missing"}
    t0 = time.time()
    x, y, z, cls, gps, rn, nr, inten = read_tile(p)
    e, n0 = (int(v) for v in key.split("_"))
    x0, y0 = float(e), float(n0)
    n = int(TILE / GRID)

    dtm = ground_model(x, y, z, cls, x0, y0)
    h = normalise(x, y, z, dtm, x0, y0)

    area = TILE * TILE
    dens_before = x.size / area
    keep = thin_to_density(gps, thin_frac, seed=seed)
    x, y, h, cls, rn, nr, inten = (a[keep] for a in (x, y, h, cls, rn, nr, inten))
    dens_after = x.size / area

    sub = crowns_gdf.cx[x0:x0 + TILE, y0:y0 + TILE] if len(crowns_gdf) else crowns_gdf
    lab_grid = crown_labels(sub, x0, y0)
    ix = np.clip(((x - x0) / GRID).astype(np.int32), 0, n - 1)
    iy = np.clip(((y0 + n * GRID - y) / GRID).astype(np.int32), 0, n - 1)
    lab_of_point = lab_grid[iy, ix]
    labs = np.asarray(sorted(set(sub.lab.astype(int)))) if len(sub) else np.array([], int)

    stats = per_crown_stats(lab_of_point, h, rn, nr, inten, labs) if labs.size else {}
    if labs.size:
        stats.update(strata_profile(lab_of_point, h, labs))
        chm, rump = chm_and_rumple(lab_grid, lab_of_point, h, ix, iy, labs)
        stats["rumple"] = rump
        stats["density"] = stats["n_returns"] / np.maximum(
            np.array([(lab_grid == l).sum() for l in labs], float) * GRID * GRID, 1)
    else:
        chm, _ = chm_and_rumple(lab_grid, lab_of_point, h, ix, iy, labs)

    diag = {"tile": key, "epoch": epoch, "status": "ok", "n_points": int(x.size),
            "dens_before": round(dens_before, 2), "dens_after": round(dens_after, 2),
            "thin_frac": round(thin_frac, 4), "n_crowns": int(labs.size),
            "seconds": round(time.time() - t0, 1)}
    return (stats, labs), chm, diag


def load_crowns():
    """ACTGOV 2020 single-species crowns reprojected to the LiDAR CRS."""
    import geopandas as gpd
    g = gpd.read_file(os.path.join(paths.CROWNS_DIR, "singles_2020_32755.gpkg"))
    if "lab" not in g.columns:
        import pandas as pd
        a = pd.read_csv(os.path.join(paths.CROWNS_DIR, "singles_2020_attrs.csv"),
                        usecols=["crownID", "lab"])
        g = g.merge(a, on="crownID", how="left")
    return g.to_crs(LIDAR_CRS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", required=True, help="comma-separated E_N keys, or a file path")
    ap.add_argument("--epochs", default="2020,2025")
    ap.add_argument("--out", default=f"{WORK}/crown_stats")
    ap.add_argument("--chm-out", default="")
    a = ap.parse_args()
    keys = (open(a.tiles).read().split() if os.path.exists(a.tiles) else a.tiles.split(","))
    epochs = [int(e) for e in a.epochs.split(",")]
    os.makedirs(a.out, exist_ok=True)
    crowns = load_crowns()
    import pandas as pd
    for key in keys:
        rows, diags = [], []
        # density match: thin the denser epoch to the sparser one, measured per tile
        dens = {}
        for ep in epochs:
            p = tile_path(ep, key)
            if p:
                import laspy
                with laspy.open(p) as f:
                    dens[ep] = f.header.point_count / (TILE * TILE)
        tgt = min(dens.values()) if dens else None
        for ep in epochs:
            frac = (tgt / dens[ep]) if (tgt and ep in dens and dens[ep] > 0) else 1.0
            res, chm, diag = process_tile(key, ep, crowns, thin_frac=min(frac, 1.0))
            diags.append(diag)
            print(f"  {key} {ep}: {diag}", flush=True)
            if res is None:
                continue
            stats, labs = res
            df = pd.DataFrame({k: v for k, v in stats.items()})
            df.insert(0, "lab", labs); df.insert(1, "epoch", ep); df.insert(2, "tile", key)
            rows.append(df)
            if a.chm_out:
                os.makedirs(a.chm_out, exist_ok=True)
                np.save(f"{a.chm_out}/chm_{key}_{ep}.npy", chm.astype(np.float32))
        if rows:
            pd.concat(rows).to_parquet(f"{a.out}/stats_{key}.parquet", index=False)
        pd.DataFrame(diags).to_csv(f"{a.out}/diag_{key}.csv", index=False)


if __name__ == "__main__":
    main()
