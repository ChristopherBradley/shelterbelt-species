"""prompt5 Stage 3b (PROTOCOL Amendment 2) — re-segment crowns from the dense 2020 and 2025 CHMs.

The ACT 2020 crown layer tiles woodland into cells that include bare ground (95% of large woodland
crowns fail the segmentation check). For STAND-ALONE trees a simpler and more faithful crown is the
connected canopy patch itself:

  canopy mask per epoch = density-matched 0.5 m CHM > 2 m, 3x3 closing, holes filled
  crown = connected component (8-connectivity) of the 2020 mask
  footprint = the 2020 component + every 2025 component overlapping it (so crown lost AND crown
              gained both fall inside); a 2025 component touching >1 kept 2020 component = merged
  stand-alone = no other canopy (> 2 m in either epoch) within 3 m of the footprint
  large = 2020 max height >= 12 m and 2020 component area >= 100 m2
  multi_tree_suspect = > 3 apices (local maxima >= 0.7 H, window 4.5 m) in the 2020 component

Labels transfer from the 2020 polygon with the greatest overlap. Components >= 50 m2 and >= 8 m
tall in 2020 are all written (the database covers them all); flags mark the candidates.

Output per tile: $P5_WORK/segs/segs_<tile>.gpkg (crownID = new integer id, EPSG:7855).
Usage: python -m treespec.p5_segment --tiles A+B+C
"""
import argparse, os, time
import numpy as np, pandas as pd

WORK = os.environ.get("P5_WORK", "/scratch/xe2/jb5097/tree-species-full-nora/euc_sample")
CROWNS = "/g/data/xe2/John/Data/ACTtrees/ACTGOV_Mature_Trees_2020_sppID.gpkg"
G = 0.5; N = 2000
CLEAR_M = 3.0
T0 = time.time()


def log(m):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


def mask(chm):
    from scipy import ndimage
    m = chm > 2.0
    m = ndimage.binary_closing(m, structure=np.ones((3, 3)))
    return ndimage.binary_fill_holes(m)


def segment_tile(tile, tile_idx, clear_m=CLEAR_M, write=True):
    """From saved CHMs (prefer the vegetation-class CHM when present)."""
    def load(ep):
        f = f"{WORK}/tiles/chmveg_{tile}_{ep}.npy"
        return np.load(f if os.path.exists(f) else f"{WORK}/tiles/chm_{tile}_{ep}.npy").astype(np.float32)
    return segment_arrays(load(2020), load(2025), tile, tile_idx, clear_m, write)


def segment_arrays(chm20, chm25, tile, tile_idx, clear_m=CLEAR_M, write=True):
    from scipy import ndimage
    import geopandas as gpd
    from rasterio.features import shapes
    from rasterio.transform import from_origin
    from shapely.geometry import shape
    e, n = (int(v) for v in tile.split("_"))
    m20, m25 = mask(chm20), mask(chm25)
    s8 = np.ones((3, 3))
    lab20, n20 = ndimage.label(m20, structure=s8)
    lab25, n25 = ndimage.label(m25, structure=s8)
    idx20 = np.arange(1, n20 + 1)
    area20 = ndimage.sum(np.ones_like(chm20), lab20, idx20) * G * G
    hmax20 = ndimage.maximum(chm20, lab20, idx20)
    keep = (area20 >= 50) & (hmax20 >= 8)
    kept = np.zeros(n20 + 1, bool); kept[idx20[keep]] = True
    # 2025 components -> the kept 2020 components they overlap
    ov = (lab20 > 0) & (lab25 > 0) & kept[lab20]
    pair = np.unique(lab25[ov].astype(np.int64) * (n20 + 1) + lab20[ov])
    c25, c20 = pair // (n20 + 1), pair % (n20 + 1)
    cnt = np.bincount(c25, minlength=n25 + 1)
    map25 = np.zeros(n25 + 1, np.int64)
    single = cnt[c25] == 1
    map25[c25[single]] = c20[single]
    merged20 = np.zeros(n20 + 1, bool); merged20[c20[~single]] = True
    foot = np.where(kept[lab20], lab20, 0)
    add = map25[lab25]
    foot = np.where((foot == 0) & (add > 0), add, foot)
    # stand-alone: no other canopy within CLEAR_M of the footprint (either epoch)
    allcan = m20 | m25
    r = max(int(round(clear_m / G)), 1)
    disk = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r
    objs = ndimage.find_objects(foot)
    alone = np.zeros(n20 + 1, bool); napex = np.zeros(n20 + 1, int); elong = np.full(n20 + 1, np.nan)
    area25 = np.zeros(n20 + 1); hmax25 = np.zeros(n20 + 1)
    mx = ndimage.maximum_filter(chm20, size=9)
    for c in idx20[keep]:
        sl = objs[c - 1] if c - 1 < len(objs) else None
        if sl is None:
            continue
        y0, y1 = max(sl[0].start - r - 1, 0), min(sl[0].stop + r + 1, N)
        x0, x1 = max(sl[1].start - r - 1, 0), min(sl[1].stop + r + 1, N)
        f = foot[y0:y1, x0:x1] == c
        dil = ndimage.binary_dilation(f, structure=disk)
        other = allcan[y0:y1, x0:x1] & ~f
        alone[c] = not (dil & other).any()
        h = chm20[y0:y1, x0:x1]; c20m = lab20[y0:y1, x0:x1] == c
        H = hmax20[c - 1]
        pk = (h == mx[y0:y1, x0:x1]) & c20m & (h >= 0.7 * H)
        napex[c] = int(ndimage.label(pk, structure=np.ones((3, 3)))[1])      # connected peak regions
        yy, xx = np.nonzero(f)
        if yy.size > 5:
            ev = np.linalg.eigvalsh(np.cov(np.vstack([xx, yy])))
            elong[c] = float(np.sqrt(ev[-1] / max(ev[0], 1e-9)))
        m5 = f & m25[y0:y1, x0:x1]
        area25[c] = m5.sum() * G * G
        hmax25[c] = float(chm25[y0:y1, x0:x1][f].max()) if f.any() else 0.0
    tr = from_origin(e, n + 1000, G, G)
    geoms = {}
    for geom, val in shapes(foot.astype(np.int32), mask=foot > 0, transform=tr, connectivity=8):
        geoms.setdefault(int(val), []).append(shape(geom))
    from shapely.ops import unary_union
    rows = []
    for c, gl in geoms.items():
        g = unary_union(gl)
        rows.append(dict(crownID=int((tile_idx + 1) * 1_000_000 + c), comp20=c, tile=tile, geometry=g,
                         area20_m2=float(area20[c - 1]), hmax20=float(hmax20[c - 1]), area25_m2=float(area25[c]),
                         hmax25=float(hmax25[c]), n_apex20=int(napex[c]), elongation=elong[c],
                         merged=bool(merged20[c]), alone=bool(alone[c])))
    s = gpd.GeoDataFrame(rows, crs=7855)
    s["large"] = (s.hmax20 >= 12) & (s.area20_m2 >= 100)
    s["multi_tree_suspect"] = s.n_apex20 > 3
    # label transfer from the 2020 layer by greatest overlap
    poly = gpd.read_file(CROWNS, bbox=(e - 30, n - 30, e + 1030, n + 1030))[["crownID", "sp_list", "n_sp", "geometry"]]
    poly = poly.rename(columns={"crownID": "crownID_2020"})
    ix = gpd.overlay(s[["crownID", "geometry"]], poly, how="intersection", keep_geom_type=True)
    ix["ov"] = ix.area
    best = ix.sort_values("ov", ascending=False).drop_duplicates("crownID")[["crownID", "crownID_2020", "sp_list", "n_sp", "ov"]]
    s = s.merge(best, on="crownID", how="left")
    s["label_overlap_frac"] = s.ov / s.geometry.area
    s = s.drop(columns=["ov"])
    s["clear_m"] = clear_m
    if write:
        os.makedirs(f"{WORK}/segs", exist_ok=True)
        tmp = f"{WORK}/segs/segs_{tile}.tmp.gpkg"
        s.to_file(tmp, driver="GPKG"); os.replace(tmp, f"{WORK}/segs/segs_{tile}.gpkg")
    log(f"{tile}: {n20} 2020 components, {int(keep.sum())} kept (>=50 m2, >=8 m); large {int(s.large.sum())}, "
        f"large+alone {int((s.large & s.alone).sum())}, +not merged/multi {int((s.large & s.alone & ~s.merged & ~s.multi_tree_suspect).sum())} (clear {clear_m} m)")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", required=True)
    ap.add_argument("--tiles-file", default=f"{WORK}/all_tiles_index.csv")
    ap.add_argument("--clear", type=float, default=CLEAR_M)
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    order = pd.read_csv(a.tiles_file).tile.tolist()
    for t in a.tiles.replace("+", ",").split(","):
        segment_tile(t, order.index(t), a.clear, not a.no_write)


if __name__ == "__main__":
    main()
