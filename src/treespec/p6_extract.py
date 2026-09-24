"""prompt6 — PlanetScope crown + background-ring ("donut") series for an arbitrary crown set.

WHAT IT PRODUCES. For one PlanetScope order (optionally one shard of its scenes), one Parquet file of
long rows: one row per (crown, scene) with clear-pixel mean reflectance in 8 bands for
    crown     all crown pixels (pixel centre inside the crown polygon, as extract_ps)
    interior  crown pixels whose 4 neighbours are also crown
    cent      the pixel holding the crown centroid
    ring      the documented donut: pixels 1 < d <= 3 px (Chebyshev; 3-9 m) from the crown whose
              nearest canopy object is this crown, excluding pixels within 2 px of this crown AND of
              other canopy, and excluding other-canopy pixels themselves
    rveg      ring pixels with NDVI >= 0.3 in that scene (vegetated background)
plus pixel counts, the ring's other-canopy fraction and the co-registration shift applied.

WHY A NEW EXTRACTOR. extract_ps works on the ACT 2020 polygon layer, never applied its all-crown
exclusion (cache bug, CSIRO gate-tree report §7.1), and cannot take the re-segmented prompt5 crowns.
Here "other canopy" comes from the 0.5 m 2020 and 2025 CHMs (CHM > 2 m in either epoch, outside the
target crown dilated by 1 m), so the exclusion sees every tree, labelled or not. A 3 m pixel counts
as other canopy when >= 25% of it is canopy. This is the documented ring rule (r_in 1, r_out 3,
excl 2 px) with the exclusion actually applied.

CO-REGISTRATION. The per-scene integer shift accepted by extract_ps v2 is reused (read from its
per-scene npz); it was fitted on thousands of crowns and is a property of the scene, not the crown
set. Scenes with no v2 file get shift (0, 0) and are flagged (shift_src = 0).

SCALING. Work is per crown window, so cost is linear in crowns x scenes; for the whole ~80K crown
database a full-scene raster pass (as extract_ps) becomes cheaper and the same ring rule applies.

Usage: python -m treespec.p6_extract SITE PREFIX [--crowns sample.gpkg] [--shard i/n] [--out DIR]
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio import features
from rasterio.transform import from_origin
from rasterio.windows import Window
from scipy import ndimage
from pyproj import Transformer
from treespec import paths

NB = 8
BANDS = ["coastal_blue", "blue", "green_i", "green", "yellow", "red", "red_edge", "nir"]
R_IN, R_OUT, EXCL = 1, 3, 2          # ring rule in 3 m pixels (documented donut)
PAD = R_OUT + 3                      # window margin around the crown, px
OTHER_FRAC = 0.25                    # share of a 3 m pixel that must be canopy to count as another crown
CANOPY_H = 2.0                       # m, CHM canopy threshold (as p5_canopy.CANOPY)
G = 0.5                              # CHM grid, m
P5_WORK = os.environ.get("P5_WORK", "/scratch/xe2/jb5097/tree-species-full-nora/euc_sample")
CHM_DIRS = [f"{P5_WORK}/tiles_seg", f"{P5_WORK}/tiles"]
V2_DIRS = ["/scratch/xe2/jb5097/tree-species-full-nora/ps_extract_v2",
           "/scratch/xe2/cb8590/tree-species-full-nora/ps_extract_v2"]
OUT = "/scratch/xe2/jb5097/tree-species-full-nora/p6/extract"


# ------------------------------------------------------------------ other-canopy grid (EPSG:7855)
_chm = {}


def chm_tile(e, n, ep):
    k = (e, n, ep)
    if k not in _chm:
        a = None
        for d in CHM_DIRS:
            f = f"{d}/chm_{e}_{n}_{ep}.npy"
            if os.path.exists(f):
                a = np.load(f).astype(np.float32); break
        _chm[k] = a
        if len(_chm) > 40:                       # small LRU-ish cap
            _chm.pop(next(iter(_chm)))
    return _chm[k]


def canopy_patch(geom, buf=30.0):
    """0.5 m boolean grid of OTHER canopy around a crown (EPSG:7855), its transform, and the share of
    the patch that had CHM coverage in both epochs."""
    x0, y0, x1, y1 = geom.bounds
    x0 = np.floor((x0 - buf) / G) * G; y1 = np.ceil((y1 + buf) / G) * G
    x1 = np.ceil((x1 + buf) / G) * G; y0 = np.floor((y0 - buf) / G) * G
    W, H = int(round((x1 - x0) / G)), int(round((y1 - y0) / G))
    canopy = np.zeros((H, W), bool); cov = np.zeros((H, W), np.int8)
    for e in range(int(x0 // 1000) * 1000, int(x1 // 1000) * 1000 + 1, 1000):
        for n in range(int(y0 // 1000) * 1000, int(y1 // 1000) * 1000 + 1, 1000):
            # overlap of the patch with this 1 km tile, in patch and tile cell indices
            ox0, ox1 = max(x0, e), min(x1, e + 1000); oy0, oy1 = max(y0, n), min(y1, n + 1000)
            if ox1 <= ox0 or oy1 <= oy0:
                continue
            pc0, pc1 = int(round((ox0 - x0) / G)), int(round((ox1 - x0) / G))
            pr0, pr1 = int(round((y1 - oy1) / G)), int(round((y1 - oy0) / G))
            tc0, tc1 = int(round((ox0 - e) / G)), int(round((ox1 - e) / G))
            tr0, tr1 = int(round((n + 1000 - oy1) / G)), int(round((n + 1000 - oy0) / G))
            for ep in (2020, 2025):
                a = chm_tile(e, n, ep)
                if a is None:
                    continue
                canopy[pr0:pr1, pc0:pc1] |= np.nan_to_num(a[tr0:tr1, tc0:tc1]) > CANOPY_H
                cov[pr0:pr1, pc0:pc1] += 1
    T = from_origin(x0, y1, G, G)
    tgt = features.rasterize([(geom, 1)], out_shape=(H, W), transform=T, all_touched=True).astype(bool)
    tgt = ndimage.binary_dilation(tgt, iterations=2)            # 1 m fringe belongs to the target
    return canopy & ~tgt, T, float((cov == 2).mean())


# ------------------------------------------------------------------ per-crown masks on a scene grid
def crown_masks(geom32, geom55, cx32, cy32, other, T55, src_T, src_shape):
    """Masks for one crown in the pixel window of a scene grid. Returns dict or None if off-grid."""
    inv = ~src_T
    bx0, by0, bx1, by1 = geom32.bounds
    c0, r0 = inv * (bx0, by1); c1, r1 = inv * (bx1, by0)
    col0, row0 = int(np.floor(c0)) - PAD, int(np.floor(r0)) - PAD
    col1, row1 = int(np.ceil(c1)) + PAD, int(np.ceil(r1)) + PAD
    if col1 < 0 or row1 < 0 or col0 >= src_shape[1] or row0 >= src_shape[0]:
        return None
    h, w = row1 - row0, col1 - col0
    wT = src_T * rasterio.Affine.translation(col0, row0)
    tgt = features.rasterize([(geom32, 1)], out_shape=(h, w), transform=wT, all_touched=False).astype(bool)
    cc, rr = inv * (cx32, cy32); cc, rr = int(np.floor(cc)) - col0, int(np.floor(rr)) - row0
    if not tgt.any():                                            # tiny crown: fall back to the centroid pixel
        tgt[rr, cc] = True
    # other-canopy fraction per 3 m pixel: 6 x 6 sub-points per pixel, transformed to 7855
    sub = (np.arange(6) + 0.5) / 6
    gx, gy = np.meshgrid((np.arange(w)[:, None] + sub).ravel(), (np.arange(h)[:, None] + sub).ravel())
    X, Y = wT * (gx, gy)
    X55, Y55 = _to55.transform(X, Y)
    inv55 = ~T55
    oc, orow = inv55 * (X55, Y55)
    oc = np.floor(oc).astype(int); orow = np.floor(orow).astype(int)
    ok = (oc >= 0) & (oc < other.shape[1]) & (orow >= 0) & (orow < other.shape[0])
    val = np.zeros(oc.shape, np.float32); val[ok] = other[orow[ok], oc[ok]]
    frac = val.reshape(h, 6, w, 6).mean(axis=(1, 3))
    oth = (frac >= OTHER_FRAC) & ~tgt
    d_t = ndimage.distance_transform_cdt(~tgt, metric="chessboard")
    d_o = ndimage.distance_transform_cdt(~oth, metric="chessboard") if oth.any() else np.full(tgt.shape, 999)
    ring = (d_t > R_IN) & (d_t <= R_OUT) & (d_t < d_o) & ~((d_t <= EXCL) & (d_o <= EXCL)) & ~oth
    # the ring rule as extract_ps ran it (no exclusion), kept for comparability with earlier results
    ring_noexcl = (d_t > R_IN) & (d_t <= R_OUT)
    inter = tgt.copy()
    inter[1:, :] &= tgt[:-1, :]; inter[:-1, :] &= tgt[1:, :]; inter[:, 1:] &= tgt[:, :-1]; inter[:, :-1] &= tgt[:, 1:]
    return dict(win=(row0, col0, h, w), tgt=tgt, inter=inter, ring=ring, ring_ne=ring_noexcl, cent=(rr, cc),
                ring_other=float(frac[ring].mean()) if ring.any() else np.nan,
                ring_ne_other=float(frac[ring_noexcl].mean()))


def v2_shift(site, prefix, stem):
    for d in V2_DIRS:
        f = f"{d}/{site}_{prefix}/{stem}.npz"
        if os.path.exists(f):
            try:
                z = np.load(f)
                return int(z["shift"][0]), int(z["shift"][1]), int(bool(z["accepted"]))
            except Exception:
                pass
    return 0, 0, -1


def scene_pairs(scene_dir):
    fs = sorted(os.listdir(scene_dir))
    out = []
    for f in fs:
        if f.endswith("_3B_AnalyticMS_SR_8b_clip.tif"):
            stem = f.replace("_3B_AnalyticMS_SR_8b_clip.tif", "")
            udm = f"{stem}_3B_udm2_clip.tif"
            out.append((stem, os.path.join(scene_dir, f), os.path.join(scene_dir, udm) if udm in fs else None))
    return out


_to55 = Transformer.from_crs(paths.PS_CRS, paths.ACT_CRS, always_xy=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("site"); ap.add_argument("prefix")
    ap.add_argument("--crowns", default="output/euc_sample/sample.gpkg")
    ap.add_argument("--id", default="crownID")
    ap.add_argument("--shard", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    t0 = time.time()
    g55 = gpd.read_file(a.crowns)[[a.id, "geometry"]].rename(columns={a.id: "cid"})
    g32 = g55.to_crs(paths.PS_CRS)                       # same reprojection as prep_crowns
    cen = gpd.GeoSeries(g55.geometry.representative_point(), crs=g55.crs).to_crs(paths.PS_CRS)
    patches = {}
    for cid, geom in zip(g55.cid, g55.geometry):
        patches[cid] = canopy_patch(geom)
    print(f"{len(g55)} crowns, canopy patches built in {time.time()-t0:.0f}s; "
          f"CHM coverage (both epochs) median {np.median([p[2] for p in patches.values()]):.3f}, "
          f"min {min(p[2] for p in patches.values()):.3f}", flush=True)
    pairs = scene_pairs(paths.order_dir(a.site, a.prefix))
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/")); pairs = pairs[i::n]
    if a.limit:
        pairs = pairs[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.site}_{a.prefix}" + (f"_s{a.shard.replace('/', 'of')}" if a.shard else "")
    out_path = f"{a.out}/{tag}.parquet"
    mask_cache, rows, meta = {}, [], []
    for k, (stem, sr, udm) in enumerate(pairs):
        t1 = time.time()
        with rasterio.open(sr) as src:
            key = (tuple(np.round(src.transform, 3)), src.shape)
            if key not in mask_cache:
                mc = {}
                for j, (cid, geom32) in enumerate(zip(g32.cid, g32.geometry)):
                    m = crown_masks(geom32, None, cen.iloc[j].x, cen.iloc[j].y, patches[cid][0], patches[cid][1],
                                    src.transform, src.shape)
                    if m is not None:
                        m["chm_cov"] = patches[cid][2]; mc[cid] = m
                mask_cache = {key: mc}                 # one grid at a time
            mc = mask_cache[key]
            if not mc:
                meta.append((stem, 0)); continue
            dx, dy, acc = v2_shift(a.site, a.prefix, stem)
            ud = rasterio.open(udm) if udm else None
            for cid, m in mc.items():
                r0, c0, h, w = m["win"]
                win = Window(c0 + dx, r0 + dy, w, h)
                b = src.read(window=win, boundless=True, fill_value=0).astype(np.float32)
                clear = (ud.read(1, window=win, boundless=True, fill_value=0) == 1) if ud else np.ones((h, w), bool)
                valid = clear & ~(b == 0).any(axis=0)
                if not valid.any():
                    continue
                with np.errstate(invalid="ignore", divide="ignore"):
                    ndvi = (b[7] - b[5]) / np.maximum(b[7] + b[5], 1.0)
                rec = {"cid": cid, "stem": stem, "dx": dx, "dy": dy, "shift_acc": acc,
                       "npix_crown": int(m["tgt"].sum()), "npix_ring": int(m["ring"].sum()),
                       "ring_other": m["ring_other"], "ring_ne_other": m["ring_ne_other"], "chm_cov": m["chm_cov"]}
                for name, mask in (("crown", m["tgt"]), ("interior", m["inter"]), ("ring", m["ring"]),
                                   ("ringne", m["ring_ne"]), ("rveg", m["ring"] & (ndvi >= 0.3))):
                    v = mask & valid
                    rec[f"n_{name}"] = int(v.sum())
                    mean = b[:, v].mean(axis=1) if v.any() else np.full(NB, np.nan, np.float32)
                    for bi, bn in enumerate(BANDS):
                        rec[f"{name}_{bn}"] = np.float32(mean[bi])
                rr, cc = m["cent"]
                rec["cent_clear"] = int(valid[rr, cc]) if (0 <= rr < h and 0 <= cc < w) else 0
                for bi, bn in enumerate(BANDS):
                    rec[f"cent_{bn}"] = np.float32(b[bi, rr, cc]) if rec["cent_clear"] else np.nan
                rows.append(rec)
            if ud:
                ud.close()
        meta.append((stem, len(mc)))
        if k % 25 == 0:
            print(f"{k+1}/{len(pairs)} {stem} crowns_in_grid={len(mc)} shift=({dx},{dy}) acc={acc} rows={len(rows)} "
                  f"{time.time()-t1:.2f}s", flush=True)
    df = pd.DataFrame(rows)
    df["site"], df["order"] = a.site, a.prefix
    tmp = out_path + ".tmp"
    df.to_parquet(tmp, index=False); os.replace(tmp, out_path)
    print(f"DONE {tag}: {len(pairs)} scenes, {len(df)} crown-scene rows, {df.cid.nunique() if len(df) else 0} crowns, "
          f"{(time.time()-t0)/60:.1f} min -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
