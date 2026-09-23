"""prompt5 Stage 3 (+ 3b QA, isolation) — per-crown canopy structure and its 2020 -> 2025 change,
for EVERY crown polygon whose centroid lies in one 1 km LiDAR tile.

WHAT IT PRODUCES, per tile `<E>_<N>`, under $P5_WORK/tiles/:
  crowns_<E>_<N>.parquet   one row per crown: metrics for 2020 and 2025, change, split-half
                           replicates (for the noise estimate), segmentation QA, isolation, QA flags
  chm_<E>_<N>_<ep>.npy     0.5 m CHM (float16) of the density-matched cloud, for chips
  pts_<E>_<N>.npz          points of CANDIDATE crowns only (60 m box), both epochs, for the chip
                           side-view panel (a candidate = the Stage-1 pre-filter below)

WHY EACH CHOICE (full text in output/euc_sample/METHODS.md):
- Both epochs are pulse-thinned to a COMMON density per tile (the lower realised pulse density
  of the pair, floored at 12 /m^2), because every porosity statistic scales with pulse density.
- Canopy = normalised height > 2 m. Foliage density is measured from FIRST returns: gap fraction
  = first returns <= 2 m / all first returns inside the polygon; LAIe = -ln(max(gap, 0.01)).
  Dieback is leaf loss, so these lead; apex height (p95, p99, max) is secondary.
- The profile is RELATIVE to the crown's own 2020 p95 (H20), fixed for both epochs, so a crown
  that thins from the top shows a lower upper-crown share whatever its absolute height.
- Voxel occupancy uses 1 m voxels over the polygon + 2 m footprint (nearest-polygon allocation),
  so crown lost at the edge and crown gained beyond the polygon both count.
- Noise: pulses are split by parity of their rank in GPS time into halves A and B; every foliage,
  profile and voxel metric is computed on each half. var(A - B)/4 estimates the noise of the
  full-data estimate (METHODS gives the derivation).
- Segmentation QA: IoU between the polygon and the connected CHM > 2 m component holding the
  crown's apex, per epoch; count of separated apices; share of that component outside the polygon.
- Isolation: nearest other polygon (edge to edge, from the polygon layer) and the CHM canopy
  fraction in a 2-8 m Voronoi ring outside the polygon, per epoch.

NO PLANETSCOPE is touched here.

Usage:  python -m treespec.p5_canopy --tiles 693000_6096000,694000_6096000 [--work DIR]
"""
import argparse, os, time, json
import numpy as np, pandas as pd

from treespec import lidar_chm as lc

WORK = os.environ.get("P5_WORK", "/scratch/xe2/jb5097/tree-species-full-nora/euc_sample")
CROWNS = "/g/data/xe2/John/Data/ACTtrees/ACTGOV_Mature_Trees_2020_sppID.gpkg"
G = 0.5                       # m grid
N = int(1000 / G)             # 2000 x 2000 cells per tile
CANOPY = 2.0
FLOOR = 12.0                  # pulses / m^2 floor for the common thinning target
FP_BUF = 2.0                  # m footprint buffer
RING = (2.0, 8.0)             # m, isolation ring outside the polygon
T0 = time.time()


def log(m):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


def read(path, epoch):
    import laspy
    las = laspy.read(path)
    d = dict(x=np.asarray(las.x), y=np.asarray(las.y), z=np.asarray(las.z),
             cls=np.asarray(las.classification), gps=np.asarray(las.gps_time),
             rn=np.asarray(las.return_number), nr=np.asarray(las.number_of_returns))
    if epoch == 2025:
        d["scan"] = np.abs(np.asarray(las.scan_angle).astype(np.float32) * 0.006)
        for c in ("red", "green", "blue"):
            d[c] = np.asarray(las[c]).astype(np.float32)
    else:
        d["scan"] = np.abs(np.asarray(las.scan_angle_rank).astype(np.float32))
    return d


def rasters(crowns, x0, y0):
    """Polygon label raster (1..n), footprint (polygon + 2 m, nearest polygon), distance to own polygon."""
    from scipy import ndimage
    tmp = crowns[["geometry"]].copy(); tmp["lab"] = np.arange(1, len(crowns) + 1)
    poly = lc.crown_labels(tmp, x0, y0, grid=G, n=N)
    dist, idx = ndimage.distance_transform_edt(poly == 0, sampling=G, return_indices=True)
    nearest = poly[tuple(idx)]
    fp = np.where(dist <= FP_BUF, nearest, 0).astype(np.int32)
    ring = np.where((dist > RING[0]) & (dist <= RING[1]), nearest, 0).astype(np.int32)
    return poly, fp, ring, dist


def cell_index(x, y, x0, y0):
    ix = np.clip(((x - x0) / G).astype(np.int32), 0, N - 1)
    iy = np.clip(((y0 + 1000 - y) / G).astype(np.int32), 0, N - 1)    # row 0 = north, as rasterize
    return iy, ix


def chm_of(iy, ix, h):
    c = np.zeros((N, N), np.float32)
    np.maximum.at(c, (iy, ix), np.clip(h, 0, None).astype(np.float32))
    return c


def group_stats(lab, vals, n, fn):
    """Apply fn to vals grouped by lab (1..n); returns array length n+1 (index 0 unused)."""
    out = np.full(n + 1, np.nan)
    if lab.size == 0:
        return out
    o = np.argsort(lab, kind="stable"); lab, vals = lab[o], vals[o]
    cut = np.flatnonzero(np.diff(lab)) + 1
    for l, v in zip(lab[np.r_[0, cut]], np.split(vals, cut)):
        out[l] = fn(v)
    return out


def foliage(lab_poly, h, rn, nr, n, H20, parity=None, which=None):
    """First-return foliage metrics per crown. parity/which select a pulse half."""
    m = lab_poly > 0
    if parity is not None:
        m &= parity == which
    first = m & (rn == 1)
    nf = np.bincount(lab_poly[first], minlength=n + 1).astype(float)
    nfc = np.bincount(lab_poly[first & (h > CANOPY)], minlength=n + 1).astype(float)
    na = np.bincount(lab_poly[m], minlength=n + 1).astype(float)
    nac = np.bincount(lab_poly[m & (h > CANOPY)], minlength=n + 1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = 1 - nfc / nf
        laie = -np.log(np.clip(gap, 0.01, 1))
        cover = nac / na
        can = m & (h > CANOPY)
        Hc = H20[lab_poly[can]]
        rel = h[can] / Hc
        up = np.bincount(lab_poly[can][rel >= 0.5], minlength=n + 1).astype(float)
        lo = np.bincount(lab_poly[can][rel < 0.5], minlength=n + 1).astype(float)
        upper_share = up / nac
        hl_ratio = up / np.where(lo > 0, lo, np.nan)
        rpp = np.bincount(lab_poly[first & (h > CANOPY)], weights=nr[first & (h > CANOPY)], minlength=n + 1) / nfc
        prof = [np.bincount(lab_poly[can][(rel >= a) & (rel < b)], minlength=n + 1) / nac
                for a, b in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 9))]
    return dict(n_first=nf, gapfrac=gap, laie=laie, cover=cover, upper_share=upper_share, hl_ratio=hl_ratio,
                rpp=rpp, **{f"prof{i}": p for i, p in enumerate(prof)})


def voxels(lab_fp, x, y, h, x0, y0, sel):
    """Set of (crown, voxel) keys for canopy points in the footprint."""
    m = sel & (lab_fp > 0) & (h > CANOPY)
    vx = ((x[m] - x0)).astype(np.int64); vy = ((y[m] - y0)).astype(np.int64); vz = np.floor(h[m]).astype(np.int64)
    key = ((lab_fp[m].astype(np.int64) * 1100 + vx) * 1100 + vy) * 128 + np.clip(vz, 0, 127)
    return np.unique(key)


def vox_change(k20, k25, n, H20):
    both = np.intersect1d(k20, k25, assume_unique=True)
    lost = np.setdiff1d(k20, k25, assume_unique=True); gained = np.setdiff1d(k25, k20, assume_unique=True)
    crown = lambda k: (k // 128 // 1100 // 1100).astype(np.int64)
    zc = lambda k: (k % 128).astype(float)
    n20 = np.bincount(crown(k20), minlength=n + 1).astype(float)
    nl = np.bincount(crown(lost), minlength=n + 1).astype(float)
    ng = np.bincount(crown(gained), minlength=n + 1).astype(float)
    up20 = np.bincount(crown(k20)[zc(k20) >= 0.5 * H20[crown(k20)]], minlength=n + 1).astype(float)
    upl = np.bincount(crown(lost)[zc(lost) >= 0.5 * H20[crown(lost)]], minlength=n + 1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(vox_n20=n20, vox_loss=nl / n20, vox_gain=ng / n20, vox_net=(ng - nl) / n20, vox_upper_loss=upl / up20)


def side_view_points(d, cands, crowns, half_width=1.5, reach=30.0, max_density=10.0, seed=0):
    """Points in two 3 m-wide strips (E-W and N-S) through each candidate's centroid, +-30 m,
    thinned to <= 10 pts/m2 -- enough for a cross-section panel, small enough to store.
    Gathered through a 10 m cell index so each candidate touches only its own cells."""
    C = 10.0
    cxi = np.floor(d["x"] / C).astype(np.int64); cyi = np.floor(d["y"] / C).astype(np.int64)
    cell = cxi * 1_000_000 + cyi
    o = np.argsort(cell, kind="stable"); cs = cell[o]
    uc, start = np.unique(cs, return_index=True); stop = np.r_[start[1:], cs.size]
    where = dict(zip(uc.tolist(), zip(start.tolist(), stop.tolist())))
    rng = np.random.default_rng(seed)
    keep_frac = min(1.0, max_density / max(d["pd"] * 2.5, 1e-6))     # ~2.5 returns per pulse
    xs, ys, hs, ids, ax = [], [], [], [], []
    for i in cands:
        g = crowns.geometry.iloc[i].centroid
        idx = []
        for gx in range(int(np.floor((g.x - reach) / C)), int(np.floor((g.x + reach) / C)) + 1):
            for gy in range(int(np.floor((g.y - reach) / C)), int(np.floor((g.y + reach) / C)) + 1):
                se = where.get(gx * 1_000_000 + gy)
                if se:
                    idx.append(o[se[0]:se[1]])
        if not idx:
            continue
        idx = np.concatenate(idx)
        dx = d["x"][idx] - g.x; dy = d["y"][idx] - g.y
        ew = (np.abs(dy) <= half_width) & (np.abs(dx) <= reach)
        ns = (np.abs(dx) <= half_width) & (np.abs(dy) <= reach)
        m = (ew | ns) & (d["h"][idx] > 0.3) & (rng.random(idx.size) < keep_frac)
        xs.append(dx[m]); ys.append(dy[m]); hs.append(d["h"][idx][m])
        ids.append(np.full(m.sum(), crowns.crownID.iloc[i])); ax.append(np.where(ew[m], 0, 1).astype(np.int8))
    if not xs:
        return {}
    return dict(x=np.concatenate(xs).astype(np.float32), y=np.concatenate(ys).astype(np.float32),
                h=np.concatenate(hs).astype(np.float16), id=np.concatenate(ids), axis=np.concatenate(ax))


VEG_CLASSES = (1, 3, 4, 5)          # vegetation + unclassified; buildings (6), noise (7, 18), bridges (17) excluded


def process_tile(key, crowns_all, out_dir, seg=False, tile_idx=0):
    from scipy import ndimage
    e, n_ = (int(v) for v in key.split("_")); x0, y0 = e, n_
    paths = {ep: lc.tile_path(ep, key) for ep in (2020, 2025)}
    if not all(paths.values()):
        raise SystemExit(f"ABORT {key}: missing LAZ {paths}")
    D = {}
    for ep in (2020, 2025):
        d = read(paths[ep], ep)
        dtm = lc.ground_model(d["x"], d["y"], d["z"], d["cls"], x0, y0, grid=G, n=N)
        d["h"] = lc.normalise(d["x"], d["y"], d["z"], dtm, x0, y0, grid=G, n=N)   # lc's own (south-up) indexing
        d["pd"] = np.unique(d["gps"]).size / 1e6
        D[ep] = d
        log(f"{key} {ep}: {d['x'].size:,} returns, pulse density {d['pd']:.1f}/m2")
    # common target = the lower realised pulse density of the pair (pairs under FLOOR are flagged)
    target = min(D[2020]["pd"], D[2025]["pd"])
    chms, vegchms = {}, {}
    for ep in (2020, 2025):
        d = D[ep]
        keep = lc.thin_to_density(d["gps"], target / d["pd"], seed=ep)
        for k in list(d):
            if isinstance(d[k], np.ndarray) and d[k].shape == keep.shape:
                d[k] = d[k][keep]
        d["iy"], d["ix"] = cell_index(d["x"], d["y"], x0, y0)
        _, inv = np.unique(d["gps"], return_inverse=True); d["par"] = (inv % 2).astype(np.int8)
        chms[ep] = chm_of(d["iy"], d["ix"], d["h"])
        v = np.isin(d["cls"], VEG_CLASSES)
        vegchms[ep] = chm_of(d["iy"][v], d["ix"][v], d["h"][v])
        np.save(f"{out_dir}/chm_{key}_{ep}.npy", chms[ep].astype(np.float16))
        np.save(f"{out_dir}/chmveg_{key}_{ep}.npy", vegchms[ep].astype(np.float16))
        log(f"{key} {ep}: thinned to {target:.1f} pulses/m2 ({keep.mean():.2f} of returns kept)")
    if seg:
        from treespec.p5_segment import segment_arrays
        crowns = segment_arrays(vegchms[2020], vegchms[2025], key, tile_idx, write=True)
        crowns = crowns[crowns.hmax20 >= 8].reset_index(drop=True)
    else:
        cx = crowns_all.geometry.centroid
        crowns = crowns_all[(cx.x >= x0) & (cx.x < x0 + 1000) & (cx.y >= y0) & (cx.y < y0 + 1000)].reset_index(drop=True)
    n = len(crowns)
    log(f"{key}: {n} crowns ({'re-segmented' if seg else 'polygon layer'})")
    poly, fp, ring, dist = rasters(crowns, x0, y0)
    area = np.bincount(poly.ravel(), minlength=n + 1) * G * G
    res = pd.DataFrame({"crownID": crowns.crownID.values, "tile": key, "area_m2": area[1:],
                        "pd_2020": D[2020]["pd"], "pd_2025": D[2025]["pd"], "pd_target": target,
                        "pd_below_floor": target < FLOOR})
    H20 = None
    for ep in (2020, 2025):
        d = D[ep]
        iy, ix = d["iy"], d["ix"]
        d["lp"] = poly[iy, ix]; d["lf"] = fp[iy, ix]
        chm = chms[ep]
        can = (d["lp"] > 0) & (d["h"] > CANOPY)
        pct = lambda q: group_stats(d["lp"][can], d["h"][can], n, lambda v: np.percentile(v, q) if v.size >= 20 else np.nan)
        for q in (50, 95, 99):
            res[f"p{q}_{ep}"] = pct(q)[1:]
        res[f"hmax_{ep}"] = group_stats(d["lp"][can], d["h"][can], n, lambda v: v.max() if v.size >= 20 else np.nan)[1:]
        res[f"hmean_{ep}"] = group_stats(d["lp"][can], d["h"][can], n, lambda v: v.mean() if v.size >= 20 else np.nan)[1:]
        if ep == 2020:
            H20 = np.r_[np.nan, res["p95_2020"].values]
        for k, v in foliage(d["lp"], d["h"], d["rn"], d["nr"], n, H20).items():
            res[f"{k}_{ep}"] = v[1:]
        for half in (0, 1):
            f = foliage(d["lp"], d["h"], d["rn"], d["nr"], n, H20, d["par"], half)
            for k in ("laie", "cover", "upper_share", "hl_ratio"):
                res[f"{k}_{ep}_h{half}"] = f[k][1:]
        res[f"scan_{ep}"] = (np.bincount(d["lp"][d["lp"] > 0], weights=d["scan"][d["lp"] > 0], minlength=n + 1)
                             / np.maximum(np.bincount(d["lp"][d["lp"] > 0], minlength=n + 1), 1))[1:]
        res[f"n_canopy_{ep}"] = np.bincount(d["lp"][can], minlength=n + 1)[1:]
        if ep == 2025:
            fc = can & (d["rn"] == 1)
            den = np.maximum(np.bincount(d["lp"][fc], minlength=n + 1), 1)
            for c in ("red", "green", "blue"):
                res[f"{c}_2025"] = (np.bincount(d["lp"][fc], weights=d[c][fc], minlength=n + 1) / den)[1:]
            s = res.red_2025 + res.green_2025 + res.blue_2025
            res["exg_2025"] = (2 * res.green_2025 - res.red_2025 - res.blue_2025) / s.replace(0, np.nan)
            bld = np.zeros((N, N), bool)
            b = d["cls"] == lc.BUILDING_CLASS
            bld[iy[b], ix[b]] = True
            bd = ndimage.distance_transform_edt(~bld, sampling=G)
            res["bld_dist_2025"] = ndimage.minimum(bd, labels=poly, index=np.arange(1, n + 1))
        # CHM crown metrics inside the footprint
        cm = chm > CANOPY
        res[f"chm_area_{ep}"] = np.bincount(fp[cm], minlength=n + 1)[1:] * G * G
        half_h = np.r_[np.nan, res["p95_2020"].values][fp] * 0.5
        hi = (chm > half_h) & (fp > 0)
        res[f"chm_area_half_{ep}"] = np.bincount(fp[hi], minlength=n + 1)[1:] * G * G
        gaps_in = (poly > 0) & ~cm
        res[f"chm_gap_area_{ep}"] = np.bincount(poly[gaps_in], minlength=n + 1)[1:] * G * G
        ringcells = np.bincount(ring.ravel(), minlength=n + 1).astype(float)
        res[f"ring_canopy_frac_{ep}"] = (np.bincount(ring[cm], minlength=n + 1) / np.maximum(ringcells, 1))[1:]
        # apices: local maxima >= 0.5 H20 separated by >= 3 m
        mx = ndimage.maximum_filter(chm, size=int(3 / G) * 2 + 1)
        apex = (chm == mx) & (chm > half_h) & (poly > 0)
        res[f"n_apex_{ep}"] = np.bincount(poly[apex], minlength=n + 1)[1:]
        # segmentation QA: connected CHM>2m component holding the crown's apex cell
        lab_cc, _ = ndimage.label(cm, structure=np.ones((3, 3)))
        pos = ndimage.maximum_position(np.where(poly > 0, chm, -1), labels=poly, index=np.arange(1, n + 1))
        cc_at = np.array([lab_cc[p] if p is not None else 0 for p in pos])
        cc_size = np.bincount(lab_cc.ravel())
        inter = np.zeros(n)
        pair = poly.astype(np.int64) * (lab_cc.max() + 1) + lab_cc
        u, cnt = np.unique(pair[(poly > 0) & (lab_cc > 0)], return_counts=True)
        lut = dict(zip(u, cnt))
        for i in range(n):
            if cc_at[i] > 0:
                inter[i] = lut.get((i + 1) * (lab_cc.max() + 1) + cc_at[i], 0)
        csz = np.where(cc_at > 0, cc_size[cc_at], 0)
        res[f"seg_cc_{ep}"] = cc_at                    # component id at the apex (Amendment 1: shared = fail)
        with np.errstate(invalid="ignore", divide="ignore"):
            res[f"seg_iou_{ep}"] = inter / (area[1:] / (G * G) + csz - inter)
            res[f"seg_outside_frac_{ep}"] = (csz - inter) / np.maximum(csz, 1)
        # voxels (full and halves)
        d["vox"] = voxels(d["lf"], d["x"], d["y"], d["h"], x0, y0, np.ones(d["x"].size, bool))
        d["vox_h"] = [voxels(d["lf"], d["x"], d["y"], d["h"], x0, y0, d["par"] == k) for k in (0, 1)]
    for k, v in vox_change(D[2020]["vox"], D[2025]["vox"], n, H20).items():
        res[k] = v[1:]
    for half in (0, 1):
        for k, v in vox_change(D[2020]["vox_h"][half], D[2025]["vox_h"][half], n, H20).items():
            if k in ("vox_loss", "vox_gain", "vox_net", "vox_upper_loss"):
                res[f"{k}_h{half}"] = v[1:]
    # changes
    for m in ("laie", "cover", "upper_share", "hl_ratio", "rpp", "p50", "p95", "p99", "hmax", "hmean",
              "chm_area", "chm_area_half", "chm_gap_area"):
        res[f"d_{m}"] = res[f"{m}_2025"] - res[f"{m}_2020"]
    for m in ("laie", "cover", "upper_share", "hl_ratio"):
        for half in (0, 1):
            res[f"d_{m}_h{half}"] = res[f"{m}_2025_h{half}"] - res[f"{m}_2020_h{half}"]
    with np.errstate(invalid="ignore", divide="ignore"):
        res["r_laie"] = res.laie_2025 / res.laie_2020.where(res.laie_2020 > 0.05)
    res["edge_trunc"] = [not (g.bounds[0] >= x0 + FP_BUF and g.bounds[2] <= x0 + 1000 - FP_BUF and
                              g.bounds[1] >= y0 + FP_BUF and g.bounds[3] <= y0 + 1000 - FP_BUF) for g in crowns.geometry]
    res["hard_surface_2025"] = res.rpp_2025 < 1.2
    # candidate pre-filter (Stage 1 applies the final rules on the merged database)
    cand = ((crowns.large.values if seg else (res.p95_2020 >= 12) & (res.area_m2 >= 150)) & ~res.edge_trunc)
    cand = pd.Series(np.asarray(cand, bool), index=res.index)
    res["prefilter"] = cand
    # side-view strips of pre-filter crowns, both epochs, for the chip cross-section panel
    pts = {}
    for ep in (2020, 2025):
        for k, v in side_view_points(D[ep], np.flatnonzero(cand.values), crowns, seed=ep).items():
            pts[f"{k}{ep}"] = v
    np.savez_compressed(f"{out_dir}/pts_{key}.npz", **pts)
    tmp = f"{out_dir}/crowns_{key}.parquet.tmp"
    res.to_parquet(tmp, index=False); os.replace(tmp, f"{out_dir}/crowns_{key}.parquet")
    log(f"{key}: done, {n} crowns, {int(cand.sum())} pre-filter candidates")


def main():
    import geopandas as gpd
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", required=True)
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--seg", action="store_true", help="re-segment crowns from the vegetation CHMs (Amendment 2)")
    a = ap.parse_args()
    out = f"{a.work}/{'tiles_seg' if a.seg else 'tiles'}"; os.makedirs(out, exist_ok=True)
    order = pd.read_csv(f"{a.work}/all_tiles_index.csv").tile.tolist()
    fails = 0
    for key in a.tiles.replace("+", ",").split(","):   # "+" too: qsub -v splits on commas
        if os.path.exists(f"{out}/crowns_{key}.parquet"):
            log(f"{key}: exists, skip"); continue
        e, n_ = (int(v) for v in key.split("_"))
        crowns = None if a.seg else gpd.read_file(CROWNS, bbox=(e - 20, n_ - 20, e + 1020, n_ + 1020))
        try:
            process_tile(key, crowns, out, seg=a.seg, tile_idx=order.index(key))
        except Exception as ex:
            import traceback; traceback.print_exc(); fails += 1
            log(f"{key}: FAILED {ex!r}")
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
