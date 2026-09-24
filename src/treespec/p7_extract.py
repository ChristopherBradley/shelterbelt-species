"""prompt7 — crown + donut PlanetScope series and per-crown time-series features for EVERY crown in the
prompt5 re-segmented database (80,989 crowns on 247 1 km tiles), built per tile.

WHY PER TILE. All 12 orders put every scene on one 3 m UTM lattice (origin divisible by 3 m), so a
crown's masks computed once on that lattice apply to every scene by an integer offset. Each job
takes a few tiles; per tile it builds masks for all its crowns once, then reads ONE window per
scene (tile + 30 m) instead of one per crown. Same donut rule as p6_extract (documented ring:
1 < d <= 3 px, nearest canopy must be this crown, exclusion applied; other canopy from the 0.5 m
2020/2025 CHMs), same v2 co-registration shifts, same scene QC and features as p6_analyse, so the
prompt6 sample results carry over.

Output per tile (in $OUT/<tile>/): features.parquet (one row per crown, p6 feature set) and
monthly.parquet (crown x month medians of crown / ring / departure indices).

Usage:
  python -m treespec.p7_extract prep            # login node: scene table + per-tile crown files
  python -m treespec.p7_extract run TILE [TILE ...]
"""
import os, sys, time, glob
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio import features
from rasterio.transform import from_origin
from rasterio.windows import Window
from scipy import ndimage
from pyproj import Transformer
from treespec import paths
from treespec import p6_analyse as P6

WORK = "/scratch/xe2/jb5097/tree-species-full-nora/p7"
P5_WORK = "/scratch/xe2/jb5097/tree-species-full-nora/euc_sample"
CHM_DIRS = [f"{P5_WORK}/tiles_seg", f"{P5_WORK}/tiles"]
V2_DIRS = ["/scratch/xe2/jb5097/tree-species-full-nora/ps_extract_v2",
           "/scratch/xe2/cb8590/tree-species-full-nora/ps_extract_v2"]
BANDS = ["coastal_blue", "blue", "green_i", "green", "yellow", "red", "red_edge", "nir"]
R_IN, R_OUT, EXCL, OTHER_FRAC, CANOPY_H, G, BUF = 1, 3, 2, 0.25, 2.0, 0.5, 30.0
FOOT = ("crown", "ring", "rveg", "cent")
# stress months: fixed from prompt6 (data-driven there, on the sample), so they are not tuned here
STRESS = {"2021-01", "2023-02", "2023-03", "2023-04", "2023-10", "2023-11", "2024-03", "2024-04"}
to55 = Transformer.from_crs(paths.PS_CRS, paths.ACT_CRS, always_xy=True)


# ------------------------------------------------------------------ prep (login node)
def prep():
    os.makedirs(f"{WORK}/tiles", exist_ok=True)
    rows = []
    for site, pre in paths.CANBERRA_ORDERS:
        d = paths.order_dir(site, pre)
        for f in sorted(os.listdir(d)):
            if not f.endswith("_3B_AnalyticMS_SR_8b_clip.tif"):
                continue
            stem = f.replace("_3B_AnalyticMS_SR_8b_clip.tif", "")
            with rasterio.open(os.path.join(d, f)) as r:
                T, (h, w) = r.transform, r.shape
            dx = dy = 0; acc = -1
            for v in V2_DIRS:
                p = f"{v}/{site}_{pre}/{stem}.npz"
                if os.path.exists(p):
                    z = np.load(p); dx, dy, acc = int(z["shift"][0]), int(z["shift"][1]), int(bool(z["accepted"])); break
            udm = os.path.join(d, f"{stem}_3B_udm2_clip.tif")
            rows.append(dict(site=site, order=pre, stem=stem, sr=os.path.join(d, f), udm=udm if os.path.exists(udm) else "",
                             x0=T.c, y0=T.f, h=h, w=w, dx=dx, dy=dy, acc=acc))
    sc = pd.DataFrame(rows)
    # a scene held by two orders: keep one copy (the larger clip)
    sc["area"] = sc.h * sc.w
    sc = sc.sort_values("area", ascending=False).drop_duplicates("stem").sort_values("stem")
    sc.to_csv(f"{WORK}/scenes.csv", index=False)
    print(f"scenes: {len(sc)}; with v2 shift: {(sc.acc >= 0).sum()}", flush=True)
    prep_tiles()


def prep_tiles():
    g = gpd.read_parquet("output/euc_sample/euc_canopy.parquet", columns=["crownID", "tile", "geometry"])
    for t, gg in g.groupby("tile"):
        gg.to_file(f"{WORK}/tiles/{t}.gpkg", driver="GPKG")
    print(f"tiles written: {g.tile.nunique()}, crowns {len(g)}", flush=True)


# ------------------------------------------------------------------ per-tile masks
def chm(e, n, ep):
    for d in CHM_DIRS:
        f = f"{d}/chm_{e}_{n}_{ep}.npy"
        if os.path.exists(f):
            return np.load(f).astype(np.float32)
    return None


def tile_masks(tile, g55):
    """Lattice window for the tile (+BUF) and flat index/owner arrays per footprint."""
    e, n = (int(v) for v in tile.split("_"))
    # 0.5 m canopy grid, tile + BUF (EPSG:7855), from this and neighbouring tile CHMs
    x0, y1 = e - BUF, n + 1000 + BUF
    N5 = int((1000 + 2 * BUF) / G)
    can = np.zeros((N5, N5), bool); cov = np.zeros((N5, N5), np.int8)
    for te in (e - 1000, e, e + 1000):
        for tn in (n - 1000, n, n + 1000):
            ox0, ox1 = max(x0, te), min(x0 + N5 * G, te + 1000); oy0, oy1 = max(y1 - N5 * G, tn), min(y1, tn + 1000)
            if ox1 <= ox0 or oy1 <= oy0:
                continue
            pc0, pc1 = int(round((ox0 - x0) / G)), int(round((ox1 - x0) / G))
            pr0, pr1 = int(round((y1 - oy1) / G)), int(round((y1 - oy0) / G))
            tc0, tc1 = int(round((ox0 - te) / G)), int(round((ox1 - te) / G))
            tr0, tr1 = int(round((tn + 1000 - oy1) / G)), int(round((tn + 1000 - oy0) / G))
            for ep in (2020, 2025):
                a = chm(te, tn, ep)
                if a is not None:
                    can[pr0:pr1, pc0:pc1] |= np.nan_to_num(a[tr0:tr1, tc0:tc1]) > CANOPY_H
                    cov[pr0:pr1, pc0:pc1] += 1
    T5 = from_origin(x0, y1, G, G)
    # 3 m lattice window in EPSG:32755 covering the tile + BUF
    g32 = g55.to_crs(paths.PS_CRS)
    b = gpd.GeoSeries(gpd.GeoSeries.from_xy([x0, x0 + N5 * G], [y1 - N5 * G, y1], crs=paths.ACT_CRS)).to_crs(paths.PS_CRS).total_bounds
    X0, Y1 = np.floor(b[0] / 3) * 3 - 9, np.ceil(b[3] / 3) * 3 + 9
    W3, H3 = int((np.ceil(b[2] / 3) * 3 + 9 - X0) / 3), int((Y1 - (np.floor(b[1] / 3) * 3 - 9)) / 3)
    T3 = from_origin(X0, Y1, 3, 3)
    # canopy fraction per 3 m pixel (6 x 6 sub-points -> 7855 -> 0.5 m canopy grid)
    sub = (np.arange(6) + 0.5) / 6
    gx = (np.arange(W3)[:, None] + sub).ravel(); gy = (np.arange(H3)[:, None] + sub).ravel()
    F = np.zeros((H3, W3), np.float32); Cv = np.zeros((H3, W3), np.float32)
    for r0 in range(0, H3, 60):                     # chunk rows to bound memory
        rr = gy[r0 * 6:(r0 + 60) * 6]
        GX, GY = np.meshgrid(gx, rr)
        X, Y = T3 * (GX, GY)
        X55, Y55 = to55.transform(X, Y)
        c5, r5 = ~T5 * (X55, Y55)
        c5 = np.floor(c5).astype(int); r5 = np.floor(r5).astype(int)
        ok = (c5 >= 0) & (c5 < N5) & (r5 >= 0) & (r5 < N5)
        v = np.zeros(c5.shape, np.float32); v[ok] = can[r5[ok], c5[ok]]
        w = np.zeros(c5.shape, np.float32); w[ok] = cov[r5[ok], c5[ok]] == 2
        hh = v.shape[0] // 6
        F[r0:r0 + hh] = v.reshape(hh, 6, W3, 6).mean(axis=(1, 3)); Cv[r0:r0 + hh] = w.reshape(hh, 6, W3, 6).mean(axis=(1, 3))
    canopy_px = F >= OTHER_FRAC
    # crown pixels (pixel-centre rule) for every crown of the tile
    ids = g32.crownID.values
    lab = features.rasterize(((geom, i + 1) for i, geom in enumerate(g32.geometry)), out_shape=(H3, W3), transform=T3,
                             all_touched=False, dtype="int32")
    cen = g32.geometry.representative_point()
    cc, cr = ~T3 * (cen.x.values, cen.y.values); cc, cr = np.floor(cc).astype(int), np.floor(cr).astype(int)
    idx = {k: [] for k in FOOT}; own = {k: [] for k in FOOT}
    info = []
    PAD = R_OUT + 2
    slices = ndimage.find_objects(lab)
    for i in range(len(ids)):
        sl = slices[i] if i < len(slices) else None
        if sl is None:                                         # no pixel centre inside: centroid pixel
            if not (0 <= cr[i] < H3 and 0 <= cc[i] < W3):
                info.append((ids[i], 0, 0, np.nan, np.nan)); continue
            sl = (slice(cr[i], cr[i] + 1), slice(cc[i], cc[i] + 1))
            tgt_full = None
        ra, rb = max(sl[0].start - PAD, 0), min(sl[0].stop + PAD, H3)
        ca, cb = max(sl[1].start - PAD, 0), min(sl[1].stop + PAD, W3)
        L = lab[ra:rb, ca:cb]
        tgt = L == i + 1
        if not tgt.any():
            tgt[cr[i] - ra, cc[i] - ca] = True
        oth = canopy_px[ra:rb, ca:cb] & ~ndimage.binary_dilation(tgt)     # canopy not adjoining this crown
        d_t = ndimage.distance_transform_cdt(~tgt, metric="chessboard")
        d_o = ndimage.distance_transform_cdt(~oth, metric="chessboard") if oth.any() else np.full(tgt.shape, 999)
        ring = (d_t > R_IN) & (d_t <= R_OUT) & (d_t < d_o) & ~((d_t <= EXCL) & (d_o <= EXCL)) & ~oth
        rows_, cols_ = np.nonzero(tgt); idx["crown"].append((rows_ + ra) * W3 + cols_ + ca); own["crown"].append(np.full(len(rows_), i))
        rows_, cols_ = np.nonzero(ring); idx["ring"].append((rows_ + ra) * W3 + cols_ + ca); own["ring"].append(np.full(len(rows_), i))
        if 0 <= cr[i] < H3 and 0 <= cc[i] < W3:
            idx["cent"].append(np.array([cr[i] * W3 + cc[i]])); own["cent"].append(np.array([i]))
        info.append((ids[i], int(tgt.sum()), int(ring.sum()), float(F[ra:rb, ca:cb][ring].mean()) if ring.any() else np.nan,
                     float(Cv[ra:rb, ca:cb][ring].mean()) if ring.any() else np.nan))
    for k in ("crown", "ring", "cent"):
        idx[k] = np.concatenate(idx[k]) if idx[k] else np.zeros(0, int); own[k] = np.concatenate(own[k]) if own[k] else np.zeros(0, int)
    info = pd.DataFrame(info, columns=["cid", "npix_crown", "npix_ring", "ring_other", "ring_chmcov"])
    return dict(X0=X0, Y1=Y1, H=H3, W=W3, idx=idx, own=own, ids=ids, info=info)


def run_tile(tile, sc):
    t0 = time.time()
    g55 = gpd.read_file(f"{WORK}/tiles/{tile}.gpkg")
    M = tile_masks(tile, g55)
    nC, H3, W3 = len(M["ids"]), M["H"], M["W"]
    # scenes whose clip overlaps the window
    c_off = ((M["X0"] - sc.x0) / 3).round().astype(int); r_off = ((sc.y0 - M["Y1"]) / 3).round().astype(int)
    ov = (c_off < sc.w) & (c_off + W3 > 0) & (r_off < sc.h) & (r_off + H3 > 0)
    S = sc[ov].assign(c_off=c_off[ov], r_off=r_off[ov])
    print(f"{tile}: {nC} crowns, masks {time.time()-t0:.0f}s, {len(S)} scenes", flush=True)
    recs = []
    for s in S.itertuples():
        win = Window(s.c_off + s.dx, s.r_off + s.dy, W3, H3)
        with rasterio.open(s.sr) as src:
            b = src.read(window=win, boundless=True, fill_value=0).reshape(8, -1).astype(np.float32)
        if s.udm:
            with rasterio.open(s.udm) as u:
                clear = (u.read(1, window=win, boundless=True, fill_value=0) == 1).ravel()
        else:
            clear = np.ones(H3 * W3, bool)
        valid = clear & ~(b == 0).any(axis=0)
        if not valid[M["idx"]["crown"]].any():
            continue
        ndvi = (b[7] - b[5]) / np.maximum(b[7] + b[5], 1)
        out = {}
        for k in FOOT:
            key = "ring" if k == "rveg" else k
            ix, ow = M["idx"][key], M["own"][key]
            v = valid[ix] & ((ndvi[ix] >= 0.3) if k == "rveg" else True)
            n = np.bincount(ow[v], minlength=nC)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[k] = np.stack([np.bincount(ow[v], weights=b[j, ix][v], minlength=nC) / n for j in range(8)], 1)
            out[f"n_{k}"] = n
        keep = np.nonzero(out["n_crown"] > 0)[0]
        df = pd.DataFrame({"i": keep, "n_crown": out["n_crown"][keep], "n_ring": out["n_ring"][keep]})
        for k in FOOT:
            for j, bn in enumerate(BANDS):
                df[f"{k}_{bn}"] = out[k][keep, j].astype(np.float32)
        df["stem"] = s.stem
        recs.append(df)
    d = pd.concat(recs, ignore_index=True)
    d["cid"] = M["ids"][d.i.values]
    d = d.merge(M["info"], on="cid", how="left")
    # ---- p6 QC, indices, monthly medians, features
    t = pd.to_datetime(d.stem.str[:15], format="%Y%m%d_%H%M%S") + pd.Timedelta(hours=10)
    d["date"] = t.dt.normalize(); d["ym"] = d.date.dt.to_period("M")
    d["season"] = np.where(d.date.dt.month >= 7, d.date.dt.year + 1, d.date.dt.year)
    ok = (d.n_crown / d.npix_crown.clip(lower=1) >= 0.9) & (d.n_ring >= 5)
    d = d[ok].copy()
    for f in FOOT:
        d = d.join(P6.idx(d, f))
    for i in P6.INDICES:
        d[f"dep_{i}"] = d[f"crown_{i}"] - d[f"ring_{i}"]
        d[f"depv_{i}"] = d[f"crown_{i}"] - d[f"rveg_{i}"]
    g = d.groupby(["cid", "season"])["crown_ndvi"]
    q1, q3 = g.transform(lambda z: z.quantile(.25)), g.transform(lambda z: z.quantile(.75))
    d = d[~((d.crown_ndvi < q1 - 3 * (q3 - q1)) | (d.crown_ndvi > q3 + 3 * (q3 - q1)))]
    d["sd"] = d.stem.str.split("_").str[-1].str[:2].isin(["24", "25"])        # SuperDove
    cols = [f"{p}_{i}" for p in ("crown", "ring", "cent", "dep", "depv") for i in P6.MAIN_IDX]
    m = d.groupby(["cid", "ym"])[cols].median()
    m["n_obs"] = d.groupby(["cid", "ym"]).size()
    m = m.reset_index(); m["date"] = m.ym.dt.to_timestamp()
    stress = {pd.Period(x, "M") for x in STRESS}
    fe = P6.crown_features(m, stress)
    # SuperDove-only (Jul 2021 on) versions of the headline features, the prompt6 sensitivity
    msd = d[d.sd & (d.date >= "2021-07-01")].groupby(["cid", "ym"])[cols].median().reset_index()
    msd["date"] = msd.ym.dt.to_timestamp()
    fsd = P6.crown_features(msd, stress)
    keepc = [c for c in fsd.columns if any(c.startswith(f"f_{p}_") for p in ("dep_ndvi", "dep_gndvi", "dep_ndre", "coup_", "crown_gndvi", "cent_gndvi"))]
    fe = fe.merge(fsd[["cid"] + keepc].rename(columns={c: c.replace("f_", "fsd_", 1) for c in keepc}), on="cid", how="left")
    cnt = d.groupby("cid").agg(n_scenes=("stem", "size"), last=("date", "max"))
    fe = fe.merge(cnt, left_on="cid", right_index=True, how="left").merge(M["info"], on="cid", how="right")
    od = f"{WORK}/out/{tile}"; os.makedirs(od, exist_ok=True)
    m.to_parquet(f"{od}/monthly.parquet", index=False)
    fe.to_parquet(f"{od}/features.tmp.parquet", index=False); os.replace(f"{od}/features.tmp.parquet", f"{od}/features.parquet")
    print(f"DONE {tile}: {nC} crowns, {fe.n_scenes.notna().sum()} with series, {len(d)} crown-scenes, {len(S)} scenes, "
          f"{(time.time()-t0)/60:.1f} min", flush=True)


def main():
    if sys.argv[1] == "prep":
        prep_tiles() if sys.argv[2:] == ["tiles"] else prep(); return
    sc = pd.read_csv(f"{WORK}/scenes.csv")
    for tile in sys.argv[2:]:
        if os.path.exists(f"{WORK}/out/{tile}/features.parquet"):
            print(f"skip {tile}", flush=True); continue
        try:
            run_tile(tile, sc)
        except Exception as e:  # noqa: BLE001
            import traceback; traceback.print_exc(); print(f"FAILED {tile}: {e!r}", flush=True)


if __name__ == "__main__":
    main()
