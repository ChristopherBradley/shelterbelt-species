"""Extract per-crown PlanetScope 8-band statistics for every scene of one order.

Unit of work = one order (site/prefix). Per scene it writes one .npz with, for every labelled
crown intersecting the clip: pixel counts, clear-pixel counts (UDM2 band 1), and clear-pixel
band means for (a) all crown pixels and (b) interior pixels whose 4-neighbours belong to the
same crown (a cheap purity proxy). Skips scenes whose output exists; writes atomically.

Usage: python -m treespec.extract_ps SITE PREFIX [--limit N]
"""
import argparse, os, re, resource, sys, time
import numpy as np, rasterio, geopandas as gpd
from rasterio import features
from scipy import ndimage
from treespec import paths

NB = 8
BAND_NAMES = ["coastal_blue", "blue", "green_i", "green", "yellow", "red", "red_edge", "nir"]


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def label_raster(crowns, transform, shape):
    shapes = ((geom, lab) for geom, lab in zip(crowns.geometry.values, crowns["lab"].values))
    return features.rasterize(shapes, out_shape=shape, transform=transform, fill=0,
                              dtype="int32", all_touched=False)


def ring_mask(lab, allcrown=None, r_out=3, r_in=1, excl=2):
    """Exterior ring per labelled crown: pixels with r_in < d_cheb(p, nearest crown) <= r_out whose nearest crown (among ALL
    LiDAR crowns when `allcrown` is given, else the labelled crowns) is that labelled crown, excluding pixels that lie within
    `excl` px of two or more distinct crowns. Returns an int32 raster of assigned crown labels (0 = not ring)."""
    base = (lab > 0) if allcrown is None else ((lab > 0) | (allcrown > 0))
    # label every crown (labelled ones keep their lab id; unlabelled get negative ids so they can never be assigned)
    comp, n = ndimage.label(base)
    full = np.where(lab > 0, lab, -comp).astype(np.int32)          # >0 labelled crown id, <0 unlabelled crown component
    full[~base] = 0
    d, (ri, ci) = ndimage.distance_transform_cdt(~base, metric="chessboard", return_indices=True)
    nearest = full[ri, ci]
    ring = (d > r_in) & (d <= r_out) & (nearest > 0)
    # exclusion: >= 2 distinct crowns within `excl` px  (max-filter of ids != min-filter of positive ids over the window)
    k = 2 * excl + 1
    ids = np.abs(full); big = ids.max() + 1
    mx = ndimage.maximum_filter(ids, size=k)
    mn = ndimage.minimum_filter(np.where(ids > 0, ids, big), size=k)
    multi = (mx > 0) & (mn < big) & (mx != mn)
    ring &= ~multi
    return np.where(ring, nearest, 0).astype(np.int32)


def shift_array(a, dx, dy):
    """Shift a 2-D array by (dx, dy) pixels (positive = towards higher column/row) without wrap-around; fill 0."""
    out = np.zeros_like(a)
    H, W = a.shape
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[yd, xd] = a[ys, xs]
    return out


def _xcorr_means(x, v, crown_m, ring_m, max_shift):
    """Mask-aware crown and ring mean NDVI for every integer shift in [-max_shift, max_shift]^2 via four FFT
    cross-correlations: mean_c(d) = (N*T_c)/(V*T_c), mean_r(d) = (N*T_r)/(V*T_r), where N = clear-masked NDVI,
    V = clear mask, T_c / T_r = crown / ring templates. Returns (mean_c, mean_r, count_c) windows of shape (2m+1, 2m+1)."""
    from scipy.signal import fftconvolve
    H, W = x.shape; cy, cx = H // 2, W // 2
    sl = (slice(cy - max_shift, cy + max_shift + 1), slice(cx - max_shift, cx + max_shift + 1))
    Tc = crown_m.astype(np.float32)[::-1, ::-1]; Tr = ring_m.astype(np.float32)[::-1, ::-1]
    n_c = fftconvolve(x, Tc, mode="same")[sl]; v_c = fftconvolve(v, Tc, mode="same")[sl]
    n_r = fftconvolve(x, Tr, mode="same")[sl]; v_r = fftconvolve(v, Tr, mode="same")[sl]
    return n_c / np.maximum(v_c, 1.0), n_r / np.maximum(v_r, 1.0), v_c


def best_shift(ndvi, crown_m, ring_m, valid, max_shift=4, min_valid=2000, rng_seed=0, prior=None):
    """Per-scene integer co-registration of the crown layer to the scene.

    Score S(d) = mask-aware mean crown NDVI minus mean ring NDVI at shift d (see _xcorr_means).
    Acceptance: the argmax computed on two random halves of the crowns must agree within 1 px (split-half rule);
    otherwise fall back to `prior` (e.g. the running median shift of the same satellite) or (0, 0).
    Returns dict(shift, contrast0, contrast_best, second_peak, second_gap, accepted, half_a, half_b).
    """
    v = valid.astype(np.float32); x = np.where(valid, ndvi, 0.0).astype(np.float32)
    nc = float((crown_m & valid).sum()); nr = float((ring_m & valid).sum())
    m = max_shift
    out = dict(shift=(0, 0), contrast0=0.0, contrast_best=0.0, second_peak=(0, 0), second_gap=0.0, accepted=False, half_a=(0, 0), half_b=(0, 0))
    if nc < min_valid or nr < min_valid:
        if prior is not None: out["shift"] = tuple(int(t) for t in prior)
        return out
    mc, mr, cc = _xcorr_means(x, v, crown_m, ring_m, m)
    S = mc - mr; S[cc < min_valid] = -np.inf
    if not np.isfinite(S[m, m]):
        if prior is not None: out["shift"] = tuple(int(t) for t in prior)
        return out
    iy, ix = np.unravel_index(np.argmax(S), S.shape); best = (int(ix - m), int(iy - m))
    S2 = S.copy(); S2[max(iy - 1, 0): iy + 2, max(ix - 1, 0): ix + 2] = -np.inf          # suppress the peak neighbourhood
    if np.isfinite(S2).any():
        jy, jx = np.unravel_index(np.argmax(S2), S2.shape); out["second_peak"] = (int(jx - m), int(jy - m)); out["second_gap"] = float(S[iy, ix] - S2[jy, jx])
    out["contrast0"] = float(S[m, m]); out["contrast_best"] = float(S[iy, ix])
    # split-half acceptance: shift estimated on two random halves of the crowns must agree within 1 px
    labs = None
    try:
        from scipy import ndimage as _nd
        lab_img, n_lab = _nd.label(crown_m)
        rng = np.random.RandomState(rng_seed); pick = rng.rand(n_lab + 1) < 0.5; pick[0] = False
        half_a = pick[lab_img]; half_b = crown_m & ~half_a
        ring_a = ring_m; ring_b = ring_m
        for name, cm in (("half_a", half_a), ("half_b", half_b)):
            mcx, mrx, ccx = _xcorr_means(x, v, cm, ring_m, m); Sx = mcx - mrx; Sx[ccx < min_valid / 2] = -np.inf
            if np.isfinite(Sx).any():
                hy, hx = np.unravel_index(np.argmax(Sx), Sx.shape); out[name] = (int(hx - m), int(hy - m))
        agree = max(abs(out["half_a"][0] - out["half_b"][0]), abs(out["half_a"][1] - out["half_b"][1])) <= 1
    except Exception:
        agree = False
    if agree:
        out["shift"] = best; out["accepted"] = True
    else:
        out["shift"] = tuple(int(t) for t in prior) if prior is not None else (0, 0)
    return out


def interior_mask(lab):
    """True where the pixel and its 4 neighbours carry the same non-zero label."""
    m = lab > 0
    same = np.ones_like(m)
    same[1:, :] &= lab[1:, :] == lab[:-1, :]
    same[:-1, :] &= lab[:-1, :] == lab[1:, :]
    same[:, 1:] &= lab[:, 1:] == lab[:, :-1]
    same[:, :-1] &= lab[:, :-1] == lab[:, 1:]
    return m & same


def scene_pairs(scene_dir):
    fs = sorted(os.listdir(scene_dir))
    sr = [f for f in fs if f.endswith("_3B_AnalyticMS_SR_8b_clip.tif")]
    out = []
    for f in sr:
        stem = f.replace("_3B_AnalyticMS_SR_8b_clip.tif", "")
        udm = f"{stem}_3B_udm2_clip.tif"
        out.append((stem, os.path.join(scene_dir, f), os.path.join(scene_dir, udm) if udm in fs else None))
    return out


def process_scene(stem, sr_path, udm_path, crowns, out_path, cache):
    with rasterio.open(sr_path) as src:
        key = (tuple(np.round(src.transform, 3)), src.shape)
        if key not in cache:
            cache.clear()
            lab = label_raster(crowns, src.transform, src.shape)
            cache[key] = (lab, interior_mask(lab))
        if "ring" not in cache:
            allc = None
            if cache.get("allcrown_path") and os.path.exists(cache["allcrown_path"]):
                from rasterio.warp import reproject, Resampling
                allc = np.zeros(src.shape, np.uint8)
                with rasterio.open(cache["allcrown_path"]) as ac:
                    reproject(rasterio.band(ac, 1), allc, dst_transform=src.transform, dst_crs=src.crs, resampling=Resampling.nearest)
            cache["ring"] = ring_mask(cache[key][0], allc)
        lab0, interior0 = cache[key]; ring0 = cache["ring"]
        bands = src.read().astype(np.float32)          # (8, H, W) uint16 -> float32
        nodata = (bands == 0).any(axis=0)
        # pixel containing each crown centroid (emulates point/1 m-buffer inventory extraction)
        if "rc" not in cache:
            rows_c, cols_c = src.index(crowns["cx"].values, crowns["cy"].values)
            rows_c = np.asarray(rows_c); cols_c = np.asarray(cols_c)
            ok = (rows_c >= 0) & (rows_c < src.height) & (cols_c >= 0) & (cols_c < src.width)
            cache["rc"] = (rows_c, cols_c, ok)
        rows_c, cols_c, ok_c = cache["rc"]
    if udm_path is not None:
        with rasterio.open(udm_path) as u:
            clear = u.read(1) == 1
    else:
        clear = np.ones(lab.shape, bool)
    valid = clear & ~nodata
    # per-scene co-registration: integer shift of the crown mask maximising crown-minus-ring NDVI contrast
    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi = (bands[7] - bands[5]) / np.maximum(bands[7] + bands[5], 1.0)
    sat = stem.split("_")[3] if len(stem.split("_")) > 3 else "?"
    hist = cache.setdefault("sat_shifts", {}).setdefault(sat, [])
    prior = tuple(int(np.median([h[i] for h in hist])) for i in (0, 1)) if len(hist) >= 3 else None
    res = best_shift(ndvi, lab0 > 0, ring0 > 0, valid, prior=prior)
    (dx, dy), c0, c1 = res["shift"], res["contrast0"], res["contrast_best"]
    if res["accepted"]:
        hist.append((dx, dy))
    if (dx, dy) != (0, 0):
        lab = shift_array(lab0, dx, dy); interior = shift_array(interior0, dx, dy); ring = shift_array(ring0, dx, dy)
    else:
        lab, interior, ring = lab0, interior0, ring0
    n = int(crowns["lab"].max()) + 1
    inside = lab > 0
    n_pix = np.bincount(lab[inside], minlength=n)
    n_ringpix = np.bincount(ring[ring > 0], minlength=n)
    v_all = inside & valid
    n_clear = np.bincount(lab[v_all], minlength=n)
    v_int = interior & valid
    n_int = np.bincount(lab[v_int], minlength=n)
    sum_all = np.stack([np.bincount(lab[v_all], weights=b[v_all], minlength=n) for b in bands])
    sum_int = np.stack([np.bincount(lab[v_int], weights=b[v_int], minlength=n) for b in bands])
    v_ring = (ring > 0) & valid
    n_ring = np.bincount(ring[v_ring], minlength=n)
    sum_ring = np.stack([np.bincount(ring[v_ring], weights=b[v_ring], minlength=n) for b in bands])
    v_rveg = v_ring & (ndvi >= 0.3)                      # vegetated ring pixels only (per scene)
    n_rveg = np.bincount(ring[v_rveg], minlength=n)
    sum_rveg = np.stack([np.bincount(ring[v_rveg], weights=b[v_rveg], minlength=n) for b in bands])
    present = np.nonzero(n_pix > 0)[0]
    # centroid pixel values for present crowns (lab index = row position + 1)
    labs_all = crowns["lab"].values
    pos = np.searchsorted(labs_all, present)              # crowns sorted by lab
    r_c = rows_c[pos] + dy; c_c = cols_c[pos] + dx
    okp = (r_c >= 0) & (r_c < lab.shape[0]) & (c_c >= 0) & (c_c < lab.shape[1])
    cent = np.full((len(present), NB), np.nan, np.float32); cent_clear = np.zeros(len(present), np.int8)
    if okp.any():
        cent[okp] = bands[:, r_c[okp], c_c[okp]].T
        cent_clear[okp] = valid[r_c[okp], c_c[okp]].astype(np.int8)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_all = (sum_all[:, present] / n_clear[present]).T.astype(np.float32)
        mean_int = (sum_int[:, present] / n_int[present]).T.astype(np.float32)
        mean_ring = (sum_ring[:, present] / n_ring[present]).T.astype(np.float32)
        mean_rveg = (sum_rveg[:, present] / n_rveg[present]).T.astype(np.float32)
    tmp = out_path + ".tmp.npz"
    np.savez_compressed(tmp, lab=present.astype(np.int32), n_pix=n_pix[present].astype(np.int32), n_ringpix=n_ringpix[present].astype(np.int32),
                        n_clear=n_clear[present].astype(np.int32), n_int=n_int[present].astype(np.int32),
                        mean_all=mean_all, mean_int=mean_int, cent=cent, cent_clear=cent_clear,
                        n_ring=n_ring[present].astype(np.int32), mean_ring=mean_ring,
                        n_rveg=n_rveg[present].astype(np.int32), mean_rveg=mean_rveg,
                        shift=np.array([dx, dy], np.int8), contrast=np.array([c0, c1], np.float32),
                        second_peak=np.array(res["second_peak"], np.int8), second_gap=np.float32(res["second_gap"]),
                        accepted=np.bool_(res["accepted"]), halves=np.array([*res["half_a"], *res["half_b"]], np.int8), stem=stem)
    os.replace(tmp, out_path)
    return len(present), int((n_clear[present] > 0).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("site"); ap.add_argument("prefix")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", default=None, help="i/n: process scenes i::n")
    ap.add_argument("--reverse", action="store_true", help="process the (sharded) scene list from the end (helper jobs)")
    a = ap.parse_args()
    scene_dir = paths.order_dir(a.site, a.prefix)
    out_dir = os.path.join(paths.EXTRACT_DIR_V2, f"{a.site}_{a.prefix}")
    os.makedirs(out_dir, exist_ok=True)
    crowns_path = os.path.join(paths.CROWNS_DIR, "singles_2020_32755.gpkg")
    if not os.path.exists(crowns_path):
        from treespec import prep_crowns
        prep_crowns.main()
    t0 = time.time()
    crowns = gpd.read_file(crowns_path)[["lab", "cx", "cy", "geometry"]]
    allcrown_path = os.path.join(paths.CROWNS_DIR, f"allcrowns_{a.site}_{a.prefix}.tif")
    print(f"all-crown exclusion raster: {allcrown_path} exists={os.path.exists(allcrown_path)}", flush=True)
    print(f"crowns loaded: {len(crowns)} in {time.time()-t0:.0f}s, RSS {rss_gb():.2f} GB", flush=True)
    pairs = scene_pairs(scene_dir)
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/")); pairs = pairs[i::n]
    if a.reverse:
        pairs = pairs[::-1]
    if a.limit:
        pairs = pairs[: a.limit]
    done = skipped = 0
    cache = {"allcrown_path": allcrown_path}
    for i, (stem, sr, udm) in enumerate(pairs):
        out_path = os.path.join(out_dir, f"{stem}.npz")
        if os.path.exists(out_path):
            skipped += 1; continue
        t1 = time.time()
        try:
            n_present, n_clear = process_scene(stem, sr, udm, crowns, out_path, cache)
            _z = np.load(out_path); _sh = _z["shift"]; _c = _z["contrast"]; _acc = bool(_z["accepted"]); _sp = _z["second_peak"]; _sg = float(_z["second_gap"])
        except Exception as e:  # noqa: BLE001
            print(f"FAILED {stem}: {e!r}", flush=True); continue
        done += 1
        print(f"Saved: {out_path} crowns={n_present} with_clear={n_clear} shift=({_sh[0]},{_sh[1]}) acc={int(_acc)} 2nd=({_sp[0]},{_sp[1]}) gap={_sg:.3f} contrast {_c[0]:.3f}->{_c[1]:.3f} {time.time()-t1:.1f}s RSS {rss_gb():.2f} GB", flush=True)
    print(f"DONE {a.site}/{a.prefix}: {done} written, {skipped} skipped, {len(pairs)} scenes, {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
