"""Does a single global shift per scene describe the misregistration, or does it vary across a scene?

The production estimator (`extract_ps.best_shift`) fits one integer shift per scene. If PlanetScope's
geolocation residual varies spatially — plausible over Canberra's relief, where orthorectification
error tracks terrain — then one global shift is the wrong model and a local or sub-pixel estimator
would be worth a full re-extraction.

Test: for each sampled scene, re-estimate the shift independently on the four spatial quadrants of
the crown set. Smaller subsets are noisier, so quadrant estimates would disagree somewhat even if
the true shift were perfectly uniform. The control is therefore four *random* subsets matched to the
quadrant sizes: spatial structure exists only if quadrants disagree measurably more than random
subsets of the same size do.

Run:  python -m treespec.coreg_check SITE PREFIX [--n 20]
"""
import argparse
import json
import os
import time

import numpy as np
import rasterio

from treespec import paths
from treespec.extract_ps import best_shift, label_raster, ring_mask, scene_pairs


def log(*a):
    print(*a, flush=True)


def _spread(shifts):
    """Max pairwise Chebyshev distance between a set of (dx, dy) estimates."""
    s = np.array(shifts, float)
    if len(s) < 2:
        return np.nan
    d = np.abs(s[:, None, :] - s[None, :, :]).max(-1)
    return float(d.max())


def quadrant_masks(crown_m):
    """Split the crown mask into four spatial quadrants about the centroid of its crown pixels."""
    ys, xs = np.nonzero(crown_m)
    cy, cx = ys.mean(), xs.mean()
    out = []
    for sy, sx in ((0, 0), (0, 1), (1, 0), (1, 1)):
        m = np.zeros_like(crown_m)
        sel = ((ys >= cy) == bool(sy)) & ((xs >= cx) == bool(sx))
        m[ys[sel], xs[sel]] = True
        out.append(m)
    return out


def random_masks_like(crown_m, sizes, seed=0):
    """Random crown subsets matched to the given pixel counts — the sample-size control.

    Split by connected crown component, not by pixel, so a subset is a set of whole crowns and is
    comparable to a quadrant.
    """
    from scipy import ndimage as nd
    lab_img, n_lab = nd.label(crown_m)
    rng = np.random.RandomState(seed)
    order = rng.permutation(np.arange(1, n_lab + 1))
    comp_px = np.bincount(lab_img.ravel(), minlength=n_lab + 1)
    out, i = [], 0
    for want in sizes:
        take, got = [], 0
        while i < len(order) and got < want:
            take.append(order[i]); got += comp_px[order[i]]; i += 1
        m = np.isin(lab_img, take) if take else np.zeros_like(crown_m)
        out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("site"); ap.add_argument("prefix")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--min-valid", type=int, default=400)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import geopandas as gpd
    crowns = gpd.read_file(os.path.join(paths.CROWNS_DIR, "singles_2020_32755.gpkg"))[["lab", "cx", "cy", "geometry"]]
    pairs = scene_pairs(paths.order_dir(a.site, a.prefix))
    step = max(1, len(pairs) // a.n)
    pairs = pairs[::step][:a.n]
    log(f"{a.site}/{a.prefix}: testing {len(pairs)} scenes")

    allc_path = os.path.join(paths.CROWNS_DIR, f"allcrowns_{a.site}_{a.prefix}.tif")
    rows = []
    cache = {}
    t0 = time.time()
    for k, (stem, sr_path, udm_path) in enumerate(pairs):
        with rasterio.open(sr_path) as src:
            key = (tuple(np.round(src.transform, 3)), src.shape)
            if key not in cache:
                cache.clear()
                lab0 = label_raster(crowns, src.transform, src.shape)
                allc = None
                if os.path.exists(allc_path):
                    from rasterio.warp import reproject, Resampling
                    allc = np.zeros(src.shape, np.uint8)
                    with rasterio.open(allc_path) as ac:
                        reproject(rasterio.band(ac, 1), allc, dst_transform=src.transform,
                                  dst_crs=src.crs, resampling=Resampling.nearest)
                cache[key] = (lab0, ring_mask(lab0, allc))
            lab0, ring0 = cache[key]
            bands = src.read().astype(np.float32)
            nodata = (bands == 0).any(axis=0)
        if udm_path is not None:
            with rasterio.open(udm_path) as u:
                clear = u.read(1) == 1
        else:
            clear = np.ones(lab0.shape, bool)
        valid = clear & ~nodata
        with np.errstate(invalid="ignore", divide="ignore"):
            ndvi = (bands[7] - bands[5]) / np.maximum(bands[7] + bands[5], 1.0)
        cm, rm = lab0 > 0, ring0 > 0
        glob = best_shift(ndvi, cm, rm, valid)
        if not glob["accepted"]:
            log(f"  [{k+1}/{len(pairs)}] {stem}: global shift not accepted, skipped")
            continue
        quads = quadrant_masks(cm)
        sizes = [int((q & valid).sum()) for q in quads]
        rnds = random_masks_like(cm, sizes, seed=k)
        qs = [best_shift(ndvi, q, rm, valid, min_valid=a.min_valid)["shift"] for q in quads]
        rs = [best_shift(ndvi, r, rm, valid, min_valid=a.min_valid)["shift"] for r in rnds]
        rows.append({"stem": stem, "global": list(glob["shift"]), "quadrant": [list(q) for q in qs],
                     "random": [list(r) for r in rs], "quad_px": sizes,
                     "spread_spatial": _spread(qs), "spread_random": _spread(rs),
                     "contrast_gain": glob["contrast_best"] - glob["contrast0"]})
        log(f"  [{k+1}/{len(pairs)}] {stem}: global {tuple(glob['shift'])} | "
            f"quadrants {qs} spread {rows[-1]['spread_spatial']:.0f} | "
            f"random spread {rows[-1]['spread_random']:.0f}  ({time.time()-t0:.0f}s)")

    if not rows:
        log("no usable scenes"); return
    sp = np.array([r["spread_spatial"] for r in rows], float)
    rn = np.array([r["spread_random"] for r in rows], float)
    summary = {
        "site": a.site, "prefix": a.prefix, "n_scenes": len(rows),
        "spatial_spread_mean": float(np.nanmean(sp)), "spatial_spread_median": float(np.nanmedian(sp)),
        "random_spread_mean": float(np.nanmean(rn)), "random_spread_median": float(np.nanmedian(rn)),
        "excess_spatial_over_random": float(np.nanmean(sp) - np.nanmean(rn)),
        "frac_spatial_agree_1px": float(np.nanmean(sp <= 1)), "frac_random_agree_1px": float(np.nanmean(rn <= 1)),
    }
    try:
        from scipy.stats import wilcoxon
        ok = np.isfinite(sp) & np.isfinite(rn)
        if ok.sum() >= 6 and np.any(sp[ok] != rn[ok]):
            summary["wilcoxon_p"] = float(wilcoxon(sp[ok], rn[ok]).pvalue)
    except Exception as e:
        log(f"  (wilcoxon skipped: {e!r})")
    log("\n=== SUMMARY ===")
    log(f"scenes                              {summary['n_scenes']}")
    log(f"quadrant (spatial) spread  mean/med {summary['spatial_spread_mean']:.2f} / {summary['spatial_spread_median']:.1f} px")
    log(f"random subset spread       mean/med {summary['random_spread_mean']:.2f} / {summary['random_spread_median']:.1f} px")
    log(f"excess of spatial over random       {summary['excess_spatial_over_random']:+.2f} px")
    log(f"agree within 1 px: spatial {summary['frac_spatial_agree_1px']:.2f}  random {summary['frac_random_agree_1px']:.2f}")
    if "wilcoxon_p" in summary:
        log(f"Wilcoxon signed-rank p              {summary['wilcoxon_p']:.4f}")
    log("\nReading: excess near zero => one global shift per scene is an adequate model; a clearly\n"
        "positive excess => the residual varies across the scene and a local/sub-pixel estimator\n"
        "would justify re-extraction.")
    out = a.out or f"output/experiment/coreg_quadrant_{a.site}_{a.prefix}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"summary": summary, "scenes": rows}, open(out, "w"), indent=1)
    log(f"\nwrote {out}")


if __name__ == "__main__":
    main()
