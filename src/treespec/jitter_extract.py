"""Spatial-registration sensitivity: re-extract one order's scenes at footprints shifted by +-1 pixel.

This is the one part of pilot stage 6 the existing extraction cannot answer, because it needs the
imagery re-read at displaced footprints. It is made cheap by NOT recomputing the co-registration:
the accepted per-scene shift is read back out of the v2 extraction output, and the jitter offsets are
applied on top of it, so each scene costs one raster read plus five bincount passes instead of five
full FFT co-registrations.

Offsets: (0,0) (the co-registered reference), and +-1 px in x and y - one PlanetScope pixel is 3 m,
which is the order of the residual displacement measured in output/experiment/coreg_quadrant_*.json.

Per scene and per offset it stores the same crown / interior / ring statistics as extract_ps, so
treespec.assemble and the whole downstream feature path work unchanged.

Usage: python -m treespec.jitter_extract SITE PREFIX [--shard i/n]
"""
import argparse, os, time
import numpy as np, rasterio, geopandas as gpd

from treespec import paths
from treespec.extract_ps import (NB, interior_mask, label_raster, ring_mask, scene_pairs,
                                 shift_array, rss_gb)

OFFSETS = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
OUT_ROOT = os.path.join(paths.SCRATCH, "ps_jitter")


def stats_at(lab0, interior0, ring0, bands, valid, ndvi, dx, dy, n):
    lab = shift_array(lab0, dx, dy) if (dx or dy) else lab0
    interior = shift_array(interior0, dx, dy) if (dx or dy) else interior0
    ring = shift_array(ring0, dx, dy) if (dx or dy) else ring0
    inside = lab > 0
    n_pix = np.bincount(lab[inside], minlength=n)
    v_all = inside & valid; v_int = interior & valid; v_ring = (ring > 0) & valid
    n_clear = np.bincount(lab[v_all], minlength=n)
    n_int = np.bincount(lab[v_int], minlength=n)
    n_ring = np.bincount(ring[v_ring], minlength=n)
    sum_all = np.stack([np.bincount(lab[v_all], weights=b[v_all], minlength=n) for b in bands])
    sum_int = np.stack([np.bincount(lab[v_int], weights=b[v_int], minlength=n) for b in bands])
    sum_ring = np.stack([np.bincount(ring[v_ring], weights=b[v_ring], minlength=n) for b in bands])
    v_rveg = v_ring & (ndvi >= 0.3)
    n_rveg = np.bincount(ring[v_rveg], minlength=n)
    sum_rveg = np.stack([np.bincount(ring[v_rveg], weights=b[v_rveg], minlength=n) for b in bands])
    return n_pix, n_clear, n_int, n_ring, n_rveg, sum_all, sum_int, sum_ring, sum_rveg


def process(stem, sr_path, udm_path, crowns, base_shift, out_path, cache):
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
                    reproject(rasterio.band(ac, 1), allc, dst_transform=src.transform, dst_crs=src.crs,
                              resampling=Resampling.nearest)
            cache["ring"] = ring_mask(cache[key][0], allc)
        lab0, interior0 = cache[key]; ring0 = cache["ring"]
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
    n = int(crowns["lab"].max()) + 1
    bx, by = base_shift
    out = {}
    present = None
    for (jx, jy) in OFFSETS:
        n_pix, n_clear, n_int, n_ring, n_rveg, s_all, s_int, s_ring, s_rveg = stats_at(
            lab0, interior0, ring0, bands, valid, ndvi, bx + jx, by + jy, n)
        if present is None:
            present = np.nonzero(n_pix > 0)[0]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"mean_all_{jx}_{jy}"] = (s_all[:, present] / n_clear[present]).T.astype(np.float32)
            out[f"mean_int_{jx}_{jy}"] = (s_int[:, present] / n_int[present]).T.astype(np.float32)
            out[f"mean_ring_{jx}_{jy}"] = (s_ring[:, present] / n_ring[present]).T.astype(np.float32)
        out[f"n_clear_{jx}_{jy}"] = n_clear[present].astype(np.int32)
        out[f"n_int_{jx}_{jy}"] = n_int[present].astype(np.int32)
        out[f"n_ring_{jx}_{jy}"] = n_ring[present].astype(np.int32)
    tmp = out_path + ".tmp.npz"
    np.savez_compressed(tmp, lab=present.astype(np.int32), stem=stem,
                        base_shift=np.array(base_shift, np.int8), **out)
    os.replace(tmp, out_path)
    return len(present)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("site"); ap.add_argument("prefix")
    ap.add_argument("--shard", default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    scene_dir = paths.order_dir(a.site, a.prefix)
    v2_dir = os.path.join(paths.EXTRACT_DIR_V2, f"{a.site}_{a.prefix}")
    out_dir = os.path.join(OUT_ROOT, f"{a.site}_{a.prefix}")
    os.makedirs(out_dir, exist_ok=True)
    crowns = gpd.read_file(os.path.join(paths.CROWNS_DIR, "singles_2020_32755.gpkg"))[["lab", "cx", "cy", "geometry"]]
    cache = {"allcrown_path": os.path.join(paths.CROWNS_DIR, f"allcrowns_{a.site}_{a.prefix}.tif")}
    pairs = scene_pairs(scene_dir)
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/")); pairs = pairs[i::n]
    if a.limit:
        pairs = pairs[: a.limit]
    t0 = time.time(); done = skipped = 0
    for stem, sr, udm in pairs:
        outp = os.path.join(out_dir, f"{stem}.npz")
        if os.path.exists(outp):
            skipped += 1; continue
        v2 = os.path.join(v2_dir, f"{stem}.npz")
        if not os.path.exists(v2):
            continue
        sh = np.load(v2)["shift"]
        t1 = time.time()
        try:
            n_present = process(stem, sr, udm, crowns, (int(sh[0]), int(sh[1])), outp, cache)
        except Exception as e:  # noqa: BLE001
            print(f"FAILED {stem}: {e!r}", flush=True); continue
        done += 1
        print(f"Saved {outp} crowns={n_present} base_shift=({sh[0]},{sh[1]}) "
              f"{time.time()-t1:.1f}s RSS {rss_gb():.2f} GB", flush=True)
    print(f"DONE {a.site}/{a.prefix}: {done} written, {skipped} skipped of {len(pairs)}, "
          f"{(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
