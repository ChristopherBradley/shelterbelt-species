"""Track individual tree crowns across multiple lidar surveys.

Stage 1 (``chm_from_laz``) builds a cleaned canopy height model per laz file.
Stage 2 (``track_tile``) detects treetops in each survey, links them into trees,
and delineates every survey's crowns from the same seeds so each tree keeps one ID.
"""
import os
import glob
import json
import time
import argparse

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.transform import from_origin
from rasterio.features import shapes as rio_shapes, geometry_mask
from rasterio.windows import from_bounds
from scipy.ndimage import gaussian_filter, binary_erosion, maximum_filter, distance_transform_edt
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from shapely.geometry import shape, box
from skimage.segmentation import watershed
from skimage.measure import label as cc_label
from skimage.morphology import disk
from numba import njit

NODATA = -9999.0


# ---------------------------------------------------------------- stage 1: CHM

def chm_from_laz(laz, outdir, stub=None, res=0.5, in_srs=None, out_srs='EPSG:7855', max_height=90,
                 thin_to=4.0, n_draws=1, seed=0, overwrite=False):
    """Cleaned canopy height model from the vegetation points (classes 3-5) of one laz file.

    Parameters
    ----------
    laz : str
        Path to a classified laz file.
    outdir : str
        Output directory for saving results.
    stub : str, optional
        Prefix for output filenames. Defaults to the laz filename.
    res : float, optional
        Pixel size in metres.
    in_srs : str, optional
        CRS to assign when the laz has none, e.g. 'EPSG:28355' for ACT 2015.
    out_srs : str, optional
        CRS of the output grid.
    max_height : float, optional
        Heights above this are treated as noise.
    thin_to : float, optional
        First returns per m² for the thinned second band, used to correct density bias. None to skip it.
    n_draws : int, optional
        Random thinnings averaged for the second band. One gives an unbiased single-survey equivalent.
    seed : int, optional
        Random seed for thinning.
    overwrite : bool, optional
        Rebuild the tif if it already exists.

    Returns
    -------
    str
        Path to the CHM tif: band 1 full density, band 2 thinned to thin_to (metres).
    """
    stub = stub or os.path.splitext(os.path.basename(laz))[0]
    out = os.path.join(outdir, f'{stub}_chm.tif')
    if os.path.exists(out) and not overwrite:
        return out
    import pdal
    reader = {"type": "readers.las", "filename": laz}
    if in_srs:
        reader["override_srs"] = in_srs
    stages = [
        reader,
        {"type": "filters.range", "limits": "Classification[2:6]"},
        {"type": "filters.stats", "dimensions": "ReturnNumber", "count": "ReturnNumber"},
        {"type": "filters.hag_nn"},
        {"type": "filters.range", "limits": f"Classification[3:6],HeightAboveGround[0.2:{max_height}]"},
    ]
    reproject = bool(in_srs) and in_srs != out_srs
    if reproject:
        stages.append({"type": "filters.reprojection", "out_srs": out_srs})
    p = pdal.Pipeline(json.dumps({"pipeline": stages}))
    p.execute()
    pts = p.arrays[0]
    meta = p.metadata['metadata']
    las = meta['readers.las'] if isinstance(meta['readers.las'], dict) else meta['readers.las'][0]
    src_box = box(las['minx'], las['miny'], las['maxx'], las['maxy'])
    if reproject:
        src_box = gpd.GeoSeries([src_box], crs=in_srs).to_crs(out_srs).iloc[0]
    x0, y0, x1, y1 = np.floor(src_box.bounds[0]), np.floor(src_box.bounds[1]), np.ceil(src_box.bounds[2]), np.ceil(src_box.bounds[3])
    W, H = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    transform = from_origin(x0, y1, res, res)

    density = _first_return_count(meta) / max((las['maxx'] - las['minx']) * (las['maxy'] - las['miny']), 1)
    # Max building height within 1 m, to drop roof edges classed as vegetation (common in 2015)
    is_bld = pts['Classification'] == 6
    roof = np.nan_to_num(_rasterise(pts[is_bld], x0, y1, W, H, res), nan=-np.inf)
    roof = maximum_filter(roof, size=2 * int(round(1 / res)) + 1)
    pts = pts[~is_bld]
    bands = [clean_chm(_rasterise(pts, x0, y1, W, H, res), res, roof)]
    if thin_to:
        if density > thin_to and len(pts):
            pulses, inv = np.unique(pts['GpsTime'], return_inverse=True)
            rng = np.random.default_rng(seed)
            draws = [clean_chm(_rasterise(pts[(rng.random(len(pulses)) < thin_to / density)[inv]], x0, y1, W, H, res), res, roof) for _ in range(n_draws)]
            bands.append(np.mean(draws, axis=0))
        else:
            bands.append(bands[0])
    outside = geometry_mask([src_box], out_shape=(H, W), transform=transform, invert=False)
    bands = [np.where(outside, NODATA, b).astype(np.float32) for b in bands]

    os.makedirs(outdir, exist_ok=True)
    profile = dict(driver='GTiff', height=H, width=W, count=len(bands), dtype='float32', crs=out_srs,
                   transform=transform, compress='deflate', predictor=3, tiled=True,
                   blockxsize=256, blockysize=256, nodata=NODATA)
    with rasterio.open(out, 'w', **profile) as dst:
        for i, b in enumerate(bands, 1):
            dst.write(b, i)
        dst.update_tags(pulse_density=round(float(density), 2), thin_to=thin_to or '', source=os.path.basename(laz))
    return out


def _rasterise(pts, x0, y1, W, H, res):
    flat = np.full(H * W, -np.inf, np.float32)
    if len(pts):
        c = ((pts['X'] - x0) / res).astype(np.int64)
        r = ((y1 - pts['Y']) / res).astype(np.int64)
        ok = (c >= 0) & (c < W) & (r >= 0) & (r < H)
        np.maximum.at(flat, r[ok] * W + c[ok], pts['HeightAboveGround'][ok].astype(np.float32))
    return np.where(np.isfinite(flat), flat, np.nan).reshape(H, W)


def _first_return_count(meta):
    stats = meta.get('filters.stats', {})
    stats = stats[0] if isinstance(stats, list) else stats
    for s in stats.get('statistic', []):
        for entry in s.get('counts', []):
            value, n = entry.split('/')
            if float(value) == 1:
                return int(n)
    return 0


@njit(cache=True)
def _despike(chm, dz_abs, dz_rel, support_dz):
    """Replace pixels far above all but one of their 5x5 neighbours."""
    H, W = chm.shape
    out = chm.copy()
    buf = np.empty(24, np.float32)
    for r in range(H):
        for c in range(W):
            v = chm[r, c]
            if not np.isfinite(v) or v < 2:
                continue
            n = 0
            support = 0
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < H and 0 <= cc < W:
                        u = chm[rr, cc]
                        if np.isfinite(u):
                            buf[n] = u
                            n += 1
                            if u >= v - support_dz:
                                support += 1
            if n == 0:
                out[r, c] = np.nan
                continue
            vals = np.sort(buf[:n])
            if support < 2 and v - vals[n // 2] > max(dz_abs, dz_rel * v):
                out[r, c] = vals[max(n - 3, 0)]
    return out


@njit(cache=True)
def _fill(chm, min_neighbours, pit_abs, pit_rel):
    """Fill empty pixels and pits from the median of their 3x3 neighbours."""
    H, W = chm.shape
    out = chm.copy()
    buf = np.empty(8, np.float32)
    for r in range(H):
        for c in range(W):
            n = 0
            for dr in range(-1, 2):
                for dc in range(-1, 2):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < H and 0 <= cc < W and np.isfinite(chm[rr, cc]):
                        buf[n] = chm[rr, cc]
                        n += 1
            if n < min_neighbours:
                continue
            m = np.median(buf[:n])
            v = chm[r, c]
            if not np.isfinite(v):
                out[r, c] = m
            elif m > 2 and m - v > max(pit_abs, pit_rel * m):
                out[r, c] = m
    return out


def clean_chm(chm, res=0.5, roof=None, roof_dz=1.5, min_width=1.0, min_gap=4.0, h_min=2.0):
    """Remove spikes, fill gaps and pits, then drop canopy at roof height beside buildings,
    and patches with no part min_width wide lying over min_gap from wider canopy (wires)."""
    chm = _despike(chm.astype(np.float32), 3.0, 0.25, 2.0)
    chm = _despike(chm, 3.0, 0.25, 2.0)
    for _ in range(2):
        chm = _fill(chm, 5, 1.5, 0.25)
    chm = np.nan_to_num(chm, nan=0.0).astype(np.float32)
    if roof is not None:
        chm[np.abs(chm - roof) < roof_dz] = 0
    if min_width:
        r = max(1, int(round(min_width / res / 2)))
        canopy = np.pad(chm >= h_min, r, mode='edge')
        lab = cc_label(canopy, connectivity=2)
        keep = np.zeros(lab.max() + 1, bool)
        keep[lab[binary_erosion(canopy, disk(r))]] = True
        cored = keep[lab] & canopy
        far = distance_transform_edt(~cored) * res > min_gap if cored.any() else canopy
        chm[(canopy & far)[r:-r, r:-r]] = 0
    return chm


# ---------------------------------------------------------------- stage 2: tracking

@njit(cache=True)
def _find(parent, i):
    root = i
    while parent[root] != root:
        root = parent[root]
    while parent[i] != root:
        nxt = parent[i]
        parent[i] = root
        i = nxt
    return root


@njit(cache=True)
def _prominence_segment(s, h_min, res, p_abs, p_rel, d_abs, d_rel):
    """Flood from the highest pixel down; a peak survives unless it is shallow and close to a taller one."""
    H, W = s.shape
    flat = s.ravel()
    order = np.argsort(-flat)
    parent = -np.ones(H * W, np.int64)
    peak = np.zeros(H * W, np.int64)
    roots = np.empty(8, np.int64)
    for k in range(order.size):
        i = order[k]
        hi = flat[i]
        if hi < h_min:
            break
        r, c = i // W, i % W
        nr = 0
        for dr in range(-1, 2):
            for dc in range(-1, 2):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc < W:
                    j = rr * W + cc
                    if parent[j] >= 0:
                        rt = _find(parent, j)
                        dup = False
                        for q in range(nr):
                            if roots[q] == rt:
                                dup = True
                        if not dup:
                            roots[nr] = rt
                            nr += 1
        if nr == 0:
            parent[i] = i
            peak[i] = i
            continue
        best = 0
        for q in range(1, nr):
            if flat[peak[roots[q]]] > flat[peak[roots[best]]]:
                best = q
        a = roots[best]
        parent[i] = a
        pa = peak[a]
        for q in range(nr):
            if q == best:
                continue
            b = roots[q]
            pb = peak[b]
            hb = flat[pb]
            dist = res * np.hypot(pa // W - pb // W, pa % W - pb % W)
            if hb - hi < max(p_abs, p_rel * hb) and dist < d_abs + d_rel * flat[pa]:
                parent[b] = a
    peaks = []
    for i in range(H * W):
        if parent[i] == i:
            peaks.append(i)
    return np.array(peaks, np.int64)


def detect_tops(chm, res, h_min=2.0, sigma=1.0, p_abs=1.0, p_rel=0.2, d_abs=1.0, d_rel=0.4):
    """Treetops as peaks of the smoothed CHM, merging shallow peaks within d_abs + d_rel * height of a taller one.

    Returns
    -------
    pandas.DataFrame
        One row per top with row, col and height.
    """
    s = gaussian_filter(chm, sigma / res).astype(np.float64)
    ids = _prominence_segment(s, h_min, res, p_abs, p_rel, d_abs, d_rel)
    return pd.DataFrame(dict(row=ids // chm.shape[1], col=ids % chm.shape[1], height=s.ravel()[ids]))


def link_tops(tops, epochs, gate_abs=2.0, gate_rel=0.15):
    """Link treetops across surveys into trees by one-to-one matching inside a height-scaled distance gate.

    Returns
    -------
    pandas.DataFrame
        One row per tree with x, y, max height and the index of its top in each survey (-1 if none).
    """
    tracks = None
    for k, e in enumerate(epochs):
        t = tops[e]
        if tracks is None:
            tracks = pd.DataFrame({'x': t.x.values, 'y': t.y.values, 'h': t.height.values, 'n': 1, e: np.arange(len(t))})
            continue
        tracks[e] = -1
        matched = np.zeros(len(t), bool)
        if len(t) and len(tracks):
            tx, ty, th = tracks.x.values, tracks.y.values, tracks.h.values
            cand = cKDTree(np.c_[tx, ty]).query_ball_point(np.c_[t.x.values, t.y.values], r=gate_abs + gate_rel * max(th.max(), t.height.max()))
            ti, ki, cost = [], [], []
            for j, cs in enumerate(cand):
                for i in cs:
                    d = np.hypot(tx[i] - t.x.values[j], ty[i] - t.y.values[j])
                    if d <= gate_abs + gate_rel * max(th[i], t.height.values[j]):
                        ti.append(i); ki.append(j); cost.append(d)
            if ti:
                ui, inv_i = np.unique(ti, return_inverse=True)
                uj, inv_j = np.unique(ki, return_inverse=True)
                M = np.full((len(ui), len(uj)), 1e6)
                M[inv_i, inv_j] = cost
                for a, bb in zip(*linear_sum_assignment(M)):
                    if M[a, bb] < 1e6:
                        i, j = ui[a], uj[bb]
                        n = tracks.at[i, 'n']
                        tracks.at[i, e] = j
                        tracks.at[i, 'x'] = (tx[i] * n + t.x.values[j]) / (n + 1)
                        tracks.at[i, 'y'] = (ty[i] * n + t.y.values[j]) / (n + 1)
                        tracks.at[i, 'h'] = max(th[i], t.height.values[j])
                        tracks.at[i, 'n'] = n + 1
                        matched[j] = True
        new = np.flatnonzero(~matched)
        if len(new):
            add = pd.DataFrame({'x': t.x.values[new], 'y': t.y.values[new], 'h': t.height.values[new], 'n': 1})
            for prev in epochs[:k]:
                add[prev] = -1
            add[e] = new
            tracks = pd.concat([tracks, add], ignore_index=True)
    return tracks


def crowns_from_seeds(chm, seeds_rc, seed_ids, res, sigma=0.5, h_min=2.0, f_height=0.3, r_abs=2.0, r_rel=0.6):
    """Marker-controlled watershed, trimmed to pixels above f_height of the tree's height and within r_abs + r_rel * height of its seed."""
    s = gaussian_filter(chm, sigma / res)
    markers = np.zeros(chm.shape, np.int64)
    markers[seeds_rc[:, 0], seeds_rc[:, 1]] = seed_ids
    lab = watershed(-s, markers, mask=s >= h_min, connectivity=2)
    if not len(seed_ids):
        return lab
    n = seed_ids.max() + 1
    hmax = np.zeros(n)
    np.maximum.at(hmax, lab.ravel(), s.ravel())
    sr, sc = np.zeros(n), np.zeros(n)
    sr[seed_ids], sc[seed_ids] = seeds_rc[:, 0], seeds_rc[:, 1]
    rr, cc = np.indices(chm.shape)
    hm = hmax[lab]
    keep = (lab > 0) & (s >= f_height * hm) & (res * np.hypot(rr - sr[lab], cc - sc[lab]) <= r_abs + r_rel * hm)
    lab = np.where(keep, lab, 0)
    # keep only the fragment of each crown that touches its seed
    frag = cc_label(lab, connectivity=2, background=0)
    seed_frag = np.zeros(n, np.int64)
    seed_frag[seed_ids] = frag[seeds_rc[:, 0], seeds_rc[:, 1]]
    return np.where((lab > 0) & (frag == seed_frag[lab]), lab, 0)


def density_bias(h, h_thin, bins=(2, 5, 8, 11, 15, 20, 100), min_trees=30):
    """Per-tree correction to the thinned-survey height scale: median (h_thin - h) by height class, interpolated."""
    d = h_thin - h
    ok = np.isfinite(d)
    if ok.sum() < min_trees:
        return np.zeros_like(h)
    idx = np.digitize(h[ok], bins) - 1
    centres, meds = [], []
    for k in range(len(bins) - 1):
        sel = idx == k
        if sel.sum() >= min_trees:
            centres.append(np.median(h[ok][sel]))
            meds.append(np.median(d[ok][sel]))
    if not centres:
        return np.full_like(h, np.median(d[ok]))
    return np.interp(h, centres, meds)


def _read_window(path, bounds, res, band=1):
    with rasterio.open(path) as src:
        band = band if src.count >= band else 1
        w = from_bounds(*bounds, transform=src.transform)
        shape_ = (int(round((bounds[3] - bounds[1]) / res)), int(round((bounds[2] - bounds[0]) / res)))
        a = src.read(band, window=w, boundless=True, fill_value=NODATA, out_shape=shape_, masked=False)
    valid = a > NODATA / 2
    return np.where(valid, a, 0).astype(np.float32), valid


def coregister(ref_chm, chm, bounds, res=0.5, max_shift=5):
    """Sub-pixel (dx, dy) in metres that aligns chm to ref_chm within bounds."""
    from skimage.registration import phase_cross_correlation
    a = np.clip(_read_window(ref_chm, bounds, res)[0], 0, 40)
    b = np.clip(_read_window(chm, bounds, res)[0], 0, 40)
    if (a > 2).mean() < 0.02 or (b > 2).mean() < 0.02:
        return (0.0, 0.0)
    (sr, sc), _, _ = phase_cross_correlation(a, b, upsample_factor=10)
    dx, dy = -sc * res, sr * res
    return (float(dx), float(dy)) if np.hypot(dx, dy) <= max_shift else (0.0, 0.0)


def track_tile(bounds, chms, outdir, stub, res=0.5, buffer=30, coreg=True, min_det=2, active_frac=0.5,
               detect_kw=None, link_kw=None, crown_kw=None, save_crowns=True):
    """Detect, link and delineate trees across surveys for one tile.

    Parameters
    ----------
    bounds : tuple
        (minx, miny, maxx, maxy) of the tile core in the CHM CRS.
    chms : dict
        Survey name -> CHM tif or vrt from ``chm_from_laz``, in time order.
    outdir : str
        Output directory for saving results.
    stub : str
        Prefix for output filenames and tree IDs.
    res : float, optional
        Pixel size in metres.
    buffer : float, optional
        Extra metres read around the tile so edge crowns are complete.
    coreg : bool, optional
        Shift each survey to match the last one by phase correlation.
    min_det : int, optional
        Surveys a treetop must be detected in, unless the other surveys have no canopy there.
    active_frac : float, optional
        An undetected tree still gets a crown if the CHM at its seed is at least this fraction of its height.
    save_crowns : bool, optional
        Also save per-survey crown polygons.

    Returns
    -------
    geopandas.GeoDataFrame
        One point per tree with per-survey heights, crown areas and detection flags.
    """
    epochs = list(chms)
    b = (bounds[0] - buffer, bounds[1] - buffer, bounds[2] + buffer, bounds[3] + buffer)
    transform = from_origin(b[0], b[3], res, res)
    shifts = {e: (0.0, 0.0) for e in epochs}
    if coreg:
        for e in epochs[:-1]:
            shifts[e] = coregister(chms[epochs[-1]], chms[e], b, res)
    arr, harm, valid = {}, {}, {}
    for e in epochs:
        dx, dy = shifts[e]
        sb = (b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy)
        arr[e], valid[e] = _read_window(chms[e], sb, res, 1)
        harm[e] = _read_window(chms[e], sb, res, 2)[0]

    tops = {}
    for e in epochs:
        t = detect_tops(arr[e], res, **(detect_kw or {}))
        t = t[valid[e][t.row, t.col]]
        t['x'] = b[0] + (t.col + 0.5) * res
        t['y'] = b[3] - (t.row + 0.5) * res
        tops[e] = t.reset_index(drop=True)
    tracks = link_tops(tops, epochs, **(link_kw or {}))

    H, W = arr[epochs[0]].shape
    seed_r = np.clip(((b[3] - tracks.y) / res).astype(int), 0, H - 1).values
    seed_c = np.clip(((tracks.x - b[0]) / res).astype(int), 0, W - 1).values
    # a top seen in fewer than min_det surveys, where another survey has canopy but no top, is a split artefact
    n_det = np.sum([tracks[e].values >= 0 for e in epochs], axis=0)
    n_data = np.sum([valid[e][seed_r, seed_c] for e in epochs], axis=0)
    covered = np.sum([(tracks[e].values < 0) & (arr[e][seed_r, seed_c] >= 2) for e in epochs], axis=0)
    keep = (n_det >= np.minimum(min_det, n_data)) | (covered == 0)
    tracks, seed_r, seed_c = tracks[keep].reset_index(drop=True), seed_r[keep], seed_c[keep]
    tracks['tree'] = np.arange(1, len(tracks) + 1)

    crowns = {}
    n = len(tracks) + 1
    for e in epochs:
        detected = tracks[e].values >= 0
        present = (~detected) & (arr[e][seed_r, seed_c] >= 2) & (arr[e][seed_r, seed_c] >= active_frac * tracks.h.values)
        active = detected | present
        rr, cc = seed_r.copy(), seed_c.copy()
        idx = tracks[e].values
        rr[detected] = tops[e].row.values[idx[detected]]
        cc[detected] = tops[e].col.values[idx[detected]]
        lab = crowns_from_seeds(arr[e], np.c_[rr[active], cc[active]], tracks.tree.values[active], res, **(crown_kw or {}))
        crowns[e] = lab
        area = np.bincount(lab.ravel(), minlength=n) * res * res
        hmax = np.zeros(n); np.maximum.at(hmax, lab.ravel(), arr[e].ravel())
        hthin = np.zeros(n); np.maximum.at(hthin, lab.ravel(), harm[e].ravel())
        ok = active & (area[tracks.tree] > 0)
        h = np.where(ok, hmax[tracks.tree], np.nan)
        tracks[f'det_{e}'] = detected
        tracks[f'present_{e}'] = ok
        tracks[f'h_{e}'] = h.round(2)
        tracks[f'hadj_{e}'] = (h + density_bias(h, np.where(ok, hthin[tracks.tree], np.nan))).round(2)
        tracks[f'area_{e}'] = np.where(ok, area[tracks.tree], np.nan).round(2)
        tracks[f'nodata_{e}'] = ~valid[e][seed_r, seed_c]

    core = (tracks.x >= bounds[0]) & (tracks.x < bounds[2]) & (tracks.y >= bounds[1]) & (tracks.y < bounds[3])
    tracks = tracks[core & tracks[[f'present_{e}' for e in epochs]].any(axis=1)].copy()
    tracks['n_det'] = tracks[[f'det_{e}' for e in epochs]].sum(axis=1)
    tracks['n_present'] = tracks[[f'present_{e}' for e in epochs]].sum(axis=1)
    for a, c in zip(epochs[:-1], epochs[1:]):
        tracks[f'dh_{a}_{c}'] = (tracks[f'hadj_{c}'] - tracks[f'hadj_{a}']).round(2)
    tracks['tree_id'] = [f'{stub}_{t}' for t in tracks.tree]
    cols = ['tree_id', 'x', 'y', 'n_det', 'n_present'] + \
           [c for e in epochs for c in (f'det_{e}', f'present_{e}', f'nodata_{e}', f'h_{e}', f'hadj_{e}', f'area_{e}')] + \
           [f'dh_{a}_{c}' for a, c in zip(epochs[:-1], epochs[1:])]
    with rasterio.open(chms[epochs[0]]) as src:
        crs = src.crs
    gdf = gpd.GeoDataFrame(tracks[cols].round({'x': 2, 'y': 2}), geometry=gpd.points_from_xy(tracks.x, tracks.y), crs=crs)
    for e in epochs:
        gdf.attrs[f'shift_{e}'] = shifts[e]
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f'{stub}_trees.gpkg')
    if os.path.exists(out):
        os.remove(out)
    gdf.to_file(out, layer='trees')
    if save_crowns and len(tracks):
        keep_ids = set(tracks.tree)
        polys = []
        for e in epochs:
            for geom, v in rio_shapes(crowns[e].astype(np.int32), mask=crowns[e] > 0, transform=transform):
                if int(v) in keep_ids:
                    polys.append(dict(tree_id=f'{stub}_{int(v)}', survey=e, geometry=shape(geom)))
        if polys:
            gpd.GeoDataFrame(polys, crs=crs).dissolve(by=['tree_id', 'survey'], as_index=False).to_file(out, layer='crowns')
    pd.DataFrame([dict(survey=e, dx=shifts[e][0], dy=shifts[e][1]) for e in epochs]).to_csv(os.path.join(outdir, f'{stub}_shifts.csv'), index=False)
    return gdf


# ---------------------------------------------------------------- batch helpers

def _timed(func, *args):
    t0, c0 = time.time(), time.process_time()
    return func(*args), time.time() - t0, time.process_time() - c0


def _pool_map(func, items, workers):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool
    results = []
    while items:
        broken = []
        with ProcessPoolExecutor(workers) as ex:
            futs = {ex.submit(_timed, func, *it): it for it in items}
            for f in as_completed(futs):
                try:
                    out, wall, cpu = f.result()
                    results.append(out)
                    print('done', futs[f][0], f'{wall:.0f}s wall {cpu:.0f}s cpu', flush=True)
                except BrokenProcessPool as err:
                    broken.append(futs[f])
                    if workers == 1:
                        print('FAILED', futs[f][0], repr(err), flush=True)
                except Exception as err:
                    print('FAILED', futs[f][0], repr(err), flush=True)
        # a killed worker (usually out of memory) breaks the whole pool, so retry the rest with fewer workers
        items = broken if workers > 1 else []
        if items:
            workers = max(1, workers // 2)
            print(f'pool broke, retrying {len(items)} with {workers} workers', flush=True)
    return results


def batch_chm(laz_list, outdir, workers=8, in_srs=None, res=0.5, thin_to=4.0):
    """Stage 1 for every laz path listed in a text file, in parallel."""
    with open(laz_list) as f:
        lazs = [l.strip() for l in f if l.strip()]
    items = [(laz, outdir, None, res, in_srs, 'EPSG:7855', 90, thin_to) for laz in lazs]
    return _pool_map(chm_from_laz, items, workers)


def _track_one(tile, chms, outdir, res, buffer):
    e, n = tile
    stub = f'{int(e)}_{int(n)}'
    if os.path.exists(os.path.join(outdir, f'{stub}_trees.gpkg')):
        return stub
    track_tile((e, n, e + 1000, n + 1000), chms, outdir, stub, res=res, buffer=buffer)
    return stub


def batch_track(tile_list, chms, outdir, workers=8, res=0.5, buffer=30):
    """Stage 2 for every 'easting,northing' (1 km tile origin) listed in a text file, in parallel."""
    tiles = pd.read_csv(tile_list, header=None, names=['e', 'n']).values.tolist()
    items = [((float(e), float(n)), chms, outdir, res, buffer) for e, n in tiles]
    return _pool_map(_track_one, items, workers)


def merge_trees(trees_dir, out):
    """Merge the per-tile trees layers into one GeoPackage, plus a per-tile summary csv."""
    files = sorted(glob.glob(os.path.join(trees_dir, '*_trees.gpkg')))
    parts = [gpd.read_file(f, layer='trees') for f in files]
    gdf = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs)
    gdf.to_file(out, layer='trees')
    summary = pd.DataFrame(dict(tile=[os.path.basename(f).replace('_trees.gpkg', '') for f in files],
                                trees=[len(p) for p in parts],
                                in_all_surveys=[int((p.n_present == p.n_present.max()).sum()) if len(p) else 0 for p in parts]))
    summary.to_csv(out.replace('.gpkg', '_tiles.csv'), index=False)
    return gdf


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('chm', help='Stage 1: cleaned CHMs from a text file of laz paths')
    c.add_argument('laz_list', help='Text file with one laz path per line')
    c.add_argument('--outdir', required=True, help='Output folder for CHM tifs')
    c.add_argument('--in_srs', default=None, help="CRS to assign to laz files without one, e.g. 'EPSG:28355'")
    c.add_argument('--workers', type=int, default=8, help='Parallel processes')
    c.add_argument('--res', type=float, default=0.5, help='Pixel size in metres')
    c.add_argument('--thin_to', type=float, default=4.0, help='First returns per m² for the harmonised band')
    t = sub.add_parser('track', help='Stage 2: track trees for 1 km tiles listed as easting,northing')
    t.add_argument('tile_list', help="Text file of 'easting,northing' tile origins")
    t.add_argument('--chm', action='append', required=True, help="survey=path/to/chm.vrt, in time order, repeatable")
    t.add_argument('--outdir', required=True, help='Output folder for per-tile gpkgs')
    t.add_argument('--workers', type=int, default=8, help='Parallel processes')
    t.add_argument('--res', type=float, default=0.5, help='Pixel size in metres')
    t.add_argument('--buffer', type=float, default=30, help='Buffer in metres around each tile')
    m = sub.add_parser('merge', help='Merge per-tile trees into one GeoPackage')
    m.add_argument('trees_dir', help='Folder of per-tile gpkgs from track')
    m.add_argument('out', help='Output GeoPackage')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_arguments()
    if args.cmd == 'chm':
        batch_chm(args.laz_list, args.outdir, args.workers, args.in_srs, args.res, args.thin_to)
    elif args.cmd == 'merge':
        merge_trees(args.trees_dir, args.out)
    else:
        chms = dict(c.split('=', 1) for c in args.chm)
        batch_track(args.tile_list, chms, args.outdir, args.workers, args.res, args.buffer)
