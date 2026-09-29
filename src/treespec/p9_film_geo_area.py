"""Method B: area-based (intensity) georeferencing of NSW historical film frames at sequenced trees.

Prompt9 film pilot. For each pilot tree (output/prompt9_film_pilot/tables/pilot_manifest.csv) we have one raw
1990s film scan that should contain the tree and a modern NSW orthophoto (sixmaps LPI_Imagery_Best, EPSG:3857,
2.5 km at 1 m/px, centred on the tree). This module finds the tree in the scan and resamples a north-up
150 m x 150 m chip at 0.5 m/px, using ONLY area-based matching (no keypoint descriptors; method A does that).

Coordinates. "Ground" = metres east (E) / north (N) of the tree. The reference export is a square EPSG:3857 bbox of
+-half_m / cos(lat) around the tree, so 1 reference pixel = 1 ground metre and the tree is the chip centre. "Film" =
full-resolution scan pixels (u = column, v = row, pixel centres at integers). Every solution is a 2x3 affine A
that maps ground (E, N) -> film (u, v).

Rough transform (the prior). The index gives the frame centre (point_x/point_y) and scale but no heading
(`rotation` is blank). The rough transform puts the principal point at the centre of the exposed image area,
uses the photo scale at the tree (gsd_height_m = film um/px x (ahdz - SRTM elevation) / focal length) and assumes
the frame is north-up. The tree is then predicted at pp + (dx_east, -dy_north) / gsd.

Stages
  1  Coarse search (16 m/px). Exhaustive over heading (0-357 deg, 3 deg steps), scale (0.90-1.10 x prior, 5 %
     steps) and parity (normal / mirrored). For each hypothesis the film's feature image is warped onto a north-up
     ground grid around the predicted tree and the whole 2.5 km reference is located in it by normalised cross-
     correlation (cv2.matchTemplate, TM_CCOEFF_NORMED), inside +-SEARCH_R_M of the prediction. Mirrored
     hypotheses are a built-in null: the scans are not mirrored, so the best mirrored score is the best score a
     search of this size produces by chance on this frame.
  2  Refinement (6 m/px) of the top distinct candidates: heading +-3 deg in 1 deg steps, scale +-4 % in 2 %
     steps, translation +-60 m.
  3  ECC (cv2.findTransformECC, MOTION_AFFINE, coarse-to-fine): 4 m/px on the 2.5 km window, 2 m/px on
     1.2 km, then the film's native ground pixel (>= 1 m) on 600 m around the tree, each level initialised from
     the previous one. A level that does not converge is skipped (the tie points then judge the result).
  4  Area-based tie points and the internal residual. The film is resampled under the ECC transform onto the
     reference grid at the film's native ground pixel; up to 49 reference patches of 80 m, placed at structure-
     tensor maxima (2-D structure, >= 60 m apart, within +-280 m of the tree), are matched by NCC within +-16 m.
     A correct alignment makes the patch shifts agree on one offset; the consensus set is the largest group
     within r0 = max(3 m, 2 film pixels) of its mean, and its significance is an a-contrario number of false
     alarms (binomial tail under uniformly scattered shifts; see `consensus`). The final transform is ECC plus
     the consensus mean shift. The internal residual is the RMSE (ground metres) of the consensus shifts about
     their mean, with a leave-one-out RMSE and a standard error for the tree position (RMSE / sqrt(k)).

Features. Everything is matched on locally normalised gradient magnitude (Gaussian-smoothed luminance ->
Sobel -> magnitude / (local mean magnitude + image median) -> sqrt), which ignores contrast polarity and absolute
brightness (colour vs B/W, haze, vignetting, crop phase) without amplifying pasture noise.

Failure detection (`checks`, `register`). A tree is a SUCCESS only if its best candidate has a significant
consensus (log10 NFA <= -2 and >= 5 agreeing patches), stays significant when the patches are re-matched at the
corrected transform (stage 4b, self-consistency, with a re-check shift below r0), has a plausible local geometry
(scale within 15 % of the flying-height prior, anisotropy <= 10 %, shear <= 5 deg, not mirrored), no other
distinct candidate also passes (ambiguity), and the mirrored null candidate does not pass. Everything else is
reported as FAILED with the reason; its best-effort chip goes to chips_failed/ so it cannot be mistaken for a
result. The NFA threshold was fixed before the null runs and checked against them: every tree's wrong candidates,
displaced-transform nulls (`nulls`) and decoys in which each frame is registered to another tree's reference
(`decoys`). The self-consistency requirement was added after the first full run showed one success (NSW0003)
falling to log10 NFA -1.6 when re-scored at its own corrected transform; it can only remove successes.

Also recorded, as diagnostics only: an independent Fourier-Mellin (log-polar phase correlation) estimate of heading
and scale (`fourier_mellin`; verified on synthetic rotations, unreliable on real 1990s-vs-2010s pairs), the index
frame-centre error (from the 2.5 km ECC transform), and the expected radial lean of a 20 m crown in the frame
(h * r / H), which the orthophoto reference does not share.

Run:  python -m treespec.p9_film_geo_area run [--only ID ...] [--workers N]   (output/prompt9_film_pilot/area/)
      python -m treespec.p9_film_geo_area nulls                                (displaced-transform nulls)
      python -m treespec.p9_film_geo_area decoys                               (wrong-reference nulls)
      python -m treespec.p9_film_geo_area report                               (summary + contact sheet)
"""
from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

WORK = Path("/scratch/xe2/jb5097/tree-species-full-nora/p9_film")
MANIFEST = Path("output/prompt9_film_pilot/tables/pilot_manifest.csv")
OUT = Path("output/prompt9_film_pilot/area")

REF_HALF_M = 1250.0          # the 2.5 km reference, 1 m/px, tree at the centre
SEARCH_R_M = 2500.0          # stage-1 translation search radius around the rough-transform prediction
COARSE_C = 16.0              # stage-1 pixel size (m)
COARSE_DTHETA = 3.0
COARSE_SCALES = (0.90, 0.95, 1.00, 1.05, 1.10)
REFINE_C = 6.0
N_CANDIDATES = 3
CHIP_HALF_M = 75.0
CROP_BELOW_M = 2.5          # film levels finer than this are computed on a window around the tree only
CROP_HALF_M = 1100.0
CHIP_MPP = 0.5

cv2.setNumThreads(1)


# ------------------------------------------------------------------ small affine helpers
def h3(M):
    """2x3 -> 3x3 homogeneous."""
    return np.vstack([np.asarray(M, float), [0.0, 0.0, 1.0]])


def apply(M, pts):
    pts = np.atleast_2d(np.asarray(pts, float))
    return pts @ np.asarray(M, float)[:2, :2].T + np.asarray(M, float)[:2, 2]


def grid_to_ground(n, c):
    """Pixel-centre grid of n x n cells of size c metres, centred on the tree -> ground (E, N)."""
    h = (n - 1) / 2.0
    return np.array([[c, 0.0, -h * c], [0.0, -c, h * c], [0, 0, 1.0]])


def film_level(f):
    """Full-resolution film px -> px of the film resized by 1/f with INTER_AREA."""
    return np.array([[1 / f, 0, 0.5 / f - 0.5], [0, 1 / f, 0.5 / f - 0.5], [0, 0, 1.0]])


def affine_params(A, g):
    """Decompose the 2x2 part of ground->film A into heading (deg), scale factor vs prior gsd g, anisotropy,
    shear (deg) and parity."""
    L = np.asarray(A, float)[:2, :2] * g            # ~ rotation * diag(1, -1) for a north-up, unmirrored frame
    L = L @ np.diag([1.0, -1.0])                    # undo the N-up / v-down flip -> pure rotation*scale
    det = np.linalg.det(L)
    u, s, vt = np.linalg.svd(L)
    Rm = u @ vt
    theta = math.degrees(math.atan2(Rm[1, 0], Rm[0, 0])) % 360
    sx, sy = np.linalg.norm(L[:, 0]), np.linalg.norm(L[:, 1])
    cosang = abs(float(L[:, 0] @ L[:, 1])) / (sx * sy)
    return {"heading_deg": theta, "scale_vs_prior": 1.0 / math.sqrt(abs(det)),   # >1 = ground px bigger than g
            "anisotropy": s[0] / s[1] - 1.0, "shear_deg": 90 - math.degrees(math.acos(min(1.0, cosang))),
            "parity": "normal" if det > 0 else "mirrored"}


# ------------------------------------------------------------------ inputs
def read_scan(path):
    """Full-resolution scan -> (luminance float32 0-255, RGB uint8). 12-bit JPEGs need GDAL (rasterio)."""
    import rasterio
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(path) as ds:
            a = ds.read()
    a = np.moveaxis(a, 0, 2)
    if a.dtype != np.uint8:
        lo, hi = np.percentile(a[::8, ::8], [0.5, 99.8])
        a = np.clip((a.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1), 0, 255).astype(np.uint8)
    if a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    lum = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]).astype(np.float32)
    return lum, a


def image_area(lum):
    """Exposed image area (x0, y0, x1, y1) in full-res px, from the dark film border (as in p9_film_inputs)."""
    f = 8
    a = lum[::f, ::f]
    H, W = a.shape
    col = np.median(a[int(0.2 * H):int(0.8 * H)], axis=0)
    row = np.median(a[:, int(0.2 * W):int(0.8 * W)], axis=1)

    def edges(p):
        thr = min(40.0, 0.5 * float(np.median(p)))
        idx = np.where(p > thr)[0]
        return (idx[0], idx[-1] + 1) if len(idx) else (0, len(p))

    x0, x1 = edges(col)
    y0, y1 = edges(row)
    return x0 * f, y0 * f, x1 * f, y1 * f


def read_ref(path):
    import rasterio
    with rasterio.open(path) as ds:
        a = np.moveaxis(ds.read(), 0, 2)
    lum = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]).astype(np.float32)
    return lum, a


# ------------------------------------------------------------------ features
def feature(img, sigma=1.0, norm_sigma=12.0, valid=None):
    """Locally normalised gradient magnitude, invariant to contrast polarity and absolute brightness (B/W or colour
    scans, haze, vignetting, crop phase). The local normaliser has a floor at the image's median gradient so that
    flat pasture noise is NOT amplified to the level of real structure (crowns, fences, roads, drainage); sqrt
    tempers the strongest edges. Zero outside `valid`."""
    g = cv2.GaussianBlur(img, (0, 0), sigma) if sigma > 0 else img
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    m = cv2.magnitude(gx, gy)
    if valid is not None:
        m = m * valid
        w = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), norm_sigma)
        loc = cv2.GaussianBlur(m, (0, 0), norm_sigma) / np.maximum(w, 1e-3)
        med = float(np.median(m[valid > 0])) if (valid > 0).any() else 1.0
    else:
        loc = cv2.GaussianBlur(m, (0, 0), norm_sigma)
        med = float(np.median(m))
    f = np.sqrt(m / (loc + FEAT_FLOOR * med + 1e-3))
    if valid is not None:
        f = f * valid
    return f.astype(np.float32)


FEAT_FLOOR = 1.0


class Film:
    """A scan with its image-area mask and a cache of resized luminance / feature levels."""

    def __init__(self, path, g):
        self.lum, self.rgb = read_scan(path)
        self.H, self.W = self.lum.shape
        self.area = image_area(self.lum)
        x0, y0, x1, y1 = self.area
        self.pp = np.array([(x0 + x1 - 1) / 2.0, (y0 + y1 - 1) / 2.0])
        m = int(0.025 * (x1 - x0))                      # exclude fiducials and the film edge
        self.valid = np.zeros(self.lum.shape, np.uint8)
        self.valid[y0 + m:y1 - m, x0 + m:x1 - m] = 1
        self.g = g
        self._lv = {}

    def level(self, c, centre=None):
        """(feature image, valid mask, M) for a nominal pixel size of c metres, where M (3x3) maps full-res film px
        to level px. Levels finer than CROP_BELOW_M are computed only on a +-CROP_HALF_M window around `centre`
        (full-res px): whole-frame full-resolution features are memory-bound and made 8 parallel workers ~10x
        slower than one."""
        f = max(1.0, c / self.g)
        if c <= CROP_BELOW_M and centre is not None:
            q = 64
            cx, cy = int(round(centre[0] / q)) * q, int(round(centre[1] / q)) * q
            half = int(CROP_HALF_M / self.g) + q
            x0, y0 = max(0, cx - half), max(0, cy - half)
            x1, y1 = min(self.W, cx + half), min(self.H, cy + half)
        else:
            x0, y0, x1, y1 = 0, 0, self.W, self.H
        key = (round(f, 3), x0, y0, x1, y1)
        if key not in self._lv:
            lum, val = self.lum[y0:y1, x0:x1], self.valid[y0:y1, x0:x1]
            size = (max(1, int(round((x1 - x0) / f))), max(1, int(round((y1 - y0) / f))))
            if f > 1:
                lum = cv2.resize(lum, size, interpolation=cv2.INTER_AREA)
                val = cv2.resize(val, size, interpolation=cv2.INTER_NEAREST)
            val = cv2.erode(val, np.ones((5, 5), np.uint8)).astype(np.float32)
            M = film_level(f) @ np.array([[1.0, 0, -x0], [0, 1.0, -y0], [0, 0, 1]])
            if len(self._lv) > 12:                         # bound the cache (crops follow the tree estimate)
                self._lv = {k: v for k, v in self._lv.items() if k[1:] == (0, 0, self.W, self.H)}
            self._lv[key] = (feature(lum, valid=val), val, M)
        return self._lv[key]


class Ref:
    def __init__(self, path):
        self.lum, self.rgb = read_ref(path)
        self.n = self.lum.shape[0]                       # 2500 px = 2500 m
        self._lv = {}

    def level(self, c, half_m=REF_HALF_M):
        """Reference feature image covering +-half_m around the tree at ~c m/px -> (feat, exact pixel size)."""
        key = (round(c, 3), half_m)
        if key not in self._lv:
            k = int(math.ceil(half_m))
            ctr = self.n // 2
            sub = self.lum[ctr - k:ctr + k, ctr - k:ctr + k]
            m = int(round(2 * k / c))
            img = cv2.resize(sub, (m, m), interpolation=cv2.INTER_AREA) if m != sub.shape[0] else sub
            self._lv[key] = (feature(img), 2 * k / m)
        return self._lv[key]


# ------------------------------------------------------------------ hypotheses
def rough_A(film, dx, dy, theta=0.0, s=1.0, parity=1, tE=0.0, tN=0.0):
    """Similarity ground(E,N)->film(u,v) for heading theta (deg), scale factor s, parity (+1 / -1) and a centre
    correction (tE, tN) (ground metres: the reference's tree sits at hypothesis-ground (tE, tN))."""
    g = film.g * s
    c, sn = math.cos(math.radians(theta)), math.sin(math.radians(theta))
    R = np.array([[c, -sn], [sn, c]])
    P = np.array([[parity / g, 0], [0, -1 / g]])
    L = R @ P
    t = film.pp + L @ np.array([dx + tE, dy + tN])
    return np.hstack([L, t[:, None]])


def warp_to_grid(film, A, n, c, level_c):
    """Resample the film feature (at nominal pixel level_c) onto an n x n ground grid of c m cells."""
    feat, val, Mf = film.level(level_c, centre=A[:, 2])
    M = Mf @ h3(A) @ grid_to_ground(n, c)
    w = cv2.warpAffine(feat, M[:2], (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    v = cv2.warpAffine(val, M[:2], (n, n), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return w, v


def subpix(res, x, y):
    """Quadratic sub-pixel peak."""
    H, W = res.shape
    ox = oy = 0.0
    if 0 < x < W - 1:
        a, b, cc = res[y, x - 1], res[y, x], res[y, x + 1]
        d = a - 2 * b + cc
        ox = 0.5 * (a - cc) / d if d < 0 else 0.0
    if 0 < y < H - 1:
        a, b, cc = res[y - 1, x], res[y, x], res[y + 1, x]
        d = a - 2 * b + cc
        oy = 0.5 * (a - cc) / d if d < 0 else 0.0
    return x + float(np.clip(ox, -0.5, 0.5)), y + float(np.clip(oy, -0.5, 0.5))


def lin(film, theta, s, parity):
    """2x2 ground(E,N) -> film(u,v) part for heading theta (deg), scale factor s and parity (+1 / -1)."""
    g = film.g * s
    c, sn = math.cos(math.radians(theta)), math.sin(math.radians(theta))
    return np.array([[c, -sn], [sn, c]]) @ np.array([[parity / g, 0], [0, -1 / g]])


def about_tree(film, u_tree, theta, s, parity):
    """Similarity with the tree at film position u_tree."""
    return np.hstack([lin(film, theta, s, parity), np.asarray(u_tree, float)[:, None]])


def match_A(film, ref, A, c, R_m, excl_m=250.0, min_cov=0.6):
    """Locate the 2.5 km reference (at ~c m/px) by NCC inside the film resampled under A onto a north-up ground
    grid (+-R_m search). Returns dict(score, second, dE, dN, coverage, A_new) where A_new(E,N) = A(E+dE, N+dN)
    puts the reference's tree on the matched film position. None if the film does not cover the window."""
    tf, c = ref.level(c)
    m = tf.shape[0]
    rpx = int(math.ceil(R_m / c))
    n = m + 2 * rpx
    w, v = warp_to_grid(film, A, n, c, c)
    if v.mean() < 0.2:
        return None
    res = cv2.matchTemplate(w, tf, cv2.TM_CCOEFF_NORMED)
    cov = cv2.boxFilter(v, -1, (m, m), normalize=True, borderType=cv2.BORDER_CONSTANT)
    h0 = m // 2
    cov = cov[h0:h0 + res.shape[0], h0:h0 + res.shape[1]]
    res = np.where(cov > min_cov, res, -1).astype(np.float32)
    yy, xx = np.mgrid[0:res.shape[0], 0:res.shape[1]]
    res[(xx - rpx) ** 2 + (yy - rpx) ** 2 > rpx ** 2] = -1
    _, mx, _, (x, y) = cv2.minMaxLoc(res)
    if mx <= -1:
        return None
    xs, ys = subpix(res, x, y)
    dE, dN = (xs - rpx) * c, -(ys - rpx) * c
    er = int(math.ceil(excl_m / c))
    r2 = res.copy()
    r2[max(0, y - er):y + er + 1, max(0, x - er):x + er + 1] = -1
    An = A.copy()
    An[:, 2] = apply(A, [dE, dN])[0]
    return {"score": float(mx), "second": float(r2.max()), "dE": dE, "dN": dN, "coverage": float(cov[y, x]),
            "A": An}


# ------------------------------------------------------------------ stage 1: exhaustive coarse search
def coarse_search(film, ref, dx, dy, c=COARSE_C, dtheta=COARSE_DTHETA, scales=COARSE_SCALES, R_m=SEARCH_R_M):
    rows = []
    for par in (1, -1):
        for s in scales:
            for th in np.arange(0.0, 360.0, dtheta):
                A0 = rough_A(film, dx, dy, th, s, par)
                o = match_A(film, ref, A0, c, R_m)
                if o is None:
                    continue
                u = o["A"][:, 2]
                rows.append({"theta": th, "s": s, "parity": par, "score": o["score"], "second": o["second"],
                             "coverage": o["coverage"], "u": u[0], "v": u[1],
                             "shift_m": math.hypot(o["dE"], o["dN"]) * s})
    return pd.DataFrame(rows)


def distinct(df, film, n, sep_m=300.0, sep_deg=20.0):
    """Top-n hypotheses that differ from each other in tree film position (> sep_m on the ground) or heading."""
    out = []
    for r in df.sort_values("score", ascending=False).itertuples():
        same = False
        for o in out:
            dpos = math.hypot(r.u - o.u, r.v - o.v) * film.g
            dth = abs((r.theta - o.theta + 180) % 360 - 180)
            if r.parity == o.parity and dpos < sep_m and dth < sep_deg:
                same = True
                break
        if not same:
            out.append(r)
        if len(out) >= n:
            break
    return out


# ------------------------------------------------------------------ stage 2: local refinement
def refine(film, ref, cand, c=REFINE_C, dth=(-3, -2, -1, 0, 1, 2, 3), ds=(0.96, 0.98, 1.0, 1.02, 1.04),
           R_m=60.0):
    best = None
    u0 = (cand.u, cand.v)
    for a in dth:
        for f in ds:
            th, s = (cand.theta + a) % 360, cand.s * f
            o = match_A(film, ref, about_tree(film, u0, th, s, cand.parity), c, R_m, excl_m=60.0)
            if o and (best is None or o["score"] > best["score"]):
                best = o | {"theta": th, "s": s}
    return best


# ------------------------------------------------------------------ stage 3: ECC, coarse to fine
ECC_LEVELS = ((4.0, 1250.0), (2.0, 600.0), (None, 300.0))     # (pixel m or None = film native, half-window m)


def ecc_level(film, ref, A, c, half_m, iters=300):
    tf, c = ref.level(c, half_m)
    n = tf.shape[0]
    w, v = warp_to_grid(film, A, n, c, c)
    if v.mean() < 0.5:
        return None, None, c, "film does not cover the window"
    W = np.eye(2, 3, dtype=np.float32)
    try:
        cc, W = cv2.findTransformECC(tf, w, W, cv2.MOTION_AFFINE,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-6),
                                     (v > 0).astype(np.uint8), 5)
    except cv2.error as e:
        return None, None, c, "ECC did not converge: " + str(e).strip().splitlines()[-1][:80]
    G = grid_to_ground(n, c)
    An = (h3(A) @ G @ h3(W) @ np.linalg.inv(G))[:2]
    return float(cc), An, c, ""


# ------------------------------------------------------------------ stage 4: tie points + consensus residual
TIE_PATCH_M, TIE_SPAN_M, TIE_N_MAX, TIE_MIN_SEP_M, TIE_SEARCH_M = 80.0, 280.0, 49, 60.0, 16.0
TIE_MIN_NCC = 0.15          # loose on purpose: the consensus test below carries the burden of proof
TIE_BLUR_PX = 1.5           # extra smoothing of the tie-point features (1 m texture does not survive 15-20 years)
CONS_R_M = 3.0              # consensus radius floor; r0 = max(CONS_R_M, CONS_R_PX * film ground pixel)
CONS_R_PX = 2.0


def patch_sites(tf, c, span_m, n_max, min_sep_m, patch_m):
    """Tie-point patch centres (ground E, N) where the reference has 2-D structure: greedy local maxima of the
    smaller eigenvalue of the structure tensor over a patch-sized window (Foerstner-type interest windows), at
    least min_sep_m apart and within +-span_m of the tree. Patches on a single straight line (road, fence) have a
    small second eigenvalue and are avoided, because their shift along the line is undetermined."""
    fx = cv2.Sobel(tf, cv2.CV_32F, 1, 0, ksize=3)
    fy = cv2.Sobel(tf, cv2.CV_32F, 0, 1, ksize=3)
    sg = patch_m / c / 4
    jxx = cv2.GaussianBlur(fx * fx, (0, 0), sg)
    jyy = cv2.GaussianBlur(fy * fy, (0, 0), sg)
    jxy = cv2.GaussianBlur(fx * fy, (0, 0), sg)
    lmin = (jxx + jyy) / 2 - np.sqrt(((jxx - jyy) / 2) ** 2 + jxy ** 2)
    n = tf.shape[0]
    Gi = np.linalg.inv(grid_to_ground(n, c))
    x0, y0 = apply(Gi, [-span_m, span_m])[0]
    x1, y1 = apply(Gi, [span_m, -span_m])[0]
    x0, y0, x1, y1 = int(math.ceil(x0)), int(math.ceil(y0)), int(x1), int(y1)
    L = np.full_like(lmin, -1.0)
    L[y0:y1 + 1, x0:x1 + 1] = lmin[y0:y1 + 1, x0:x1 + 1]
    floor = 0.02 * float(L.max())
    sep = int(round(min_sep_m / c))
    G = grid_to_ground(n, c)
    out = []
    while len(out) < n_max:
        _, mx, _, (x, y) = cv2.minMaxLoc(L)
        if mx <= floor:
            break
        out.append(apply(G, [x, y])[0])
        L[max(0, y - sep):y + sep + 1, max(0, x - sep):x + sep + 1] = -1
    return out


def tie_points(film, ref, A, c):
    """Match reference patches (TIE_PATCH_M square, at up to TIE_N_MAX structure-rich sites within +-TIE_SPAN_M of
    the tree) to the film resampled under A on a ground grid of c m, by NCC within +-TIE_SEARCH_M. Returns a
    DataFrame with each patch centre (E, N), the matched shift (dE, dN) in ground metres, and match quality."""
    half = TIE_SPAN_M + TIE_PATCH_M / 2 + TIE_SEARCH_M + 4 * c
    tf0, c = ref.level(c, half)
    n = tf0.shape[0]
    w, v = warp_to_grid(film, A, n, c, c)
    tf = cv2.GaussianBlur(tf0, (0, 0), TIE_BLUR_PX) if TIE_BLUR_PX else tf0
    w = cv2.GaussianBlur(w, (0, 0), TIE_BLUR_PX) if TIE_BLUR_PX else w
    Gi = np.linalg.inv(grid_to_ground(n, c))
    p = int(round(TIE_PATCH_M / c)) // 2 * 2
    sr = int(math.ceil(TIE_SEARCH_M / c))
    rows = []
    for E, N in patch_sites(tf0, c, TIE_SPAN_M, TIE_N_MAX, TIE_MIN_SEP_M, TIE_PATCH_M):
        x, y = apply(Gi, [E, N])[0]
        x0, y0 = int(round(x)) - p // 2, int(round(y)) - p // 2
        t = tf[y0:y0 + p, x0:x0 + p]
        im = w[y0 - sr:y0 + p + sr, x0 - sr:x0 + p + sr]
        vv = v[y0 - sr:y0 + p + sr, x0 - sr:x0 + p + sr]
        r = {"E": E, "N": N, "ncc": np.nan, "dE": np.nan, "dN": np.nan, "texture": float(t.std()), "ok": False,
             "why": ""}
        if vv.size == 0 or vv.mean() < 0.95:
            rows.append(r | {"why": "outside film"})
            continue
        res = cv2.matchTemplate(im, t, cv2.TM_CCOEFF_NORMED)
        _, mx, _, (bx, by) = cv2.minMaxLoc(res)
        xs, ys = subpix(res, bx, by)
        r |= {"ncc": float(mx), "dE": (xs - sr) * c, "dN": -(ys - sr) * c}
        if bx in (0, res.shape[1] - 1) or by in (0, res.shape[0] - 1):
            r["why"] = "peak on search edge"
        elif mx < TIE_MIN_NCC:
            r["why"] = "weak peak"
        else:
            r["ok"] = True
        rows.append(r)
    return pd.DataFrame(rows, columns=["E", "N", "ncc", "dE", "dN", "texture", "ok", "why"]), c


def consensus(tp, r0, search_m, c):
    """Translation consensus of the accepted patch shifts, with an a-contrario significance.

    After ECC a correct alignment predicts that the patch shifts cluster at one common (near-zero) offset; a wrong
    one gives shifts spread over the search box. The consensus set is the largest group of shifts within r0 of
    their mean (seeded from every accepted patch, i.e. RANSAC with a 2-parameter model, exhaustively). Under the
    null each shift is uniform over the usable search box (side 2*(search_m - c)), so a given shift lands within
    r0 of a point with probability p0 = pi r0^2 / (2 (search_m - c))^2, and the number of false alarms is
    NFA = n * P[Binomial(n - 1, p0) >= k - 1]  (n accepted patches, k in the consensus, n seeds tried).
    It is evaluated on nested subsets (patches with NCC >= t, t in CONS_NCC_LEVELS) so that many weak patches in
    featureless paddock do not dilute a consensus among the good ones (as in ORSA, Moisan & Stival 2004); the
    smallest NFA is kept and multiplied by the number of subsets tried.
    Returns (inlier mask over tp, mean shift (dE, dN), inlier RMSE about the mean, leave-one-out RMSE, log10 NFA)."""
    best = None
    for t in CONS_NCC_LEVELS:
        sub = tp.ok.to_numpy() & (tp.ncc.to_numpy() >= t)
        r = _consensus_subset(tp, sub, r0, search_m, c)
        lnfa = r[4] + math.log10(len(CONS_NCC_LEVELS))      # Bonferroni over the nested subsets tried
        if best is None or lnfa < best[4]:
            best = (*r[:4], lnfa)
    return best


CONS_NCC_LEVELS = (0.15, 0.20, 0.25, 0.30, 0.35)


def _consensus_subset(tp, use, r0, search_m, c):
    from scipy.stats import binom
    mask = np.zeros(len(tp), bool)
    ok = np.where(use)[0]
    n = len(ok)
    if n < 2:
        return mask, np.zeros(2), np.nan, np.nan, math.log10(max(n, 1))
    S = tp[["dE", "dN"]].to_numpy()[ok]
    best = None
    for i in range(n):
        ctr = S[i]
        for _ in range(3):
            inl = np.hypot(*(S - ctr).T) <= r0
            ctr = S[inl].mean(axis=0)
        inl = np.hypot(*(S - ctr).T) <= r0
        k = int(inl.sum())
        if best is None or k > best[0] or (k == best[0] and np.hypot(*ctr) < np.hypot(*best[1])):
            best = (k, ctr, inl)
    k, ctr, inl = best
    mask[ok[inl]] = True
    d = S[inl] - ctr
    rmse = float(np.sqrt(np.mean(np.sum(d ** 2, axis=1))))
    loo = float(np.sqrt(np.mean([np.sum((S[inl][j] - np.delete(S[inl], j, 0).mean(0)) ** 2)
                                 for j in range(k)]))) if k >= 3 else np.nan
    p0 = min(1.0, math.pi * r0 ** 2 / (2 * max(search_m - c, r0)) ** 2)
    nfa = n * float(binom.sf(k - 2, n - 1, p0)) if k >= 2 else float(n)
    return mask, ctr, rmse, loo, math.log10(max(nfa, 1e-300))


# ------------------------------------------------------------------ one candidate, end to end
def solve_candidate(film, ref, cand):
    """Stages 2-4 for one coarse candidate. Returns a dict with the final A and the diagnostics."""
    out = {"cand_theta": cand.theta, "cand_s": cand.s, "cand_parity": cand.parity, "cand_score": cand.score}
    r = refine(film, ref, cand)
    if r is None:
        return out | {"fail": "refinement found no placement"}
    out |= {"refine_score": r["score"], "refine_second": r["second"]}
    A = r["A"]
    u_ref = A[:, 2].copy()
    for i, (c, half) in enumerate(ECC_LEVELS):
        c = c or max(1.0, film.g)
        cc, An, c, why = ecc_level(film, ref, A, c, half)
        if An is None:
            out[f"ecc{i + 1}_note"] = why          # keep the previous level; the tie points judge the result
            continue
        step = np.hypot(*(apply(An, [0, 0])[0] - apply(A, [0, 0])[0])) * film.g
        out |= {f"ecc{i + 1}_cc": cc, f"ecc{i + 1}_step_m": step, f"ecc{i + 1}_c": c}
        A = An
        if i == 0:
            out["A_global"] = A.copy()
    c_fine = max(1.0, film.g)
    tp, c_t = tie_points(film, ref, A, c_fine)
    r0 = max(CONS_R_M, CONS_R_PX * c_t)
    inl, shift, rmse, loo, lnfa = consensus(tp, r0, TIE_SEARCH_M, c_t)
    tp["inlier"] = inl
    k = int(inl.sum())
    out |= {"n_tie": int(len(tp)), "n_tie_ok": int(tp.ok.sum()), "n_inliers": k, "consensus_r_m": r0,
            "log10_nfa": lnfa, "resid_rmse_m": rmse, "resid_loo_rmse_m": loo,
            "tree_se_m": rmse / math.sqrt(k) if k >= 2 else np.nan, "tie_c": c_t,
            "tie_correction_at_tree_m": float(np.hypot(*shift))}
    if k >= 2:
        A = A.copy()                                # final ground -> film: ECC plus the consensus translation
        A[:, 2] = apply(A, shift)[0]
    # stage 4b, self-consistency: a correct registration is a fixed point of its own correction. Re-match the
    # patches at the corrected transform; the consensus must again be significant and sit at ~zero shift. These
    # re-matched tie points are the residual of the FINAL transform (RMS of the agreeing shifts about zero).
    tp2, _ = tie_points(film, ref, A, c_fine)
    inl2, shift2, _, _, lnfa2 = consensus(tp2, r0, TIE_SEARCH_M, c_t)
    tp2["inlier"] = inl2
    k2 = int(inl2.sum())
    d2 = tp2.loc[inl2, ["dE", "dN"]].to_numpy(float)
    rmse_f = float(np.sqrt(np.mean(np.sum(d2 ** 2, axis=1)))) if k2 else np.nan
    out |= {"n_tie_ok_final": int(tp2.ok.sum()), "n_inliers_final": k2, "log10_nfa_final": lnfa2,
            "resid_rmse_final_m": rmse_f, "tree_se_final_m": rmse_f / math.sqrt(k2) if k2 >= 2 else np.nan,
            "recheck_shift_m": float(np.hypot(*shift2)) if k2 else np.nan}
    tp = pd.concat([tp.assign(tie_pass=1), tp2.assign(tie_pass=2)], ignore_index=True)
    out |= affine_params(A, film.g)
    out |= {"u_tree": float(A[0, 2]), "v_tree": float(A[1, 2]), "g": film.g}
    out |= {"A": A, "tp": tp, "refine_move_m": float(np.hypot(*(A[:, 2] - u_ref)) * film.g)}
    try:                                            # independent heading / scale check (diagnostic only)
        fh, fs, fr = fourier_mellin(film, ref, A[:, 2])
        out |= {"fm_heading_deg": fh, "fm_scale": fs, "fm_response": fr,
                "fm_dheading_deg": abs((fh - out["heading_deg"] + 180) % 360 - 180),
                "fm_dscale": fs / out["scale_vs_prior"] - 1}
    except cv2.error:
        pass
    return out


# ------------------------------------------------------------------ verdict (failure detection)
# The decisive statistic is the a-contrario significance of the tie-point consensus (see `consensus`): a wrong
# alignment has no reason to make independent 80 m patches agree on one shift. The threshold is checked against
# null runs: the wrong (rank >= 1 and mirrored) candidates of every tree, displaced-transform nulls and decoy runs
# in which each frame is registered to another tree's reference (`decoys`). The geometric checks catch ECC runs
# that converged on a distorted warp. The inlier fraction is reported but not used: in richly textured scenes
# many patches changed between the 1990s and the 2010s and are (correctly) outliers.
MAX_LOG10_NFA = -2.0        # consensus must be significant at NFA <= 0.01
MIN_INLIERS = 5             # and have at least this many agreeing patches
MAX_SCALE_DEV = 0.15        # vs the photo scale at the tree from flying height and SRTM elevation
MAX_ANISO = 0.10            # terrain slope away from nadir legitimately gives a few % in a local affine
MAX_SHEAR_DEG = 5.0
MIN_ECC_CC = None           # not used: ECC correlation depends on landscape content more than on correctness


def checks(o):
    """List of failed checks for a solved candidate (empty = passes)."""
    if "fail" in o:
        return [o["fail"]]
    bad = []
    if not (o["log10_nfa"] <= MAX_LOG10_NFA):
        bad.append(f"tie-point consensus not significant ({o['n_inliers']}/{o['n_tie_ok']} agree, "
                   f"log10 NFA {o['log10_nfa']:.1f} > {MAX_LOG10_NFA:.0f})")
    elif not (o.get("log10_nfa_final", 0) <= MAX_LOG10_NFA):
        bad.append(f"not self-consistent: at the corrected transform only {o.get('n_inliers_final')}/"
                   f"{o.get('n_tie_ok_final')} agree (log10 NFA {o.get('log10_nfa_final', np.nan):.1f})")
    if min(o["n_inliers"], o.get("n_inliers_final", 0)) < MIN_INLIERS:
        bad.append(f"{min(o['n_inliers'], o.get('n_inliers_final', 0))} agreeing tie points < {MIN_INLIERS}")
    if o.get("recheck_shift_m", 0) > o.get("consensus_r_m", 3.0):
        bad.append(f"correction did not converge (re-check shift {o['recheck_shift_m']:.1f} m)")
    if abs(o["scale_vs_prior"] - 1) > MAX_SCALE_DEV:
        bad.append(f"scale {o['scale_vs_prior']:.2f} x prior")
    if o["anisotropy"] > MAX_ANISO:
        bad.append(f"anisotropy {o['anisotropy']:.3f}")
    if o["shear_deg"] > MAX_SHEAR_DEG:
        bad.append(f"shear {o['shear_deg']:.1f} deg")
    if o["parity"] != "normal":
        bad.append("mirrored solution")
    if MIN_ECC_CC is not None and not (o.get("ecc3_cc", 0) >= MIN_ECC_CC):
        bad.append(f"final ECC cc {o.get('ecc3_cc', np.nan):.2f} < {MIN_ECC_CC}")
    return bad


def same_solution(a, b, film, tol_m=30.0):
    return np.hypot(*(a["A"][:, 2] - b["A"][:, 2])) * film.g < tol_m


# ------------------------------------------------------------------ independent check: Fourier-Mellin
def _lp_spectrum(f):
    n = f.shape[0]
    win = cv2.createHanningWindow((n, n), cv2.CV_32F)
    F = np.fft.fftshift(np.abs(np.fft.fft2((f - f.mean()) * win)))
    fy = np.fft.fftshift(np.fft.fftfreq(n))
    X = np.cos(np.pi * fy)[:, None] * np.cos(np.pi * fy)[None, :]
    F = (F * (1 - X) * (2 - X)).astype(np.float32)          # high-pass emphasis
    F = np.log1p(F)
    lp = cv2.warpPolar(F, (n, n), (n / 2, n / 2), n / 2, cv2.WARP_POLAR_LOG | cv2.INTER_LINEAR)
    return lp, n / math.log(n / 2)


def fourier_mellin(film, ref, u_tree, half_m=600.0, c=2.0):
    """Heading and scale of the film around u_tree from log-polar phase correlation of FFT magnitudes, with no
    use of the NCC search. The film window is sampled in its native orientation at the prior scale. The 180 deg
    ambiguity of the magnitude spectrum is resolved by NCC of the two de-rotated windows. Returns
    (heading_deg, scale_vs_prior, response)."""
    tf, c = ref.level(c, half_m)
    n = tf.shape[0]
    A0 = about_tree(film, u_tree, 0.0, 1.0, 1)
    w, v = warp_to_grid(film, A0, n, c, c)
    lp_r, klog = _lp_spectrum(tf)
    lp_f, _ = _lp_spectrum(w)
    (dxs, dys), resp = cv2.phaseCorrelate(lp_r.astype(np.float64), lp_f.astype(np.float64))
    phi = dys * 360.0 / n                      # sign fixed by the synthetic test in the module notes
    scale = math.exp(dxs / klog)
    best = None
    for th in (phi % 360, (phi + 180) % 360):
        A = about_tree(film, u_tree, th, scale, 1)
        ww, _ = warp_to_grid(film, A, n, c, c)
        sc = float(cv2.matchTemplate(ww, tf, cv2.TM_CCOEFF_NORMED)[0, 0])
        if best is None or sc > best[2]:
            best = (th, scale, sc)
    return best[0], best[1], float(resp)


# ------------------------------------------------------------------ products
def resample(img, A, n, c, flags=cv2.INTER_CUBIC):
    """Any full-res film image (grey or RGB) -> n x n north-up ground grid of c m cells under A."""
    M = h3(A) @ grid_to_ground(n, c)
    return cv2.warpAffine(img, M[:2], (n, n), flags=flags | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=0)


def ref_crop(rgb, half_m, c):
    """Centre crop of a 1 m/px reference (+-half_m) resampled to c m/px."""
    k = int(round(half_m))
    ctr = rgb.shape[0] // 2
    sub = rgb[ctr - k:ctr + k, ctr - k:ctr + k]
    n = int(round(2 * half_m / c))
    return cv2.resize(sub, (n, n), interpolation=cv2.INTER_AREA if c >= 1 else cv2.INTER_CUBIC)


def stretch(a):
    a = a.astype(np.float32)
    lo, hi = np.percentile(a[a > 0] if (a > 0).any() else a, [1, 99])
    return np.clip((a - lo) / max(hi - lo, 1e-3) * 255, 0, 255).astype(np.uint8)


def write_chip(rgb, row, path):
    """GeoTIFF (EPSG:3857) with the same framing as the modern 0.5 m reference: 150 m square centred on the tree."""
    import rasterio
    from rasterio.transform import from_bounds
    b = [float(v) for v in str(row.ref_400m_0p5m_bbox_3857).split(",")]
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    hw = (b[2] - b[0]) / 2 * CHIP_HALF_M / 200.0
    n = rgb.shape[0]
    with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=3, dtype="uint8", crs="EPSG:3857",
                       transform=from_bounds(cx - hw, cy - hw, cx + hw, cy + hw, n, n), compress="deflate") as ds:
        ds.write(np.moveaxis(rgb, 2, 0))
        ds.update_tags(sample=row.name, source_frame=Path(row.frame_file).name, method="area-based (p9_film_geo_area)",
                       ground_m_per_px=CHIP_MPP)


def diagnostic(film, ref_rgb, o, row, title, path, status):
    """Four panels: film vs reference checkerboard (600 m), magenta/green edge composite (600 m), tie-point
    residual vectors, and 150 m chips (film | modern)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    A = o["A"]
    n, c = 600, 1.0
    fl = stretch(resample(film.lum, A, n, c, cv2.INTER_LINEAR))
    rl = stretch(cv2.cvtColor(ref_crop(ref_rgb, 300, 1.0), cv2.COLOR_RGB2GRAY))
    t = 60
    yy, xx = np.mgrid[0:n, 0:n]
    chk = np.where(((xx // t + yy // t) % 2) == 0, fl, rl)
    fe = stretch(feature(fl.astype(np.float32), 1.0))
    re_ = stretch(feature(rl.astype(np.float32), 1.0))
    comp = np.dstack([fe, re_, fe])
    fig, ax = plt.subplots(1, 4, figsize=(22, 6.2))
    ax[0].imshow(chk, cmap="gray")
    ax[0].set_title("checkerboard 600 m: film / modern (60 m tiles)")
    ax[1].imshow(comp)
    ax[1].set_title("edges: magenta = film, green = modern, white = both")
    for a in ax[:2]:
        a.plot(n / 2 - 0.5, n / 2 - 0.5, "o", mfc="none", mec="red", ms=16, mew=1.5)
    ax[2].imshow(rl, cmap="gray", extent=(-300, 300, -300, 300))
    tp = o.get("tp")
    if tp is not None and "tie_pass" in tp:
        tp = tp[tp.tie_pass == 2]                   # patches re-matched at the final transform
    if tp is not None and len(tp):
        k = 5.0
        for r in tp.itertuples():
            col = "lime" if r.inlier else ("orange" if r.ok else "red")
            if np.isfinite(r.dE):
                ax[2].arrow(r.E, r.N, k * r.dE, k * r.dN, color=col, width=2.5, head_width=10, length_includes_head=True)
            ax[2].plot(r.E, r.N, "s", mfc="none", mec=col, ms=5)
    ax[2].set_xlim(-300, 300)
    ax[2].set_ylim(-300, 300)
    ax[2].set_title(f"residual shifts at the FINAL transform x5 (green agree, orange disagree, red rejected)\n"
                    f"{o.get('n_inliers_final', 0)}/{o.get('n_tie_ok_final', 0)} agree, RMSE "
                    f"{o.get('resid_rmse_final_m', np.nan):.2f} m; log10 NFA {o.get('log10_nfa', np.nan):.1f} "
                    f"-> {o.get('log10_nfa_final', np.nan):.1f}", fontsize=10)
    chip = resample(film.rgb, A, int(2 * CHIP_HALF_M / CHIP_MPP), CHIP_MPP)
    modern = ref_crop(ref_rgb, CHIP_HALF_M, CHIP_MPP)
    both = np.hstack([stretch(chip) if chip.dtype != np.uint8 else chip, np.full((chip.shape[0], 6, 3), 255, np.uint8),
                      modern])
    ax[3].imshow(both)
    for x0 in (0, chip.shape[1] + 6):
        ax[3].plot(x0 + chip.shape[1] / 2 - 0.5, chip.shape[0] / 2 - 0.5, "+", color="red", ms=14, mew=1.2)
    ax[3].set_title("150 m chips: film (left) | modern (right)")
    for a in ax:
        a.set_xticks([]), a.set_yticks([])
    fig.suptitle(f"{title}   [{status}]", fontsize=12, color="black" if status.startswith("SUCCESS") else "firebrick")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return chip, modern


# ------------------------------------------------------------------ per tree
def load_manifest():
    return pd.read_csv(MANIFEST, dtype={"folder": str, "film": str, "image_name": str, "run": str,
                                        "frame": str}).set_index("sample_id")


def register(row, ref_path=None, outdir=OUT, tag="", write=True):
    """Full method B for one tree. ref_path overrides the reference (decoy runs). Returns the result dict."""
    t0 = time.perf_counter()
    sid = row.name
    film = Film(row.frame_file, float(row.gsd_height_m))
    ref = Ref(ref_path or row.ref_2500m_1m_path)
    dx, dy = float(row.tree_dx_east_m), float(row.tree_dy_north_m)
    u_rough = rough_A(film, dx, dy)[:, 2]
    df = coarse_search(film, ref, dx, dy)
    normal, mirrored = df[df.parity == 1], df[df.parity == -1]
    cands = distinct(normal, film, N_CANDIDATES)
    mir = distinct(mirrored, film, 1)
    res = {"sample_id": sid, "ref_used": Path(ref_path or row.ref_2500m_1m_path).name, "frame": Path(row.frame_file).name,
           "scale_den": int(row.scale_den), "year": int(row.year), "gsd_prior_m": film.g,
           "coarse_best": float(normal.score.max()), "coarse_best_mirrored": float(mirrored.score.max()),
           "coarse_second_distinct": float(cands[1].score) if len(cands) > 1 else np.nan}
    res["coarse_margin_vs_null"] = res["coarse_best"] / max(res["coarse_best_mirrored"], 1e-6)
    sols = []
    for k, cd in enumerate(cands + mir):
        o = solve_candidate(film, ref, cd)
        o["checks"] = checks(o)
        o["rank"] = k if cd.parity == 1 else "mirrored-null"
        sols.append(o)
    good = [o for o in sols if not o["checks"] and o["rank"] != "mirrored-null"]
    null_pass = any(not o["checks"] for o in sols if o["rank"] == "mirrored-null")
    distinct_good = []
    for o in sorted(good, key=lambda o: (max(o["log10_nfa"], o["log10_nfa_final"]), o["resid_rmse_m"])):
        if not any(same_solution(o, d, film) for d in distinct_good):
            distinct_good.append(o)
    reason = ""
    if distinct_good and len(distinct_good) == 1 and not null_pass:
        best, ok = distinct_good[0], True
    else:
        ok = False
        if len(distinct_good) > 1:
            reason = f"ambiguous: {len(distinct_good)} distinct candidate solutions pass all checks"
            best = distinct_good[0]
        elif null_pass:
            reason = "mirrored null hypothesis passed the checks (validation not discriminating on this frame)"
            best = distinct_good[0] if distinct_good else [o for o in sols if o["rank"] == "mirrored-null"][0]
        else:
            cand_sols = [o for o in sols if o["rank"] != "mirrored-null"]
            best = min(cand_sols, key=lambda o: (o.get("log10_nfa", 99), -o.get("ecc3_cc", -1)))
            reason = "; ".join(best["checks"])
    res |= {"success": ok, "failure_reason": reason, "chosen_candidate": best["rank"],
            "n_candidates_passing": len(good), "mirrored_null_passed": null_pass}
    for k in ("cand_theta", "cand_s", "cand_score", "refine_score", "ecc1_cc", "ecc2_cc", "ecc3_cc", "ecc1_step_m",
              "ecc2_step_m", "ecc3_step_m", "n_tie_ok", "n_inliers", "resid_rmse_m", "resid_loo_rmse_m",
              "log10_nfa", "consensus_r_m", "tree_se_m", "tie_correction_at_tree_m", "n_tie_ok_final",
              "n_inliers_final", "log10_nfa_final", "resid_rmse_final_m", "tree_se_final_m", "recheck_shift_m", "heading_deg", "scale_vs_prior", "anisotropy",
              "shear_deg", "parity", "refine_move_m", "tie_c", "fm_heading_deg", "fm_scale", "fm_response",
              "fm_dheading_deg", "fm_dscale", "ecc1_note", "ecc2_note", "ecc3_note"):
        res[k] = best.get(k, np.nan)
    if "A" in best:
        A = best["A"]
        u = A[:, 2]
        res |= {"tree_u_px": float(u[0]), "tree_v_px": float(u[1]),
                "offset_from_rough_m": float(np.hypot(*(u - u_rough)) * film.g),
                "offset_from_rough_px": float(np.hypot(*(u - u_rough)))}
        # where the principal point falls on the ground, vs where the index puts the frame centre
        Ag = best.get("A_global", A)                # 2.5 km transform; the local one is not extrapolated
        gpp = np.linalg.solve(Ag[:, :2], film.pp - Ag[:, 2])
        res["index_centre_error_m"] = float(np.hypot(gpp[0] + dx, gpp[1] + dy))
        res["index_centre_error_E_m"], res["index_centre_error_N_m"] = float(gpp[0] + dx), float(gpp[1] + dy)
        res["A_ground_to_film"] = json.dumps(np.round(A, 6).tolist())
        r_m = float(np.hypot(*(u - film.pp)) * film.g)      # tree distance from nadir on the ground (approx.)
        H = float(row.ahdz_m) - float(row.elev_m_srtm)
        res["tree_dist_from_nadir_m"] = r_m
        res["flying_height_agl_m"] = H
        res["crown_lean_m_per_20m_tree"] = 20.0 * r_m / H if H > 0 else np.nan
        gdir = np.linalg.solve(A[:, :2], u - film.pp)       # ground direction nadir -> tree
        res["crown_lean_azimuth_deg"] = float(math.degrees(math.atan2(gdir[0], gdir[1])) % 360)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    if write and "A" in best:
        status = "SUCCESS" if ok else "FAILED: " + reason[:110]
        sub = "chips" if ok else "chips_failed"
        (outdir / sub).mkdir(parents=True, exist_ok=True)
        (outdir / "diagnostics").mkdir(parents=True, exist_ok=True)
        title = (f"{sid}{tag}  {res['frame']}  {row.year} 1:{int(row.scale_den)}  | heading {res['heading_deg']:.1f}, "
                 f"scale {res['scale_vs_prior']:.3f}, index centre err {res['index_centre_error_m']:.0f} m")
        chip, modern = diagnostic(film, ref.rgb, best, row, title,
                                  outdir / "diagnostics" / f"{sid}{tag}_area_diag.png", status)
        from PIL import Image
        Image.fromarray(chip).save(outdir / sub / f"{sid}{tag}_film_{row.year}_150m_0p5m.png")
        Image.fromarray(modern).save(outdir / sub / f"{sid}{tag}_modern_150m_0p5m.png")
        write_chip(chip, row, outdir / sub / f"{sid}{tag}_film_{row.year}_150m_0p5m.tif")
        if "tp" in best:
            (outdir / "tiepoints").mkdir(parents=True, exist_ok=True)
            best["tp"].assign(sample_id=sid).to_csv(outdir / "tiepoints" / f"{sid}{tag}_tiepoints.csv", index=False)
    res["candidates"] = json.dumps([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()
                                     if k not in ("A", "tp", "A_global")} for o in sols], default=str)
    return res


def _run_one(args):
    sid, ref_path, tag, write = args
    row = load_manifest().loc[sid]
    try:
        return register(row, ref_path, tag=tag, write=write)
    except Exception as e:            # report, never hide
        import traceback
        return {"sample_id": sid, "success": False, "failure_reason": f"exception: {e!r}",
                "traceback": traceback.format_exc()[-800:], "ref_used": Path(ref_path or '').name}


def run(ids=None, workers=1):
    man = load_manifest()
    ids = ids or list(man.index)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(i, None, "", True) for i in ids]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as p:
            rows = p.map(_run_one, jobs, chunksize=1)
    else:
        rows = [_run_one(j) for j in jobs]
    df = pd.DataFrame(rows)
    f = OUT / "area_results.csv"
    if f.exists() and ids != list(man.index):
        old = pd.read_csv(f)
        df = pd.concat([old[~old.sample_id.isin(ids)], df], ignore_index=True)
    df.to_csv(f, index=False)
    return df


DECOY_SHIFTS = (7, 13)
LOCAL_NULL_SHIFTS_M = [(d * math.cos(math.radians(a)), d * math.sin(math.radians(a)))
                       for d in (60.0, 100.0) for a in (45, 135, 225, 315)]


def _local_nulls_one(sid):
    """Stage-4 consensus at the tree's final transform displaced by 60 m and 100 m in four directions (same
    landscape, wrong position): the significance must not pass here."""
    man = load_manifest()
    res = pd.read_csv(OUT / "area_results.csv").set_index("sample_id")
    row = man.loc[sid]
    if not isinstance(res.loc[sid, "A_ground_to_film"], str):
        return []
    A0 = np.array(json.loads(res.loc[sid, "A_ground_to_film"]))
    film = Film(row.frame_file, float(row.gsd_height_m))
    ref = Ref(row.ref_2500m_1m_path)
    out = []
    for dE, dN in [(0.0, 0.0)] + LOCAL_NULL_SHIFTS_M:
        A = A0.copy()
        A[:, 2] = apply(A0, [dE, dN])[0]
        tp, c_t = tie_points(film, ref, A, max(1.0, film.g))
        r0 = max(CONS_R_M, CONS_R_PX * c_t)
        inl, shift, rmse, loo, lnfa = consensus(tp, r0, TIE_SEARCH_M, c_t)
        out.append({"sample_id": sid, "displacement_m": round(math.hypot(dE, dN)), "dE": round(dE, 1),
                    "dN": round(dN, 1), "n_tie_ok": int(tp.ok.sum()), "n_inliers": int(inl.sum()),
                    "log10_nfa": lnfa, "resid_rmse_m": rmse,
                    "passes": bool(lnfa <= MAX_LOG10_NFA and inl.sum() >= MIN_INLIERS)})
    return out


def local_nulls(workers=1):
    ids = list(load_manifest().index)
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as p:
            rows = sum(p.map(_local_nulls_one, ids, chunksize=1), [])
    else:
        rows = sum([_local_nulls_one(i) for i in ids], [])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "area_local_nulls.csv", index=False)
    return df


def decoys(workers=1, shifts=DECOY_SHIFTS):
    """Null calibration: register each frame to the references of OTHER trees (tree i -> tree i+k). Every
    'success' here is a false acceptance."""
    man = load_manifest()
    ids = list(man.index)
    jobs = [(ids[i], man.loc[ids[(i + k) % len(ids)], "ref_2500m_1m_path"], f"__decoy_{ids[(i + k) % len(ids)]}",
             False) for k in shifts for i in range(len(ids))]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as p:
            rows = p.map(_run_one, jobs, chunksize=1)
    else:
        rows = [_run_one(j) for j in jobs]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "area_decoys.csv", index=False)
    return df


def mixture_residual(tp, search_m, c, iters=200):
    """Unbiased tie-point scatter: EM fit of pi * N(mu, sigma^2 I) + (1 - pi) * Uniform(search box) to the accepted
    patch shifts. The consensus RMSE is truncated by the consensus radius r0 (points spread evenly inside r0 have an
    RMS of r0 / sqrt(2)); this is not. Returns (sigma per axis m, 2-D RMSE = sigma * sqrt(2), pi, effective n,
    mu (dE, dN))."""
    S = tp.loc[tp.ok.astype(bool), ["dE", "dN"]].to_numpy(float)
    if len(S) < 3:
        return np.nan, np.nan, np.nan, np.nan, (np.nan, np.nan)
    side = 2 * max(search_m - c, 1.0)
    dens_u = 1.0 / side ** 2
    mu, sig, pi = np.median(S, axis=0), 1.5, 0.3
    for _ in range(iters):
        d2 = np.sum((S - mu) ** 2, axis=1)
        g = pi * np.exp(-d2 / (2 * sig ** 2)) / (2 * np.pi * sig ** 2)
        r = g / (g + (1 - pi) * dens_u)
        if r.sum() < 1e-6:
            return np.nan, np.nan, 0.0, 0.0, (np.nan, np.nan)
        mu = (r[:, None] * S).sum(0) / r.sum()
        sig = max(math.sqrt((r * np.sum((S - mu) ** 2, axis=1)).sum() / (2 * r.sum())), 0.05)
        pi = float(np.clip(r.mean(), 1e-3, 1 - 1e-3))
    return sig, sig * math.sqrt(2), pi, float(r.sum()), (float(mu[0]), float(mu[1]))


def augment_results():
    """Add the mixture-model residual (from the saved tie points) to area_results.csv."""
    f = OUT / "area_results.csv"
    res = pd.read_csv(f)
    cols = {k: [] for k in ("resid_sigma_mix_m", "resid_rmse_mix_m", "mix_weight", "mix_n_eff", "tree_se_mix_m")}
    for r in res.itertuples():
        tpf = OUT / "tiepoints" / f"{r.sample_id}_tiepoints.csv"
        if not tpf.exists():
            v = (np.nan,) * 4
        else:
            tp = pd.read_csv(tpf)
            if "tie_pass" in tp:
                tp = tp[tp.tie_pass == 2]
            v = mixture_residual(tp, TIE_SEARCH_M, float(r.tie_c))[:4]
        cols["resid_sigma_mix_m"].append(v[0])
        cols["resid_rmse_mix_m"].append(v[1])
        cols["mix_weight"].append(v[2])
        cols["mix_n_eff"].append(v[3])
        cols["tree_se_mix_m"].append(v[1] / math.sqrt(v[3]) if v[3] and v[3] > 1 else np.nan)
    for k, v in cols.items():
        res[k] = v
    res.to_csv(f, index=False)
    return res


def _eff_nfa(c):
    """The statistic the verdict uses: the weaker of the first-pass and self-consistency log10 NFA."""
    v = [c.get("log10_nfa"), c.get("log10_nfa_final")]
    v = [x for x in v if x is not None and np.isfinite(x)]
    return max(v) if v else np.nan


def null_table():
    """Every log10 NFA we have, labelled: the chosen candidate of each real run, and three kinds of null
    (wrong candidates of real runs, displaced transforms, decoy runs with another tree's reference)."""
    rows = []
    res = pd.read_csv(OUT / "area_results.csv")
    for r in res.itertuples():
        cands = json.loads(r.candidates)
        ch = [c for c in cands if str(c.get("rank")) == str(r.chosen_candidate)]
        for c in cands:
            if "log10_nfa" not in c:
                continue
            chosen = str(c.get("rank")) == str(r.chosen_candidate)
            dup = (not chosen and ch and "u_tree" in c and "u_tree" in ch[0] and
                   math.hypot(c["u_tree"] - ch[0]["u_tree"], c["v_tree"] - ch[0]["v_tree"]) * c["g"] < 30.0)
            if dup:
                continue                            # converged onto the chosen solution: not a null
            kind = ("real: chosen candidate" if chosen else
                    "null: mirrored candidate" if c.get("rank") == "mirrored-null" else "null: other candidates")
            rows.append({"kind": kind, "sample_id": r.sample_id, "log10_nfa": _eff_nfa(c),
                         "n_inliers": c.get("n_inliers"), "passes": not c.get("checks")})
    f = OUT / "area_local_nulls.csv"
    if f.exists():
        ln = pd.read_csv(f)
        ln = ln[ln.displacement_m > 0]
        rows += [{"kind": f"null: transform displaced {int(r.displacement_m)} m", "sample_id": r.sample_id,
                  "log10_nfa": r.log10_nfa, "n_inliers": r.n_inliers, "passes": bool(r.passes)} for r in ln.itertuples()]
    f = OUT / "area_decoys.csv"
    if f.exists():
        dd = pd.read_csv(f)
        for r in dd.itertuples():
            if not isinstance(getattr(r, "candidates", None), str):
                continue
            kept = []                               # distinct solutions only (duplicates are correlated nulls)
            for c in sorted(json.loads(r.candidates), key=lambda c: c.get("log10_nfa", 99)):
                if "log10_nfa" not in c or any("u_tree" in c and "u_tree" in k and math.hypot(
                        c["u_tree"] - k["u_tree"], c["v_tree"] - k["v_tree"]) * c["g"] < 30.0 for k in kept):
                    continue
                kept.append(c)
                rows.append({"kind": "null: decoy (other tree's reference)", "sample_id": r.sample_id,
                             "log10_nfa": _eff_nfa(c), "n_inliers": c.get("n_inliers"),
                             "passes": not c.get("checks")})
    return pd.DataFrame(rows)


def report():
    """Summary printout; null calibration table and chart; contact sheet of every tree's film | modern chip pair."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    res = augment_results()
    vf = OUT / "area_visual_check.csv"
    if vf.exists():                                 # the analyst's visual check of every diagnostic, per row
        vc = pd.read_csv(vf)
        res = res.drop(columns=[c for c in ("visual_alignment", "visual_evidence", "caution") if c in res])
        res = res.merge(vc, on="sample_id", how="left")
        res["caution"] = np.where(
            res.success & ~res.visual_alignment.fillna("").str.startswith("correct"),
            "SUCCESS BUT TREE-SCALE ALIGNMENT NOT CONFIRMED BY EYE (landscape features coincide) - check before use",
            np.where(~res.success & res.visual_alignment.fillna("").str.startswith("correct"),
                     "FAILED BUT LOOKS CORRECT BY EYE (conservative false negative)", ""))
        res.to_csv(OUT / "area_results.csv", index=False)
    man = load_manifest()
    res = res.merge(man[["landscape", "species", "road_ctx"]], left_on="sample_id", right_index=True, how="left")
    ok = res[res.success]
    print(f"mixture-model tie-point scatter (successes): sigma/axis median {ok.resid_sigma_mix_m.median():.2f} m, "
          f"2-D RMSE median {ok.resid_rmse_mix_m.median():.2f} m, tree s.e. median {ok.tree_se_mix_m.median():.2f} m")
    print(f"final-transform residual (successes): median RMSE {ok.resid_rmse_final_m.median():.2f} m, "
          f"range {ok.resid_rmse_final_m.min():.2f}-{ok.resid_rmse_final_m.max():.2f} m")
    print(f"success {len(ok)}/{len(res)}; median residual {ok.resid_rmse_m.median():.2f} m "
          f"(LOO {ok.resid_loo_rmse_m.median():.2f} m, tree s.e. {ok.tree_se_m.median():.2f} m); median agreeing "
          f"patches {ok.n_inliers.median():.0f}; median seconds {res.seconds.median():.1f}")
    print("by landscape:", res.groupby("landscape").success.agg(["sum", "count"]).to_dict("index"))
    print("by scale:", res.groupby("scale_den").success.agg(["sum", "count"]).to_dict("index"))
    print("index centre error (m), all solved:", res.index_centre_error_m.describe().round(0).to_dict())
    print("heading (deg), all solved:", res.heading_deg.round(1).tolist())

    nt = null_table()
    nt.to_csv(OUT / "area_null_calibration.csv", index=False)
    summ = nt.groupby("kind").agg(n=("log10_nfa", "size"), passes=("passes", "sum"),
                                  min_log10_nfa=("log10_nfa", "min"), median_log10_nfa=("log10_nfa", "median"))
    for t in (-2.0, -1.0):
        summ[f"n_at_or_below_{t:g}"] = nt.groupby("kind").log10_nfa.apply(lambda v: int((v <= t).sum()))
    print(summ.round(2).to_string())
    kinds = [k for k in ["real: chosen candidate", "null: other candidates", "null: mirrored candidate",
                         "null: transform displaced 60 m", "null: transform displaced 100 m",
                         "null: decoy (other tree's reference)"] if k in set(nt.kind)]
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(kinds) + 1.4))
    rng = np.random.default_rng(0)
    for i, k in enumerate(kinds):
        v = nt[nt.kind == k].log10_nfa.clip(lower=-12).to_numpy()
        real = k.startswith("real")
        ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=26, marker="o" if real else "x",
                   color="#2a78d6" if real else "#eb6834", linewidths=1.2, zorder=3)
    ax.axvline(MAX_LOG10_NFA, color="#555555", lw=1.2, ls="--", zorder=2)
    ax.text(MAX_LOG10_NFA - 0.15, -0.55, f"success threshold: log10 NFA <= {MAX_LOG10_NFA:g}",
            ha="right", va="center", fontsize=8.5, color="#333333")
    ax.set_yticks(range(len(kinds)))
    ax.set_yticklabels([f"{k}  (n={int((nt.kind == k).sum())})" for k in kinds], fontsize=9)
    ax.set_ylim(len(kinds) - 0.5, -0.8)
    ax.set_xlabel("log10 NFA of the tie-point consensus (lower = more significant; clipped at -12)")
    ax.grid(axis="x", color="#e6e6e6", lw=0.8, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("Method B failure detection: real solutions vs null runs\n", fontsize=11, loc="left")
    ax.text(0, 1.015, "candidates: weaker of first pass and self-consistency re-check; displaced-transform nulls: "
            "first pass only", transform=ax.transAxes, fontsize=8, color="#555555", va="bottom")
    fig.tight_layout()
    fig.savefig(OUT / "area_nfa_calibration.png", dpi=110)
    plt.close(fig)

    n = len(res)
    cols = 4
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5.2, rows * 2.95))
    for ax, r in zip(axes.ravel(), res.sort_values(["success", "sample_id"], ascending=[False, True]).itertuples()):
        sub = "chips" if r.success else "chips_failed"
        fp = OUT / sub / f"{r.sample_id}_film_{r.year}_150m_0p5m.png"
        mp = OUT / sub / f"{r.sample_id}_modern_150m_0p5m.png"
        if fp.exists() and mp.exists():
            a, b = np.asarray(Image.open(fp)), np.asarray(Image.open(mp))
            ax.imshow(np.hstack([a, np.full((a.shape[0], 6, 3), 255, np.uint8), b]))
            for x0 in (0, a.shape[1] + 6):
                ax.plot(x0 + a.shape[1] / 2 - 0.5, a.shape[0] / 2 - 0.5, "+", color="red", ms=10, mew=1)
        lab = (f"{r.sample_id} {r.year} 1:{r.scale_den} {r.landscape}\n"
               + (f"OK  {r.n_inliers_final:.0f}/{r.n_tie_ok_final:.0f} agree, {r.resid_rmse_final_m:.1f} m, "
                  f"NFA 1e{max(r.log10_nfa, r.log10_nfa_final):.0f}"
                  if r.success else f"FAILED: {str(r.failure_reason)[:46]}"))
        ax.set_title(lab, fontsize=8, color="black" if r.success else "firebrick")
        ax.set_xticks([]), ax.set_yticks([])
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Method B (area-based): 150 m film chip (left, 1993-99) | modern NSW orthophoto (right); "
                 "red + = sequenced tree", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(OUT / "area_chips_contact.jpg", dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "decoys", "nulls", "report", "all"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    if a.cmd in ("run", "all"):
        d = run(a.only, a.workers)
        print(d[["sample_id", "success", "n_inliers", "resid_rmse_m", "offset_from_rough_m", "index_centre_error_m",
                 "heading_deg", "scale_vs_prior", "seconds", "failure_reason"]].round(2).to_string())
    if a.cmd in ("decoys", "all"):
        d = decoys(a.workers)
        print(d[["sample_id", "ref_used", "success", "n_inliers", "resid_rmse_m", "failure_reason"]].to_string())
    if a.cmd in ("nulls", "all"):
        d = local_nulls(a.workers)
        print(d.groupby(d.displacement_m > 0).agg(n=("passes", "size"), passes=("passes", "sum"),
                                                  best_log10_nfa=("log10_nfa", "min")).to_string())
    if a.cmd in ("report", "all"):
        report()


if __name__ == "__main__":
    main()
