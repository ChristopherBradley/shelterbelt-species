"""Method A for the NSW film-frame pilot: georeference each historical frame at the tree by FEATURE MATCHING
against the modern NSW aerial, then cut a north-up 150 x 150 m film chip on the tree.

    python -m treespec.p9_film_geo_features run [--sample ID ...]   # register trees (per-tree JSON)
    python -m treespec.p9_film_geo_features collect                  # results CSV + contact / QA sheets

Inputs are the pilot set built by p9_film_inputs (tables/pilot_manifest.csv): one raw scan per tree
($WORK/frames) and a 2.5 km x 2.5 km, 1 m/px reference GeoTIFF (EPSG:3857) centred on the tree ($WORK/ref).

COORDINATES. Everything is carried in "ground" metres (E, N) relative to the tree. The reference and the
output chips are Web Mercator grids whose pixel is 1 m (0.5 m for chips) on the ground at the tree's latitude,
so ground (E, N) = (mercator offset) * cos(lat). Scan pixels use OpenCV convention (pixel centres at integers).

1. ROUGH TRANSFORM (index only). The frame centre (point_x, point_y) is put at the centre of the exposed 23 cm
   image area of the scan (the principal point, to within the fiducial accuracy). The scale is the photo scale at
   the tree from the index's flying height (gsd_height_m in the manifest). `rotation` is blank on every pilot
   record, so the HEADING IS UNKNOWN. With frame "up" pointing to azimuth theta (clockwise from north):
       [u, v] = (1/gsd) * M(theta) @ [E, N]      M(theta) = [[cos, -sin], [-sin, -cos]]   (M is its own inverse)
   u to the right, v down; a mirrored scan would have u -> -u. North-up is theta = 0. The scans are NOT mirrored
   (the data-strip lettering reads correctly after a pure rotation; checked on 4294_06_161), but mirror hypotheses
   are still tried as a fallback. Sign convention verified on J358 and Gund16 (theta = 0 found, see the pilot
   notes): the tree's scan position predicted this way lands within ~200 m of the true one.

2. COARSE (orientation + position), 2 m/px. For each heading hypothesis (0/90/180/270) the scan is resampled to
   a NORTH-UP 4 km x 4 km window at 2 m/px around the predicted tree position, so under the right hypothesis the
   film -> reference map is close to a pure translation. SIFT (RootSIFT) and AKAZE keypoints (30k strongest each)
   on high-passed + CLAHE greyscale of both images; the top-3 matches of every film keypoint (FLANN / Hamming) are
   kept if their keypoint rotation (+-30 deg) and scale (+-0.6 octave) agree with a north-up window. Descriptor
   matching alone is too weak across 15-25 years (a ratio test keeps ~50 of 30k SIFT keypoints), so the geometry is
   found by VOTING: for a grid of residual rotations (+-12 deg, 1.5 deg steps) and scales (0.91-1.09) every pooled
   tentative pair votes for its translation (16 m bins, <= 1.5 km); the best cell seeds a RANSAC similarity which
   is then VERIFIED against all tentative matches (6 m). `verified` = distinct film keypoints consistent with it.
   A hypothesis wins only if verified >= COARSE_MIN and >= COARSE_MARGIN x the runner-up; wrong headings score 3-9
   (random consensus), right ones 37-897 in the pilot. The rotation / scale limits are what stop a wrong heading
   from matching the right ground when windows overlap (tree near the frame centre).
   Fallbacks: (a) the same search over the WHOLE frame at 3 m/px with the window centred on the frame centre and
   shifts up to 0.75 of the footprint (the index centre can be a whole frame out: 4353_11_048 was 2.07 km off);
   (b) 45-degree headings and mirrored scans. Pilot: all 20 frames are north-up to within 5 degrees (recovered
   headings 355-4 deg), none mirrored, and one needed the whole-frame search.
   (Development note: a Lowe-style per-keypoint Hough vote on SIFT alone was tried first; extrapolating each
   keypoint's noisy orientation to the window centre smeared the true cell over ~175 m and 4 of the first 6 trees
   failed the coarse stage.)

3. FINE (coarse-to-fine, guided), at about the film's own resolution (grid = film GSD clipped to 1.0-1.5 m).
   The scan is resampled north-up through the current transform and matched to the reference crop with GUIDED
   matching: each keypoint may only match reference keypoints within a search radius R of the same place (ratio
   test 0.85 among those, one-to-one), then a RANSAC affine (3 m threshold) updates the scan -> ground transform.
   Schedule: +-800 m window R = 60 m, +-800 m R = 40 m, then +-400 m round the tree R = 40 m (relief displacement
   makes one affine wrong over kilometres: at 1:50,000, 100 m of relief 3 km from nadir moves the image ~40 m).
   CHANCE CONTROL. With guided matching a random tentative match lands inside the 3 m inlier disc with probability
   (3 / R)^2, so a pass is only accepted if inliers >= 5x the chance count n_tentative * (3 / R)^2 (purity >= 0.8)
   and >= FINE_MIN (LOCAL_MIN for the +-400 m pass). R is kept >= 13x the threshold for this reason: an earlier
   version refined with R = 5-15 m, where 4-36 % of random matches count as inliers, and its inlier counts and
   residuals were largely self-fulfilling (it converged confidently to two different answers 26 m apart on MON0139).
   The chain runs TWICE from the coarse solution, once with SIFT (RootSIFT, float descriptor) and once with AKAZE
   (binary MLDB descriptor); the final transform is then fitted on the POOLED SIFT + AKAZE matches (+-800 m R 40,
   then +-400 m R 40), started from the stronger chain; the tree is located with the last significant pass.

4. SELF-CHECKS (all in ground metres, on the pass that located the tree):
     inlier_rmse_m    RMS of RANSAC-inlier residuals (truncated by construction at the 3 m RANSAC threshold)
     cv_rmse_m        leave-one-out residual of the least-squares affine on the inliers (same truncation: residuals
                      spread evenly over the 3 m disc would give 2.12 m, so these two say little about accuracy)
     mixture_rmse_m   RMSE of the tight (true-match) component of a tight Gaussian + broad Gaussian + uniform
                      mixture fitted (EM) to the residuals of ALL tentative matches of the final pass: not truncated by
                      the threshold (mixture_broad_* = near-miss matches and unmodelled local distortion)
     tree_sd_m        bootstrap (200) SD of the tree's position under the fitted affine
     quadrants        how many of the 4 quadrants around the tree (within 250 m) hold inliers
     inlier_purity    1 - chance inliers / inliers
     sift_vs_akaze_m  distance between the tree positions given by the independent SIFT and AKAZE chains: the
                      one check that is not conditioned on the inlier selection, hence the main failure detector
   success requires all of: coarse heading found and unambiguous; a significant pooled solution; BOTH detectors
   significant and agreeing within MAX_AKAZE_M at the tree; cv_rmse_m <= MAX_CV_M; tree_sd_m <= MAX_TREE_SD_M;
   inliers in >= 3 quadrants. The thresholds were fixed before the full run from the application (a 150 m chip must
   be centred on the right crown: crowns are ~10-20 m apart in open woodland), not tuned to the pilot outcome.

5. OUTPUTS (output/prompt9_film_pilot/features/):
     results.csv                       one row per tree (visual_check / visual_note merged from visual_qa.csv)
     visual_qa.csv                     the author's verdict from the anaglyph / checkerboard panels (not ground truth)
     chips/{id}_film_{year}.png|tif    150 x 150 m, 0.5 m/px, north up, EPSG:3857 grid identical to the modern chip
                                       (PNG display-stretched, GeoTIFF scan radiometry); *_FAILED.* = the transform of
                                       a tree that failed the self-checks, kept for inspection only -- do not use
     chips/{id}_modern.png             the same window from the reference (0.5 m/px product)
     diagnostics/{id}_diag.jpg         1.6 km checkerboard, inliers, 300 m checkerboard, 300 m anaglyph, chips
     per_tree/{id}.json                everything computed for the tree, incl. A_scan_to_ground (2x3: full-res scan
                                       px -> ground E, N metres relative to the tree)
     film_chips_contact.jpg            all trees: film chip | modern chip, with the verdict
     anaglyph_qa_sheet.jpg             the 300 m anaglyph of every tree on one sheet

   CAVEAT. The design was iterated on these same 20 trees (coarse voting, chance control and pooled detectors were
   each added after a failure seen here), so the success rate is an in-sample figure; the thresholds themselves
   were set from first principles and not moved to change a tree's outcome.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import traceback
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

WORK = Path("/scratch/xe2/jb5097/tree-species-full-nora/p9_film")
MANIFEST = Path("output/prompt9_film_pilot/tables/pilot_manifest.csv")
OUT = Path("output/prompt9_film_pilot/features")
R_EARTH = 6378137.0

COARSE_RES, COARSE_HALF = 2.0, 2000.0     # m/px, half-width (m) of the film window
REF_HALF = 1250.0                         # the reference GeoTIFF covers +-1250 m at 1 m/px
FINE_RES, FINE_HALF, LOCAL_HALF = 1.0, 800.0, 400.0     # FINE_HALF is also the diagnostic window
CHIP_HALF, CHIP_RES = 75.0, 0.5
RATIO_FINE = 0.85                         # ratio test among the guided candidates
RANSAC_M = 3.0                            # RANSAC inlier threshold on the ground (m)
COARSE_K, COARSE_VERIFY_M = 3, 6.0         # top-k matches per keypoint; verification radius (m)
COARSE_NKP = 30000                         # keypoints kept per detector (strongest response)
WIDE_RES = 3.0                             # whole-frame fallback search grid (m/px)
FILM_FORMAT_M = 0.23                       # 23 cm film format
VOTE_BIN, VOTE_TMAX = 16.0, 1500.0          # translation vote: bin (m), max shift from the index prediction (m)
VOTE_ROTS = np.arange(-12.0, 12.01, 1.5)    # residual rotation about the hypothesised heading (deg)
VOTE_SCALES = (0.91, 0.94, 0.97, 1.0, 1.03, 1.06, 1.09)   # residual scale about the index photo scale
COARSE_MIN, COARSE_MARGIN = 12, 2.5
FINE_SCHEDULE = ((800.0, 60.0), (800.0, 40.0), (400.0, 40.0))   # (half-window m, guided search radius m)
FINE_RES_MAX = 1.5                        # fine matching grid = film GSD clipped to [FINE_RES, FINE_RES_MAX] m
FINE_MIN, LOCAL_MIN = 20, 15
MIN_PURITY = 0.8                          # inliers must be >= 5x what chance gives: n_tent * (RANSAC_M / radius)^2
MAX_CV_M, MAX_TREE_SD_M, MAX_AKAZE_M = 6.0, 3.0, 10.0
QUAD_R = 250.0
N_BOOT = 200

_CLAHE = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
_SIFT = cv2.SIFT_create(nfeatures=30000)
_AKAZE = cv2.AKAZE_create(threshold=0.0005)
TXT = {c: str for c in ("film", "folder", "run", "frame", "image_name", "sample_id", "rotation")}


# ------------------------------------------------------------------ small geometry helpers (3x3 affines)
def H(a):
    """2x3 -> 3x3."""
    return np.vstack([np.asarray(a, float), [0, 0, 1]])


def grid_to_ground(res, half):
    """OpenCV pixel (x, y) of a north-up grid of +-half metres at res m/px -> ground (E, N) rel. tree."""
    return H([[res, 0, -half + res / 2], [0, -res, half - res / 2]])


def apply(A, pts):
    pts = np.asarray(pts, float).reshape(-1, 2)
    return pts @ A[:2, :2].T + A[:2, 2]


def rough_affine(theta_deg, mirror, gsd, C, T):
    """Scan px -> ground (E, N) relative to the tree, from the index alone (see module docstring)."""
    t = math.radians(theta_deg)
    c, s = math.cos(t), math.sin(t)
    M = np.array([[c, -s], [-s, -c]])
    D = np.diag([-1.0, 1.0]) if mirror else np.eye(2)
    L = gsd * M @ D                      # ground = L (p - C) - T
    return H(np.hstack([L, (-L @ C - T)[:, None]]))


def heading_scale(A):
    """Heading (azimuth of scan 'up', deg) and ground metres per scan pixel implied by a scan -> ground affine."""
    up = A[:2, :2] @ np.array([0.0, -1.0])            # ground vector of one pixel towards the scan top
    heading = math.degrees(math.atan2(up[0], up[1])) % 360
    det = float(np.linalg.det(A[:2, :2]))             # < 0 for a normal scan (image y down, N up); > 0 if mirrored
    return heading, math.sqrt(abs(det)), det > 0


# ------------------------------------------------------------------ images
def read_scan(path):
    from treespec.p9_film_inputs import read_frame
    a, meta = read_frame(path)
    if a.dtype != np.uint8:                 # 12-bit JPEG scans come back as uint16 0-4095
        a = np.clip(a.astype(np.float32) / 16.0, 0, 255).astype(np.uint8)
    if a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    return a[:, :, :3]


def image_area(g):
    """Bounds of the exposed image area (black film border excluded) and a validity mask (fiducial notches,
    rounded corners and data strip excluded), both at full resolution."""
    f = 8
    s = g[::f, ::f].astype(np.float32)
    h, w = s.shape
    col = np.median(s[int(.2 * h):int(.8 * h)], 0)
    row = np.median(s[:, int(.2 * w):int(.8 * w)], 1)

    def edges(p):
        thr = min(40.0, 0.5 * float(np.median(p)))
        i = np.where(p > thr)[0]
        return i[0] * f, (i[-1] + 1) * f

    x0, x1 = edges(col)
    y0, y1 = edges(row)
    m = np.zeros_like(s, np.uint8)
    m[y0 // f:y1 // f, x0 // f:x1 // f] = 1
    m &= (cv2.medianBlur(s.astype(np.uint8), 5) > 12).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.erode(m, np.ones((7, 7), np.uint8))           # ~25 px at full resolution
    mask = cv2.resize(m, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
    return (x0, x1, y0, y1), mask


def to_grey(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def normalise(img, valid, res):
    """High-pass (remove haze / vignetting / illumination, sigma 100 m), robust contrast stretch, CLAHE."""
    f = img.astype(np.float32)
    v = (valid > 0).astype(np.float32)
    s = 100.0 / res
    k = max(1, int(s // 6))                       # blur at 1/k resolution (sigma >= 6 px there), then upsample
    size = (max(1, f.shape[1] // k), max(1, f.shape[0] // k))
    num = cv2.GaussianBlur(cv2.resize(f * v, size, interpolation=cv2.INTER_AREA), (0, 0), s / k)
    den = cv2.GaussianBlur(cv2.resize(v, size, interpolation=cv2.INTER_AREA), (0, 0), s / k)
    bg = cv2.resize(num / np.maximum(den, 1e-3), (f.shape[1], f.shape[0]), interpolation=cv2.INTER_LINEAR)
    hp = f - bg
    sd = float(hp[valid > 0].std()) if (valid > 0).any() else 1.0
    out = np.clip(128 + 40 * hp / (sd + 1e-6), 0, 255).astype(np.uint8)
    out[valid == 0] = 0
    return _CLAHE.apply(out)


def warp(src, A_scan2ground, gA, n, flags=cv2.INTER_LINEAR, border=0):
    """Resample a scan-space image onto the north-up grid gA (grid px -> ground)."""
    G = np.linalg.inv(A_scan2ground) @ gA          # grid px -> scan px
    return cv2.warpAffine(src, G[:2], (n, n), flags=flags | cv2.WARP_INVERSE_MAP, borderValue=border)


def downsample_scan(g, mask, factor):
    if factor >= 1:
        return g, mask, 1.0
    gd = cv2.resize(g, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    md = cv2.resize(mask, (gd.shape[1], gd.shape[0]), interpolation=cv2.INTER_NEAREST)
    return gd, md, factor


def scale_affine_for_downsample(A, factor):
    """A maps full-res scan px -> ground; return the map from downsampled px (x_d = (x+.5)f-.5)."""
    S = np.array([[1 / factor, 0, 0.5 / factor - 0.5], [0, 1 / factor, 0.5 / factor - 0.5], [0, 0, 1]])
    return A @ S


# ------------------------------------------------------------------ features
def sift(img, valid):
    k, d = _SIFT.detectAndCompute(img, (valid > 0).astype(np.uint8) * 255)
    if d is None or not len(k):
        return [], np.zeros((0, 128), np.float32)
    d = d / (d.sum(1, keepdims=True) + 1e-7)
    return k, np.sqrt(d).astype(np.float32)                 # RootSIFT


def akaze(img, valid):
    k, d = _AKAZE.detectAndCompute(img, (valid > 0).astype(np.uint8) * 255)
    if d is None:
        return [], np.zeros((0, 61), np.uint8)
    return k, d


def kp_xy(k):
    return np.float32([p.pt for p in k]).reshape(-1, 2)


def guided_match(k1, d1, k2, d2, radius, ratio, binary=False):
    """Match each keypoint of image 1 to keypoints of image 2 within `radius` px of the same position (the images
    are already roughly co-registered). Ratio test among those candidates; one-to-one on image 2."""
    if not len(k1) or not len(k2):
        return np.zeros((0, 2)), np.zeros((0, 2))
    P, Q = kp_xy(k1), kp_xy(k2)
    nb = cKDTree(Q).query_ball_point(P, radius)
    if binary:
        pop = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
    best = {}
    for i, js in enumerate(nb):
        if not js:
            continue
        js = np.asarray(js)
        if binary:
            dist = pop[np.bitwise_xor(d2[js], d1[i])].sum(1).astype(float)
        else:
            dist = np.sqrt(((d2[js] - d1[i]) ** 2).sum(1))
        o = np.argsort(dist)
        if len(o) > 1 and dist[o[0]] >= ratio * dist[o[1]]:
            continue
        j = int(js[o[0]])
        if j not in best or dist[o[0]] < best[j][1]:
            best[j] = (i, float(dist[o[0]]))
    if not best:
        return np.zeros((0, 2)), np.zeros((0, 2))
    ij = np.array([(v[0], j) for j, v in best.items()])
    return P[ij[:, 0]], Q[ij[:, 1]]


def fit_affine_ls(P, Q):
    X = np.hstack([P, np.ones((len(P), 1))])
    B, *_ = np.linalg.lstsq(X, Q, rcond=None)
    return H(B.T)


def ransac_affine(P, Q, thr, partial=False):
    if len(P) < 4:
        return None, np.zeros(len(P), bool)
    fn = cv2.estimateAffinePartial2D if partial else cv2.estimateAffine2D
    A, inl = fn(P.astype(np.float32), Q.astype(np.float32), method=cv2.RANSAC, ransacReprojThreshold=thr,
                maxIters=20000, confidence=0.9995, refineIters=20)
    if A is None:
        return None, np.zeros(len(P), bool)
    return H(A), inl.ravel().astype(bool)


# ------------------------------------------------------------------ stage 2: coarse
def translation_vote(Pg, Qg, tmax=VOTE_TMAX):
    """Pg: film keypoints in ground metres (window grid, i.e. relative to the predicted tree); Qg: their tentative
    reference matches (ground metres rel. tree). For each global rotation rho / scale s of a small grid, histogram
    the translation t = Q - s R(rho) P (VOTE_BIN m bins, |t| <= VOTE_TMAX) and keep the highest (smoothed) cell.
    Voting on the pair's own translation under a global rotation avoids extrapolating each keypoint's noisy SIFT
    orientation over kilometres (the classic per-keypoint Hough smeared the true cell over ~175 m)."""
    nb = int(2 * tmax / VOTE_BIN)
    best = {"peak": 0.0, "rho": 0.0, "scale": 1.0, "t": np.zeros(2), "bg_sd": np.nan}
    for rho in VOTE_ROTS:
        c, s = math.cos(math.radians(rho)), math.sin(math.radians(rho))
        R = np.array([[c, -s], [s, c]])
        for sc in VOTE_SCALES:
            t = Qg - sc * (Pg @ R.T)
            h, xe, ye = np.histogram2d(t[:, 0], t[:, 1], bins=nb, range=[[-tmax, tmax]] * 2)
            h = cv2.GaussianBlur(h.astype(np.float32), (0, 0), 0.8)
            k = np.unravel_index(int(np.argmax(h)), h.shape)
            if h[k] > best["peak"]:
                best = {"peak": float(h[k]), "rho": float(rho), "scale": float(sc), "bg_sd": float(h.std()),
                        "t": np.array([xe[k[0]] + VOTE_BIN / 2, ye[k[1]] + VOTE_BIN / 2]), "R": sc * R}
    return best


def top_kp(k, d, n=COARSE_NKP):
    if len(k) <= n:
        return k, d
    o = np.argsort([-p.response for p in k])[:n]
    return [k[i] for i in o], d[o]


def tentative(kw, dw, kr, dr, binary):
    """Top-k descriptor matches whose keypoint rotation (+-30 deg) and scale (+-0.6 octave) agree with a north-up
    window. Returns (film idx, ref idx)."""
    if not len(kw) or not len(kr):
        return np.zeros(0, int), np.zeros(0, int)
    if binary:
        mm = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(dw, dr, k=COARSE_K)
    else:
        mm = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=96)).knnMatch(dw, dr, k=COARSE_K)
    qi = np.array([m.queryIdx for x in mm for m in x], int)
    ti = np.array([m.trainIdx for x in mm for m in x], int)
    aw, sw = np.array([p.angle for p in kw]), np.array([p.size for p in kw])
    ar, sr = np.array([p.angle for p in kr]), np.array([p.size for p in kr])
    da = ((ar[ti] - aw[qi] + 180) % 360) - 180
    ls = np.log2(sr[ti] / sw[qi])
    keep = (np.abs(da) <= 30) & (np.abs(ls) <= 0.6)
    return qi[keep], ti[keep]


def coarse(g, mask, C, gsd, T, ref_g, hyps, res=COARSE_RES, half=COARSE_HALF, tmax=VOTE_TMAX):
    """Try each (theta, mirror) heading hypothesis; returns one dict per hypothesis, best first.
    Tentative pairs from SIFT (float) and AKAZE (binary) are pooled in the vote. The decision statistic is
    `verified`: the number of distinct film keypoints whose tentative match agrees with the fitted similarity to
    within COARSE_VERIFY_M."""
    f = gsd / res
    gd, md, fac = downsample_scan(g, mask, f)
    nr = int(round(2 * REF_HALF / res))
    rc = cv2.resize(ref_g, (nr, nr), interpolation=cv2.INTER_AREA)
    rv = np.ones_like(rc)
    rn = normalise(rc, rv, res)
    ref_feats = {"sift": sift(rn, rv), "akaze": top_kp(*akaze(rn, rv))}
    Bg = grid_to_ground(res, half)
    Br = grid_to_ground(res, REF_HALF)
    n = int(round(2 * half / res))
    out = []
    for theta, mirror in hyps:
        A0 = rough_affine(theta, mirror, gsd, C, T)
        Ad = scale_affine_for_downsample(A0, fac)
        win = warp(gd, Ad, Bg, n)
        val = cv2.erode(warp(md, Ad, Bg, n, flags=cv2.INTER_NEAREST), np.ones((9, 9), np.uint8))
        rec = {"theta": theta, "mirror": mirror, "n_kp": 0, "n_tentative": 0, "peak": 0.0, "verified": 0,
               "valid_frac": float((val > 0).mean())}
        if rec["valid_frac"] < 0.05:
            out.append(rec)
            continue
        wn = normalise(win, val, res)
        Pl, Ql, ids = [], [], []
        for det, (kr, dr) in ref_feats.items():
            kw, dw = sift(wn, val) if det == "sift" else top_kp(*akaze(wn, val))
            rec["n_kp"] += len(kw)
            qi, ti = tentative(kw, dw, kr, dr, binary=det == "akaze")
            Pl.append(apply(Bg, kp_xy(kw)[qi]) if len(qi) else np.zeros((0, 2)))
            Ql.append(apply(Br, kp_xy(kr)[ti]) if len(qi) else np.zeros((0, 2)))
            ids += [f"{det}{i}" for i in qi]
        Pg, Qg, qi = np.vstack(Pl), np.vstack(Ql), np.array(ids)
        rec["n_tentative"] = int(len(Pg))
        if len(Pg) < 10:
            out.append(rec)
            continue
        v = translation_vote(Pg, Qg, tmax)
        rec |= {"peak": v["peak"], "peak_z": v["peak"] / max(v["bg_sd"], 1e-6), "vote_rot_deg": v["rho"],
                "vote_scale": v["scale"], "vote_shift_E_m": v["t"][0], "vote_shift_N_m": v["t"][1]}
        near = np.hypot(*(Qg - Pg @ v["R"].T - v["t"]).T) < 2 * VOTE_BIN
        S, _ = ransac_affine(Pg[near], Qg[near], COARSE_VERIFY_M, partial=True)
        if S is None:
            out.append(rec)
            continue
        for _ in range(2):                                     # verify on ALL tentative matches, refit
            ver = np.hypot(*(apply(S, Pg) - Qg).T) < COARSE_VERIFY_M
            if ver.sum() < 4:
                break
            S2, _ = ransac_affine(Pg[ver], Qg[ver], COARSE_VERIFY_M, partial=True)
            if S2 is None:
                break
            S = S2
        ver = np.hypot(*(apply(S, Pg) - Qg).T) < COARSE_VERIFY_M
        rec["verified"] = int(len(set(qi[ver])))
        rec["rot_deg"] = math.degrees(math.atan2(S[1, 0], S[0, 0]))
        rec["scale"] = math.hypot(S[0, 0], S[1, 0])
        # S maps window ground -> reference ground; window ground = A0(scan px)
        rec["A"] = S @ A0
        out.append(rec)
    return sorted(out, key=lambda r: -r["verified"])


# ------------------------------------------------------------------ stage 3: fine
def ref_crop(ref_g, half, res):
    """The 1 m reference resampled onto the north-up grid of +-half m at res m/px (an exact crop at res = 1)."""
    n = int(round(2 * half / res))
    src = ref_g if res <= 1 else cv2.GaussianBlur(ref_g, (0, 0), 0.5 * res)
    G = np.linalg.inv(grid_to_ground(1.0, REF_HALF)) @ grid_to_ground(res, half)
    return cv2.warpAffine(src, G[:2], (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def fine_pass(g, mask, A, ref_g, half, res, radius_m, detector="sift"):
    """Resample the scan north-up through A over +-half m, match to the reference crop with guided matching,
    fit a RANSAC affine. Returns dict with updated A (scan px -> ground), inliers in ground metres, etc."""
    n = int(round(2 * half / res))
    gA = grid_to_ground(res, half)
    gsd_now = heading_scale(A)[1]
    src, msk = g, mask
    if gsd_now < res * 0.7:            # the scan is much finer than the grid: pre-filter to avoid aliasing
        fac = gsd_now / res
        src, msk, fac = downsample_scan(g, mask, fac)
        A = scale_affine_for_downsample(A, fac)
    else:
        fac = 1.0
    win = warp(src, A, gA, n)
    val = cv2.erode(warp(msk, A, gA, n, flags=cv2.INTER_NEAREST), np.ones((7, 7), np.uint8))
    ref = ref_crop(ref_g, half, res)
    rv = np.ones_like(ref)
    wn, rn = normalise(win, val, res), normalise(ref, rv, res)
    Ps, Qs, nk1, nk2 = [], [], 0, 0
    if detector in ("sift", "both"):
        k1, d1 = sift(wn, val)
        k2, d2 = sift(rn, rv)
        P, Q = guided_match(k1, d1, k2, d2, radius_m / res, RATIO_FINE)
        Ps.append(P), Qs.append(Q)
        nk1, nk2 = nk1 + len(k1), nk2 + len(k2)
    if detector in ("akaze", "both"):
        k1, d1 = akaze(wn, val)
        k2, d2 = akaze(rn, rv)
        P, Q = guided_match(k1, d1, k2, d2, radius_m / res, RATIO_FINE, binary=True)
        Ps.append(P), Qs.append(Q)
        nk1, nk2 = nk1 + len(k1), nk2 + len(k2)
    P, Q = np.vstack(Ps), np.vstack(Qs)
    rec = {"half": half, "res": res, "radius_m": radius_m, "detector": detector, "n_kp_film": nk1,
           "n_kp_ref": nk2, "n_tentative": len(P), "n_inliers": 0, "win": win, "val": val, "ref": ref}
    Pg, Qg = apply(gA, P), apply(gA, Q)           # ground metres (film-as-warped, reference)
    Aff, inl = ransac_affine(Pg, Qg, RANSAC_M)
    if Aff is None or inl.sum() < 6:
        return rec
    rec["n_inliers"] = int(inl.sum())
    rec["resid_all"] = apply(Aff, Pg) - Qg         # ALL tentative matches (inliers + outliers), ground metres
    Anew = Aff @ A                                 # scan px (possibly downsampled) -> ground
    if fac != 1.0:
        Anew = Anew @ np.linalg.inv(np.array([[1 / fac, 0, 0.5 / fac - 0.5], [0, 1 / fac, 0.5 / fac - 0.5], [0, 0, 1]]))
    # inliers in scan (full-res) px and in ground metres
    Pscan = apply(np.linalg.inv(A if fac == 1.0 else A), Pg[inl])
    if fac != 1.0:
        Pscan = (Pscan + 0.5) / fac - 0.5
    rec |= {"A": Anew, "Pscan": Pscan, "Qg": Qg[inl], "Pg_warped": Pg[inl]}
    return rec


def residual_stats(Pscan, Qg, A):
    """Residuals of the scan -> ground fit on its inliers, in ground metres."""
    e = apply(A, Pscan) - Qg
    rmse = float(np.sqrt((e ** 2).sum(1).mean()))
    # leave-one-out on the least-squares affine
    n = len(Pscan)
    loo = []
    for i in range(n):
        k = np.ones(n, bool)
        k[i] = False
        Ai = fit_affine_ls(Pscan[k], Qg[k])
        loo.append(apply(Ai, Pscan[i:i + 1])[0] - Qg[i])
    loo = np.array(loo)
    return rmse, float(np.sqrt((loo ** 2).sum(1).mean())), float(np.median(np.hypot(*e.T)))


def mixture_sigma(resid, radius, iters=500):
    """Registration noise NOT truncated by the RANSAC threshold. The residuals of ALL guided tentative matches of the
    final pass are modelled (EM) as a mixture of a tight 2-D isotropic Gaussian (true matches), a broad Gaussian
    (near-miss matches to a neighbouring crown / shadow, and local distortion an affine cannot absorb: crown lean,
    relief) and a uniform density over the search disc (false matches). A two-component (Gaussian + uniform) fit
    was tried first and is wrong here: the broad excess out to 10-15 m inflates it to 5-10 m.
    Returns (tight per-axis sigma, tight fraction, broad sigma, broad fraction); RMSE of true matches = sigma*sqrt(2)."""
    r2 = (resid ** 2).sum(1)
    r2 = r2[r2 <= radius ** 2]
    if len(r2) < 30:
        return np.nan, np.nan, np.nan, np.nan
    v1, v2, w, u = 2.0, 64.0, np.array([0.1, 0.3, 0.6]), 1.0 / (math.pi * radius ** 2)
    for _ in range(iters):
        g1 = np.exp(-r2 / (2 * v1)) / (2 * math.pi * v1)
        g2 = np.exp(-r2 / (2 * v2)) / (2 * math.pi * v2)
        L = np.vstack([w[0] * g1, w[1] * g2, np.full_like(r2, w[2] * u)])
        G = L / np.maximum(L.sum(0), 1e-300)
        w = G.mean(1)
        v1n = max(float((G[0] * r2).sum() / (2 * max(G[0].sum(), 1e-9))), 0.01)
        v2n = max(float((G[1] * r2).sum() / (2 * max(G[1].sum(), 1e-9))), 2.25 * v1n)
        done = abs(v1n - v1) < 1e-7 and abs(v2n - v2) < 1e-5
        v1, v2 = v1n, v2n
        if done:
            break
    return math.sqrt(v1), float(w[0]), math.sqrt(v2), float(w[1])


def tree_bootstrap(Pscan, Qg, p_tree, rng):
    pts = []
    n = len(Pscan)
    for _ in range(N_BOOT):
        k = rng.integers(0, n, n)
        pts.append(apply(fit_affine_ls(Pscan[k], Qg[k]), p_tree[None])[0])
    pts = np.array(pts)
    return float(np.sqrt(pts.var(0).sum())), float(np.percentile(np.hypot(*(pts - pts.mean(0)).T), 95))


def quadrants(Qg, r=QUAD_R):
    q = Qg[np.hypot(*Qg.T) <= r]
    return int(len({(x >= 0, y >= 0) for x, y in q}))


# ------------------------------------------------------------------ outputs
def merc(lon, lat):
    return R_EARTH * math.radians(lon), R_EARTH * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def stretch(rgb, lo=1, hi=99):
    """Display stretch: grey-world balance (removes the film's blue haze cast), then one joint 1-99 % stretch."""
    v = rgb.astype(np.float32)
    ok = v.sum(2) > 0
    if not ok.any():
        return rgb
    m = v[ok].mean(0)
    v = v * (m.mean() / np.maximum(m, 1))
    a, z = np.percentile(v[ok], [lo, hi])
    return np.clip((v - a) / max(z - a, 1) * 255, 0, 255).astype(np.uint8)


def chip(rgb, A, lon, lat, path_png, path_tif=None):
    """150 x 150 m north-up chip at 0.5 m/px on the EPSG:3857 grid used by the modern chips."""
    n = int(round(2 * CHIP_HALF / CHIP_RES))
    gA = grid_to_ground(CHIP_RES, CHIP_HALF)
    G = np.linalg.inv(A) @ gA
    out = cv2.warpAffine(rgb, G[:2], (n, n), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderValue=(0, 0, 0))
    cv2.imwrite(str(path_png), stretch(out)[:, :, ::-1])        # PNG: display stretch; GeoTIFF: scan radiometry
    if path_tif:
        import rasterio
        from rasterio.transform import from_bounds
        mx, my = merc(lon, lat)
        hw = CHIP_HALF / math.cos(math.radians(lat))
        with rasterio.open(path_tif, "w", driver="GTiff", width=n, height=n, count=3, dtype="uint8",
                           crs="EPSG:3857", transform=from_bounds(mx - hw, my - hw, mx + hw, my + hw, n, n),
                           compress="deflate") as ds:
            ds.write(np.moveaxis(out, 2, 0))
            ds.update_tags(ground_m_per_px=CHIP_RES, source="NSW historical film frame, Method A feature matching")
    return out


def modern_chip(ref400_path):
    import rasterio
    with rasterio.open(ref400_path) as ds:
        a = np.moveaxis(ds.read(), 0, 2)
    n = int(round(2 * CHIP_HALF / CHIP_RES))
    o = (a.shape[0] - n) // 2
    return a[o:o + n, o:o + n]


def cross(img, colour=(255, 0, 0), size=10, gap=3):
    im = img.copy()
    c = (im.shape[1] - 1) / 2, (im.shape[0] - 1) / 2
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        p1 = (int(round(c[0] + dx * gap)), int(round(c[1] + dy * gap)))
        p2 = (int(round(c[0] + dx * size)), int(round(c[1] + dy * size)))
        cv2.line(im, p1, p2, colour, 1, cv2.LINE_AA)
    return im


def diagnostic(path, film_w, ref_w, inl_ground, half, res, film_chip, mod_chip, title, ok):
    """Panel 1: checkerboard of film and reference tiles over the whole window. Panel 2: RANSAC inliers (yellow) on
    the reference. Panel 3: 300 m checkerboard round the tree. Panel 4: 300 m red-cyan anaglyph (film red, reference
    cyan; aligned features are grey/black, misregistration shows as red/cyan fringes). Panel 5: the 150 m chips,
    film (top) and modern (bottom). Tree = + ."""
    D = 700
    fw = cv2.resize(film_w, (D, D), interpolation=cv2.INTER_AREA)
    rw = cv2.resize(ref_w, (D, D), interpolation=cv2.INTER_AREA)

    def checker(a, b, t):
        yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]] // (a.shape[0] // t)
        return cv2.cvtColor(np.where((yy + xx) % 2 == 0, a, b), cv2.COLOR_GRAY2BGR)

    cb = checker(fw, rw, 8)
    inl = cv2.cvtColor(rw, cv2.COLOR_GRAY2BGR)
    if inl_ground is not None and len(inl_ground):
        px = (inl_ground[:, 0] + half) / (2 * half) * D
        py = (half - inl_ground[:, 1]) / (2 * half) * D
        for x, y in zip(px, py):
            cv2.circle(inl, (int(x), int(y)), 3, (0, 255, 255), -1)
    c = D // 2
    b = int(CHIP_HALF / (2 * half) * D)
    for im in (cb, inl):
        cv2.drawMarker(im, (c, c), (255, 0, 255), cv2.MARKER_CROSS, 24, 2)
        cv2.rectangle(im, (c - b, c - b), (c + b, c + b), (255, 0, 255), 1)
    n = film_w.shape[0]
    z = int(round(150.0 / res))                                  # +-150 m zoom
    cz = n // 2
    zf = cv2.resize(film_w[cz - z:cz + z, cz - z:cz + z], (D, D), interpolation=cv2.INTER_CUBIC)
    zr = cv2.resize(ref_w[cz - z:cz + z, cz - z:cz + z], (D, D), interpolation=cv2.INTER_CUBIC)
    zc = checker(zf, zr, 6)
    ana = np.dstack([zr, zr, zf])            # BGR: film -> red, reference -> cyan; misregistration = colour fringes
    bz = int(CHIP_HALF / 300.0 * D)
    for im in (zc, ana):
        cv2.drawMarker(im, (c, c), (255, 0, 255), cv2.MARKER_CROSS, 30, 2)
        cv2.rectangle(im, (c - bz, c - bz), (c + bz, c + bz), (255, 0, 255), 1)
        for k in range(1, 6):                # 50 m grid
            q = int(k * D / 6)
            cv2.line(im, (q, 0), (q, D - 1), (0, 200, 0), 1)
            cv2.line(im, (0, q), (D - 1, q), (0, 200, 0), 1)
    fc = cross(stretch(film_chip), (255, 0, 0))[:, :, ::-1] if film_chip is not None else np.zeros((300, 300, 3), np.uint8)
    mc = cross(mod_chip, (255, 0, 0))[:, :, ::-1]
    chips = np.vstack([cv2.resize(fc, (350, 350)), cv2.resize(mc, (350, 350))])
    sep = np.full((D, 6, 3), 255, np.uint8)
    row = np.hstack([cb, sep, inl, sep, zc, sep, ana, sep, chips])
    head = np.full((40, row.shape[1], 3), 255, np.uint8)
    cv2.putText(head, title, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 110, 0) if ok else (0, 0, 200), 1, cv2.LINE_AA)
    foot = np.full((28, row.shape[1], 3), 255, np.uint8)
    cv2.putText(foot, f"checkerboard film/ref ({2 * half:.0f} m)  |  RANSAC inliers on ref  |  300 m checkerboard  |  "
                      f"300 m anaglyph: film red, ref cyan (green grid 50 m)  |  magenta = 150 m chip  |  chips: film, modern",
                (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.vstack([head, row, foot]), [cv2.IMWRITE_JPEG_QUALITY, 88])


# ------------------------------------------------------------------ per tree
def run_tree(r, verbose=True):
    import rasterio
    t0 = time.perf_counter()
    sid = r.sample_id
    res = {"sample_id": sid, "image_name": r.image_name, "flight_date": r.flight_date, "scale": r.scale,
           "landscape": r.landscape, "success": False, "failure_reason": ""}
    rng = np.random.default_rng(0)
    rgb = read_scan(r.frame_file)
    g = to_grey(rgb)
    (x0, x1, y0, y1), mask = image_area(g)
    C = np.array([(x0 + x1) / 2 - 0.5, (y0 + y1) / 2 - 0.5])
    gsd = float(r.gsd_height_m) if pd.notna(r.gsd_height_m) else float(r.gsd_nominal_m)
    T = np.array([float(r.tree_dx_east_m), float(r.tree_dy_north_m)])
    with rasterio.open(r.ref_2500m_1m_path) as ds:
        ref_g = to_grey(np.moveaxis(ds.read(), 0, 2))
    res |= {"principal_px_x": C[0], "principal_px_y": C[1], "gsd_input_m": gsd}
    p_rough0 = np.linalg.inv(rough_affine(0, False, gsd, C, T)) @ np.array([0, 0, 1.0])
    res |= {"tree_scan_x_rough_northup": p_rough0[0], "tree_scan_y_rough_northup": p_rough0[1]}

    # ---- stage 2: coarse
    hyps = [(t, False) for t in (0, 90, 180, 270)]
    cr = coarse(g, mask, C, gsd, T, ref_g, hyps)
    stage = "cardinal"

    def decide(cr):
        b, s = cr[0], (cr[1]["verified"] if len(cr) > 1 else 0)
        return b["verified"] >= COARSE_MIN and b["verified"] >= COARSE_MARGIN * max(s, 1), b, s

    ok, best, second = decide(cr)
    if not ok:      # fallback 1: the index centre may be wrong by more than VOTE_TMAX -> search the whole frame
        foot = FILM_FORMAT_M * float(r.scale_den)
        cw = coarse(g, mask, C, gsd, np.zeros(2), ref_g, hyps, res=WIDE_RES, half=0.55 * foot, tmax=0.75 * foot)
        okw, bw, sw = decide(cw)
        if okw:
            cr, ok, best, second, stage = cw, okw, bw, sw, "cardinal, whole frame"
    if not ok:      # fallback 2: non-cardinal heading or mirrored scan
        more = [(t, False) for t in (45, 135, 225, 315)] + [(t, True) for t in (0, 90, 180, 270)]
        cr = sorted(cr + coarse(g, mask, C, gsd, T, ref_g, more), key=lambda x: -x["verified"])
        stage = "cardinal+whole frame+45deg+mirror"
        ok, best, second = decide(cr)
    res |= {"coarse_hyps_tried": stage, "coarse_theta": best["theta"], "coarse_mirror": best["mirror"],
            "coarse_peak": best.get("peak", 0.0), "coarse_peak_z": best.get("peak_z", np.nan),
            "coarse_verified": best["verified"], "coarse_runner_up": second,
            "coarse_shift_E_m": best.get("vote_shift_E_m", np.nan), "coarse_shift_N_m": best.get("vote_shift_N_m", np.nan),
            "coarse_rot_resid_deg": best.get("rot_deg", np.nan), "coarse_scale_resid": best.get("scale", np.nan),
            "coarse_table": ";".join(f"{h['theta']}{'m' if h['mirror'] else ''}:{h['verified']}" for h in cr)}
    if verbose:
        print(f"{sid}: coarse {res['coarse_table']}")
    p_rough = np.linalg.inv(rough_affine(best["theta"], best["mirror"], gsd, C, T)) @ np.array([0, 0, 1.0])
    res |= {"tree_scan_x_rough": p_rough[0], "tree_scan_y_rough": p_rough[1]}
    if not ok:
        res["failure_reason"] = (f"coarse: no heading hypothesis found (best {best['verified']} verified matches, "
                                 f"runner-up {second}; need >= {COARSE_MIN} and >= {COARSE_MARGIN}x runner-up)")
        return finish(res, r, rgb, t0, g, mask, ref_g, rough_affine(best["theta"], best["mirror"], gsd, C, T), None,
                      "index-only rough transform; coarse failed")
    A = best["A"]
    res["A_coarse"] = np.round(A[:2], 8).tolist()
    p_coarse = np.linalg.inv(A) @ np.array([0, 0, 1.0])

    # ---- stage 3: fine, coarse-to-fine, run twice from the coarse solution with independent detectors
    fres = float(np.clip(gsd, FINE_RES, FINE_RES_MAX))       # match at about the film's own resolution

    def chain(detector, A_start, schedule=FINE_SCHEDULE):
        passes, Ai = [], A_start
        for half, radius in schedule:
            p = fine_pass(g, mask, Ai, ref_g, half, fres, radius, detector=detector)
            p["expected_random"] = p["n_tentative"] * (RANSAC_M / radius) ** 2
            p["purity"] = 1.0 - p["expected_random"] / max(p["n_inliers"], 1)
            passes.append(p)
            if p["n_inliers"] < 8:
                break
            Ai = p["A"]
        good = [p for p in passes if significant(p, LOCAL_MIN if p["half"] == LOCAL_HALF else FINE_MIN)]
        wide_ok = any(significant(p, FINE_MIN) for p in passes if p["half"] == FINE_HALF)
        final = good[-1] if good and wide_ok else None
        return passes, final

    def significant(p, nmin):
        return p["n_inliers"] >= nmin and p["purity"] >= MIN_PURITY

    def summary(passes):
        return "; ".join(f"+-{p['half']:.0f}m/r{p['radius_m']:.0f}: {p['n_inliers']} of {p['n_tentative']} "
                         f"(chance {p['expected_random']:.0f})" for p in passes)

    # two independent chains from the coarse solution (different detector AND descriptor) ...
    sp, sfin = chain("sift", best["A"])
    ap, afin = chain("akaze", best["A"])
    res |= {"fine_res_m": fres, "sift_passes": summary(sp), "akaze_passes": summary(ap)}
    if sfin is None and afin is None:
        res["failure_reason"] = (f"fine: no significant solution from SIFT ({res['sift_passes']}) or AKAZE "
                                 f"({res['akaze_passes']})")
        return finish(res, r, rgb, t0, g, mask, ref_g, best["A"], None, "coarse transform; fine failed")
    # ... then the final transform from the POOLED SIFT + AKAZE matches, started from the stronger chain
    start = max([c for c in (sfin, afin) if c is not None], key=lambda c: c["n_inliers"] - c["expected_random"])
    pp, fin = chain("both", start["A"], FINE_SCHEDULE[1:])
    res["pooled_passes"] = summary(pp)
    if fin is None:
        fin = start
    A_fin = fin["A"]
    res |= {"tree_from": f"{fin['detector']} +-{fin['half']:.0f} m window", "n_tentative": fin["n_tentative"],
            "expected_random_inliers": fin["expected_random"], "inlier_purity": fin["purity"]}

    # ---- self-checks
    p_tree = np.linalg.inv(A_fin) @ np.array([0, 0, 1.0])
    rmse, cv_rmse, med = residual_stats(fin["Pscan"], fin["Qg"], A_fin)
    sig, wtrue, sigb, wb = mixture_sigma(fin["resid_all"], fin["radius_m"])
    sd, r95 = tree_bootstrap(fin["Pscan"], fin["Qg"], p_tree[:2], rng)
    nq = quadrants(fin["Qg"])
    heading, gsd_fit, mirror = heading_scale(A_fin)
    tree_by = {k: (np.linalg.inv(c["A"]) @ np.array([0, 0, 1.0]))[:2] for k, c in (("sift", sfin), ("akaze", afin))
               if c is not None}
    # disagreement between the independent SIFT and AKAZE solutions, in ground metres at the tree
    ak_diff = (float(np.hypot(*apply(A_fin, tree_by["sift"][None])[0] - apply(A_fin, tree_by["akaze"][None])[0]))
               if len(tree_by) == 2 else np.nan)
    rough_off = float(np.hypot(*apply(A_fin, p_rough[None, :2])[0]))
    rough_off0 = float(np.hypot(*apply(A_fin, p_rough0[None, :2])[0]))
    c2f = float(np.hypot(*apply(A_fin, p_coarse[None, :2])[0]))
    pc = apply(A_fin, C[None])[0] + T              # ground position of the principal point rel. index centre
    res |= {"tree_scan_x": p_tree[0], "tree_scan_y": p_tree[1], "n_inliers": fin["n_inliers"],
            "inlier_rmse_m": rmse, "cv_rmse_m": cv_rmse, "median_resid_m": med,
            "mixture_rmse_m": sig * math.sqrt(2) if np.isfinite(sig) else np.nan, "mixture_true_frac": wtrue,
            "mixture_broad_sigma_m": sigb, "mixture_broad_frac": wb,
            "tree_sd_m": sd, "tree_r95_m": r95, "quadrants": nq,
            "sift_inliers": sfin["n_inliers"] if sfin is not None else 0,
            "akaze_inliers": afin["n_inliers"] if afin is not None else 0, "sift_vs_akaze_m": ak_diff,
            "coarse_to_fine_m": c2f, "rough_offset_m": rough_off, "rough_offset_northup_m": rough_off0,
            "heading_deg": heading, "mirror_fit": mirror, "gsd_fit_m": gsd_fit,
            "gsd_ratio_fit_over_input": gsd_fit / gsd,
            "principal_pt_offset_E_m": pc[0], "principal_pt_offset_N_m": pc[1],
            "principal_pt_offset_m": float(np.hypot(*pc))}
    fails = []
    if cv_rmse > MAX_CV_M:
        fails.append(f"cv_rmse {cv_rmse:.1f} m > {MAX_CV_M}")
    if sd > MAX_TREE_SD_M:
        fails.append(f"tree_sd {sd:.1f} m > {MAX_TREE_SD_M}")
    if nq < 3:
        fails.append(f"inliers in {nq}/4 quadrants round the tree")
    if len(tree_by) < 2:
        fails.append("no independent confirmation (" + ("AKAZE" if afin is None else "SIFT")
                     + " found no significant solution)")
    elif ak_diff > MAX_AKAZE_M:
        fails.append(f"SIFT and AKAZE solutions {ak_diff:.1f} m apart at the tree (> {MAX_AKAZE_M})")
    res["A_scan_to_ground"] = np.round(A_fin[:2], 8).tolist()   # full-res scan px -> ground (E, N) m rel. tree
    res["success"] = not fails
    res["failure_reason"] = "; ".join(fails)
    res["detector_check"] = ("agree" if len(tree_by) == 2 and ak_diff <= MAX_AKAZE_M else
                             "disagree" if len(tree_by) == 2 else "only one detector")
    return finish(res, r, rgb, t0, g, mask, ref_g, A_fin, fin["Qg"], "final", A_fin)


def finish(res, r, rgb, t0, g=None, mask=None, ref_g=None, A_diag=None, inl=None, kind="", A_fin=None):
    sid = r.sample_id
    for d in ("chips", "diagnostics", "per_tree"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    mod = modern_chip(r.ref_400m_0p5m_path)
    cv2.imwrite(str(OUT / "chips" / f"{sid}_modern.png"), mod[:, :, ::-1])
    fc = None
    if A_fin is not None:
        suffix = "" if res["success"] else "_FAILED"
        fc = chip(rgb, A_fin, float(r.lon), float(r.lat), OUT / "chips" / f"{sid}_film_{r.year}{suffix}.png",
                  OUT / "chips" / f"{sid}_film_{r.year}{suffix}.tif")
        res["chip_png"] = str(OUT / "chips" / f"{sid}_film_{r.year}{suffix}.png")
        res["chip_tif"] = str(OUT / "chips" / f"{sid}_film_{r.year}{suffix}.tif")
    res["seconds"] = round(time.perf_counter() - t0, 1)      # registration + chip; diagnostics excluded
    if A_diag is not None:
        n = int(round(2 * FINE_HALF / FINE_RES))
        gA = grid_to_ground(FINE_RES, FINE_HALF)
        val = warp(mask, A_diag, gA, n, flags=cv2.INTER_NEAREST)
        fw = normalise(warp(g, A_diag, gA, n), val, FINE_RES)
        rw = normalise(ref_crop(ref_g, FINE_HALF, FINE_RES), np.ones((n, n), np.uint8), FINE_RES)
        title = (f"{sid} {r.image_name} {r.flight_date} {r.scale} [{kind}] | "
                 + (f"OK  inl {res.get('n_inliers')}  cv {res.get('cv_rmse_m', np.nan):.1f} m  tree_sd "
                    f"{res.get('tree_sd_m', np.nan):.1f} m  SIFT-vs-AKAZE {res.get('sift_vs_akaze_m', np.nan):.1f} m  heading "
                    f"{res.get('heading_deg', np.nan):.0f}" if res["success"] else "FAILED: " + res["failure_reason"]))
        diagnostic(OUT / "diagnostics" / f"{sid}_diag.jpg", fw, rw, inl, FINE_HALF, FINE_RES, fc, mod, title[:200],
                   res["success"])
        res["diag_jpg"] = str(OUT / "diagnostics" / f"{sid}_diag.jpg")
    clean = {k: (float(v) if isinstance(v, (np.floating,)) else int(v) if isinstance(v, (np.integer,)) else
                 bool(v) if isinstance(v, np.bool_) else v) for k, v in res.items()}
    (OUT / "per_tree" / f"{sid}.json").write_text(json.dumps(clean, indent=1, default=str))
    print(f"{sid}: {'OK' if res['success'] else 'FAIL'} {res['seconds']} s  {res['failure_reason']}  "
          f"inl {res.get('n_inliers')} cv {res.get('cv_rmse_m')} sd {res.get('tree_sd_m')} sift-akaze {res.get('sift_vs_akaze_m')}")
    return clean


# ------------------------------------------------------------------ collect
FIRST_COLS = ["sample_id", "success", "n_inliers", "inlier_rmse_m", "mixture_rmse_m", "rough_offset_m", "seconds",
              "failure_reason", "visual_check", "visual_note", "sift_vs_akaze_m", "tree_sd_m", "cv_rmse_m",
              "quadrants", "inlier_purity", "tree_scan_x", "tree_scan_y", "heading_deg", "principal_pt_offset_m"]


def collect():
    """results.csv (one row per tree; the visual QA verdicts in visual_qa.csv are merged in as visual_check /
    visual_note -- they are the author's inspection of the diagnostics, not an independent truth), the chip
    contact sheet and the anaglyph QA sheet."""
    man = pd.read_csv(MANIFEST, dtype=TXT)
    rows = []
    for sid in man.sample_id:
        f = OUT / "per_tree" / f"{sid}.json"
        rows.append(json.loads(f.read_text()) if f.exists() else {"sample_id": sid, "success": False,
                                                                   "failure_reason": "not run"})
    df = pd.DataFrame(rows)
    qa = OUT / "visual_qa.csv"
    if qa.exists():
        df = df.merge(pd.read_csv(qa, dtype=str), on="sample_id", how="left")
    df = df[[c for c in FIRST_COLS if c in df] + [c for c in df if c not in FIRST_COLS]]
    df.to_csv(OUT / "results.csv", index=False)
    contact(man, df)
    anaglyph_sheet(man, df)
    ok = df.success.astype(bool)
    print(f"{ok.sum()}/{len(df)} succeeded; median s {df.seconds.median()}; "
          f"median inlier_rmse (ok) {df.loc[ok, 'inlier_rmse_m'].median():.2f} m; "
          f"median mixture_rmse (ok) {df.loc[ok, 'mixture_rmse_m'].median():.2f} m")
    return df


def anaglyph_sheet(man, df, D=700, sep=6, head=40):
    """Tiles panel 4 (the 300 m anaglyph) of every diagnostic into one QA sheet."""
    tiles = []
    for r in man.itertuples():
        f = OUT / "diagnostics" / f"{r.sample_id}_diag.jpg"
        if not f.exists():
            continue
        d = df[df.sample_id == r.sample_id].iloc[0]
        a = cv2.imread(str(f))[head:head + D, 3 * (D + sep):3 * (D + sep) + D]
        t = cv2.resize(a, (560, 560), interpolation=cv2.INTER_AREA)
        lab = np.full((30, 560, 3), 255, np.uint8)
        ok = bool(d.success)
        v = d.get("sift_vs_akaze_m", np.nan)
        cv2.putText(lab, f"{r.sample_id} {'OK' if ok else 'FAIL'}  SIFT-AKAZE {v:.1f} m  visual: {d.get('visual_check', '')}",
                    (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 120, 0) if ok else (0, 0, 200), 1, cv2.LINE_AA)
        tiles.append(np.vstack([lab, t]))
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack([np.hstack([t, np.full((t.shape[0], 8, 3), 255, np.uint8)]) for t in tiles[i:i + cols]])
            for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(OUT / "anaglyph_qa_sheet.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def contact(man, df):
    tiles = []
    for r in man.itertuples():
        d = df[df.sample_id == r.sample_id].iloc[0]
        mod = cv2.imread(str(OUT / "chips" / f"{r.sample_id}_modern.png"))
        fp = d.get("chip_png")
        film = cv2.imread(fp) if isinstance(fp, str) and Path(fp).exists() else np.zeros_like(mod)
        pair = np.hstack([cross(film, (0, 0, 255)), np.full((300, 4, 3), 255, np.uint8), cross(mod, (0, 0, 255))])
        lab = np.full((34, pair.shape[1], 3), 255, np.uint8)
        ok = bool(d.success)
        cv2.putText(lab, f"{r.sample_id} {r.year} {r.scale} {'OK' if ok else 'FAIL'}", (4, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 110, 0) if ok else (0, 0, 200), 1, cv2.LINE_AA)
        sub = (f"cv {d.get('cv_rmse_m', np.nan):.1f}m sd {d.get('tree_sd_m', np.nan):.1f}m sift-akaze {d.get('sift_vs_akaze_m', np.nan):.1f}m"
               if pd.notna(d.get("cv_rmse_m", np.nan)) else str(d.failure_reason)[:60])
        cv2.putText(lab, sub, (4, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 60), 1, cv2.LINE_AA)
        tiles.append(np.vstack([lab, pair, np.full((6, pair.shape[1], 3), 255, np.uint8)]))
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack([np.hstack([t, np.full((t.shape[0], 10, 3), 255, np.uint8)]) for t in tiles[i:i + cols]])
            for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(OUT / "film_chips_contact.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "collect"])
    ap.add_argument("--sample", nargs="*")
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    cv2.setNumThreads(1)
    if a.cmd == "run":
        man = pd.read_csv(MANIFEST, dtype=TXT)
        if a.sample:
            man = man[man.sample_id.isin(a.sample)]
        for r in man.itertuples():
            try:
                run_tree(r)
            except Exception as e:           # a crash is a failure, recorded as such
                traceback.print_exc()
                (OUT / "per_tree").mkdir(parents=True, exist_ok=True)
                (OUT / "per_tree" / f"{r.sample_id}.json").write_text(json.dumps(
                    {"sample_id": r.sample_id, "success": False, "failure_reason": f"crash: {e!r}"}))
    else:
        collect()


if __name__ == "__main__":
    main()
