"""Independent, adversarial check of method "area" (p9_film_geo_area) georeferencing AT THE TREE.

Prompt9 film pilot. Method "area" reports, per pilot tree, a ground(E, N) -> film(u, v) affine
(A_ground_to_film, E/N = metres east/north of the sequenced tree) and a north-up 150 m chip. It claims 18/20
successes with a median internal residual of 2.1 m. This module tries to show that claim is wrong, WITHOUT
using any of the method's tie points, consensus sets, residuals or its 1 m reference raster:

  fetch    Two fresh modern references per tree, +-300 m at 0.5 m/px, tree at the exact centre:
           (a) NSW LPI_Imagery_Best export (same archive the method used, but a new 0.5 m export over a larger
               area), and (b) Esri World Imagery from the newest Wayback release at zoom 18 (a different
               orthophoto product, dated from its metadata layer). Both on the same north-up grid.
  film     The raw 1990s scan resampled with the method's OWN final affine onto the same +-300 m grid
           (own resampling code; pixel-centre convention re-derived, not imported), plus plumbing checks:
           the method's chip PNG vs this resampling, and the GeoTIFF bounds vs the tree's lat/lon (pyproj).
  measure  Local, independent registration of film vs each modern reference in windows CENTRED ON THE TREE
           (half-widths 40, 75 and 150 m), searched over +-40 m (2.5x the method's +-16 m tie-point search), with
           two similarity measures unlike the method's locally normalised gradient NCC:
             - NCC of plain Gaussian gradient magnitude (both blurred to the film's ground resolution), and
             - normalised mutual information of luminance (polarity/colour free; 24-bin joint histogram).
           Each estimate carries a peak distinctiveness (best score vs the best score >= 8 m away).
           Also a 3 x 3 field of 120 m windows centred at 0, +-110 m around the tree (NCC, NSW reference)
           to show how the offset varies across the neighbourhood.
           A 440 m tree-centred window (measure_220.csv) gives the landscape-scale offset for comparison.
           Closure check: film->Esri should equal film->NSW minus Esri->NSW; a small closure (< ~2.5 m) shows the
           tree-window estimate is a property of the film, not of one reference.
  panels   Per-tree figures for visual review (film | NSW | Esri | edge composite, +-100 m, 20 m grid).
  sheets   tree_sheet(): +-40 m film | NSW | Esri | film-magenta/NSW-green composite with the predicted crown lean
           arrow, for judging whether the sampled individual is identifiable in the film.
  (interactive helpers used for the hand-picked stable features, figures in verify_area/{features,compare,profiles})
           feature_check()  small windows on chosen features (buildings, dams, junctions, isolated crowns): NCC and
                            NMI shift vs NSW and Esri + composites before/after the shift, accepted/rejected by eye;
           shift_compare()  composites with candidate shifts over 70-600 m windows;
           profile_offset() cross-section of a linear ground feature (road, track, fence, forest edge) in film vs
                            NSW/Esri: 1-D perpendicular offset. Unreliable where a road reserve has several parallel
                            edges (lags of +-half a road width); used only where the result was checked by eye.
  table    JUDGE (the per-tree visual/feature judgement) + the quantitative columns -> verify_area.csv

Run (repo root):  python -m treespec.p9_film_verify_area fetch|film|measure|panels|sheets|table
"""
from __future__ import annotations

import argparse
import io
import json
import math
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

WORK = Path("/scratch/xe2/jb5097/tree-species-full-nora/p9_film/verify_area")
MANIFEST = Path("output/prompt9_film_pilot/tables/pilot_manifest.csv")
AREA = Path("output/prompt9_film_pilot/area")
OUTDIR = Path("output/prompt9_film_pilot/verify_area")
CSV = Path("output/prompt9_film_pilot/verify_area.csv")
HALF = 300.0            # +-300 m
MPP = 0.5               # 0.5 m/px -> 1200 x 1200
N = int(round(2 * HALF / MPP))
R_EARTH = 6378137.0
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0 Safari/537.36"
NSW_EXPORT = "https://maps.six.nsw.gov.au/arcgis/rest/services/sixmaps/LPI_Imagery_Best/MapServer/export"
NSW_DATES = "https://maps.six.nsw.gov.au/arcgis/rest/services/public/NSW_Imagery_Dates/MapServer/0/query"
WB_CONFIG = "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
WB_TILE = ("https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/"
           "MapServer/tile/{r}/{z}/{y}/{x}")
WB_Z = 18

cv2.setNumThreads(1)


def session():
    import requests
    s = requests.Session()
    s.headers.update({"User-Agent": UA})
    return s


def get(s, url, **kw):
    import requests
    for k in range(5):
        try:
            r = s.get(url, timeout=90, **kw)
            if r.status_code in (200, 404):
                return r
        except requests.RequestException:
            pass
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"GET failed: {url}")


def merc(lon, lat):
    return R_EARTH * math.radians(lon), R_EARTH * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def manifest():
    return pd.read_csv(MANIFEST, dtype={"film": str, "run": str, "frame": str}).set_index("sample_id")


def area_results():
    return pd.read_csv(AREA / "area_results.csv").set_index("sample_id")


# ------------------------------------------------------------------ fetch the modern references
def fetch_nsw(s, lon, lat, sid):
    """+-HALF m at MPP from LPI_Imagery_Best, tree at the exact centre (pixel-centre coordinate (N-1)/2)."""
    mx, my = merc(lon, lat)
    hw = HALF / math.cos(math.radians(lat))
    p = dict(bbox=f"{mx - hw},{my - hw},{mx + hw},{my + hw}", bboxSR=3857, imageSR=3857, size=f"{N},{N}",
             format="png24", f="image")
    r = get(s, NSW_EXPORT, params=p)
    a = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
    # does the server honour the bbox? (it may adjust extents to the requested aspect ratio)
    pj = dict(p, f="json")
    ext = get(s, NSW_EXPORT, params=pj).json().get("extent", {})
    dq = get(s, NSW_DATES, params=dict(geometry=f"{lon},{lat}", geometryType="esriGeometryPoint", inSR=4326,
                                       spatialRel="esriSpatialRelIntersects", returnGeometry="false", f="json",
                                       outFields="LowPS,BlockName,BlockStartDate,Resolution_cm")).json()
    feats = [f["attributes"] for f in dq.get("features", []) if (f["attributes"].get("LowPS") or 0) == 0]
    feats = sorted(feats, key=lambda a: (a.get("Resolution_cm") or 999, -(a.get("BlockStartDate") or 0)))
    date = (pd.to_datetime(feats[0]["BlockStartDate"], unit="ms").strftime("%Y-%m-%d") if feats else "")
    res = (feats[0].get("Resolution_cm") if feats else None)
    ext_err = max(abs(ext.get("xmin", np.nan) - (mx - hw)), abs(ext.get("xmax", np.nan) - (mx + hw)),
                  abs(ext.get("ymin", np.nan) - (my - hw)), abs(ext.get("ymax", np.nan) - (my + hw)))
    return a, dict(nsw_date=date, nsw_res_cm=res, nsw_block=feats[0].get("BlockName") if feats else "",
                   nsw_extent_err_3857=ext_err)


def wb_latest(s):
    cfg = get(s, WB_CONFIG).json()
    import re
    rels = sorted(((int(k), re.search(r"(\d{4}-\d{2}-\d{2})", v["itemTitle"]).group(1), v["metadataLayerUrl"])
                   for k, v in cfg.items()), key=lambda r: r[1], reverse=True)
    return rels[0]


def fetch_esri(s, lon, lat, rel):
    """Esri World Imagery (newest Wayback release) at zoom WB_Z, resampled exactly onto the +-HALF m / MPP grid."""
    r_id, r_date, meta_url = rel
    mx, my = merc(lon, lat)
    res = 2 * math.pi * R_EARTH / (256 * 2 ** WB_Z)           # mercator m per tile px
    k = 1.0 / math.cos(math.radians(lat))                      # mercator m per ground m
    hw = HALF * k * 1.02
    tx = lambda x: (x + math.pi * R_EARTH) / (256 * res)
    ty = lambda y: (math.pi * R_EARTH - y) / (256 * res)
    c0, c1, r0, r1 = int(tx(mx - hw)), int(tx(mx + hw)), int(ty(my + hw)), int(ty(my - hw))
    canvas = np.zeros(((r1 - r0 + 1) * 256, (c1 - c0 + 1) * 256, 3), np.uint8)
    missing = 0
    for c in range(c0, c1 + 1):
        for rr in range(r0, r1 + 1):
            resp = get(s, WB_TILE.format(r=r_id, z=WB_Z, y=rr, x=c))
            if resp.status_code != 200 or not resp.headers.get("content-type", "").startswith("image"):
                missing += 1
                continue
            canvas[(rr - r0) * 256:(rr - r0 + 1) * 256, (c - c0) * 256:(c - c0 + 1) * 256] = np.asarray(
                Image.open(io.BytesIO(resp.content)).convert("RGB"))
    # output pixel (i, j) centre -> ground (E, N) -> mercator -> canvas pixel (edge-based tile coords -> centres)
    j, i = np.meshgrid(np.arange(N), np.arange(N))
    E = (j - (N - 1) / 2) * MPP
    Nn = ((N - 1) / 2 - i) * MPP
    X = mx + E * k
    Y = my + Nn * k
    u = ((X + math.pi * R_EARTH) / res - c0 * 256 - 0.5).astype(np.float32)
    v = ((math.pi * R_EARTH - Y) / res - r0 * 256 - 0.5).astype(np.float32)
    out = cv2.remap(canvas, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
    q = get(s, f"{meta_url}/5/query", params=dict(geometry=f"{mx},{my}", geometryType="esriGeometryPoint",
                                                  inSR=3857, outFields="SRC_DATE,SRC_RES,SRC_DESC,NICE_NAME",
                                                  returnGeometry="false", f="json")).json()
    a = (q.get("features") or [{}])[0].get("attributes", {})
    sd = str(a.get("SRC_DATE") or "")
    return out, dict(esri_release=r_id, esri_release_date=r_date, esri_src_date=sd, esri_src_res=a.get("SRC_RES"),
                     esri_product=a.get("NICE_NAME") or a.get("SRC_DESC"), esri_missing_tiles=missing)


def cmd_fetch(ids=None):
    WORK.mkdir(parents=True, exist_ok=True)
    s = session()
    rel = wb_latest(s)
    man = manifest()
    rows = []
    metaf = WORK / "fetch_meta.csv"
    old = pd.read_csv(metaf).set_index("sample_id") if metaf.exists() else None
    for sid, r in man.iterrows():
        if ids and sid not in ids:
            continue
        fn, fe = WORK / f"{sid}_nsw_600m_0p5m.png", WORK / f"{sid}_esri_600m_0p5m.png"
        if fn.exists() and fe.exists() and old is not None and sid in old.index:
            rows.append(old.loc[sid].to_dict() | {"sample_id": sid})
            continue
        a, mn = fetch_nsw(s, r.lon, r.lat, sid)
        Image.fromarray(a).save(fn)
        b, me = fetch_esri(s, r.lon, r.lat, rel)
        Image.fromarray(b).save(fe)
        rows.append({"sample_id": sid} | mn | me)
        print(sid, mn, me, flush=True)
    pd.DataFrame(rows).to_csv(metaf, index=False)


# ------------------------------------------------------------------ the film under the method's affine
def read_scan(path):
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
    return a


def film_on_grid(rgb, A, n=N, c=MPP):
    """Output pixel centre (i, j) -> ground E = (j-(n-1)/2)c, N = ((n-1)/2-i)c -> film (u, v) = A [E N 1]."""
    j, i = np.meshgrid(np.arange(n), np.arange(n))
    E = (j - (n - 1) / 2) * c
    Nn = ((n - 1) / 2 - i) * c
    u = (A[0, 0] * E + A[0, 1] * Nn + A[0, 2]).astype(np.float32)
    v = (A[1, 0] * E + A[1, 1] * Nn + A[1, 2]).astype(np.float32)
    return cv2.remap(rgb, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)


def phase_shift(a, b):
    """Sub-pixel translation of b relative to a (px), by phase correlation of luminance."""
    a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32) if a.ndim == 3 else a.astype(np.float32)
    b = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32) if b.ndim == 3 else b.astype(np.float32)
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
    return dx, dy, resp


def cmd_film(ids=None):
    import rasterio
    from pyproj import Transformer
    man, res = manifest(), area_results()
    tr = Transformer.from_crs(4326, 3857, always_xy=True)
    rows = []
    for sid, r in man.iterrows():
        if ids and sid not in ids:
            continue
        A = np.array(json.loads(res.loc[sid, "A_ground_to_film"]))
        rgb = read_scan(r.frame_file)
        f = film_on_grid(rgb, A)
        Image.fromarray(f).save(WORK / f"{sid}_film_600m_0p5m.png")
        # plumbing 1: the method's chip should equal the centre 300 x 300 px of this resampling
        sub = "chips" if bool(res.loc[sid, "success"]) else "chips_failed"
        chip = np.asarray(Image.open(AREA / sub / f"{sid}_film_{int(r.year)}_150m_0p5m.png").convert("RGB"))
        mine = f[N // 2 - 150:N // 2 + 150, N // 2 - 150:N // 2 + 150]
        dx, dy, resp = phase_shift(mine, chip)
        mad = float(np.mean(np.abs(mine.astype(int) - chip.astype(int))))
        # plumbing 2: the method's modern chip vs the fresh NSW export (centre 150 m)
        nsw = np.asarray(Image.open(WORK / f"{sid}_nsw_600m_0p5m.png").convert("RGB"))
        mod = np.asarray(Image.open(AREA / sub / f"{sid}_modern_150m_0p5m.png").convert("RGB"))
        mdx, mdy, mresp = phase_shift(nsw[N // 2 - 150:N // 2 + 150, N // 2 - 150:N // 2 + 150], mod)
        # plumbing 3: GeoTIFF centre vs tree lat/lon in EPSG:3857
        with rasterio.open(AREA / sub / f"{sid}_film_{int(r.year)}_150m_0p5m.tif") as ds:
            b = ds.bounds
            gw = (b.right - b.left) * math.cos(math.radians(r.lat))
        tx, ty = tr.transform(r.lon, r.lat)
        cxe = ((b.left + b.right) / 2 - tx) * math.cos(math.radians(r.lat))
        cyn = ((b.top + b.bottom) / 2 - ty) * math.cos(math.radians(r.lat))
        rows.append(dict(sample_id=sid, chip_vs_resample_shift_m=math.hypot(dx, dy) * MPP, chip_vs_resample_mad=mad,
                         modern_chip_vs_fresh_nsw_shift_m=math.hypot(mdx, mdy) * MPP, modern_chip_resp=mresp,
                         tif_centre_err_m=math.hypot(cxe, cyn), tif_ground_width_m=gw))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(WORK / "plumbing.csv", index=False)


# ------------------------------------------------------------------ independent local registration
def lum(a):
    return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32) if a.ndim == 3 else a.astype(np.float32)


def gradmag(img, sigma_px):
    g = cv2.GaussianBlur(img, (0, 0), sigma_px)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def load_trio(sid):
    f = np.asarray(Image.open(WORK / f"{sid}_film_600m_0p5m.png").convert("RGB"))
    n = np.asarray(Image.open(WORK / f"{sid}_nsw_600m_0p5m.png").convert("RGB"))
    e = np.asarray(Image.open(WORK / f"{sid}_esri_600m_0p5m.png").convert("RGB"))
    return f, n, e


def to_c(img, c):
    """0.5 m grid -> c m grid (INTER_AREA), keeping the tree at the pixel-centre coordinate (n-1)/2."""
    if c == MPP:
        return img
    m = int(round(img.shape[0] * MPP / c))
    return cv2.resize(img, (m, m), interpolation=cv2.INTER_AREA)


def peak_stats(res, x, y, excl_px):
    """Quadratic sub-pixel peak + distinctiveness (best / best outside excl_px)."""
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
    yy, xx = np.mgrid[0:H, 0:W]
    far = (xx - x) ** 2 + (yy - y) ** 2 > excl_px ** 2
    second = float(res[far].max()) if far.any() else np.nan
    return x + ox, y + oy, float(res[y, x]), second


def ncc_shift(film, ref, cE, cN, half, search, c, sigma_m):
    """Shift (dE, dN) in ground metres such that film content at ground p appears in the reference at p + d
    (i.e. the film chip is displaced by -d relative to truth; a perfect registration gives d = 0).
    Template = film window of +-half around (cE, cN); searched in the reference within +-search."""
    F, Rf = to_c(lum(film), c), to_c(lum(ref), c)
    n = F.shape[0]
    ctr = (n - 1) / 2
    sp = sigma_m / c
    gF, gR = gradmag(F, sp), gradmag(Rf, sp)
    ci, cj = ctr - cN / c, ctr + cE / c
    h, s = int(round(half / c)), int(round(search / c))
    i0, j0 = int(round(ci)), int(round(cj))
    tpl = gF[i0 - h:i0 + h + 1, j0 - h:j0 + h + 1]
    img = gR[i0 - h - s:i0 + h + s + 1, j0 - h - s:j0 + h + s + 1]
    valid = to_c((lum(film) > 0).astype(np.float32), c)[i0 - h:i0 + h + 1, j0 - h:j0 + h + 1]
    if (tpl.shape != (2 * h + 1, 2 * h + 1) or img.shape != (2 * (h + s) + 1, 2 * (h + s) + 1)
            or i0 - h - s < 0 or j0 - h - s < 0 or valid.mean() < 0.95):
        return dict(dE=np.nan, dN=np.nan, score=np.nan, second=np.nan)
    res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
    _, mx, _, (x, y) = cv2.minMaxLoc(res)
    xs, ys, best, second = peak_stats(res, x, y, 8.0 / c)
    return dict(dE=(xs - s) * c, dN=-(ys - s) * c, score=best, second=second, edge=int(x in (0, 2 * s) or y in (0, 2 * s)))


def nmi(a, b, bins=24):
    j = np.bincount(a * bins + b, minlength=bins * bins).astype(np.float64).reshape(bins, bins)
    j /= j.sum()
    pa, pb = j.sum(1), j.sum(0)
    ha = -np.sum(pa[pa > 0] * np.log(pa[pa > 0]))
    hb = -np.sum(pb[pb > 0] * np.log(pb[pb > 0]))
    hj = -np.sum(j[j > 0] * np.log(j[j > 0]))
    return (ha + hb) / hj


def quantise(img, bins=24):
    """Rank (histogram-equalised) quantisation -> 0..bins-1 (makes NMI robust to the film's tone curve)."""
    r = img.ravel().argsort().argsort().reshape(img.shape)
    return (r * bins // r.size).astype(np.int64)


def nmi_shift(film, ref, cE, cN, half, search, c, sigma_m, bins=24):
    F, Rf = to_c(lum(film), c), to_c(lum(ref), c)
    sp = sigma_m / c
    F, Rf = cv2.GaussianBlur(F, (0, 0), sp), cv2.GaussianBlur(Rf, (0, 0), sp)
    n = F.shape[0]
    ctr = (n - 1) / 2
    i0, j0 = int(round(ctr - cN / c)), int(round(ctr + cE / c))
    h, s = int(round(half / c)), int(round(search / c))
    tpl = F[i0 - h:i0 + h + 1, j0 - h:j0 + h + 1]
    if tpl.shape != (2 * h + 1, 2 * h + 1) or (tpl <= 0).mean() > 0.05 or i0 - h - s < 0 or j0 - h - s < 0:
        return dict(dE=np.nan, dN=np.nan, score=np.nan, second=np.nan)
    qt = quantise(tpl, bins).ravel()
    big = Rf[i0 - h - s:i0 + h + s + 1, j0 - h - s:j0 + h + s + 1]
    if big.shape != (2 * (h + s) + 1, 2 * (h + s) + 1):
        return dict(dE=np.nan, dN=np.nan, score=np.nan, second=np.nan)
    qb = quantise(big, bins)          # one rank quantisation of the whole search area (MI ignores tone curves)
    res = np.zeros((2 * s + 1, 2 * s + 1), np.float32)
    for yy in range(2 * s + 1):
        for xx in range(2 * s + 1):
            res[yy, xx] = nmi(qt, qb[yy:yy + 2 * h + 1, xx:xx + 2 * h + 1].ravel(), bins)
    _, _, _, (x, y) = cv2.minMaxLoc(res)
    xs, ys, best, second = peak_stats(res, x, y, 8.0 / c)
    return dict(dE=(xs - s) * c, dN=-(ys - s) * c, score=best, second=second, edge=int(x in (0, 2 * s) or y in (0, 2 * s)))


def film_c(r):
    """Working grid for the film's ground resolution: 1 m for 1:25k (0.9 m px), 2 m for 1:50k (1.8 m px)."""
    return 1.0 if float(r.gsd_height_m) < 1.3 else 2.0


def cmd_measure(ids=None):
    man = manifest()
    rows = []
    for sid, r in man.iterrows():
        if ids and sid not in ids:
            continue
        f, nw, es = load_trio(sid)
        c = film_c(r)
        sig = max(1.0, float(r.gsd_height_m))
        for refname, ref in (("nsw", nw), ("esri", es)):
            for half in (40.0, 75.0, 150.0):
                o = ncc_shift(f, ref, 0.0, 0.0, half, 40.0, c, sig)
                rows.append(dict(sample_id=sid, ref=refname, kind="ncc_grad", cE=0, cN=0, half=half, c=c) | o)
                cm = max(c, 2.0) if half >= 150 else c      # NMI brute force: 2 m grid on the 300 m window
                o = nmi_shift(f, ref, 0.0, 0.0, half, 40.0, cm, sig)
                rows.append(dict(sample_id=sid, ref=refname, kind="nmi", cE=0, cN=0, half=half, c=cm) | o)
            if refname == "nsw":
                for cE in (-110.0, 0.0, 110.0):
                    for cN in (-110.0, 0.0, 110.0):
                        o = ncc_shift(f, ref, cE, cN, 60.0, 40.0, c, sig)
                        rows.append(dict(sample_id=sid, ref=refname, kind="field_ncc", cE=cE, cN=cN, half=60.0,
                                         c=c) | o)
        # the two modern references against each other (is the reference itself where the tree GPS says?)
        o = ncc_shift(es, nw, 0.0, 0.0, 150.0, 40.0, 1.0, 1.0)
        rows.append(dict(sample_id=sid, ref="nsw", kind="esri_vs_nsw", cE=0, cN=0, half=150.0, c=1.0) | o)
        print(sid, flush=True)
        pd.DataFrame(rows).to_csv(WORK / "measure_partial.csv", index=False)
    out = pd.DataFrame(rows)
    out["d"] = np.hypot(out.dE, out.dN)
    out["distinct"] = out.score / out.second
    out.to_csv(WORK / "measure.csv", index=False)
    # landscape-scale comparison: one 440 m window centred on the tree (NMI on a 2 m grid)
    rows = []
    for sid, r in man.iterrows():
        if ids and sid not in ids:
            continue
        f, nw, es = load_trio(sid)
        c, sig = film_c(r), max(1.0, float(r.gsd_height_m))
        a = ncc_shift(f, nw, 0, 0, 220.0, 40.0, c, sig)
        b = nmi_shift(f, nw, 0, 0, 220.0, 40.0, 2.0 if c < 2 else c, sig)
        rows.append(dict(sample_id=sid, half=220.0, ncc_dE=a["dE"], ncc_dN=a["dN"], ncc_dist=a["score"] / a["second"],
                         nmi_dE=b["dE"], nmi_dN=b["dN"], nmi_dist=b["score"] / b["second"]))
    pd.DataFrame(rows).to_csv(WORK / "measure_220.csv", index=False)


# ------------------------------------------------------------------ figures for visual review
def stretch(a):
    a = a.astype(np.float32)
    v = a[a > 0] if (a > 0).any() else a
    lo, hi = np.percentile(v, [1, 99])
    return np.clip((a - lo) / max(hi - lo, 1e-3) * 255, 0, 255).astype(np.uint8)


def crop(img, half, cE=0.0, cN=0.0):
    ctr = (N - 1) / 2
    i0, j0 = ctr - cN / MPP, ctr + cE / MPP
    h = half / MPP
    return img[int(round(i0 - h + 0.5)):int(round(i0 + h + 0.5)), int(round(j0 - h + 0.5)):int(round(j0 + h + 0.5))]


def shift_img(img, dE, dN):
    """Move image content by (dE, dN) ground metres (east, north)."""
    M = np.float32([[1, 0, dE / MPP], [0, 1, -dN / MPP]])
    return cv2.warpAffine(img, M, img.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def cmd_panels(ids=None, half=100.0, grid=20.0, tag="100m", shifts=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    man = manifest()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "panels").mkdir(exist_ok=True)
    for sid, r in man.iterrows():
        if ids and sid not in ids:
            continue
        f, nw, es = load_trio(sid)
        sig = max(1.0, float(r.gsd_height_m)) / MPP
        ims = [stretch(crop(f, half)), crop(nw, half), crop(es, half)]
        fe = stretch(gradmag(lum(crop(f, half)), sig))
        ne = stretch(gradmag(lum(crop(nw, half)), sig))
        comp = np.dstack([fe, ne, fe])
        fig, ax = plt.subplots(1, 4, figsize=(24, 6.6))
        titles = [f"{sid} film {int(r.year)} 1:{int(r.scale_den)} (method's affine)", "NSW best (fresh 0.5 m export)",
                  "Esri World Imagery (z18)", "edges: magenta film / green NSW"]
        for a, im, t in zip(ax, ims + [comp], titles):
            a.imshow(im, extent=(-half, half, -half, half), interpolation="lanczos")
            a.set_title(t, fontsize=11)
            ticks = np.arange(-half, half + 0.1, grid)
            a.set_xticks(ticks)
            a.set_yticks(ticks)
            a.tick_params(labelsize=7)
            a.grid(color="yellow", lw=0.4, alpha=0.6)
            a.plot(0, 0, "+", color="red", ms=16, mew=1.5)
        fig.tight_layout()
        fig.savefig(OUTDIR / "panels" / f"{sid}_{tag}.jpg", dpi=72)
        plt.close(fig)


def cmd_zoom(sid, cE, cN, half=25.0, grid=5.0, tag=None):
    """Zoomed film | NSW | Esri around (cE, cN) with a fine grid, for picking features by eye."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    man = manifest()
    r = man.loc[sid]
    f, nw, es = load_trio(sid)
    fl = stretch(lum(crop(f, half, cE, cN)))
    nl = stretch(lum(crop(nw, half, cE, cN)))
    comp = np.dstack([fl, nl, fl])            # film magenta, NSW green (intensity, not edges)
    fig, ax = plt.subplots(1, 4, figsize=(26, 6.8))
    for a, im, t in zip(ax, [stretch(crop(f, half, cE, cN)), crop(nw, half, cE, cN), crop(es, half, cE, cN), comp],
                        ["film", "NSW", "Esri", "film magenta / NSW green"]):
        a.imshow(im, extent=(cE - half, cE + half, cN - half, cN + half), interpolation="lanczos")
        ticks_x = np.arange(cE - half, cE + half + 0.1, grid)
        ticks_y = np.arange(cN - half, cN + half + 0.1, grid)
        a.set_xticks(ticks_x)
        a.set_yticks(ticks_y)
        a.tick_params(labelsize=7)
        a.grid(color="yellow", lw=0.4, alpha=0.7)
        a.set_title(f"{sid} {t}  centre ({cE:+.0f} E, {cN:+.0f} N)", fontsize=10)
        if abs(cE) <= half and abs(cN) <= half:
            a.plot(0, 0, "+", color="red", ms=14, mew=1.2)
    fig.tight_layout()
    (OUTDIR / "zoom").mkdir(parents=True, exist_ok=True)
    p = OUTDIR / "zoom" / f"{sid}_{tag or f'{cE:+.0f}_{cN:+.0f}'}.jpg"
    fig.savefig(p, dpi=72)
    plt.close(fig)
    return p


def feature_check(sid, feats, search=20.0, fig_tag="feat"):
    """feats: list of (label, cE, cN, half). For each hand-picked stable feature, measure the local film->NSW
    shift in a small window (NCC of gradient and NMI) and draw NSW | film | composite before | composite after,
    so the match can be accepted or rejected by eye. Returns a DataFrame."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    man = manifest()
    r = man.loc[sid]
    f, nw, es = load_trio(sid)
    c = 1.0                                   # small windows: 1 m grid for both scales (blur carries the gsd)
    sig = max(1.0, float(r.gsd_height_m))
    rows = []
    fig, ax = plt.subplots(len(feats), 5, figsize=(26, 5.4 * len(feats)), squeeze=False)
    for k, (lab, cE, cN, half) in enumerate(feats):
        o1 = ncc_shift(f, nw, cE, cN, half, search, c, sig)
        o2 = nmi_shift(f, nw, cE, cN, half, search, c, sig)
        o3 = ncc_shift(f, es, cE, cN, half, search, c, sig)
        rows.append(dict(sample_id=sid, feature=lab, cE=cE, cN=cN, half=half,
                         ncc_dE=o1["dE"], ncc_dN=o1["dN"], ncc_score=o1["score"], ncc_second=o1["second"],
                         nmi_dE=o2["dE"], nmi_dN=o2["dN"], nmi_score=o2["score"], nmi_second=o2["second"],
                         esri_ncc_dE=o3["dE"], esri_ncc_dN=o3["dN"]))
        dE, dN = o1["dE"], o1["dN"]
        v = half + search
        fs = shift_img(f, dE, dN) if np.isfinite(dE) else f
        fl, nl, fsl = (stretch(lum(crop(x, v, cE, cN))) for x in (f, nw, fs))
        ims = [crop(nw, v, cE, cN), stretch(crop(f, v, cE, cN)), np.dstack([fl, nl, fl]), np.dstack([fsl, nl, fsl]),
               crop(es, v, cE, cN)]
        tt = ["NSW", "film (method)", "film magenta / NSW green: AS DELIVERED",
              f"after measured shift dE {dE:+.1f} dN {dN:+.1f} (NMI {o2['dE']:+.1f},{o2['dN']:+.1f})", "Esri"]
        for a, im, t in zip(ax[k], ims, tt):
            a.imshow(im, extent=(cE - v, cE + v, cN - v, cN + v), interpolation="lanczos")
            a.set_xticks(np.arange(cE - v, cE + v + 0.1, 5.0))
            a.set_yticks(np.arange(cN - v, cN + v + 0.1, 5.0))
            a.tick_params(labelsize=6)
            a.grid(color="yellow", lw=0.3, alpha=0.6)
            a.add_patch(plt.Rectangle((cE - half, cN - half), 2 * half, 2 * half, fill=False, ec="cyan", lw=1))
            a.set_title(f"{sid} [{lab}] {t}", fontsize=9)
            if abs(cE) <= v and abs(cN) <= v:
                a.plot(0, 0, "+", color="red", ms=12)
    fig.tight_layout()
    (OUTDIR / "features").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTDIR / "features" / f"{sid}_{fig_tag}.jpg", dpi=72)
    plt.close(fig)
    return pd.DataFrame(rows)


def shift_compare(sid, cE, cN, half, shifts, grid=5.0, tag="cmp", ref="nsw"):
    """Composites (film magenta / modern green) of the film as delivered and moved by candidate shifts (dE, dN):
    the shift under which the stable ground features turn white is the film's placement error (negated)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, nw, es = load_trio(sid)
    rf = nw if ref == "nsw" else es
    nl = stretch(lum(crop(rf, half, cE, cN)))
    fig, ax = plt.subplots(1, len(shifts) + 2, figsize=(6.4 * (len(shifts) + 2), 6.8))
    ax[0].imshow(crop(rf, half, cE, cN), extent=(cE - half, cE + half, cN - half, cN + half), interpolation="lanczos")
    ax[0].set_title(f"{sid} {ref}", fontsize=10)
    ax[1].imshow(stretch(crop(f, half, cE, cN)), extent=(cE - half, cE + half, cN - half, cN + half),
                 interpolation="lanczos")
    ax[1].set_title(f"{sid} film (method)", fontsize=10)
    for a, (dE, dN) in zip(ax[2:], shifts):
        fl = stretch(lum(crop(shift_img(f, dE, dN), half, cE, cN)))
        a.imshow(np.dstack([fl, nl, fl]), extent=(cE - half, cE + half, cN - half, cN + half), interpolation="lanczos")
        a.set_title(f"film moved by dE {dE:+.1f} dN {dN:+.1f}  (magenta film / green {ref})", fontsize=10)
    for a in ax:
        a.set_xticks(np.arange(cE - half, cE + half + 0.1, grid))
        a.set_yticks(np.arange(cN - half, cN + half + 0.1, grid))
        a.tick_params(labelsize=6)
        a.grid(color="yellow", lw=0.35, alpha=0.6)
        if abs(cE) <= half and abs(cN) <= half:
            a.plot(0, 0, "+", color="red", ms=12)
    fig.tight_layout()
    (OUTDIR / "compare").mkdir(parents=True, exist_ok=True)
    p = OUTDIR / "compare" / f"{sid}_{tag}.jpg"
    fig.savefig(p, dpi=64)
    plt.close(fig)
    return p


def _sample(img, pts):
    """Bilinear samples of a 0.5 m grid image at ground points (..., 2) = (E, N)."""
    ctr = (N - 1) / 2
    u = (ctr + pts[..., 0] / MPP).astype(np.float32)
    v = (ctr - pts[..., 1] / MPP).astype(np.float32)
    return cv2.remap(img, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)


def profiles(img, cE, cN, az, length, width, dp=0.25, ds=0.5):
    """Cross-section of a linear feature (road/track/fence/edge) with azimuth az (deg from north): median over
    `length` m along the feature of the luminance at perpendicular offsets -width..width (positive = to the right
    of the direction of travel, i.e. along n = (cos az, -sin az))."""
    t = np.array([math.sin(math.radians(az)), math.cos(math.radians(az))])
    n = np.array([math.cos(math.radians(az)), -math.sin(math.radians(az))])
    s = np.arange(-length / 2, length / 2 + 1e-6, ds)
    p = np.arange(-width, width + 1e-6, dp)
    pts = np.array([cE, cN]) + s[:, None, None] * t + p[None, :, None] * n
    L = lum(img)
    L = cv2.GaussianBlur(L, (0, 0), 1.0)
    vals = _sample(L, pts)
    vals[vals <= 0] = np.nan
    return p, np.nanmedian(vals, axis=0), n


def refine_az(img, cE, cN, az0, length, width, span=6.0):
    best = None
    for az in np.arange(az0 - span, az0 + span + 1e-6, 0.5):
        p, pr, _ = profiles(img, cE, cN, az, length, width)
        g = np.nanmax(np.abs(np.gradient(pr)))
        if best is None or g > best[0]:
            best = (g, az)
    return best[1]


def profile_offset(sid, cE, cN, az0, length=60.0, width=25.0, search=12.0, sigma_m=None, label="", draw=True):
    """Perpendicular offset of a linear ground feature between the film (method's affine) and NSW: the lag that
    best correlates the two cross-section edge profiles (derivatives of the median luminance profile, so the
    polarity/brightness of each image does not matter: |d/dp| is correlated). Returns the offset along the
    feature normal n in metres such that film content at p appears in NSW at p + off*n (0 = perfect)."""
    man = manifest()
    r = man.loc[sid]
    f, nw, es = load_trio(sid)
    az = refine_az(nw, cE, cN, az0, length, width)
    p, pf, n = profiles(f, cE, cN, az, length, width + search)
    _, pn, _ = profiles(nw, cE, cN, az, length, width + search)
    _, pe, _ = profiles(es, cE, cN, az, length, width + search)
    sg = (sigma_m or max(1.0, float(r.gsd_height_m))) / 0.25
    def edge(x):
        x = np.nan_to_num(x, nan=np.nanmedian(x))
        x = cv2.GaussianBlur(x.reshape(1, -1).astype(np.float32), (0, 0), sg).ravel()
        return np.abs(np.gradient(x))
    ef, en, ee = edge(pf), edge(pn), edge(pe)
    core = np.abs(p) <= width
    lags = np.arange(-search, search + 1e-6, 0.25)
    def best_lag(a, b):
        sc = []
        for lg in lags:
            k = int(round(lg / 0.25))
            bb = np.roll(b, -k)          # b shifted so that b(p + lag) aligns with a(p)
            x, y = a[core], bb[core]
            x, y = x - x.mean(), y - y.mean()
            sc.append(float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-9)))
        sc = np.array(sc)
        i = int(np.argmax(sc))
        return float(lags[i]), float(sc[i]), sc
    lag_n, sc_n, curve_n = best_lag(ef, en)
    lag_e, sc_e, _ = best_lag(ef, ee)
    out = dict(sample_id=sid, label=label, cE=cE, cN=cN, az=az, length=length, off_nsw_m=lag_n, corr_nsw=sc_n,
               corr_at_zero=float(curve_n[np.argmin(np.abs(lags))]), off_esri_m=lag_e, corr_esri=sc_e,
               nE=float(n[0]), nN=float(n[1]))
    if draw:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(20, 5.2))
        half = max(width, length / 2) + 5
        ax[0].imshow(crop(nw, half, cE, cN), extent=(cE - half, cE + half, cN - half, cN + half))
        ax[1].imshow(stretch(crop(f, half, cE, cN)), extent=(cE - half, cE + half, cN - half, cN + half))
        t = np.array([math.sin(math.radians(az)), math.cos(math.radians(az))])
        for a in ax[:2]:
            for sgn in (-1, 1):
                q0 = np.array([cE, cN]) + sgn * width * n - length / 2 * t
                q1 = np.array([cE, cN]) + sgn * width * n + length / 2 * t
                a.plot([q0[0], q1[0]], [q0[1], q1[1]], "c-", lw=0.8)
            q0, q1 = np.array([cE, cN]) - length / 2 * t, np.array([cE, cN]) + length / 2 * t
            a.plot([q0[0], q1[0]], [q0[1], q1[1]], "y--", lw=0.6)
            a.plot(0, 0, "r+", ms=12) if abs(cE) < half and abs(cN) < half else None
        ax[0].set_title(f"{sid} NSW  [{label}] az {az:.1f}")
        ax[1].set_title(f"film (method)  normal n = ({n[0]:+.2f} E, {n[1]:+.2f} N)")
        z = lambda x: (x - np.nanmean(x[core])) / (np.nanstd(x[core]) + 1e-6)
        ax[2].plot(p, z(pn), "g-", label="NSW profile")
        ax[2].plot(p, z(pf), "m-", label="film profile (as delivered)")
        ax[2].plot(p + lag_n, z(pf), "m:", label=f"film moved {lag_n:+.2f} m along n")
        ax[2].plot(p, z(pe) - 3, color="0.5", label="Esri profile (offset -3)")
        ax[2].axvline(0, color="r", lw=0.5)
        ax[2].set_xlim(-width, width)
        ax[2].set_xlabel("perpendicular offset p (m) along n")
        ax[2].set_title(f"edge-profile corr: best {sc_n:.2f} at {lag_n:+.2f} m; at 0: {out['corr_at_zero']:.2f}; "
                        f"Esri {lag_e:+.2f} m")
        ax[2].legend(fontsize=8)
        fig.tight_layout()
        (OUTDIR / "profiles").mkdir(parents=True, exist_ok=True)
        fig.savefig(OUTDIR / "profiles" / f"{sid}_{label.replace(' ', '_')}.jpg", dpi=60)
        plt.close(fig)
    return out


def tree_sheet(ids, half=40.0, tag="A"):
    """Contact sheet for judging whether the sampled tree is identifiable in the film: per tree, film (method's
    chip framing) | NSW | Esri | film magenta / NSW green, +-half m around the GPS point, 10 m grid; the arrow is
    the predicted radial lean of a 20 m crown top in the film (crown_lean_m_per_20m_tree, crown_lean_azimuth_deg)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    man, res = manifest(), area_results()
    fig, ax = plt.subplots(len(ids), 4, figsize=(17, 4.3 * len(ids)), squeeze=False)
    for k, sid in enumerate(ids):
        r = man.loc[sid]
        f, nw, es = load_trio(sid)
        fl, nl = stretch(lum(crop(f, half))), stretch(lum(crop(nw, half)))
        ims = [stretch(crop(f, half)), crop(nw, half), crop(es, half), np.dstack([fl, nl, fl])]
        st = "SUCCESS" if bool(res.loc[sid, "success"]) else "FAILED"
        tt = [f"{sid} film {int(r.year)} 1:{int(r.scale_den)} [{st}]", f"NSW {r.ref_date}", "Esri", "film mag / NSW green"]
        lean, az = float(res.loc[sid, "crown_lean_m_per_20m_tree"]), float(res.loc[sid, "crown_lean_azimuth_deg"])
        for a, im, t in zip(ax[k], ims, tt):
            a.imshow(im, extent=(-half, half, -half, half), interpolation="lanczos")
            a.set_xticks(np.arange(-half, half + 0.1, 10))
            a.set_yticks(np.arange(-half, half + 0.1, 10))
            a.tick_params(labelsize=6)
            a.grid(color="yellow", lw=0.3, alpha=0.5)
            a.plot(0, 0, "+", color="red", ms=14, mew=1.2)
            a.set_title(t, fontsize=9)
        ax[k][0].annotate("", xy=(lean * math.sin(math.radians(az)), lean * math.cos(math.radians(az))), xytext=(0, 0),
                          arrowprops=dict(arrowstyle="->", color="cyan", lw=1.2))
    fig.tight_layout()
    (OUTDIR / "trees").mkdir(parents=True, exist_ok=True)
    p = OUTDIR / "trees" / f"tree_sheet_{tag}.jpg"
    fig.savefig(p, dpi=62)
    plt.close(fig)
    return p


# ------------------------------------------------------------------ per-tree verdicts
# Visual / feature judgements made from the panels, tree sheets, feature_check, shift_compare and profile_offset
# figures under output/prompt9_film_pilot/verify_area/ (2026-09-29). err = best estimate of the GROUND registration
# error at the tree (m, vs NSW LPI_Imagery_Best), lo/hi = plausible range; conf = confidence in that estimate;
# ident = can the sampled individual's crown be pointed to in the film (yes / no / unsure).
JUDGE = {
    "MON0139": dict(err=4.5, lo=3, hi=6, conf="medium", ident="yes",
                    ev="tree window NCC/NMI (-4.0,+0.0) spread 1.4 m, Esri closure 0.5 m; track NW: film track 4-5 m SE of "
                       "modern, aligns after (-4.6,+0.8); the two isolated paddock trees at the point sit ~5 m E in the film",
                    crown="film crown pair ~5 m E of modern pair (= ground offset); identifiable"),
    "J358": dict(err=0.5, lo=0, hi=3, conf="high", ident="unsure",
                 ev="tree window NCC/NMI (+0.5,+0.1) spread 1.3 m, distinct peaks (2.2x), Esri closure 1.5 m; 440 m window "
                    "0.5-2.6 m; 600 m overview: scattered crowns and N road coincide",
                 crown="1:50k, JPEG 8x8 blocks visible; crowns are blobs; the crown at the point cannot be singled out"),
    "DDA67": dict(err=2.0, lo=1, hi=3, conf="high", ident="unsure",
                  ev="tree window (-0.4,+1.7) spread 0.2 m; building N (+0.1,+2.5) and buildings SE (+0.0,+1.9) NCC with "
                     "distinct peaks, NMI agrees; building walls coincide in the composite",
                  crown="campus trees changed 1993-2018 (and site redeveloped by 2026); individual not identifiable with confidence"),
    "NSW0175": dict(err=1.5, lo=1, hi=5, conf="medium", ident="no",
                    ev="tree window (-1.0,+0.9) spread 1.4 m, Esri closure 0.6 m despite a 12.6 m Esri-NSW offset; N-S track "
                       "N cross-section -0.75 m (corr 0.73); highway/fence cross-sections ambiguous (+-5-12 m, edge swapping)",
                    crown="continuous woodland at 1:50k; individual crown not separable"),
    "J365": dict(err=6.0, lo=2, hi=9, conf="low", ident="no",
                 ev="tree window (-3.6,+6.0)=7.0 m but weak peaks (score 0.11-0.13); N-S forest track at the tree: film track "
                    "4-10 m E of modern on 6 of 6 segments y=20-120 m (median ~5.8 m, corr 0.5-0.8, corr at 0 ~0), ~0 m "
                    "further N; 440 m window NCC 2.1 m; plantation and clearing changed 1998-2014",
                 crown="woodland in 1998, plantation edge in 2014; tree not identifiable"),
    "NSW0001": dict(err=1.0, lo=0, hi=2, conf="high", ident="no",
                    ev="tree window (-0.5,-0.8) spread 0.7 m, Esri closure 1.1 m; dam W (-0.4,-0.3), farm buildings S "
                       "(+1.9,+1.2), road NE (+1.3,+0.7); forest-edge cross-section +1.25 m (corr 0.97)",
                    crown="canopy patch at 1:50k with JPEG blocks; individual not separable"),
    "NSW0264": dict(err=1.5, lo=1, hi=4, conf="medium", ident="unsure",
                    ev="tree window (-1.4,-0.4) spread 1.3 m, Esri closure 0.9 m; isolated paddock tree S (+3.4,+1.1) distinct "
                       "(0.79 vs 0.46); road W and gully edges coincide by eye; road cross-sections noisy (edge swapping)",
                    crown="roadside tree row; the individual crown is not separable at 1:50k"),
    "JAZ_76": dict(err=5.0, lo=2, hi=10, conf="low", ident="unsure",
                   ev="perpendicular to the road at the tree: 2-3 m vs Esri (cross-sections corr 0.84-0.95, x=-200..0) and "
                      "~3.4 m vs NSW; along-road component unconstrained by ground features; tree window NCC 1.6-4.5 m but "
                      "NMI 9-12 m (spread 4.5 m); 440 m window 1.8-2.7 m",
                   crown="crown at the point sits ~8 m W of the modern crown (opposite to the predicted 6.5 m ESE lean) - "
                         "either an along-road registration error or crown change"),
    "Gund16": dict(err=1.0, lo=0, hi=3, conf="high", ident="unsure",
                   ev="tree window (+0.8,+0.3) spread 1.2 m, Esri closure 0.2 m; highway E (-1.8,+0.9); old Hume carriageway "
                      "cross-section -1.5 m (corr 0.70); gully edges coincide",
                   crown="crown cluster at the point is ~10 m W in the film (predicted lean 5.9 m/20 m tree to 248 deg + "
                         "reference lean/shadow); crowns elsewhere also +9-13 m; ground registered, crowns not"),
    "NSW0129": dict(err=3.5, lo=1, hi=5.5, conf="medium", ident="yes",
                    ev="tree window median (-1.2,+0.5) but estimators disagree (spread 15 m: road-parallel ambiguity); 150 m "
                       "NCC/NMI ~5 m N; 440 m NCC (+2.3,+2.5); isolated paddock crowns 3-5 m NE in the film, consistent "
                       "with the predicted 8.8 m/20 m lean to the N",
                    crown="large roadside crown at the point in both, film crown ~5 m NE (lean); identifiable"),
    "NSW0347": dict(err=6.0, lo=4.5, hi=7, conf="medium", ident="no",
                    ev="tree window NCC/NMI at 75 and 150 m all ~(+5.6,+1.9), spread 0.7 m; road SW NCC (+6.0,+1.9) NMI "
                       "(+6.3,+2.3); road-track junction NCC (+6.5,+2.4) NMI (+6.7,+3.8); 440 m window (+4.1..4.4,+1.3); "
                       "3x3 field mostly (+2..6,+1..3). Esri unusable (forest cleared by 2026)",
                    crown="dense forest at 1:50k; tree not identifiable"),
    "NSW0515": dict(err=3.0, lo=1, hi=5, conf="low", ident="no",
                    ev="across the E-W road at the tree ~1 m (cross-section corr 0.74, 0.62 at zero); along-road component "
                       "weakly constrained: N-S tree row W -4.2 m, isolated paddock trees (-3.1,-2.1) and (+2.9,+3.1); 440 m "
                       "window 1.2-2.5 m; window estimates are road-parallel ambiguous",
                    crown="1997 film shows no distinct crown at the point (heavily JPEG-blocked 1:50k)"),
    "NSW0003": dict(err=1.0, lo=0, hi=3, conf="medium", ident="no",
                    ev="tree window (-0.3,-0.2) spread 1.3 m; clearing edge E coincides by eye (NMI (-0.7,-2.0)); N-S track S "
                       "coincides across-track; 440 m window 0.3-2.9 m",
                    crown="dense woodland at 1:50k; tree not identifiable"),
    "NSW0582": dict(err=2.0, lo=1, hi=4, conf="medium", ident="unsure",
                    ev="tree window (-1.0,+1.6) spread 0.9 m; dam NE coincides by eye (~2 m); paddock tree SW: the modern dead "
                       "stump sits in the W part of the 1998 crown (NCC (+0.3,-2.0)); road/creek crossing (-1.2,+0.9)",
                    crown="cluster at the road-creek crossing; 1998 crowns much smaller; individual uncertain"),
    "MON0319": dict(err=1.5, lo=1, hi=4, conf="medium", ident="unsure",
                    ev="tree window (-0.1,-1.5) spread 0.7 m; road cross-section at the tree +1.25 m (corr 0.62); dam NE "
                       "within ~3 m by eye; 440 m window ~2 m",
                    crown="roadside crowns; predicted lean 12.8 m/20 m tree to the E (largest in the set)"),
    "NSW0201": dict(err=2.0, lo=1, hi=3, conf="high", ident="unsure",
                    ev="tree window (-1.7,+1.0) spread 0.2 m, Esri closure 1.4 m; trees W (-1.4,+1.1) distinct (0.64 vs 0.35); "
                       "roadside crowns coincide; the road surface itself moved within the reserve (gravel -> sealed)",
                    crown="roadside tree line visible; individual crown not separable at 1:50k"),
    "NSW0740": dict(err=1.0, lo=0, hi=2, conf="high", ident="yes",
                    ev="tree window (-0.8,+0.0) spread 0.5 m; road cross-section -0.5 m (corr 0.69, 0.66 at zero); row trees N "
                       "(-0.9,-2.6) distinct",
                    crown="isolated crown in the roadside row at the point in both; identifiable"),
    "NSW0235": dict(err=3.0, lo=2, hi=4.5, conf="high", ident="unsure",
                    ev="tree window (-2.2,+2.2) spread 0.5 m, Esri closure 1.5 m; road cross-section at the tree -3.75 m "
                       "(corr 0.92) -> (-2.8,+2.5), agrees with the window",
                    crown="roadside crowns at 1:50k; paddock crowns +6-9 m (shadow direction bias)"),
    "NSW0296": dict(err=3.5, lo=2, hi=5, conf="medium", ident="no",
                    ev="tree window (-3.0,-2.0) spread 0.6 m; 440 m window (-2.1..-2.9,-1.6..-1.9); road cross-section at the "
                       "tree +0.75 m (corr 0.56); features 150-250 m away disagree (road curve +8 E, house -10 E: change)",
                    crown="point is open ground in 2017, 1998 crowns lie W; predicted lean 10.9 m/20 m tree to the W"),
    "NSW0375": dict(err=1.0, lo=0, hi=2.5, conf="high", ident="no",
                    ev="tree window (+0.8,+0.3) spread 0.3 m; isolated pond-side crown NW (-1.1,-2.5) distinct (0.72 vs 0.54); "
                       "forest edge W (-1.0,+1.0); the graded track is ~5 m off along its whole length (road re-made)",
                    crown="woodland at 1:50k; tree not identifiable"),
}


def pass_at(J, t):
    """yes: the whole plausible range is within t (+0.5 m reading tolerance), or the best estimate is within t with
    medium/high confidence; no: the range is entirely beyond t, or the estimate is beyond t with medium/high
    confidence; otherwise unsure."""
    if J["hi"] <= t + 0.5:
        return "yes"
    if J["lo"] > t:
        return "no"
    if J["conf"] != "low":
        return "yes" if J["err"] <= t else "no"
    return "unsure"


def cmd_table():
    """Per-tree summary: quantitative tree-window estimates + the visual/feature judgement -> CSV."""
    man, res = manifest(), area_results()
    m = pd.read_csv(WORK / "measure.csv")
    w = pd.read_csv(WORK / "measure_220.csv").set_index("sample_id")
    pl = pd.read_csv(WORK / "plumbing.csv").set_index("sample_id")
    fm = pd.read_csv(WORK / "fetch_meta.csv").set_index("sample_id")
    rows = []
    for sid, r in man.iterrows():
        g = m[m.sample_id == sid]
        V = []
        for kind in ("ncc_grad", "nmi"):
            for half in (75.0, 150.0):
                q = g[(g.ref == "nsw") & (g.kind == kind) & (g.half == half)].iloc[0]
                V.append([q.dE, q.dN])
        V = np.array(V)
        med = np.nanmedian(V, axis=0)
        spread = float(np.nanmedian(np.hypot(*(V - med).T)))
        E = []
        for kind in ("ncc_grad", "nmi"):
            for half in (75.0, 150.0):
                q = g[(g.ref == "esri") & (g.kind == kind) & (g.half == half)].iloc[0]
                E.append([q.dE, q.dN])
        emed = np.nanmedian(np.array(E), axis=0)
        ev = g[g.kind == "esri_vs_nsw"].iloc[0]
        closure = float(np.hypot(*(emed - (med - np.array([ev.dE, ev.dN])))))
        J = JUDGE[sid]
        ok = bool(res.loc[sid, "success"])
        rows.append(dict(
            sample_id=sid, species=r.species, landscape=r.landscape, scale_den=int(r.scale_den), year=int(r.year),
            film_gsd_m=round(float(r.gsd_height_m), 2), method_success=ok,
            method_caution=isinstance(res.loc[sid, "caution"], str) and ok,
            method_resid_rmse_m=round(float(res.loc[sid, "resid_rmse_final_m"]), 2),
            method_tree_se_m=round(float(res.loc[sid, "tree_se_final_m"]), 2),
            err_est_m=J["err"], err_lo_m=J["lo"], err_hi_m=J["hi"], err_confidence=J["conf"],
            pass_5m=pass_at(J, 5.0), pass_10m=pass_at(J, 10.0),
            tree_identifiable=J["ident"],
            win_dE_m=round(float(med[0]), 2), win_dN_m=round(float(med[1]), 2), win_err_m=round(float(np.hypot(*med)), 2),
            win_spread_m=round(spread, 2), win440_ncc_m=round(float(np.hypot(w.loc[sid, "ncc_dE"], w.loc[sid, "ncc_dN"])), 2),
            esri_vs_nsw_m=round(float(np.hypot(ev.dE, ev.dN)), 2), esri_closure_m=round(closure, 2),
            crown_lean_m_per_20m=round(float(res.loc[sid, "crown_lean_m_per_20m_tree"]), 1),
            crown_lean_az_deg=round(float(res.loc[sid, "crown_lean_azimuth_deg"])),
            nsw_ref_date=fm.loc[sid, "nsw_date"], esri_src_date=str(fm.loc[sid, "esri_src_date"]),
            chip_matches_own_resample=bool(pl.loc[sid, "chip_vs_resample_shift_m"] < 0.05),
            tif_centre_err_m=round(float(pl.loc[sid, "tif_centre_err_m"]), 4),
            silent_failure_5m=("yes" if pass_at(J, 5.0) == "no" else ("unsure" if pass_at(J, 5.0) == "unsure" else "no"))
            if ok else "n/a (method failed)",
            silent_failure_10m=("yes" if pass_at(J, 10.0) == "no" else ("unsure" if pass_at(J, 10.0) == "unsure" else "no"))
            if ok else "n/a (method failed)",
            evidence=J["ev"], crown_note=J["crown"]))
    out = pd.DataFrame(rows)
    out.to_csv(CSV, index=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--at", nargs="*", type=float)
    ap.add_argument("--half", type=float, default=25.0)
    ap.add_argument("--grid", type=float, default=5.0)
    a = ap.parse_args()
    if a.cmd == "fetch":
        cmd_fetch(a.only)
    elif a.cmd == "film":
        cmd_film(a.only)
    elif a.cmd == "measure":
        cmd_measure(a.only)
    elif a.cmd == "panels":
        cmd_panels(a.only)
    elif a.cmd == "zoom":
        print(cmd_zoom(a.only[0], a.at[0], a.at[1], a.half, a.grid))
    elif a.cmd == "sheets":
        ids = manifest().index.tolist()
        for i in range(0, len(ids), 4):
            print(tree_sheet(ids[i:i + 4], tag=str(i // 4)))
    elif a.cmd == "table":
        print(cmd_table().drop(columns=["evidence", "crown_note"]).to_string())


if __name__ == "__main__":
    main()
