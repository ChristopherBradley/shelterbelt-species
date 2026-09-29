"""Independent, adversarial check of Method A (p9_film_geo_features) ACCURACY AT THE TREE.

    python -m treespec.p9_film_verify_features fetch      # independent modern reference (Esri World Imagery)
    python -m treespec.p9_film_verify_features warp       # film re-warped through the method's transform, +-600 m
    python -m treespec.p9_film_verify_features measure    # area-based offsets at the tree + nulls
    python -m treespec.p9_film_verify_features panels     # visual panels for manual feature picks / identifiability
    python -m treespec.p9_film_verify_features table      # merge automatic + manual -> verify_features.csv

What is tested. Method A delivers, per tree, a 2x3 affine A_scan_to_ground (full-res scan px -> ground E, N metres
relative to the tree) and a 150 m north-up film chip cut through it. If the transform is right, a ground feature at
(E, N) in the modern image appears at the same (E, N) in the film chip. The error at the tree is the displacement
e = (film position - modern position) of stable ground features near the tree.

Nothing from the method's matching is reused: no keypoints, inliers, residuals or self-check numbers. Only the final
transform being tested and the scan it applies to.

CHECK 1 (automatic, area-based): doubled-angle ORIENTATION CORRELATION between the film (re-warped through the method's
transform onto a +-600 m, 0.5 m/px north-up grid) and a modern reference template centred on the tree:
  * the gradient orientation is doubled (z^2/|z|^2), so it is invariant to contrast polarity (a bright gravel road in
    1997 that is a dark sealed road today still matches), weighted softly by gradient magnitude;
  * templates of +-100 m and +-60 m around the tree, searched over +-60 m of shift;
  * two modern references: (a) the method's own 0.5 m NSW chip reference (ref_400m, LPI_Imagery_Best: the image the
    film chip is shown against), and (b) an INDEPENDENT one, Esri World Imagery exported on the same EPSG:3857 grid
    (different product / date / orthorectification in most places);
  * significance against two nulls: LOCAL (same film, windows displaced 220 m in 8 directions; keeps the landscape's
    texture) and CROSS-TREE (the tree's reference template against the other trees' films);
  * the estimator's sign / units are validated by a synthetic shift (the film shifted by a known vector must change the
    estimate by exactly that vector).
CHECK 2 (manual): side-by-side panels (film | NSW | Esri, +-100 m and +-30 m, 10/20 m grids) viewed by eye; distinct
ground features (road junctions, bends, dam walls, buildings, track crossings) picked in both, and the displacement read
off; the sampled tree judged identifiable in the film or not. Picks live in MANUAL below with a note on each.

Outputs: output/prompt9_film_pilot/verify_features.csv (one row per tree) and
output/prompt9_film_pilot/verify_features/ (panels, per-tree correlation surfaces, auto_offsets.csv, nulls.csv).
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import requests
from scipy import ndimage, signal

ROOT = Path("/g/data/xe2/cb8590/repos/tree-species-full-nora-opus")
MANIFEST = ROOT / "output/prompt9_film_pilot/tables/pilot_manifest.csv"
FEAT = ROOT / "output/prompt9_film_pilot/features"
OUT = ROOT / "output/prompt9_film_pilot/verify_features"
CSV = ROOT / "output/prompt9_film_pilot/verify_features.csv"
WORK = Path("/scratch/xe2/jb5097/tree-species-full-nora/p9_film/verify_features")
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0 Safari/537.36"}
R_EARTH = 6378137.0
ESRI_EXPORT = "https://services.arcgisonline.com/arcgis/rest/services/World_Imagery/MapServer/export"
WB_CONFIG = "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"

RES = 0.5                 # m/px of every grid used here
FILM_HALF = 600.0         # film re-warped over +-600 m (room for the local null windows)
REF_HALF = 200.0          # both modern references cover +-200 m (NSW ref_400m is +-200 m at 0.5 m/px)
SEARCH = 60.0             # shift search (m)
TEMPLATES = (100.0, 60.0) # template half-widths (m)
NULL_OFF = 220.0          # local-null window displacement (m)
TXT = {c: str for c in ("film", "folder", "run", "frame", "image_name", "sample_id", "rotation")}


# ------------------------------------------------------------------ geometry
def merc(lon, lat):
    return R_EARTH * math.radians(lon), R_EARTH * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def grid_px_to_ground(res, half):
    """3x3: north-up grid pixel (col, row), OpenCV centres at integers -> ground (E, N) m relative to the tree."""
    return np.array([[res, 0, -half + res / 2], [0, -res, half - res / 2], [0, 0, 1.0]])


def manifest():
    m = pd.read_csv(MANIFEST, dtype=TXT)
    return m.set_index("sample_id", drop=False)


def per_tree(sid):
    return json.loads((FEAT / "per_tree" / f"{sid}.json").read_text())


def transform_of(j):
    """The transform the method committed to for the chip: A_scan_to_ground (successes and failed-with-chip).
    None when the method produced no chip."""
    a = j.get("A_scan_to_ground")
    if a is None or not j.get("chip_png"):
        return None
    return np.vstack([np.asarray(a, float), [0, 0, 1.0]])


# ------------------------------------------------------------------ fetch: independent modern reference
def export_esri(lon, lat, half, res, out):
    import rasterio
    from rasterio.transform import from_bounds
    mx, my = merc(lon, lat)
    hw = half / math.cos(math.radians(lat))
    n = int(round(2 * half / res))
    bbox = (mx - hw, my - hw, mx + hw, my + hw)
    if out.exists():
        return "cached"
    for k in range(4):
        try:
            r = requests.get(ESRI_EXPORT, headers=UA, timeout=120, params=dict(
                bbox=",".join(f"{v:.4f}" for v in bbox), bboxSR=3857, imageSR=3857, size=f"{n},{n}",
                format="jpg", f="image"))
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
                from PIL import Image
                arr = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
                if arr.shape[:2] != (n, n):
                    return f"size mismatch {arr.shape}"
                out.parent.mkdir(parents=True, exist_ok=True)
                with rasterio.open(out, "w", driver="GTiff", width=n, height=n, count=3, dtype="uint8",
                                   crs="EPSG:3857", transform=from_bounds(*bbox, n, n), compress="deflate") as ds:
                    ds.write(np.moveaxis(arr, 2, 0))
                return "ok"
        except requests.RequestException:
            pass
        time.sleep(3 * (k + 1))
    arr = esri_tiles(mx, my, hw, n)
    if arr is None:
        return "failed"
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out, "w", driver="GTiff", width=n, height=n, count=3, dtype="uint8",
                       crs="EPSG:3857", transform=from_bounds(*bbox, n, n), compress="deflate") as ds:
        ds.write(np.moveaxis(arr, 2, 0))
    return "ok (z18 tiles)"


ESRI_TILE = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def esri_tiles(mx, my, hw, n, z=18):
    """Fallback when the export endpoint errors: stitch z18 tiles (z19 is a "Map data not yet available" placeholder
    in rural NSW; z18 reproduces the export to 0.3 m on J358) and resample exactly onto the square
    EPSG:3857 grid (mx +- hw, my +- hw) of n x n px (pixel-area convention, as the export)."""
    from PIL import Image
    res = 2 * math.pi * R_EARTH / (256 * 2 ** z)
    tx = lambda x: (x + math.pi * R_EARTH) / (256 * res)
    ty = lambda y: (math.pi * R_EARTH - y) / (256 * res)
    c0, c1, r0, r1 = int(tx(mx - hw)), int(tx(mx + hw)), int(ty(my + hw)), int(ty(my - hw))
    canvas = np.zeros(((r1 - r0 + 1) * 256, (c1 - c0 + 1) * 256, 3), np.uint8)
    for c in range(c0, c1 + 1):
        for r in range(r0, r1 + 1):
            ok = False
            for k in range(3):
                try:
                    q = requests.get(ESRI_TILE.format(z=z, y=r, x=c), headers=UA, timeout=60)
                    if q.status_code == 200 and q.headers.get("content-type", "").startswith("image"):
                        canvas[(r - r0) * 256:(r - r0 + 1) * 256, (c - c0) * 256:(c - c0 + 1) * 256] = \
                            np.asarray(Image.open(io.BytesIO(q.content)).convert("RGB"))
                        ok = True
                        break
                except requests.RequestException:
                    pass
                time.sleep(2 * (k + 1))
            if not ok:
                return None
    # output px (i, j) centre -> mercator -> canvas continuous px (pixel-area: centre of canvas px k is k + 0.5)
    step = 2 * hw / n
    x0 = mx - hw + step / 2
    y0 = my + hw - step / 2
    # canvas x_cv (centres at integers) = 256 * tx(x) - c0*256 - 0.5  (tx is the continuous TILE index)
    M = np.array([[step / res, 0, (256 * tx(x0) - c0 * 256 - 0.5)],
                  [0, step / res, (256 * ty(y0) - r0 * 256 - 0.5)]])
    canvas = cv2.GaussianBlur(canvas, (0, 0), 0.5 * step / res)          # anti-alias before the ~2x reduction
    return cv2.warpAffine(canvas, M, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def esri_meta(lon, lat):
    """Source date / resolution / product of the current World Imagery at the point (latest Wayback release)."""
    try:
        cfg = requests.get(WB_CONFIG, headers=UA, timeout=60).json()
        import re
        rels = sorted(((re.search(r"(\d{4}-\d{2}-\d{2})", v["itemTitle"]).group(1), v["metadataLayerUrl"])
                       for v in cfg.values()), reverse=True)
        url = rels[0][1]
        mx, my = merc(lon, lat)
        for layer in (4, 5, 6, 7):
            q = requests.get(f"{url}/{layer}/query", headers=UA, timeout=60, params=dict(
                geometry=f"{mx},{my}", geometryType="esriGeometryPoint", inSR=3857,
                outFields="SRC_DATE,SRC_RES,SRC_DESC,NICE_NAME", returnGeometry="false", f="json")).json()
            fs = q.get("features") or []
            if fs:
                a = fs[0]["attributes"]
                d = a.get("SRC_DATE")
                return dict(esri_release=rels[0][0], esri_src_date=str(d), esri_src_res_m=a.get("SRC_RES"),
                            esri_product=a.get("NICE_NAME") or a.get("SRC_DESC"))
    except Exception as e:                                  # noqa: BLE001 - metadata is informative only
        return dict(esri_release=None, esri_src_date=None, esri_src_res_m=None, esri_product=f"meta error {e}")
    return dict(esri_release=None, esri_src_date=None, esri_src_res_m=None, esri_product=None)


def fetch():
    m = manifest()
    rows = []
    for sid, r in m.iterrows():
        st = export_esri(float(r.lon), float(r.lat), REF_HALF, RES, WORK / "esri" / f"{sid}_esri.tif")
        meta = esri_meta(float(r.lon), float(r.lat))
        rows.append(dict(sample_id=sid, esri_status=st) | meta)
        print(sid, st, meta, flush=True)
        time.sleep(0.5)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "esri_meta.csv", index=False)


# ------------------------------------------------------------------ film re-warp through the method's transform
def read_scan_grey(path):
    import rasterio
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(path) as ds:
            a = ds.read()
    a = np.moveaxis(a, 0, 2).astype(np.float32)
    if a.max() > 255:                          # 12-bit scans
        a = a / 16.0
    if a.shape[2] >= 3:
        rgb = np.clip(a[:, :, :3], 0, 255).astype(np.uint8)
    else:
        rgb = np.repeat(np.clip(a, 0, 255).astype(np.uint8), 3, axis=2)
    return rgb


def warp_film(rgb, A, half=FILM_HALF, res=RES):
    n = int(round(2 * half / res))
    G = np.linalg.inv(A) @ grid_px_to_ground(res, half)          # grid px -> scan px
    out = cv2.warpAffine(rgb, G[:2], (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(0, 0, 0))
    valid = cv2.warpAffine(np.full(rgb.shape[:2], 255, np.uint8), G[:2], (n, n),
                           flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0)
    return out, valid


def warp():
    import rasterio
    m = manifest()
    (WORK / "film").mkdir(parents=True, exist_ok=True)
    rows = []
    for sid, r in m.iterrows():
        j = per_tree(sid)
        A = transform_of(j)
        if A is None:
            print(sid, "no chip / no transform from the method")
            rows.append(dict(sample_id=sid, rewarp_vs_chip_mad=np.nan))
            continue
        out = WORK / "film" / f"{sid}_film600.png"
        rgb = read_scan_grey(r.frame_file)
        fw, valid = warp_film(rgb, A)
        fw[valid == 0] = 0
        cv2.imwrite(str(out), fw[:, :, ::-1])
        cv2.imwrite(str(WORK / "film" / f"{sid}_valid600.png"), valid)
        # sanity: my re-warp must reproduce the method's own chip (GeoTIFF, scan radiometry) at the centre
        with rasterio.open(j["chip_tif"]) as ds:
            ch = np.moveaxis(ds.read(), 0, 2).astype(np.float32)
        n = ch.shape[0]
        c = fw.shape[0] // 2
        mine = fw[c - n // 2:c + n // 2, c - n // 2:c + n // 2].astype(np.float32)
        mad = float(np.median(np.abs(mine - ch)))
        # sub-pixel sanity: phase correlation of my centre vs the chip
        sh = cv2.phaseCorrelate(cv2.cvtColor(ch.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32),
                                cv2.cvtColor(mine.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32))[0]
        rows.append(dict(sample_id=sid, rewarp_vs_chip_mad=mad, rewarp_vs_chip_shift_px=float(np.hypot(*sh))))
        print(sid, f"re-warp vs chip: median |diff| {mad:.1f} DN, shift {np.hypot(*sh):.2f} px", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "rewarp_sanity.csv", index=False)


# ------------------------------------------------------------------ orientation correlation
def grey(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)


def field(g, valid, sigma_m, res=RES):
    """Doubled-angle gradient orientation field (polarity invariant), soft-weighted by gradient magnitude."""
    s = ndimage.gaussian_filter(g, sigma_m / res)
    gx = ndimage.sobel(s, axis=1)
    gy = ndimage.sobel(s, axis=0)
    z = gx + 1j * gy
    mag = np.abs(z)
    v = valid > 0
    med = float(np.median(mag[v])) if v.any() else 1.0
    w = mag / (mag + med + 1e-6)
    f = w * (z / (mag + 1e-9)) ** 2
    vv = ndimage.binary_erosion(v, iterations=int(3 * sigma_m / res) + 2)
    f[~vv] = 0
    return f


def oc_surface(F, T):
    """Normalised correlation Re(sum conj(T) F(x+s)) / (|T| |F_window|) for every valid shift of T inside F."""
    num = signal.correlate(F, T, mode="valid", method="fft").real
    e = np.abs(F) ** 2
    ones = np.ones(T.shape)
    den = np.sqrt(np.maximum(signal.correlate(e, ones, mode="valid", method="fft"), 1e-9) * (np.abs(T) ** 2).sum())
    return num / den


def peak(C, res=RES, excl_m=6.0):
    """Peak shift (m, E / N) with a parabolic sub-pixel refinement; secondary-peak ratio outside excl_m;
    robust z of the peak within the surface."""
    iy, ix = np.unravel_index(int(np.argmax(C)), C.shape)
    p = float(C[iy, ix])

    def sub(cm, c0, cp):
        d = cm - 2 * c0 + cp
        return 0.0 if d >= 0 else 0.5 * (cm - cp) / d
    dx = sub(C[iy, ix - 1], p, C[iy, ix + 1]) if 0 < ix < C.shape[1] - 1 else 0.0
    dy = sub(C[iy - 1, ix], p, C[iy + 1, ix]) if 0 < iy < C.shape[0] - 1 else 0.0
    cy, cx = (C.shape[0] - 1) / 2, (C.shape[1] - 1) / 2
    sE = (ix + dx - cx) * res
    sN = -(iy + dy - cy) * res
    yy, xx = np.mgrid[0:C.shape[0], 0:C.shape[1]]
    far = np.hypot(yy - iy, xx - ix) * res > excl_m
    p2 = float(C[far].max())
    med = float(np.median(C))
    mad = float(np.median(np.abs(C - med))) * 1.4826 + 1e-9
    edge = (ix in (0, C.shape[1] - 1)) or (iy in (0, C.shape[0] - 1))
    return dict(dE=sE, dN=sN, peak=p, second=p2, ratio=p2 / p if p > 0 else np.nan, z=(p - med) / mad,
                at_edge=bool(edge))


def crop(a, centre_px, half_px):
    cy, cx = centre_px
    return a[cy - half_px:cy + half_px, cx - half_px:cx + half_px]


def match(film_f, ref_f, half_t, off=(0.0, 0.0), search=SEARCH, res=RES):
    """Reference template of +-half_t m round the tree; film search window of +-(half_t + search) m centred on
    the tree + off (E, N m; off != 0 gives a local-null window). Returns the peak dict (shift of film relative to
    reference, m) and the surface."""
    hr = ref_f.shape[0] // 2
    T = crop(ref_f, (hr, hr), int(round(half_t / res)))
    hf = film_f.shape[0] // 2
    cx = hf + int(round(off[0] / res))
    cy = hf - int(round(off[1] / res))
    F = crop(film_f, (cy, cx), int(round((half_t + search) / res)))
    C = oc_surface(F, T)
    return peak(C, res), C


def load_ref(path):
    import rasterio
    with rasterio.open(path) as ds:
        a = np.moveaxis(ds.read(), 0, 2)
    return a[:, :, :3]


def measure():
    m = manifest()
    esri_ok = {}
    films, refs = {}, {}
    for sid, r in m.iterrows():
        fp = WORK / "film" / f"{sid}_film600.png"
        if not fp.exists():
            continue
        f = cv2.imread(str(fp))[:, :, ::-1]
        v = cv2.imread(str(WORK / "film" / f"{sid}_valid600.png"), cv2.IMREAD_GRAYSCALE)
        gsd = float(per_tree(sid).get("gsd_fit_m") or 1.0)
        sig = max(1.0, 0.6 * gsd)                   # smoothing matched to the film's resolution
        films[sid] = (grey(f), v, sig)
        nsw = load_ref(r.ref_400m_0p5m_path)
        refs[(sid, "nsw")] = grey(nsw)
        ep = WORK / "esri" / f"{sid}_esri.tif"
        if ep.exists():
            refs[(sid, "esri")] = grey(load_ref(ep))
            esri_ok[sid] = True
    rows, nulls = [], []
    (OUT / "surfaces").mkdir(parents=True, exist_ok=True)
    for sid, (fg, fv, sig) in films.items():
        Ff = field(fg, fv, sig)
        for src in ("nsw", "esri"):
            if (sid, src) not in refs:
                continue
            rg = refs[(sid, src)]
            Rf = field(rg, np.ones_like(rg, np.uint8), sig)
            for ht in TEMPLATES:
                pk, C = match(Ff, Rf, ht)
                # local null: same film, windows displaced NULL_OFF m in 8 directions
                ln = []
                for ang in range(0, 360, 45):
                    off = (NULL_OFF * math.sin(math.radians(ang)), NULL_OFF * math.cos(math.radians(ang)))
                    pn, _ = match(Ff, Rf, ht, off=off)
                    ln.append(pn["peak"])
                    nulls.append(dict(sample_id=sid, ref=src, half_t=ht, kind="local", angle=ang, peak=pn["peak"]))
                row = dict(sample_id=sid, ref=src, half_t=ht, sigma_m=sig) | pk | dict(
                    local_null_max=max(ln), local_null_mean=float(np.mean(ln)),
                    peak_over_local_null=pk["peak"] / max(ln))
                rows.append(row)
                np.save(OUT / "surfaces" / f"{sid}_{src}_{int(ht)}.npy", C.astype(np.float32))
                print(f"{sid} {src} +-{ht:.0f}: shift E {pk['dE']:+.1f} N {pk['dN']:+.1f} m |{math.hypot(pk['dE'], pk['dN']):.1f}| "
                      f"peak {pk['peak']:.3f} 2nd/1st {pk['ratio']:.2f} z {pk['z']:.1f} local-null max {max(ln):.3f}",
                      flush=True)
        # cross-tree null: this tree's references against every other tree's film (centred)
        for other, (og, ov, osig) in films.items():
            if other == sid:
                continue
            Fo = field(centre_crop(og, 240.0), centre_crop(ov, 240.0), sig)
            for src in ("nsw",):
                Rf = field(refs[(sid, src)], np.ones_like(refs[(sid, src)], np.uint8), sig)
                for ht in TEMPLATES:
                    pn, _ = match(Fo, Rf, ht)
                    nulls.append(dict(sample_id=sid, ref=src, half_t=ht, kind="cross", angle=np.nan, peak=pn["peak"],
                                      other=other))
    pd.DataFrame(rows).to_csv(OUT / "auto_offsets.csv", index=False)
    pd.DataFrame(nulls).to_csv(OUT / "nulls.csv", index=False)


def synthetic():
    """Sign / unit validation: shift the film by a known vector (np.roll on the +-600 m grid) and re-measure."""
    m = manifest()
    rows = []
    for sid in ("NSW0001", "Gund16", "NSW0740"):
        f = cv2.imread(str(WORK / "film" / f"{sid}_film600.png"))[:, :, ::-1]
        v = cv2.imread(str(WORK / "film" / f"{sid}_valid600.png"), cv2.IMREAD_GRAYSCALE)
        sig = max(1.0, 0.6 * float(per_tree(sid).get("gsd_fit_m") or 1.0))
        rg = grey(load_ref(m.loc[sid, "ref_400m_0p5m_path"]))
        Rf = field(rg, np.ones_like(rg, np.uint8), sig)
        base, _ = match(field(grey(f), v, sig), Rf, 100.0)
        for dE, dN in ((10.0, 0.0), (0.0, 10.0), (-7.5, 12.5)):
            # content moved east by dE and north by dN: columns +dE/res, rows -dN/res
            g2 = np.roll(np.roll(grey(f), int(round(dE / RES)), axis=1), -int(round(dN / RES)), axis=0)
            v2 = np.roll(np.roll(v, int(round(dE / RES)), axis=1), -int(round(dN / RES)), axis=0)
            pk, _ = match(field(g2, v2, sig), Rf, 100.0)
            rows.append(dict(sample_id=sid, applied_E=dE, applied_N=dN, measured_change_E=pk["dE"] - base["dE"],
                             measured_change_N=pk["dN"] - base["dN"]))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "synthetic_shift_test.csv", index=False)


def refcheck():
    """Are the method's two NSW references (2.5 km at 1 m, used for matching; 400 m at 0.5 m, used for the modern
    chip) on the same grid?  And how far is Esri from NSW at the tree?"""
    import rasterio
    m = manifest()
    rows = []
    for sid, r in m.iterrows():
        with rasterio.open(r.ref_2500m_1m_path) as ds:
            big = np.moveaxis(ds.read(), 0, 2)[:, :, :3]
        c = big.shape[0] // 2
        b = big[c - 200:c + 200, c - 200:c + 200]                 # +-200 m at 1 m
        b2 = cv2.resize(b, (800, 800), interpolation=cv2.INTER_CUBIC)   # 0.5 m; pixel-centre convention preserved
        small = load_ref(r.ref_400m_0p5m_path)
        F = field(grey(b2), np.ones((800, 800), np.uint8), 1.5)
        T = field(grey(small), np.ones((800, 800), np.uint8), 1.5)
        hr = 400
        C = oc_surface(crop(F, (hr, hr), 300), crop(T, (hr, hr), 260))
        pk = peak(C)
        row = dict(sample_id=sid, ref2500_minus_ref400_E=pk["dE"], ref2500_minus_ref400_N=pk["dN"],
                   ref2500_vs_400_peak=pk["peak"])
        ep = WORK / "esri" / f"{sid}_esri.tif"
        if ep.exists():
            E = field(grey(load_ref(ep)), np.ones((800, 800), np.uint8), 1.5)
            C2 = oc_surface(crop(E, (hr, hr), 300), crop(T, (hr, hr), 260))
            p2 = peak(C2)
            row |= dict(esri_minus_nsw_E=p2["dE"], esri_minus_nsw_N=p2["dN"], esri_vs_nsw_peak=p2["peak"],
                        esri_vs_nsw_ratio=p2["ratio"])
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "reference_consistency.csv", index=False)


# ------------------------------------------------------------------ visual panels
def stretch(rgb, valid=None):
    v = rgb.astype(np.float32)
    ok = v.sum(2) > 0 if valid is None else valid > 0
    if not ok.any():
        return rgb
    mm = v[ok].mean(0)
    v = v * (mm.mean() / np.maximum(mm, 1))
    a, z = np.percentile(v[ok], [1, 99])
    return np.clip((v - a) / max(z - a, 1) * 255, 0, 255).astype(np.uint8)


def gridded(img, half, step, D, label=None, origin=(0.0, 0.0), marks=()):
    """Resize a north-up +-half m image (centred at `origin` = (E, N) m from the tree) to D px, draw a grid every
    `step` m labelled in TREE-RELATIVE metres, the tree cross (if inside) and marks (list of (E, N, colour),
    tree-relative)."""
    im = cv2.resize(img, (D, D), interpolation=cv2.INTER_CUBIC if D > img.shape[0] else cv2.INTER_AREA).copy()
    s = D / (2 * half)
    oE, oN = origin
    for k in np.arange(-half, half + 1e-6, step):
        q = int(round((k + half) * s))
        cv2.line(im, (q, 0), (q, D - 1), (0, 255, 255) if abs(k + oE) < 1e-6 else (0, 255, 0), 1)
        cv2.line(im, (0, D - 1 - q), (D - 1, D - 1 - q), (0, 255, 255) if abs(k + oN) < 1e-6 else (0, 255, 0), 1)
        cv2.putText(im, f"{k + oE:+.0f}", (q + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)
        cv2.putText(im, f"{k + oN:+.0f}", (2, D - 1 - q - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)
    tx, ty = int(round((-oE + half) * s)), int(round((half + oN) * s))
    if 0 <= tx < D and 0 <= ty < D:
        cv2.drawMarker(im, (tx, ty), (255, 0, 0), cv2.MARKER_CROSS, 18, 1)
    for E, N, colr in marks:
        cv2.circle(im, (int(round((E - oE + half) * s)), int(round((half - (N - oN)) * s))), 6, colr, 2)
    if label:
        cv2.rectangle(im, (0, D - 22), (D, D), (0, 0, 0), -1)
        cv2.putText(im, label, (4, D - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return im


def centre_crop(a, half, res=RES):
    c = a.shape[0] // 2
    h = int(round(half / res))
    return a[c - h:c + h, c - h:c + h]


def panels(sids=None, halfs=((100.0, 20.0), (30.0, 5.0))):
    m = manifest()
    (OUT / "panels").mkdir(parents=True, exist_ok=True)
    for sid, r in m.iterrows():
        if sids and sid not in sids:
            continue
        fp = WORK / "film" / f"{sid}_film600.png"
        if not fp.exists():
            continue
        f = cv2.imread(str(fp))[:, :, ::-1]
        v = cv2.imread(str(WORK / "film" / f"{sid}_valid600.png"), cv2.IMREAD_GRAYSCALE)
        nsw = load_ref(r.ref_400m_0p5m_path)
        ep = WORK / "esri" / f"{sid}_esri.tif"
        esri = load_ref(ep) if ep.exists() else np.zeros_like(nsw)
        for half, step in halfs:
            D = 620
            fs = stretch(centre_crop(f, half), centre_crop(v, half))
            row = np.hstack([gridded(fs, half, step, D, f"FILM {r.year} {sid}"), np.full((D, 6, 3), 255, np.uint8),
                             gridded(centre_crop(nsw, half), half, step, D, f"NSW {r.ref_date}"),
                             np.full((D, 6, 3), 255, np.uint8),
                             gridded(centre_crop(esri, half), half, step, D, "ESRI current")])
            cv2.imwrite(str(OUT / "panels" / f"{sid}_pm{int(half)}.jpg"), row[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])


def window(a, cE, cN, half, res=RES):
    """Sub-window of a tree-centred north-up grid, centred on (cE, cN) m, +-half m (None if outside)."""
    c = a.shape[0] // 2
    cx, cy = c + int(round(cE / res)), c - int(round(cN / res))
    h = int(round(half / res))
    if cy - h < 0 or cx - h < 0 or cy + h > a.shape[0] or cx + h > a.shape[1]:
        return None
    return a[cy - h:cy + h, cx - h:cx + h]


def view(sid, cE, cN, half, step, tag, big_ref=False):
    """Film | NSW | Esri panel centred at (cE, cN) m from the tree with axis labels in tree-relative metres.
    big_ref: take NSW from the method's 2.5 km / 1 m reference (upsampled) to look beyond +-200 m."""
    m = manifest()
    r = m.loc[sid]
    f = cv2.imread(str(WORK / "film" / f"{sid}_film600.png"))[:, :, ::-1]
    v = cv2.imread(str(WORK / "film" / f"{sid}_valid600.png"), cv2.IMREAD_GRAYSCALE)
    if big_ref:
        import rasterio
        with rasterio.open(r.ref_2500m_1m_path) as ds:
            b = np.moveaxis(ds.read(), 0, 2)[:, :, :3]
        c = b.shape[0] // 2
        b = b[c - 600:c + 600, c - 600:c + 600]
        nsw = cv2.resize(b, (2400, 2400), interpolation=cv2.INTER_CUBIC)
    else:
        nsw = load_ref(r.ref_400m_0p5m_path)
    ep = WORK / "esri" / f"{sid}_esri.tif"
    esri = load_ref(ep) if ep.exists() else np.zeros_like(nsw)
    D = 620
    ims = []
    for name, a, valid in (("FILM", f, v), ("NSW", nsw, None), ("ESRI", esri, None)):
        w = window(a, cE, cN, half)
        if w is None:
            ims.append(np.zeros((D, D, 3), np.uint8))
            continue
        if name == "FILM":
            w = stretch(w, window(valid, cE, cN, half))
        im = gridded(w, half, step, D, f"{name} {sid} centre ({cE:+.0f},{cN:+.0f})", origin=(cE, cN))
        ims.append(im)
        ims.append(np.full((D, 6, 3), 255, np.uint8))
    cv2.imwrite(str(OUT / "panels" / f"{sid}_{tag}.jpg"), np.hstack(ims[:-1])[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])


def local(sid, cE, cN, half, search=25.0, src="nsw", sigma=None):
    """Orientation correlation of a FEATURE window: reference template of +-half m centred on (cE, cN) m from the
    tree, film searched +-search m around the same place. Returns the peak dict plus the ridge geometry: for a
    linear feature (road, fence) the surface is a ridge along the feature, and only the component of the shift
    ACROSS the ridge is determined (perp_* fields)."""
    m = manifest()
    r = m.loc[sid]
    f = cv2.imread(str(WORK / "film" / f"{sid}_film600.png"))[:, :, ::-1]
    v = cv2.imread(str(WORK / "film" / f"{sid}_valid600.png"), cv2.IMREAD_GRAYSCALE)
    sig = sigma or max(1.0, 0.6 * float(per_tree(sid).get("gsd_fit_m") or 1.0))
    if src == "nsw":
        ref = load_ref(r.ref_400m_0p5m_path)
    elif src == "nsw_big":                     # the method's 2.5 km / 1 m NSW reference, upsampled to 0.5 m
        import rasterio
        with rasterio.open(r.ref_2500m_1m_path) as ds:
            b = np.moveaxis(ds.read(), 0, 2)[:, :, :3]
        c = b.shape[0] // 2
        ref = cv2.resize(b[c - 600:c + 600, c - 600:c + 600], (2400, 2400), interpolation=cv2.INTER_CUBIC)
    else:
        ref = load_ref(WORK / "esri" / f"{sid}_esri.tif")
    pad = half + search + 10
    rw = window(grey(ref), cE, cN, half + 10)
    fw = window(grey(f), cE, cN, pad)
    vw = window(v, cE, cN, pad)
    if rw is None or fw is None:
        return None
    Rf = field(rw, np.ones_like(rw, np.uint8), sig)
    Rf = Rf[20:-20, 20:-20]                     # drop the 10 m margin (edge effects of the filters)
    Ff = field(fw, vw, sig)
    k = int(round(10 / RES))
    Ff = Ff[k:-k, k:-k]
    C = oc_surface(Ff, Rf)
    pk = peak(C)
    # ridge: principal axes of the >= 90 % of peak region connected to the peak
    iy, ix = np.unravel_index(int(np.argmax(C)), C.shape)
    lab, _ = ndimage.label(C >= 0.9 * C.max())
    yy, xx = np.nonzero(lab == lab[iy, ix])
    P = np.c_[(xx - ix) * RES, -(yy - iy) * RES]
    if len(P) >= 3:
        w, U = np.linalg.eigh(np.cov(P.T))
        along = U[:, 1]                         # direction of largest spread (E, N)
        elong = math.sqrt(max(w[1], 1e-9) / max(w[0], 1e-9))
    else:
        along, elong = np.array([1.0, 0.0]), 1.0
    nrm = np.array([-along[1], along[0]])
    s = np.array([pk["dE"], pk["dN"]])
    pk |= dict(ridge_elong=elong, ridge_az_deg=math.degrees(math.atan2(along[0], along[1])) % 180,
               perp=float(s @ nrm), perp_E=float(nrm[0]), perp_N=float(nrm[1]), cE=cE, cN=cN, half=half,
               search=search, src=src)
    return pk


def profiles(sid, cE, cN, az, length, across=30.0, tag="prof", sources=("film", "nsw", "esri")):
    """Mean luminance profile ACROSS a linear feature (road / fence / track), averaged ALONG it.
    (cE, cN): a point on the feature (m from tree); az: the feature's azimuth (deg clockwise from north);
    length: the stretch averaged (m); across: +-profile half-length (m). Positive 'across' = to the right of az
    (az + 90). Returns {source: (t, profile)} and writes a plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = manifest()
    r = m.loc[sid]
    imgs = {}
    f = cv2.imread(str(WORK / "film" / f"{sid}_film600.png"))[:, :, ::-1]
    imgs["film"] = grey(f)
    imgs["nsw"] = grey(load_ref(r.ref_400m_0p5m_path))
    if "nsw_big" in sources:
        import rasterio
        with rasterio.open(r.ref_2500m_1m_path) as ds:
            b = np.moveaxis(ds.read(), 0, 2)[:, :, :3]
        c = b.shape[0] // 2
        imgs["nsw_big"] = grey(cv2.resize(b[c - 600:c + 600, c - 600:c + 600], (2400, 2400),
                                          interpolation=cv2.INTER_CUBIC))
    ep = WORK / "esri" / f"{sid}_esri.tif"
    if ep.exists():
        imgs["esri"] = grey(load_ref(ep))
    a = math.radians(az)
    u = np.array([math.sin(a), math.cos(a)])          # along (E, N)
    nrm = np.array([math.cos(a), -math.sin(a)])       # across, to the right of az
    t = np.arange(-across, across + 1e-6, 0.25)
    s = np.arange(-length / 2, length / 2 + 1e-6, 0.5)
    out = {}
    edges = {}
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    dt = t[1] - t[0]
    for name in sources:
        if name not in imgs:
            continue
        g = imgs[name]
        c = g.shape[0] // 2
        E = cE + s[None, :] * u[0] + t[:, None] * nrm[0]
        N = cN + s[None, :] * u[1] + t[:, None] * nrm[1]
        col = c + E / RES
        row = c - N / RES
        # grid pixel index i has its centre at ground -half + res/2 + res*i, so the tree (0 m) is at index c - 0.5
        vals = ndimage.map_coordinates(g, [row - 0.5, col - 0.5], order=1, mode="constant", cval=np.nan)
        pr = np.nanmean(vals, axis=1)
        pr = (pr - np.nanmean(pr)) / (np.nanstd(pr) + 1e-6)
        ed = np.abs(ndimage.gaussian_filter1d(pr, 1.0 / dt, order=1))          # polarity-invariant edge strength
        ed = (ed - ed.mean()) / (ed.std() + 1e-6)
        out[name] = (t, pr)
        edges[name] = ed
        ax.plot(t, pr, label=name, lw=1.5)
    # lag of the film edge profile relative to each reference (film feature at t_ref + lag)
    lags = {}
    L = np.arange(-15.0, 15.0 + 1e-6, dt)
    for ref in [k for k in edges if k != "film"]:
        cc = []
        for lag in L:
            k = int(round(lag / dt))
            a = edges["film"][max(0, k):len(t) + min(0, k)]
            b = edges[ref][max(0, -k):len(t) - max(0, k)]
            cc.append(float(np.corrcoef(a, b)[0, 1]))
        cc = np.array(cc)
        i = int(np.argmax(cc))
        # second-best local maximum more than 3 m away
        far = np.abs(L - L[i]) > 3
        loc = (cc[1:-1] > cc[:-2]) & (cc[1:-1] > cc[2:])
        cand = np.r_[False, loc, False] & far
        lags[ref] = dict(lag=float(L[i]), r=float(cc[i]), r2=float(cc[cand].max()) if cand.any() else np.nan)
    for name, ed in edges.items():
        ax2.plot(t, ed, label=f"{name} edges", lw=1.5)
    if "nsw" in lags:
        ax2.plot(t - lags["nsw"]["lag"], edges["film"], "k--", lw=1,
                 label=f"film edges moved by {-lags['nsw']['lag']:+.1f} m (best vs NSW)")
    ax2.set_xlabel(f"across-feature distance (m), + = towards azimuth {(az + 90) % 360:.0f} deg")
    ax.set_ylabel("z-scored luminance")
    ax2.set_ylabel("|d/dt| (z)")
    ax2.set_xticks(np.arange(-across, across + 1e-6, 5))
    for a_ in (ax, ax2):
        a_.grid(alpha=0.4)
        a_.legend(fontsize=7)
    ax.set_title(f"{sid}: across feature at ({cE:+.0f},{cN:+.0f}) m, az {az:.0f}, mean over {length:.0f} m | "
                 + " ".join(f"{k}: lag {v['lag']:+.1f} r {v['r']:.2f} (2nd {v['r2']:.2f})" for k, v in lags.items()),
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "panels" / f"{sid}_{tag}.png", dpi=90)
    plt.close(fig)
    return out, lags, nrm


def anaglyph(sid, half=100.0, D=700, extra=()):
    """Film (red) over NSW (cyan) at the method's placement, plus optional re-placements (dE, dN) of the film."""
    m = manifest()
    r = m.loc[sid]
    f = cv2.imread(str(WORK / "film" / f"{sid}_film600.png"))[:, :, ::-1]
    nsw = load_ref(r.ref_400m_0p5m_path)
    ims = []
    for dE, dN in ((0.0, 0.0),) + tuple(extra):
        # the film content is displaced by (dE, dN): sample the film at (x + d) to undo it
        c = f.shape[0] // 2
        cx, cy = c + int(round(dE / RES)), c - int(round(dN / RES))
        h = int(round(half / RES))
        fc = grey(f[cy - h:cy + h, cx - h:cx + h].copy())
        rc = grey(centre_crop(nsw, half))

        def norm(a):
            hp = a - ndimage.gaussian_filter(a, 20)
            lo, hi = np.percentile(hp, [2, 98])
            return np.clip((hp - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
        a = np.dstack([norm(fc), norm(rc), norm(rc)])
        ims.append(gridded(a, half, 20.0, D, f"{sid} film red / NSW cyan, film moved by ({-dE:+.1f},{-dN:+.1f}) m"))
    out = np.hstack(ims)
    cv2.imwrite(str(OUT / "panels" / f"{sid}_anaglyph.jpg"), out[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--sample", nargs="*")
    ap.add_argument("--shift", nargs="*", type=float, default=[])
    ap.add_argument("--tag")
    ap.add_argument("--big", action="store_true")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    if a.cmd == "fetch":
        fetch()
    elif a.cmd == "warp":
        warp()
    elif a.cmd == "measure":
        measure()
    elif a.cmd == "synthetic":
        synthetic()
    elif a.cmd == "refcheck":
        refcheck()
    elif a.cmd == "panels":
        panels(a.sample)
    elif a.cmd == "anaglyph":
        ex = [tuple(a.shift[i:i + 2]) for i in range(0, len(a.shift), 2)]
        for s in a.sample:
            anaglyph(s, extra=ex)
    elif a.cmd == "view":            # --sample ID --shift cE cN half step [big]
        cE, cN, half, step = a.shift[:4]
        view(a.sample[0], cE, cN, half, step, a.tag or f"v{int(cE)}_{int(cN)}_{int(half)}", big_ref=a.big)
    elif a.cmd == "profiles":
        run_profiles()
    elif a.cmd == "profile_synthetic":
        profile_synthetic()
    elif a.cmd == "table":
        table()
    else:
        sys.exit(f"unknown command {a.cmd}")


# ------------------------------------------------------------------ linear ground features picked by eye
# (sample, label, point on the feature in the NSW reference (E, N m from the tree), azimuth (deg), length averaged (m),
#  across half-length (m)). Picked from the +-100 m panels BEFORE measuring; only ground features (roads, tracks,
#  cleared lines), never crowns.
FEATURES = [
    ("NSW0175", "road S of tree", 0, -83, 88, 150, 25),
    ("NSW0001", "road NE of tree", 38, 52, 136, 120, 25),
    ("NSW0264", "road N of tree", 0, 26, 72.5, 180, 25),
    ("NSW0740", "road W of tree", -15, 0, 7, 180, 25),
    ("NSW0201", "road E of tree", 12, 0, 3.4, 180, 25),
    ("NSW0296", "road N of tree", 0, 20, 70.7, 180, 25),
    ("NSW0235", "cleared line through tree", -5, 0, 36.9, 180, 25),
    ("NSW0375", "track E of tree", 5, 0, 26.6, 180, 25),
    ("Gund16", "highway N of tree", 0, 72, 76, 180, 25),
    ("MON0319", "road, northern arm", -30, 62, 147, 50, 20),
    ("MON0319", "road, at tree", 7, 0, 155, 50, 20),
    ("MON0319", "road, southern arm", 30, -60, 162, 50, 20),
    ("J358", "track through tree", -2, 0, 3, 150, 20),
]


def run_profiles():
    rows = []
    for sid, label, cE, cN, az, length, across in FEATURES:
        tag = "prof_" + label.replace(" ", "_").replace(",", "")
        _, lags, nrm = profiles(sid, cE, cN, az, length, across, tag)
        for ref, v in lags.items():
            rows.append(dict(sample_id=sid, feature=label, cE=cE, cN=cN, az=az, length=length, ref=ref,
                             lag_m=v["lag"], r=v["r"], r2=v["r2"], nrm_E=nrm[0], nrm_N=nrm[1], png=f"{sid}_{tag}.png"))
        print(sid, label, {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in lags.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "profile_offsets.csv", index=False)


def profile_synthetic():
    """Sign check of the profile lag: shift the stored film by a known vector, re-measure, restore."""
    sid, (cE, cN, az, length, across) = "NSW0201", (12, 0, 3.4, 180, 25)
    fp = WORK / "film" / f"{sid}_film600.png"
    orig = cv2.imread(str(fp))
    _, l0, nrm = profiles(sid, cE, cN, az, length, across, "prof_synth0")
    try:
        sh = np.roll(orig, int(round(6 / RES)), axis=1)             # film content moved 6 m east
        cv2.imwrite(str(fp), sh)
        _, l1, _ = profiles(sid, cE, cN, az, length, across, "prof_synth1")
    finally:
        cv2.imwrite(str(fp), orig)
    print("expected change", 6 * nrm[0], "measured", l1["nsw"]["lag"] - l0["nsw"]["lag"])


# ------------------------------------------------------------------ verdicts (filled after viewing every panel / profile)
# est_m: best estimate of the ground displacement of the film chip AT THE TREE (film position - modern position),
# range_m: plausible range; pass5 / pass10: yes / no / uncertain / n/a; ident: can the sampled tree's crown be picked
# out in the film chip (yes / probable / unsure / no). basis: the evidence, strongest first. Ground features only for
# est_m (roads, tracks, building footprints, dams, gullies, fence / woodland edges); crown-texture correlation is
# reported separately (auto_*) because crowns are displaced by relief in both film and modern image.
MANUAL = {
    "J358": dict(est_m=0.5, range_m="0.3-3", pass5="yes", pass10="yes", ident="no",
                 basis="auto OC vs NSW 0.5 m (+-100 m) / 0.3 m (+-60 m), peak 2.1x local null, 1.3x cross-tree null; "
                       "the NSW tracks are not resolved in the 1:50k film, so no ground-feature check",
                 notes="1:50k film is blobs at +-30 m; single small crown in a SW-NE line cannot be singled out"),
    "DDA67": dict(est_m=3.0, range_m="2-4", pass5="yes", pass10="yes", ident="unsure",
                  basis="building 30 m N: W edge 2 m, roof break 3 m, N/S edges 1-2 m (film W); auto 3.0 / 3.2 m "
                        "(strongest peak of the set, z 12)",
                  notes="Esri 2026 shows the building and the tree position cleared: the sampled tree may be gone"),
    "NSW0175": dict(est_m=2.5, range_m="1-4", pass5="yes", pass10="yes", ident="no",
                    basis="road 83 m S, luminance profiles at E -250/-150/0: film within 1-3 m across the road (N); "
                          "N-S track 70 m N: bright peak within ~1 m (E); woodland/paddock edge 140 m S within ~1 m",
                    notes="auto vs NSW 7.1 m (weak) and vs Esri 14 m are crown/shadow-texture artefacts contradicted by "
                          "the road; a dark band at N -95 in the film is a roadside feature, not the road"),
    "NSW0001": dict(est_m=2.0, range_m="1-3", pass5="yes", pass10="yes", ident="no",
                    basis="road 60 m NE, profile across (az 136): peak 1 m, rising edge 3 m (film SW); farmstead sheds "
                          "230 m S within 2-3 m; auto 2.2 m (peak 1.9x local null)",
                    notes="dense woodland at the tree"),
    "NSW0264": dict(est_m=4.0, range_m="1.5-5", pass5="yes", pass10="yes", ident="no",
                    basis="gully 95 m S (2D local OC): 4.4 m, film S; road-reserve band centre 1.5 m NNW but bounded by "
                          "tree lines whose film crowns are displaced ~10 m N; auto 4.2 / 2.3 m",
                    notes="BORDERLINE at 5 m; tree inside a continuous roadside belt"),
    "Gund16": dict(est_m=3.5, range_m="1.5-6", pass5="uncertain", pass10="yes", ident="unsure",
                   basis="highway 72 m N, profile across (mostly N-S): 1.5 m; the E-W component only from a gully that "
                         "changed since 1997: ~5 m E (weak); auto 1.8 m (weak)",
                   notes="along-highway component not well constrained"),
    "NSW0347": dict(est_m=3.5, range_m="2-5.5", pass5="yes", pass10="yes", ident="no",
                    basis="highway corridor 90 m SW: woodland edge 3.5 m SW in film vs both NSW and Esri; corridor was "
                          "wider in 1997; auto not above null",
                    notes="closed forest at the tree"),
    "NSW0003": dict(est_m=6.5, range_m="4-9", pass5="no", pass10="yes", ident="no",
                    basis="crisp 1999 track lies 5-8 m E of the regrown canopy gap that marks it in NSW 2018 / Esri 2025; "
                          "auto 7.9 / 8.0 m film-E at both windows but peak not above the null",
                    notes="PROBABLE SILENT FAILURE at 5 m, not provable: no crisp modern ground feature; method's own "
                          "SIFT-vs-AKAZE 5.1 m was the largest among its successes"),
    "MON0319": dict(est_m=2.0, range_m="0.5-4", pass5="yes", pass10="yes", ident="no",
                    basis="road beside the tree, profiles across at 3 points (N arm, at tree, S arm): 2.3, 1.8, 0.2 m; "
                          "along-road (NNW) component unverified; auto 4.6 m (weak)",
                    notes="the film road touching the cross is real (tree ~1.5 m from the road edge); no crown at the "
                          "GPS point even in the modern image; film crowns displaced ~13 m E for a 20 m tree"),
    "NSW0201": dict(est_m=1.2, range_m="0.5-2.5", pass5="yes", pass10="yes", ident="unsure",
                    basis="2D local OC on paddock 130 m W: 1.1 m (clear, 2nd/1st 0.37); auto 1.4 m; film-Esri + "
                          "Esri-NSW triangulates to 1.4 m; road-side edge within ~1 m",
                    notes=""),
    "NSW0740": dict(est_m=1.2, range_m="0.5-2.5", pass5="yes", pass10="yes", ident="probable",
                    basis="road 15 m W, profile across: 0.5-1.5 m; auto 1.2 / 1.4 m (peak 1.5x local, 2.7x cross null)",
                    notes="Esri at this site shows a different scene (no road): unusable as a second reference"),
    "NSW0235": dict(est_m=2.5, range_m="0.5-5", pass5="yes", pass10="yes", ident="no",
                    basis="cleared line through the tree: film and NSW profiles near identical, <1 m across; along-line "
                          "only via Esri (~4.7 m, and Esri is itself 3.5 m off NSW across the line)",
                    notes="along-line component weakly constrained"),
    "NSW0296": dict(est_m=5.5, range_m="2-9", pass5="no", pass10="yes", ident="no",
                    basis="road across on two arms (az ~45 and ~71): 0-1 m; but the along-road (ENE) direction is blind "
                          "to that: 2D point features give film-E offsets: buildings 100-140 m W vs Esri +3.4 / +5.5 m "
                          "(+~3 m westward roof relief in the film => ground +6-8 m), dam 200 m E vs NSW +9 (wall-side "
                          "water edge) to +14.5 m (OC); auto (4.4, 1.0) vs NSW, (7.6, 0.9) vs Esri",
                    notes="PROBABLE SILENT FAILURE at 5 m (not proven); the method's visual check used the road, which "
                          "cannot see an along-road error; film crown clump at the tree ~10 m W of the modern one"),
    "NSW0375": dict(est_m=3.0, range_m="1.5-4.5", pass5="yes", pass10="yes", ident="no",
                    basis="track 5-10 m ESE: film bright band 4.5 m ESE of the NSW track (patchy bare ground, may not be "
                          "the track bed); film-Esri + Esri-NSW triangulates to 1.4 m; auto 1.6 m not above null",
                    notes="closed woodland"),
    # rejected by the method
    "MON0139": dict(est_m=np.nan, range_m="", pass5="n/a", pass10="n/a", ident="no",
                    basis="no significant peak (auto at or below both nulls); grazing paddock with no ground feature",
                    notes="rejected by method: correct to withhold"),
    "J365": dict(est_m=np.nan, range_m="", pass5="n/a", pass10="n/a", ident="no",
                 basis="no significant peak; 1998-2014 plantation change", notes="rejected by method"),
    "JAZ_76": dict(est_m=2.5, range_m="1.5-5", pass5="yes", pass10="yes", ident="unsure",
                   basis="road profile across 2.25 m (clear, 2nd/1st 0.28); dam 70 m SW: N and W water edges within "
                         "~2 m (OC 5.4 m inflated by smaller 1994 water body); auto 4.6 m (weak)",
                   notes="rejected by method but probably a GOOD alignment thrown away (false rejection)"),
    "NSW0129": dict(est_m=np.nan, range_m="", pass5="n/a", pass10="n/a", ident="n/a",
                    basis="method produced no chip / transform", notes="not evaluated"),
    "NSW0515": dict(est_m=np.nan, range_m=">=5 (ambiguous)", pass5="no", pass10="uncertain", ident="no",
                    basis="road profile ambiguous: film road 5 m S or 15-20 m N of NSW; auto no significant peak",
                    notes="rejected by method: appropriate"),
    "NSW0582": dict(est_m=12.9, range_m="11-13", pass5="no", pass10="no", ident="no",
                    basis="auto 12.9 (+-100) / 13.0 (+-60) m vs NSW, 11.2 m vs Esri, 2D local creek+road 12.9 m, all "
                          "(-10, -8) film SW",
                    notes="rejected by method: correct (method's visual check said 5-8 m)"),
}


def table():
    m = manifest()
    res = pd.read_csv(FEAT / "results.csv", dtype={"sample_id": str}).set_index("sample_id")
    auto = pd.read_csv(OUT / "auto_offsets.csv")
    nulls = pd.read_csv(OUT / "nulls.csv")
    cross = nulls[nulls.kind == "cross"].groupby(["sample_id", "half_t"]).peak.max().rename("cross_null_max")
    auto = auto.join(cross, on=["sample_id", "half_t"])
    rows = []
    for sid in m.index:
        r = res.loc[sid]
        j = per_tree(sid)
        A = transform_of(j)
        disp = az = np.nan
        if A is not None:
            pp = A @ np.array([j["principal_px_x"], j["principal_px_y"], 1.0])
            v = -pp[:2]
            H = float(m.loc[sid, "ahdz_m"]) - float(m.loc[sid, "elev_m_srtm"])
            disp = 20.0 * float(np.hypot(*v)) / H
            az = math.degrees(math.atan2(v[0], v[1])) % 360
        row = dict(sample_id=sid, method_success=bool(r.success), method_visual_check=r.visual_check,
                   scale=r.scale, flight_date=r.flight_date, landscape=r.landscape)
        v_ = MANUAL[sid]
        row |= dict(err_est_m=v_["est_m"], err_range_m=v_["range_m"], pass_5m=v_["pass5"], pass_10m=v_["pass10"],
                    silent_failure_5m=bool(r.success) and v_["pass5"] == "no",
                    silent_failure_10m=bool(r.success) and v_["pass10"] == "no",
                    tree_identifiable=v_["ident"], evidence=v_["basis"], notes=v_["notes"])
        for src in ("nsw", "esri"):
            a = auto[(auto.sample_id == sid) & (auto.ref == src) & (auto.half_t == 100.0)]
            if len(a):
                a = a.iloc[0]
                row |= {f"auto_{src}_dE_m": round(a.dE, 2), f"auto_{src}_dN_m": round(a.dN, 2),
                        f"auto_{src}_m": round(math.hypot(a.dE, a.dN), 2),
                        f"auto_{src}_peak_over_local_null": round(a.peak_over_local_null, 2),
                        f"auto_{src}_second_over_first": round(a.ratio, 2)}
                if src == "nsw":
                    row["auto_nsw_peak_over_cross_null"] = round(a.peak / a.cross_null_max, 2)
        row |= dict(film_crown_disp_20m_tree_m=round(disp, 1) if np.isfinite(disp) else np.nan,
                    film_crown_disp_azimuth_deg=round(az) if np.isfinite(az) else np.nan)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(CSV, index=False)
    acc = df[df.method_success]
    print(f"accepted {len(acc)}: within 5 m yes {int((acc.pass_5m == 'yes').sum())}, uncertain "
          f"{int((acc.pass_5m == 'uncertain').sum())}, no {int((acc.pass_5m == 'no').sum())}; within 10 m "
          f"{int((acc.pass_10m == 'yes').sum())}; silent failures 5 m {int(acc.silent_failure_5m.sum())}, 10 m "
          f"{int(acc.silent_failure_10m.sum())}")
    print("identifiable (accepted):", acc.tree_identifiable.value_counts().to_dict())
    print("median est (accepted, m):", float(acc.err_est_m.median()))
    return df


if __name__ == "__main__":
    main()
