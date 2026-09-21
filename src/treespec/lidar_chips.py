"""Stage A5 — 75 mm RGB/CIR chips for visually adjudicating extreme change (prompt3 §4 A5).

BAND ORDER IS HARD-CODED HERE BECAUSE IT CANNOT BE READ FROM THE FILES.

prompt3 §4 A5 says to "verify the CIR band order against the .ERS header before computing
any index". That check cannot be performed: the ACT 2025 .ERS headers declare only
`NrOfBands = 4` and carry no band identification, and the ECW driver reports
ColorInterp = Red/Green/Blue/Alpha for the CIR file exactly as it does for the RGB one.
Both sources of truth are silent or wrong.

The order below was therefore determined EMPIRICALLY, on 2026-09-21, from a 60 m patch
over a dense Eucalyptus bicostata canopy (crownID 228061, E 695070 N 6093143, EPSG:7855)
extracted from both the CIR and the RGB ortho over identical ground:

    CIR band 1  mean 112.6   max r=0.587 against any RGB band  -> NO counterpart -> NIR
    CIR band 2  mean  76.4   r=0.994 with RGB band 1 (Red)     -> RED
    CIR band 3  mean  75.8   r=0.992 with RGB band 2 (Green)   -> GREEN
    CIR band 4  constant 255                                    -> ALPHA

So the CIR product is the conventional false-colour NIR/Red/Green composite, and GDAL's
labels are wrong for every one of them. Taking the driver at its word and computing
(band3 - band1) / (band3 + band1) for "NDVI" would use Green where NIR belongs and Red
where Green belongs, producing a number that looks like an index and inverts the signal.

SECOND CAVEAT: these are 8-bit, visually balanced orthophoto mosaics, not calibrated
reflectance. An NDVI computed from them is a LOOKING aid for adjudication — the dense
canopy above returns only ~0.19 — and must never be reported as a vegetation index.
"""
import os
import numpy as np

ECW_ROOT = "/scratch/xe2/cb8590/ACTGOV_LiDAR_2025/ecwimagery"
CIR_DIR = f"{ECW_ROOT}/ACT2025_CIR_75mm_Overall_ECW_GDA2020_MGA55"
RGB_DIR = f"{ECW_ROOT}/ACT2025_RGB_75mm_Overall_ECW_GDA2020_MGA55"
GDAL_ECW = "/g/data/xe2/cb8590/gdal-ecw/gdal-ecw"

# verified empirically — see the module docstring. 1-based, as GDAL numbers bands.
CIR_BANDS = {"nir": 1, "red": 2, "green": 3, "alpha": 4}
RGB_BANDS = {"red": 1, "green": 2, "blue": 3, "alpha": 4}
CHIP_HALF_M = 30.0        # a 60 m box comfortably contains the largest crown (2,522 m2)


def _mosaics(d, pattern):
    return sorted(f"{d}/{f}" for f in os.listdir(d) if f.endswith(".ecw") and pattern in f)


def extract_chip(x, y, out_tif, product="CIR", half=CHIP_HALF_M, timeout=400):
    """Cut one chip centred on (x, y) in EPSG:7855. Tries each mosaic until one covers it.

    The four mosaics tile the ACT, so the covering one is found by trying them in order
    rather than by reading an index that does not exist.
    """
    import subprocess
    d, pat = (CIR_DIR, "CIR") if product.upper() == "CIR" else (RGB_DIR, "RGB")
    for src in _mosaics(d, pat):
        cmd = [GDAL_ECW, "gdal_translate", "-q", "-of", "GTiff",
               "-projwin", str(x - half), str(y + half), str(x + half), str(y - half),
               src, out_tif]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           env={**os.environ, "ECW_CACHE_MAXMEM": "2000000000"})
        if r.returncode == 0 and os.path.exists(out_tif) and os.path.getsize(out_tif) > 1000:
            import rasterio
            with rasterio.open(out_tif) as f:
                a = f.read(1)
            if np.isfinite(a).any() and a.max() > 0:      # a chip off the mosaic edge is blank
                return src
        if os.path.exists(out_tif):
            os.remove(out_tif)
    return None


def false_colour_ndvi(cir_tif):
    """Qualitative NDVI from the CIR chip, using the VERIFIED band order.

    Returns a float array for LOOKING at. Not a calibrated index — see the module
    docstring — so it is deliberately not written to disk as a data product.
    """
    import rasterio
    with rasterio.open(cir_tif) as f:
        nir = f.read(CIR_BANDS["nir"]).astype(np.float32)
        red = f.read(CIR_BANDS["red"]).astype(np.float32)
    denom = nir + red
    return np.where(denom > 0, (nir - red) / np.maximum(denom, 1e-6), np.nan)


def stratified_sample(w, n_per_class=25, seed=0):
    """Crowns to adjudicate: the pre-registered extreme classes plus a stable control.

    Sampling is stratified on the CLASS, which was assigned by a pre-registered threshold,
    not on the magnitude of the change, so the sample cannot be steered by picking the
    most convincing examples.
    """
    rng = np.random.default_rng(seed)
    out = []
    for cls in ("removal", "implausible", "dieback", "stable"):
        sub = w[(w.cls == cls) & w.core_panel]
        if not len(sub):
            continue
        take = min(n_per_class, len(sub))
        out.append(sub.iloc[rng.choice(len(sub), take, replace=False)])
    # evergreens with a large negative change are the sharpest test: they have no
    # phenology excuse, so a big apparent loss is either real or a pipeline fault
    ever = w[(w.leaf_habit == "evergreen") & w.core_panel & (w.d_p95 < -1.5)]
    if len(ever):
        out.append(ever.nsmallest(min(n_per_class, len(ever)), "d_p95"))
    import pandas as pd
    return pd.concat(out).drop_duplicates(subset="lab")
