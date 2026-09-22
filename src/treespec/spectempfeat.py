"""Interpretable spectral-temporal features for pilot stage 2, with a stated biological meaning each.

phenofeat.py already emits harmonics and summer-minus-winter contrast for four indices. Stage 2 asks
for a wider, explicitly interpretable set: level, spread, seasonal amplitude, temporal integral,
annual extrema and WHEN they occur, harmonic amplitude and phase, red-edge behaviour, and - across
years - how repeatable the crown's own seasonal shape is.

Every feature is registered with a one-line interpretation, because "which properties of the
trajectory carry biological information" is the pilot's actual question and an unlabelled feature
importance ranking cannot answer it. INTERPRETATION is written out as a CSV alongside the results.

Feature naming: st_<signal>_<stat>, e.g. st_ndvi_contrast. Signals are the 8 SuperDove bands and
7 indices; the cross-signal features carry their own names.
"""
import numpy as np, pandas as pd

from treespec import features

BANDS = list(features.BANDS)
IDX = ["ndvi", "ndre", "gndvi", "ndyi", "cire", "psri", "brightness"]
SIGNALS = BANDS + IDX
SUMMER = (12, 1, 2)      # southern hemisphere
WINTER = (6, 7, 8)

_T = np.arange(1, 13)
_D = np.c_[np.ones(12), np.cos(2 * np.pi * _T / 12), np.sin(2 * np.pi * _T / 12),
           np.cos(4 * np.pi * _T / 12), np.sin(4 * np.pi * _T / 12)].astype(np.float32)
_PINV = np.linalg.pinv(_D).astype(np.float32)

STATS = {
    "mean":      "annual mean level — the time-averaged reflectance or index, i.e. what a single-date classifier sees",
    "q10":       "10th percentile of the 12 monthly values — the crown's low-season floor",
    "q90":       "90th percentile — the crown's peak-season ceiling",
    "range":     "q90 − q10, a noise-robust seasonal amplitude (max−min is dominated by single bad months)",
    "integral":  "sum of the 12 monthly values — the temporal integral, a proxy for annually integrated canopy activity",
    "argmax":    "calendar month of the annual maximum — timing of peak greenness/brightness",
    "argmin":    "calendar month of the annual minimum — timing of the seasonal trough (leaf drop for deciduous crowns)",
    "amp1":      "amplitude of the first annual harmonic — strength of a single yearly cycle",
    "phase1":    "phase of the first annual harmonic, in months — when in the year that cycle peaks",
    "amp2":      "amplitude of the second harmonic — a twice-yearly component (bimodal flushing, or a mid-summer dip)",
    "summer":    "mean of Dec–Jan–Feb",
    "winter":    "mean of Jun–Jul–Aug",
    "contrast":  "summer − winter: the sign-bearing phenology statistic. Positive = deciduous behaviour, "
                 "near zero or negative = evergreen (eucalypts dip in mid-summer, not in winter)",
    "sd":        "standard deviation across the 12 monthly values — total temporal variability, season plus noise",
    "nmonths":   "how many of the 12 months were actually observed — a data-quality covariate, not a biological one",
}

CROSS = {
    "st_x_ndre_minus_ndvi": "NDRE − NDVI at peak season: red-edge saturates later than red, so the gap tracks "
                            "canopy chlorophyll density independent of cover",
    "st_x_rededge_slope":   "(NIR − red_edge)/(NIR + red_edge) at peak season — red-edge position proxy; "
                            "sclerophyll eucalypt foliage sits differently from thin deciduous foliage",
    "st_x_nir_summer_ratio": "summer NIR / winter NIR — leaf-off structure shows through in winter for deciduous crowns",
    "st_x_green_yellow":    "green − yellow at peak season; the yellow band is one of the two SuperDove bands "
                            "absent from 4-band PlanetScope, so this measures what the extra bands buy",
    "st_x_psri_amp":        "seasonal range of PSRI (plant senescence reflectance index) — senescence signal strength",
}

INTERANNUAL = {
    "st_ia_mean_sd":     "standard deviation of the crown's annual mean NDVI across years — interannual level variability",
    "st_ia_contrast_sd": "standard deviation of the crown's summer−winter NDVI contrast across years — "
                         "how repeatable the crown's own seasonal shape is (the stage-4 question, in one number)",
    "st_ia_corr":        "mean correlation between the crown's 12-month NDVI curve in different years — "
                         "curve-shape repeatability; low values mean the trajectory is noise",
}


def _block(df, signal):
    cols = [f"{signal}_m{m:02d}" for m in range(1, 13)]
    if cols[0] not in df.columns:
        return None
    return df[cols].values.astype(np.float32)


def curve_stats(M):
    """(C,12) monthly values -> dict of statistic arrays. NaN-safe; crowns with <6 months get NaN."""
    obs = np.isfinite(M)
    nmon = obs.sum(1).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nanmean(M, 1)
        sd = np.nanstd(M, 1)
        q10 = np.nanpercentile(M, 10, axis=1)
        q90 = np.nanpercentile(M, 90, axis=1)
        fill = np.where(np.isfinite(mean), mean, 0.0)[:, None]
        F = np.where(obs, M, fill)
        C = F @ _PINV.T
        amp1 = np.hypot(C[:, 1], C[:, 2]); amp2 = np.hypot(C[:, 3], C[:, 4])
        phase1 = (np.arctan2(C[:, 2], C[:, 1]) / (2 * np.pi) * 12) % 12
        summer = np.nanmean(np.stack([M[:, m - 1] for m in SUMMER], 1), 1)
        winter = np.nanmean(np.stack([M[:, m - 1] for m in WINTER], 1), 1)
        Ffill = np.where(obs, M, fill)
        argmax = np.argmax(Ffill, 1) + 1.0
        argmin = np.argmin(Ffill, 1) + 1.0
    out = dict(mean=mean, sd=sd, q10=q10, q90=q90, range=q90 - q10, integral=mean * 12.0,
               argmax=argmax.astype(np.float32), argmin=argmin.astype(np.float32),
               amp1=amp1, amp2=amp2, phase1=phase1, summer=summer, winter=winter,
               contrast=summer - winter, nmonths=nmon)
    bad = nmon < 6
    for k, v in out.items():
        if k != "nmonths":
            v[bad] = np.nan
    return out


def build(df, signals=SIGNALS, stats=("mean", "q10", "q90", "range", "integral", "argmax", "argmin",
                                      "amp1", "amp2", "phase1", "contrast", "sd", "nmonths")):
    """Append st_* columns to df IN PLACE. Returns (feature names, interpretation DataFrame).

    Columns are collected and assigned in one go: ~200 individual df[name] = ... assignments on a
    100k-row frame fragments the block manager badly enough to dominate the runtime.
    """
    names, interp, new = [], [], {}
    for sig in signals:
        M = _block(df, sig)
        if M is None:
            continue
        s = curve_stats(M)
        for st in stats:
            if st not in s:
                continue
            if st == "nmonths" and sig != "ndvi":
                continue                       # one data-quality column is enough
            n = f"st_{sig}_{st}"
            new[n] = s[st]
            names.append(n)
            interp.append(dict(feature=n, signal=sig, statistic=st, interpretation=STATS[st]))
    _cross(df, names, interp, new)
    # assign all ~200 columns in one operation; column-by-column insertion refragments the frame
    block = pd.DataFrame({n: np.asarray(v, np.float32) for n, v in new.items()}, index=df.index)
    df[block.columns] = block
    return names, pd.DataFrame(interp)


def _cross(df, names, interp, new):
    def peak(sig):
        M = _block(df, sig)
        return np.nanpercentile(M, 90, axis=1) if M is not None else None
    nir, re_, red, grn, yel = (peak(s) for s in ("nir", "red_edge", "red", "green", "yellow"))
    ndvi_q90, ndre_q90 = peak("ndvi"), peak("ndre")
    eps = 1e-6
    vals = {}
    if ndre_q90 is not None and ndvi_q90 is not None:
        vals["st_x_ndre_minus_ndvi"] = ndre_q90 - ndvi_q90
    if nir is not None and re_ is not None:
        vals["st_x_rededge_slope"] = (nir - re_) / (nir + re_ + eps)
    if grn is not None and yel is not None:
        vals["st_x_green_yellow"] = grn - yel
    Mn = _block(df, "nir")
    if Mn is not None:
        s = curve_stats(Mn)
        vals["st_x_nir_summer_ratio"] = s["summer"] / (s["winter"] + eps)
    Mp = _block(df, "psri")
    if Mp is not None:
        vals["st_x_psri_amp"] = curve_stats(Mp)["range"]
    for n, v in vals.items():
        new[n] = v.astype(np.float32); names.append(n)
        interp.append(dict(feature=n, signal="cross-band", statistic="peak-season", interpretation=CROSS[n]))


def interannual(df, per_year_curves):
    """per_year_curves: {year: (C,12) NDVI matrix aligned to df rows}. Adds st_ia_* columns."""
    yrs = sorted(per_year_curves)
    if len(yrs) < 2:
        return []
    stack = np.stack([per_year_curves[y] for y in yrs], 0)          # (Y, C, 12)
    with np.errstate(invalid="ignore"):
        means = np.nanmean(stack, 2)                                # (Y, C)
        summer = np.nanmean(stack[:, :, [11, 0, 1]], 2)
        winter = np.nanmean(stack[:, :, [5, 6, 7]], 2)
        contrast = summer - winter
        ia = {"st_ia_mean_sd": np.nanstd(means, 0), "st_ia_contrast_sd": np.nanstd(contrast, 0)}
        Z = stack - np.nanmean(stack, 2, keepdims=True)
        cors = []
        for i in range(len(yrs)):
            for j in range(i + 1, len(yrs)):
                a, b = Z[i], Z[j]
                num = np.nansum(a * b, 1)
                den = np.sqrt(np.nansum(a * a, 1) * np.nansum(b * b, 1))
                cors.append(np.where(den > 0, num / np.maximum(den, 1e-9), np.nan))
        ia["st_ia_corr"] = np.nanmean(np.stack(cors, 0), 0)
    for n, v in ia.items():
        df[n] = v
    return list(INTERANNUAL)
