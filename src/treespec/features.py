"""Build per-crown feature tables from assembled time series (ts_*.npz).

Monthly composites: for each crown, band and calendar month within the selected years, the median of
clear scene-level crown means. SR values are scaled to reflectance (Planet SR scale 1e-4).
Optional spectral indices are computed per observation before compositing.
"""
import os
import numpy as np, pandas as pd
from treespec import paths

BANDS = ["coastal_blue", "blue", "green_i", "green", "yellow", "red", "red_edge", "nir"]
BANDS4 = ["blue", "green", "red", "nir"]
SR_SCALE = 1e-4


TS_PREFIX = os.environ.get("TREESPEC_TS", "ts")   # "ts" = original extraction, "ts2" = co-registered + ring


def load_ts(site, prefix):
    return np.load(os.path.join(paths.FEATURES_DIR, f"{TS_PREFIX}_{site}_{prefix}.npz"), allow_pickle=False)


def _indices(refl):
    """refl: (..., 8) reflectance. Returns dict of index arrays."""
    b = {n: refl[..., i] for i, n in enumerate(BANDS)}
    eps = 1e-6
    def nd(a, c): return (a - c) / (a + c + eps)
    return {
        "ndvi": nd(b["nir"], b["red"]), "ndre": nd(b["nir"], b["red_edge"]), "gndvi": nd(b["nir"], b["green"]),
        "ndyi": nd(b["green"], b["yellow"]), "cire": b["nir"] / (b["red_edge"] + eps) - 1.0,
        "psri": (b["red"] - b["blue"]) / (b["red_edge"] + eps), "brightness": refl.mean(axis=-1),
    }


GEOMETRIES = ("crown", "interior", "centroid")
GEOMETRIES_V2 = ("crown", "interior", "centroid", "edge", "ring", "ring_veg")


def _select_geometry(ts, geometry):
    if geometry == "crown":
        return ts["mean_all"], ts["n_clear"]
    if geometry == "interior":
        return ts["mean_int"], ts["n_int"]
    if geometry == "centroid":          # single pixel: clear flag acts as count 0/1
        return ts["cent"], ts["cent_clear"].astype(np.int16) * 3
    if geometry == "edge":
        # Crown pixels that are NOT interior, recovered exactly from the two means already stored:
        # mean_all is the clear-pixel mean over all crown pixels (count n_clear) and mean_int the same
        # over interior pixels (count n_int), so the edge mean is their count-weighted difference. No
        # re-extraction needed, and stage 6 can compare core / whole / edge / background on every crown
        # rather than on a subset.
        na = ts["n_clear"].astype(np.float32); ni = ts["n_int"].astype(np.float32)
        ne = na - ni
        num = ts["mean_all"].astype(np.float32) * na[..., None] - ts["mean_int"].astype(np.float32) * ni[..., None]
        with np.errstate(invalid="ignore", divide="ignore"):
            me = np.where(ne[..., None] > 0, num / np.maximum(ne[..., None], 1.0), np.nan)
        return me.astype(np.float32), np.maximum(ne, 0).astype(np.int16)
    if geometry == "ring":              # exterior ring, all pixels (v2 only)
        return ts["mean_ring"], ts["n_ring"]
    if geometry == "ring_veg":          # exterior ring, vegetated pixels only (v2 only)
        return ts["mean_rveg"], ts["n_rveg"]
    raise ValueError(geometry)


def monthly_composites(ts, years, geometry="crown", min_clear=3, bands=8, with_indices=True):
    """Return (lab, X, colnames) with X shape (C, n_months*n_feat); NaN where no observation."""
    mean, ncl = _select_geometry(ts, geometry)
    dates = ts["dates"]; yrs = np.array([int(d[:4]) for d in dates]); mon = np.array([int(d[4:6]) for d in dates])
    keep_s = np.isin(yrs, years)
    mean = mean[:, keep_s].astype(np.float32) * SR_SCALE; ncl = ncl[:, keep_s]; mon = mon[keep_s]
    mean[ncl < min_clear] = np.nan
    feats = {n: mean[..., i] for i, n in enumerate(BANDS)}
    if bands == 4:
        feats = {n: feats[n] for n in BANDS4}
    if with_indices:
        feats.update(_indices(mean))
    names = list(feats.keys())
    C = mean.shape[0]; out = np.full((C, 12, len(names)), np.nan, np.float32)
    with np.errstate(all="ignore"):
        for m in range(1, 13):
            sel = mon == m
            if sel.any():
                for j, n in enumerate(names):
                    out[:, m - 1, j] = np.nanmedian(feats[n][:, sel], axis=1)
    cols = [f"{n}_m{m:02d}" for m in range(1, 13) for n in names]
    return ts["lab"], out.reshape(C, -1), cols


def n_obs_per_crown(ts, years, geometry="crown", min_clear=3):
    yrs = np.array([int(d[:4]) for d in ts["dates"]]); keep = np.isin(yrs, years)
    _, ncl = _select_geometry(ts, geometry)
    return (ncl[:, keep] >= min_clear).sum(axis=1)


def build_table(orders, years, **kw):
    """Concatenate composites from several orders; crowns appearing in several orders are averaged."""
    frames = []
    for site, prefix in orders:
        ts = load_ts(site, prefix)
        lab, X, cols = monthly_composites(ts, years, **kw)
        df = pd.DataFrame(X, columns=cols); df.insert(0, "lab", lab); df["n_obs"] = n_obs_per_crown(ts, years, kw.get("geometry", "crown"))
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df.groupby("lab").mean(numeric_only=True).reset_index()   # NaN-aware mean across orders
    return df


def load_meta():
    attrs = pd.read_csv(os.path.join(paths.CROWNS_DIR, "singles_2020_attrs.csv"))
    reg_path = os.path.join(paths.CROWNS_DIR, "singles_2020_register.csv")
    if os.path.exists(reg_path):
        reg = pd.read_csv(reg_path).drop(columns=["crownID", "sp_list"], errors="ignore")
        attrs = attrs.merge(reg, on="lab", how="left")
    attrs["genus_from_sp"] = attrs["sp_list"].str.split("_").str[0]
    attrs["block_1km"] = (attrs["cx"] // 1000).astype(int).astype(str) + "_" + (attrs["cy"] // 1000).astype(int).astype(str)
    attrs["block_500m"] = (attrs["cx"] // 500).astype(int).astype(str) + "_" + (attrs["cy"] // 500).astype(int).astype(str)
    return attrs
