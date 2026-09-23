"""Prompt 4 Stage 3 — raw per-scene PlanetScope series for every oak -> oak_timeseries.nc

One record per crown per clear scene, NO binning and NO gap-filling. Dimensions (tree, time);
`time` is the scene acquisition instant parsed from the scene id (YYYYMMDD_HHMMSS), so scenes
from different orders never collide. Variables, all float32:

    <band>_crown, <band>_ring, <band>_interior     8 surface-reflectance bands x 3 geometries
    <index>_crown, <index>_ring, <index>_cmr       ndvi kndvi evi2 ndre gndvi ndyi cire psri
    n_clear_px, n_ring_px                          clear pixels behind each crown / ring value

`cmr` (crown-minus-ring) for an index is index(crown) - index(ring): the project's Stage B and
the leaf-drop work both use that form, because the ring measures the ground a tree was planted
into and its greenness must be removed from the crown's. It is NOT an index computed from
differenced reflectances.

Season convention (prompt4 §4): season_year = calendar year of the season's January, i.e. a
scene on 2021-09-15 belongs to season 2022; dos = days since 1 July of the season start.

Reflectance is PlanetScope SR scaled 0-10000; it is divided by 10,000 here so indices such as
EVI2 that carry additive constants are computed on 0-1 reflectance. Bands are stored scaled.

Usage: python -m treespec.growth_timeseries --out output/growth_phenology/oak_timeseries.nc
"""
import argparse, glob, os, re, time
import numpy as np, pandas as pd

from treespec import paths
from treespec.features import BANDS

from treespec import paths as _paths
# Hardcoding this bypassed the paths module, which honours TREESPEC_SCRATCH. That matters
# because the default scratch belongs to another user and is not writable by everyone who
# needs to run extraction, so a redirected run would have read the wrong features dir.
FEAT = _paths.FEATURES_DIR
GEOMS = {"crown": "mean_all", "ring": "mean_ring", "interior": "mean_int"}
INDICES = ("ndvi", "kndvi", "evi2", "ndre", "gndvi", "ndyi", "cire", "psri")
T0 = time.time()


def log(m): print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


def indices(refl):
    """refl: (..., 8) reflectance 0-1 in BANDS order -> dict of index arrays."""
    b = {n: refl[..., i] for i, n in enumerate(BANDS)}
    eps = 1e-6
    nd = lambda a, c: (a - c) / (a + c + eps)
    ndvi = nd(b["nir"], b["red"])
    return {"ndvi": ndvi,
            "kndvi": np.tanh(ndvi ** 2),                                   # Camps-Valls et al. 2021
            "evi2": 2.5 * (b["nir"] - b["red"]) / (b["nir"] + 2.4 * b["red"] + 1.0 + eps),
            "ndre": nd(b["nir"], b["red_edge"]),
            "gndvi": nd(b["nir"], b["green"]),
            "ndyi": nd(b["green"], b["yellow"]),
            "cire": b["nir"] / (b["red_edge"] + eps) - 1.0,
            "psri": (b["red"] - b["blue"]) / (b["red_edge"] + eps)}


def season_coords(t):
    t = pd.DatetimeIndex(t)
    season = np.where(t.month >= 7, t.year + 1, t.year)
    start = pd.to_datetime([f"{s - 1}-07-01" for s in season])
    return season.astype(np.int16), (t.normalize() - start).days.values.astype(np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output/growth_phenology/oak_timeseries.nc")
    ap.add_argument("--min-clear-px", type=int, default=1)
    a = ap.parse_args()
    import netCDF4

    attrs = pd.read_csv(os.path.join(paths.CROWNS_DIR, "singles_2020_attrs.csv"), usecols=["lab", "sp_list"])
    oaks = np.sort(attrs.loc[attrs.sp_list.str.startswith("Quercus", na=False), "lab"].astype(int).values)
    row_of = {int(l): i for i, l in enumerate(oaks)}
    log(f"{len(oaks)} oak crowns")

    # ---- pass 1: union of scene instants, and which orders hold oaks
    files = sorted(glob.glob(f"{FEAT}/ts2_*.npz"))
    stems_all, keep_files = [], []
    for f in files:
        with np.load(f, allow_pickle=True) as z:
            if not np.isin(z["lab"], oaks).any():
                continue
            stems_all.append(z["stems"]); keep_files.append(f)
    stems = np.unique(np.concatenate(stems_all))
    tinst = pd.to_datetime([s[:15] for s in stems], format="%Y%m%d_%H%M%S", utc=True)
    order_t = np.argsort(tinst.values); stems = stems[order_t]; tinst = tinst[order_t]
    col_of = {s: j for j, s in enumerate(stems)}
    nT = len(stems); log(f"{nT} distinct scene instants across {len(keep_files)} orders")

    # ---- output file, written incrementally
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    ds = netCDF4.Dataset(a.out, "w", format="NETCDF4")
    ds.createDimension("tree", len(oaks)); ds.createDimension("time", nT)
    v = ds.createVariable("lab", "i4", ("tree",)); v[:] = oaks
    v = ds.createVariable("time", "f8", ("time",)); v.units = "seconds since 1970-01-01T00:00:00Z"
    v[:] = (tinst.values.astype("datetime64[s]").astype("int64")).astype("f8")
    sy, dos = season_coords(tinst.tz_convert(None))
    v = ds.createVariable("season_year", "i2", ("time",)); v[:] = sy
    v.description = "season year = calendar year of the season's January (1 Jul -> 30 Jun)"
    v = ds.createVariable("dos", "i2", ("time",)); v[:] = dos; v.description = "days since 1 July of season start"
    v = ds.createVariable("scene_id", str, ("time",)); v[:] = stems
    v = ds.createVariable("satellite_id", str, ("time",)); v[:] = np.array([s.split("_")[-1] for s in stems])
    chunks = (min(512, len(oaks)), nT)

    def newvar(name, dtype="f4", fill=np.nan):
        var = ds.createVariable(name, dtype, ("tree", "time"), zlib=True, complevel=4, chunksizes=chunks,
                                fill_value=fill)
        return var

    # ---- pass 2: bands per geometry (one geometry at a time to bound memory), indices derived
    ncl = np.full((len(oaks), nT), np.nan, np.float32); nrg = np.full((len(oaks), nT), np.nan, np.float32)
    for geom, key in GEOMS.items():
        cube = np.full((len(oaks), nT, 8), np.nan, np.float32)
        for f in keep_files:
            with np.load(f, allow_pickle=True) as z:
                lab = z["lab"]; m = np.isin(lab, oaks)
                rows = np.array([row_of[int(l)] for l in lab[m]])
                cols = np.array([col_of[s] for s in z["stems"]])
                vals = z[key][m].astype(np.float32) / 10000.0
                clear = z["n_clear"][m] if geom != "ring" else z["n_ring"][m]
                vals[clear < a.min_clear_px] = np.nan
                # first order to supply a (tree, scene) value wins; overlaps carry the same scene
                cur = cube[np.ix_(rows, cols)]
                take = np.isnan(cur[..., 0])
                cur[take] = vals[take]; cube[np.ix_(rows, cols)] = cur
                if geom == "crown":
                    c = ncl[np.ix_(rows, cols)]; t = np.isnan(c); c[t] = z["n_clear"][m].astype(np.float32)[t]; ncl[np.ix_(rows, cols)] = c
                if geom == "ring":
                    c = nrg[np.ix_(rows, cols)]; t = np.isnan(c); c[t] = z["n_ring"][m].astype(np.float32)[t]; nrg[np.ix_(rows, cols)] = c
        for i, bname in enumerate(BANDS):
            newvar(f"{bname}_{geom}")[:] = cube[..., i]
        idx = indices(cube)
        for k, arr in idx.items():
            newvar(f"{k}_{geom}")[:] = arr.astype(np.float32)
        if geom == "crown":
            crown_idx = {k: arr.astype(np.float32) for k, arr in idx.items()}
        if geom == "ring":
            for k in INDICES:
                newvar(f"{k}_cmr")[:] = crown_idx[k] - idx[k].astype(np.float32)
            del crown_idx
        log(f"{geom}: written; coverage {np.isfinite(cube[..., 0]).mean():.3%} of (tree, time) cells")
        del cube, idx
    newvar("n_clear_px")[:] = ncl; newvar("n_ring_px")[:] = nrg
    ds.title = "Prompt 4 Stage 3 — raw per-scene PlanetScope series for ACT oak crowns"
    ds.cmr_definition = "index_cmr = index(crown) - index(ring)"
    ds.reflectance_scale = "SR / 10000 -> 0-1"
    ds.close()
    log(f"wrote {a.out} ({os.path.getsize(a.out) / 1e9:.2f} GB)")

    # ---- acceptance: >=25 obs in any 2 of seasons 2021-2023 for >=95% of oaks (Amendment A1.1)
    with netCDF4.Dataset(a.out) as d:
        nd = ~np.isnan(d["ndvi_cmr"][:]); syv = d["season_year"][:]
        per = {s: nd[:, syv == s].sum(1) for s in (2021, 2022, 2023)}
        ok2 = (np.stack([per[s] >= 25 for s in per]).sum(0) >= 2).mean()
        log(f"acceptance: share of oaks with >=25 ndvi_cmr obs in any 2 of 3 seasons = {ok2:.4f} (rule >= 0.95)")


if __name__ == "__main__":
    main()
