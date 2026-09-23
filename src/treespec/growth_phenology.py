"""Prompt 4 Stage 4 — phenology and physiology features per crown x season -> oak_phenology_features.csv

Everything here is a PREDICTOR (PlanetScope only). No growth quantity is touched.

Per crown x season (season year 1 Jul -> 30 Jun, labelled by its January), on crown-minus-ring
series:

  fit      double logistic (Beck et al. 2006 form) to ndvi_cmr (primary) and kndvi_cmr
           (sensitivity), bounded least squares, >= 25 obs with both limbs sampled; bootstrap SEs
  timing   sos/eos/los by 50%-amplitude threshold (White et al. 1997/2009; PRIMARY) and by
           curvature-change-rate (Zhang et al. 2003; secondary), peak_dos, each with SE
  size     amplitude, peak_value, baseline_min, greenness_integral_fit (fitted curve above
           baseline), greenness_integral_raw (trapezoid over observations), greenup_rate,
           senescence_rate, gpp_proxy_lue (sum eps * fAPAR(NDVI) * PAR, eps fixed, PAR from a
           clear-sky climatology for 35.3 S scaled by a constant cloud factor)
  physio   ndre_peak, cire_peak, psri_onset_dos, ndyi_max, ndyi_max_dos, summer_dip_depth,
           red_edge_slope_peak
  QC       n_obs, fit_converged, rmse, limbs_sampled, methods_disagree, coverage_flag
  per tree los_sd, sos_sd, eos_sd, integral_cv, n_seasons over seasons 2021-2023 (A1.1: two
           seasons for trees lacking 2022)

Southern-hemisphere handling: all dates are day-of-season (DOS) from 1 July, so a season is a
contiguous 0..365 window with greenup ~DOS 60-120, peak ~150-240, senescence ~270-360.

Usage: python -m treespec.growth_phenology --nc output/growth_phenology/oak_timeseries.nc
       [--shard i --nshards n]   (crowns are split by row for PBS)
"""
import argparse, os, time, warnings
import numpy as np, pandas as pd
from scipy.optimize import least_squares

T0 = time.time()
SEASONS = (2020, 2021, 2022, 2023, 2024)
ANALYSIS = (2021, 2022, 2023)
MIN_OBS = 25
EPS_LUE = 1.0          # g C per MJ APAR, fixed across trees: a constant multiplies out of any test
CLOUD_FACTOR = 0.7


def log(m): print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


# ---------------------------------------------------------------- double logistic
def dlog(p, t):
    """Beck 2006: base + (peak-base) * (1/(1+exp(-mS (t-S))) + 1/(1+exp(mA (t-A))) - 1)."""
    base, peak, S, mS, A, mA = p
    return base + (peak - base) * (1 / (1 + np.exp(-mS * (t - S))) + 1 / (1 + np.exp(mA * (t - A))) - 1)


def fit_dlog(t, y):
    lo, hi = np.nanpercentile(y, 5), np.nanpercentile(y, 95)
    p0 = [lo, hi, 90.0, 0.08, 300.0, 0.08]
    bounds = ([-1, -1, 0, 0.005, 120, 0.005], [1.5, 1.5, 240, 1.0, 400, 1.0])
    try:
        r = least_squares(lambda p: dlog(p, t) - y, p0, bounds=bounds, loss="soft_l1", f_scale=0.05, max_nfev=400)
        return r.x, bool(r.success), float(np.sqrt(np.mean(r.fun ** 2)))
    except Exception:
        return None, False, np.nan


def transitions(p):
    """Threshold (50% amplitude on each limb) and curvature-change-rate (Zhang 2003) dates."""
    base, peak, S, mS, A, mA = p
    t = np.arange(0, 366, 0.5)
    y = dlog(p, t)
    half = base + 0.5 * (peak - base)
    ipk = int(np.argmax(y))
    up, down = y[:ipk + 1], y[ipk:]
    sos_thr = t[:ipk + 1][np.argmax(up >= half)] if (up >= half).any() else np.nan
    eos_thr = t[ipk:][np.argmax(down <= half)] if (down <= half).any() else np.nan
    # curvature change rate: extrema of d(K)/dt on each limb, K = y''/(1+y'^2)^1.5
    dy = np.gradient(y, t); d2y = np.gradient(dy, t)
    K = d2y / (1 + dy ** 2) ** 1.5; dK = np.gradient(K, t)
    sos_cur = t[:ipk + 1][np.argmax(dK[:ipk + 1])] if ipk > 2 else np.nan
    eos_cur = t[ipk:][np.argmin(dK[ipk:])] if ipk < len(t) - 3 else np.nan
    return dict(sos_thr=sos_thr, eos_thr=eos_thr, sos_cur=sos_cur, eos_cur=eos_cur, peak_dos=t[ipk],
                peak_value=float(y[ipk]), amplitude=float(peak - base), baseline_min=float(base),
                greenup_rate=float(mS * (peak - base) / 4), senescence_rate=float(mA * (peak - base) / 4))


def par_climatology(dos):
    """Daily PAR (MJ m-2 d-1) at 35.3 S: clear-sky top-of-atmosphere-based approximation x cloud factor.

    A climatology, identical for every tree, so it scales the GPP proxy without creating
    between-tree variation of its own. Documented in the engineering log.
    """
    doy = (dos + 181) % 365
    lat = np.deg2rad(-35.3)
    decl = np.deg2rad(23.45) * np.sin(2 * np.pi * (284 + doy) / 365)
    ws = np.arccos(np.clip(-np.tan(lat) * np.tan(decl), -1, 1))
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    ra = (24 * 60 / np.pi) * 0.0820 * dr * (ws * np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.sin(ws))
    return 0.75 * ra * 0.48 * CLOUD_FACTOR     # clear-sky transmissivity 0.75, PAR fraction 0.48


def season_features(dos, idx, phys):
    """idx: dict index-> values for one crown-season (cmr series); phys: crown-geometry indices."""
    out = {}
    y = idx["ndvi"]; ok = np.isfinite(y) & np.isfinite(dos)
    dos, y = dos[ok], y[ok]
    out["n_obs"] = int(ok.sum())
    out["limbs_sampled"] = bool((dos < 150).sum() >= 5 and (dos > 250).sum() >= 5)
    if out["n_obs"] < MIN_OBS or not out["limbs_sampled"]:
        out["fit_converged"] = False; return out
    p, conv, rmse = fit_dlog(dos, y)
    out["fit_converged"] = conv and p is not None; out["rmse"] = rmse
    if not out["fit_converged"]:
        return out
    tr = transitions(p); out.update(tr)
    out["los_thr"] = tr["eos_thr"] - tr["sos_thr"]; out["los_cur"] = tr["eos_cur"] - tr["sos_cur"]
    out["methods_disagree"] = bool(abs(tr["eos_thr"] - tr["eos_cur"]) > 20 or abs(tr["sos_thr"] - tr["sos_cur"]) > 20)
    t = np.arange(0, 366); yf = dlog(p, t)
    out["greenness_integral_fit"] = float(np.trapz(np.clip(yf - p[0], 0, None), t))
    o = np.argsort(dos); out["greenness_integral_raw"] = float(np.trapz(np.clip(y[o] - p[0], 0, None), dos[o]))
    fapar = np.clip(1.24 * yf - 0.168, 0, 0.95)                    # Myneni & Williams 1994 form
    out["gpp_proxy_lue"] = float(np.sum(EPS_LUE * fapar * par_climatology(t)))
    # bootstrap SEs on the timing terms
    rng = np.random.default_rng(0); boots = []
    for _ in range(40):
        s = rng.integers(0, len(y), len(y)); pb, cb, _ = fit_dlog(dos[s], y[s])
        if cb and pb is not None:
            tb = transitions(pb); boots.append([tb["sos_thr"], tb["eos_thr"], tb["eos_thr"] - tb["sos_thr"], tb["peak_dos"]])
    if len(boots) >= 10:
        b = np.nanstd(np.array(boots, float), axis=0)
        out["sos_thr_se"], out["eos_thr_se"], out["los_thr_se"], out["peak_dos_se"] = map(float, b)
    # sensitivity index — subset kNDVI with the SAME validity mask as NDVI, then drop its own NaNs
    yk = idx["kndvi"][ok]; fk = np.isfinite(yk)
    if fk.sum() >= MIN_OBS:
        pk, ck, _ = fit_dlog(dos[fk], yk[fk])
        if ck and pk is not None:
            tk = transitions(pk); out["sos_thr_kndvi"], out["eos_thr_kndvi"] = tk["sos_thr"], tk["eos_thr"]
            out["los_thr_kndvi"] = tk["eos_thr"] - tk["sos_thr"]
    # physiology from crown-geometry indices within the leaf-on window
    win = (dos >= max(tr["sos_thr"], 0)) & (dos <= min(tr["eos_thr"], 365))
    for k in ("ndre", "cire"):
        v = phys[k][ok]; vv = v[win & np.isfinite(v)]
        out[f"{k}_peak"] = float(np.nanpercentile(vv, 90)) if vv.size >= 5 else np.nan
    v = phys["ndyi"][ok]; vv = np.where(win, v, np.nan)
    if np.isfinite(vv).sum() >= 5:
        j = int(np.nanargmax(vv)); out["ndyi_max"], out["ndyi_max_dos"] = float(vv[j]), float(dos[j])
    v = phys["psri"][ok]; late = (dos > tr["peak_dos"]) & np.isfinite(v)
    if late.sum() >= 5:
        thr = np.nanpercentile(v[win & np.isfinite(v)], 50) if (win & np.isfinite(v)).sum() >= 5 else np.nanmedian(v)
        rising = late & (v > thr + 0.5 * np.nanstd(v[np.isfinite(v)]))
        out["psri_onset_dos"] = float(dos[rising].min()) if rising.any() else np.nan
    summer = (dos >= 150) & (dos <= 230)
    if summer.sum() >= 5:
        out["summer_dip_depth"] = float(np.nanmax(yf[150:231]) - np.nanmin(y[summer]))
    v = phys["red_edge_slope"][ok]; vv = v[win & np.isfinite(v)]
    out["red_edge_slope_peak"] = float(np.nanpercentile(vv, 90)) if vv.size >= 5 else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nc", default="output/growth_phenology/oak_timeseries.nc")
    ap.add_argument("--out", default="output/growth_phenology")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    import netCDF4
    warnings.filterwarnings("ignore")
    d = netCDF4.Dataset(a.nc)
    labs = d["lab"][:]; sy = d["season_year"][:]; dos_all = d["dos"][:].astype(float)
    rows = np.arange(len(labs))[a.shard::a.nshards]
    need = ["ndvi_cmr", "kndvi_cmr", "ndre_crown", "cire_crown", "ndyi_crown", "psri_crown", "red_edge_crown", "red_crown", "nir_crown"]
    recs = []
    for i, r in enumerate(rows):
        vals = {k: np.ma.filled(d[k][r, :], np.nan).astype(float) for k in need}
        red_edge_slope = (vals["nir_crown"] - vals["red_edge_crown"]) / (vals["red_edge_crown"] - vals["red_crown"] + 1e-6)
        for s in SEASONS:
            m = sy == s
            if m.sum() < MIN_OBS:
                continue
            f = season_features(dos_all[m], {"ndvi": vals["ndvi_cmr"][m], "kndvi": vals["kndvi_cmr"][m]},
                                {"ndre": vals["ndre_crown"][m], "cire": vals["cire_crown"][m], "ndyi": vals["ndyi_crown"][m],
                                 "psri": vals["psri_crown"][m], "red_edge_slope": red_edge_slope[m]})
            f.update(lab=int(labs[r]), season_year=int(s), coverage_flag=("full" if s in ANALYSIS else "partial"))
            recs.append(f)
        if i % 500 == 0:
            log(f"shard {a.shard}: {i}/{len(rows)} crowns")
    df = pd.DataFrame(recs)
    os.makedirs(f"{a.out}/phen_shards", exist_ok=True)
    df.to_parquet(f"{a.out}/phen_shards/phen_{a.shard:03d}.parquet", index=False)
    log(f"shard {a.shard}: {len(df)} crown-seasons written; converged {df.fit_converged.mean():.3f}")


def par_weighted_season(sos, eos):
    """Season length in EQUIVALENT PEAK DAYS: sum of daily PAR while in leaf, over peak daily PAR.

    A day in leaf is not a day of carbon gain. At 35.3 S daily PAR spans 2.89x from the winter to
    the summer solstice, and the two shoulders of the oak season are not symmetric: at the median
    green-up (DOS 98, 7 Oct) a marginal day is worth 77% of a solstice day, but at the median
    leaf-off (DOS 319, 16 May) only 42%. Because between-tree variation in this dataset sits mostly
    in the AUTUMN limb, unweighted leaf-on length systematically over-credits the cheapest days.

    Computed as a deterministic function of the fitted transition dates, so no refit is needed.
    CAVEAT recorded in the log: this weights by light alone. Canberra's highest-PAR days are also
    its driest, and the project already measures a summer NDVI depression, so a purely radiative
    weighting will over-credit mid-summer wherever trees are stomatally limited. That is why this
    is a SECONDARY predictor and `los_thr` remains primary.
    """
    t = np.arange(0, 366)
    par = par_climatology(t); peak = par.max()
    s = np.clip(np.nan_to_num(sos, nan=-1), 0, 365).astype(int)
    e = np.clip(np.nan_to_num(eos, nan=-1), 0, 365).astype(int)
    cum = np.concatenate([[0.0], np.cumsum(par)])
    out = (cum[np.maximum(e, s)] - cum[s]) / peak
    return np.where(np.isfinite(sos) & np.isfinite(eos) & (eos > sos), out, np.nan)


def collect(out="output/growth_phenology", expect=None):
    """Concatenate shards, add per-tree stability over the analysis seasons, write the CSV."""
    import glob
    files = sorted(glob.glob(f"{out}/phen_shards/phen_*.parquet"))
    # A shard killed at walltime writes nothing, and the duplicate check below cannot see an
    # ABSENT shard: on 2026-09-23, 12 of 20 shards died and collect() merged the other 8 without
    # complaint, so every downstream stage ran on ~40% of the oaks. With --expect, refuse unless
    # the shard set is exactly 0..expect-1.
    if expect is not None:
        have = {int(os.path.basename(f)[5:8]) for f in files}
        missing = sorted(set(range(expect)) - have)
        extra = sorted(have - set(range(expect)))
        if missing or extra:
            raise SystemExit(
                f"ABORT: expected shards 0..{expect - 1} in {out}/phen_shards; "
                f"missing {missing or 'none'}, unexpected {extra or 'none'}. Not collecting.")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    # A re-run with a different --nshards leaves the surplus shards of the previous, wider split
    # in place, and this glob would happily concatenate them: the same crown twice, once with a
    # stale fit. Refuse rather than average the two.
    dup = df.duplicated(["lab", "season_year"]).sum()
    if dup:
        raise SystemExit(
            f"ABORT: {dup} duplicated (lab, season_year) rows across {len(files)} shards in "
            f"{out}/phen_shards. This is the signature of stale shards from a run with a "
            f"different --nshards. Move the old shards aside and re-collect.")
    # Amendment A2: radiation-weighted season length, a deterministic function of the fitted dates
    df["los_par_weighted"] = par_weighted_season(df.sos_thr.values, df.eos_thr.values)
    df["par_per_leafon_day"] = df.los_par_weighted / df.los_thr.replace(0, np.nan)
    an = df[df.season_year.isin(ANALYSIS) & df.fit_converged.fillna(False)]
    st = an.groupby("lab").agg(n_seasons=("season_year", "nunique"), los_sd=("los_thr", "std"), sos_sd=("sos_thr", "std"),
                               eos_sd=("eos_thr", "std"), los_par_weighted_sd=("los_par_weighted", "std"),
                               integral_cv=("greenness_integral_fit", lambda v: v.std() / v.mean() if v.mean() else np.nan))
    df = df.merge(st, on="lab", how="left")
    df.to_csv(f"{out}/oak_phenology_features.csv", index=False)
    core = an.groupby("lab").size()
    print(f"{len(df)} crown-seasons; trees with >=2 converged analysis seasons: {(core >= 2).sum()}; "
          f"convergence in analysis seasons: {df[df.season_year.isin(ANALYSIS)].fit_converged.mean():.3f}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "collect":
        exp = int(sys.argv[sys.argv.index("--expect") + 1]) if "--expect" in sys.argv else None
        collect(expect=exp); sys.exit(0)
    main()
