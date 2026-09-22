"""Prompt 4 Stage 2 (part 2) — from per-cell LiDAR outputs to oak_lidar_features.csv

Reads what `lidar_epochs.py` wrote per 2 km cell (stats_<cell>_<epoch>.parquet,
stable_<cell>_<epoch>.npz) and produces, in this order:

  1. ERROR BUDGET per epoch pair (the pre-registered gate, §5), from the stable-surface
     samples: (a) open-ground DTM difference on 0.5 m cells that had ground returns and
     nothing above 2 m in BOTH epochs — a registration/datum check; (b) roof-like planar
     cells present in both epochs — normalised-height stability, the Stage A test that 2015
     could not do with class 6. bias = median, sigma = 1.4826 x MAD. Gate applied BEFORE any
     increment is released.
  2. WIDE TABLE per crown: every per-epoch statistic for 2015/2020/2025, for ALL crowns
     (the null model needs all genera), then the oak subset for delivery.
  3. INCREMENTS and three-epoch least-squares SLOPES (t = 2015.7, 2020.3, 2025.1).
  4. ALLOMETRIC BIOMASS: Jucker et al. 2017 (H x crown diameter) as primary. Coefficients are
     module constants and are FLAGGED FOR VERIFICATION against the paper's tables before any
     number leaves this repo. McPherson et al. 2016 urban equations are wired but return NaN
     until their species-group coefficients are entered in `mcpherson_coeffs.csv` — recorded
     as pending in the log rather than invented.
  5. EXPECTED-GROWTH NULL MODEL (§4): dAGB_J(2020->2025) ~ bs(p95_2020, 5) + bs(log area, 5)
     + genus + leaf_habit, fitted on STABLE crowns of all genera; growth_residual = observed
     minus expected; growth_efficiency = dAGB_J / area.
  6. QC: density flags (crown > 3 MAD-sigma from epoch median; cell pre-thin density anomalous),
     hard-surface flag (2025 returns/pulse < 1.2), tile-edge distance, polygon overlap, final
     core_panel, Stage A classes per pair, 2015 leaf state joined per cell.

Usage: python -m treespec.lidar_growth3 --work <growth dir> --out output/growth_phenology
"""
import argparse, glob, json, os, re, time
import numpy as np, pandas as pd

from treespec import paths

T0 = time.time()
EPOCH_T = {2015: 2015.7, 2020: 2020.3, 2025: 2025.1}
CELL = 2000
# --- Jucker et al. 2017 GCB (doi:10.1111/gcb.13388), global tree-level AGB from height x crown
#     diameter. VERIFIED 2026-09-22 against the reference implementation in the CRAN package
#     itcSegment (R/agb.R, github.com/cran/itcSegment):
#         AGB = (0.016 + a) * (H * CD)^(2.013 + b) * exp(0.204^2 / 2)
#     with a = 0, b = 0 for ANGIOSPERMS and a = 0.093, b = -0.223 for gymnosperms. Oaks are
#     angiosperms, so a = b = 0. H and CD in metres, AGB in kg.
#     The trailing exp(sigma^2/2) is the log-normal back-transformation correction (sigma = 0.204,
#     factor 1.0210); it was MISSING from the first version of this module, which therefore
#     under-predicted every biomass by 2.1%. It is a constant multiplier, so it cancels from any
#     ratio or from a slope fitted on log AGB, but it biases reported kg and any absolute increment.
JUCKER_A, JUCKER_B, JUCKER_SIGMA = 0.016, 2.013, 0.204
PAIRS = [(2020, 2025), (2015, 2020), (2015, 2025)]
CLS_T = dict(removal=-3.0, dieback=-1.5, implausible=5.0)


def log(m): print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


# ------------------------------------------------------------------ 1. error budget
GROUND_SUBSAMPLE = 17     # keep every Nth open-ground cell before intersecting epochs


def _load_stable(path):
    """Materialise a stable-surface file once. npz members decompress on every access, and the
    pair loop touches each epoch twice, so reading lazily costs the decompression three times."""
    with np.load(path) as z:
        return {k: z[k] for k in ("ground_cells", "roof_cells", "roof_h", "dtm")}


def error_budget(work, subsample=GROUND_SUBSAMPLE):
    """Pairwise bias and sigma on surfaces that cannot have changed.

    Open ground is subsampled before the intersection: a cell holds ~9 million ground cells, and
    intersecting two such sets costs ~3 s, so the full budget would spend ten minutes doing nothing
    but set arithmetic. A median and a MAD do not need nine million samples — every 17th cell
    leaves ~500,000, which is still four orders of magnitude more than either statistic requires.
    The subsample is systematic on a spatially arbitrary raster index, so it is a scatter across
    the cell rather than a contiguous block.
    """
    rows = []
    for f in sorted(glob.glob(f"{work}/stable/stable_*_2020.npz")):
        cell = re.search(r"stable_(\d+_\d+)_2020", f).group(1)
        S = {}
        for ep in (2015, 2020, 2025):
            p = f"{work}/stable/stable_{cell}_{ep}.npz"
            if os.path.exists(p):
                S[ep] = _load_stable(p)
        for a, b in PAIRS:
            if a not in S or b not in S:
                continue
            ga = S[a]["ground_cells"][::subsample]
            gb = S[b]["ground_cells"][::subsample]
            common = np.intersect1d(ga, gb, assume_unique=True)
            if common.size >= 200:
                da = S[a]["dtm"].reshape(-1)[common]
                db = S[b]["dtm"].reshape(-1)[common]
                d = db - da
                d = d[np.isfinite(d)]
                if d.size >= 200:
                    med = float(np.median(d))
                    rows.append(dict(cell=cell, pair=f"{a}_{b}", surface="open_ground_dtm", n=int(d.size),
                                     bias=med, sigma=float(1.4826 * np.median(np.abs(d - med)))))
            cr, ia, ib = np.intersect1d(S[a]["roof_cells"], S[b]["roof_cells"], return_indices=True,
                                        assume_unique=True)
            if cr.size >= 50:
                d = S[b]["roof_h"][ib] - S[a]["roof_h"][ia]
                d = d[np.isfinite(d)]
                if d.size >= 50:
                    med = float(np.median(d))
                    rows.append(dict(cell=cell, pair=f"{a}_{b}", surface="roof_like_normh", n=int(d.size),
                                     bias=med, sigma=float(1.4826 * np.median(np.abs(d - med)))))
        del S
    eb = pd.DataFrame(rows)
    verdicts = {}
    if len(eb):
        for pair in eb.pair.unique():
            for surf in eb.surface.unique():
                s_ = eb[(eb.pair == pair) & (eb.surface == surf)]
                if not len(s_):
                    continue
                bias, sigma = float(s_.bias.median()), float(s_.sigma.median())
                v = ("PASS" if abs(bias) < 0.15 and sigma < 0.25 else
                     "QUALIFIED" if abs(bias) < 0.40 and sigma < 0.50 else "FAIL")
                verdicts[f"{pair}:{surf}"] = dict(bias=round(bias, 4), sigma=round(sigma, 4),
                                                  n_cells=int(len(s_)),
                                                  bias_spread_cells=round(float(s_.bias.std()), 4),
                                                  verdict=v)
    return eb, verdicts


# ------------------------------------------------------------------ 2. wide table
def wide_table(work):
    parts = [pd.read_parquet(f) for f in sorted(glob.glob(f"{work}/stats/stats_*.parquet"))]
    st = pd.concat(parts, ignore_index=True)
    # a crown split across cells appears once per cell: keep the cell with the most returns
    st = st.sort_values("n_returns", ascending=False).drop_duplicates(["lab", "epoch"])
    keep = ["p10", "p25", "p50", "p75", "p90", "p95", "p99", "hmean", "hsd", "hskew", "hkurt", "hmax", "cover",
            "gapfrac", "crown_depth", "rumple", "crown_volume", "n_returns", "density", "mean_returns_per_pulse",
            "intensity_mean", "pulse_density_pre", "pulse_density_post"] + [c for c in st.columns if c.startswith("strat_")]
    w = st.pivot(index="lab", columns="epoch", values=[c for c in keep if c in st.columns])
    w.columns = [f"{a}_{int(b)}" for a, b in w.columns]
    cell = st.drop_duplicates("lab").set_index("lab")["cell"]
    w["cell"] = cell.reindex(w.index)
    return w.reset_index()


# ------------------------------------------------------------------ 3-4. increments, slopes, allometry
def agb_jucker(h, area):
    """Above-ground biomass (kg) for an angiosperm from height (m) and crown diameter (m)."""
    cd = 2 * np.sqrt(np.maximum(area, 1) / np.pi)          # area -> equivalent-circle diameter
    return JUCKER_A * (h * cd) ** JUCKER_B * np.exp(JUCKER_SIGMA ** 2 / 2)


def agb_mcpherson(h, area, species):
    """Pending: coefficients from McPherson et al. 2016 GTR-253 must be entered in mcpherson_coeffs.csv."""
    p = os.path.join(os.path.dirname(__file__), "mcpherson_coeffs.csv")
    if not os.path.exists(p):
        return np.full(len(h), np.nan)
    return np.full(len(h), np.nan)     # wired; filled in when coefficients are supplied


def add_growth(w, attrs):
    w = w.merge(attrs[["lab", "area_m2", "sp_list"]], on="lab", how="left")
    for ep in (2015, 2020, 2025):
        if f"p95_{ep}" in w:
            w[f"agb_jucker_{ep}"] = agb_jucker(w[f"p95_{ep}"].values, w.area_m2.values)
            w[f"agb_mcpherson_{ep}"] = agb_mcpherson(w[f"p95_{ep}"].values, w.area_m2.values, w.sp_list.values)
    for a, b in PAIRS:
        tag = f"{str(a)[2:]}{str(b)[2:]}"
        for v in ("p95", "p50", "crown_volume", "cover", "agb_jucker"):
            if f"{v}_{a}" in w and f"{v}_{b}" in w:
                w[f"d_{v}_{tag}"] = w[f"{v}_{b}"] - w[f"{v}_{a}"]
    # three-epoch least-squares slopes
    t = np.array([EPOCH_T[e] for e in (2015, 2020, 2025)])
    for v in ("p95", "crown_volume", "agb_jucker"):
        Y = np.column_stack([w.get(f"{v}_{e}", pd.Series(np.nan, index=w.index)).values for e in (2015, 2020, 2025)])
        ok = np.isfinite(Y).sum(1)
        slope = np.full(len(w), np.nan); se = np.full(len(w), np.nan); r2 = np.full(len(w), np.nan)
        m3 = ok == 3
        if m3.any():
            tt = t - t.mean(); yy = Y[m3] - Y[m3].mean(1, keepdims=True)
            b = (yy @ tt) / (tt @ tt); pred = np.outer(b, tt); res = yy - pred
            sse = (res ** 2).sum(1); sst = (yy ** 2).sum(1)
            slope[m3] = b; se[m3] = np.sqrt(sse / 1) / np.sqrt(tt @ tt); r2[m3] = 1 - sse / np.where(sst > 0, sst, np.nan)
        m2 = ok == 2
        if m2.any():
            for i in np.flatnonzero(m2):
                f = np.isfinite(Y[i]); slope[i] = (Y[i][f][1] - Y[i][f][0]) / (t[f][1] - t[f][0])
        w[f"growth_{v}_slope"] = slope; w[f"growth_{v}_slope_se"] = se; w[f"growth_{v}_slope_r2"] = r2
        w[f"n_epochs_valid_{v}"] = ok
    return w


# ------------------------------------------------------------------ 5. null model
def null_model(w, habit):
    import statsmodels.formula.api as smf
    d = w.merge(habit, on="lab", how="left")
    d["genus"] = d.sp_list.str.split("_").str[0]
    d["log_area"] = np.log(d.area_m2.clip(lower=50))
    # NOT "y": the frame carries the crown northing in `y`, and naming the response `y` silently
    # overwrote it, which fed a nonsense tile-edge distance into the core panel and emptied it.
    d["_nm_response"] = d["d_agb_jucker_2025"]
    fit = d[(d.cls_2025 == "stable") & d._nm_response.notna() & d.p95_2020.notna() & d.leaf_habit.notna()]
    m = smf.ols("_nm_response ~ bs(p95_2020, df=5) + bs(log_area, df=5) + C(genus) + C(leaf_habit)", data=fit).fit()
    pred = m.predict(d.assign(genus=np.where(d.genus.isin(fit.genus.unique()), d.genus, fit.genus.mode()[0]),
                              leaf_habit=d.leaf_habit.fillna(fit.leaf_habit.mode()[0])))
    d["expected_agb_growth_2025"] = pred.values
    d["growth_residual"] = d._nm_response - d.expected_agb_growth_2025
    d["growth_efficiency"] = d._nm_response / d.area_m2
    d = d.drop(columns="_nm_response")
    return d, dict(n_fit=int(len(fit)), r2=round(float(m.rsquared), 4), formula=str(m.model.formula))


# ------------------------------------------------------------------ 6. QC and classes
def classify(d, tag, sigma):
    """Stage A classes on one epoch pair; thresholds rescale to 3 sigma if the budget is noisier."""
    t_rem = min(CLS_T["removal"], -3 * sigma); t_die = min(CLS_T["dieback"], -3 * sigma)
    t_imp = max(CLS_T["implausible"], 3 * sigma)
    dp = d[f"d_p95_{tag}"]; p95_after = d[f"p95_20{tag[2:]}"]
    return np.select([(dp <= t_rem) & (p95_after < 3.0), dp <= t_die, dp >= t_imp],
                     ["removal", "dieback", "implausible"], default="stable")


def qc(d, work, oak_ids):
    for ep in (2015, 2020, 2025):
        c = f"density_{ep}"
        if c in d:
            med = d[c].median(); mad = 1.4826 * (d[c] - med).abs().median()
            d[f"density_flag_{ep}"] = (d[c] - med).abs() > 3 * mad
        c = f"pulse_density_pre_{ep}"
        if c in d:
            med = d[c].median(); mad = 1.4826 * (d[c] - med).abs().median()
            d[f"tile_density_flag_{ep}"] = (d[c] - med).abs() > 3 * max(mad, 1e-6)
    d["hard_surface_flag_2025"] = d.get("mean_returns_per_pulse_2025", pd.Series(np.nan, index=d.index)) < 1.2
    # tile-edge distance from the crown centroid to its 2 km cell boundary
    e = (d.cell.str.split("_").str[0].astype(float)); n = (d.cell.str.split("_").str[1].astype(float))
    d["edge_dist_m"] = np.minimum.reduce([d.x - e, e + CELL - d.x, d.y - n, n + CELL - d.y])
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/scratch/xe2/jb5097/tree-species-full-nora/growth")
    ap.add_argument("--out", default="output/growth_phenology")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    eb, verdicts = error_budget(a.work)
    eb.to_csv(f"{a.out}/error_budget_by_pair.csv", index=False)
    json.dump(verdicts, open(f"{a.out}/error_budget_verdicts.json", "w"), indent=1)
    log(f"error budget: {json.dumps(verdicts)}")
    gate = verdicts.get("2020_2025:roof_like_normh", verdicts.get("2020_2025:open_ground_dtm", {})).get("verdict", "FAIL")
    if gate == "FAIL":
        open(f"{a.out}/CONTRACT_VIOLATION.md", "w").write("# CONTRACT VIOLATION\n\n2020<->2025 error budget FAILED. No increments released.\n\n" + json.dumps(verdicts, indent=1))
        log("GATE FAIL on 2020<->2025 — stopping before increments"); return
    sigma_gate = verdicts.get("2020_2025:roof_like_normh", verdicts.get("2020_2025:open_ground_dtm"))["sigma"]

    attrs = pd.read_csv(os.path.join(paths.CROWNS_DIR, "singles_2020_attrs.csv"))
    habit = pd.read_csv("output/lidar/crown_structure_2020_2025.csv", low_memory=False, usecols=["lab", "leaf_habit"])
    w = wide_table(a.work); log(f"wide table: {len(w)} crowns")
    w = add_growth(w, attrs)
    w = w.merge(attrs[["lab", "cx", "cy", "n_stem", "district"]].rename(columns={"cx": "x", "cy": "y"}), on="lab", how="left")
    for aa, bb in PAIRS:
        tag = f"{str(aa)[2:]}{str(bb)[2:]}"
        if f"d_p95_{tag}" in w:
            w[f"cls_{tag}"] = classify(w, tag, sigma_gate)
    w["cls_2025"] = w["cls_2025"] if "cls_2025" in w else "stable"
    d, nm = null_model(w, habit); log(f"null model: {nm}")
    d = qc(d, a.work, set(attrs.loc[attrs.sp_list.str.startswith("Quercus", na=False), "lab"]))

    # leaf state per 2 km cell
    ls = pd.read_csv(f"{a.out}/act2015_leafstate_by_tile.csv")
    ls["cell"] = ls.easting.astype(int).astype(str) + "_" + ls.northing.astype(int).astype(str)
    d = d.merge(ls[["cell", "leafstate_2015", "leafstate_conf"]], on="cell", how="left")
    d["leafstate_2015"] = d.leafstate_2015.fillna("partial leaf-off (season unresolved)")
    d["season_2020"] = "autumn (13 Apr-6 May)"; d["season_2025"] = "late summer (17-21 Feb)"

    # final core panel
    oakg = pd.read_csv(os.path.join(paths.CROWNS_DIR, "singles_2020_labelqa.csv"), usecols=["lab", "agree", "knn_d_med", "tier"])
    d = d.merge(oakg, on="lab", how="left")
    canopy_ok = np.all([(d.get(f"n_returns_{ep}", pd.Series(0, index=d.index)) * d.get(f"cover_{ep}", pd.Series(0, index=d.index))) >= 500 for ep in (2015, 2020, 2025)], axis=0)
    d["core_panel"] = (d.agree.fillna(False).astype(bool) & (d.n_stem == 1) & (d.area_m2 >= 150) & (d.knn_d_med >= 36)
                       & canopy_ok & (d.edge_dist_m >= 10))
    if int(d["core_panel"].sum()) == 0:
        log("WARNING: core panel is EMPTY — check the clause counts below before trusting anything")
        for nm, v in (("agree", d.agree.fillna(False).astype(bool)), ("n_stem==1", d.n_stem == 1),
                      ("area>=150", d.area_m2 >= 150), ("knn>=36", d.knn_d_med >= 36),
                      ("edge>=10", d.edge_dist_m >= 10), ("canopy>=500", canopy_ok)):
            log(f"    {nm}: {int(pd.Series(v).fillna(False).sum())}/{len(d)}")
    oaks = d[d.sp_list.str.startswith("Quercus", na=False)].copy()
    oaks.to_csv(f"{a.out}/oak_lidar_features.csv", index=False)
    d.to_parquet(f"{a.work}/intermediate/all_crowns_lidar_features.parquet", index=False)
    summ = dict(n_oaks=int(len(oaks)), core_panel=int(oaks.core_panel.sum()),
                epochs_valid_3=int((oaks.n_epochs_valid_p95 == 3).sum()),
                gate_2020_2025=gate, sigma_gate=sigma_gate, null_model=nm,
                median_d_p95_2025=float(oaks.d_p95_2025.median()), median_d_agb_2025=float(oaks.d_agb_jucker_2025.median()),
                cls_2025=oaks.cls_2025.value_counts().to_dict(),
                leafstate=oaks.leafstate_2015.value_counts().to_dict(),
                jucker_coeffs_verified="itcSegment R/agb.R, 2026-09-22", mcpherson_pending=True)
    json.dump(summ, open(f"{a.out}/stage2_summary.json", "w"), indent=1, default=str)
    log(json.dumps(summ, default=str))


if __name__ == "__main__":
    main()
