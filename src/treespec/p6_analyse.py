"""prompt6 — do crown PlanetScope series differ between LiDAR-affected and healthy eucalypts? (first pass)

Hypothesis-generating. Reads the p6_extract Parquet shards for the prompt5 sample (86 affected + 2
reserves + 500 healthy large stand-alone eucalypts) and writes, under output/euc_dieback_ts/:

  tables/  coverage, stress months, paired monthly differences, feature screen, classifier AUCs,
           cluster membership and composition
  figures/ fig1_coverage, fig2_population_context, fig3_departure_by_treatment, fig4_positive_control,
           fig5_feature_screen, fig6_clusters, fig7_cluster_heatmap, fig8_classifier
  data/    crown_scene.parquet (QC'd long table with indices), crown_month.parquet, crown_features.parquet
  numbers.json  every number quoted in RESULTS.md

Central quantity: DEPARTURE = crown index − background-ring index (the fixed donut, p6_extract),
per scene, then monthly medians per crown. H1: affected crowns depart less from their background
than healthy crowns, most of all when the population is under stress.

Run from the repo root:  python -m treespec.p6_analyse
"""
import json, os, sys, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")

EXT = os.environ.get("P6_EXT", "/scratch/xe2/jb5097/tree-species-full-nora/p6/extract")
SAMPLE = "output/euc_sample/sample.csv"
OUT = os.environ.get("P6_OUT", "output/euc_dieback_ts")
BANDS = ["coastal_blue", "blue", "green_i", "green", "yellow", "red", "red_edge", "nir"]
FOOT = ["crown", "ring", "rveg", "cent", "interior", "ringne"]
INDICES = ["ndvi", "ndre", "gndvi", "cire", "nirv", "grvi", "bright", "rRED", "rNIR", "rRE", "rBLUE"]
MAIN_IDX = ["ndvi", "ndre", "gndvi", "cire", "nirv", "grvi", "bright"]
MIN_CLEAR = 0.9          # share of crown pixels clear in the scene
MIN_RING = 5             # clear ring pixels in the scene
REGION_END = {"ARBO": "2025-03", "BELC": "2024-02", "WODN": "2024-02", "MJRA": "2024-07"}
RNG = np.random.default_rng(0)
N = {}
CL = {}


def idx(df, f):
    g = lambda b: df[f"{f}_{b}"].astype(float)
    nir, red, re, grn, blu = g("nir"), g("red"), g("red_edge"), g("green"), g("blue")
    out = pd.DataFrame(index=df.index)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["ndvi"] = (nir - red) / (nir + red)
        out["ndre"] = (nir - re) / (nir + re)
        out["gndvi"] = (nir - grn) / (nir + grn)
        out["cire"] = nir / re - 1
        out["nirv"] = out["ndvi"] * nir / 1e4
        out["grvi"] = (grn - red) / (grn + red)
        out["bright"] = (blu + grn + red + nir) / 4e4
        out["rRED"], out["rNIR"], out["rRE"], out["rBLUE"] = red / 1e4, nir / 1e4, re / 1e4, blu / 1e4
    return out.add_prefix(f"{f}_")


# ------------------------------------------------------------------ 1. assemble + QC
def load():
    fs = sorted(f for f in os.listdir(EXT) if f.endswith(".parquet"))
    d = pd.concat([pd.read_parquet(f"{EXT}/{f}") for f in fs], ignore_index=True)
    N["shards"] = len(fs); N["rows_raw"] = len(d)
    # the same scene can sit in two overlapping orders: keep the copy with most clear crown pixels
    d = d.sort_values("n_crown", ascending=False).drop_duplicates(["cid", "stem"])
    N["rows_dedup"] = len(d)
    t = pd.to_datetime(d.stem.str[:15], format="%Y%m%d_%H%M%S") + pd.Timedelta(hours=10)   # local date
    d["date"] = t.dt.normalize()
    d["ym"] = d.date.dt.to_period("M")
    d["season"] = np.where(d.date.dt.month >= 7, d.date.dt.year + 1, d.date.dt.year)       # 1 Jul-30 Jun, labelled by January
    d["clear_frac"] = d.n_crown / d.npix_crown.clip(lower=1)
    ok = (d.clear_frac >= MIN_CLEAR) & (d.n_ring >= MIN_RING)
    N["rows_qc_clear"] = int(ok.sum())
    d = d[ok].copy()
    for f in FOOT:
        d = d.join(idx(d, f))
    for i in INDICES:
        d[f"dep_{i}"] = d[f"crown_{i}"] - d[f"ring_{i}"]           # departure from background (fixed donut)
        d[f"depv_{i}"] = d[f"crown_{i}"] - d[f"rveg_{i}"]          # vs vegetated ring pixels
        d[f"depne_{i}"] = d[f"crown_{i}"] - d[f"ringne_{i}"]       # vs the old (bugged) ring rule
    # per-crown outlier screen on crown NDVI (haze / shadow the UDM missed): 3 IQR fences within crown x season
    g = d.groupby(["cid", "season"])["crown_ndvi"]
    q1, q3 = g.transform(lambda s: s.quantile(.25)), g.transform(lambda s: s.quantile(.75))
    iqr = q3 - q1
    bad = (d.crown_ndvi < q1 - 3 * iqr) | (d.crown_ndvi > q3 + 3 * iqr)
    N["rows_outlier_dropped"] = int(bad.sum())
    d = d[~bad].copy()
    N["rows_final"] = len(d)
    return d


def attrs():
    s = pd.read_csv(SAMPLE)
    s["pair_of"] = s.pair_of.astype("Int64")
    s["aff"] = (s.treatment == "affected").astype(int)
    s["dead"] = s.visual_rating.eq("dead/stag")
    s["aff_confirmed"] = s.aff.eq(1) & s.visual_flag.isin(["visual_confirms"])
    s["region"] = np.select([s.ps_WODN, s.ps_BELC, s.ps_MJRA, s.ps_ARBO], ["WODN", "BELC", "MJRA", "ARBO"], "NA")
    return s.rename(columns={"crownID": "cid"})


# ------------------------------------------------------------------ helpers
def auc(y, x):
    m = ~np.isnan(x)
    y, x = y[m], x[m]
    if y.sum() < 5 or (1 - y).sum() < 5:
        return np.nan
    return stats.mannwhitneyu(x[y == 1], x[y == 0]).statistic / (y.sum() * (1 - y).sum())


def block_boot(df, fn, n=300):
    """Bootstrap by resampling 1 km blocks (the sample's clustering unit)."""
    blocks = df.block_1km.unique()
    gi = {b: np.where(df.block_1km.values == b)[0] for b in blocks}
    out = []
    for _ in range(n):
        ix = np.concatenate([gi[b] for b in RNG.choice(blocks, len(blocks))])
        out.append(fn(df.iloc[ix]))
    out = np.array(out, float)
    return np.nanpercentile(out, 2.5), np.nanpercentile(out, 97.5)


def hedges(a, b):
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp


def main():
    os.makedirs(f"{OUT}/tables", exist_ok=True); os.makedirs(f"{OUT}/figures", exist_ok=True)
    os.makedirs(f"{OUT}/data", exist_ok=True)
    s = attrs()
    d = load()
    d = d.merge(s[["cid", "aff", "region"]], on="cid", how="left")
    d.to_parquet(f"{OUT}/data/crown_scene.parquet", index=False)

    # ---------------- coverage (halt rule: a structural hole stops the run)
    cov = d.groupby("cid").agg(n_scenes=("stem", "size"), first=("date", "min"), last=("date", "max"))
    per_season = d.groupby(["cid", "season"]).size().unstack(fill_value=0)
    cov = cov.join(per_season.add_prefix("n_s"))
    s = s.merge(cov, left_on="cid", right_index=True, how="left")
    s["n_scenes"] = s.n_scenes.fillna(0)
    N["crowns_in_sample"] = len(s); N["crowns_with_series"] = int((s.n_scenes > 0).sum())
    N["crowns_ge100_scenes"] = int((s.n_scenes >= 100).sum())
    N["median_scenes_per_crown"] = float(s.n_scenes.median())
    for sea in (2021, 2022, 2023, 2024):
        c = f"n_s{sea}"
        N[f"share_ge10_scenes_season{sea}"] = float((s.get(c, pd.Series(0, index=s.index)).fillna(0) >= 10).mean())
    N["last_date_by_region"] = s.groupby("region")["last"].max().astype(str).to_dict()
    s.to_csv(f"{OUT}/tables/coverage_by_crown.csv", index=False)
    if N["crowns_with_series"] < 0.9 * len(s) and not os.environ.get("P6_TEST"):
        json.dump(N, open(f"{OUT}/numbers.json", "w"), indent=1, default=str)
        sys.exit(f"HALT: only {N['crowns_with_series']} of {len(s)} crowns have a series — structural hole, see coverage_by_crown.csv")

    # ---------------- monthly medians per crown
    cols = [f"{f}_{i}" for f in ("crown", "ring", "rveg", "cent") for i in INDICES] + \
           [f"{p}_{i}" for p in ("dep", "depv", "depne") for i in INDICES]
    m = d.groupby(["cid", "ym"])[cols].median()
    m["n_obs"] = d.groupby(["cid", "ym"]).size()
    m = m.reset_index().merge(s[["cid", "aff", "dead", "aff_confirmed", "excellent", "block_1km", "pair_of", "region",
                                 "role"]], on="cid")
    m["date"] = m.ym.dt.to_timestamp()
    m.to_parquet(f"{OUT}/data/crown_month.parquet", index=False)
    months = sorted(m.ym.unique())

    # ---------------- population context and stress months (data-driven, from HEALTHY crowns + all rings)
    pop = m.groupby("ym").agg(ring_ndvi=("ring_ndvi", "median"), crown_ndvi=("crown_ndvi", "median"),
                              dep_ndvi=("dep_ndvi", "median"), n=("cid", "nunique"))
    pop = pop[pop.n >= 50]
    moy = pop.index.month
    clim = pop.groupby(moy)["ring_ndvi"].transform("median")
    sd = (pop.ring_ndvi - clim).std()
    pop["ring_anom_z"] = (pop.ring_ndvi - clim) / sd
    climc = pop.groupby(moy)["crown_ndvi"].transform("median")
    pop["crown_anom_z"] = (pop.crown_ndvi - climc) / (pop.crown_ndvi - climc).std()
    # stress = months where the background AND the crowns are both below their month-of-year norm by >= 0.75 SD
    pop["stress"] = (pop.ring_anom_z <= -0.75) & (pop.crown_anom_z <= -0.5)
    pop.to_csv(f"{OUT}/tables/population_monthly.csv")
    stress_m = set(pop.index[pop.stress])
    N["stress_months"] = [str(x) for x in sorted(stress_m)]
    m["stress"] = m.ym.isin(stress_m)

    # ---------------- H1 monthly: affected vs healthy departure, all crowns and paired
    rows = []
    for ym in months:
        mm = m[m.ym == ym]
        if mm.aff.sum() < 10:
            continue
        for i in MAIN_IDX:
            a, h = mm.loc[mm.aff == 1, f"dep_{i}"].values, mm.loc[mm.aff == 0, f"dep_{i}"].values
            rows.append(dict(ym=str(ym), index=i, n_aff=int((~np.isnan(a)).sum()), n_hea=int((~np.isnan(h)).sum()),
                             med_aff=np.nanmedian(a), med_hea=np.nanmedian(h), g=hedges(a, h),
                             auc_hea_gt=auc((mm.aff == 0).values.astype(int), mm[f"dep_{i}"].values),
                             stress=ym in stress_m))
    mon = pd.DataFrame(rows)
    mon.to_csv(f"{OUT}/tables/monthly_departure_aff_vs_healthy.csv", index=False)

    # paired: affected minus mean of its size-matched healthy partners, same month
    part = s[s.role.eq("paired") & s.aff.eq(0)][["cid", "pair_of"]].rename(columns={"cid": "hid", "pair_of": "aid"})
    pr = []
    mi = m.set_index(["cid", "ym"])
    for i in MAIN_IDX:
        v = mi[f"dep_{i}"]
        hv = part.merge(v.rename("h").reset_index(), left_on="hid", right_on="cid").groupby(["aid", "ym"]).h.mean()
        av = v.rename("a").reset_index().rename(columns={"cid": "aid"}).set_index(["aid", "ym"]).a
        j = pd.concat([av, hv], axis=1, join="inner").dropna()
        j["diff"] = j.a - j.h
        j = j.reset_index()
        for ym, g in j.groupby("ym"):
            if len(g) < 10:
                continue
            bs = [RNG.choice(g["diff"].values, len(g)).mean() for _ in range(500)]
            pr.append(dict(index=i, ym=str(ym), n_pairs=len(g), mean_diff=g["diff"].mean(),
                           lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), stress=ym in stress_m))
    pairs = pd.DataFrame(pr)
    pairs.to_csv(f"{OUT}/tables/paired_monthly_departure.csv", index=False)

    # ---------------- per-crown features
    feats = crown_features(m, stress_m)
    feats = feats.merge(s[["cid", "aff", "dead", "aff_confirmed", "excellent", "block_1km", "region", "cx", "cy",
                           "p95_2020", "area_m2", "ring_canopy_frac_2020", "grassy_context"]], on="cid")
    feats.to_parquet(f"{OUT}/data/crown_features.parquet", index=False)

    # ---------------- feature screen: univariate AUC (healthy > affected => AUC > 0.5 means affected LOWER)
    fcols = [c for c in feats.columns if c.startswith(("f_",))]
    y = feats.aff.values
    scr = []
    for c in fcols:
        x = feats[c].values.astype(float)
        if np.isnan(x).mean() > 0.3:
            continue
        a_ = auc(y, x)
        g_ = hedges(x[y == 1], x[y == 0])
        p = stats.mannwhitneyu(x[(y == 1) & ~np.isnan(x)], x[(y == 0) & ~np.isnan(x)]).pvalue
        scr.append(dict(feature=c, auc_aff_high=a_, g=g_, p=p, n=int((~np.isnan(x)).sum())))
    scr = pd.DataFrame(scr)
    scr["sep"] = (scr.auc_aff_high - 0.5).abs()
    scr["q_bh"] = bh(scr.p.values)
    scr = scr.sort_values("sep", ascending=False)
    # block-bootstrap CI for the top 25
    ci = []
    for c in scr.feature.head(25):
        lo, hi = block_boot(feats[["block_1km", "aff", c]].dropna(), lambda z: auc(z.aff.values, z[c].values.astype(float)), n=300)
        ci.append((c, lo, hi))
    ci = pd.DataFrame(ci, columns=["feature", "auc_lo", "auc_hi"])
    scr = scr.merge(ci, on="feature", how="left")
    scr.to_csv(f"{OUT}/tables/feature_screen.csv", index=False)

    # positive control: dead/stag vs healthy
    pc = []
    for c in fcols:
        x = feats[c].values.astype(float)
        sel = feats.dead | (feats.aff == 0)
        pc.append(dict(feature=c, auc_dead_high=auc(feats.dead[sel].values.astype(int), x[sel.values]),
                       n_dead=int((feats.dead & ~np.isnan(x)).sum())))
    pc = pd.DataFrame(pc)
    pc["sep"] = (pc.auc_dead_high - 0.5).abs()
    pc = pc.sort_values("sep", ascending=False)
    pc.to_csv(f"{OUT}/tables/positive_control_dead_vs_healthy.csv", index=False)

    # sensitivity: confirmed-affected vs excellent healthy
    sens = []
    for c in scr.feature.head(25):
        sel = feats.aff_confirmed | ((feats.aff == 0) & feats.excellent)
        sens.append(dict(feature=c, auc_confirmed_vs_excellent=auc(feats.aff_confirmed[sel].values.astype(int),
                                                                     feats.loc[sel, c].values.astype(float)),
                         n_aff=int(feats.aff_confirmed.sum()), n_hea=int(((feats.aff == 0) & feats.excellent).sum())))
    pd.DataFrame(sens).to_csv(f"{OUT}/tables/feature_screen_purity_sensitivity.csv", index=False)

    # ---------------- multivariate, grouped by 1 km block
    clf = classifier(feats, fcols)
    clf.to_csv(f"{OUT}/tables/classifier_auc.csv", index=False)

    # ---------------- time-series clustering
    cl = clustering(m, s, months, stress_m)

    N["n_features_screened"] = len(scr)
    N["n_features_q_lt_0.05"] = int((scr.q_bh < 0.05).sum())
    N["top_features"] = scr.head(10)[["feature", "auc_aff_high", "auc_lo", "auc_hi", "g", "q_bh"]].round(3).to_dict("records")
    N["positive_control_top"] = pc.head(8).round(3).to_dict("records")
    N["classifier"] = clf.round(3).to_dict("records")
    N["clusters"] = cl
    json.dump(N, open(f"{OUT}/numbers.json", "w"), indent=1, default=str)
    figures(d, m, pop, mon, pairs, scr, pc, clf, feats)
    print(json.dumps({k: N[k] for k in N if k not in ("top_features", "positive_control_top", "classifier", "clusters")},
                     indent=1, default=str))


def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def crown_features(m, stress_m):
    """Per-crown summaries of the monthly series. Only months before each region's imagery end exist."""
    out = []
    for cid, g in m.groupby("cid"):
        g = g.sort_values("ym")
        r = {"cid": cid, "n_months": len(g)}
        t = (g.date - pd.Timestamp("2020-01-01")).dt.days.values / 365.25
        for p in ("dep", "crown", "ring", "depv", "cent"):
            for i in MAIN_IDX:
                v = g[f"{p}_{i}"].values.astype(float)
                ok = ~np.isnan(v)
                if ok.sum() < 12:
                    continue
                k = f"{p}_{i}"
                r[f"f_{k}_mean"] = np.nanmean(v)
                st = g.ym.isin(stress_m).values
                if st.sum() >= 2 and (~st).sum() >= 6:
                    r[f"f_{k}_stress"] = np.nanmean(v[st])
                    r[f"f_{k}_stressgap"] = np.nanmean(v[st]) - np.nanmean(v[~st])
                # season means and the spring-2023 dry-down (Oct-Nov 2023 vs Aug-Sep 2023)
                for sea in (2022, 2023, 2024):
                    sm = ((g.ym.dt.month >= 7) & (g.ym.dt.year == sea - 1)) | ((g.ym.dt.month < 7) & (g.ym.dt.year == sea))
                    if np.isfinite(v[sm.values]).sum() >= 4:
                        r[f"f_{k}_s{sea}"] = np.nanmean(v[sm.values])
                pre = g.ym.isin(pd.period_range("2023-08", "2023-09", freq="M")).values
                dry = g.ym.isin(pd.period_range("2023-10", "2023-11", freq="M")).values
                if np.isfinite(v[pre]).any() and np.isfinite(v[dry]).any():
                    r[f"f_{k}_dd2023"] = np.nanmean(v[dry]) - np.nanmean(v[pre])
                # trend (Theil-Sen, per year) and instability (sd of residual about the crown's month-of-year mean)
                if ok.sum() >= 18:
                    r[f"f_{k}_trend"] = stats.theilslopes(v[ok], t[ok])[0]
                    moy = g.ym.dt.month.values
                    res = v - pd.Series(v).groupby(moy).transform("mean").values
                    r[f"f_{k}_resid_sd"] = np.nanstd(res)
                    r[f"f_{k}_amp"] = pd.Series(v).groupby(moy).mean().agg(lambda z: z.max() - z.min())
                # coupling: how closely the crown tracks its own background (raw, and after removing
                # each series' month-of-year mean, i.e. co-movement beyond the shared seasonal cycle)
                if p == "crown":
                    rv = g[f"ring_{i}"].values.astype(float)
                    both = ok & ~np.isnan(rv)
                    if both.sum() >= 18:
                        cv, rr_ = v[both], rv[both]
                        r[f"f_coup_{i}_r"] = np.corrcoef(cv, rr_)[0, 1]
                        r[f"f_coup_{i}_beta"] = np.cov(cv, rr_)[0, 1] / np.var(rr_, ddof=1)
                        moy = g.ym.dt.month.values[both]
                        ca = cv - pd.Series(cv).groupby(moy).transform("mean").values
                        ra = rr_ - pd.Series(rr_).groupby(moy).transform("mean").values
                        if np.std(ra) > 0 and np.std(ca) > 0:
                            r[f"f_coup_{i}_anom_r"] = np.corrcoef(ca, ra)[0, 1]
                            r[f"f_coup_{i}_anom_beta"] = np.cov(ca, ra)[0, 1] / np.var(ra, ddof=1)
                # last 12 available months minus first 12
                if ok.sum() >= 30:
                    r[f"f_{k}_late_minus_early"] = np.nanmean(v[ok][-12:]) - np.nanmean(v[ok][:12])
        out.append(r)
    return pd.DataFrame(out)


def classifier(feats, fcols):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    sets = {
        "departure (crown − ring)": [c for c in fcols if c.startswith("f_dep_")],
        "crown only": [c for c in fcols if c.startswith("f_crown_")],
        "ring only (site)": [c for c in fcols if c.startswith("f_ring_")],
        "crown–ring coupling": [c for c in fcols if c.startswith("f_coup_")],
        "centre pixel": [c for c in fcols if c.startswith("f_cent_")],
        "all spectral": fcols,
        "xy only": ["cx", "cy"],
        "size only (p95, area)": ["p95_2020", "area_m2"],
    }
    y = feats.aff.values; grp = feats.block_1km.values
    rows = []
    for name, cols in sets.items():
        X = feats[cols].values.astype(float)
        aucs = []
        for rep in range(5):
            # shuffle block order per repeat so GroupKFold folds differ
            ub = np.unique(grp); perm = dict(zip(ub, RNG.permutation(len(ub))))
            g2 = np.array([perm[b] for b in grp])
            p = np.zeros(len(y))
            for tr, te in GroupKFold(5).split(X, y, g2):
                mdl = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3,
                                                     class_weight="balanced", random_state=rep)
                mdl.fit(X[tr], y[tr]); p[te] = mdl.predict_proba(X[te])[:, 1]
            aucs.append(roc_auc_score(y, p))
        rows.append(dict(feature_set=name, n_features=len(cols), auc_mean=np.mean(aucs), auc_min=np.min(aucs),
                         auc_max=np.max(aucs)))
    return pd.DataFrame(rows)


def clustering(m, s, months, stress_m):
    """k-means on each crown's monthly DEPARTURE series (NDVI and NDRE), two ways:
    level  = the departure itself (captures 'departs less from its background');
    change = departure minus the crown's own Oct 2020 - Sep 2021 mean (decline regardless of level);
    shape  = departure minus the healthy-population median that month, z-scored within crown (the
             trajectory of the individual's deviation, with level and scale removed).
    (Subtracting one shared monthly vector from every crown would leave k-means unchanged, so the
    population-median removal only matters combined with the per-crown z-score.)
    Window: 2020-10 .. 2024-02, the span every region's imagery covers. Gaps <= 2 months interpolated;
    crowns with > 25% of months missing are left out and counted."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    win = pd.period_range("2020-10", "2024-02", freq="M")
    res = {}
    for i in ("ndvi", "ndre"):
        piv = m.pivot_table(index="cid", columns="ym", values=f"dep_{i}").reindex(columns=win)
        hmed = m[m.aff == 0].groupby("ym")[f"dep_{i}"].median().reindex(win)
        keep = piv.isna().mean(axis=1) <= 0.25
        piv = piv[keep].T.interpolate(limit=2, limit_direction="both").T
        piv = piv.T.fillna(piv.T.mean()).T
        base = piv.loc[:, pd.period_range("2020-10", "2021-09", freq="M")].mean(axis=1).values[:, None]
        an = piv.values - hmed.values[None, :]
        reps = {"level": piv.values,                                   # the departure itself
                "change": piv.values - base,                           # vs the crown's own 2020-21 baseline
                "shape": (an - an.mean(1, keepdims=True)) / an.std(1, keepdims=True)}   # trajectory shape only
        for mode, X in reps.items():
            best = None
            sil = {}
            for k in range(2, 7):
                km = KMeans(k, n_init=20, random_state=0).fit(X)
                sil[k] = silhouette_score(X, km.labels_)
            kb = max(sil, key=sil.get)
            for k in sorted({2, 3, 4, kb}):
                km = KMeans(k, n_init=20, random_state=0).fit(X)
                lab = pd.Series(km.labels_, index=piv.index, name="cluster")
                j = s.set_index("cid").loc[lab.index, ["aff", "dead"]].join(lab)
                tab = pd.crosstab(j.cluster, j.aff)
                chi = stats.chi2_contingency(tab) if tab.shape == (k, 2) else (np.nan, np.nan)
                comp = j.groupby("cluster").agg(n=("aff", "size"), n_aff=("aff", "sum"), n_dead=("dead", "sum"))
                comp["share_aff"] = comp.n_aff / comp.n
                cent = pd.DataFrame(km.cluster_centers_, columns=[str(p) for p in win])
                tag = f"{i}_{mode}_k{k}"
                comp.to_csv(f"{OUT}/tables/cluster_{tag}_composition.csv")
                cent.to_csv(f"{OUT}/tables/cluster_{tag}_centroids.csv")
                lab.to_csv(f"{OUT}/tables/cluster_{tag}_members.csv")
                if i == "ndvi":
                    CL[tag] = (piv.index, km.labels_, X, [str(p) for p in win])
                res[tag] = dict(k=k, silhouette=round(sil[k], 3), chi2_p=float(chi[1]) if not np.isnan(chi[0]) else None,
                                n_crowns=int(len(lab)), n_dropped_missing=int((~keep).sum()),
                                share_aff_by_cluster=comp.share_aff.round(3).to_dict(),
                                n_by_cluster=comp.n.to_dict(), best_k_by_silhouette=kb)
    return res


def figures(d, m, pop, mon, pairs, scr, pc, clf, feats):
    sys.path.insert(0, "output/report_interim1/scripts")
    from ri1style import setup, title, INK, INK2, INK3, GRID
    import matplotlib.pyplot as plt
    setup()
    A, H = "#bf6516", "#0d8a7a"
    F = f"{OUT}/figures"
    shade = lambda ax: [ax.axvspan(p.to_timestamp(), (p + 1).to_timestamp(), color="#f3d9d0", lw=0, zorder=0)
                        for p in pop.index[pop.stress]]
    # fig1 coverage
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
    c = d.groupby([d.date.dt.to_period("M"), "region"]).cid.nunique().unstack()
    for r in c.columns:
        ax[0].plot(c.index.to_timestamp(), c[r], label=r, lw=1.5)
    ax[0].set_ylabel("crowns with ≥ 1 clear scene"); ax[0].legend(ncol=4)
    n = d.groupby("cid").size()
    ax[1].hist(n, bins=40, color=H); ax[1].set_xlabel("clear scenes per crown (QC passed)")
    title(fig, "Coverage: clear crown observations by month and region", f"{d.cid.nunique()} crowns, {len(d):,} crown-scenes after QC", y=1.08)
    fig.savefig(f"{F}/fig1_coverage.png"); plt.close(fig)
    # fig2 population context
    fig, ax = plt.subplots(2, 1, figsize=(15, 7), sharex=True)
    for a_ in ax: shade(a_)
    x = pop.index.to_timestamp()
    ax[0].plot(x, pop.ring_ndvi, color=INK3, label="background ring (all crowns)")
    ax[0].plot(x, pop.crown_ndvi, color=H, label="crown (all crowns)")
    ax[0].set_ylabel("median NDVI"); ax[0].legend()
    ax[1].plot(x, pop.dep_ndvi, color=INK); ax[1].set_ylabel("median departure\n(crown − ring NDVI)")
    title(fig, "Population context: the background dries, the crowns less so",
          "Shaded = stress months (ring and crown NDVI both below their month-of-year norm; data-driven)", y=1.04)
    fig.savefig(f"{F}/fig2_population_context.png"); plt.close(fig)
    # fig3 departure by treatment, 4 indices, + paired difference
    idxs = ["ndvi", "ndre", "gndvi", "grvi"]
    fig, ax = plt.subplots(2, 4, figsize=(19, 7.5), sharex=True)
    for j, i in enumerate(idxs):
        a0, a1 = ax[0, j], ax[1, j]; shade(a0); shade(a1)
        for t, col, lab in ((1, A, "affected"), (0, H, "healthy")):
            g = m[m.aff == t].groupby("ym")[f"dep_{i}"]
            q = g.quantile([.25, .5, .75]).unstack(); q = q[g.size() >= 10]
            a0.plot(q.index.to_timestamp(), q[.5], color=col, label=lab)
            a0.fill_between(q.index.to_timestamp(), q[.25], q[.75], color=col, alpha=.15, lw=0)
        a0.set_title(f"departure, {i.upper()}"); a0.axhline(0, color=INK3, lw=.8)
        p = pairs[pairs["index"] == i].copy(); p["t"] = pd.PeriodIndex(p.ym, freq="M").to_timestamp()
        a1.plot(p.t, p.mean_diff, color=INK); a1.fill_between(p.t, p.lo, p.hi, color=INK3, alpha=.3, lw=0)
        a1.axhline(0, color=INK2, lw=.8); a1.set_title("paired: affected − its healthy partners")
    ax[0, 0].legend()
    title(fig, "Departure from background by treatment (median, IQR) and the paired difference (mean, 95% CI)",
          "Shaded = stress months. Affected trees' imagery mostly ends Feb 2024 (BELC, WODN) or Jul 2024 (MJRA)", y=1.04)
    fig.savefig(f"{F}/fig3_departure_by_treatment.png"); plt.close(fig)
    # fig4 positive control
    top = pc.head(12)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(range(len(top))[::-1], top.auc_dead_high - .5, left=.5, color=A)
    ax.set_yticks(range(len(top))[::-1]); ax.set_yticklabels(top.feature.str.replace("f_", ""), fontsize=9)
    ax.axvline(.5, color=INK2); ax.set_xlabel("AUC (dead/stag scores higher → > 0.5)")
    title(fig, "Positive control: dead/stag crowns vs healthy", f"n dead/stag = {int(feats.dead.sum())}; top 12 per-crown features", y=1.08)
    fig.savefig(f"{F}/fig4_positive_control.png"); plt.close(fig)
    # fig5 feature screen
    top = scr.head(20)
    fig, ax = plt.subplots(figsize=(10, 7))
    yy = np.arange(len(top))[::-1]
    ax.errorbar(top.auc_aff_high, yy, xerr=[top.auc_aff_high - top.auc_lo, top.auc_hi - top.auc_aff_high], fmt="o",
                color=INK, ecolor=INK3, capsize=0)
    ax.set_yticks(yy); ax.set_yticklabels(top.feature.str.replace("f_", ""), fontsize=9)
    ax.axvline(.5, color=INK2); ax.set_xlabel("AUC, affected vs healthy (> 0.5: affected higher); 1 km block-bootstrap 95% CI")
    title(fig, "Which per-crown metrics separate affected from healthy?", "Top 20 of the univariate screen, ranked by |AUC − 0.5|", y=1.06)
    fig.savefig(f"{F}/fig5_feature_screen.png"); plt.close(fig)
    # fig6 cluster centroids (NDVI departure; level k=4, change k=3, shape k=3)
    win = pd.PeriodIndex(CL["ndvi_level_k4"][3], freq="M").to_timestamp()
    aff = feats.set_index("cid").aff
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.2))
    cols = ["#0d8a7a", "#5b4bc4", "#8a8a85", "#bf6516", "#a33a1f", "#2b6cb0"]
    for a_, tag, lab in zip(ax, ["ndvi_level_k4", "ndvi_change_k3", "ndvi_shape_k3"],
                            ["level: departure itself", "change: vs own 2020-21 baseline", "shape: z-scored deviation from healthy median"]):
        ids, labs, X, _ = CL[tag]
        a_.axhline(0, color=INK3, lw=.8)
        shade(a_)
        for k in sorted(set(labs)):
            sel = labs == k
            share = aff.reindex(ids[sel]).mean()
            a_.plot(win, X[sel].mean(0), color=cols[k], lw=2.2 if share > aff.mean() * 1.4 else 1.4,
                    label=f"cluster {k}: n={sel.sum()}, {share:.0%} affected")
        a_.set_title(lab, fontsize=12); a_.legend(fontsize=9)
    ax[0].set_ylabel("NDVI departure (crown − ring)")
    title(fig, "Time-series clusters of NDVI departure: cluster means and share affected",
          f"k-means, Oct 2020 – Feb 2024, {len(CL['ndvi_level_k4'][0])} crowns; sample share affected {aff.mean():.0%}. Thick = enriched ≥ 1.4×", y=1.06)
    fig.savefig(f"{F}/fig6_clusters.png"); plt.close(fig)
    # fig7 heatmap, level k=4, crowns sorted by cluster then mean departure, treatment bar
    ids, labs, X, _ = CL["ndvi_level_k4"]
    o = np.lexsort((X.mean(1), labs))
    fig = plt.figure(figsize=(15, 8))
    axb = fig.add_axes([0.06, 0.08, 0.02, 0.82]); axh = fig.add_axes([0.09, 0.08, 0.8, 0.82]); axc = fig.add_axes([0.9, 0.3, 0.012, 0.4])
    av = aff.reindex(ids[o]).values
    axb.imshow(av[:, None], aspect="auto", cmap=plt.matplotlib.colors.ListedColormap(["#c8e6e0", "#bf6516"]), interpolation="nearest")
    axb.set_xticks([]); axb.set_yticks([]); axb.set_title("aff.", fontsize=9)
    v = np.nanpercentile(X, [2, 98])
    im = axh.imshow(X[o], aspect="auto", cmap="viridis", vmin=v[0], vmax=v[1], interpolation="nearest")
    b_ = np.where(np.diff(labs[o]) != 0)[0]
    for y_ in b_: axh.axhline(y_ + .5, color="white", lw=1.5)
    t_ = np.arange(0, len(win), 6); axh.set_xticks(t_); axh.set_xticklabels([win[i].strftime("%b %y") for i in t_])
    axh.set_yticks([]); axh.grid(False); fig.colorbar(im, cax=axc, label="NDVI departure")
    title(fig, "Every crown's NDVI departure series, grouped by cluster (level, k = 4)", "Left bar: orange = affected. Rows sorted by cluster, then mean departure", y=1.0)
    fig.savefig(f"{F}/fig7_cluster_heatmap.png"); plt.close(fig)
    # fig8 classifier
    fig, ax = plt.subplots(figsize=(9, 4.5))
    c = clf.iloc[::-1]
    ax.barh(c.feature_set, c.auc_mean - .5, left=.5, color=[H if "dep" in f else INK3 for f in c.feature_set])
    ax.errorbar(c.auc_mean, c.feature_set, xerr=[c.auc_mean - c.auc_min, c.auc_max - c.auc_mean], fmt="none", ecolor=INK)
    ax.axvline(.5, color=INK2); ax.set_xlabel("out-of-fold AUC, 5-fold grouped by 1 km block (5 repeats: mean, range)")
    title(fig, "Multivariate separation by feature set", None, y=1.04)
    fig.savefig(f"{F}/fig8_classifier.png"); plt.close(fig)


if __name__ == "__main__":
    main()
