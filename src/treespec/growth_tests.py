"""Prompt 4 Stage 7 — the pre-registered hypothesis tests, and nothing that is not pre-registered.

Every model fitted here is listed in prompts/PREREGISTRATION_LEAFON_GROWTH.md §8 (primary or
secondary) or is a pre-listed sensitivity arm. Anything else is written with `claim = "exploratory"`
and can never be promoted. Individual crowns are the rows in every model; species-level predictors
carry species-many degrees of freedom and the output says so.

Response (LiDAR only): growth_residual (PRIMARY) = dAGB_J(2020->2025) minus the null-model
expectation; also d_agb_jucker_2025, d_p95_2025, growth_efficiency. Predictors (PlanetScope only):
per-tree means over analysis seasons after a season fixed effect is removed (the ~16-day
between-season shift is not between-tree variation).

Outputs: output/growth_phenology/hypothesis_tests.csv (one row per fitted model), model_summaries/,
output/figures/fig10_*.png.

Usage: python -m treespec.growth_tests [--out output/growth_phenology]
"""
import argparse, json, os, time, warnings
import numpy as np, pandas as pd

T0 = time.time()
ANALYSIS = (2021, 2022, 2023)
PHEN = ["los_thr", "los_par_weighted", "sos_thr", "eos_thr", "los_cur", "los_thr_kndvi",
        "greenness_integral_fit", "greenness_integral_raw", "gpp_proxy_lue", "ndre_peak", "cire_peak",
        "amplitude", "peak_value"]
RESPONSES = ["growth_residual", "d_agb_jucker_2025", "d_p95_2025", "growth_efficiency"]
MIN_SP = 300
warnings.filterwarnings("ignore")


def log(m): print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


# ------------------------------------------------------------------ data assembly
def season_adjusted_means(ph):
    """Per-tree mean of each phenology variable after removing the season fixed effect."""
    a = ph[ph.season_year.isin(ANALYSIS) & ph.fit_converged.fillna(False).astype(bool)].copy()
    out = a.groupby("lab").agg(n_seasons=("season_year", "nunique")).reset_index()
    for v in PHEN:
        if v not in a:
            continue
        s = a[["lab", "season_year", v]].dropna()
        eff = s.groupby("season_year")[v].mean(); grand = s[v].mean()
        s = s.assign(adj=s[v] - s.season_year.map(eff) + grand)
        out = out.merge(s.groupby("lab").adj.mean().rename(f"{v}_tree").reset_index(), on="lab", how="left")
    # H4 wet->dry change: 2023 minus mean of available wet seasons (2021, 2022)
    for v, nm in (("los_thr", "dlos"), ("greenness_integral_fit", "dintegral")):
        w = a[a.season_year.isin((2021, 2022))].groupby("lab")[v].mean()
        d = a[a.season_year == 2023].set_index("lab")[v]
        out = out.merge((d - w.reindex(d.index)).rename(nm).reset_index(), on="lab", how="left")
    st = a.groupby("lab").agg(los_sd=("los_thr", "std"), eos_sd=("eos_thr", "std")).reset_index()
    return out.merge(st, on="lab", how="left")


def assemble(out):
    import geopandas as gpd
    trees = gpd.read_file(f"{out}/oaks.gpkg", layer="oaks").drop(columns="geometry")
    lid = pd.read_csv(f"{out}/oak_lidar_features.csv", low_memory=False)
    ph = pd.read_csv(f"{out}/oak_phenology_features.csv", low_memory=False)
    d = trees.merge(lid.drop(columns=[c for c in lid.columns if c in trees.columns and c != "lab"]), on="lab", how="inner")
    d = d.merge(season_adjusted_means(ph), on="lab", how="left")
    d["species"] = d.sp_list
    d["species_merged"] = d.sp_list.replace({"Quercus_lusitanica": "Quercus_canariensis"})
    d["control2"] = np.select([d.phenology_control.eq("photoperiod"), d.phenology_control.eq("photoperiod-leaning"),
                               d.phenology_control.str.startswith("temperature", na=False)],
                              ["photoperiod", "red_oak", "temperature"], default="other")
    d["block_1km"] = (np.floor(d.x / 1000)).astype(int).astype(str) + "_" + (np.floor(d.y / 1000)).astype(int).astype(str)
    sp_mean = d.groupby("species").los_thr_tree.mean(); d["los_species_mean"] = d.species.map(sp_mean)
    sp_int = d.groupby("species").greenness_integral_fit_tree.mean(); d["integral_species_mean"] = d.species.map(sp_int)
    if "los_par_weighted_tree" in d:
        sp_w = d.groupby("species").los_par_weighted_tree.mean(); d["losw_species_mean"] = d.species.map(sp_w)
    d["z_knn"] = (d.knn_d_med - d.knn_d_med.mean()) / d.knn_d_med.std()
    log(f"assembled {len(d)} oaks; with response {d.growth_residual.notna().sum()}; with LOS {d.los_thr_tree.notna().sum()}")
    return d


# ------------------------------------------------------------------ helpers
def morans_i(x, y, r, k=8, nperm=99, seed=0):
    from scipy.spatial import cKDTree
    m = np.isfinite(r) & np.isfinite(x) & np.isfinite(y)
    x, y, r = x[m], y[m], r[m]
    if r.size < 50:
        return np.nan, np.nan
    tree = cKDTree(np.c_[x, y]); _, idx = tree.query(np.c_[x, y], k=k + 1); idx = idx[:, 1:]
    z = r - r.mean(); lag = z[idx].mean(1)
    I = (z * lag).sum() / (z ** 2).sum()
    rng = np.random.default_rng(seed); perm = []
    for _ in range(nperm):
        zp = rng.permutation(z); perm.append((zp * zp[idx].mean(1)).sum() / (zp ** 2).sum())
    p = (np.sum(np.abs(perm) >= abs(I)) + 1) / (nperm + 1)
    return float(I), float(p)


def cv_r2(df, formula, scheme, k=5):
    import statsmodels.formula.api as smf
    if scheme == "block1km":
        g = df.block_1km.values; ug = np.unique(g); rng = np.random.default_rng(0)
        fold_of = dict(zip(ug, rng.integers(0, k, ug.size))); folds = np.array([fold_of[v] for v in g]); ids = range(k)
    else:
        g = df.district.values; big = pd.Series(g).value_counts(); big = big[big >= 0.05 * len(g)].index
        folds = g; ids = big
    pred = np.full(len(df), np.nan)
    for f in ids:
        te = folds == f
        if te.sum() < 20 or (~te).sum() < 50:
            continue
        m = smf.ols(formula, data=df[~te]).fit()
        try:
            pred[te] = m.predict(df[te])
        except Exception:
            pass
    ok = np.isfinite(pred); y = df.growth_residual.values
    return float(1 - ((y[ok] - pred[ok]) ** 2).sum() / ((y[ok] - y[ok].mean()) ** 2).sum()) if ok.sum() > 50 else np.nan


# ------------------------------------------------------------------ Amendment 3: defensibility
def defensibility(n_used, n_eligible, group_retention=None, differential=False):
    """Mechanical verdict on whether the sample can defend a model. Never editorial.

    Rule fixed in pre-registration Amendment 3:
      no         retention < 0.50, or any compared group < 0.40, or the loss is differential
      qualified  retention < 0.80
      yes        otherwise
    `group_retention` is {group: retention} for the groups a model contrasts; `differential`
    marks a model whose comparison is itself between groups that lost data unequally.
    """
    ret = (n_used / n_eligible) if n_eligible else float("nan")
    worst = min(group_retention.values()) if group_retention else 1.0
    why = []
    if differential:
        why.append("loss is differential across the compared groups")
    if np.isfinite(ret) and ret < 0.50:
        why.append(f"retention {ret:.0%} < 50%")
    if worst < 0.40:
        g = min(group_retention, key=group_retention.get)
        why.append(f"group '{g}' retained only {worst:.0%}")
    if why:
        return ret, "no", "; ".join(why)
    if np.isfinite(ret) and ret < 0.80:
        return ret, "qualified", f"retention {ret:.0%} < 80%"
    return ret, "yes", ""


def record(rows, **kw):
    rows.append(kw); log(f"  {kw.get('hypothesis')} {kw.get('panel')} {kw.get('label')}: est {kw.get('estimate')} p {kw.get('p')}")


def safe_resid(m):
    """Residuals from a mixed model whose random-effects covariance may be singular.

    A species-level predictor can absorb all the between-species variance, driving the random
    intercept to the boundary; statsmodels then cannot invert cov_re and `.resid` raises. That is
    a fact about the fit, not a reason to lose the model, so fall back to fixed-effects residuals
    and say which was used.
    """
    try:
        return np.asarray(m.resid), "conditional"
    except Exception:
        try:
            return np.asarray(m.model.endog) - np.asarray(m.model.exog @ m.fe_params), "marginal (singular RE)"
        except Exception:
            return None, "unavailable"


def mixed(df, formula, groups, re_formula=None, term=None):
    import statsmodels.formula.api as smf
    m = smf.mixedlm(formula, df, groups=df[groups], re_formula=re_formula).fit(reml=True, method=["lbfgs", "powell"])
    est, se, p = (float(m.params[term]), float(m.bse[term]), float(m.pvalues[term])) if term in m.params else (np.nan, np.nan, np.nan)
    singular = False
    try:
        singular = bool(np.linalg.matrix_rank(np.atleast_2d(m.cov_re)) < np.atleast_2d(m.cov_re).shape[0])
    except Exception:
        pass
    return m, est, se, p, singular


def guarded(rows, hypothesis, panel, response, label, claim, fn):
    """Run one model; record its failure as a row rather than aborting the whole stage."""
    try:
        fn()
    except Exception as ex:
        record(rows, hypothesis=hypothesis, panel=panel, response=response, label=label, claim=claim,
               error=f"{type(ex).__name__}: {str(ex)[:160]}")


# ------------------------------------------------------------------ tests
def run_tests(d, out):
    rows = []; os.makedirs(f"{out}/model_summaries", exist_ok=True)
    panels = {"core": d[d.core_panel.astype(bool)], "full": d}
    # eligibility = crowns with a growth response, regardless of whether phenology survived;
    # retention = the share of those that also carry a usable predictor
    elig = {k: int(P.growth_residual.notna().sum()) for k, P in panels.items()}
    sp_ret = {}
    for k, P in panels.items():
        g = P.groupby("species").agg(e=("growth_residual", lambda v: v.notna().sum()),
                                     u=("los_thr_tree", lambda v: v.notna().sum()))
        sp_ret[k] = {sp: (r.u / r.e if r.e else np.nan) for sp, r in g.iterrows()}
    ctl_ret = {}
    for k, P in panels.items():
        g = P.groupby("control2").agg(e=("growth_residual", lambda v: v.notna().sum()),
                                      u=("los_thr_tree", lambda v: v.notna().sum()))
        ctl_ret[k] = {c: (r.u / r.e if r.e else np.nan) for c, r in g.iterrows()}
    for pname, P in panels.items():
        for resp in RESPONSES:
            prim = resp == "growth_residual"
            base = P.dropna(subset=[resp, "los_thr_tree", "knn_d_med", "district"]).copy()
            base["growth_residual"] = base[resp]                    # the helpers read growth_residual
            claim = "primary" if prim else "secondary-response"
            # ---------------- H1 between species
            for pred, lab in (("los_species_mean", "LOS"), ("losw_species_mean", "LOS_PAR_weighted"),
                              ("integral_species_mean", "integral")):
                if pred not in base: continue
                b = base.dropna(subset=[pred])
                if b.species.nunique() < 5: continue
                try:
                    m, est, se, p, sing = mixed(b, f"growth_residual ~ {pred}", "species", term=pred)
                    rr, rkind = safe_resid(m)
                    I, pI = morans_i(b.x.values, b.y.values, rr) if rr is not None else (np.nan, np.nan)
                    ret, verdict, why = defensibility(len(b), elig[pname], sp_ret[pname])
                    record(rows, hypothesis="H1", panel=pname, response=resp, label=f"between-species {lab}",
                           claim=claim if lab == "LOS" else "secondary", n=len(b), n_species=int(b.species.nunique()),
                           df_note="df = n species", estimate=est, se=se, ci_lo=est - 1.96 * se, ci_hi=est + 1.96 * se, p=p,
                           moran_I=I, moran_p=pI, resid_kind=rkind, re_singular=sing,
                           n_eligible=elig[pname], sample_retention=round(ret, 4),
                           sample_defensible=verdict, sample_caveat=why)
                    open(f"{out}/model_summaries/H1_{pname}_{resp}_{lab}.txt", "w").write(str(m.summary()))
                    if sing or not np.isfinite(se):
                        # The pre-registered primary is degenerate here: with ~15 species the
                        # species random-intercept variance sits on the boundary, so no standard
                        # error exists. Report a cluster-robust OLS alongside it so there is a
                        # valid interval, LABELLED EXPLORATORY because it is not pre-registered.
                        import statsmodels.formula.api as _smf
                        mo = _smf.ols(f"growth_residual ~ {pred}", data=b).fit(
                            cov_type="cluster", cov_kwds={"groups": b.species})
                        ci = mo.conf_int().loc[pred]
                        record(rows, hypothesis="H1", panel=pname, response=resp,
                               label=f"between-species {lab} (cluster-robust OLS)", claim="exploratory",
                               n=len(b), n_species=int(b.species.nunique()),
                               df_note="species-clustered SE; NOT pre-registered — the pre-registered mixed model is singular",
                               estimate=float(mo.params[pred]), se=float(mo.bse[pred]),
                               ci_lo=float(ci[0]), ci_hi=float(ci[1]), p=float(mo.pvalues[pred]),
                               n_eligible=elig[pname], sample_retention=round(ret, 4),
                               sample_defensible=verdict, sample_caveat=why)
                except Exception as ex:
                    record(rows, hypothesis="H1", panel=pname, response=resp, label=f"between-species {lab}",
                           claim=claim if lab == "LOS" else "secondary", n=len(b),
                           n_species=int(b.species.nunique()), error=f"{type(ex).__name__}: {str(ex)[:160]}")
                sm = b.groupby("species").agg(y=("growth_residual", "mean"), x=(pred, "first"), n=("lab", "size"))
                from scipy import stats
                if len(sm) >= 4:
                    r = stats.linregress(sm.x, sm.y)
                    record(rows, hypothesis="H1", panel=pname, response=resp, label=f"species-means cross-check {lab}",
                           claim="cross-check only", n=len(sm), n_species=len(sm), estimate=r.slope, se=r.stderr,
                           ci_lo=r.slope - 1.96 * r.stderr, ci_hi=r.slope + 1.96 * r.stderr, p=r.pvalue)
            # ---------------- H2 within species (pooled random slopes + per species)
            f2 = "growth_residual ~ los_thr_tree + z_knn + C(district)"
            b = base
            try:
                m, est, se, p, sing = mixed(b, f2, "species", re_formula="~los_thr_tree", term="los_thr_tree")
                rr, rkind = safe_resid(m)
                I, pI = morans_i(b.x.values, b.y.values, rr) if rr is not None else (np.nan, np.nan)
                ret, verdict, why = defensibility(len(b), elig[pname], sp_ret[pname])
                record(rows, hypothesis="H2", panel=pname, response=resp, label="pooled random-slope LOS", claim=claim,
                       n=len(b), n_species=int(b.species.nunique()), estimate=est, se=se, ci_lo=est - 1.96 * se,
                       ci_hi=est + 1.96 * se, p=p, moran_I=I, moran_p=pI, resid_kind=rkind, re_singular=sing,
                       n_eligible=elig[pname], sample_retention=round(ret, 4),
                       sample_defensible=verdict, sample_caveat=why,
                       slope_sd_between_species=float(np.sqrt(max(m.cov_re.iloc[1, 1], 0))) if m.cov_re.shape[0] > 1 else np.nan)
                open(f"{out}/model_summaries/H2_pooled_{pname}_{resp}.txt", "w").write(str(m.summary()))
            except Exception as ex:
                record(rows, hypothesis="H2", panel=pname, response=resp, label="pooled random-slope LOS", claim=claim, error=str(ex)[:120])
            import statsmodels.formula.api as smf
            fsp = "growth_residual ~ los_thr_tree + greenness_integral_fit_tree + ndre_peak_tree + z_knn + C(district)"
            for sp, g in base.groupby("species"):
                if len(g) < MIN_SP: continue
                g = g.dropna(subset=["greenness_integral_fit_tree", "ndre_peak_tree"])
                if len(g) < MIN_SP: continue
                g = g.assign(**{c: (g[c] - g[c].mean()) / g[c].std() for c in ("los_thr_tree", "greenness_integral_fit_tree", "ndre_peak_tree")})
                try:
                    m = smf.ols(fsp, data=g).fit(cov_type="HC1")
                except Exception as ex:
                    record(rows, hypothesis="H2", panel=pname, response=resp, label=f"per-species {sp}",
                           claim="secondary", n=len(g), n_species=1, error=f"{type(ex).__name__}: {str(ex)[:160]}")
                    continue
                I, pI = morans_i(g.x.values, g.y.values, m.resid.values)
                # Retention must be measured against the species' ELIGIBLE crowns -- every crown
                # with a growth response -- not against `base`, which has already been filtered to
                # rows carrying a phenology fit. Using `base` made the denominator post-selection
                # and reported e.g. Q. cerris at 99.6% when its true retention is 82.1%, which
                # turned the flag circular: it could only ever see the crowns that survived.
                e_sp = int(P[P.species == sp].growth_residual.notna().sum())
                ret, verdict, why = defensibility(len(g), e_sp)
                record(rows, hypothesis="H2", panel=pname, response=resp, label=f"per-species {sp}", claim="secondary",
                       n=len(g), n_species=1, n_eligible=e_sp, sample_retention=round(ret, 4),
                       sample_defensible=verdict, sample_caveat=why, estimate=float(m.params["los_thr_tree"]), se=float(m.bse["los_thr_tree"]),
                       ci_lo=float(m.conf_int().loc["los_thr_tree", 0]), ci_hi=float(m.conf_int().loc["los_thr_tree", 1]),
                       p=float(m.pvalues["los_thr_tree"]), r2=float(m.rsquared),
                       est_integral=float(m.params["greenness_integral_fit_tree"]), p_integral=float(m.pvalues["greenness_integral_fit_tree"]),
                       est_ndre=float(m.params["ndre_peak_tree"]), p_ndre=float(m.pvalues["ndre_peak_tree"]),
                       cv_r2_block1km=cv_r2(g, fsp, "block1km"), cv_r2_lodo=cv_r2(g, fsp, "lodo"), moran_I=I, moran_p=pI,
                       note="standardised slopes")
            # ---------------- H3 mechanism
            b3 = base[base.control2.isin(["photoperiod", "temperature", "red_oak"])].copy()
            if b3.control2.nunique() >= 2 and b3.species.nunique() >= 4:
                b3["control2"] = pd.Categorical(b3.control2, ["temperature", "photoperiod", "red_oak"])
                try:
                    m, est, se, p, sing = mixed(b3, "growth_residual ~ los_thr_tree * C(control2)", "species",
                                                term="los_thr_tree:C(control2)[T.photoperiod]")
                    cr = {k: v for k, v in ctl_ret[pname].items() if k in ("photoperiod", "temperature", "red_oak")}
                    spread = (max(cr.values()) - min(cr.values())) if cr else 0.0
                    ret, verdict, why = defensibility(len(b3), elig[pname], cr, differential=spread > 0.20)
                    record(rows, hypothesis="H3", panel=pname, response=resp, label="LOS x photoperiod-vs-temperature", claim=claim,
                           n=len(b3), n_species=int(b3.species.nunique()), estimate=est, se=se, ci_lo=est - 1.96 * se,
                           ci_hi=est + 1.96 * se, p=p, df_note="interaction; species df",
                           n_eligible=elig[pname], sample_retention=round(ret, 4), sample_defensible=verdict,
                           sample_caveat=why or "control groups lost data unequally", control_retention={k: round(v, 3) for k, v in cr.items()},
                           slope_temperature=float(m.params.get("los_thr_tree", np.nan)),
                           slope_photoperiod=float(m.params.get("los_thr_tree", np.nan) + est) if np.isfinite(est) else np.nan,
                           slope_red_oak=float(m.params.get("los_thr_tree", np.nan) + m.params.get("los_thr_tree:C(control2)[T.red_oak]", np.nan)))
                    open(f"{out}/model_summaries/H3_{pname}_{resp}.txt", "w").write(str(m.summary()))
                except Exception as ex:
                    record(rows, hypothesis="H3", panel=pname, response=resp, label="LOS x control", claim=claim, error=str(ex)[:120])
                if prim:
                    bb = b3.dropna(subset=["los_sd"])
                    if len(bb) > 100:
                        m, est, se, p, _sing = mixed(bb, "los_sd ~ C(control2)", "species", term="C(control2)[T.photoperiod]")
                        record(rows, hypothesis="H3", panel=pname, response="los_sd", label="premise: photoperiod species less plastic",
                               claim="secondary (premise check)", n=len(bb), n_species=int(bb.species.nunique()), estimate=est, se=se,
                               ci_lo=est - 1.96 * se, ci_hi=est + 1.96 * se, p=p,
                               mean_los_sd_by_control=bb.groupby("control2").los_sd.mean().round(2).to_dict())
            # ---------------- H4 between years
            b4 = base.dropna(subset=["dlos", "dintegral"])
            if len(b4) > 200:
                try:
                    m, est, se, p, sing = mixed(b4, "growth_residual ~ dlos + dintegral + z_knn + C(district) + n_seasons", "species", term="dlos")
                    rr, rkind = safe_resid(m)
                    I, pI = morans_i(b4.x.values, b4.y.values, rr) if rr is not None else (np.nan, np.nan)
                    ret, verdict, why = defensibility(len(b4), elig[pname], sp_ret[pname])
                    record(rows, hypothesis="H4", panel=pname, response=resp, label="wet->dry change in LOS", claim=claim, n=len(b4),
                           n_species=int(b4.species.nunique()), estimate=est, se=se, ci_lo=est - 1.96 * se, ci_hi=est + 1.96 * se, p=p,
                           n_eligible=elig[pname], sample_retention=round(ret, 4), sample_defensible=verdict, sample_caveat=why,
                           est_dintegral=float(m.params["dintegral"]), p_dintegral=float(m.pvalues["dintegral"]), moran_I=I, moran_p=pI)
                    open(f"{out}/model_summaries/H4_{pname}_{resp}.txt", "w").write(str(m.summary()))
                except Exception as ex:
                    record(rows, hypothesis="H4", panel=pname, response=resp, label="wet->dry change in LOS", claim=claim, error=str(ex)[:120])
            if prim and "d_agb_jucker_1520" in base:
                ok15 = base.leafstate_2015.isin(["leaf-on", "autumn (early droppers bare)"])
                b5 = base[ok15].dropna(subset=["d_agb_jucker_1520", "d_agb_jucker_2025"])
                if len(b5) > 100:
                    per = b5.groupby("species").agg(n=("lab", "size"), d1520_per_yr=("d_agb_jucker_1520", lambda v: v.median() / 4.6),
                                                    d2025_per_yr=("d_agb_jucker_2025", lambda v: v.median() / 4.8))
                    per = per[per.n >= 50]
                    record(rows, hypothesis="H4", panel=pname, response="d_agb_jucker", label="interval contrast 2015-20 vs 2020-25 (leaf-on/autumn tiles)",
                           claim="secondary", n=len(b5), n_species=len(per), estimate=float((per.d2025_per_yr - per.d1520_per_yr).median()),
                           note="median over species of (2020-25 minus 2015-20) yearly dAGB; per-species table in model_summaries",
                           leafstate_filter="leaf-on or autumn only")
                    per.to_csv(f"{out}/model_summaries/H4_interval_contrast_{pname}.csv")
        # ---------------- sensitivity arms (primary response only)
        base = P.dropna(subset=["growth_residual", "knn_d_med", "district"]).copy()
        arms = {"radiation-weighted LOS (A2)": (base, "los_par_weighted_tree"),
                "lusitanica merged": (base.assign(species=base.species_merged), "los_thr_tree"),
                "kNDVI LOS": (base, "los_thr_kndvi_tree"), "curvature LOS": (base, "los_cur_tree"),
                "raw integral (H1)": (base, "greenness_integral_raw_tree")}
        for arm, (b, pred) in arms.items():
            b = b.dropna(subset=[pred])
            if len(b) < 200: continue
            try:
                m, est, se, p, _sing = mixed(b, f"growth_residual ~ {pred} + z_knn + C(district)", "species", re_formula=f"~{pred}", term=pred)
                record(rows, hypothesis="H2", panel=pname, response="growth_residual", label=f"sensitivity: {arm}", claim="sensitivity arm",
                       n=len(b), n_species=int(b.species.nunique()), estimate=est, se=se, ci_lo=est - 1.96 * se, ci_hi=est + 1.96 * se, p=p)
            except Exception as ex:
                record(rows, hypothesis="H2", panel=pname, response="growth_residual", label=f"sensitivity: {arm}", claim="sensitivity arm", error=str(ex)[:120])
        record(rows, hypothesis="H2", panel=pname, response="growth_residual", label="sensitivity: McPherson allometry", claim="sensitivity arm",
               error="coefficients not yet entered (mcpherson_coeffs.csv) — arm not run")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
def _flag(R, hyp, panel="core", resp="growth_residual", label=None):
    """The Amendment 3 banner for a figure: retention and verdict of the model being shown."""
    q = R[(R.hypothesis == hyp) & (R.panel == panel) & (R.response == resp)]
    if label:
        q = q[q.label == label]
    if not len(q):
        return "SAMPLE: unknown."
    r = q.iloc[0]
    v = str(r.get("sample_defensible", "?")).upper()
    ret = r.get("sample_retention", float("nan"))
    why = r.get("sample_caveat", "") or ""
    return (f"PROVISIONAL — sample retention {ret:.0%}, defensible: {v}."
            + (f" {why}." if why else "")
            + " WODN imagery gap; re-run required before publication.")


def figures(d, R, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from treespec.pilotlib import plt_, titled, C1, C2, C3, INK2, INK3
    plt = plt_(); fig_dir = "output/figures"; os.makedirs(fig_dir, exist_ok=True)
    core = d[d.core_panel.astype(bool)].dropna(subset=["growth_residual", "los_thr_tree"])
    # fig10_1: H2 forest plot of per-species standardised LOS slopes
    per = R[(R.hypothesis == "H2") & R.label.str.startswith("per-species") & (R.response == "growth_residual") & (R.panel == "core")]
    if len(per):
        fig, ax = plt.subplots(figsize=(7, 0.45 * len(per) + 1.5))
        per = per.sort_values("estimate")
        ax.errorbar(per.estimate, range(len(per)), xerr=[per.estimate - per.ci_lo, per.ci_hi - per.estimate], fmt="o", color=C1, ecolor=C1, capsize=2)
        ax.axvline(0, color=INK3, lw=1); ax.set_yticks(range(len(per))); ax.set_yticklabels([l.replace("per-species Quercus_", "Q. ") for l in per.label])
        ax.set_xlabel("standardised slope of growth residual on leaf-on length (core panel, 95% CI)")
        titled(fig, "H2 — within-species: does a longer leaf-on season predict growth?",
               "One OLS per species (n ≥ 300) with integral, NDRE, isolation and district as covariates; slopes standardised; HC1 errors. "
               + _flag(R, "H2", label="pooled random-slope LOS"))
        fig.tight_layout(); fig.savefig(f"{fig_dir}/fig10_h2_species_forest.png", dpi=170); plt.close(fig)
    # fig10_2: H3 interaction — partial residual by control group
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for grp, col in (("photoperiod", C1), ("red_oak", C3), ("temperature", C2)):
        g = core[core.control2 == grp]
        if len(g) < 50: continue
        ax.scatter(g.los_thr_tree, g.growth_residual, s=4, alpha=0.15, color=col, edgecolor="none")
        b = np.polyfit(g.los_thr_tree, g.growth_residual, 1); xs = np.linspace(g.los_thr_tree.quantile(.02), g.los_thr_tree.quantile(.98), 50)
        ax.plot(xs, np.polyval(b, xs), color=col, lw=2.2, label=f"{grp} (n={len(g):,}, slope {b[0]:+.2f} kg/day)")
    ax.axhline(0, color=INK3, lw=1); ax.set_xlabel("leaf-on length, season-adjusted tree mean (days)"); ax.set_ylabel("growth residual, 2020→2025 (kg ΔAGB vs null model)")
    ax.set_ylim(core.growth_residual.quantile(.01), core.growth_residual.quantile(.99)); ax.legend(frameon=False, fontsize=8)
    titled(fig, "H3 — does the leaf-on → growth slope differ by phenology control?",
           "Core panel. Photoperiod = continental N American white oaks; temperature = Mediterranean/Atlantic oaks; red oaks separate. "
           "Lines are OLS per group for display; the test is the mixed-model interaction. " + _flag(R, "H3"))
    fig.tight_layout(); fig.savefig(f"{fig_dir}/fig10_h3_interaction.png", dpi=170); plt.close(fig)
    # fig10_3: H4 wet->dry change vs growth
    h4 = core.dropna(subset=["dlos"])
    if len(h4) > 100:
        fig, ax = plt.subplots(figsize=(7, 4.3))
        ax.hexbin(h4.dlos, h4.growth_residual, gridsize=40, cmap="Blues", mincnt=1, lw=0,
                  extent=(h4.dlos.quantile(.01), h4.dlos.quantile(.99), h4.growth_residual.quantile(.01), h4.growth_residual.quantile(.99)))
        b = np.polyfit(h4.dlos, h4.growth_residual, 1); xs = np.array([h4.dlos.quantile(.01), h4.dlos.quantile(.99)]); ax.plot(xs, np.polyval(b, xs), color=C2, lw=2.2)
        ax.axhline(0, color=INK3, lw=1); ax.axvline(0, color=INK3, lw=1)
        ax.set_xlabel("change in leaf-on length, dry 2023 minus wet 2021–22 (days)"); ax.set_ylabel("growth residual, 2020→2025 (kg)")
        titled(fig, "H4 — did trees that held their season through the drought grow more?",
               "Core panel; darker = more crowns. Negative x = the season shortened in the dry year. " + _flag(R, "H4"))
        fig.tight_layout(); fig.savefig(f"{fig_dir}/fig10_h4_wet_dry.png", dpi=170); plt.close(fig)
    # fig10_4: H1 species means with the mixed-model line
    sm = core.groupby("species").agg(y=("growth_residual", "mean"), yse=("growth_residual", lambda v: v.std() / np.sqrt(len(v))), x=("los_species_mean", "first"), n=("lab", "size"))
    sm = sm[sm.n >= 50]
    if len(sm) >= 4:
        fig, ax = plt.subplots(figsize=(7, 4.3))
        ax.errorbar(sm.x, sm.y, yerr=sm.yse, fmt="o", color=C2, ecolor=C2, mfc="white", mew=1.4)
        for s, r in sm.iterrows(): ax.annotate(s.replace("Quercus_", "Q. "), (r.x, r.y), fontsize=7, color=INK2, xytext=(4, 3), textcoords="offset points")
        h1 = R[(R.hypothesis == "H1") & (R.label == "between-species LOS") & (R.panel == "core") & (R.response == "growth_residual")]
        if len(h1) and np.isfinite(h1.estimate.iloc[0]):
            xs = np.array([sm.x.min(), sm.x.max()]); ax.plot(xs, sm.y.mean() + h1.estimate.iloc[0] * (xs - sm.x.mean()), color=C1, lw=2, label=f"mixed-model slope {h1.estimate.iloc[0]:+.2f} kg/day, p={h1.p.iloc[0]:.3f}, df={int(h1.n_species.iloc[0])} species")
            ax.legend(frameon=False, fontsize=8)
        ax.axhline(0, color=INK3, lw=1); ax.set_xlabel("species-mean leaf-on length (days)"); ax.set_ylabel("mean growth residual ± s.e. (kg)")
        titled(fig, "H1 — between species: season length vs growth",
               "Core panel. Points are species means for display; the test is a mixed model on individual crowns with species random "
               "intercepts, and its degrees of freedom are the number of species. " + _flag(R, "H1", label="between-species LOS"))
        fig.tight_layout(); fig.savefig(f"{fig_dir}/fig10_h1_species.png", dpi=170); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="output/growth_phenology"); a = ap.parse_args()
    d = assemble(a.out)
    R = run_tests(d, a.out)
    R.to_csv(f"{a.out}/hypothesis_tests.csv", index=False)
    figures(d, R, a.out)
    prim = R[R.claim == "primary"]
    cols = ["hypothesis", "panel", "label", "n", "n_species", "estimate", "p", "sample_retention", "sample_defensible"]
    cols = [c for c in cols if c in prim.columns]
    log(f"{len(R)} models; primary rows:\n" + prim[cols].to_string(index=False))
    if "sample_defensible" in R:
        log("defensibility across all models: " + str(R.sample_defensible.value_counts().to_dict()))


if __name__ == "__main__":
    main()
