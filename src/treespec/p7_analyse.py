"""prompt7 pilot — do crown time-series metrics predict CONTINUOUS LiDAR canopy change across all
80,989 re-segmented crowns? Linear models, one pre-specified predictor at a time, then jointly.

Responses (prompt5 database, 2020 -> 2025, same 1 km tile peers):
  loss_composite   peer-referenced foliage-loss composite (LOWER = more loss; affected trees ~ -2.3)
  rel_laie_ratio   effective-LAI ratio 2025/2020 relative to tile peers (LOWER = more loss)
  d_p95            apex-height change, m (LOWER = lost height)
Predictors: the prompt6 candidates (C1-C5 of prompt6_RESULTS) plus a crown-only and a ring-only
control, fixed BEFORE this data was seen. Each is standardised; responses are winsorised at
0.5/99.5% and standardised, so beta = SD change in response per SD of predictor.
Model: y ~ x + log(area) + p95_2020 + ring_canopy_frac_2020 + |d_scan| + merged + multi_tree
       + tile fixed effects; SEs clustered by tile. Partial R2 = R2 gain over the covariate model.
Joint: all predictors, 5-fold CV grouped by tile, linear (OLS on residualised data) and HGB.
Subsets: ALL (QA), EUC-likely (register Eucalyptus or mapped community dominant Eucalyptus),
STAND-ALONE (alone, large, not merged, not multi-tree).

Run from the repo root:  python -m treespec.p7_analyse
"""
import glob, json, os, sys, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
warnings.filterwarnings("ignore")

WORK = "/scratch/xe2/jb5097/tree-species-full-nora/p7/out"
OUT = "output/euc_continuous_ts"
RESP = {"loss_composite": "foliage-loss composite", "rel_laie_ratio": "relative LAIe ratio", "d_p95": "Δ apex height (m)"}
PRED = {
    "f_dep_ndvi_mean": "C1 NDVI departure, mean",
    "f_dep_gndvi_mean": "C1 GNDVI departure, mean",
    "f_dep_ndre_mean": "C1 NDRE departure, mean",
    "f_dep_gndvi_trend": "C2 GNDVI departure trend",
    "fsd_dep_gndvi_trend": "C2 GNDVI departure trend (SuperDove)",
    "f_coup_gndvi_anom_beta": "C3 coupling β, GNDVI anomalies",
    "f_coup_ndvi_beta": "C3 coupling β, NDVI",
    "f_cent_gndvi_resid_sd": "C4 centre-pixel GNDVI instability",
    "f_crown_gndvi_resid_sd": "C4 crown GNDVI instability",
    "f_crown_ndvi_amp": "crown NDVI seasonal amplitude",
    "f_dep_ndvi_stress": "NDVI departure, stress months",
    "f_dep_ndvi_stressgap": "NDVI departure stress gap",
    "f_ring_ndvi_stressgap": "C5 ring NDVI stress gap (site)",
    "f_crown_ndvi_mean": "control: crown NDVI mean (no background)",
    "f_ring_ndvi_mean": "control: ring NDVI mean (site)",
}
COV = ["log_area", "p95_2020", "ring_canopy_frac_2020", "abs_dscan", "merged_i", "multi_i"]
N = {}


def load():
    fs = sorted(glob.glob(f"{WORK}/*/features.parquet"))
    f = pd.concat([pd.read_parquet(x) for x in fs], ignore_index=True)
    N["tiles_done"] = len(fs); N["crowns_extracted"] = len(f)
    e = pd.read_parquet("output/euc_sample/euc_canopy.parquet",
                        columns=["crownID", "tile", "area_m2", "p95_2020", "ring_canopy_frac_2020", "d_scan", "merged",
                                 "multi_tree_suspect", "alone", "large", "present_2025", "hard_surface_2025", "edge_trunc",
                                 "genus_register", "treesp1", "loss_composite", "rel_laie_ratio", "d_p95", "cx", "cy"])
    d = e.merge(f, left_on="crownID", right_on="cid", how="inner")
    d["log_area"] = np.log(d.area_m2); d["abs_dscan"] = d.d_scan.abs().fillna(0)
    d["merged_i"] = d.merged.astype(float); d["multi_i"] = d.multi_tree_suspect.astype(float)
    d["ring_canopy_frac_2020"] = d.ring_canopy_frac_2020.fillna(d.ring_canopy_frac_2020.median())
    d["euc"] = d.genus_register.eq("Eucalyptus") | (d.genus_register.isna() & d.treesp1.fillna("").str.startswith("Eucalyptus"))
    d["standalone"] = d.alone & d.large & ~d.merged & ~d.multi_tree_suspect
    qa = d.present_2025 & ~d.hard_surface_2025 & ~d.edge_trunc & (d.n_scenes.fillna(0) >= 100)
    N["qa_drop"] = {"not_present_2025": int((~d.present_2025).sum()), "hard_surface": int(d.hard_surface_2025.sum()),
                    "edge_trunc": int(d.edge_trunc.sum()), "lt100_scenes": int((d.n_scenes.fillna(0) < 100).sum())}
    d = d[qa].copy()
    for r in RESP:
        lo, hi = d[r].quantile([.005, .995])
        d[r + "_w"] = d[r].clip(lo, hi)
    N["n_all"] = len(d); N["n_euc"] = int(d.euc.sum()); N["n_standalone"] = int(d.standalone.sum())
    N["n_euc_standalone"] = int((d.euc & d.standalone).sum())
    return d


def fit(d, y, x, fe=True):
    z = d[[y, x] + COV + ["tile"]].dropna()
    if len(z) < 200:
        return None
    Y = (z[y] - z[y].mean()) / z[y].std()
    Xp = (z[x] - z[x].mean()) / z[x].std()
    C = z[COV].astype(float)
    C = (C - C.mean()) / C.std().replace(0, 1)
    D = pd.get_dummies(z.tile, drop_first=True, dtype=float) if fe else pd.DataFrame(index=z.index)
    Xc = sm.add_constant(pd.concat([C, D], axis=1))
    X1 = pd.concat([Xp.rename("x"), Xc], axis=1)
    m1 = sm.OLS(Y, X1).fit(cov_type="cluster", cov_kwds={"groups": z.tile.astype("category").cat.codes})
    m0 = sm.OLS(Y, Xc).fit()
    ci = m1.conf_int().loc["x"]
    return dict(beta=m1.params["x"], lo=ci[0], hi=ci[1], p=m1.pvalues["x"], n=len(z),
                partial_r2=m1.rsquared - m0.rsquared, r2_cov=m0.rsquared,
                raw_r=np.corrcoef(z[x], z[y])[0, 1])


def joint_cv(d, y):
    from sklearn.model_selection import GroupKFold
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import HistGradientBoostingRegressor
    P = [p for p in PRED if p in d]
    z = d[[y] + P + COV + ["tile"]].dropna(subset=[y] + COV)
    # tile-demeaned (fixed effects) response and predictors, so CV R2 is WITHIN-tile skill
    zz = z.copy()
    for c in [y] + P + COV:
        zz[c] = z[c] - z.groupby("tile")[c].transform("mean")
    zz[P] = zz[P].fillna(0)
    Y = zz[y].values; g = z.tile.values
    out = {}
    for name, cols in (("covariates only", COV), ("covariates + time series", COV + P)):
        for mdl_name, mk in (("linear", lambda: LinearRegression()),
                             ("boosted", lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=4))):
            pred = np.zeros(len(Y))
            for tr, te in GroupKFold(5).split(zz, Y, g):
                m = mk().fit(zz[cols].values[tr], Y[tr]); pred[te] = m.predict(zz[cols].values[te])
            out[f"{name} | {mdl_name}"] = 1 - ((Y - pred) ** 2).sum() / ((Y - Y.mean()) ** 2).sum()
    return out


def main():
    os.makedirs(f"{OUT}/tables", exist_ok=True); os.makedirs(f"{OUT}/figures", exist_ok=True)
    d = load()
    d.to_parquet(f"{OUT}/crown_table.parquet", index=False)
    subsets = {"ALL": d, "EUC-likely": d[d.euc], "STAND-ALONE": d[d.standalone], "EUC stand-alone": d[d.euc & d.standalone]}
    rows = []
    for sname, sd in subsets.items():
        for r in RESP:
            for p in PRED:
                if p not in sd:
                    continue
                res = fit(sd, r + "_w", p)
                if res:
                    rows.append(dict(subset=sname, response=r, predictor=p, label=PRED[p], **res))
    T = pd.DataFrame(rows)
    T["q_bh"] = np.nan
    from statsmodels.stats.multitest import multipletests
    T["q_bh"] = multipletests(T.p.fillna(1), method="fdr_bh")[1]
    T.to_csv(f"{OUT}/tables/single_predictor_models.csv", index=False)
    # no-FE sensitivity for the ALL subset
    nofe = []
    for r in RESP:
        for p in PRED:
            res = fit(d, r + "_w", p, fe=False)
            if res:
                nofe.append(dict(response=r, predictor=p, beta_noFE=res["beta"], partial_r2_noFE=res["partial_r2"]))
    pd.DataFrame(nofe).to_csv(f"{OUT}/tables/single_predictor_noFE.csv", index=False)
    cv = []
    for sname in (("ALL", "EUC-likely", "STAND-ALONE") if d.tile.nunique() >= 10 else ()):
        for r in RESP:
            for k, v in joint_cv(subsets[sname], r + "_w").items():
                cv.append(dict(subset=sname, response=r, model=k, cv_r2=v))
    CV = pd.DataFrame(cv, columns=["subset", "response", "model", "cv_r2"]); CV.to_csv(f"{OUT}/tables/joint_cv_r2.csv", index=False)
    N["single"] = T[T.subset == "ALL"].sort_values("partial_r2", ascending=False).head(12)[
        ["response", "predictor", "beta", "lo", "hi", "partial_r2", "q_bh", "n"]].round(4).to_dict("records")
    N["cv"] = CV.round(4).to_dict("records")
    json.dump(N, open(f"{OUT}/numbers.json", "w"), indent=1, default=str)
    figures(d, T, CV)
    print(json.dumps({k: N[k] for k in N if k not in ("single", "cv")}, indent=1))
    print(T[T.subset == "ALL"].sort_values("partial_r2", ascending=False).head(20)[
        ["response", "predictor", "beta", "lo", "hi", "partial_r2", "raw_r"]].round(4).to_string())
    print(CV.round(4).to_string())


def figures(d, T, CV):
    sys.path.insert(0, "output/report_interim1/scripts")
    from ri1style import setup, title, INK, INK2, INK3, GRID
    import matplotlib.pyplot as plt
    setup()
    F = f"{OUT}/figures"
    SUBC = {"ALL": INK, "EUC-likely": "#0d8a7a", "STAND-ALONE": "#bf6516", "EUC stand-alone": "#5b4bc4"}
    # fig1: responses
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    for a, r in zip(ax, RESP):
        v = d[r + "_w"]
        a.hist(v, bins=80, color="#0d8a7a", alpha=.8)
        a.set_title(RESP[r]); a.set_yscale("log")
    title(fig, "Responses: LiDAR canopy change 2020 → 2025 (winsorised 0.5–99.5%)",
          f"{len(d):,} crowns after QA; lower = more loss for all three", y=1.08)
    fig.savefig(f"{F}/fig1_responses.png"); plt.close(fig)
    # fig2: coefficient forest per response, subsets as colours
    P = [p for p in PRED if p in T.predictor.unique()]
    fig, ax = plt.subplots(1, 3, figsize=(19, 8), sharey=True)
    for a, r in zip(ax, RESP):
        for k, (sname, col) in enumerate(SUBC.items()):
            s = T[(T.response == r) & (T.subset == sname)].set_index("predictor").reindex(P)
            y = np.arange(len(P))[::-1] + (k - 1.5) * 0.18
            a.errorbar(s.beta, y, xerr=[s.beta - s.lo, s.hi - s.beta], fmt="o", ms=4, color=col, ecolor=col, lw=1,
                       label=sname if r == "loss_composite" else None)
        a.axvline(0, color=INK2, lw=.8); a.set_title(RESP[r]); a.set_xlabel("β (SD response per SD predictor), tile FE, tile-clustered 95% CI")
    ax[0].set_yticks(np.arange(len(P))[::-1]); ax[0].set_yticklabels([PRED[p] for p in P], fontsize=10)
    ax[0].legend(loc="lower left", fontsize=9)
    title(fig, "Single-predictor linear models: each time-series metric vs continuous canopy change",
          "Adjusted for crown size, 2020 height, ring canopy, scan-angle change, merge / multi-tree flags and 1 km tile", y=1.03)
    fig.savefig(f"{F}/fig2_coefficients.png"); plt.close(fig)
    # fig3: partial R2 heat table (ALL)
    s = T[T.subset == "ALL"].pivot(index="predictor", columns="response", values="partial_r2").reindex(P)[list(RESP)]
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(s.values * 100, cmap="viridis", aspect="auto")
    ax.set_xticks(range(3)); ax.set_xticklabels([RESP[r] for r in RESP], rotation=15)
    ax.set_yticks(range(len(P))); ax.set_yticklabels([PRED[p] for p in P], fontsize=9); ax.grid(False)
    for i in range(len(P)):
        for j in range(3):
            ax.text(j, i, f"{s.values[i, j]*100:.1f}", ha="center", va="center", color="white" if s.values[i, j] < s.values.max() * .6 else "black", fontsize=9)
    fig.colorbar(im, label="partial R² (%) over covariates + tile FE")
    title(fig, "Variance explained by each metric alone (ALL crowns)", None, y=1.02)
    fig.savefig(f"{F}/fig3_partial_r2.png"); plt.close(fig)
    # fig4: binned response by predictor decile (top 4 by partial R2 for loss composite)
    top = T[(T.subset == "ALL") & (T.response == "loss_composite")].sort_values("partial_r2", ascending=False).predictor.head(4).tolist()
    fig, ax = plt.subplots(3, 4, figsize=(19, 11))
    for j, p in enumerate(top):
        q = pd.qcut(d[p], 20, labels=False, duplicates="drop")
        for i, r in enumerate(RESP):
            g = d.groupby(q)[r + "_w"]
            x = d.groupby(q)[p].median()
            ax[i, j].plot(x, g.median(), "o-", color="#0d8a7a", ms=4, label="median")
            ax[i, j].fill_between(x, g.quantile(.25), g.quantile(.75), color="#0d8a7a", alpha=.15, lw=0)
            if i == 0: ax[i, j].set_title(PRED[p], fontsize=11)
            if j == 0: ax[i, j].set_ylabel(RESP[r])
    title(fig, "Canopy change across ventiles of the strongest metrics (median and IQR, ALL crowns)",
          "Raw, unadjusted; shows shape and where along the predictor the change happens", y=1.02)
    fig.savefig(f"{F}/fig4_binned.png"); plt.close(fig)
    if CV.empty:
        return
    # fig5: CV R2
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5), sharey=True)
    for a, r in zip(ax, RESP):
        c = CV[CV.response == r]
        piv = c.pivot(index="model", columns="subset", values="cv_r2")
        piv.plot.barh(ax=a, color=[SUBC[s] for s in piv.columns], legend=(r == "loss_composite"))
        a.axvline(0, color=INK2); a.set_title(RESP[r]); a.set_xlabel("5-fold CV R², grouped by tile, within-tile")
    title(fig, "How much within-tile variation in canopy change do the time series predict jointly?", None, y=1.06)
    fig.savefig(f"{F}/fig5_cv_r2.png"); plt.close(fig)


if __name__ == "__main__":
    main()
