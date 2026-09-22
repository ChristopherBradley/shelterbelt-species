"""Stage 8 inference: everything fitted after growth_tests.py, in one reproducible place.

Covers the peak-NDRE robustness analyses (A-D), the H1 small-cluster correction (E), and the
derived quantities quoted in the report (F), so that no number in prompt4_RESULTS.md comes
from an ad-hoc script.

Two analyses that are load-bearing in RESULTS_INTERPRETATION.md and therefore must be
reproducible rather than ad hoc:

(A) Restricted wild cluster bootstrap, clustering on species. Stage 7's cluster-robust SEs
    are computed over 15-17 species clusters, where the sandwich estimator is sharply
    downward-biased -- that is what made H1 look significant at p=0.0001 when it is not.
    Cameron, Gelbach & Miller (2008) is the standard remedy: impose the null, resample the
    residuals with Rademacher weights at the cluster level, and compare the observed t to the
    bootstrap distribution of t.

(B) A site-control ladder. The leading alternative explanation for the NDRE result is site --
    better-watered trees have both greener canopies and faster growth. The ACT register's
    watering attribute is populated for 1 of 11,096 oaks and cannot test this, so site is
    absorbed with progressively finer spatial fixed effects instead. If the effect is
    site-driven it should collapse as the blocks tighten; if it is a tree-level phenomenon
    the coefficient should hold. The evidence is the STABILITY OF THE COEFFICIENT, not the
    p-values, which remain anti-conservative at 16 clusters.

NDRE is standardised WITHIN species throughout, so every estimate is a within-species effect.

(D) TEMPORAL STABILITY of every predictor, which is what makes (C) interpretable. A pre-period
    placebo test only discriminates when the predictor VARIES over time. If a predictor is a
    stable trait of the individual, then a genuinely causal stable driver should predict the
    outcome in every window, including windows before it was measured -- so the placebo
    "failing" is exactly what a causal model predicts and cannot be read as confounding.
    Peak NDRE has ICC = 0.90, so this is the situation we are in.

(C) A PLACEBO TEST. Read it only alongside (D). NDRE is measured over the
    2021-2023 seasons. Growth over 2015->2020 happened BEFORE that, so NDRE cannot have caused
    it. If NDRE predicts the pre-period as strongly as the post-period, it is not measuring a
    seasonal response at all -- it is measuring a persistent trait of the tree or its site that
    correlates with growth in any window. It does, and more strongly, so the physiological
    reading of the NDRE result is withdrawn (see RESULTS_INTERPRETATION.md section 2).

Outputs: output/growth_phenology/h1_wild_cluster_bootstrap.csv
         output/growth_phenology/stage8_derived_quantities.csv
         output/growth_phenology/ndre_wild_cluster_bootstrap.csv
         output/growth_phenology/ndre_site_control_ladder.csv
         output/growth_phenology/ndre_placebo_preperiod.csv
         output/growth_phenology/predictor_temporal_stability.csv

Usage: python -m treespec.ndre_robustness
"""
import os
import numpy as np, pandas as pd

OUT = "output/growth_phenology"
B = 9999
SEED = 20260922
RESPONSES = ("growth_residual", "d_p95_2025")


def crve(X, y, gidx, ng):
    """Cluster-robust covariance with the usual finite-sample correction."""
    A = np.linalg.pinv(X.T @ X)
    b = A @ (X.T @ y)
    u = y - X @ b
    M = np.zeros((X.shape[1], X.shape[1]))
    for k in range(ng):
        m = gidx == k
        s = X[m].T @ u[m]
        M += np.outer(s, s)
    n, p = X.shape
    c = (ng / (ng - 1)) * ((n - 1) / (n - p))
    return b, np.sqrt(np.diag(c * (A @ M @ A)))


def panel():
    from treespec.growth_tests import assemble
    d = assemble(OUT)
    # Keep every crown with a predictor; each analysis drops on its own response, so the
    # placebo can reach the 2015-2020 columns that the 2020-2025 analyses do not require.
    P = d.dropna(subset=["ndre_peak_tree", "district"]).copy()
    P["ndre_z"] = P.groupby("species").ndre_peak_tree.transform(
        lambda s: (s - s.mean()) / s.std())
    for m in (1000, 250, 100):
        P[f"blk{m}"] = (np.floor(P.x / m).astype(int).astype(str) + "_"
                        + np.floor(P.y / m).astype(int).astype(str))
    return P.dropna(subset=["ndre_z"])


def bootstrap(P):
    from scipy import stats
    rng = np.random.default_rng(SEED)
    rows = []
    for resp in RESPONSES:
        Q = P.dropna(subset=[resp])
        y = Q[resp].values.astype(float)
        X = np.c_[np.ones(len(Q)), Q.ndre_z.values.astype(float)]
        codes, un = pd.factorize(Q.species.values)
        ng = len(un)
        b, se = crve(X, y, codes, ng)
        t = b[1] / se[1]
        X0 = X[:, :1]
        f0 = X0 @ (np.linalg.pinv(X0.T @ X0) @ (X0.T @ y))
        r0 = y - f0
        ts = np.empty(B)
        for i in range(B):
            w = rng.choice([-1.0, 1.0], size=ng)[codes]
            bb, ss = crve(X, f0 + r0 * w, codes, ng)
            ts[i] = bb[1] / ss[1]
        med = float(np.median(Q[resp]))
        rows.append(dict(response=resp, n=len(Q), n_species=ng, beta_per_within_sp_sd=b[1],
                         se_cluster=se[1], t=t,
                         p_naive_normal=float(2 * stats.norm.sf(abs(t))),
                         p_wild_cluster_bootstrap=(np.sum(np.abs(ts) >= abs(t)) + 1) / (B + 1),
                         median_response=med, beta_as_pct_of_median=100 * b[1] / med,
                         sample_defensible="no",
                         sample_caveat="WODN imagery gap; retention 54% < 80% gate (Amendment 3)"))
        print(f"  {resp:18s} beta={b[1]:+8.3f}  p_wcb={rows[-1]['p_wild_cluster_bootstrap']:.4f}")
    return pd.DataFrame(rows)


def ladder(P):
    import statsmodels.formula.api as smf
    rows = []
    specs = [("C(species)", "species only", None),
             ("C(species) + C(district)", "+ district", "district"),
             ("C(species) + C(blk1000)", "+ 1 km block", "blk1000"),
             ("C(species) + C(blk250)", "+ 250 m block", "blk250"),
             ("C(species) + C(blk100)", "+ 100 m block", "blk100")]
    for resp in RESPONSES:
        for fe, name, col in specs:
            sub = P.dropna(subset=[resp])
            if col and col.startswith("blk"):
                sub = sub[sub.groupby(col)[resp].transform("size") >= 4]
            m = smf.ols(f"{resp} ~ ndre_z + {fe}", data=sub).fit(
                cov_type="cluster", cov_kwds={"groups": sub.species})
            rows.append(dict(response=resp, site_control=name, n=len(sub),
                             n_blocks=(sub[col].nunique() if col else np.nan),
                             beta=float(m.params["ndre_z"]), se=float(m.bse["ndre_z"]),
                             p=float(m.pvalues["ndre_z"]), sample_defensible="no",
                             sample_caveat="p anti-conservative at 16 clusters; read the "
                                           "coefficient stability, not the p-value"))
            print(f"  {resp:18s} {name:14s} beta={m.params['ndre_z']:+8.3f} p={m.pvalues['ndre_z']:.5f}")
    return pd.DataFrame(rows)


def placebo(P):
    """NDRE (2021-23) against growth that PRECEDES it (2015->2020) versus growth that follows.

    The 2015 epoch is only usable where the tile was flown with the canopy in a comparable
    state, so the pre-registered leaf-state filter applies. Both windows are fitted on the
    SAME crowns so the comparison is paired.
    """
    import statsmodels.formula.api as smf
    Q = P[P.leafstate_2015.isin(["leaf-on", "autumn (early droppers bare)"])]
    Q = Q.dropna(subset=["d_agb_jucker_1520", "d_agb_jucker_2025",
                         "d_p95_1520", "d_p95_2025"])
    rows = []
    for resp, win in (("d_agb_jucker_1520", "2015-2020 (PLACEBO — precedes NDRE)"),
                      ("d_p95_1520", "2015-2020 (PLACEBO — precedes NDRE)"),
                      ("d_agb_jucker_2025", "2020-2025 (real)"),
                      ("d_p95_2025", "2020-2025 (real)")):
        m = smf.ols(f"{resp} ~ ndre_z + C(species)", data=Q).fit(
            cov_type="cluster", cov_kwds={"groups": Q.species})
        m0 = smf.ols(f"{resp} ~ C(species)", data=Q).fit()
        mf = smf.ols(f"{resp} ~ ndre_z + C(species)", data=Q).fit()
        pr = (mf.rsquared - m0.rsquared) / (1 - m0.rsquared)
        sdw = Q.groupby("species")[resp].transform(lambda s: s.std()).mean()
        rows.append(dict(response=resp, window=win, n=len(Q), n_species=Q.species.nunique(),
                         beta_within_sp_sd=m.params["ndre_z"] / sdw,
                         p=float(m.pvalues["ndre_z"]), partial_r2=pr,
                         sample_defensible="no",
                         sample_caveat="WODN gap; per-species retention 25-82%, palustris 42% "
                                       "(below the 50% floor)"))
        print(f"  {win:38s} {resp:20s} beta={rows[-1]['beta_within_sp_sd']:+7.3f} SD "
              f"p={rows[-1]['p']:9.6f} partialR2={pr:.4f}")
    # does anything period-specific survive conditioning on pre-period growth?
    for resp, pre in (("d_agb_jucker_2025", "d_agb_jucker_1520"),
                      ("d_p95_2025", "d_p95_1520")):
        m = smf.ols(f"{resp} ~ ndre_z + {pre} + C(species)", data=Q).fit(
            cov_type="cluster", cov_kwds={"groups": Q.species})
        sdw = Q.groupby("species")[resp].transform(lambda s: s.std()).mean()
        rows.append(dict(response=resp, window="2020-2025, conditioned on pre-period growth",
                         n=len(Q), n_species=Q.species.nunique(),
                         beta_within_sp_sd=m.params["ndre_z"] / sdw,
                         p=float(m.pvalues["ndre_z"]), partial_r2=np.nan,
                         sample_defensible="no", sample_caveat="see above"))
        print(f"  {'conditioned on pre-period growth':38s} {resp:20s} "
              f"beta={rows[-1]['beta_within_sp_sd']:+7.3f} SD p={rows[-1]['p']:9.6f}")
    return pd.DataFrame(rows)


def stability(out=OUT):
    """Within-tree repeatability of each predictor across the 2021-2023 seasons.

    Variance-components model with a tree random intercept and a season fixed effect, so the
    ~16-day between-season shift does not inflate the between-tree term. ICC is the share of
    variance that is between trees; `reliability_3` is the Spearman-Brown reliability of the
    per-tree mean over three seasons, which is what the hypothesis tests actually use.
    """
    import statsmodels.formula.api as smf
    ph = pd.read_csv(f"{out}/oak_phenology_features.csv", low_memory=False)
    a = ph[ph.season_year.isin((2021, 2022, 2023))
           & ph.fit_converged.fillna(False).astype(bool)].copy()
    rng = np.random.default_rng(0)
    rows = []
    for v in ("ndre_peak", "cire_peak", "peak_value", "los_thr", "eos_thr", "sos_thr",
              "greenness_integral_fit", "amplitude"):
        if v not in a:
            continue
        s = a[["lab", "season_year", v]].dropna().rename(columns={v: "y"})
        n = s.groupby("lab").size()
        s = s[s.lab.isin(n[n >= 2].index)]
        if len(s) < 200:
            continue
        trees = s.lab.unique()
        if len(trees) > 4000:                       # keep it tractable; 4000 trees is ample
            s = s[s.lab.isin(rng.choice(trees, 4000, replace=False))]
        try:
            m = smf.mixedlm("y ~ C(season_year)", data=s, groups=s.lab).fit(reml=True)
            vt, vr = float(m.cov_re.iloc[0, 0]), float(m.scale)
            icc = vt / (vt + vr)
        except Exception:
            continue
        w = s.pivot_table(index="lab", columns="season_year", values="y")
        rs = {}
        for x, y in ((2021, 2022), (2022, 2023), (2021, 2023)):
            if x in w and y in w:
                dd = w[[x, y]].dropna()
                rs[f"r_{x}_{y}"] = float(dd.iloc[:, 0].corr(dd.iloc[:, 1])) if len(dd) > 50 else np.nan
        rows.append(dict(variable=v, n_obs=len(s), n_trees=s.lab.nunique(),
                         var_between_tree=vt, var_within_tree=vr, ICC=icc,
                         reliability_1=icc, reliability_3=3 * icc / (1 + 2 * icc),
                         between_tree_sd=np.sqrt(vt), **rs))
        print(f"  {v:24s} ICC={icc:.3f}  rel(3 seasons)={rows[-1]['reliability_3']:.3f}  "
              f"between-tree SD={np.sqrt(vt):.3f}")
    return pd.DataFrame(rows)


def h1_bootstrap(d, B=B):
    """(E) The H1 small-cluster correction.

    growth_tests.py falls back to a cluster-robust OLS when the species random-intercept
    variance sits on the boundary, and with 15-17 clusters that sandwich estimator is sharply
    downward-biased -- it reported H1 at p = 0.0001. The restricted wild cluster bootstrap is
    the standard remedy. The species-mean regression is carried alongside because a
    species-level predictor carries only species-many independent units whatever the row count.
    """
    from scipy import stats
    rng = np.random.default_rng(SEED)
    panels = {"core": d[d.core_panel.astype(bool)], "full": d}
    rows = []
    for pname, P in panels.items():
        for resp in ("growth_residual", "d_p95_2025", "growth_p95_slope"):
            if resp not in P:
                continue
            for pred, lab in (("los_species_mean", "LOS"), ("integral_species_mean", "integral")):
                if pred not in P:
                    continue
                Q = P.dropna(subset=[resp, pred])
                if Q.species.nunique() < 5:
                    continue
                y = Q[resp].values.astype(float)
                X = np.c_[np.ones(len(Q)), Q[pred].values.astype(float)]
                codes, un = pd.factorize(Q.species.values)
                ng = len(un)
                b, se = crve(X, y, codes, ng)
                t = b[1] / se[1]
                X0 = X[:, :1]
                f0 = X0 @ (np.linalg.pinv(X0.T @ X0) @ (X0.T @ y))
                r0 = y - f0
                ts = np.empty(B)
                for i in range(B):
                    w = rng.choice([-1.0, 1.0], size=ng)[codes]
                    bb, ss = crve(X, f0 + r0 * w, codes, ng)
                    ts[i] = bb[1] / ss[1]
                p_wcb = (np.sum(np.abs(ts) >= abs(t)) + 1) / (B + 1)
                g = Q.groupby("species").agg(yy=(resp, "mean"), xx=(pred, "mean"))
                lr = stats.linregress(g.xx, g.yy)
                rows.append(dict(panel=pname, response=resp, pred=lab, n=len(Q), G=ng,
                                 beta=b[1], se=se[1], t=t,
                                 p_naive=float(2 * stats.norm.sf(abs(t))),
                                 p_tG1=float(2 * stats.t.sf(abs(t), ng - 1)),
                                 p_wild_cluster_bootstrap=p_wcb,
                                 sp_slope=lr.slope, sp_p=lr.pvalue, sp_r2=lr.rvalue ** 2,
                                 sample_defensible="no",
                                 sample_caveat="WODN gap; retention 54-64% vs the 80% gate"))
                print(f"  {pname:5s} {resp:18s} {lab:9s} beta={b[1]:+8.3f} "
                      f"p_naive={rows[-1]['p_naive']:.4f} p_wcb={p_wcb:.4f} sp_p={lr.pvalue:.3f}")
    return pd.DataFrame(rows)


def derived(P, stab, out=OUT):
    """(F) The standardised effect sizes and the duration bound quoted in the report.

    Two conventions matter and both were got wrong in earlier drafts:
      * an effect is standardised by the WITHIN-SPECIES SD of the response, not by a robust SD
        (which inflated it ~4x) and not by a median increment;
      * a slope on a noisily measured predictor is disattenuated by dividing by the reliability
        of the per-tree mean, and expressed per TRUE between-tree SD, not per observed SD.
    """
    import statsmodels.formula.api as smf
    S = stab.set_index("variable")
    rows = []
    for resp in RESPONSES:
        Q = P.dropna(subset=[resp, "ndre_z"])
        m = smf.ols(f"{resp} ~ ndre_z + C(species)", data=Q).fit()
        m0 = smf.ols(f"{resp} ~ C(species)", data=Q).fit()
        partial = (m.rsquared - m0.rsquared) / (1 - m0.rsquared)
        sdw = Q.groupby("species")[resp].transform(lambda s: s.std()).mean()
        rows.append(dict(quantity="ndre effect", response=resp, n=len(Q),
                         beta=m.params["ndre_z"], within_species_sd_of_response=sdw,
                         standardised=m.params["ndre_z"] / sdw, partial_r2=partial,
                         r=np.sqrt(max(partial, 0.0)),
                         reliability=S.loc["ndre_peak", "reliability_3"],
                         note="beta is per within-species SD of ndre_peak"))
    # duration bound, from the full-panel pooled H2 slope in hypothesis_tests.csv
    try:
        R = pd.read_csv(f"{out}/hypothesis_tests.csv")
        h = R[(R.hypothesis == "H2") & (R.label == "pooled random-slope LOS")
              & (R.response == "growth_residual") & (R.panel == "full")].iloc[0]
        b, se = float(h.estimate), float(h.se)
        sd = float(S.loc["los_thr", "between_tree_sd"])
        rel = float(S.loc["los_thr", "reliability_3"])
        rows.append(dict(quantity="duration bound (observed)", response="growth_residual",
                         n=float(h.n), beta=b * sd, standardised=np.nan,
                         ci_lo=(b - 1.96 * se) * sd, ci_hi=(b + 1.96 * se) * sd,
                         within_species_sd_of_response=sd, reliability=rel,
                         note="kg per true between-tree SD of leaf-on length"))
        rows.append(dict(quantity="duration bound (disattenuated)", response="growth_residual",
                         n=float(h.n), beta=(b / rel) * sd, standardised=np.nan,
                         ci_lo=((b - 1.96 * se) / rel) * sd, ci_hi=((b + 1.96 * se) / rel) * sd,
                         within_species_sd_of_response=sd, reliability=rel,
                         note="slope divided by the reliability of the 3-season mean"))
    except Exception as ex:
        rows.append(dict(quantity="duration bound", note=f"not computed: {type(ex).__name__}"))
    df = pd.DataFrame(rows)
    for _, r in df.iterrows():
        print(f"  {r['quantity']:32s} {str(r.get('response','')):18s} "
              f"beta={r.get('beta', np.nan):+9.3f} std={r.get('standardised', np.nan):+7.3f} "
              f"partialR2={r.get('partial_r2', np.nan)}")
    return df


def main():
    P = panel()
    print(f"panel n={len(P)}  species={P.species.nunique()}  "
          f"blocks 1km={P.blk1000.nunique()} 250m={P.blk250.nunique()} 100m={P.blk100.nunique()}")
    print("\n(A) wild cluster bootstrap")
    a = bootstrap(P)
    print("\n(B) site-control ladder")
    b = ladder(P)
    print("\n(C) PLACEBO — NDRE vs growth that precedes its own measurement")
    c = placebo(P)
    print("\n(D) TEMPORAL STABILITY — decides how (C) should be read")
    e = stability()
    print("\n(E) H1 small-cluster correction")
    from treespec.growth_tests import assemble as _assemble
    f = h1_bootstrap(_assemble(OUT))
    print("\n(F) derived quantities quoted in the report")
    g = derived(P, e)
    os.makedirs(OUT, exist_ok=True)
    a.to_csv(f"{OUT}/ndre_wild_cluster_bootstrap.csv", index=False)
    b.to_csv(f"{OUT}/ndre_site_control_ladder.csv", index=False)
    c.to_csv(f"{OUT}/ndre_placebo_preperiod.csv", index=False)
    e.to_csv(f"{OUT}/predictor_temporal_stability.csv", index=False)
    f.to_csv(f"{OUT}/h1_wild_cluster_bootstrap.csv", index=False)
    g.to_csv(f"{OUT}/stage8_derived_quantities.csv", index=False)
    print(f"\nwrote 6 CSVs to {OUT}/")


if __name__ == "__main__":
    main()
