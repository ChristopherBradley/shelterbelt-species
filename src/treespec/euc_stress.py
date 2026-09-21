"""Eucalypt stress response — within-spring per-crown analysis.

WHY WITHIN-SPRING. The PlanetScope archive is an acquisition staircase, not a time
series: the four order sites cover disjoint crown sets over disjoint periods, so a design
needing 2021-2024 retains 7,533 crowns (6.4%) and two districts. A contrast computed
INSIDE one spring never crosses the staircase, and the spring-2023 panel is ~60,000
eucalypts across all ten districts. The window is fixed from the background ring read as
the archive's own rain gauge — November 2023 is the driest month in the well-covered
record, and the ground has fully recovered by January 2024, so DJF 2023/24 is a RECOVERY
window and not a stress window.

WHY BOTH THETAS. The response is crown drawdown minus theta times ring drawdown. The
project's standing rule background-references the spectra, which implies theta = 1. The
measured slope of crown on ring is 0.81-0.89. The choice barely affects variance (1-3%)
but it FLIPS THE SIGN OF THE POPULATION MEAN: at theta = 1 almost every eucalypt species
appears to have outperformed its background through the 2023 dry-down, and at the
estimated theta almost every one appears to have underperformed. Same data, opposite
story, decided by a nuisance constant.

So both are computed and reported side by side, and THE MEAN OF THE RESIDUAL IS NOT
REPORTED AS A BIOLOGICAL RESULT under either. What survives the choice — the species
ranking (rank correlation 0.80 between the two) and the variance structure — is what the
study is about. This is an independent route to the same conclusion the population-level
check reached: the mean canopy response is not identified here, so this is a variance
study or it is nothing.
"""
import numpy as np
import pandas as pd

BASELINE_MONTHS = (8, 9)      # Aug + Sep
EPISODE_MONTHS = (10, 11)     # Oct + Nov
STRESS_YEAR = 2023
CONTROL_YEARS = (2021, 2022)


def _ndvi(geom, year, months):
    from treespec import store
    lab, X, cols, nobs = store.load(geom, year)
    cols = list(cols)
    idx = [cols.index(f"ndvi_m{m:02d}") for m in months]
    out = pd.DataFrame({"lab": lab})
    for m, i in zip(months, idx):
        out[f"m{m}"] = X[:, i]
    out["n_obs"] = nobs
    return out


def build_panel(year, genus="Eucalyptus"):
    """Per-crown drawdown for crown and ring footprints in one spring."""
    from treespec import features
    meta = features.load_meta()
    meta["genus"] = meta["sp_list"].astype(str).str.split("_").str[0]
    keep = ["lab", "sp_list", "district", "area_m2", "max_height", "block_1km"]
    keep = [c for c in keep if c in meta.columns]
    m = meta.loc[meta.genus == genus, keep]
    ms = list(BASELINE_MONTHS) + list(EPISODE_MONTHS)
    c = _ndvi("crown", year, ms)
    r = _ndvi("ring", year, ms)
    d = m.merge(c, on="lab").merge(r, on="lab", suffixes=("_c", "_r"))
    b_c = d[[f"m{m}_c" for m in BASELINE_MONTHS]].mean(axis=1)
    e_c = d[[f"m{m}_c" for m in EPISODE_MONTHS]].mean(axis=1)
    b_r = d[[f"m{m}_r" for m in BASELINE_MONTHS]].mean(axis=1)
    e_r = d[[f"m{m}_r" for m in EPISODE_MONTHS]].mean(axis=1)
    d["C_crown"] = e_c - b_c
    d["C_ring"] = e_r - b_r
    d["baseline_crown"] = b_c
    d["baseline_ring"] = b_r
    d["year"] = year
    return d.dropna(subset=["C_crown", "C_ring"]).reset_index(drop=True)


def estimate_theta(d):
    """Slope of crown drawdown on ring drawdown. This is what rule 5 assumes to be 1."""
    return float(np.polyfit(d.C_ring.values, d.C_crown.values, 1)[0])


def responses(d, theta=None):
    """Both residuals, always. `theta` overrides the estimate for the primary column."""
    th = estimate_theta(d) if theta is None else float(theta)
    out = d.copy()
    out["theta_hat"] = th
    out["R_hat"] = out.C_crown - th * out.C_ring        # estimated slope
    out["R_one"] = out.C_crown - 1.0 * out.C_ring       # rule-5 literal
    return out, th


def variance_partition(d, rescol, min_n=300, label=""):
    """How the response's variance splits between species, site and individual.

    This is the scientific object: the MEAN is not identified (it moves with theta) but
    the partition is what "variation among eucalypts in response to stress" asks for.
    Fitted to individual crowns with species and 1 km block as crossed grouping factors.
    """
    import statsmodels.formula.api as smf
    sub = d.dropna(subset=[rescol, "sp_list"]).copy()
    vc = sub.sp_list.value_counts()
    sub = sub[sub.sp_list.isin(vc[vc >= min_n].index)]
    if sub.sp_list.nunique() < 3 or len(sub) < 500:
        return dict(response=rescol, label=label, verdict="underpowered")
    tot = float(sub[rescol].var())
    # species component from a species random intercept, block component from a block
    # random intercept fitted separately; reported as shares of total variance
    out = dict(response=rescol, label=label, n_crowns=int(len(sub)),
               n_species=int(sub.sp_list.nunique()), total_var=tot,
               mean=float(sub[rescol].mean()), sd=float(sub[rescol].std()))
    for name, grp in (("species", "sp_list"), ("block_1km", "block_1km")):
        if grp not in sub.columns:
            continue
        try:
            m = smf.mixedlm(f"{rescol} ~ 1", sub, groups=sub[grp]).fit()
            v = float(m.cov_re.iloc[0, 0])
            se = float(m.scale)
            if not (np.isfinite(v) and v >= 0):
                raise ValueError("degenerate")
            out[f"var_{name}"] = v
            out[f"pct_{name}"] = 100.0 * v / (v + se)
        except Exception as e:
            out[f"var_{name}"] = None
            out[f"note_{name}"] = f"fit failed: {type(e).__name__}"
    return out


def species_table(d, min_n=300):
    """Per-species means under BOTH thetas, with the rank agreement between them."""
    vc = d.sp_list.value_counts()
    sub = d[d.sp_list.isin(vc[vc >= min_n].index)]
    g = sub.groupby("sp_list").agg(n=("R_hat", "size"),
                                   mean_hat=("R_hat", "mean"), sd_hat=("R_hat", "std"),
                                   mean_one=("R_one", "mean")).reset_index()
    g["sem_hat"] = g.sd_hat / np.sqrt(g.n)
    g = g.sort_values("mean_hat")
    rank_agree = float(g.mean_hat.rank().corr(g.mean_one.rank()))
    sign_flips = int(((g.mean_hat < 0) != (g.mean_one < 0)).sum())
    return g, dict(rank_correlation=rank_agree, species=len(g),
                   species_whose_sign_flips=sign_flips)
