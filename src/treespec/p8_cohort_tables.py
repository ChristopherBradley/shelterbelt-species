"""prompt8 preparation — prompt6 feature AUCs by aerial-record cohort, deficit-by-year table, and the
power estimate for the onset-aligned step, over the EXPANDED sample. Companion to p8_event.py; see
prompts/prompt8_preparation.md S9. Per-crown features (trend, coupling, instability, stress gap
etc.) are recomputed from the merged monthly table (crown_month_v2.parquet, p8_monthly_merge.py)
using prompt6's own crown_features() function, so the new crowns get the identical feature
definitions as the original 588 (verified to reproduce prompt6's saved values on the overlap).

Run from the repo root: python -m treespec.p8_cohort_tables
Env overrides: P8_MONTHLY, P8_SAMPLE, P8_RATINGS, P8_OUT (as p8_event.py)
"""
import os
import pandas as pd, numpy as np
from scipy import stats
from statsmodels.stats.power import TTestPower
from treespec import p6_analyse as P6
from treespec.p7_extract import STRESS as STRESS_STR

OUT = os.environ.get("P8_OUT", "output/prompt8_prep")
O = f"{OUT}/tables"
MONTHLY = os.environ.get("P8_MONTHLY", "output/euc_dieback_ts/data/crown_month.parquet")
SAMPLE = os.environ.get("P8_SAMPLE", "output/euc_sample/sample.csv")
RATINGS = os.environ.get("P8_RATINGS", "output/euc_sample/long_ratings_agent.csv")

m = pd.read_parquet(MONTHLY)
s = pd.read_csv(SAMPLE).rename(columns={"crownID": "cid"})
r = pd.read_csv(RATINGS).rename(columns={"crownID": "cid"})
if "aff" not in m.columns:
    m = m.merge(s[["cid", "treatment"]].assign(aff=lambda d: (d.treatment == "affected").astype(int))[["cid", "aff"]],
               on="cid", how="left")
if "date" not in m.columns:
    m["date"] = m.ym.dt.to_timestamp()

stress = {pd.Period(x, "M") for x in STRESS_STR}
f = P6.crown_features(m, stress)                        # recomputed for every crown in `m`
f = f.merge(m[["cid", "aff"]].drop_duplicates(), on="cid", how="left").merge(r, on="cid", how="left")
f["cohort"] = f.cohort.where(f.cohort.notna(), np.where(f.aff == 1, "unrated", "healthy"))
print(f"features recomputed for {f.cid.nunique()} crowns ({int((f.aff == 1).sum())} affected, "
      f"{int((f.aff == 0).sum())} healthy)")


def auc(y, x):
    ok = ~np.isnan(x); y, x = y[ok], x[ok]
    if y.sum() < 3 or (1 - y).sum() < 3:
        return np.nan
    return stats.mannwhitneyu(x[y == 1], x[y == 0]).statistic / (y.sum() * (1 - y).sum())


feats = ["f_dep_ndvi_mean", "f_dep_gndvi_s2024", "f_dep_gndvi_trend", "f_coup_gndvi_anom_beta",
         "f_cent_gndvi_resid_sd", "f_dep_ndvi_stressgap", "f_crown_ndvi_mean"]
feats = [c for c in feats if c in f.columns]
groups = {"all affected": f.aff == 1, "pre2020_dead": f.cohort == "pre2020_dead", "chronic": f.cohort == "chronic",
          "window (onset 2021-24)": f.cohort.isin(["window_thin", "window_dead"]), "window_thin only": f.cohort == "window_thin",
          "window_dead only": f.cohort == "window_dead", "limb": f.cohort == "limb",
          "unrated (new, not yet dated)": f.cohort == "unrated"}
h = f.cohort == "healthy"; rows = []
for g, mask in groups.items():
    for c in feats:
        sub = f[mask | h]; y = (sub.cohort != "healthy").astype(int).values
        rows.append(dict(group=g, n=int(mask.sum()), feature=c, auc_aff_high=round(auc(y, sub[c].values.astype(float)), 3)))
pd.DataFrame(rows).pivot(index=["group", "n"], columns="feature", values="auc_aff_high")[feats].to_csv(f"{O}/prompt6_features_by_cohort.csv")

m = m.merge(r, on="cid", how="left"); m["cohort"] = m.cohort.where(m.cohort.notna(), np.where(m.aff == 1, "unrated", "healthy"))
hm = m[m.cohort == "healthy"].groupby("ym").dep_ndvi.median(); m["anom"] = m.dep_ndvi - m.ym.map(hm); m["yr"] = m.ym.dt.year
hy = m[m.cohort == "healthy"].groupby(["cid", "yr"]).anom.mean().groupby("yr").std(); rows = []
for coh in ["pre2020_dead", "chronic", "window_dead", "window_thin", "limb"]:
    for oy in ([None] if coh not in ("window_dead", "window_thin") else [2021, 2022, 2023, 2024]):
        g = m[(m.cohort == coh) & ((m.onset_year == oy) if oy else True)]
        if g.cid.nunique() < 4:
            continue
        a = g.groupby(["cid", "yr"]).anom.mean().groupby("yr").mean()
        rows.append(dict(cohort=coh, onset=oy, n=g.cid.nunique(), **{f"d_{y}": round(a.get(y, np.nan) / hy[y], 2) for y in range(2020, 2025)}))
pd.DataFrame(rows).to_csv(f"{O}/deficit_by_year_cohort.csv", index=False)
w = m[m.cohort.isin(["window_thin", "window_dead"]) & m.onset_year.isin([2022, 2023])].copy()
w["ms"] = (w.yr - w.onset_year) * 12 + w.ym.dt.month - 1
pre = w[(w.ms >= -18) & (w.ms < -6)].groupby("cid").anom.mean(); post = w[(w.ms >= 6) & (w.ms < 18)].groupby("cid").anom.mean()
d = (post - pre).dropna(); sd = d.std()
pd.DataFrame([dict(step=e, n_needed=TTestPower().solve_power(effect_size=e / sd, alpha=0.05, power=0.8), paired_sd=sd, n_now=len(d), mean_step=d.mean())
              for e in (0.004, 0.006, 0.010)]).to_csv(f"{O}/power_onset_step.csv", index=False)
print("done")
