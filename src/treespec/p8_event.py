"""prompt8 preparation — align PlanetScope departure series on the RGB-dated decline onset.

Inputs: output/euc_dieback_ts/data/crown_month.parquet (prompt6 monthly crown/ring/departure
medians, fixed donut), output/euc_sample/sample.csv (treatment, pairs, blocks), and
output/euc_sample/long_ratings_agent.csv — PROVISIONAL per-tree cohort and onset/death year read
by the pipeline agent from the 2004-2026 ACTmapi contact sheets (contact_affected_long_p01-08).
Onset year Y means: not visibly thin in the Nov/Dec capture of Y-1, visibly thin by the Nov capture
of Y. So the onset lies in (Dec Y-1, Nov Y]. John's ratings supersede these.

Outputs (output/prompt8_prep/):
  fig1_cohort_departure.png   NDVI / GNDVI departure by cohort, by calendar month, with the healthy
                              population median; onset windows shaded per cohort
  fig2_onset_aligned.png      departure minus the healthy median, aligned on 1 Jan of the onset year
                              (months since), for onset-2022 / 2023 / 2024 cohorts and window deaths
  fig3_pre_onset.png          pre-onset departure (calendar 2021, i.e. >= 12 months before any onset in
                              (Dec 2021, Nov 2022] or later) vs healthy: is there an early signal?
  tables/cohort_counts.csv, tables/pre_onset_test.csv, tables/onset_step.csv
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats

OUT = os.environ.get("P8_OUT", "output/prompt8_prep")
os.makedirs(f"{OUT}/tables", exist_ok=True); os.makedirs(f"{OUT}/figures", exist_ok=True)
MONTHLY = os.environ.get("P8_MONTHLY", "output/euc_dieback_ts/data/crown_month.parquet")
SAMPLE = os.environ.get("P8_SAMPLE", "output/euc_sample/sample.csv")
RATINGS = os.environ.get("P8_RATINGS", "output/euc_sample/long_ratings_agent.csv")
m = pd.read_parquet(MONTHLY)
s = pd.read_csv(SAMPLE).rename(columns={"crownID": "cid"})
r = pd.read_csv(RATINGS).rename(columns={"crownID": "cid"})
if "aff" not in m.columns:
    m = m.merge(s[["cid", "treatment"]].assign(aff=lambda d: (d.treatment == "affected").astype(int))[["cid", "aff"]],
               on="cid", how="left")
m = m.merge(r, on="cid", how="left")
m["cohort"] = m.cohort.where(m.cohort.notna(), pd.Series(np.where(m.aff == 1, "unrated", "healthy"), index=m.index))
m["t"] = m.ym.dt.to_timestamp()
counts = r.cohort.value_counts()
counts.to_csv(f"{OUT}/tables/cohort_counts.csv")
print(counts.to_string())

IDX = ["ndvi", "gndvi"]
hmed = m[m.cohort == "healthy"].groupby("ym")[[f"dep_{i}" for i in IDX]].median()
for i in IDX:
    m[f"anom_{i}"] = m[f"dep_{i}"] - m.ym.map(hmed[f"dep_{i}"])

# ---------- onset-aligned: months since 1 Jan of onset year
w = m[m.cohort.isin(["window_thin", "window_dead"]) & m.onset_year.notna()].copy()
w["ms"] = (w.t.dt.year - w.onset_year) * 12 + w.t.dt.month - 1     # 0 = Jan of onset year
rows = []
for i in IDX:
    for coh, g in w.groupby("onset_year"):
        if g.cid.nunique() < 5:
            continue
        pre = g[(g.ms >= -18) & (g.ms < -6)]; post = g[(g.ms >= 6) & (g.ms < 18)]
        pc = pre.groupby("cid")[f"anom_{i}"].mean(); qc = post.groupby("cid")[f"anom_{i}"].mean()
        j = pd.concat([pc.rename("pre"), qc.rename("post")], axis=1).dropna()
        if len(j) >= 5:
            t = stats.wilcoxon(j.post - j.pre)
            rows.append(dict(index=i, onset_year=int(coh), n=len(j), pre_mean=j.pre.mean(), post_mean=j.post.mean(),
                             step=(j.post - j.pre).mean(), p=t.pvalue,
                             frac_neg=float((j.post < j.pre).mean())))
step = pd.DataFrame(rows); step.to_csv(f"{OUT}/tables/onset_step.csv", index=False)
print(step.round(4).to_string())

# ---------- pre-onset (early-warning) test: calendar 2021 anomaly, trees whose onset is 2023 or 2024
rows = []
for i in IDX:
    for coh, yrs in (("onset 2023-24 (>=12 mo before)", [2023, 2024]), ("onset 2022", [2022]), ("chronic", None),
                     ("pre2020_dead", None), ("limb", None)):
        if yrs is not None:
            g = m[m.cohort.isin(["window_thin", "window_dead"]) & m.onset_year.isin(yrs)]
        else:
            g = m[m.cohort == coh]
        g21 = g[g.t.dt.year == 2021].groupby("cid")[f"anom_{i}"].mean()
        h21 = m[(m.cohort == "healthy") & (m.t.dt.year == 2021)].groupby("cid")[f"anom_{i}"].mean()
        if len(g21) >= 5:
            u = stats.mannwhitneyu(g21, h21)
            rows.append(dict(index=i, group=coh, n=len(g21), mean_anom_2021=g21.mean(), healthy_sd=h21.std(),
                             d=g21.mean() / h21.std(), auc_group_higher=u.statistic / (len(g21) * len(h21)), p=u.pvalue))
pre = pd.DataFrame(rows); pre.to_csv(f"{OUT}/tables/pre_onset_test.csv", index=False)
print(pre.round(4).to_string())

# ---------- figures
sys.path.insert(0, "output/report_interim1/scripts")
from ri1style import setup, title, INK, INK2, INK3
import matplotlib.pyplot as plt
setup()
COL = {"healthy": "#0d8a7a", "pre2020_dead": "#5b4bc4", "chronic": "#8a8a85", "limb": "#c9a227",
       "window_thin": "#bf6516", "window_dead": "#a33a1f"}
fig, ax = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
for a, i in zip(ax, IDX):
    for coh, col in COL.items():
        g = m[m.cohort == coh].groupby("ym")[f"dep_{i}"]
        q = g.median(); n = g.size(); q = q[n >= 5]
        a.plot(q.index.to_timestamp(), q, color=col, lw=2 if coh == "healthy" else 1.4,
               label=f"{coh} (n={m[m.cohort == coh].cid.nunique()})")
    a.axhline(0, color=INK3, lw=.8); a.set_ylabel(f"{i.upper()} departure (crown − ring)")
ax[0].legend(ncol=3, fontsize=9)
for a in ax:
    for y0, y1, c in ((2019.9, 2020.3, "#d8d4f2"),):
        pass
title(fig, "Departure by decline cohort, dated from the 2004–2026 aerial record (agent-rated, provisional)",
      "Cohorts: dead before/at 2020; chronic thinning since ≤2019; storm limb loss; onset 2021–24 still alive (window_thin); "
      "onset 2021–24 and dead by 2025 (window_dead). Median per month, ≥ 5 crowns", y=1.04)
fig.savefig(f"{OUT}/figures/fig1_cohort_departure.png"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(15, 5))
for a, i in zip(ax, IDX):
    for oy, col in ((2022, "#c9a227"), (2023, "#bf6516"), (2024, "#a33a1f")):
        g = w[w.onset_year == oy]
        q = g.groupby("ms")[f"anom_{i}"]; med = q.median(); n = q.size(); med = med[n >= 5]
        a.plot(med.index, med, color=col, lw=1.8, label=f"onset {oy} (n={g.cid.nunique()})")
        lo, hi = q.quantile(.25)[n >= 5], q.quantile(.75)[n >= 5]
        a.fill_between(med.index, lo, hi, color=col, alpha=.12, lw=0)
    a.axvspan(-1, 11, color="#f3d9d0", lw=0, zorder=0)       # the onset year itself
    a.axhline(0, color=INK3, lw=.8); a.set_xlabel("months since 1 Jan of onset year (shaded = onset year)")
    a.set_ylabel(f"{i.upper()} departure − healthy median"); a.legend(fontsize=9)
title(fig, "Onset-aligned departure anomaly: does the crown signal move when the aerial record says the tree thinned?",
      "Onset lies between the Nov/Dec capture of the previous year and the Nov capture of the onset year", y=1.06)
fig.savefig(f"{OUT}/figures/fig2_onset_aligned.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 5))
g = m[m.t.dt.year == 2021].groupby("cid").agg(anom=("anom_ndvi", "mean"), cohort=("cohort", "first"), oy=("onset_year", "first"))
g["grp"] = np.where(g.cohort.isin(["window_thin", "window_dead"]) & g.oy.isin([2023, 2024]), "onset 2023-24",
           np.where(g.cohort.isin(["window_thin", "window_dead"]) & g.oy.eq(2022), "onset 2022", g.cohort))
order = ["healthy", "onset 2023-24", "onset 2022", "chronic", "limb", "pre2020_dead"]
data = [g[g.grp == k].anom.dropna() for k in order]
ax.boxplot(data, labels=[f"{k}\n(n={len(d)})" for k, d in zip(order, data)], showfliers=False)
for k, (key, d) in enumerate(zip(order, data)):
    ax.scatter(np.random.normal(k + 1, .05, len(d)), d, s=8, color=COL.get(key, "#bf6516"), alpha=.5)
ax.axhline(0, color=INK3, lw=.8); ax.set_ylabel("2021 NDVI departure − healthy median")
title(fig, "Early warning? Departure in calendar 2021, before any onset in the 2023–24 cohort", None, y=1.04)
fig.savefig(f"{OUT}/figures/fig3_pre_onset.png"); plt.close(fig)
json.dump({"counts": counts.to_dict(), "step": step.to_dict("records"), "pre": pre.to_dict("records")},
          open(f"{OUT}/numbers.json", "w"), indent=1, default=str)
