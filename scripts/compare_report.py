"""Compare lidar suburb canopy cover with the ACT 2025 canopy report for the four resolution pairings.

Inputs: suburb_stats.csv (suburb_stats.py) and report2025_suburbs.csv (extract_report_values.py).
Writes comparison.csv (one row per suburb x pairing) and summary.csv (one row per pairing), and prints summary.

Usage: python compare_report.py suburb_stats.csv report2025_suburbs.csv outdir [--var veg_3m_km2]
"""
import argparse
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("stats"); ap.add_argument("report"); ap.add_argument("outdir")
ap.add_argument("--var", default="veg_3m_km2")
a = ap.parse_args()

s = pd.read_csv(a.stats)
s["pct"] = 100 * s[a.var] / s.poly_km2
rep = pd.read_csv(a.report)
rep["key"] = rep.suburb.str.upper().str.replace("’", "'")
rep = rep.rename(columns={"canopy2025_table4": "rep2025", "canopy2020_fig4": "rep2020"})
rep["rep_change"] = rep.rep2025 - rep.rep2020

PAIRS = {"1 m / 1 m": (1.0, 1.0), "0.5 m / 0.5 m": (0.5, 0.5), "1 m / 0.5 m (report)": (1.0, 0.5),
         "0.5 m / 1 m": (0.5, 1.0)}
rows, summ = [], []
for name, (r20, r25) in PAIRS.items():
    a20 = s[(s.year == 2020) & (s.res == r20)].set_index("suburb")
    a25 = s[(s.year == 2025) & (s.res == r25)].set_index("suburb")
    d = rep.set_index("key")[["district", "suburb", "rep2020", "rep2025", "rep_change"]].copy()
    d["lid2020"] = a20.pct.reindex(d.index); d["lid2025"] = a25.pct.reindex(d.index)
    d["lid_change"] = d.lid2025 - d.lid2020
    d["poly_km2"] = a25.poly_km2.reindex(d.index)
    d["can20_km2"] = a20[a.var].reindex(d.index); d["can25_km2"] = a25[a.var].reindex(d.index)
    d["pairing"] = name
    rows.append(d.reset_index(drop=True))
    A = d.poly_km2.sum()
    rep_overall = {2020: (d.rep2020 * d.poly_km2).sum() / A, 2025: (d.rep2025 * d.poly_km2).sum() / A}
    e20, e25, ec = d.lid2020 - d.rep2020, d.lid2025 - d.rep2025, d.lid_change - d.rep_change
    summ.append(dict(
        pairing=name, res2020=r20, res2025=r25,
        overall2020=100 * d.can20_km2.sum() / A, overall2025=100 * d.can25_km2.sum() / A,
        rep_overall2020_areaweighted=rep_overall[2020], rep_overall2025_areaweighted=rep_overall[2025],
        bias2020=e20.mean(), bias2025=e25.mean(), rmse2020=np.sqrt((e20 ** 2).mean()),
        rmse2025=np.sqrt((e25 ** 2).mean()), r2020=d.lid2020.corr(d.rep2020), r2025=d.lid2025.corr(d.rep2025),
        change_bias=ec.mean(), change_rmse=np.sqrt((ec ** 2).mean()), change_r=d.lid_change.corr(d.rep_change),
        n_declined=int((d.lid_change < 0).sum()), rep_n_declined=int((d.rep_change < 0).sum()),
        median_loss_decliners=-d.lid_change[d.lid_change < 0].median(),
        rep_median_loss_decliners=-d.rep_change[d.rep_change < 0].median(),
        n_decline_gt1=int((d.lid_change < -1).sum()), rep_n_decline_gt1=int((d.rep_change < -1).sum()),
        n_gain_gt1=int((d.lid_change > 1).sum()), rep_n_gain_gt1=int((d.rep_change > 1).sum()),
        n_over30_2025=int((d.lid2025 > 30).sum()), rep_n_over30_2025=int((d.rep2025 > 30).sum())))
pd.concat(rows).to_csv(f"{a.outdir}/comparison.csv", index=False)
S = pd.DataFrame(summ)
S.to_csv(f"{a.outdir}/summary.csv", index=False)
pd.set_option("display.width", 250)
print(S.round(2).T.to_string())
