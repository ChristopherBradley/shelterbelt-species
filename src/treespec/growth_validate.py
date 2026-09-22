"""Prompt 4 Stage 6 — validation pass and gate before Stage 7 (NOT the hypothesis tests).

Proves the four datasets join, are complete, and carry non-degenerate signal, and applies the
gate: Stage 7 runs only if every acceptance criterion below is met and the 2020<->2025 error
budget passed. Writes output/growth_phenology/VALIDATION.md and output/figures/fig09_*.png.

Checks, in order:
  V1 join integrity — identical `lab` sets across oaks.gpkg, oak_lidar_features.csv,
     oak_phenology_features.csv (per-tree), oak_timeseries.nc; no orphans, no duplicates
  V2 growth distributions per response form, Full vs Core, with the noise floor drawn
  V3 error budget per pair and the gate verdict
  V4 2015 leaf state: distribution of deciduous 2015->2020 dp95 by tile class (does the
     leaf-off flag do what it should?)
  V5 phenology fit diagnostics: convergence by season and panel, threshold-vs-curvature
     agreement, six example fits drawn from the crowns, not chosen
  V6 the one sanity relationship the study depends on: greenness integral vs leaf-on length
     per crown — the predictors must not be degenerate (r close to 1 would mean the
     "intensity vs duration" contrast in the predictions cannot be made)
  V7 explicit statement that no H1-H4 test was run here

Usage: python -m treespec.growth_validate [--out output/growth_phenology]
"""
import argparse, json, os, time
import numpy as np, pandas as pd

T0 = time.time()
ANALYSIS = (2021, 2022, 2023)


def log(m): print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="output/growth_phenology"); a = ap.parse_args()
    import geopandas as gpd, netCDF4
    from treespec.pilotlib import plt_, titled, C1, C2, C3, INK2, INK3
    plt = plt_(); fig_dir = "output/figures"; os.makedirs(fig_dir, exist_ok=True)
    R = {}; md = ["# Stage 6 — validation pass\n", f"*{time.strftime('%Y-%m-%d %H:%M')}. No hypothesis test appears in this document.*\n"]

    trees = gpd.read_file(f"{a.out}/oaks.gpkg", layer="oaks")
    lid = pd.read_csv(f"{a.out}/oak_lidar_features.csv", low_memory=False)
    ph = pd.read_csv(f"{a.out}/oak_phenology_features.csv", low_memory=False)
    with netCDF4.Dataset(f"{a.out}/oak_timeseries.nc") as nc:
        ts_labs = set(int(v) for v in nc["lab"][:])
    # ---------------- V1
    sets = {"oaks.gpkg": set(trees.lab), "lidar": set(lid.lab), "phenology": set(ph.lab), "timeseries": ts_labs}
    base = sets["oaks.gpkg"]
    R["V1"] = {k: dict(n=len(v), missing_vs_trees=len(base - v), extra_vs_trees=len(v - base)) for k, v in sets.items()}
    R["V1"]["dup_lab"] = dict(trees=int(trees.lab.duplicated().sum()), lidar=int(lid.lab.duplicated().sum()))
    R["V1"]["pass"] = all(v["missing_vs_trees"] == 0 and v["extra_vs_trees"] == 0 for k, v in R["V1"].items() if k not in ("dup_lab", "pass")) and R["V1"]["dup_lab"]["lidar"] == 0
    md += ["## V1 Join integrity\n", pd.DataFrame({k: v for k, v in R["V1"].items() if k not in ("dup_lab", "pass")}).T.to_markdown(), f"\n\n**{'PASS' if R['V1']['pass'] else 'FAIL'}** — duplicates: {R['V1']['dup_lab']}\n"]
    log(f"V1 {R['V1']['pass']}")

    # ---------------- V2 growth distributions
    d = lid.merge(trees[["lab", "core_panel_stage1"]], on="lab")
    core = d.core_panel.astype(bool) if "core_panel" in d else d.core_panel_stage1.astype(bool)
    resp = [c for c in ("growth_residual", "d_agb_jucker_2025", "d_p95_2025", "growth_efficiency", "growth_p95_slope") if c in d]
    eb = json.load(open(f"{a.out}/error_budget_verdicts.json")) if os.path.exists(f"{a.out}/error_budget_verdicts.json") else {}
    sig = eb.get("2020_2025:roof_like_normh", eb.get("2020_2025:open_ground_dtm", {})).get("sigma", np.nan)
    fig, axes = plt.subplots(1, len(resp), figsize=(3.6 * len(resp), 3.6))
    rows = []
    for ax, r in zip(np.atleast_1d(axes), resp):
        for nm, m, col in (("full", np.ones(len(d), bool), INK3), ("core", core.values, C1)):
            v = d.loc[m, r].dropna(); lo, hi = v.quantile(.005), v.quantile(.995)
            ax.hist(v.clip(lo, hi), bins=80, histtype="step", lw=1.5, color=col, label=f"{nm} n={len(v):,}", log=True)
            rows.append(dict(response=r, panel=nm, n=len(v), median=v.median(), mean=v.mean(), sd=v.std(), p05=v.quantile(.05), p95=v.quantile(.95)))
        if r == "d_p95_2025" and np.isfinite(sig): ax.axvspan(-3 * sig, 3 * sig, color="#e4e4e0", zorder=0)
        ax.axvline(0, color=INK2, lw=0.8); ax.set_title(r, fontsize=9); ax.legend(frameon=False, fontsize=7)
    titled(fig, "V2 — growth responses, full vs core panel", f"Grey band on d_p95 = ±3σ of the 2020↔2025 stable-surface budget (σ = {sig:.3f} m).")
    fig.tight_layout(); fig.savefig(f"{fig_dir}/fig09_growth_distributions.png", dpi=170); plt.close(fig)
    R["V2"] = pd.DataFrame(rows).round(3).to_dict("records")
    md += ["\n## V2 Growth distributions\n", pd.DataFrame(rows).round(3).to_markdown(index=False), "\n"]

    # ---------------- V3 error budget
    md += ["\n## V3 Error budget and gate\n", pd.DataFrame(eb).T.to_markdown() if eb else "*no error budget file*", "\n"]
    gate = eb.get("2020_2025:roof_like_normh", eb.get("2020_2025:open_ground_dtm", {})).get("verdict", "FAIL")
    R["V3"] = dict(gate_2020_2025=gate, verdicts=eb)
    if os.path.exists(f"{a.out}/error_budget_by_pair.csv"):
        e = pd.read_csv(f"{a.out}/error_budget_by_pair.csv")
        fig, ax = plt.subplots(figsize=(7, 3.8))
        for i, (pair, g) in enumerate(e.groupby("pair")):
            for surf, col in (("open_ground_dtm", C1), ("roof_like_normh", C2)):
                s = g[g.surface == surf]
                if len(s): ax.scatter(np.full(len(s), i) + (0.15 if surf.startswith("roof") else -0.15) + np.random.uniform(-0.05, 0.05, len(s)), s.bias, s=10, color=col, alpha=0.6, label=surf if i == 0 else None)
        ax.axhline(0, color=INK3, lw=1); ax.set_xticks(range(e.pair.nunique())); ax.set_xticklabels(sorted(e.pair.unique())); ax.set_ylabel("per-cell bias (m)")
        ax.legend(frameon=False, fontsize=8); titled(fig, "V3 — stable-surface bias per 2 km cell, by epoch pair", "Open-ground DTM difference (registration/datum) and roof-like planar cells (normalised-height stability).")
        fig.tight_layout(); fig.savefig(f"{fig_dir}/fig09_error_budget.png", dpi=170); plt.close(fig)

    # ---------------- V4 leaf state
    if "d_p95_1520" in d and "leafstate_2015" in d:
        dec = d.merge(trees[["lab", "sp_list"]], on="lab", suffixes=("", "_t"))
        g = dec.groupby("leafstate_2015").d_p95_1520.agg(["size", "median", "mean"]).round(3)
        R["V4"] = g.to_dict(); md += ["\n## V4 2015 leaf state vs deciduous 2015→2020 apex change\n", g.to_markdown(), "\n\nIncrements on *leaf-off* / *unresolved* tiles are flagged out of validation statistics and Stage 7 (pre-registration §6).\n"]
        fig, ax = plt.subplots(figsize=(7, 3.8))
        for cls_, col in zip(sorted(dec.leafstate_2015.dropna().unique()), (C1, C2, C3, INK3)):
            v = dec.loc[dec.leafstate_2015 == cls_, "d_p95_1520"].dropna()
            if len(v) > 30: ax.hist(v.clip(-6, 8), bins=70, histtype="step", lw=1.5, color=col, label=f"{cls_[:28]} (n={len(v):,}, median {v.median():+.2f})", density=True)
        ax.axvline(0, color=INK2, lw=0.8); ax.set_xlabel("Δp95 2015→2020 (m), all oaks"); ax.legend(frameon=False, fontsize=7)
        titled(fig, "V4 — does the 2015 tile leaf state shift the apparent 2015→2020 increment?", "A leaf-off 2015 tile should show a larger apparent gain for deciduous crowns (bare in 2015, autumn-partial in 2020).")
        fig.tight_layout(); fig.savefig(f"{fig_dir}/fig09_leafstate_2015.png", dpi=170); plt.close(fig)

    # ---------------- V5 phenology diagnostics
    an = ph[ph.season_year.isin(ANALYSIS)].merge(trees[["lab", "core_panel_stage1"]], on="lab")
    conv = an.groupby(["season_year", "core_panel_stage1"]).fit_converged.mean().unstack().round(3)
    agree = an[an.fit_converged.fillna(False).astype(bool)]
    agree_share = float((~agree.methods_disagree.fillna(True).astype(bool)).mean())
    core_conv = float(an[an.core_panel_stage1.astype(bool)].fit_converged.mean())
    R["V5"] = dict(convergence=conv.to_dict(), core_convergence_2021_2023=round(core_conv, 4), methods_agree_share=round(agree_share, 4),
                   pass_convergence=core_conv >= 0.80, pass_agreement=agree_share >= 0.70)
    md += ["\n## V5 Phenology fit diagnostics\n", conv.to_markdown(), f"\n\nCore-panel convergence 2021–2023: **{core_conv:.3f}** (rule ≥ 0.80 → {'PASS' if core_conv >= 0.80 else 'FAIL'}). Threshold-vs-curvature EOS/SOS agreement within 20 d: **{agree_share:.3f}** (rule ≥ 0.70 → {'PASS' if agree_share >= 0.70 else 'FAIL'}).\n"]
    # six example fits, drawn not chosen
    try:
        with netCDF4.Dataset(f"{a.out}/oak_timeseries.nc") as nc:
            labs = nc["lab"][:]; sy = nc["season_year"][:]; dos = nc["dos"][:]
            rng = np.random.default_rng(1); pick = rng.choice(agree[agree.season_year == 2023].lab.unique(), 6, replace=False)
            fig, axes = plt.subplots(2, 3, figsize=(10.5, 6))
            from treespec.growth_phenology import dlog
            for ax, lab in zip(axes.ravel(), pick):
                i = int(np.flatnonzero(labs == lab)[0]); m = sy == 2023
                y = np.ma.filled(nc["ndvi_cmr"][i, :], np.nan)[m]; x = dos[m]; ok = np.isfinite(y)
                ax.scatter(x[ok], y[ok], s=6, color=C1, alpha=0.6)
                row = agree[(agree.lab == lab) & (agree.season_year == 2023)].iloc[0]
                for k, col in (("sos_thr", C2), ("eos_thr", C2), ("sos_cur", C3), ("eos_cur", C3)):
                    if np.isfinite(row.get(k, np.nan)): ax.axvline(row[k], color=col, lw=1, ls="--" if "cur" in k else "-")
                ax.set_title(f"lab {lab}  LOS {row.los_thr:.0f} d  n={int(row.n_obs)}", fontsize=8); ax.set_xlabel("day of season (from 1 Jul)")
            titled(fig, "V5 — six example fits, season 2023, drawn at random", "Points: crown-minus-ring NDVI. Solid = threshold transitions (primary); dashed = curvature transitions.")
            fig.tight_layout(); fig.savefig(f"{fig_dir}/fig09_example_fits.png", dpi=170); plt.close(fig)
    except Exception as ex:
        md.append(f"\n*(example-fit figure skipped: {ex})*\n")

    # ---------------- V6 predictor non-degeneracy
    t23 = agree[agree.season_year == 2023].dropna(subset=["los_thr", "greenness_integral_fit"])
    r_il = float(np.corrcoef(t23.los_thr, t23.greenness_integral_fit)[0, 1]) if len(t23) > 100 else np.nan
    r_ig = float(np.corrcoef(t23.dropna(subset=["gpp_proxy_lue"]).greenness_integral_fit, t23.dropna(subset=["gpp_proxy_lue"]).gpp_proxy_lue)[0, 1]) if "gpp_proxy_lue" in t23 else np.nan
    R["V6"] = dict(r_integral_vs_los=round(r_il, 3), r_integral_vs_gpp_proxy=round(r_ig, 3), n=len(t23), degenerate=bool(abs(r_il) > 0.95))
    md += ["\n## V6 Predictor non-degeneracy\n", f"Season 2023, converged fits (n = {len(t23):,}): r(greenness integral, LOS) = **{r_il:.3f}**; r(integral, LUE GPP proxy) = {r_ig:.3f}. "
           + ("**The integral and LOS are near-collinear; the 'intensity vs duration' prediction cannot be separated.**" if abs(r_il) > 0.95 else "Integral and LOS are distinct enough to test separately.") + "\n"]
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.hexbin(t23.los_thr, t23.greenness_integral_fit, gridsize=45, cmap="Blues", mincnt=1, lw=0)
    ax.set_xlabel("leaf-on length, season 2023 (days)"); ax.set_ylabel("greenness integral (fitted)"); titled(fig, "V6 — are duration and intensity separable?", f"r = {r_il:.3f}, n = {len(t23):,} converged crown-seasons")
    fig.tight_layout(); fig.savefig(f"{fig_dir}/fig09_integral_vs_los.png", dpi=170); plt.close(fig)

    # ---------------- gate
    R["gate_stage7"] = bool(R["V1"]["pass"] and gate in ("PASS", "QUALIFIED") and R["V5"]["pass_convergence"] and not R["V6"]["degenerate"])
    md += ["\n## Gate for Stage 7\n", f"V1 join {'PASS' if R['V1']['pass'] else 'FAIL'} · error budget 2020↔2025 **{gate}** · convergence {'PASS' if R['V5']['pass_convergence'] else 'FAIL'} · agreement {'PASS' if R['V5']['pass_agreement'] else 'FAIL (reported, non-blocking)'} · predictors {'degenerate' if R['V6']['degenerate'] else 'distinct'}\n",
           f"\n**Stage 7 {'MAY PROCEED' if R['gate_stage7'] else 'IS BLOCKED'}.**\n", "\n## V7\nNo hypothesis (H1–H4) was tested in this validation pass.\n"]
    open(f"{a.out}/VALIDATION.md", "w").write("\n".join(md)); json.dump(R, open(f"{a.out}/validation.json", "w"), indent=1, default=str)
    log(f"gate_stage7 = {R['gate_stage7']} -> {a.out}/VALIDATION.md")


if __name__ == "__main__":
    main()
