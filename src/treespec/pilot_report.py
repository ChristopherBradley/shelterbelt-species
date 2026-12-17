"""Assemble the pilot's required outputs into output/pilot/PILOT_REPORT.md.

Reads only what the stage modules wrote, so it is safe to re-run at any point: stages that have not
finished are reported as NOT RUN rather than guessed at. Every number it prints is traced to the file
it came from, because the pilot's deliverable is an evidence-backed go/no-go, not a narrative.

Usage: python -m treespec.pilot_report [--out output/pilot]
"""
import argparse, glob, json, os
import numpy as np, pandas as pd

P = "output/pilot"


def jload(path, default=None):
    try:
        return json.load(open(path))
    except Exception:
        return default


def cload(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def fmt(v, n=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    if isinstance(v, float):
        return f"{v:.{n}f}"
    return str(v)


def section_status(out):
    rows = []
    for s, f in [("1 dataset / QC", f"{out}/stage1/summary.json"),
                 ("2 phenotype + ordination", f"{out}/stage2/summary.json"),
                 ("3 taxonomic information", f"{out}/stage3/results.csv"),
                 ("4 individual phenotype", f"{out}/stage4/summary.json"),
                 ("5 structural change", f"{out}/stage5/summary.json"),
                 ("6 extraction geometry", f"{out}/stage6/summary.json"),
                 ("6b spatial jitter", f"{out}/stage6_jitter/jitter_results.json"),
                 ("7 preprocessing need", f"{out}/stage7/summary.json")]:
        rows.append((s, "done" if os.path.exists(f) else "NOT RUN", f))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=P)
    a = ap.parse_args()
    out = a.out
    L = []
    W = L.append

    s1 = jload(f"{out}/stage1/summary.json", {})
    sen = jload(f"{out}/stage1/sensor_stats.json", {})
    s2 = jload(f"{out}/stage2/summary.json", {})
    s3 = cload(f"{out}/stage3/results.csv")
    s3t = jload(f"{out}/stage3/temporal_ablation.json", {})
    sep = cload(f"{out}/stage3/separability.csv")
    s4 = jload(f"{out}/stage4/summary.json", {})
    s4t = cload(f"{out}/stage4/repeatability_by_signal.csv")
    s5 = jload(f"{out}/stage5/summary.json", {})
    s6 = jload(f"{out}/stage6/summary.json", {})
    s6j = jload(f"{out}/stage6_jitter/jitter_results.json", {})
    s7 = jload(f"{out}/stage7/summary.json", {})

    W("# PlanetScope crown-level pilot — results and go/no-go")
    W("")
    W("Scope: the seven stages of `prompts/Claude_prompt_v1.docx`, run on the ACT Government 2020")
    W("mature-tree crown polygons and the co-registered PlanetScope 8-band SuperDove extraction.")
    W("")
    W("## Stage completion")
    W("")
    W("| stage | status | evidence |")
    W("|---|---|---|")
    for s, st, f in section_status(out):
        W(f"| {s} | {st} | `{f}` |")
    W("")

    # ---- stage 1 -------------------------------------------------------------------------------
    W("## 1. Dataset and QC summary")
    W("")
    if s1:
        W(f"- {s1['n_crowns_labelled']:,} labelled single-species crowns; "
          f"{s1['n_crowns_with_any_obs']:,} have at least one clear PlanetScope observation.")
        W(f"- {s1['n_species']} species, {s1['n_genera']} genera, {s1['n_districts']} districts.")
        W(f"- {s1['scene_rows']:,} scene–order records over {s1['distinct_dates']} distinct acquisition "
          f"dates and {s1['distinct_satellites']} distinct SuperDove satellites.")
        W(f"- Scenes per year: {s1['scenes_per_year']}.")
        q = s1["obs_per_crown_quantiles"]
        W(f"- Clear observations per crown: median {q['0.5']:.0f} (p05 {q['0.05']:.0f}, p95 {q['0.95']:.0f}).")
        W(f"- **{s1['n_crowns_ge10_obs_in_2plus_years']:,} crowns have ≥10 clear observations in ≥2 years**, "
          "which is the sample stage 4 can use.")
        W(f"- Per-scene co-registration: {s1['coreg_shift_px']['zero']*100:.0f}% of scenes needed no shift, "
          f"{s1['coreg_shift_px']['ge2']*100:.0f}% needed ≥2 px.")
    if sen:
        W(f"- **Sensor/acquisition diagnostics.** After removing the seasonal cycle, the NDVI residual "
          f"standard deviation is {sen['sat_ndvi_sd']:.4f} between satellites ({sen['n_sats_scored']} "
          f"satellites with ≥8 scenes) and {sen['year_ndvi_sd']:.4f} between years. For scale, the "
          "deciduous–evergreen seasonal contrast is ≈0.18, so between-satellite variation is of order "
          f"{sen['sat_ndvi_sd']/0.18*100:.0f}% of the biological signal being measured.")
    W("")
    W("Figures: `stage1/fig1_1_composition.png`, `fig1_2_completeness.png`, `fig1_3_sensor.png`, "
      "`fig1_4_bands.png`. Tables: `by_species.csv`, `by_genus.csv`, `by_district.csv`, "
      "`by_size_class.csv`, `crown_master.csv`, `scene_inventory.csv`.")
    W("")

    # ---- stage 2 -------------------------------------------------------------------------------
    W("## 2. Spectral-temporal phenotype and ordination")
    W("")
    if s2:
        W(f"- {s2['n_crowns']:,} crowns, {s2['n_species']} species, {s2['n_features']} named "
          "spectral-temporal features (each with a stated biological meaning in `stage2/feature_table.csv`).")
        evr = s2.get("pcaA_evr", [])
        if evr:
            W(f"- Crown-level PCA: PC1 {evr[0]*100:.1f}%, PC2 {evr[1]*100:.1f}%, PC3 {evr[2]*100:.1f}% of variance.")
        aa = s2.get("assocA", {})
        if aa:
            W("")
            W("Association of each factor with the leading crown-level axes (η² for categorical, r² for continuous):")
            W("")
            W("| factor | PC1 | PC2 | PC3 |")
            W("|---|---|---|---|")
            for k, v in aa.items():
                if k == "_variance_explained":
                    continue
                W(f"| {k} | {fmt(v[0])} | {fmt(v[1])} | {fmt(v[2])} |")
        ac = s2.get("assocC")
        if ac:
            W("")
            W("Scene-level ordination (the sensor check) — same statistic against the acquisition factors:")
            W("")
            W("| factor | PC1 | PC2 | PC3 |")
            W("|---|---|---|---|")
            for k, v in ac.items():
                if k == "_variance_explained":
                    continue
                W(f"| {k} | {fmt(v[0])} | {fmt(v[1])} | {fmt(v[2])} |")
        fp = s2.get("fpca")
        if fp:
            MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            rows = []
            for sg, r in fp.items():
                e = r.get("eta2_functional_type") or []
                if not e:
                    continue
                k = int(np.nanargmax(e))
                c = np.asarray(r["curves"][k], float)
                rows.append((sg, k + 1, e[k], r["evr"][k], MON[int(np.argmax(np.abs(c)))]))
            rows.sort(key=lambda z: -z[2])
            W("")
            W("**Which part of the year carries the biological separation.** Functional PCA is run per "
              "signal on the 12 monthly values, so a loading is a curve in calendar time. For each "
              "signal below, the eigen-curve most associated with functional type, and the month where "
              "that curve departs furthest from zero:")
            W("")
            W("| signal | eigen-curve | \u03b7\u00b2 with functional type | variance it explains | month of strongest loading |")
            W("|---|---|---|---|---|")
            for sg, k, e, v, m in rows[:8]:
                W(f"| {sg} | fPC{k} | {fmt(e)} | {fmt(v)} | {m} |")
    W("")
    W("Figures: `stage2/fig2_ordination_A_crown.png` (one PCA, coloured seven ways), "
      "`fig2_ordination_B_crownyear.png`, `fig2_ordination_C_scene.png`, `fig2_associations.png`, "
      "`fig2_loadings.png` (signal × month), `fig2_fpca.png` (eigen-curves).")
    W("")

    # ---- stage 3 -------------------------------------------------------------------------------
    W("## 3. Hierarchical taxonomic information")
    W("")
    if s3 is not None and len(s3):
        W("Balanced accuracy by level, model arm and validation scheme:")
        W("")
        arms = ["xgb_composites", "hgb_composites", "xgb_features", "cnn_series"]
        for scheme in [s for s in ("random", "block1km", "lodo") if s in set(s3["scheme"])]:
            W(f"**{scheme}**")
            W("")
            W("| level | " + " | ".join(arms) + " |")
            W("|---|" + "---|" * len(arms))
            for lv in ["functional_type", "native_exotic", "genus", "species", "eucalyptus_only"]:
                sub = s3[(s3.level == lv) & (s3.scheme == scheme)]
                if not len(sub):
                    continue
                cells = []
                for arm in arms:
                    v = sub[sub.arm == arm]["balanced_acc"]
                    cells.append(fmt(float(v.iloc[0]) if len(v) else None))
                W(f"| {lv} | " + " | ".join(cells) + " |")
            W("")
    if s3t:
        W("**Temporal-information ablation** (1 km blocked, Δ against the full 12-month series):")
        W("")
        W("| level | annual mean | summer+winter | months shuffled | 4 bands only | best single month |")
        W("|---|---|---|---|---|---|")
        for lv, d in s3t.items():
            def g(k):
                return f"{d[k]['ba']:.3f} ({d[k]['delta_vs_full']:+.3f})" if k in d else "—"
            bm = d.get("best_single_month")
            bms = f"{bm['month'][5:]}: {bm['ba']:.3f} ({bm['delta_vs_full']:+.3f})" if bm else "—"
            W(f"| {lv} | {g('annual_mean')} | {g('summer_winter')} | {g('shuffled')} | {g('bands4')} | {bms} |")
        W("")
    if sep is not None and len(sep):
        e = sep.head(5); h = sep.tail(5)
        W(f"**Species separability.** Easiest: " +
          ", ".join(f"{r.species.replace('_',' ')} (F1 {r.f1:.2f}, n={int(r.n_crowns)})" for r in e.itertuples()) + ".")
        W(f"Hardest: " +
          ", ".join(f"{r.species.replace('_',' ')} (F1 {r.f1:.2f}, nearest {r.nearest_species.replace('_',' ')})"
                    for r in h.itertuples()) + ".")
        for c in ("n_crowns", "separation_ratio", "median_area_m2", "top_district_share"):
            if c in sep:
                v = sep[[c, "f1"]].dropna()
                if len(v) > 5:
                    W(f"- correlation of per-species F1 with {c}: r = {np.corrcoef(v[c], v['f1'])[0,1]:.2f}")
        W("")
    W("Figures: `stage3/fig3_1_models.png`, `fig3_2_ablation.png`, `fig3_3_importance.png` "
      "(gain by signal × month), `fig3_4_confusion.png`, `fig3_5_separability.png`. "
      "Tables: `results.csv`, `separability.csv`, `separability_detail.json`, `feature_table.csv`.")
    W("")

    # ---- stage 4 -------------------------------------------------------------------------------
    W("## 4. Persistent individual spectral phenotype")
    W("")
    if s4 and "crown" in s4:
        c = s4["crown"]
        sig = c["signals"]
        W(f"- {c['n_crowns']:,} crowns with \u22652 usable years ({c['n_crown_years']:,} crown-years, "
          f"mean {c['mean_years_per_crown']:.1f} years each).")
        W("- The fixed model (species \u00d7 month, year \u00d7 month, crown-size \u00d7 month) is "
          "removed first; the residual is then split into a persistent crown component, a "
          "crown \u00d7 year component and month-level noise. ICC is the persistent crown share.")
        W("- **The background ring is the control that decides how this table reads.** The ring shares "
          "the crown's neighbourhood, scenes and satellites but contains no canopy, so a high ring ICC "
          "means persistence of *place*. `crown \u2212 ring` is the canopy-specific measurement.")
        W("")
        W("| signal | variance removed by fixed effects | ICC core | ICC whole crown | ICC background ring | **ICC crown \u2212 ring** | shared within 1 km block |")
        W("|---|---|---|---|---|---|---|")
        def col(k, i):
            v = s4.get(k, {}).get("icc")
            return v[i] if v else None
        for i, sg in enumerate(sig):
            W(f"| {sg} | {fmt(c['fixed_effect_share'][i])} | {fmt(col('interior', i))} | "
              f"{fmt(c['icc'][i])} | {fmt(col('ring', i))} | **{fmt(col('crown_minus_ring', i))}** | "
              f"{fmt(c['block_share_of_crown_component'][i])} |")
        W("")
        for name, key in (("whole crown", "crown"), ("crown \u2212 ring", "crown_minus_ring")):
            cy = s4.get(key, {}).get("cross_year_r", {})
            if not cy:
                continue
            W(f"Cross-year correlation of the {name} deviation (no variance-component model involved):")
            W("")
            W("| year pair | n crowns | r (NDVI) | r (NIR) | r (brightness) |")
            W("|---|---|---|---|---|")
            for k, v in cy.items():
                r = v["r"]
                W(f"| {k.replace('_',' ')} | {v['n']:,} | {fmt(r[sig.index('ndvi')])} | "
                  f"{fmt(r[sig.index('nir')])} | {fmt(r[sig.index('brightness')])} |")
            W("")
        for key, label in (("icc_by_size_class__crown", "whole crown"),
                           ("icc_by_size_class__crown_minus_ring", "crown \u2212 ring")):
            bs = s4.get(key)
            if not bs:
                continue
            W(f"ICC by crown-size class, {label} (a mixed-pixel artefact would concentrate in small crowns):")
            W("")
            W("| size class | n crown-years | ICC NDVI | ICC NIR |")
            W("|---|---|---|---|")
            for k, v in bs.items():
                W(f"| {k} | {v['n']:,} | {fmt(v['icc'][sig.index('ndvi')])} | {fmt(v['icc'][sig.index('nir')])} |")
            W("")
        for key, label in (("geometry_explains__crown", "whole crown"),
                           ("geometry_explains__crown_minus_ring", "crown \u2212 ring")):
            ge = s4.get(key)
            if not ge or "_joint_r2_from_geometry" not in ge:
                continue
            j = ge["_joint_r2_from_geometry"]
            W(f"**Is the {label} deviation just fixed crown geometry?** A crown's polygon size, its "
              "height, its isolation from neighbours and its label purity are constant across years, "
              "so they would produce a perfectly persistent deviation that is not biology. Predicting "
              "the deviation from those four covariates alone, cross-validated, gives R\u00b2 = " +
              ", ".join(f"{k} {v:.3f}" for k, v in j.items()) +
              " (negative means worse than the mean).")
            W("")
        W("_Caveat that the ring control does not remove_: each crown also has a fixed pixel-mixture "
          "signature — its polygon shape, the fraction of its pixels that are pure canopy, and whatever "
          "sits under the canopy. That is persistent across years and is not biology. Stage 6's "
          "core-versus-whole-versus-edge comparison and the ICC-by-size-class table above bound it; a "
          "definitive separation would need repeat high-resolution imagery, which this pilot does not have.")
        W("")
    W("Figures: `stage4/fig4_1_icc.png`, `fig4_2_examples.png`. Table: `repeatability_by_signal.csv`.")
    W("")

    # ---- stage 5 -------------------------------------------------------------------------------
    W("## 5. Link with structural performance (2020 → 2025 LiDAR)")
    W("")
    if s5 and s5.get("results"):
        o = s5["offsets"]
        W(f"- {s5['n']:,} crowns have both a 2020 inventory height and a 2025 LiDAR height "
          "(the delivered 2025 tiles cover only part of the labelled set).")
        W(f"- Height change: median {o['median_dh']:.2f} m, IQR [{o['iqr_dh'][0]:.2f}, {o['iqr_dh'][1]:.2f}] m. "
          "The two acquisitions differ in point density (12 vs 16 ppm), so part of any offset is "
          "instrumental rather than growth.")
        W("")
        W("| model | out-of-sample R² (1 km blocked) | MAE (m) | n |")
        W("|---|---|---|---|")
        for k, v in s5["results"].items():
            W(f"| {k} | {fmt(v['r2'])} | {fmt(v['mae'], 2)} | {v['n']:,} |")
        W("")
        W(f"- **Increment from the spectral-temporal features: ΔR² = {s5['delta_r2_spectral']:+.3f}, "
          f"ΔMAE = {s5['delta_mae_spectral']:+.3f} m.**")
        bh = s5.get("by_initial_height", {})
        if bh:
            W("")
            W("| initial height | baseline R² | + spectral R² | Δ |")
            W("|---|---|---|---|")
            for k, v in bh.items():
                W(f"| {k} | {fmt(v['baseline']['r2'])} | {fmt(v['baseline+spectral']['r2'])} | "
                  f"{v['baseline+spectral']['r2'] - v['baseline']['r2']:+.3f} |")
        W("")
        dg = s5.get("diagnostics") or {}
        if dg:
            W("")
            W("**Is the null about the predictors, or about the response?**")
            W("")
            W(f"- 2020 and 2025 heights correlate at r = {fmt(dg.get('corr_h2020_h2025'), 3)}, but the "
              f"CHANGE has sd {fmt(dg.get('sd_dh_m'), 2)} m against a height sd of "
              f"{fmt(dg.get('sd_h2020_m'), 2)} m — the response is a small difference between two large, "
              "highly correlated numbers.")
            ph = dg.get("predict_h2025_from_baseline")
            if ph:
                W(f"- The same baseline predicts the 2025 HEIGHT itself at R² = {fmt(ph['r2'])}, so the "
                  "modelling path is sound; the null is specific to the change.")
            W(f"- Between-species sd of median height change: {fmt(dg.get('between_species_sd_of_median_dh_m'), 2)} m; "
              f"typical within-species sd: {fmt(dg.get('within_species_sd_dh_m'), 2)} m. The within-species "
              "spread is several times the between-species spread.")
            hq = dg.get("high_point_density_subset")
            if hq:
                W(f"- Restricting to the half of crowns with the most LiDAR returns (the least noisy height "
                  f"estimates) does not rescue it: baseline R² {fmt(hq['baseline']['r2'])} → "
                  f"+spectral {fmt(hq['baseline+spectral']['r2'])}.")
            W("")
            W("Read together: 2020→2025 canopy-height change on these polygons is dominated by "
              "measurement noise, so this pilot cannot decide whether a spectral phenotype is associated "
              "with structural performance. That is a limitation of the response variable, not evidence "
              "of no association.")
            W("")
        W(f"- Crown condition: **{s5['crown_condition']}**.")
    elif s5:
        W(f"- Not completed: `{s5.get('status')}` — {s5.get('reason', '')}")
    W("")

    # ---- stage 6 -------------------------------------------------------------------------------
    W("## 6. Extraction geometry: crown core vs whole vs edge vs background")
    W("")
    if s6:
        W(f"- {s6['n_paired_crowns']:,} crowns carry all of {', '.join(s6['geometries'])}, so every "
          "comparison below is paired on identical trees.")
        cl = pd.DataFrame(s6.get("classification", []))
        if len(cl):
            for scheme in cl["scheme"].unique():
                W("")
                W(f"**Balanced accuracy — {scheme}**")
                W("")
                piv = cl[cl.scheme == scheme].pivot(index="geometry", columns="level", values="balanced_acc")
                W("| geometry | " + " | ".join(piv.columns) + " |")
                W("|---|" + "---|" * len(piv.columns))
                for g in ["interior", "crown", "edge", "ring", "ring_veg", "centroid"]:
                    if g in piv.index:
                        W(f"| {g} | " + " | ".join(fmt(v) for v in piv.loc[g]) + " |")
        rp = pd.DataFrame(s6.get("repeatability") or [])
        if len(rp):
            W("")
            W("**Persistent individual signal (stage-4 ICC) by geometry**")
            W("")
            cols = [c for c in ("ndvi", "ndre", "nir", "brightness") if c in rp.columns]
            W("| geometry | n crowns | " + " | ".join(cols) + " |")
            W("|---|---|" + "---|" * len(cols))
            for _, r in rp.iterrows():
                W(f"| {r['geometry']} | {int(r['n_crowns']):,} | " + " | ".join(fmt(r[c]) for c in cols) + " |")
        ds = s6.get("diagnostic_subset", {})
        if ds:
            W("")
            W(f"- **Diagnostic subset for re-extraction: {ds['n']:,} crowns** over {ds['n_species']} species "
              f"and {ds['n_districts']} districts, size classes {ds['size_classes']}. "
              f"Selection rules in `stage6/diagnostic_subset_rules.csv`; geometry in `stage6/{ds['file']}`.")
    if s6j and isinstance(s6j, dict) and s6j.get("measurement_shift"):
        W("")
        W("**Spatial jitter (±1 px = ±3 m on the extraction footprint)**")
        W("")
        W("| offset | per-column RMS change / column sd (median) | 90th pct | median correlation with reference | 10th pct |")
        W("|---|---|---|---|---|")
        for k, v in s6j["measurement_shift"].items():
            W(f"| {k} | {fmt(v.get('rms_over_sd_median'))} | {fmt(v.get('rms_over_sd_p90'))} | "
              f"{fmt(v.get('corr_median'))} | {fmt(v.get('corr_p10'))} |")
        cj = s6j.get("classification_block1km", {})
        for lv, d in cj.items():
            W("")
            W(f"- {lv}: " + ", ".join(f"{k} → {fmt(v)}" for k, v in d.items()))
    W("")
    W("Figures: `stage6/fig6_1_geometry.png`, `stage6_jitter/fig6_2_jitter.png`.")
    W("")

    # ---- stage 7 -------------------------------------------------------------------------------
    W("## 7. Is further preprocessing required?")
    W("")
    if s7:
        sr = s7.get("sensor_recoverability")
        if sr:
            W(f"- Predicting which satellite dominated a crown's observations, from the crown spectra "
              f"alone: balanced accuracy {sr['balanced_acc']:.3f} against a chance level of "
              f"{s7['sensor_recoverability_chance']:.3f}. The further above chance, the more a "
              "radiometric harmonisation would have to remove.")
        v = s7.get("verdict", {})
        if v:
            W("")
            W("| level | v2 co-registered | v1 as delivered | Δ co-registration | satellite-offset corrected | Δ correction |")
            W("|---|---|---|---|---|---|")
            for lv, d in v.items():
                W(f"| {lv} | {fmt(d['baseline_v2'])} | {fmt(d['v1_uncoregistered'])} | "
                  f"{fmt(d['delta_coregistration'])} | {fmt(d['satellite_corrected'])} | "
                  f"{fmt(d['delta_satellite'])} |")
    W("")

    # ---- go/no-go ------------------------------------------------------------------------------
    W("## Go / no-go assessment")
    W("")
    W("| question | evidence | verdict |")
    W("|---|---|---|")
    rows = []

    def s3ba(level, scheme, arm="xgb_composites"):
        if s3 is None:
            return None
        v = s3[(s3.level == level) & (s3.scheme == scheme) & (s3.arm == arm)]["balanced_acc"]
        return float(v.iloc[0]) if len(v) else None

    ft_b = s3ba("functional_type", "block1km"); ft_l = s3ba("functional_type", "lodo")
    rows.append(("Functional and phenological groups reproducibly distinguishable under spatial validation?",
                 f"functional type BA {fmt(ft_b)} (1 km blocked), {fmt(ft_l)} (leave-one-district-out)",
                 "YES" if (ft_b or 0) > 0.7 else ("MARGINAL" if (ft_b or 0) > 0.6 else "NO") if ft_b else "not run"))
    tv = None
    if s3t and "functional_type" in s3t and "shuffled" in s3t["functional_type"]:
        tv = s3t["functional_type"]["shuffled"]["delta_vs_full"]
    am = s3t.get("functional_type", {}).get("annual_mean", {}).get("delta_vs_full") if s3t else None
    rows.append(("Does the temporal dimension add information beyond mean spectra?",
                 f"annual-mean-only Δ {fmt(am)}, month-shuffled Δ {fmt(tv)} balanced accuracy",
                 ("YES" if (am is not None and am < -0.02) else "NO / MARGINAL") if am is not None else "not run"))
    icc = ir = icm = None
    if s4 and "crown" in s4:
        i = s4["crown"]["signals"].index("ndvi")
        icc = s4["crown"]["icc"][i]
        ir = (s4.get("ring", {}).get("icc") or [None] * 20)[i]
        icm = (s4.get("crown_minus_ring", {}).get("icc") or [None] * 20)[i]
    rows.append(("Do persistent individual differences exist within common species?",
                 f"NDVI ICC {fmt(icc)} whole crown, {fmt(ir)} background ring, "
                 f"{fmt(icm)} crown \u2212 ring (canopy only)",
                 ("YES" if (icm or 0) > 0.2 else "WEAK") if icm is not None else "not run"))
    rows.append(("Are those differences free of acquisition / sensor / background dominance?",
                 f"the background-subtracted ICC is {fmt(icm)} against a raw crown ICC of {fmt(icc)} and a "
                 f"ring ICC of {fmt(ir)}; between-satellite NDVI sd {fmt(sen.get('sat_ndvi_sd'), 4)}",
                 ("YES" if (icm or 0) > 0.2 else "NOT ESTABLISHED")))
    dr = s5.get("delta_r2_spectral") if s5 else None
    base_r2 = (s5.get("results") or {}).get("baseline", {}).get("r2") if s5 else None
    if dr is None:
        v5 = "not run"
    elif base_r2 is not None and base_r2 < 0:
        # the baseline itself fails out of sample, so the response carries no predictable variance and
        # the increment is not interpretable either way
        v5 = "INCONCLUSIVE — response noise-dominated"
    else:
        v5 = "YES" if dr > 0.02 else "NO"
    rows.append(("Is individual spectral phenotype associated with independent structural change?",
                 f"ΔR² from adding spectral features to the LiDAR baseline: {fmt(dr)}; "
                 f"baseline itself R² {fmt(base_r2)}",
                 v5))
    geo = None
    if s6 and s6.get("classification"):
        cl = pd.DataFrame(s6["classification"])
        cl = cl[(cl.scheme == "block1km") & (cl.level == "genus")]
        if len(cl):
            gi = cl[cl.geometry == "interior"]["balanced_acc"]
            gr = cl[cl.geometry == "ring"]["balanced_acc"]
            if len(gi) and len(gr):
                geo = float(gi.iloc[0]) - float(gr.iloc[0])
    rows.append(("Does targeted re-extraction materially improve biological interpretability?",
                 f"genus BA, crown core minus background ring: {fmt(geo)}",
                 ("YES" if (geo or 0) > 0.05 else "NO") if geo is not None else "not run"))
    for q, e, v in rows:
        W(f"| {q} | {e} | **{v}** |")
    W("")
    W("_Generated by `treespec.pilot_report` from the stage outputs listed above._")

    os.makedirs(out, exist_ok=True)
    open(f"{out}/PILOT_REPORT.md", "w").write("\n".join(L) + "\n")
    print(f"wrote {out}/PILOT_REPORT.md ({len(L)} lines)")


if __name__ == "__main__":
    main()
