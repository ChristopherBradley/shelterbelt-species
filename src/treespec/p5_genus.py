"""prompt5 Stage 2 — predict P(Eucalyptus) for every crown in the database, from LiDAR alone.

PRIMARY model (PROTOCOL Amendment 1): 2020 LiDAR structure only, so the genus call cannot depend
on the 2020 -> 2025 change and cannot select against declining trees. SECONDARY: + 2025 point
colour; used only if the primary's precision is < 0.90, and then only after a bias check
(|Spearman rho| between P(eucalypt) and the loss composite among register eucalypts < 0.1).

Training: register-labelled crowns on the processed tiles (identical processing to candidates),
eucalypt vs other. CV: 5-fold GroupKFold by 1 km tile. Threshold: the lowest P giving
out-of-fold precision >= 0.95. Writes output/euc_sample/genus_pred.parquet, GENUS_PREDICTION.md,
and updates euc_canopy.{parquet,gpkg} with p_euc and candidate_final.

NO PLANETSCOPE is read here.
"""
import os, json
import numpy as np, pandas as pd

OUT = "output/euc_sample"
PRIMARY = ["p95_2020", "area_m2", "laie_2020", "cover_2020", "gapfrac_2020", "upper_share_2020", "hl_ratio_2020",
           "rpp_2020", "prof0_2020", "prof1_2020", "prof2_2020", "prof3_2020", "prof4_2020", "n_apex_2020"]
RATIOS = [("p50_2020", "p95_2020"), ("hmean_2020", "p95_2020"), ("p99_2020", "p95_2020"), ("hmax_2020", "p95_2020"),
          ("chm_area_2020", "area_m2"), ("chm_gap_area_2020", "area_m2"), ("chm_area_half_2020", "chm_area_2020")]
COLOUR = ["rn_2025", "gn_2025", "bn_2025", "exg_2025", "bright_2025"]


def features(d, colour=False):
    X = d[PRIMARY].copy()
    for a, b in RATIOS:
        X[f"{a}_over_{b}"] = d[a] / d[b].replace(0, np.nan)
    if colour:
        s = (d.red_2025 + d.green_2025 + d.blue_2025).replace(0, np.nan)
        X["rn_2025"], X["gn_2025"], X["bn_2025"] = d.red_2025 / s, d.green_2025 / s, d.blue_2025 / s
        X["exg_2025"], X["bright_2025"] = d.exg_2025, s / 3
    return X


def cv_oof(X, y, groups, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    p = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30,
                                           class_weight="balanced", random_state=seed)
        m.fit(X.iloc[tr], y[tr]); p[te] = m.predict_proba(X.iloc[te])[:, 1]
    return p


def threshold_for_precision(y, p, target=0.95):
    o = np.argsort(-p); ys = y[o]; ps = p[o]
    tp = np.cumsum(ys); prec = tp / np.arange(1, len(ys) + 1)
    ok = np.flatnonzero(prec >= target)
    if not ok.size:
        return np.nan, np.nan, np.nan
    k = ok.max()
    return float(ps[k]), float(prec[k]), float(tp[k] / ys.sum())


def main():
    import geopandas as gpd
    from sklearn.metrics import roc_auc_score
    from sklearn.ensemble import HistGradientBoostingClassifier
    from scipy.stats import spearmanr
    d = gpd.read_parquet(f"{OUT}/euc_canopy.parquet")      # GeoParquet (geometry kept)
    train = d.genus_register.notna() & d.p95_2020.ge(8) & d.n_canopy_2020.ge(200) & ~d.edge_trunc
    t = d[train].reset_index(drop=True)
    y = t.genus_register.eq("Eucalyptus").astype(int).values
    res = {"n_train": int(len(t)), "n_euc": int(y.sum()), "n_tiles": int(t.tile.nunique()),
           "genera_top": t.genus_register.value_counts().head(10).to_dict()}
    woodland = t.grassyStructure.isin({"Woodland", "Grassland", "Other derived"}).values
    models = {}
    for name, colour in (("primary_2020_structure", False), ("secondary_plus_2025_colour", True)):
        X = features(t, colour)
        p = cv_oof(X, y, t.tile.values)
        thr, prec, rec = threshold_for_precision(y, p, 0.95)
        r = dict(auc=float(roc_auc_score(y, p)), threshold_p95prec=thr, precision_at_thr=prec, recall_at_thr=rec,
                 features=list(X.columns))
        if woodland.sum() >= 20 and len(np.unique(y[woodland])) == 2:
            r["woodland_auc"] = float(roc_auc_score(y[woodland], p[woodland]))
        if woodland.sum():
            sel = woodland & (p >= thr) if np.isfinite(thr) else woodland & False
            r["woodland_n_labelled"] = int(woodland.sum()); r["woodland_euc_share"] = float(y[woodland].mean())
            r["woodland_precision_at_thr"] = float(y[sel].mean()) if sel.sum() else None
        eu = y == 1
        if "loss_composite" in t:
            rho = spearmanr(p[eu], t.loss_composite.values[eu], nan_policy="omit")
            r["bias_rho_p_vs_loss_among_euc"] = float(rho.statistic)
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30,
                                           class_weight="balanced", random_state=0).fit(X, y)
        models[name] = (m, colour, thr)
        res[name] = r
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "features"})
    prim = res["primary_2020_structure"]
    use = "primary_2020_structure"
    if not (prim["precision_at_thr"] and prim["precision_at_thr"] >= 0.90):
        sec = res["secondary_plus_2025_colour"]
        if abs(sec.get("bias_rho_p_vs_loss_among_euc", 1)) < 0.1:
            use = "secondary_plus_2025_colour"
    res["model_used"] = use
    m, colour, thr = models[use]
    d["p_euc"] = m.predict_proba(features(d, colour))[:, 1]
    d["p_euc_primary"] = models["primary_2020_structure"][0].predict_proba(features(d, False))[:, 1]
    d["genus_model"] = use; d["genus_threshold"] = thr
    d["genus_ok"] = d.genus_register.eq("Eucalyptus") | (d.genus_register.isna() & d.p_euc.ge(thr))
    d["candidate_final"] = d.candidate & d.genus_ok
    json.dump(res, open(f"{OUT}/genus_prediction.json", "w"), indent=1, default=str)
    d[["crownID", "tile", "p_euc", "p_euc_primary", "genus_model", "genus_threshold", "genus_ok"]].to_parquet(f"{OUT}/genus_pred.parquet", index=False)
    d.to_parquet(f"{OUT}/euc_canopy.parquet", index=False)
    d.to_file(f"{OUT}/euc_canopy.gpkg", layer="crowns", driver="GPKG")
    print("model used:", use, "| threshold", round(thr, 3), "| candidates:", int(d.candidate.sum()), "-> final:", int(d.candidate_final.sum()))
    print("final candidates by pool:", d[d.candidate_final].pool.value_counts().to_dict())


if __name__ == "__main__":
    main()
