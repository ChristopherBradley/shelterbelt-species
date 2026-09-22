"""Pilot stage 5 - does the spectral phenotype carry information about structural change?

Response: canopy height change on the SAME crown polygon between the 2020 (12 ppm) and 2025 (16 ppm)
ACT LiDAR. 2020 height comes with the inventory (`max_height`); 2025 height is computed per crown by
treespec.chm2025 from the delivered LAZ tiles. Only ~3k of the 118k labelled crowns fall inside the
delivered 2025 footprint, so this stage is a pilot-scale association test and is reported as one.

Model order, exactly as the pilot specifies - the spectral arm has to beat a real baseline, not a
null one:

  baseline    species + initial height + crown area + district (coarse spatial)
  + spectral  baseline + spectral-temporal features
  + phenotype baseline + the stage-4 persistent individual deviation

scored out of sample under 1 km spatially blocked CV, reporting R^2 and MAE for each, so the
deliverable is the INCREMENT, not the absolute fit. Also stratified by initial tree size, because a
5 m tree and a 25 m tree do not have the same measurable growth.

Two things are deliberately NOT claimed: that PlanetScope predicts FUTURE growth (the spectral window
2021-2024 sits inside the 2020-2025 structural interval, so this is an association over the same
period), and that the 2020/2025 heights are radiometrically comparable - the acquisitions differ in
point density, so a systematic offset is measured and reported rather than assumed away.

Crown condition, which the pilot lists as a secondary response, is not present in any available ACT
layer (checked: the 2020 and 2015 mature-tree layers carry only crownID/max_height/sp_list/n_sp/
n_stem/district, and ACTGOV_Tree_Assets carries no condition field). That is reported as a data gap.

Usage: python -m treespec.stage5_structure --out output/pilot/stage5
"""
import argparse, os
import numpy as np, pandas as pd

from treespec import paths, spectempfeat
from treespec.pilotlib import (plt_, titled, crown_meta, attach_store, impute, save_json, log,
                               folds, C1, C2, C3, C4, INK2, INK3)

CHM2025 = "/scratch/xe2/cb8590/tree-species-full-nora/chm2025/crown_h2025.csv"


def baseline_matrix(d):
    """species + initial height + crown area + district, one-hot for the categoricals."""
    sp = pd.get_dummies(d["sp_list"], prefix="sp").astype(np.float32)
    di = pd.get_dummies(d["district"].astype(str), prefix="di").astype(np.float32)
    num = d[["max_height", "area_m2"]].astype(np.float32)
    num = num.assign(log_area=np.log1p(d["area_m2"].values))
    X = pd.concat([num.reset_index(drop=True), sp.reset_index(drop=True), di.reset_index(drop=True)], axis=1)
    return X.values.astype(np.float32), list(X.columns)


def cv_r2(X, y, d, scheme="block1km", k=5, seed=0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import r2_score, mean_absolute_error
    pred = np.full(len(y), np.nan)
    for tr, te in folds(scheme, d, np.zeros(len(y), int), k, seed):
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=20, random_state=seed).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    ok = np.isfinite(pred)
    return dict(r2=float(r2_score(y[ok], pred[ok])), mae=float(mean_absolute_error(y[ok], pred[ok])),
                n=int(ok.sum())), pred


def fig_structure(out, d, preds, arms, by_size):
    plt = plt_()
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.0))
    base = preds["baseline"]; full = preds.get("baseline+spectral", base)
    ax[0].plot(d["dh"], base, ".", ms=2.5, alpha=0.45, color=INK3, label="baseline")
    ax[0].plot(d["dh"], full, ".", ms=2.5, alpha=0.5, color=C1, label="baseline + spectral")
    lim = np.nanpercentile(d["dh"], [1, 99])
    ax[0].plot(lim, lim, color=C2, lw=1.0)
    ax[0].set_xlim(*lim); ax[0].set_xlabel("observed height change 2020$\\to$2025 (m)")
    ax[0].set_ylabel("out-of-fold prediction (m)"); ax[0].legend(markerscale=4)
    ax[0].set_title("observed vs predicted")
    resid = d["dh"].values - base
    ph = d["phenotype_ndvi"].values if "phenotype_ndvi" in d else np.full(len(d), np.nan)
    if np.isfinite(ph).sum() > 50:
        q = pd.qcut(pd.Series(ph), 10, duplicates="drop")
        g = pd.DataFrame(dict(q=q, r=resid)).groupby("q", observed=True)["r"].agg(["mean", "sem", "size"])
        ax[1].errorbar(range(len(g)), g["mean"], yerr=g["sem"], fmt="o-", color=C1, ms=4, lw=1.2)
        ax[1].axhline(0, color=INK3, lw=0.8)
        ax[1].set_xlabel("decile of persistent NDVI phenotype (stage 4)")
        ax[1].set_ylabel("residual structural change (m)")
        ax[1].set_title("phenotype vs unexplained structural change")
    else:
        ax[1].axis("off")
    if by_size:
        ks = list(by_size); x = np.arange(len(ks)); w = 0.38
        ax[2].bar(x - w / 2, [by_size[k]["baseline"]["r2"] for k in ks], w, color=INK3, label="baseline")
        ax[2].bar(x + w / 2, [by_size[k]["baseline+spectral"]["r2"] for k in ks], w, color=C1, label="+ spectral")
        ax[2].set_xticks(x); ax[2].set_xticklabels(ks, rotation=30, fontsize=7)
        ax[2].set_ylabel("out-of-sample R$^2$"); ax[2].set_title("by initial tree height")
        ax[2].legend(fontsize=7)
    titled(fig, "Stage 5 — spectral phenotype and 2020$\\to$2025 structural change",
           f"n = {len(d):,} crowns inside the delivered 2025 LiDAR footprint; 1 km spatially blocked CV; "
           "association over the same interval, not a prediction of future growth")
    fig.tight_layout(); fig.savefig(f"{out}/fig5_1_structure.png"); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="output/pilot/stage5")
    p.add_argument("--years", default="2021,2022,2023,2024")
    p.add_argument("--min_n", type=int, default=50)
    p.add_argument("--chm", default=CHM2025)
    p.add_argument("--dev", default="output/pilot/stage4/crown_deviation.npz")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if not os.path.exists(a.chm):
        save_json(f"{a.out}/summary.json", dict(status="BLOCKED", reason=f"missing {a.chm}"))
        log(f"no 2025 heights at {a.chm} — run treespec.chm2025 first"); return

    h25 = pd.read_csv(a.chm)
    meta = crown_meta(min_n=a.min_n)
    d = meta.merge(h25, on="lab", how="inner")
    log(f"{len(d)} crowns with both 2020 and 2025 height")
    d = d[(d["max_height"] > 3) & (d["n_pts"] >= 50)].reset_index(drop=True)
    d["dh"] = d["h2025_max"] - d["max_height"]
    d["dh_p95"] = d["h2025_p95"] - d["max_height"]
    off = dict(median_dh=float(d["dh"].median()), median_dh_p95=float(d["dh_p95"].median()),
               iqr_dh=[float(d["dh"].quantile(.25)), float(d["dh"].quantile(.75))],
               n=int(len(d)))
    log(f"height change: median {off['median_dh']:.2f} m, IQR {off['iqr_dh']}")
    # trim implausible values (polygon/registration failures), keep the count
    keep = d["dh"].between(-8, 8)
    log(f"  {int((~keep).sum())} crowns outside +-8 m dropped as polygon/registration failures")
    d = d[keep].reset_index(drop=True)

    years = [int(y) for y in a.years.split(",")]
    d, cols = attach_store(d, "crown", tuple(years), min_obs=10)
    st_names, _ = spectempfeat.build(d)
    log(f"{len(d)} crowns after requiring >=10 clear observations")
    if len(d) < 300:
        save_json(f"{a.out}/summary.json", dict(status="TOO_FEW", n=int(len(d)), offsets=off)); return

    Xb, bn = baseline_matrix(d)
    Xs = impute(d[st_names].values)
    arms = {"baseline": Xb, "baseline+spectral": np.c_[Xb, Xs],
            "spectral_only": Xs}
    if os.path.exists(a.dev):
        z = np.load(a.dev, allow_pickle=True)
        sig = [str(s) for s in z["signals"]]
        dev = pd.DataFrame(z["crown_mean"], columns=[f"phenotype_{s}" for s in sig])
        dev["lab"] = z["lab"]; dev["phenotype_n_years"] = z["n_years"][:, 0] if z["n_years"].ndim > 1 else z["n_years"]
        d = d.merge(dev, on="lab", how="left")
        pc = [c for c in d.columns if c.startswith("phenotype_") and c != "phenotype_n_years"]
        if pc and d[pc].notna().any().any():
            Xb, bn = baseline_matrix(d)
            Xs = impute(d[st_names].values)
            arms = {"baseline": Xb, "baseline+spectral": np.c_[Xb, Xs],
                    "baseline+phenotype": np.c_[Xb, impute(d[pc].values)],
                    "baseline+spectral+phenotype": np.c_[Xb, Xs, impute(d[pc].values)],
                    "spectral_only": Xs}
            log(f"stage-4 phenotype joined for {int(d[pc[0]].notna().sum())} crowns")

    y = d["dh"].values.astype(np.float32)
    res, preds = {}, {}
    for name, X in arms.items():
        r, pr = cv_r2(X, y, d, "block1km")
        res[name] = r; preds[name] = pr
        log(f"  {name}: R2 {r['r2']:.3f} MAE {r['mae']:.2f} m (n={r['n']})")
    # random CV for contrast, on the two headline arms
    for name in ("baseline", "baseline+spectral"):
        r, _ = cv_r2(arms[name], y, d, "random")
        res[name + " [random CV]"] = r

    by_size = {}
    d["h_class"] = pd.cut(d["max_height"], [3, 8, 12, 18, 100], labels=["3-8 m", "8-12 m", "12-18 m", ">18 m"])
    for hc in d["h_class"].cat.categories:
        q = (d["h_class"] == hc).values
        if q.sum() < 200:
            continue
        sub = d[q].reset_index(drop=True)
        by_size[str(hc)] = {}
        for name in ("baseline", "baseline+spectral"):
            r, _ = cv_r2(arms[name][q], y[q], sub, "block1km")
            by_size[str(hc)][name] = r
        log(f"  {hc}: baseline R2 {by_size[str(hc)]['baseline']['r2']:.3f} "
            f"-> +spectral {by_size[str(hc)]['baseline+spectral']['r2']:.3f} (n={q.sum()})")

    # ---- is the null about the predictors, or about the response? --------------------------------
    # A model that cannot predict Delta h might be facing no signal, or a response that is mostly
    # measurement noise. Two diagnostics separate those: (a) predict the 2025 HEIGHT itself, which the
    # same baseline should nail because it contains the 2020 height; (b) repeat the test on the crowns
    # with the most LiDAR returns, where the height estimate is least noisy.
    diag = {}
    r_h, _ = cv_r2(Xb, d["h2025_max"].values.astype(np.float32), d, "block1km")
    diag["predict_h2025_from_baseline"] = r_h
    log(f"  sanity: predicting the 2025 height itself gives R2 {r_h['r2']:.3f}")
    diag["corr_h2020_h2025"] = float(np.corrcoef(d["max_height"], d["h2025_max"])[0, 1])
    diag["sd_dh_m"] = float(d["dh"].std())
    diag["sd_h2020_m"] = float(d["max_height"].std())
    diag["between_species_sd_of_median_dh_m"] = float(d.groupby("sp_list")["dh"].median().std())
    diag["within_species_sd_dh_m"] = float(d.groupby("sp_list")["dh"].std().median())
    hq = (d["n_pts"] >= d["n_pts"].median()).values
    if hq.sum() > 500:
        sub = d[hq].reset_index(drop=True)
        diag["high_point_density_subset"] = {}
        for name in ("baseline", "baseline+spectral"):
            r, _ = cv_r2(arms[name][hq], y[hq], sub, "block1km")
            diag["high_point_density_subset"][name] = r
        log(f"  high point-density subset (n={int(hq.sum())}): baseline R2 "
            f"{diag['high_point_density_subset']['baseline']['r2']:.3f} -> +spectral "
            f"{diag['high_point_density_subset']['baseline+spectral']['r2']:.3f}")

    fig_structure(a.out, d, preds, arms, by_size)
    d[["lab", "sp_list", "genus", "district", "area_m2", "max_height", "h2025_max", "h2025_p95",
       "dh", "dh_p95", "n_pts"]].to_csv(f"{a.out}/structural_change.csv", index=False)
    save_json(f"{a.out}/summary.json", dict(
        n=int(len(d)), offsets=off, results=res, by_initial_height=by_size,
        delta_r2_spectral=float(res["baseline+spectral"]["r2"] - res["baseline"]["r2"]),
        delta_mae_spectral=float(res["baseline+spectral"]["mae"] - res["baseline"]["mae"]),
        diagnostics=diag,
        crown_condition="NOT AVAILABLE - no condition field in ACTGOV_Tree_Assets or either mature-tree layer",
        species_present=d["sp_list"].value_counts().to_dict()))
    log("stage 5 done")


if __name__ == "__main__":
    main()
