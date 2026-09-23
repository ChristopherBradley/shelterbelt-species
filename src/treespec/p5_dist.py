"""prompt5 Stage 4 — know the distribution of canopy change, and draw blind tail samples.

  python -m treespec.p5_dist describe --iter N     distributions, correlations, PCA, noise -> figures + tables
  python -m treespec.p5_dist draw --iter N [--n 50] blind draw: N from the loss tail (bottom 5% of the loss
                                                   composite), N from the middle (40-60%), N from the gain tail
                                                   (top 5%); shuffled; blind ids; key written apart
  python -m treespec.p5_dist score --iter N        join blind ratings (review_iterN_ratings.csv) to the key
                                                   -> purity per stratum, contaminant table
Population: candidate_final crowns (large, alone, not excluded, segmentation ok, in a PlanetScope
footprint, genus Eucalyptus by register or model). NO PLANETSCOPE is read here.
"""
import argparse, json, os
import numpy as np, pandas as pd

OUT = "output/euc_sample"
FIG = f"{OUT}/figures"
LOSS = ["z_laie", "z_upper_share", "z_vox_loss", "z_cover", "z_hl_ratio", "z_vox_upper_loss"]
CHANGE = ["d_laie", "d_cover", "d_upper_share", "d_hl_ratio", "vox_loss", "vox_gain", "vox_upper_loss",
          "d_chm_area", "d_chm_gap_area", "d_p95", "d_p99", "d_hmax", "rel_laie_ratio"]
RATINGS = ["thinning/dieback", "dead/stag", "pruned", "storm limb loss", "removed/built", "segmentation error",
           "neighbour intrusion", "fine", "cannot tell"]


def pop(d):
    return d[d.candidate_final].copy()


def describe(a):
    import sys; sys.path.insert(0, "output/report_interim1/scripts")
    from ri1style import setup, title, INK2, INK3, ACCENT, REF, GRID
    import matplotlib.pyplot as plt
    d = pd.read_parquet(f"{OUT}/euc_canopy.parquet"); p = pop(d)
    os.makedirs(FIG, exist_ok=True)
    q = p[CHANGE + LOSS + ["loss_composite", "gain_composite"]].quantile([.01, .05, .1, .25, .5, .75, .9, .95, .99]).T
    q["n"] = p[q.index].notna().sum()
    q.to_csv(f"{OUT}/dist_quantiles_iter{a.iter}.csv")
    corr = p[["z_laie", "z_upper_share", "z_vox_loss", "z_cover", "z_hl_ratio", "z_vox_upper_loss", "d_p95", "d_chm_area"]].corr(method="spearman")
    corr.to_csv(f"{OUT}/dist_corr_iter{a.iter}.csv")
    Z = p[["z_laie", "z_upper_share", "z_vox_loss", "z_cover", "z_hl_ratio"]].dropna()
    Zs = (Z - Z.mean()) / Z.std()
    ev, evec = np.linalg.eigh(np.cov(Zs.T.values))
    o = np.argsort(ev)[::-1]; ev, evec = ev[o], evec[:, o]
    pca = pd.DataFrame(evec[:, :3], index=Z.columns, columns=["PC1", "PC2", "PC3"]); pca.loc["explained"] = ev[:3] / ev.sum()
    pca.to_csv(f"{OUT}/dist_pca_iter{a.iter}.csv")
    noise = pd.read_csv(f"{OUT}/noise_by_tile.csv")
    setup()
    fig, axs = plt.subplots(2, 4, figsize=(15, 7.2))
    for ax, c, lab in zip(axs.ravel(), ["z_laie", "z_upper_share", "z_vox_loss", "loss_composite", "rel_laie_ratio", "d_p95", "gain_composite", "d_chm_area"],
                          ["LAIe change (z)", "upper-crown share change (z)", "voxel loss (z, loss < 0)", "LOSS COMPOSITE",
                           "relative foliage ratio R", "apex change Δp95 (m)", "GAIN COMPOSITE", "CHM crown area change (m²)"]):
        for pool, col in (("W", ACCENT), ("U", REF)):
            v = p.loc[p.pool == pool, c].dropna()
            if len(v):
                lo, hi = np.nanpercentile(p[c], [0.5, 99.5])
                ax.hist(v.clip(lo, hi), bins=60, color=col, alpha=0.6, label=f"pool {pool} (n={len(v):,})")
        ax.set_title(lab, fontsize=10, loc="left", color=INK2)
        if c.startswith("z_") or c.endswith("composite"):
            for x in (-2, 2):
                ax.axvline(x, color=INK3, lw=1, ls=(0, (2, 2)))
    axs[0, 0].legend(fontsize=8)
    title(fig, f"prompt5 Stage 4 — distribution of 2020→2025 canopy change, candidate eucalypts (iteration {a.iter})",
          f"{len(p):,} candidates; z = change ÷ split-half noise, relative to the tile median; dashed = ±2σ")
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f"{FIG}/fig_p5_dist_iter{a.iter}.png"); plt.close(fig)
    print(q.round(3).to_string()); print(corr.round(2).to_string()); print(pca.round(3).to_string())
    print(noise.groupby("metric").sigma.describe()[["count", "50%", "min", "max"]].round(4).to_string())


def draw(a):
    d = pd.read_parquet(f"{OUT}/euc_canopy.parquet"); p = pop(d).dropna(subset=["loss_composite"])
    rng = np.random.default_rng(1000 + a.iter)
    q05, q40, q60, q95 = p.loss_composite.quantile([.05, .40, .60, .95])
    strata = {"loss_tail": p[p.loss_composite <= q05], "middle": p[(p.loss_composite >= q40) & (p.loss_composite <= q60)],
              "gain_tail": p[p.loss_composite >= q95]}
    rows = []
    for s, sub in strata.items():
        take = sub.iloc[rng.choice(len(sub), min(a.n, len(sub)), replace=False)]
        rows.append(take.assign(stratum=s))
    k = pd.concat(rows)
    k = k.iloc[rng.permutation(len(k))].reset_index(drop=True)
    k["blind_id"] = [f"B{a.iter}-{i:03d}" for i in range(len(k))]
    k[["blind_id", "crownID", "tile", "cx", "cy", "stratum", "loss_composite", "pool"]].to_csv(f"{OUT}/review_iter{a.iter}_KEY.csv", index=False)
    k.assign(treatment="blind", label="blind review")[["blind_id", "crownID", "tile", "cx", "cy", "treatment", "label"]]\
        .to_csv(f"{OUT}/review_iter{a.iter}_sample.csv", index=False)
    print(f"drew {len(k)} crowns; key kept in review_iter{a.iter}_KEY.csv (not opened until ratings are written)")


def score(a):
    k = pd.read_csv(f"{OUT}/review_iter{a.iter}_KEY.csv"); r = pd.read_csv(f"{OUT}/review_iter{a.iter}_ratings.csv")
    m = k.merge(r, on="blind_id", how="inner")
    tab = pd.crosstab(m.stratum, m.rating)
    tab.to_csv(f"{OUT}/review_iter{a.iter}_table.csv")
    loss = m[m.stratum == "loss_tail"]
    purity = loss.rating.isin(["thinning/dieback", "dead/stag"]).mean()
    mid_fine = m[m.stratum == "middle"].rating.eq("fine").mean()
    out = dict(iteration=a.iter, n=len(m), loss_tail_purity=float(purity), middle_fine_share=float(mid_fine),
               gain_tail_fine_share=float(m[m.stratum == "gain_tail"].rating.eq("fine").mean()))
    json.dump(out, open(f"{OUT}/review_iter{a.iter}_score.json", "w"), indent=1)
    print(tab.to_string()); print(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["describe", "draw", "score"])
    ap.add_argument("--iter", type=int, default=1); ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    {"describe": describe, "draw": draw, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
