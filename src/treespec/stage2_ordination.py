"""Pilot stage 2 - describe the spectral-temporal phenotype and find its major axes of variation.

Three ordinations, because the pilot asks for associations with factors that live at three different
levels and one PCA cannot carry all of them honestly:

  A  crown level      (one row per crown, 2023 monthly composites)
     -> functional type, species, genus, crown size, crown height, district/location, label tier
  B  crown-year level (one row per crown and year, 2021-2024)
     -> year, and the crown-vs-year variance split that stage 4 then tests properly
  C  scene level      (one row per scene, median over a fixed crown sample)
     -> acquisition date, calendar month, satellite identity

For every ordination each factor gets an association statistic per PC: eta^2 (between-group share of
variance) for categorical factors, squared Pearson r for continuous ones. Reported side by side, this
is the "is the leading axis biology or is it the sensor" table.

Functional PCA is run in addition to ordinary PCA: ordinary PCA treats the 180 columns as unordered,
fPCA treats each index's 12 monthly values as a curve and returns eigen-CURVES, which say WHEN in the
year the variation sits - the question ordinary loadings answer only indirectly.

Usage: python -m treespec.stage2_ordination --out output/pilot/stage2
"""
import argparse, os
import numpy as np, pandas as pd

from treespec import features, spectempfeat, store
from treespec.pilotlib import (plt_, titled, crown_meta, attach_store, monthly_cube, impute,
                               save_json, log, C1, C2, C3, C4, INK2, INK3, GRID, MONTHS, ALL_FEATS)

CAT_FACTORS = ["functional_type", "genus", "sp_list", "district", "size_class", "tier"]
CON_FACTORS = ["area_m2", "max_height", "cx", "cy", "n_obs"]


# ------------------------------------------------------------------------------------------------
# association statistics
# ------------------------------------------------------------------------------------------------
def eta2(scores, g):
    """Between-group share of variance of each PC, for a categorical factor."""
    g = pd.Series(g).astype(str).values
    ok = g != "nan"
    s = scores[ok]; g = g[ok]
    out = []
    gt = s.mean(0)
    sst = ((s - gt) ** 2).sum(0)
    ssb = np.zeros(s.shape[1])
    for lev in np.unique(g):
        m = g == lev
        ssb += m.sum() * (s[m].mean(0) - gt) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(sst > 0, ssb / sst, np.nan)
    return out


def r2_cont(scores, v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    s = scores[ok]; v = v[ok]
    if len(v) < 10:
        return np.full(scores.shape[1], np.nan)
    vz = (v - v.mean()) / (v.std() + 1e-12)
    sz = (s - s.mean(0)) / (s.std(0) + 1e-12)
    r = (sz * vz[:, None]).mean(0)
    return r ** 2


def association_table(scores, df, cats, cons, evr):
    rows = []
    for f in cats:
        if f in df.columns:
            rows.append(pd.Series(eta2(scores, df[f].values), name=f))
    for f in cons:
        if f in df.columns:
            rows.append(pd.Series(r2_cont(scores, df[f].values), name=f))
    t = pd.DataFrame(rows)
    t.columns = [f"PC{i+1}" for i in range(scores.shape[1])]
    t.loc["_variance_explained"] = evr[:scores.shape[1]]
    return t


# ------------------------------------------------------------------------------------------------
# PCA and functional PCA
# ------------------------------------------------------------------------------------------------
def pca_fit(X, n=10):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    Z = StandardScaler().fit_transform(impute(X))
    p = PCA(n_components=n, random_state=0).fit(Z)
    return p.transform(Z), p


def fpca(cube, feats, n=4):
    """Eigen-curves per signal: PCA over the 12 monthly values of one index, so a loading is a curve
    in calendar time and can be read as 'variation concentrated in late winter'."""
    from sklearn.decomposition import PCA
    out = {}
    for j, f in enumerate(feats):
        M = impute(cube[:, :, j])
        M = M - M.mean(0)
        p = PCA(n_components=min(n, 12), random_state=0).fit(M)
        out[f] = dict(scores=p.transform(M), curves=p.components_, evr=p.explained_variance_ratio_)
    return out


# ------------------------------------------------------------------------------------------------
# figures
# ------------------------------------------------------------------------------------------------
def fig_ordination(out, scores, df, evr, name, panels):
    plt = plt_()
    ncol = 4; nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 3.1 * nrow), squeeze=False)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(scores), size=min(25000, len(scores)), replace=False)
    for k, (col, kind, title) in enumerate(panels):
        ax = axes[k // ncol][k % ncol]
        if col not in df.columns:
            ax.axis("off"); continue
        v = df[col].values[sub]
        s = scores[sub]
        if kind == "cat":
            vs = pd.Series(v).astype(str)
            top = vs.value_counts().head(8).index.tolist()
            cmap = plt.get_cmap("tab10")
            ax.scatter(s[~vs.isin(top).values, 0], s[~vs.isin(top).values, 1], s=1.2, c="#d8d8d4", alpha=0.5, lw=0)
            for i, lev in enumerate(top):
                m = (vs == lev).values
                ax.scatter(s[m, 0], s[m, 1], s=1.6, color=cmap(i % 10), alpha=0.65, lw=0,
                           label=str(lev)[:22])
            ax.legend(markerscale=5, fontsize=6.2, loc="best", ncols=1)
        else:
            vv = pd.to_numeric(pd.Series(v), errors="coerce").values
            q = np.nanpercentile(vv, [2, 98])
            sc = ax.scatter(s[:, 0], s[:, 1], s=1.3, c=np.clip(vv, *q), cmap="viridis", alpha=0.6, lw=0)
            plt.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel(f"PC1 ({evr[0]*100:.0f}%)"); ax.set_ylabel(f"PC2 ({evr[1]*100:.0f}%)")
        # clip to the bulk of the cloud: a handful of extreme crowns otherwise compress every panel
        ax.set_xlim(*np.nanpercentile(scores[:, 0], [0.2, 99.8]))
        ax.set_ylim(*np.nanpercentile(scores[:, 1], [0.2, 99.8]))
    for k in range(len(panels), nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    titled(fig, f"Stage 2 — ordination {name}",
           "same PCA in every panel; only the colouring changes, so the panels are directly comparable")
    fig.tight_layout(); fig.savefig(f"{out}/fig2_ordination_{name}.png"); plt.close(fig)


def fig_assoc(out, tabs):
    plt = plt_()
    fig, axes = plt.subplots(1, len(tabs), figsize=(4.6 * len(tabs), 4.4), squeeze=False)
    for k, (name, t) in enumerate(tabs.items()):
        ax = axes[0][k]
        m = t.drop(index="_variance_explained").iloc[:, :6]
        im = ax.imshow(m.values.astype(float), cmap="magma_r", vmin=0, vmax=min(1.0, np.nanmax(m.values) or 1))
        ax.set_xticks(range(m.shape[1])); ax.set_xticklabels(m.columns, fontsize=7.5)
        ax.set_yticks(range(m.shape[0])); ax.set_yticklabels(m.index, fontsize=7.5)
        ax.set_title(name, fontsize=9)
        ax.grid(False)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.4,
                            color="white" if v > 0.5 else "#333")
        plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    titled(fig, "Stage 2 — what each ordination axis is associated with",
           "eta$^2$ (categorical) or r$^2$ (continuous) of every factor against each principal component")
    fig.tight_layout(); fig.savefig(f"{out}/fig2_associations.png"); plt.close(fig)


def fig_loadings(out, p, cols, feats):
    """PC loadings reshaped to (signal x month): which bands and which time of year drive each axis."""
    plt = plt_()
    order = {c: i for i, c in enumerate(cols)}
    n = 4
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 3.8))
    for k in range(n):
        L = np.full((len(feats), 12), np.nan)
        for i, f in enumerate(feats):
            for m in range(12):
                c = f"{f}_m{m+1:02d}"
                if c in order:
                    L[i, m] = p.components_[k, order[c]]
        v = np.nanmax(np.abs(L))
        ax = axes[k]
        im = ax.imshow(L, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
        ax.set_xticks(range(12)); ax.set_xticklabels(MONTHS, fontsize=7)
        ax.set_yticks(range(len(feats))); ax.set_yticklabels(feats, fontsize=6.6)
        ax.set_title(f"PC{k+1} ({p.explained_variance_ratio_[k]*100:.1f}%)", fontsize=8.5)
        ax.grid(False)
        plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    titled(fig, "Stage 2 — which spectral bands and which months drive each axis",
           "PC loadings reshaped to signal x calendar month; red = positive, blue = negative")
    fig.tight_layout(); fig.savefig(f"{out}/fig2_loadings.png"); plt.close(fig)


def fig_fpca(out, fp, show=("ndvi", "ndre", "nir", "red_edge", "psri", "brightness")):
    plt = plt_()
    show = [s for s in show if s in fp]
    fig, axes = plt.subplots(1, len(show), figsize=(2.8 * len(show), 3.0), squeeze=False)
    for k, s in enumerate(show):
        ax = axes[0][k]
        for i, c in enumerate(fp[s]["curves"][:3]):
            ax.plot(range(1, 13), c, lw=1.6, color=[C1, C2, C3][i],
                    label=f"fPC{i+1} {fp[s]['evr'][i]*100:.0f}%")
        ax.axhline(0, color=INK3, lw=0.7)
        ax.set_xticks(range(1, 13)); ax.set_xticklabels(MONTHS, fontsize=7)
        ax.set_title(s, fontsize=9); ax.legend(fontsize=6.5)
    titled(fig, "Stage 2 — functional PCA eigen-curves",
           "each curve is a mode of seasonal variation; where it departs from zero is when in the year crowns differ")
    fig.tight_layout(); fig.savefig(f"{out}/fig2_fpca.png"); plt.close(fig)


# ------------------------------------------------------------------------------------------------
def scene_level_table(orders, sample=4000, seed=0):
    """One row per scene: median crown reflectance over a fixed random crown sample. Feeds ordination C."""
    from treespec import paths
    rng = np.random.default_rng(seed)
    rows = []
    for site, prefix in orders:
        p = os.path.join(paths.FEATURES_DIR, f"{features.TS_PREFIX}_{site}_{prefix}.npz")
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=False)
        idx = np.sort(rng.choice(d["lab"].shape[0], size=min(sample, d["lab"].shape[0]), replace=False))
        m = d["mean_all"][idx].astype(np.float32) * features.SR_SCALE
        m[d["n_clear"][idx] < 3] = np.nan
        with np.errstate(all="ignore"):
            med = np.nanmedian(m, axis=0)
        for s in range(med.shape[0]):
            if not np.isfinite(med[s]).all():
                continue
            r = dict(site=site, order=prefix, date=str(d["dates"][s]), sat=str(d["sat"][s]),
                     year=int(str(d["dates"][s])[:4]), month=int(str(d["dates"][s])[4:6]))
            r.update({b: float(med[s, i]) for i, b in enumerate(features.BANDS)})
            rows.append(r)
        del d
    return pd.DataFrame(rows)


def main():
    from treespec import paths
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="output/pilot/stage2")
    p.add_argument("--years", default="2021,2022,2023,2024")
    p.add_argument("--base_year", type=int, default=2023)
    p.add_argument("--min_n", type=int, default=300)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    years = [int(y) for y in a.years.split(",")]

    log("crown table (base year)")
    meta = crown_meta(min_n=a.min_n)
    df, cols = attach_store(meta, "crown", (a.base_year,))
    log(f"{len(df)} crowns, {df.sp_list.nunique()} species, NaN frac {np.isnan(df[cols].values).mean():.3f}")

    log("engineered spectral-temporal features")
    st_names, interp = spectempfeat.build(df)
    cube = monthly_cube(df)
    per_year = {}
    for y in years:
        try:
            laby, Xy, colsy, _ = store.load("crown", y)
        except FileNotFoundError:
            continue
        lab2row = {int(l): i for i, l in enumerate(laby)}
        rows = np.array([lab2row.get(int(l), -1) for l in df["lab"].values])
        M = np.full((len(df), 12), np.nan, np.float32)
        cidx = [colsy.index(f"ndvi_m{m:02d}") for m in range(1, 13)]
        ok = rows >= 0
        M[ok] = Xy[rows[ok]][:, cidx]
        per_year[y] = M
    ia = spectempfeat.interannual(df, per_year)
    st_names += ia
    for k, v in spectempfeat.INTERANNUAL.items():
        interp = pd.concat([interp, pd.DataFrame([dict(feature=k, signal="ndvi", statistic="interannual",
                                                       interpretation=v)])], ignore_index=True)
    interp.to_csv(f"{a.out}/feature_table.csv", index=False)
    log(f"{len(st_names)} interpretable features, interpretation table written")

    log("ordination A: crown level")
    sA, pA = pca_fit(df[cols].values, n=10)
    tabA = association_table(sA, df, CAT_FACTORS, CON_FACTORS, pA.explained_variance_ratio_)
    fig_ordination(a.out, sA, df, pA.explained_variance_ratio_, "A_crown", [
        ("functional_type", "cat", "functional type"), ("genus", "cat", "genus"),
        ("sp_list", "cat", "species (8 most common)"), ("district", "cat", "district / location"),
        ("area_m2", "con", "crown area (m$^2$)"), ("max_height", "con", "crown height (m)"),
        ("n_obs", "con", "clear observations"), ("tier", "cat", "label-confidence tier")])
    fig_loadings(a.out, pA, cols, ALL_FEATS)
    log("functional PCA")
    fp = fpca(cube, ALL_FEATS)
    fig_fpca(a.out, fp)
    fp_assoc = {}
    for s, r in fp.items():
        fp_assoc[s] = dict(evr=r["evr"][:3].tolist(),
                           eta2_functional_type=eta2(r["scores"][:, :3], df["functional_type"].values).tolist(),
                           eta2_genus=eta2(r["scores"][:, :3], df["genus"].values).tolist(),
                           curves=r["curves"][:3].tolist())

    log("ordination B: crown-year level")
    rowsB, meta_rows = [], []
    for y in years:
        try:
            lab, X, colsy, nobs = store.load("crown", y)
        except FileNotFoundError:
            continue
        keep = np.isin(lab, df["lab"].values) & (nobs >= 10)
        if keep.sum() < 100:
            continue
        rowsB.append(X[keep])
        mm = df.set_index("lab").loc[lab[keep], ["sp_list", "genus", "functional_type", "district", "area_m2", "max_height"]].reset_index()
        mm["year"] = y; mm["n_obs"] = nobs[keep]
        meta_rows.append(mm)
    tabB = None
    if rowsB:
        XB = np.vstack(rowsB); dfB = pd.concat(meta_rows, ignore_index=True)
        sB, pB = pca_fit(XB, n=8)
        tabB = association_table(sB, dfB, ["functional_type", "genus", "district", "year"],
                                 ["area_m2", "max_height", "n_obs"], pB.explained_variance_ratio_)
        fig_ordination(a.out, sB, dfB, pB.explained_variance_ratio_, "B_crownyear", [
            ("year", "cat", "year"), ("functional_type", "cat", "functional type"),
            ("genus", "cat", "genus"), ("district", "cat", "district")])
        dfB[["lab", "year"]].to_csv(f"{a.out}/ordinationB_rows.csv", index=False)
        log(f"  {len(dfB)} crown-year rows over {dfB.year.nunique()} years")

    log("ordination C: scene level")
    orders = [tuple(o.split("/")) for o in ",".join(f"{s}/{x}" for s, x in paths.CANBERRA_ORDERS).split(",")]
    sc = scene_level_table(orders)
    tabC = None
    if len(sc) > 20:
        sC, pC = pca_fit(sc[list(features.BANDS)].values, n=6)
        tabC = association_table(sC, sc, ["sat", "year", "month", "site"], [], pC.explained_variance_ratio_)
        fig_ordination(a.out, sC, sc.assign(month_c=sc["month"].astype(str)),
                       pC.explained_variance_ratio_, "C_scene", [
            ("month_c", "cat", "calendar month"), ("year", "cat", "year"),
            ("sat", "cat", "satellite (8 most frequent)"), ("site", "cat", "order / site")])
        sc.to_csv(f"{a.out}/scene_table.csv", index=False)

    tabs = {"A crown": tabA}
    if tabB is not None: tabs["B crown-year"] = tabB
    if tabC is not None: tabs["C scene"] = tabC
    fig_assoc(a.out, tabs)
    for n, t in tabs.items():
        t.to_csv(f"{a.out}/assoc_{n.split()[0]}.csv")

    df[["lab", "sp_list", "genus", "functional_type", "district", "area_m2", "max_height"] + st_names +
       [f"pc{i+1}" for i in range(0)]].assign(**{f"PC{i+1}": sA[:, i] for i in range(6)}
                                              ).to_csv(f"{a.out}/crown_features_scores.csv", index=False)
    save_json(f"{a.out}/summary.json", dict(
        n_crowns=int(len(df)), n_species=int(df.sp_list.nunique()), n_features=len(st_names),
        pcaA_evr=pA.explained_variance_ratio_.tolist(),
        assocA={k: tabA.loc[k].tolist() for k in tabA.index},
        assocB=None if tabB is None else {k: tabB.loc[k].tolist() for k in tabB.index},
        assocC=None if tabC is None else {k: tabC.loc[k].tolist() for k in tabC.index},
        fpca=fp_assoc))
    log("stage 2 done")


if __name__ == "__main__":
    main()
