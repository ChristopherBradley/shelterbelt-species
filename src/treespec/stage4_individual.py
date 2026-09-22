"""Pilot stage 4 - is there a persistent individual spectral phenotype?

The question, stated exactly: after accounting for species, season and tree size, are some trees
PERSISTENTLY spectrally different from other individuals of the same species?

Data layout. One observation is (crown c, year t, month m) for each signal s - i.e. the per-year
monthly composites from treespec.store, which is the same quantity stage 3 classifies, just not
averaged over years.

Expected trajectory (the parsimonious model the pilot asks to start from), fitted per signal by
alternating projections rather than a dense dummy design, because species x month alone is 43 x 12
columns and crowns number ~10^5:

    y[c,t,m] = mu + species(c) x month(m)  +  year(t) x month(m)  +  size_class(c) x month(m)  +  r

Nothing spatial and nothing climatic enters the mean model - deliberately, so that spatial structure
stays visible in the residual where it can be measured instead of being silently absorbed.

Variance partition of the residual r, by method of moments on group means:

    sigma2_crown        variation between crowns of the same species that REPEATS across years
                        -> this is the individual phenotype
    sigma2_crown_year   crown deviations specific to one year (weather, a pruning event, a bad
                        acquisition set) - individual but not persistent
    sigma2_resid        month-to-month variation within a crown-year

    ICC_individual = sigma2_crown / (sigma2_crown + sigma2_crown_year + sigma2_resid)

Three controls, without which a positive ICC means nothing:

  RING CONTROL     the same decomposition run on the EXTERIOR RING of each crown (background, with
                   neighbouring crowns masked). A crown sitting on a bright roof or a lawn is
                   persistently different for reasons that are not its canopy; if the ring repeats
                   as strongly as the crown, the "phenotype" is location, not tree.
  SIZE/PURITY      ICC recomputed within crown-size class - a mixed-pixel artefact would concentrate
                   in small crowns.
  SPATIAL          how much of the persistent crown component is actually shared within a 1 km block
                   (i.e. is it individual, or is it neighbourhood?).

Also reports cross-year correlations of the crown-level deviation directly, which is the same claim
without a variance-component model behind it.

Usage: python -m treespec.stage4_individual --out output/pilot/stage4
"""
import argparse, os, time
import numpy as np, pandas as pd

from treespec import store
from treespec.pilotlib import (plt_, titled, crown_meta, save_json, log, C1, C2, C3, C4,
                               INK2, INK3, MONTHS, ALL_FEATS)

SIGNALS = ALL_FEATS


# ------------------------------------------------------------------------------------------------
# long-format cube: (crown, year, month) x signal
# ------------------------------------------------------------------------------------------------
def build_panel(meta, years, geometry="crown", min_obs=10):
    """Returns (rows, Y) where rows is a DataFrame of (lab, year) and Y is (N, 12, S)."""
    frames, blocks = [], []
    for y in years:
        try:
            lab, X, cols, nobs = store.load(geometry, y)
        except FileNotFoundError:
            log(f"  {geometry} {y}: not in store"); continue
        keep = np.isin(lab, meta["lab"].values) & (nobs >= min_obs)
        if keep.sum() < 100:
            log(f"  {geometry} {y}: only {keep.sum()} crowns with >= {min_obs} obs"); continue
        idx = {c: i for i, c in enumerate(cols)}
        Xk = X[keep]                       # subset ONCE: doing it inside the 180-column loop copied
        cube = np.full((Xk.shape[0], 12, len(SIGNALS)), np.nan, np.float32)   # the whole matrix 180x
        for j, s in enumerate(SIGNALS):
            for m in range(12):
                c = f"{s}_m{m+1:02d}"
                if c in idx:
                    cube[:, m, j] = Xk[:, idx[c]]
        frames.append(pd.DataFrame(dict(lab=lab[keep], year=y, n_obs=nobs[keep])))
        blocks.append(cube)
        log(f"  {geometry} {y}: {keep.sum()} crowns")
    if not frames:
        return None, None
    rows = pd.concat(frames, ignore_index=True)
    return rows, np.concatenate(blocks, 0)


# ------------------------------------------------------------------------------------------------
# fixed-effect removal by alternating projections
# ------------------------------------------------------------------------------------------------
def _indicator(code, n):
    """Sparse (n_groups x N) 0/1 matrix. Group sums are then one sparse matmul, which is ~50x faster
    than np.add.at on arrays of this size (the panel is ~5x10^8 elements once months and signals are
    counted, and np.add.at does not vectorise)."""
    from scipy import sparse
    N = len(code)
    return sparse.csr_matrix((np.ones(N, np.float32), (code, np.arange(N))), shape=(n, N))


def _group_sum_count(R2, ok2, G):
    """R2, ok2: (N, F) flattened; G: sparse indicator. Returns (sums, counts) as (n_groups, F)."""
    return G @ R2, G @ ok2


def demean(Y, groups, n_iter=8):
    """Sweep out several crossed categorical effects from Y (N, 12, S), each effect being
    'group x calendar month'. Alternating projections converge fast for near-balanced designs and
    avoid building a dummy matrix with tens of thousands of columns."""
    N = Y.shape[0]
    F = Y.shape[1] * Y.shape[2]
    R = Y.reshape(N, F).astype(np.float32).copy()
    Gs = []
    for g in groups:
        u, c = np.unique(pd.Series(g).astype(str).values, return_inverse=True)
        Gs.append((_indicator(c, len(u)), c))
    with np.errstate(invalid="ignore"):
        grand = np.nanmean(R, axis=0, keepdims=True)
    R = R - grand
    for _ in range(n_iter):
        for G, c in Gs:
            ok = np.isfinite(R)
            S, C = _group_sum_count(np.where(ok, R, 0.0).astype(np.float32), ok.astype(np.float32), G)
            with np.errstate(invalid="ignore"):
                M = np.where(C > 0, S / np.maximum(C, 1), 0.0).astype(np.float32)
            R -= M[c]
    return R.reshape(Y.shape).astype(np.float32), grand.reshape((1,) + Y.shape[1:])


def group_means(R, code, n):
    """NaN-aware mean of R (N, ...) within each group, plus the per-group count."""
    shape = R.shape[1:]
    R2 = R.reshape(len(R), -1)
    ok = np.isfinite(R2)
    G = _indicator(code, n)
    S, C = _group_sum_count(np.where(ok, R2, 0.0).astype(np.float32), ok.astype(np.float32), G)
    with np.errstate(invalid="ignore"):
        M = np.where(C > 0, S / np.maximum(C, 1), np.nan)
    return M.reshape((n,) + shape), C.reshape((n,) + shape)


# ------------------------------------------------------------------------------------------------
# variance components
# ------------------------------------------------------------------------------------------------
def variance_components(R, lab_code, n_crowns, cy_code, n_cy):
    """Two-level nested decomposition of residual R (N, 12, S) with N = crown-years.

    Level structure: month within crown-year within crown.
      sigma2_resid  = mean within-crown-year variance over months
      sigma2_cy     = variance of crown-year means, minus sampling noise sigma2_resid/n_months
      sigma2_crown  = variance of crown means, minus sampling noise sigma2_cy/n_years

    Negative estimates are clipped at 0 and reported, because clipping silently would hide the case
    where there is simply no individual component.
    """
    # within crown-year variance over the 12 months
    with np.errstate(invalid="ignore"):
        cy_month_mean = np.nanmean(R, axis=1)                    # (N, S) crown-year mean over months
        within = np.nanvar(R, axis=1)                            # (N, S)
        n_month = np.isfinite(R).sum(1)                          # (N, S)
    s2_resid = np.nanmean(np.where(n_month >= 3, within, np.nan), axis=0)          # (S,)
    nbar_month = np.nanmean(np.where(n_month >= 3, n_month, np.nan), axis=0)

    # crown-year means -> crown means
    cmean, ccnt = group_means(cy_month_mean, lab_code, n_crowns)                    # (n_crowns, S)
    G = _indicator(lab_code, n_crowns)
    with np.errstate(invalid="ignore"):
        dev = cy_month_mean - cmean[lab_code]
        ok = np.isfinite(dev)
        ssw, cw = _group_sum_count(np.where(ok, dev ** 2, 0.0).astype(np.float32), ok.astype(np.float32), G)
        multi = cw > 1
        s2_cy_raw = np.nansum(np.where(multi, ssw, np.nan), 0) / np.maximum(np.nansum(np.where(multi, cw - 1, np.nan), 0), 1)
    s2_cy = np.maximum(s2_cy_raw - s2_resid / np.maximum(nbar_month, 1), 0.0)
    nbar_year = np.nanmean(np.where(ccnt > 0, ccnt, np.nan), axis=0)
    with np.errstate(invalid="ignore"):
        var_cmean = np.nanvar(np.where(ccnt >= 2, cmean, np.nan), axis=0)
    s2_crown = np.maximum(var_cmean - s2_cy_raw / np.maximum(nbar_year, 1), 0.0)
    tot = s2_crown + s2_cy + s2_resid
    with np.errstate(invalid="ignore"):
        icc = np.where(tot > 0, s2_crown / tot, np.nan)
    return dict(s2_crown=s2_crown, s2_crown_year=s2_cy, s2_resid=s2_resid, icc=icc,
                s2_crown_raw=var_cmean, s2_cy_raw=s2_cy_raw,
                nbar_year=nbar_year, nbar_month=nbar_month,
                crown_mean=cmean, crown_n_years=ccnt)


def cross_year_corr(cy_month_mean, rows, n_crowns, lab_code):
    """Pearson r between the crown deviation in year t and in year t' - the claim with no model."""
    out = {}
    yrs = sorted(rows["year"].unique())
    for i, y1 in enumerate(yrs):
        for y2 in yrs[i + 1:]:
            a = np.full((n_crowns, cy_month_mean.shape[1]), np.nan, np.float32)
            b = np.full_like(a, np.nan)
            m1 = (rows["year"] == y1).values; m2 = (rows["year"] == y2).values
            a[lab_code[m1]] = cy_month_mean[m1]; b[lab_code[m2]] = cy_month_mean[m2]
            ok = np.isfinite(a) & np.isfinite(b)
            r = []
            for s in range(a.shape[1]):
                k = ok[:, s]
                r.append(float(np.corrcoef(a[k, s], b[k, s])[0, 1]) if k.sum() > 50 else np.nan)
            out[f"{y1}_vs_{y2}"] = dict(r=r, n=int(ok[:, 0].sum()))
    return out


# ------------------------------------------------------------------------------------------------
# figures
# ------------------------------------------------------------------------------------------------
PANEL_NICE = {"crown": "whole crown", "interior": "crown core", "ring": "background ring",
              "crown_minus_ring": "crown \u2212 ring (canopy only)"}
PANEL_COLOUR = {"crown": C1, "interior": C4, "ring": C3, "crown_minus_ring": C2}


def fig_icc(out, vcs, cross, signals=SIGNALS):
    """ICC per signal for every panel, the variance partition of the whole crown, and the raw
    cross-year correlations. The ring panel is the control that decides how the crown panel reads."""
    plt = plt_()
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    order = [g for g in ("interior", "crown", "ring", "crown_minus_ring") if g in vcs]
    x = np.arange(len(signals)); w = 0.8 / max(len(order), 1)
    for j, g in enumerate(order):
        ax[0].bar(x + j * w - 0.4 + w / 2, vcs[g]["icc"], w, color=PANEL_COLOUR[g], label=PANEL_NICE[g])
    ax[0].set_xticks(x); ax[0].set_xticklabels(signals, rotation=90, fontsize=6.6)
    ax[0].set_ylabel("ICC — persistent individual share of residual variance")
    ax[0].set_title("individual repeatability by extraction footprint"); ax[0].legend(fontsize=7)
    vc = vcs["crown"]
    comp = np.c_[vc["s2_crown"], vc["s2_crown_year"], vc["s2_resid"]]
    comp = comp / np.maximum(comp.sum(1, keepdims=True), 1e-12)
    bot = np.zeros(len(signals))
    for j, (n, c) in enumerate([("crown (persistent)", C1), ("crown x year", C2), ("month residual", "#cfcfc9")]):
        ax[1].bar(x, comp[:, j], 0.8, bottom=bot, color=c, label=n); bot += comp[:, j]
    ax[1].set_xticks(x); ax[1].set_xticklabels(signals, rotation=90, fontsize=6.6)
    ax[1].set_ylabel("share of residual variance")
    ax[1].set_title("whole crown: variance partition after\nspecies x month, year x month, size x month")
    ax[1].legend(fontsize=7)
    if cross:
        for key in list(cross):
            ax[2].plot(x, cross[key]["r"], "o-", ms=3, lw=1.1,
                       label=f"{key.replace('_',' ')} (n={cross[key]['n']:,})")
        ax[2].axhline(0, color=INK3, lw=0.7)
        ax[2].set_xticks(x); ax[2].set_xticklabels(signals, rotation=90, fontsize=6.6)
        ax[2].set_ylabel("cross-year correlation of crown deviation")
        ax[2].set_title("does the deviation persist?"); ax[2].legend(fontsize=6.6)
    titled(fig, "Stage 4 — persistent individual spectral phenotype",
           "residual after removing species x month, year x month and crown-size x month. The background "
           "ring shares the crown's neighbourhood, scenes and satellites, so crown \u2212 ring is the "
           "canopy-specific component")
    fig.tight_layout(); fig.savefig(f"{out}/fig4_1_icc.png"); plt.close(fig)


def fig_examples(out, R, rows, meta, sig_i, signal, n_show=6):
    """Residual trajectories of the most and least deviant individuals of one common species."""
    plt = plt_()
    m = meta.set_index("lab")
    sp = m.loc[rows["lab"].values, "sp_list"].values
    top_sp = pd.Series(sp).value_counts().index[0]
    sel = sp == top_sp
    rr = R[sel][:, :, sig_i]; lb = rows["lab"].values[sel]; yr = rows["year"].values[sel]
    with np.errstate(invalid="ignore"):
        lvl = np.nanmean(rr, 1)
    agg = pd.DataFrame(dict(lab=lb, lvl=lvl)).groupby("lab")["lvl"].agg(["mean", "count"])
    agg = agg[agg["count"] >= 2].sort_values("mean")
    if len(agg) < 2 * n_show:
        plt.close("all"); return
    picks = list(agg.index[:n_show]) + list(agg.index[-n_show:])
    fig, axes = plt.subplots(2, n_show, figsize=(2.05 * n_show, 4.4), sharey=True)
    for k, lab in enumerate(picks):
        ax = axes[k // n_show][k % n_show]
        for y in sorted(set(yr)):
            q = (lb == lab) & (yr == y)
            if q.any():
                ax.plot(range(1, 13), rr[q][0], lw=1.2, label=str(y))
        ax.axhline(0, color=INK3, lw=0.8)
        ax.set_xticks([1, 4, 7, 10]); ax.set_xticklabels(["J", "A", "J", "O"], fontsize=7)
        ax.set_title(f"crown {lab}", fontsize=7.5)
        if k == 0:
            ax.legend(fontsize=6, ncols=2)
    axes[0][0].set_ylabel(f"{signal} residual"); axes[1][0].set_ylabel(f"{signal} residual")
    titled(fig, f"Stage 4 — individual residual trajectories, {top_sp.replace('_',' ')}",
           f"top row: the 6 most negative individuals; bottom row: the 6 most positive. "
           f"Lines are different YEARS of the same tree — parallel lines are what persistence looks like")
    fig.tight_layout(); fig.savefig(f"{out}/fig4_2_examples.png"); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="output/pilot/stage4")
    p.add_argument("--years", default="2021,2022,2023,2024")
    p.add_argument("--min_obs", type=int, default=10)
    p.add_argument("--min_n", type=int, default=300)
    p.add_argument("--top_species", type=int, default=0, help="restrict to the N most common species (smoke runs)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    years = [int(y) for y in a.years.split(",")]
    meta = crown_meta(min_n=a.min_n)
    if a.top_species:
        meta = meta[meta["sp_list"].isin(meta["sp_list"].value_counts().head(a.top_species).index)].reset_index(drop=True)
        log(f"smoke run: {a.top_species} most common species, {len(meta)} crowns")

    res = {}
    vc_by_geom = {}
    panels = {}
    for geom in ("crown", "interior", "ring"):
        log(f"panel: {geom}")
        rws, Y = build_panel(meta, years, geom, a.min_obs)
        if rws is not None:
            panels[geom] = (rws, Y)

    # Derived panel: crown minus its own exterior ring, matched on (crown, year, month). The ring is
    # the same neighbourhood, the same scenes and the same satellites as the crown, so subtracting it
    # removes everything that is a property of the PLACE rather than of the tree - which is exactly
    # the confound the pilot names. Whatever individual repeatability survives this is canopy.
    if "crown" in panels and "ring" in panels:
        (rc, Yc), (rr, Yr) = panels["crown"], panels["ring"]
        kc = rc["lab"].astype(str) + "_" + rc["year"].astype(str)
        kr = pd.Series(rr["lab"].astype(str) + "_" + rr["year"].astype(str))
        pos = pd.Series(np.arange(len(kr)), index=kr.values)
        idx = kc.map(pos)
        ok = idx.notna().values
        if ok.sum() > 500:
            panels["crown_minus_ring"] = (rc[ok].reset_index(drop=True),
                                          Yc[ok] - Yr[idx[ok].astype(int).values])
            log(f"panel: crown_minus_ring ({int(ok.sum())} matched crown-years)")

    for geom, (rows, Y) in panels.items():
        mm = meta.set_index("lab")
        rows = rows.copy()
        rows["sp_list"] = mm.loc[rows["lab"].values, "sp_list"].values
        rows["size_class"] = mm.loc[rows["lab"].values, "size_class"].astype(str).values
        rows["district"] = mm.loc[rows["lab"].values, "district"].values
        rows["block_1km"] = mm.loc[rows["lab"].values, "block_1km"].values
        # crowns must appear in >= 2 years or they cannot inform persistence
        nyr = rows.groupby("lab")["year"].transform("nunique")
        keep = (nyr >= 2).values
        rows = rows[keep].reset_index(drop=True); Y = Y[keep]
        log(f"  {geom}: {len(rows)} crown-years, {rows.lab.nunique()} crowns in >= 2 years")
        if len(rows) < 500:
            continue
        var_tot = np.nanvar(Y.reshape(-1, Y.shape[2]), axis=0)
        R, grand = demean(Y, [rows["sp_list"].values, rows["year"].values, rows["size_class"].values])
        var_res = np.nanvar(R.reshape(-1, R.shape[2]), axis=0)
        lab_u, lab_code = np.unique(rows["lab"].values, return_inverse=True)
        cy_u, cy_code = np.unique(rows["lab"].astype(str) + "_" + rows["year"].astype(str), return_inverse=True)
        vc = variance_components(R, lab_code, len(lab_u), cy_code, len(cy_u))
        with np.errstate(invalid="ignore"):
            cy_month_mean = np.nanmean(R, axis=1)
        cross = cross_year_corr(cy_month_mean, rows, len(lab_u), lab_code)
        # how much of the persistent crown component is shared within a 1 km block?
        cm = vc["crown_mean"]
        blk = pd.Series(rows.groupby("lab")["block_1km"].first()).reindex(lab_u).astype(str).values
        bu, bc = np.unique(blk, return_inverse=True)
        bmean, _ = group_means(cm, bc, len(bu))
        with np.errstate(invalid="ignore"):
            share_block = np.nanvar(bmean[bc], axis=0) / np.maximum(np.nanvar(cm, axis=0), 1e-12)
        vc_by_geom[geom] = vc
        res[geom] = dict(
            n_crown_years=int(len(rows)), n_crowns=int(len(lab_u)),
            signals=SIGNALS,
            var_total=var_tot.tolist(), var_after_fixed=var_res.tolist(),
            fixed_effect_share=(1 - var_res / np.maximum(var_tot, 1e-12)).tolist(),
            s2_crown=vc["s2_crown"].tolist(), s2_crown_year=vc["s2_crown_year"].tolist(),
            s2_resid=vc["s2_resid"].tolist(), icc=vc["icc"].tolist(),
            block_share_of_crown_component=share_block.tolist(),
            cross_year_r=cross, mean_years_per_crown=float(np.nanmean(vc["crown_n_years"])))
        # ICC within crown-size class (mixed-pixel check) and the saved per-crown deviation
        if geom in ("crown", "crown_minus_ring"):
            per_size = {}
            for sc in sorted(set(rows["size_class"])):
                q = (rows["size_class"] == sc).values
                if q.sum() < 800:
                    continue
                lu, lc = np.unique(rows["lab"].values[q], return_inverse=True)
                cu, cc = np.unique((rows["lab"].astype(str) + "_" + rows["year"].astype(str)).values[q],
                                   return_inverse=True)
                v = variance_components(R[q], lc, len(lu), cc, len(cu))
                per_size[sc] = dict(n=int(q.sum()), icc=v["icc"].tolist())
            res[f"icc_by_size_class__{geom}"] = per_size
            # How much of the "individual phenotype" is explained by fixed crown GEOMETRY rather than
            # by the tree? A crown's polygon shape, its size, and the fraction of its pixels that are
            # pure canopy are constant across years, so they produce a perfectly persistent deviation
            # that is not biology. This is the one confound the ring control cannot remove.
            gm = meta.set_index("lab").reindex(lab_u)
            geomvars = {"area_m2": gm["area_m2"].values, "max_height": gm["max_height"].values,
                        "knn_d_med": gm["knn_d_med"].values if "knn_d_med" in gm else None,
                        "street_purity": gm["street_purity"].values if "street_purity" in gm else None}
            expl = {}
            for s_i, sg in enumerate(SIGNALS):
                v = vc["crown_mean"][:, s_i]
                row = {}
                for k, x in geomvars.items():
                    if x is None:
                        continue
                    ok2 = np.isfinite(v) & np.isfinite(x.astype(float))
                    if ok2.sum() > 100:
                        row[k] = float(np.corrcoef(v[ok2], x.astype(float)[ok2])[0, 1] ** 2)
                expl[sg] = row
            # joint R2 of a gradient boosting fit of the deviation on the geometry covariates only
            try:
                from sklearn.ensemble import HistGradientBoostingRegressor
                from sklearn.model_selection import cross_val_score
                Xg = np.c_[tuple(x.astype(float) for x in geomvars.values() if x is not None)]
                for sg in ("ndvi", "nir", "brightness"):
                    s_i = SIGNALS.index(sg)
                    v = vc["crown_mean"][:, s_i]
                    ok2 = np.isfinite(v) & np.isfinite(Xg).all(1)
                    if ok2.sum() > 2000:
                        sc_ = cross_val_score(HistGradientBoostingRegressor(max_iter=200, random_state=0),
                                              Xg[ok2], v[ok2], cv=3, scoring="r2")
                        expl.setdefault("_joint_r2_from_geometry", {})[sg] = float(np.mean(sc_))
            except Exception as e:  # noqa: BLE001
                log(f"  geometry-explains fit skipped: {type(e).__name__}: {e}")
            res[f"geometry_explains__{geom}"] = expl
            log(f"  {geom}: deviation explained by fixed crown geometry (joint R2) "
                f"{expl.get('_joint_r2_from_geometry')}")
            suffix = "" if geom == "crown" else "_minus_ring"
            np.savez_compressed(f"{a.out}/crown_deviation{suffix}.npz", lab=lab_u,
                                crown_mean=vc["crown_mean"], n_years=vc["crown_n_years"],
                                signals=np.array(SIGNALS, dtype=object))
        if geom == "crown":
            fig_examples(a.out, R, rows, meta, SIGNALS.index("ndvi"), "NDVI")
        del R, Y
    panels.clear()

    if "crown" in vc_by_geom:
        fig_icc(a.out, vc_by_geom, res["crown"]["cross_year_r"])
    save_json(f"{a.out}/summary.json", res)
    # headline table
    if "crown" in res:
        nan = [np.nan] * len(SIGNALS)
        t = pd.DataFrame(dict(signal=SIGNALS,
                              fixed_share=res["crown"]["fixed_effect_share"],
                              icc_crown=res["crown"]["icc"],
                              icc_core=res.get("interior", {}).get("icc", nan),
                              icc_ring=res.get("ring", {}).get("icc", nan),
                              icc_crown_minus_ring=res.get("crown_minus_ring", {}).get("icc", nan),
                              block_share=res["crown"]["block_share_of_crown_component"]))
        t["icc_excess_over_ring"] = t["icc_crown"] - t["icc_ring"]
        t.sort_values("icc_crown_minus_ring", ascending=False).to_csv(
            f"{a.out}/repeatability_by_signal.csv", index=False)
        log(t.sort_values("icc_crown_minus_ring", ascending=False).to_string(index=False))
    log("stage 4 done")


if __name__ == "__main__":
    main()
