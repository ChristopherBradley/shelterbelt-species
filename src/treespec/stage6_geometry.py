"""Pilot stage 6 - where in and around the crown does the biological information actually live?

The pilot proposes selecting 5-10k crowns and RE-EXTRACTING them at four footprints. Three of those
four already exist for all 118k crowns, because the v2 extraction stored them per scene:

    core        interior pixels whose 4-neighbours are the same crown (purity proxy)
    whole       all crown pixels
    edge        whole minus core, recovered exactly from the stored counts and means
    background  exterior ring 2-3 px out, with every neighbouring LiDAR crown masked
                (plus a vegetated-only variant of the same ring)
    centroid    the single centre pixel

so the comparison is run on the full set rather than a subset, which is strictly better than the
proposed design. What the existing extraction cannot provide is the SPATIAL-JITTER arm - that needs
the imagery re-read at shifted footprints - so this stage also selects and documents the diagnostic
subset for treespec.jitter_extract, and the jitter comparison is folded in when that output exists.

Two comparisons, both paired on exactly the same crowns:
  classification    functional type / native-exotic / genus / species, random and 1 km blocked
  repeatability     the stage-4 individual ICC, per geometry

A strong result is core > whole > edge > background. If background matches the crown, the classifier
is reading the neighbourhood, not the tree.

Usage: python -m treespec.stage6_geometry --out output/pilot/stage6
"""
import argparse, json, os, time
import numpy as np, pandas as pd

from treespec import paths, store
from treespec.pilotlib import (plt_, titled, crown_meta, attach_store, impute, targets, save_json,
                               log, folds, metrics, C1, C2, C3, C4, INK2, INK3)
from treespec.stage3_taxonomy import cv_oof, score_all
from treespec.stage4_individual import build_panel, demean, variance_components

GEOMS = ["interior", "crown", "edge", "ring", "ring_veg", "centroid"]
NICE = {"interior": "crown core", "crown": "whole crown", "edge": "crown edge",
        "ring": "background ring", "ring_veg": "background ring (vegetated only)", "centroid": "centre pixel"}
LEVELS = ["functional_type", "native_exotic", "genus", "species"]


# ------------------------------------------------------------------------------------------------
# diagnostic subset - the deliverable the pilot asks for, with criteria written down
# ------------------------------------------------------------------------------------------------
def select_subset(meta, n_target=8000, seed=0):
    """~5-10k high-information crowns: abundant species across functional groups, several common
    eucalypts, a spread of crown sizes, broad geographic coverage, plus a high-confidence core of
    large, spatially isolated crowns. Deterministic given the seed, and every rule is recorded."""
    rng = np.random.default_rng(seed)
    m = meta.copy()
    rules = []
    picks = []

    def take(sub, n, why):
        if len(sub) == 0:
            return
        k = min(n, len(sub))
        idx = rng.choice(sub.index.values, size=k, replace=False)
        picks.append(pd.Series(idx))
        rules.append(dict(rule=why, pool=int(len(sub)), taken=int(k)))

    # (1) the most abundant species in each functional group
    for ft, n in [("evergreen native", 2200), ("deciduous exotic", 2200), ("conifer", 900)]:
        sub = m[m["functional_type"] == ft]
        top = sub["sp_list"].value_counts().head(8).index
        take(sub[sub["sp_list"].isin(top)], n, f"abundant species, {ft} (top 8 species)")
    # (2) common eucalypts specifically, stratified by species
    euc = m[m["genus"] == "Eucalyptus"]
    for sp in euc["sp_list"].value_counts().head(6).index:
        take(euc[euc["sp_list"] == sp], 250, f"common Eucalyptus: {sp}")
    # (3) crown-size spread
    for sc in m["size_class"].cat.categories:
        take(m[m["size_class"] == sc], 350, f"crown-size class {sc}")
    # (4) geographic spread - every district, and blocks not already represented
    for di in m["district"].dropna().unique():
        take(m[m["district"] == di], 200, f"district {di}")
    # (5) the high-confidence core: large, label tier A, spatially isolated
    core = m[(m["area_m2"] > 150) & (m.get("tier", pd.Series("B", index=m.index)) == "A")]
    if "knn_d_med" in m.columns:
        core = core[core["knn_d_med"] > 12]
    take(core, 1500, "high-confidence core: area > 150 m2, label tier A, nearest neighbour > 12 m")

    sel = pd.Index(np.unique(np.concatenate([p.values for p in picks]))) if picks else pd.Index([])
    out = m.loc[sel].copy()
    if len(out) > n_target:
        out = out.sample(n_target, random_state=seed)
    out["selection_seed"] = seed
    return out, pd.DataFrame(rules)


def write_subset_gpkg(sub, path):
    import geopandas as gpd
    g = gpd.read_file(os.path.join(paths.CROWNS_DIR, "singles_2020_32755.gpkg"))
    g = g[g["lab"].isin(sub["lab"])].merge(
        sub[["lab", "sp_list", "genus", "functional_type", "district", "size_class", "area_m2",
             "max_height"]].assign(size_class=lambda d: d["size_class"].astype(str)),
        on="lab", how="left", suffixes=("", "_sel"))
    g.to_file(path, driver="GPKG")
    log(f"wrote {path} ({len(g)} crowns)")


# ------------------------------------------------------------------------------------------------
def fig_geometry(out, cls_tab, icc_tab):
    plt = plt_()
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for k, (scheme, axx) in enumerate([("random", ax[0]), ("block1km", ax[1])]):
        t = cls_tab[cls_tab["scheme"] == scheme].pivot(index="geometry", columns="level", values="balanced_acc")
        t = t.reindex([g for g in GEOMS if g in t.index])
        x = np.arange(len(t)); w = 0.8 / max(len(t.columns), 1)
        for j, c in enumerate(t.columns):
            axx.bar(x + j * w - 0.4 + w / 2, t[c].values, w, label=c)
        axx.set_xticks(x); axx.set_xticklabels([NICE.get(i, i) for i in t.index], rotation=25, fontsize=7)
        axx.set_ylabel("balanced accuracy"); axx.set_title(f"classification — {scheme}")
        if k == 0:
            axx.legend(fontsize=7)
    if icc_tab is not None and len(icc_tab):
        t = icc_tab.set_index("geometry")
        t = t.reindex([g for g in GEOMS if g in t.index])
        x = np.arange(len(t))
        for j, c in enumerate([c for c in ("ndvi", "nir", "brightness") if c in t.columns]):
            ax[2].bar(x + j * 0.26 - 0.26, t[c].values, 0.26, label=c)
        ax[2].set_xticks(x); ax[2].set_xticklabels([NICE.get(i, i) for i in t.index], rotation=25, fontsize=7)
        ax[2].set_ylabel("individual ICC (stage 4)"); ax[2].set_title("persistent individual signal")
        ax[2].legend(fontsize=7)
    else:
        ax[2].axis("off")
    titled(fig, "Stage 6 — crown core vs whole crown vs edge vs background",
           "paired on identical crowns; background is the exterior ring with all neighbouring LiDAR crowns masked")
    fig.tight_layout(); fig.savefig(f"{out}/fig6_1_geometry.png"); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="output/pilot/stage6")
    p.add_argument("--year", type=int, default=2023)
    p.add_argument("--years_rep", default="2021,2022,2023,2024")
    p.add_argument("--min_n", type=int, default=300)
    p.add_argument("--geoms", default=",".join(GEOMS))
    p.add_argument("--levels", default=",".join(LEVELS))
    p.add_argument("--schemes", default="random,block1km")
    p.add_argument("--n_subset", type=int, default=8000)
    a = p.parse_args()
    os.makedirs(f"{a.out}/cells", exist_ok=True)
    geoms = [g for g in a.geoms.split(",")]

    meta = crown_meta(min_n=a.min_n)

    # ---- diagnostic subset (independent of the modelling below) --------------------------------
    sub, rules = select_subset(meta, a.n_subset)
    sub.drop(columns=[c for c in ("geometry",) if c in sub.columns]).assign(
        size_class=lambda d: d["size_class"].astype(str)).to_csv(f"{a.out}/diagnostic_subset.csv", index=False)
    rules.to_csv(f"{a.out}/diagnostic_subset_rules.csv", index=False)
    try:
        write_subset_gpkg(sub, f"{a.out}/diagnostic_subset.gpkg")
    except Exception as e:
        log(f"gpkg write failed: {type(e).__name__}: {e}")
    log(f"diagnostic subset: {len(sub)} crowns, {sub.sp_list.nunique()} species, "
        f"{sub.district.nunique()} districts, size classes {sub.size_class.value_counts().to_dict()}")

    # ---- paired crown set across geometries -----------------------------------------------------
    tabs = {}
    for g in geoms:
        try:
            d, cols = attach_store(meta, g, (a.year,))
        except FileNotFoundError:
            log(f"  {g}: not in store, skipped"); continue
        tabs[g] = (d, cols)
        log(f"  {g}: {len(d)} crowns, NaN frac {np.isnan(d[cols].values).mean():.3f}")
    if not tabs:
        log("no geometries available"); return
    common = set.intersection(*[set(d["lab"]) for d, _ in tabs.values()])
    log(f"paired crown set across {len(tabs)} geometries: {len(common)}")
    for g in tabs:
        d, c = tabs[g]
        tabs[g] = (d[d["lab"].isin(common)].sort_values("lab").reset_index(drop=True), c)

    base = tabs[geoms[0]][0]
    tg = targets(base)
    rows = []
    for level in a.levels.split(","):
        t = tg[level]; y, labels = t[0], t[1]
        keep = t[2] if len(t) > 2 else np.ones(len(base), bool)
        n_cls = len(labels)
        for g, (d, cols) in tabs.items():
            X = impute(d[cols].values)[keep]
            for scheme in a.schemes.split(","):
                tag = f"{level}__{g}__{scheme}"
                f = f"{a.out}/cells/{tag}.json"
                if os.path.exists(f):
                    r = json.load(open(f))
                else:
                    t0 = time.time()
                    P, scored, _ = cv_oof("xgb", X, y[keep], d[keep].reset_index(drop=True), scheme, n_cls)
                    r = score_all(y[keep], P, scored, n_cls, labels.tolist())
                    if r is None:
                        continue
                    r["minutes"] = round((time.time() - t0) / 60, 2)
                    json.dump(r, open(f, "w"), indent=2)
                    np.savez_compressed(f"{a.out}/cells/oof_{tag}.npz", lab=d["lab"].values[keep],
                                        y=y[keep], P=P, scored=scored)
                rows.append(dict(level=level, geometry=g, scheme=scheme,
                                 balanced_acc=r["balanced_acc"], macro_f1=r["macro_f1"], oa=r["oa"]))
                log(f"  {tag}: BA {r['balanced_acc']:.3f}")
    cls_tab = pd.DataFrame(rows)
    cls_tab.to_csv(f"{a.out}/classification_by_geometry.csv", index=False)

    # ---- repeatability per geometry (stage-4 machinery) -----------------------------------------
    from treespec.pilotlib import ALL_FEATS
    years = [int(y) for y in a.years_rep.split(",")]
    icc_rows = []
    for g in geoms:
        pf = f"{a.out}/cells/icc_{g}.json"
        if os.path.exists(pf):
            icc_rows.append(json.load(open(pf))); continue
        rws, Y = build_panel(meta, years, g, 10)
        if rws is None:
            continue
        mm = meta.set_index("lab")
        rws["sp_list"] = mm.loc[rws["lab"].values, "sp_list"].values
        rws["size_class"] = mm.loc[rws["lab"].values, "size_class"].astype(str).values
        nyr = rws.groupby("lab")["year"].transform("nunique")
        k = (nyr >= 2).values
        rws = rws[k].reset_index(drop=True); Y = Y[k]
        if len(rws) < 500:
            continue
        R, _ = demean(Y, [rws["sp_list"].values, rws["year"].values, rws["size_class"].values])
        lu, lc = np.unique(rws["lab"].values, return_inverse=True)
        cu, cc = np.unique(rws["lab"].astype(str) + "_" + rws["year"].astype(str), return_inverse=True)
        vc = variance_components(R, lc, len(lu), cc, len(cu))
        row = dict(geometry=g, n_crowns=int(len(lu)), n_crown_years=int(len(rws)))
        row.update({s: float(v) for s, v in zip(ALL_FEATS, vc["icc"])})
        json.dump(row, open(pf, "w"), indent=2)
        icc_rows.append(row)
        log(f"  ICC {g}: ndvi {row.get('ndvi', float('nan')):.3f} nir {row.get('nir', float('nan')):.3f}")
        del R, Y
    icc_tab = pd.DataFrame(icc_rows) if icc_rows else None
    if icc_tab is not None:
        icc_tab.to_csv(f"{a.out}/repeatability_by_geometry.csv", index=False)

    fig_geometry(a.out, cls_tab, icc_tab)

    jit = f"{a.out}/../stage6_jitter/jitter_results.json"
    save_json(f"{a.out}/summary.json", dict(
        n_paired_crowns=len(common), geometries=list(tabs), levels=a.levels.split(","),
        diagnostic_subset=dict(n=int(len(sub)), n_species=int(sub.sp_list.nunique()),
                               n_districts=int(sub.district.nunique()),
                               size_classes=sub.size_class.astype(str).value_counts().to_dict(),
                               file="diagnostic_subset.gpkg"),
        classification=cls_tab.to_dict("records"),
        repeatability=None if icc_tab is None else icc_tab.to_dict("records"),
        jitter=json.load(open(jit)) if os.path.exists(jit) else "not run"))
    log("stage 6 done")


if __name__ == "__main__":
    main()
