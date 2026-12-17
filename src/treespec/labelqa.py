"""Label-reliability scoring for the ACT tree register labels.

The register carries no survey-date, surveyor or verification field, so reliability has to be
inferred from the structure of the labelling itself. The concern raised in the project email chain
is that some stems were identified by a botanist while others were recorded by calling every tree
along a street the species that was planted there.

We cannot recover which is which. What we *can* measure is how far each label is determined by
location rather than by the individual tree, and that is what matters here: a label that is
predictable from position inflates any accuracy figure without testing the imagery, whether the
cause is careless survey or genuinely uniform planting.

Per crown this module computes:
    n_reg          register stems inside the crown
    n_bot          distinct botanical names inside the crown (see note below)
    bot_purity     share of those stems carrying the majority botanical name
    run_n          size of the connected component of same-species crowns linked within 30 m
    run_linearity  second/first principal eigenvalue of that component (~0 a street row, ~1 a stand)
    run_len        extent of the component in metres along its principal axis
    street_n       crowns sharing the crown's LOCATION value
    street_purity  share of those carrying the same species
    knn_purity     share of the 12 nearest crowns with the same species
    knn_d_med      median distance (m) to those neighbours
    tier           A / B / C label-confidence tier (see `assign_tier`)

Two caveats on the ambiguity columns. The crown layer is `..._sppID_singles`, already filtered
upstream to crowns matched to a single species, so `n_bot > 1` is near-empty by construction and is
reported only for completeness. And LOCATION is not a street segment — it names whole arterial
verges and parks — so `street_*` describes a coarse management unit, while `run_*` is the spatial
statistic that actually captures a planted row.

Run:  python -m treespec.labelqa            (writes crowns/singles_2020_labelqa.csv)
"""
import os
import sys
import time

import numpy as np
import pandas as pd

from treespec import paths

OUT_NAME = "singles_2020_labelqa.csv"
K_NN = 12


def log(*a):
    print(*a, flush=True)


def register_detail():
    """Re-join the register points to crowns keeping the full name distribution per crown."""
    import geopandas as gpd

    cache = os.path.join(paths.CROWNS_DIR, "singles_2020_regdetail.csv")
    if os.path.exists(cache):
        log(f"using cached {cache}")
        return pd.read_csv(cache)
    t0 = time.time()
    from treespec.prep_register import norm_name

    crowns = gpd.read_file(os.path.join(paths.CROWNS_DIR, "singles_2020_32755.gpkg"))[["lab", "geometry"]]
    reg = gpd.read_file(paths.TREE_ASSETS, columns=["ASSET_ID", "BOTANICAL_NAME", "LOCATION"])
    reg = reg.to_crs(paths.PS_CRS)
    j = gpd.sjoin(reg, crowns, how="inner", predicate="within")
    j["bot_norm"] = j["BOTANICAL_NAME"].map(norm_name)
    log(f"joined {len(j)} register points to {j.lab.nunique()} crowns {time.time()-t0:.0f}s")

    def purity(s):
        s = s.dropna()
        return float(s.value_counts().iloc[0] / len(s)) if len(s) else np.nan

    agg = j.groupby("lab").agg(n_bot=("bot_norm", "nunique"), bot_purity=("bot_norm", purity)).reset_index()
    agg.to_csv(cache + ".tmp", index=False)
    os.replace(cache + ".tmp", cache)
    log(f"saved {cache} {time.time()-t0:.0f}s")
    return agg


def _principal_axis_stats(xy):
    """Return (rmse from the best-fit line, coordinate along that line) for a small point set."""
    c = xy - xy.mean(0)
    if len(c) < 3:
        return 0.0, np.zeros(len(xy))
    u, s, vt = np.linalg.svd(c, full_matrices=False)
    along = c @ vt[0]
    off = c @ vt[1]
    return float(np.sqrt((off ** 2).mean())), along


def planting_runs(df, link_d=30.0):
    """Connected components of same-species crowns linked within `link_d` metres.

    The register's LOCATION field is not a street segment — it names whole arterial verges and
    parks ("BELCONNEN WAY ROAD VERGE", 965 trees; "FADDEN PINES DISTRICT PARK", 890) — so a run
    length measured along a LOCATION group's principal axis is meaningless. A run is therefore
    defined spatially: crowns of the same species that form a chain of <= link_d hops.

    Returns run_n (component size), run_linearity (sqrt of the ratio of the component's second to
    first principal eigenvalue: ~0 = a line of trees along a street, ~1 = a blobby stand) and
    run_len (extent in metres along the component's principal axis).
    """
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    xy = np.c_[df["cx"].values, df["cy"].values]
    sp = df["sp_list"].values
    pairs = cKDTree(xy).query_pairs(link_d, output_type="ndarray")
    same = sp[pairs[:, 0]] == sp[pairs[:, 1]]
    pairs = pairs[same]
    n = len(df)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    ncomp, comp = connected_components(g, directed=False)
    size = np.bincount(comp, minlength=ncomp)
    run_n = size[comp]
    lin = np.ones(ncomp)
    length = np.zeros(ncomp)
    order = np.argsort(comp, kind="stable")
    cs = comp[order]
    bounds = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1], True])
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        if b1 - b0 < 3:
            continue
        idx = order[b0:b1]
        c = xy[idx] - xy[idx].mean(0)
        _, ev, vt = np.linalg.svd(c, full_matrices=False)
        lin[cs[b0]] = float(ev[1] / ev[0]) if ev[0] > 0 else 1.0
        length[cs[b0]] = float(np.ptp(c @ vt[0]))
    return run_n, lin[comp], length[comp]


def street_stats(df):
    """Per-crown LOCATION group size and species purity (LOCATION = verge / park, not a segment)."""
    street_n = np.zeros(len(df), int)
    street_purity = np.full(len(df), np.nan)
    key = df["street"].fillna("__none__").values
    sp = df["sp_list"].values
    order = np.argsort(key, kind="stable")
    ks = key[order]
    bounds = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        if ks[b0] == "__none__":
            continue
        idx = order[b0:b1]
        n = len(idx)
        street_n[idx] = n
        s = sp[idx]
        street_purity[idx] = pd.Series(s).value_counts().reindex(s).values / n
    return street_n, street_purity


def neighbour_stats(df, k=K_NN):
    from scipy.spatial import cKDTree

    xy = np.c_[df["cx"].values, df["cy"].values]
    sp = df["sp_list"].values
    tree = cKDTree(xy)
    d, i = tree.query(xy, k=min(k + 1, len(df)))
    d, i = d[:, 1:], i[:, 1:]                       # drop self
    knn_purity = (sp[i] == sp[:, None]).mean(1)
    knn_d_med = np.median(d, axis=1)
    return knn_purity, knn_d_med


def assign_tier(df):
    """Label-confidence tiers.

    We cannot see which stems a botanist actually identified, so the tiers do not claim to separate
    correct from incorrect labels. They separate labels by how far they are *determined by location*:

      C  the crown sits in a long, locally pure planting run — a whole avenue or stand recorded as
         one species. Either the surveyor called the street rather than the tree (the concern raised
         in the project email chain), or the planting really is uniform. Both have the same effect
         on evaluation: the label is predictable from position, so it does not test the imagery.
      A  the crown sits among neighbours of different species, so its label carries information that
         location alone does not supply, and it disagrees with no other record.
      B  everything in between.

    `run_linearity` and `sub_type` are kept so avenues (linear, street-type) can be separated from
    stands (blobby, open space) in the analysis rather than being conflated here.
    """
    disputed = ~df["agree"].fillna(True)
    blanket = (df["run_n"] >= 10) & (df["knn_purity"] >= 0.85)
    distinctive = (df["run_n"] <= 3) & (df["knn_purity"] <= 0.5)
    tier = np.where(blanket, "C", np.where(distinctive & ~disputed, "A", "B"))
    return pd.Series(tier, index=df.index)


def main():
    from treespec import features

    out = os.path.join(paths.CROWNS_DIR, OUT_NAME)
    t0 = time.time()
    meta = features.load_meta()
    log(f"crowns {len(meta)}")
    meta = meta.merge(register_detail(), on="lab", how="left")

    meta["street_n"], meta["street_purity"] = street_stats(meta)
    log(f"street stats {time.time()-t0:.0f}s")
    meta["knn_purity"], meta["knn_d_med"] = neighbour_stats(meta)
    meta["run_n"], meta["run_linearity"], meta["run_len"] = planting_runs(meta)
    log(f"neighbour and run stats {time.time()-t0:.0f}s")
    meta["tier"] = assign_tier(meta)

    cols = ["lab", "crownID", "sp_list", "genus_from_sp", "native", "district", "sub_type", "street",
            "n_reg", "n_bot", "bot_purity", "agree", "street_n", "street_purity",
            "run_n", "run_linearity", "run_len", "knn_purity", "knn_d_med", "tier"]
    keep = meta[[c for c in cols if c in meta.columns]]
    keep.to_csv(out + ".tmp", index=False)
    os.replace(out + ".tmp", out)
    log(f"saved {out} {time.time()-t0:.0f}s")

    # ---- diagnostics -------------------------------------------------------------------
    log("\n=== tier counts ===")
    log(keep.tier.value_counts().to_string())
    log("\n=== tier x sub_type ===")
    log(pd.crosstab(keep.sub_type, keep.tier).to_string())
    log("\n=== tier x native ===")
    log(pd.crosstab(keep.native, keep.tier, normalize="index").round(3).to_string())
    log("\n=== per-species tier composition (top 25 by n) ===")
    top = keep.sp_list.value_counts().head(25).index
    t = pd.crosstab(keep[keep.sp_list.isin(top)].sp_list, keep[keep.sp_list.isin(top)].tier)
    t["n"] = t.sum(1)
    t["pct_C"] = (t.get("C", 0) / t["n"]).round(3)
    log(t.sort_values("n", ascending=False).to_string())
    log("\n=== planting-run size distribution ===")
    log(keep.run_n.describe(percentiles=[0.5, 0.75, 0.9, 0.95, 0.99]).to_string())
    log("\n=== tier C composition: avenue (linear) vs stand (blobby) ===")
    c = keep[keep.tier == "C"]
    log(f"tier C n={len(c)}; run_linearity < 0.2 (row-like): {(c.run_linearity < 0.2).mean():.3f}; "
        f"median run_n {c.run_n.median():.0f}, median run_len {c.run_len.median():.0f} m")
    log(pd.crosstab(c.sub_type, pd.cut(c.run_linearity, [0, .1, .2, .4, 1.01])).to_string())
    log("\n=== crowns with ambiguous internal labels ===")
    log(f"n_bot > 1: {(keep.n_bot > 1).sum()}  ({(keep.n_bot > 1).mean():.3f})")
    log(f"bot_purity < 1: {(keep.bot_purity < 1).sum()}  agree=False: {(~keep.agree.fillna(False)).sum()}")
    log("\n=== block occupancy by tier (1 km blocks, species with >= 300 crowns) ===")
    meta["block_1km"] = meta["block_1km"]
    for tier in ["A", "B", "C"]:
        sub = meta[meta.tier == tier]
        vc = sub.sp_list.value_counts()
        vc = vc[vc >= 300]
        occ = sub[sub.sp_list.isin(vc.index)].groupby("sp_list")["block_1km"].nunique()
        log(f"tier {tier}: {len(sub)} crowns, {len(vc)} species >=300, median blocks/species "
            f"{occ.median() if len(occ) else float('nan')}")


if __name__ == "__main__":
    sys.exit(main())
