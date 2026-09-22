"""Items 3 and 6 of METHODS.md section 8 — both computed from cached out-of-fold probabilities.

No model is refitted here. Stage 3 and Stage 6 saved per-crown out-of-fold class probabilities for
every (level, geometry, CV scheme) cell, so any stratified re-analysis of those same predictions is a
re-read rather than a re-run.

ITEM 3 — DATA-DRIVEN CROWN-SIZE BINS. The bins used throughout the pilot, [0, 25, 50, 100, 200, 400,
inf) m2, were fixed before the crown layer's ~100 m2 floor was known, so three of the six are empty and
the size analyses rest on three classes spanning barely a factor of four. This recomputes accuracy by
size using QUINTILES of the observed area distribution, which resolves the range that actually exists.

ITEM 6 — WHAT DOES THE BACKGROUND RING MEASURE? Stage 6 established that the ring alone classifies well
(97% of crown skill at native/exotic, 53% at species) but not WHY. Three mechanisms make different
predictions about how the crown-minus-ring margin should vary across crowns:

  optical / geometric spillover   the ring is a blurred copy of the crown. Blur is a fixed angular
                                  scale, so a LARGER crown puts proportionally more of itself into a
                                  fixed-width ring -> margin should SHRINK with crown size.
  the crown's own shadow          shadow length scales with tree height -> margin should shrink with
                                  height, and depend on isolation.
  site / planting context         the ring measures the ground the tree was planted in, which is a
                                  property of the location, not of the tree -> margin should be FLAT
                                  in both crown size and isolation.

Isolation (`knn_d_med`, median distance to neighbouring crowns) separates them further: a crowded
crown's ring is mostly other trees' surroundings, an isolated crown's ring is mostly open ground.

Writes output/pilot/stage6_mechanism/: stratified tables, a figure, and a JSON summary.

Usage: python -m treespec.stage6_mechanism --out output/pilot/stage6_mechanism
"""
import argparse, glob, json, os, re
import numpy as np, pandas as pd

from treespec.pilotlib import plt_, titled, crown_meta, save_json, log, C1, C2, C3, C4, INK3

GEOMS = ["interior", "crown", "edge", "ring", "ring_veg", "centroid"]
NICE = {"interior": "crown core", "crown": "whole crown", "edge": "crown edge",
        "ring": "background ring", "ring_veg": "background (veg)", "centroid": "centre pixel"}
LEVELS = ["functional_type", "native_exotic", "genus", "species"]


def balanced_acc(y, yp, n_cls):
    """Balanced accuracy on a subset, ignoring classes absent from that subset."""
    rec = []
    for c in range(n_cls):
        m = y == c
        if m.sum() >= 5:                     # a class needs a few members before its recall means much
            rec.append((yp[m] == c).mean())
    return float(np.mean(rec)) if rec else np.nan


def load_oof(path):
    z = np.load(path, allow_pickle=True)
    return z["lab"], z["y"], z["P"], z["scored"]


def stratified(out_dir, meta, source="stage6"):
    """Balanced accuracy within strata of crown size and isolation, per level and geometry."""
    rows = []
    meta = meta.set_index("lab")
    for f in sorted(glob.glob(f"output/pilot/{source}/cells/oof_*.npz")):
        b = os.path.basename(f)[4:-4]
        parts = b.split("__")
        if source == "stage6":
            if len(parts) != 3:
                continue
            level, geom, scheme = parts
        else:
            if len(parts) != 3:
                continue
            level, scheme, geom = parts[0], parts[1], parts[2]
        if scheme != "block1km":
            continue
        lab, y, P, scored = load_oof(f)
        n_cls = P.shape[1]
        yp = P.argmax(1)
        keep = scored & np.isin(lab, meta.index.values)
        lab, y, yp = lab[keep], y[keep], yp[keep]
        sub = meta.reindex(lab)
        for var, label in (("area_m2", "crown area"), ("knn_d_med", "neighbour distance"),
                           ("max_height", "crown height")):
            v = sub[var].values.astype(float)
            ok = np.isfinite(v)
            if ok.sum() < 1000:
                continue
            q = pd.qcut(pd.Series(v[ok]), 5, labels=False, duplicates="drop")
            for k in range(int(np.nanmax(q)) + 1):
                m = np.zeros(len(v), bool); m[np.nonzero(ok)[0][q.values == k]] = True
                if m.sum() < 200:
                    continue
                rows.append(dict(source=source, level=level, geometry=geom, variable=label,
                                 quintile=k + 1, n=int(m.sum()),
                                 lo=float(np.nanpercentile(v[ok], k * 20)),
                                 hi=float(np.nanpercentile(v[ok], (k + 1) * 20)),
                                 balanced_acc=balanced_acc(y[m], yp[m], n_cls)))
    return pd.DataFrame(rows)


def margins(tab):
    """crown-minus-ring margin per stratum — the quantity the three mechanisms disagree about."""
    out = []
    for (lv, var, q), g in tab.groupby(["level", "variable", "quintile"]):
        c = g[g.geometry == "crown"]["balanced_acc"]
        r = g[g.geometry == "ring"]["balanced_acc"]
        if len(c) and len(r) and np.isfinite(c.iloc[0]) and np.isfinite(r.iloc[0]):
            out.append(dict(level=lv, variable=var, quintile=q,
                            lo=float(g["lo"].iloc[0]), hi=float(g["hi"].iloc[0]),
                            n=int(g["n"].iloc[0]), crown=float(c.iloc[0]), ring=float(r.iloc[0]),
                            margin=float(c.iloc[0] - r.iloc[0]),
                            ring_share=float(r.iloc[0] / c.iloc[0]) if c.iloc[0] > 0 else np.nan))
    return pd.DataFrame(out)


def fig_mechanism(out_dir, marg):
    plt = plt_()
    variables = [v for v in ("crown area", "crown height", "neighbour distance") if v in set(marg["variable"])]
    levels = [l for l in LEVELS if l in set(marg["level"])]
    fig, axes = plt.subplots(2, len(variables), figsize=(4.2 * len(variables), 7.0), squeeze=False)
    cols = {l: c for l, c in zip(levels, [C1, C2, C3, C4])}
    for j, var in enumerate(variables):
        for lv in levels:
            g = marg[(marg.variable == var) & (marg.level == lv)].sort_values("quintile")
            if not len(g):
                continue
            axes[0][j].plot(g["quintile"], g["margin"], "o-", color=cols[lv], ms=4, lw=1.4, label=lv)
            axes[1][j].plot(g["quintile"], g["ring_share"], "o-", color=cols[lv], ms=4, lw=1.4)
        axes[0][j].set_title(var, fontsize=9)
        for ax in (axes[0][j], axes[1][j]):
            ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xlabel(f"quintile of {var}")
        axes[1][j].axhline(1.0, color=INK3, lw=0.7)
    axes[0][0].set_ylabel("crown − ring balanced accuracy")
    axes[1][0].set_ylabel("ring as a share of crown")
    axes[0][0].legend(fontsize=7)
    titled(fig, "What does the background ring measure?",
           "Spillover predicts the margin SHRINKS with crown size; the shadow mechanism predicts it varies "
           "with height and isolation; site/planting context predicts a FLAT margin. 1 km blocked, from "
           "cached out-of-fold probabilities — no model refitted.")
    fig.tight_layout(); fig.savefig(f"{out_dir}/fig_ring_mechanism.png"); plt.close(fig)


def fig_sizebins(out_dir, tab):
    """Item 3: accuracy by data-driven size quintile, against the old fixed bins."""
    plt = plt_()
    g = tab[(tab.variable == "crown area") & (tab.geometry == "crown")]
    levels = [l for l in LEVELS if l in set(g["level"])]
    fig, ax = plt.subplots(1, len(levels), figsize=(3.2 * len(levels), 3.6), squeeze=False)
    for j, lv in enumerate(levels):
        s = g[g.level == lv].sort_values("quintile")
        ax[0][j].plot(s["quintile"], s["balanced_acc"], "o-", color=C1, ms=5, lw=1.5)
        ax[0][j].set_xticks([1, 2, 3, 4, 5])
        ax[0][j].set_xticklabels([f"{int(r.lo)}–{int(r.hi)}" for r in s.itertuples()],
                                 rotation=45, fontsize=6.5)
        ax[0][j].set_title(lv, fontsize=9); ax[0][j].set_xlabel("crown area (m$^2$)")
    ax[0][0].set_ylabel("balanced accuracy (1 km blocked)")
    titled(fig, "Accuracy by crown size, on data-driven bins",
           "quintiles of the observed area distribution (100–124–151–187–244–2522 m²). The pilot's "
           "original bins left three of six empty because they were set before the ~100 m² floor was known.")
    fig.tight_layout(); fig.savefig(f"{out_dir}/fig_size_quintiles.png"); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="output/pilot/stage6_mechanism")
    p.add_argument("--min_n", type=int, default=300)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = crown_meta(min_n=a.min_n)[["lab", "area_m2", "max_height", "knn_d_med", "district"]]
    log(f"{len(meta)} crowns in the metadata table")

    tab = stratified(a.out, meta, "stage6")
    if not len(tab):
        log("no stage6 OOF found"); return
    tab.to_csv(f"{a.out}/stratified_by_geometry.csv", index=False)
    log(f"{len(tab)} stratum rows over {tab.geometry.nunique()} geometries, {tab.level.nunique()} levels")

    marg = margins(tab)
    marg.to_csv(f"{a.out}/crown_minus_ring_by_stratum.csv", index=False)

    # the headline test: is the margin flat in crown size, or does it shrink?
    verdict = {}
    for var in marg["variable"].unique():
        verdict[var] = {}
        for lv in marg["level"].unique():
            g = marg[(marg.variable == var) & (marg.level == lv)].sort_values("quintile")
            if len(g) < 3:
                continue
            x = g["quintile"].values.astype(float); y = g["margin"].values
            slope = float(np.polyfit(x, y, 1)[0])
            verdict[var][lv] = dict(q1=float(y[0]), q5=float(y[-1]), change=float(y[-1] - y[0]),
                                    slope_per_quintile=slope,
                                    ring_share_q1=float(g["ring_share"].iloc[0]),
                                    ring_share_q5=float(g["ring_share"].iloc[-1]))
    fig_mechanism(a.out, marg)
    fig_sizebins(a.out, tab)

    qs = [float(meta["area_m2"].quantile(q)) for q in (0, .2, .4, .6, .8, 1)]
    save_json(f"{a.out}/summary.json", dict(
        note="computed entirely from cached out-of-fold probabilities; no model refitted",
        area_quintile_edges_m2=qs,
        knn_d_med_quintile_edges_m=[float(meta["knn_d_med"].quantile(q)) for q in (0, .2, .4, .6, .8, 1)],
        margin_trend=verdict))
    for var, d in verdict.items():
        for lv, v in d.items():
            log(f"  {var:20s} {lv:16s} margin q1 {v['q1']:+.3f} -> q5 {v['q5']:+.3f} "
                f"(slope {v['slope_per_quintile']:+.4f}/quintile)")
    log("stage6 mechanism analysis done")


if __name__ == "__main__":
    main()
