"""Steps 1-6 of output/reports/METHODS_AND_FINDINGS.md - improving discrimination accuracy.

Each step saves: a JSON result, out-of-fold probabilities (so confusion matrices need no retraining),
and its own figures. Run one step at a time:

    python -m treespec.improve step1 --orders A/x,B/y --years 2023 --out output/experiment/steps/step1.json

Steps are ordered so each one's contribution is separately measurable:
  step1  train DIRECTLY at each deliverable level instead of aggregating the 43-class model
  step2  scope the genus product; dedicated Casuarina-vs-Eucalyptus binary
  step3  add phenology features (seasonal contrast + annual harmonics)
  step4  geography-aware evaluation (LODO is currently confounded with planting history)
  step5  re-derive the leaf-habit mapping from observed phenology, not from assumed botany
  step6  hyperparameter tuning and alternative classifiers
"""
import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd

from treespec import features, paths, phenofeat
from treespec.pilots import (NATIVE_GENERA, CONIFER_GENERA, clf, folds, metrics, save, EXCLUDE)

T0 = time.time()
STEP_DIR = "output/experiment/steps"
FIG_DIR = "output/figures/steps"


def log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------
def load_all(a, with_pheno=False):
    """Crown table + feature column list. Never returns cx/cy among the features."""
    orders = [tuple(o.split("/")) for o in a.orders.split(",")]
    years = [int(y) for y in a.years.split(",")]
    df = features.build_table(orders, years, geometry="crown")
    meta = features.load_meta()
    df = df.merge(meta, on="lab", how="inner")
    df = df[df["n_obs"] >= a.min_obs]
    df = df[~df["sp_list"].isin(EXCLUDE)]
    df = df[~df["sp_list"].str.endswith("_sp.")]
    vc = df["sp_list"].value_counts()
    df = df[df["sp_list"].isin(vc[vc >= a.min_n].index)].reset_index(drop=True)

    feat = [c for c in df.columns if re.fullmatch(r".+_m(0[1-9]|1[0-2])", c)]
    if with_pheno:
        feat = feat + phenofeat.add_phenology(df)
    qa = os.path.join(paths.CROWNS_DIR, "singles_2020_labelqa.csv")
    if os.path.exists(qa):
        df = df.merge(pd.read_csv(qa)[["lab", "tier"]], on="lab", how="left")
        df["tier"] = df["tier"].fillna("B")
    assert not any(c in feat for c in ("cx", "cy")), "coordinates must never be features"
    log(f"{len(df)} crowns, {df.sp_list.nunique()} species, {len(feat)} features (pheno={with_pheno})")
    return df, feat, years


def targets(df, habit_map=None):
    """{name: (y, labels, usable_mask)} for every deliverable level."""
    gen = df["sp_list"].str.split("_").str[0].values
    out = {}
    reg = df["native"].fillna("NA").values
    out["native_exotic"] = (np.where(reg == "NATIVE", 1, 0), np.array(["EXOTIC", "NATIVE"]), reg != "NA")
    if habit_map is None:
        hab = np.where(np.isin(gen, list(NATIVE_GENERA)), 0,
                       np.where(np.isin(gen, list(CONIFER_GENERA)), 1, 2))
        labs = np.array(["evergreen native", "conifer", "deciduous exotic"])
    else:
        labs, hab = habit_map(df, gen)
    out["leaf_habit"] = (hab, labs, np.ones(len(df), bool))
    g_lab, g_y = np.unique(gen, return_inverse=True)
    out["genus"] = (g_y, g_lab, np.ones(len(df), bool))
    s_lab, s_y = np.unique(df["sp_list"].values, return_inverse=True)
    out["species"] = (s_y, s_lab, np.ones(len(df), bool))
    return out


# ---------------------------------------------------------------------------------------------
# cross-validation that keeps the out-of-fold probabilities
# ---------------------------------------------------------------------------------------------
def run_cv_oof(X, y, df, scheme, n_cls, k=5, iters=150, fair_min_train=0, seed=0, model=None,
               fair_min_frac=0.0):
    """Out-of-fold probabilities for every crown.

    Returns (P, scored). `scored` is False where a crown was never in a test fold, and - when
    fair_min_train > 0 - also where the crown's own class had fewer than that many TRAINING examples
    in the fold that tested it. That second rule is step 4: under leave-one-district-out a genus that
    lives in one district is 'tested' with almost no training data, which measures Canberra's planting
    history rather than the model's ability to transfer.
    """
    base = "lodo" if scheme.startswith("lodo_") else scheme
    P = np.zeros((len(y), n_cls), np.float32)
    scored = np.zeros(len(y), bool)
    for fi, (tr, te) in enumerate(folds(base, df, y, k, seed)):
        if len(np.unique(y[tr])) < 2:
            continue
        m = (model or clf)(seed, iters).fit(X[tr], y[tr])
        cls = m.classes_.astype(int)
        pr = m.predict_proba(X[te])
        if pr.shape[1] == len(cls):
            P[np.ix_(te, cls)] = pr
        else:
            P[te, cls[0]] = 1.0
        keep = np.ones(len(te), bool)
        if fair_min_train:
            cnt = np.bincount(y[tr], minlength=n_cls)
            keep = cnt[y[te]] >= fair_min_train
        if fair_min_frac:
            # Proportional rule. The count rule proved too permissive: Quercus is 82% in one district
            # but its remaining 18% is ~1,750 crowns, far above any sane count threshold, so it was
            # never excluded even though it is exactly the confounded case. What matters is the SHARE
            # of a class that survives outside the held-out district, not the absolute number.
            cnt = np.bincount(y[tr], minlength=n_cls).astype(float)
            tot = np.bincount(y, minlength=n_cls).astype(float)
            frac = np.divide(cnt, tot, out=np.zeros(n_cls), where=tot > 0)
            keep &= frac[y[te]] >= fair_min_frac
        scored[te[keep]] = True
        log(f"   {scheme} fold{fi}: train {len(tr)} test {len(te)} scored {keep.sum()}")
    return P, scored


def score(y, P, scored, n_cls):
    if scored.sum() == 0:
        return None
    yp = P[scored].argmax(1)
    yt = y[scored]
    return metrics(yt, yp, n_cls) | {"n_scored": int(scored.sum())}


def save_oof(tag, lab, y, P, classes, scored):
    os.makedirs(paths.FEATURES_DIR, exist_ok=True)
    np.savez_compressed(os.path.join(paths.FEATURES_DIR, f"oof_{tag}.npz"),
                        lab=lab, y=y, P=P, classes=np.asarray(classes, dtype=object), scored=scored)


# ---------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, INK3, GRID = "#0b0b0b", "#52514e", "#8a8a85", "#e4e4e0"
MONTHS = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 160, "savefig.dpi": 160, "figure.facecolor": "white", "axes.facecolor": "white",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5, "legend.fontsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": GRID, "axes.linewidth": 0.8,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.25,
    })
    return plt


def fig_spectra(df, y, labels, title, subtitle, path, index="ndvi", max_panels=20):
    """Monthly index trajectory per class, as small multiples.

    Small multiples rather than 17 coloured lines on one axis: a categorical palette cannot carry
    that many series, and the question here is the SHAPE of each class year against the overall median.
    """
    plt = _plt()
    M = df[[f"{index}_m{m:02d}" for m in range(1, 13)]].values.astype(np.float32)
    present = [c for c in np.argsort(-np.bincount(y, minlength=len(labels))) if (y == c).sum() > 0]
    order = present[:max_panels]
    if len(present) < len(labels):
        subtitle += f" ({len(present)} of {len(labels)} classes present)"
    ncol = min(5, len(order)); nrow = int(np.ceil(len(order) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.5 * ncol + 0.8, 2.15 * nrow + 1.3),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    with np.errstate(all="ignore"):
        allmed = np.nanmedian(M, axis=0)
    x = np.arange(1, 13)
    for ax, c in zip(axes, order):
        sel = y == c
        with np.errstate(all="ignore"):
            q1, med, q3 = np.nanpercentile(M[sel], [25, 50, 75], axis=0)
        ax.plot(x, allmed, color=INK3, lw=1.2, ls=(0, (3, 2)), zorder=1)
        ax.fill_between(x, q1, q3, color=C1, alpha=0.18, lw=0, zorder=2)
        ax.plot(x, med, color=C1, lw=2.0, zorder=3)
        ax.set_title(f"{labels[c]}  (n={int(sel.sum()):,})", loc="left", color=INK, fontsize=9)
        ax.set_xticks([1, 4, 7, 10]); ax.set_xticklabels(["Jan", "Apr", "Jul", "Oct"])
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in axes[len(order):]:
        ax.set_visible(False)
    for ax in axes[:len(order)]:
        if ax.get_subplotspec().is_first_col():
            ax.set_ylabel(index.upper())
    # Header placed in INCHES from the top and converted to figure fractions: with a variable number
    # of panel rows, fixed fractions put the subtitle above the title.
    fh = fig.get_figheight()
    fig.tight_layout(rect=[0, 0, 1, 1 - 0.80 / fh])
    fig.text(0.008, 1 - 0.22 / fh, title, ha="left", va="top", fontsize=11.5, color=INK)
    fig.text(0.008, 1 - 0.50 / fh, subtitle + "   — dashed grey = all-crown median, band = IQR",
             ha="left", va="top", fontsize=8.5, color=INK2)
    fig.savefig(path)
    plt.close(fig)
    log(f"   figure {path}")


def fig_species_contrast(t, boundary, ever_mode, dec_mode, path):
    """Per-species median summer-minus-winter NDVI, ordered, with the assignment boundary drawn."""
    plt = _plt()
    t = t.sort_values("median")
    colour = {"evergreen native": C1, "conifer": C3, "deciduous exotic": C2}
    fig, ax = plt.subplots(figsize=(7.2, 0.26 * len(t) + 2.0))
    ypos = np.arange(len(t))
    ax.barh(ypos, t["median"].values, color=[colour.get(a, INK3) for a in t["assigned"]], height=0.7)
    ax.axvline(boundary, color=INK, lw=1.2, ls=(0, (4, 2)))
    ax.axvline(ever_mode, color=C1, lw=1.0, alpha=0.5)
    ax.axvline(dec_mode, color=C2, lw=1.0, alpha=0.5)
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{r.sp}  (n={int(r['size']):,})" for _, r in t.iterrows()], fontsize=7.5)
    ax.set_xlabel("median summer \u2212 winter NDVI")
    ax.set_ylim(-0.7, len(t) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.annotate(f"assignment boundary {boundary:+.3f}", xy=(boundary, 2.2),
                xytext=(6, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
    handles = [plt.Line2D([], [], color=c, lw=6) for c in (C1, C3, C2)]
    ax.legend(handles, ["evergreen native", "conifer", "deciduous exotic (assumed)"],
              loc="lower right", fontsize=8.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Measured phenology per species, against the assumed habit class",
                 loc="left", pad=26, color=INK)
    ax.annotate("bars left of the dashed line do not behave deciduously at 3 m",
                xy=(0, 1), xycoords="axes fraction", xytext=(0, 8), textcoords="offset points",
                va="bottom", fontsize=8.5, color=INK2)
    fig.savefig(path)
    plt.close(fig)
    log(f"   figure {path}")


def fig_confusion(tag, y, P, scored, labels, title, subtitle, path):
    from treespec.confusion import plot_cm
    n_cls = len(labels)
    yt, yp = y[scored], P[scored].argmax(1)
    cm = np.zeros((n_cls, n_cls), np.int64)
    np.add.at(cm, (yt, yp), 1)
    labels = np.asarray(labels)
    cols = labels
    keep = cm.sum(1) > 0
    if keep.sum() < n_cls:
        # Step 4 leaves some classes with no scored crowns. Drop those ROWS, but keep every COLUMN:
        # a dropped class can still receive predictions, and hiding its column would silently delete
        # those errors from the matrix.
        cm = cm[keep, :]
        labels = labels[keep]
    pd.DataFrame(cm, index=labels, columns=cols).to_csv(path.replace(".png", ".csv"))
    plot_cm(cm, labels, title, subtitle, path,
            col_labels=cols if cm.shape[0] != cm.shape[1] else None)
    log(f"   figure {path}")
    return cm


# ---------------------------------------------------------------------------------------------
# STEP 1 - train directly at each deliverable level
# ---------------------------------------------------------------------------------------------
LEVELS = ("native_exotic", "leaf_habit", "genus")
SCHEMES = ("random", "block1km", "street", "lodo")


def step1(a, df=None, feat=None, tag="step1", with_pheno=False, habit_map=None, note=""):
    """Direct model per level per CV scheme, with the xy-only control beside every number."""
    if df is None:
        df, feat, _ = load_all(a, with_pheno=with_pheno)
    tg = targets(df, habit_map=habit_map)
    XY = np.c_[df["cx"].values, df["cy"].values].astype(np.float32)
    X = df[feat].values.astype(np.float32)
    out = {"tag": tag, "n": int(len(df)), "n_features": len(feat), "note": note,
           "orders": a.orders, "years": a.years, "levels": {}}
    os.makedirs(FIG_DIR, exist_ok=True)

    for lvl in LEVELS:
        y, labs, ok = tg[lvl]
        n_cls = len(labs)
        sub = df[ok].reset_index(drop=True)
        Xs, XYs, ys = X[ok], XY[ok], y[ok]
        maj = float(pd.Series(ys).value_counts(normalize=True).max())
        out["levels"][lvl] = {"n": int(ok.sum()), "n_classes": n_cls, "classes": list(map(str, labs)),
                              "majority_oa": maj, "cv": {}}
        fig_spectra(sub, ys, labs, f"Seasonal NDVI by {lvl.replace('_',' ')}",
                    f"{tag}: {int(ok.sum()):,} crowns, {n_cls} classes",
                    os.path.join(FIG_DIR, f"{tag}_spectra_{lvl}.png"))
        for scheme in SCHEMES:
            for fs, Xf in (("planetscope", Xs), ("xy_only", XYs)):
                P, sc = run_cv_oof(Xf, ys, sub, scheme, n_cls, a.k, a.iters)
                r = score(ys, P, sc, n_cls)
                out["levels"][lvl]["cv"][f"{scheme}|{fs}"] = r
                if r:
                    log(f"== {tag} {lvl:14s} {scheme:9s} {fs:12s}  OA {r['oa']:.3f}  BA {r['balanced_acc']:.3f}  "
                        f"F1 {r['macro_f1']:.3f}  (majority {maj:.3f})")
                if fs == "planetscope":
                    save_oof(f"{tag}_{lvl}_{scheme}", sub["lab"].values, ys, P, labs, sc)
                    if r and scheme in ("block1km", "lodo"):
                        fig_confusion(tag, ys, P, sc, labs,
                                      f"{lvl.replace('_',' ')} — direct model — {scheme}",
                                      f"{tag}: {int(sc.sum()):,} crowns scored, {len(feat)} features"
                                      f"\nOA {r['oa']:.3f}   balanced accuracy {r['balanced_acc']:.3f}"
                                      f"   macro-F1 {r['macro_f1']:.3f}\n{note or 'trained directly at this level'}",
                                      os.path.join(FIG_DIR, f"{tag}_cm_{lvl}_{scheme}.png"))
            save(a.out + ".partial.json", out)
    save(a.out, out)
    return out


# ---------------------------------------------------------------------------------------------
# STEP 2 - scope the genus product, and the Casuarina-vs-Eucalyptus binary
# ---------------------------------------------------------------------------------------------
def step2(a):
    df, feat, _ = load_all(a)
    X = df[feat].values.astype(np.float32)
    gen = df["sp_list"].str.split("_").str[0].values
    g_lab, g_y = np.unique(gen, return_inverse=True)
    out = {"tag": "step2", "n": int(len(df)), "scopes": {}, "casuarina_binary": {}}
    os.makedirs(FIG_DIR, exist_ok=True)

    # scope definitions. The DESIGN scope is chosen from the sampling design (how widely a genus was
    # planted), never from how well it scored, so it carries no selection-on-outcome. The PERFORMANCE
    # scope is reported beside it and explicitly flagged, because it was chosen using the data.
    per_g = pd.DataFrame({"g": gen, "d": df["district"].values, "b": df["block_1km"].values})
    agg = per_g.groupby("g").agg(n=("g", "size"), districts=("d", "nunique"), blocks=("b", "nunique"))
    design = sorted(agg[(agg.districts >= 5) & (agg.n >= 1000)].index)
    perf = ["Eucalyptus", "Quercus", "Casuarina", "Fraxinus", "Pinus", "Cedrus", "Celtis"]
    scopes = {"all_17": list(g_lab), "design_scope": design,
              "performance_scope": [g for g in perf if g in set(g_lab)]}
    log(f"scopes: { {k: len(v) for k, v in scopes.items()} }")

    for sname, keep_g in scopes.items():
        sel = np.isin(gen, keep_g)
        sub = df[sel].reset_index(drop=True)
        labs, ys = np.unique(gen[sel], return_inverse=True)
        Xs = X[sel]
        maj = float(pd.Series(ys).value_counts(normalize=True).max())
        out["scopes"][sname] = {"genera": list(map(str, labs)), "n": int(sel.sum()),
                                "majority_oa": maj, "cv": {},
                                "selected_on_outcome": sname == "performance_scope"}
        for scheme in ("block1km", "lodo"):
            P, sc = run_cv_oof(Xs, ys, sub, scheme, len(labs), a.k, a.iters)
            r = score(ys, P, sc, len(labs))
            out["scopes"][sname]["cv"][scheme] = r
            if r:
                log(f"== step2 {sname:18s} {scheme:9s} OA {r['oa']:.3f} BA {r['balanced_acc']:.3f} "
                    f"F1 {r['macro_f1']:.3f} ({len(labs)} genera, majority {maj:.3f})")
            save_oof(f"step2_{sname}_{scheme}", sub["lab"].values, ys, P, labs, sc)
            if r and scheme == "block1km":
                fig_confusion("step2", ys, P, sc, labs,
                              f"genus — {sname.replace('_',' ')} — {scheme}",
                              f"step2: {len(labs)} genera, {int(sc.sum()):,} crowns\n"
                              f"OA {r['oa']:.3f}   balanced accuracy {r['balanced_acc']:.3f}   macro-F1 {r['macro_f1']:.3f}"
                              + ("\nscope selected on measured performance — optimistic"
                                 if sname == "performance_scope" else
                                 "\nscope selected from the planting design, not from scores"),
                              os.path.join(FIG_DIR, f"step2_cm_genus_{sname}.png"))
        save(a.out + ".partial.json", out)

    # Casuarina vs Eucalyptus: the largest single leak in the genus matrix (3,857 crowns), and free
    # at native/exotic because both are native.
    sel = np.isin(gen, ["Casuarina", "Eucalyptus"])
    sub = df[sel].reset_index(drop=True)
    labs = np.array(["Casuarina", "Eucalyptus"])
    ys = (gen[sel] == "Eucalyptus").astype(int)
    Xs = X[sel]
    fig_spectra(sub, ys, labs, "Seasonal NDVI — Casuarina vs Eucalyptus",
                f"step2: {int(sel.sum()):,} crowns", os.path.join(FIG_DIR, "step2_spectra_casuarina.png"))
    for scheme in SCHEMES:
        P, sc = run_cv_oof(Xs, ys, sub, scheme, 2, a.k, a.iters)
        r = score(ys, P, sc, 2)
        out["casuarina_binary"][scheme] = r
        if not r:
            continue
        log(f"== step2 Casuarina~Eucalyptus {scheme:9s} OA {r['oa']:.3f} BA {r['balanced_acc']:.3f}")
        save_oof(f"step2_casuarina_{scheme}", sub["lab"].values, ys, P, labs, sc)
        if scheme in ("block1km", "lodo"):
            fig_confusion("step2", ys, P, sc, labs,
                          f"Casuarina vs Eucalyptus — dedicated binary — {scheme}",
                          f"step2: {int(sc.sum()):,} crowns\nOA {r['oa']:.3f}   "
                          f"balanced accuracy {r['balanced_acc']:.3f}\nboth native, so this costs nothing at native/exotic",
                          os.path.join(FIG_DIR, f"step2_cm_casuarina_{scheme}.png"))
    save(a.out, out)
    return out


# ---------------------------------------------------------------------------------------------
# STEP 3 - phenology features
# ---------------------------------------------------------------------------------------------
def step3(a):
    """Same protocol as step 1, with seasonal-contrast and harmonic features appended."""
    df, feat, _ = load_all(a, with_pheno=True)
    ph = [c for c in feat if c.startswith("ph_")]
    log(f"step3: {len(ph)} phenology features added to {len(feat) - len(ph)} monthly composites")
    out = step1(a, df=df, feat=feat, tag="step3", note=f"+{len(ph)} phenology features (seasonal contrast + annual harmonics)")
    out["phenology_features"] = ph

    # Is the new phenology block carrying anything on its own?
    tg = targets(df)
    Xp = df[ph].values.astype(np.float32)
    out["phenology_only"] = {}
    for lvl in LEVELS:
        y, labs, ok = tg[lvl]
        sub = df[ok].reset_index(drop=True)
        P, sc = run_cv_oof(Xp[ok], y[ok], sub, "block1km", len(labs), a.k, a.iters)
        r = score(y[ok], P, sc, len(labs))
        out["phenology_only"][lvl] = r
        if not r:
            continue
        log(f"== step3 phenology-ONLY {lvl:14s} block1km  OA {r['oa']:.3f}  BA {r['balanced_acc']:.3f}")
    save(a.out, out)
    return out


# ---------------------------------------------------------------------------------------------
# STEP 4 - geography-aware evaluation
# ---------------------------------------------------------------------------------------------
def step4(a):
    """LODO as currently run confounds 'can it transfer?' with 'was this genus ever planted elsewhere?'

    Two corrections, reported side by side with plain LODO:
      lodo_fair  - a class is scored in a district fold only if it has >= FAIR_MIN training crowns
                   outside that district, so no class is graded on a district that holds nearly all of it
      >=3 districts - the same restriction applied at the class level before any modelling
    """
    FAIR_MIN = 200
    FAIR_FRAC = 0.30
    df, feat, _ = load_all(a)
    X = df[feat].values.astype(np.float32)
    tg = targets(df)
    out = {"tag": "step4", "fair_min_train": FAIR_MIN, "fair_min_frac": FAIR_FRAC,
           "levels": {}, "district_spread": {}}
    gen = df["sp_list"].str.split("_").str[0].values
    sp = pd.DataFrame({"g": gen, "d": df["district"].values}).groupby("g")["d"].nunique()
    out["district_spread"] = {k: int(v) for k, v in sp.items()}

    for lvl in LEVELS:
        y, labs, ok = tg[lvl]
        sub = df[ok].reset_index(drop=True)
        Xs, ys = X[ok], y[ok]
        out["levels"][lvl] = {}
        for scheme, fair, frac in (("lodo", 0, 0.0), ("lodo_fair", FAIR_MIN, 0.0),
                                   ("lodo_prop", 0, FAIR_FRAC)):
            P, sc = run_cv_oof(Xs, ys, sub, scheme, len(labs), a.k, a.iters,
                               fair_min_train=fair, fair_min_frac=frac)
            r = score(ys, P, sc, len(labs))
            out["levels"][lvl][scheme] = r
            if not r:
                continue
            log(f"== step4 {lvl:14s} {scheme:10s} OA {r['oa']:.3f} BA {r['balanced_acc']:.3f} "
                f"F1 {r['macro_f1']:.3f}  scored {r['n_scored']}/{len(ys)}")
            save_oof(f"step4_{lvl}_{scheme}", sub["lab"].values, ys, P, labs, sc)
            fig_confusion("step4", ys, P, sc, labs,
                          f"{lvl.replace('_',' ')} — {scheme}",
                          f"step4: {int(sc.sum()):,} of {len(ys):,} crowns scored\n"
                          f"OA {r['oa']:.3f}   balanced accuracy {r['balanced_acc']:.3f}   macro-F1 {r['macro_f1']:.3f}\n"
                          + ("plain leave-one-district-out" if scheme == "lodo" else
                             f"scored only where >= {FAIR_MIN} training crowns lay outside the held-out district"
                             if scheme == "lodo_fair" else
                             f"scored only where >= {FAIR_FRAC:.0%} of the class lay outside the held-out district"),
                          os.path.join(FIG_DIR, f"step4_cm_{lvl}_{scheme}.png"))
        save(a.out + ".partial.json", out)
    save(a.out, out)
    return out


# ---------------------------------------------------------------------------------------------
# STEP 5 - re-derive leaf habit from observed phenology
# ---------------------------------------------------------------------------------------------
def step5(a):
    """The assigned habit classes are botanical assumptions. Measure them instead.

    Per species we take the median summer-minus-winter NDVI contrast. Deciduous crowns should be
    strongly positive (green in summer, bare in winter); evergreens near zero or negative. Species whose
    measured contrast contradicts their assigned class are the ones to re-examine - Q. canariensis and
    Q. lusitanica are semi-evergreen and are the suspected cases.
    """
    df, feat, _ = load_all(a)
    su = df[[f"ndvi_m{m:02d}" for m in (12, 1, 2)]].mean(axis=1).values
    wi = df[[f"ndvi_m{m:02d}" for m in (6, 7, 8)]].mean(axis=1).values
    contrast = su - wi
    gen = df["sp_list"].str.split("_").str[0].values
    assigned = np.where(np.isin(gen, list(NATIVE_GENERA)), "evergreen native",
                        np.where(np.isin(gen, list(CONIFER_GENERA)), "conifer", "deciduous exotic"))
    t = (pd.DataFrame({"sp": df["sp_list"].values, "assigned": assigned, "contrast": contrast})
         .groupby(["assigned", "sp"])["contrast"].agg(["size", "median"]).reset_index()
         .sort_values(["assigned", "median"]))
    out = {"tag": "step5", "per_species_contrast": t.to_dict("records"), "reclassified": [], "levels": {}}
    log("\nper-species median summer-minus-winter NDVI contrast:")
    for _, r in t.iterrows():
        log(f"   {r['assigned']:18s} {r['sp']:28s} n={int(r['size']):6d}  contrast {r['median']:+.3f}")

    # Threshold-free assignment: the two nominal groups give two modes on the contrast axis, and each
    # nominally-deciduous species is assigned to whichever mode its own median is nearer. No hand-picked
    # cut-off, and the boundary is reported so the call can be checked.
    ever_mode = float(t[t.assigned != "deciduous exotic"]["median"].median())
    dec_mode = float(t[t.assigned == "deciduous exotic"]["median"].median())
    boundary = (ever_mode + dec_mode) / 2
    dec = t[t.assigned == "deciduous exotic"]
    odd = dec[dec["median"] < boundary]["sp"].tolist()
    out["evergreen_mode_contrast"] = ever_mode
    out["deciduous_mode_contrast"] = dec_mode
    out["boundary_contrast"] = boundary
    out["reclassified"] = odd
    log(f"\nevergreen mode {ever_mode:+.3f}, deciduous mode {dec_mode:+.3f} -> boundary {boundary:+.3f}")
    log(f"nominally-deciduous species behaving evergreen: {odd}")
    fig_species_contrast(t, boundary, ever_mode, dec_mode,
                         os.path.join(FIG_DIR, "step5_species_contrast.png"))

    semi = set(odd)

    def habit_map(d, g):
        labs = np.array(["evergreen native", "conifer", "deciduous exotic", "semi-evergreen exotic"])
        h = np.where(np.isin(g, list(NATIVE_GENERA)), 0, np.where(np.isin(g, list(CONIFER_GENERA)), 1, 2))
        h = np.where(np.isin(d["sp_list"].values, list(semi)), 3, h)
        return labs, h

    tg_old = targets(df)
    if not semi:
        # No species contradicted its assumed class, so a 4-class mapping would carry an EMPTY class
        # and its macro-F1 would be depressed for a purely arithmetic reason. Report the 3-class
        # result alone rather than manufacture a degenerate comparison.
        log("no species reclassified - skipping the 4-class arm")
        tg_new = None
    else:
        tg_new = targets(df, habit_map=habit_map)
    if tg_new is not None:
        fig_spectra(df, tg_new["leaf_habit"][0], tg_new["leaf_habit"][1],
                    "Seasonal NDVI by re-derived leaf habit",
                    f"step5: semi-evergreen class = {', '.join(odd)}",
                    os.path.join(FIG_DIR, "step5_spectra_leaf_habit.png"))
    X = df[feat].values.astype(np.float32)
    arms = [("assigned_3class", tg_old)] + ([("measured_4class", tg_new)] if tg_new is not None else [])
    for name, tg in arms:
        y, labs, ok = tg["leaf_habit"]
        sub = df[ok].reset_index(drop=True)
        out["levels"][name] = {"classes": list(map(str, labs)), "cv": {}}
        for scheme in ("block1km", "lodo"):
            P, sc = run_cv_oof(X[ok], y[ok], sub, scheme, len(labs), a.k, a.iters)
            r = score(y[ok], P, sc, len(labs))
            if r:
                from sklearn.metrics import recall_score
                rec = recall_score(y[ok][sc], P[sc].argmax(1), average=None, labels=range(len(labs)))
                r["per_class_recall"] = {str(l): round(float(v), 3) for l, v in zip(labs, rec)}
            out["levels"][name]["cv"][scheme] = r
            if not r:
                continue
            log(f"== step5 {name:16s} {scheme:9s} OA {r['oa']:.3f} BA {r['balanced_acc']:.3f} "
                f"F1 {r['macro_f1']:.3f}  recall {r['per_class_recall']}")
            save_oof(f"step5_{name}_{scheme}", sub["lab"].values, y[ok], P, labs, sc)
            if scheme == "block1km":
                fig_confusion("step5", y[ok], P, sc, labs,
                              f"leaf habit — {name.replace('_',' ')} — {scheme}",
                              f"step5: {int(sc.sum()):,} crowns\nOA {r['oa']:.3f}   "
                              f"balanced accuracy {r['balanced_acc']:.3f}   macro-F1 {r['macro_f1']:.3f}\n"
                              + ("habit assumed from genus" if name == "assigned_3class"
                                 else "habit corrected using measured seasonal contrast"),
                              os.path.join(FIG_DIR, f"step5_cm_{name}.png"))
        save(a.out + ".partial.json", out)
    save(a.out, out)
    return out


# ---------------------------------------------------------------------------------------------
# STEP 6 - tuning and alternative classifiers
# ---------------------------------------------------------------------------------------------
# Multi-year modelling is deliberately NOT attempted here. In these four orders 2024 carries 34 / 55 /
# 71 / 213 scenes against 240 / 331 / 428 / 286 for 2023, so a 2023+2024 model would differ between
# districts in acquisition density as much as in phenology - the acquisition-set confound this project
# already quantified once. It needs the remaining orders, not a rerun.
PARAM_GRID = {
    "max_iter": [150, 300, 500],
    "learning_rate": [0.03, 0.06, 0.1, 0.2],
    "max_leaf_nodes": [15, 31, 63, 127],
    "min_samples_leaf": [10, 20, 50],
    "l2_regularization": [0.0, 0.1, 1.0],
    "max_features": [0.4, 0.7, 1.0],
}


def _hgb(**kw):
    from sklearn.ensemble import HistGradientBoostingClassifier
    p = dict(class_weight="balanced", random_state=0, early_stopping=False)
    p.update(kw)
    return HistGradientBoostingClassifier(**p)


def _alt_models():
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    imp = lambda m: make_pipeline(SimpleImputer(strategy="median"), m)
    return {
        "extra_trees": imp(ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2,
                                                class_weight="balanced_subsample", n_jobs=-1, random_state=0)),
        "random_forest": imp(RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                                    class_weight="balanced_subsample", n_jobs=-1, random_state=0)),
        "logistic": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=-1)),
    }


def _cv_macro_f1(make, X, y, sub, scheme, n_cls, k):
    """Mean macro-F1 over folds for an already-constructed estimator factory."""
    from sklearn.metrics import f1_score
    r = []
    for tr, te in folds(scheme, sub, y, k, 0):
        if len(np.unique(y[tr])) < 2:
            continue
        m = make().fit(X[tr], y[tr])
        r.append(f1_score(y[te], m.predict(X[te]), average="macro", labels=range(n_cls)))
    return float(np.mean(r)) if r else None


def step6(a):
    # Which feature set to tune on is an EVIDENCE decision from step 3, not a default: if the
    # phenology block adds nothing on top of the monthly composites, tuning the larger set only
    # spends compute. --features selects it; "pheno_only" tests whether 44 interpretable features
    # can replace 180 composites outright.
    df, feat, _ = load_all(a, with_pheno=a.features in ("all", "pheno_only"))
    if a.features == "pheno_only":
        feat = [c for c in feat if c.startswith("ph_")]
    elif a.features == "composites":
        feat = [c for c in feat if not c.startswith("ph_")]
    log(f"step6 feature set '{a.features}': {len(feat)} features")
    X = df[feat].values.astype(np.float32)
    tg = targets(df)
    y, labs, ok = tg["genus"]
    sub_full = df[ok].reset_index(drop=True)
    Xf_full, y_full, n_cls = X[ok], y[ok], len(labs)
    # The search runs on a stratified subsample with k=3. A config at the top of the grid
    # (500 iterations x 127 leaves) costs minutes per fit on all 96k crowns, so a 20-config search
    # at full size would not fit in any sensible walltime. The winner is then re-evaluated on the
    # FULL set with k=5 below, which is the number that gets reported.
    rs = np.random.RandomState(0)
    if len(y_full) > a.search_n:
        idx = np.concatenate([rs.permutation(np.nonzero(y_full == c)[0])[:max(30, int(a.search_n * (y_full == c).mean()))]
                              for c in range(n_cls)])
        idx.sort()
    else:
        idx = np.arange(len(y_full))
    sub, Xs, ys = sub_full.iloc[idx].reset_index(drop=True), Xf_full[idx], y_full[idx]
    log(f"step6 search set: {len(ys)} of {len(y_full)} crowns, k=3")
    out = {"tag": "step6", "feature_set": a.features, "n_features": len(feat), "search": [], "alternatives": {},
           "search_n": int(a.search_n), "search_k": 3,
           "multi_year": "skipped - 2024 has 34/55/71/213 scenes vs 240/331/428/286 for 2023 in these "
                         "four orders, so it would reintroduce the acquisition-set confound",
           "best": None, "final": {}}
    os.makedirs(FIG_DIR, exist_ok=True)

    # tuning is done on GENUS under block1km: the deliverable level with the most headroom
    rng = np.random.RandomState(0)
    if n_cls < 2 or len(np.unique(ys)) < 2:
        out["error"] = f"only {len(np.unique(ys))} genus class present - nothing to tune"
        log(f"ABORT: {out['error']}")
        save(a.out, out)
        return out
    base = _cv_macro_f1(lambda: _hgb(max_iter=a.iters), Xs, ys, sub, "block1km", n_cls, 3)
    if base is None:
        out["error"] = "no usable folds on the search set (every fold had <2 classes)"
        log(f"ABORT: {out['error']}")
        save(a.out, out)
        return out
    out["search"].append({"params": {"max_iter": a.iters, "note": "current default"}, "macro_f1": base})
    log(f"== step6 baseline genus block1km macro-F1 {base:.4f}")
    best = (base, {"max_iter": a.iters})
    for i in range(a.n_configs):
        p = {k: v[rng.randint(len(v))] for k, v in PARAM_GRID.items()}
        s = _cv_macro_f1(lambda: _hgb(**p), Xs, ys, sub, "block1km", n_cls, 3)
        out["search"].append({"params": p, "macro_f1": s})
        flag = ""
        if s is None:
            log(f"   config {i+1:2d}/{a.n_configs} produced no usable folds, skipped")
            continue
        if s > best[0]:
            best = (s, p); flag = "  <-- best"
        log(f"   config {i+1:2d}/{a.n_configs} macro-F1 {s:.4f}{flag}  {p}")
        save(a.out + ".partial.json", out)
    out["best"] = {"params": best[1], "macro_f1": best[0], "gain_vs_default": best[0] - base}
    log(f"== step6 best macro-F1 {best[0]:.4f} (default {base:.4f}, gain {best[0]-base:+.4f}) {best[1]}")

    for name, m in _alt_models().items():
        from sklearn.base import clone
        s = _cv_macro_f1(lambda: clone(m), Xs, ys, sub, "block1km", n_cls, 3)
        out["alternatives"][name] = s
        log(f"== step6 alternative {name:14s} genus block1km macro-F1 "
            + (f"{s:.4f}" if s is not None else "n/a"))
        save(a.out + ".partial.json", out)

    # the tuned model, at every level, with confusion matrices
    for lvl in LEVELS:
        yy, ll, okk = tg[lvl]
        ss = df[okk].reset_index(drop=True)
        out["final"][lvl] = {}
        for scheme in ("block1km", "lodo"):
            P, sc = run_cv_oof(X[okk], yy[okk], ss, scheme, len(ll), a.k, a.iters,
                               model=lambda seed, iters, p=best[1]: _hgb(**p))
            r = score(yy[okk], P, sc, len(ll))
            out["final"][lvl][scheme] = r
            if not r:
                continue
            log(f"== step6 TUNED {lvl:14s} {scheme:9s} OA {r['oa']:.3f} BA {r['balanced_acc']:.3f} F1 {r['macro_f1']:.3f}")
            save_oof(f"step6_{lvl}_{scheme}", ss["lab"].values, yy[okk], P, ll, sc)
            fig_confusion("step6", yy[okk], P, sc, ll,
                          f"{lvl.replace('_',' ')} — tuned — {scheme}",
                          f"step6: {int(sc.sum()):,} crowns, {len(feat)} features\n"
                          f"OA {r['oa']:.3f}   balanced accuracy {r['balanced_acc']:.3f}   macro-F1 {r['macro_f1']:.3f}\n"
                          f"tuned: {best[1]}",
                          os.path.join(FIG_DIR, f"step6_cm_{lvl}_{scheme}.png"))
        save(a.out + ".partial.json", out)
    save(a.out, out)
    return out


# ---------------------------------------------------------------------------------------------
# STEP 7 - dedicated binaries for the two-group contrasts
# ---------------------------------------------------------------------------------------------
# The oak-vs-eucalypt and deciduous-vs-evergreen matrices in output/confusion/ were derived from the
# 43-class species model, either by restricting its probabilities to two groups ("forced choice") or
# by letting it answer freely. Step 1 showed that training directly at a level beats aggregating it,
# so these two contrasts deserve their own models before any number from them is quoted.
def step7(a):
    df, feat, _ = load_all(a)
    X = df[feat].values.astype(np.float32)
    XY = np.c_[df["cx"].values, df["cy"].values].astype(np.float32)
    gen = df["sp_list"].str.split("_").str[0].values
    os.makedirs(FIG_DIR, exist_ok=True)
    out = {"tag": "step7", "n": int(len(df)), "contrasts": {}}

    specs = {
        "oak_vs_eucalypt": (np.isin(gen, ["Quercus", "Eucalyptus"]),
                            lambda g: (g == "Eucalyptus").astype(int),
                            np.array(["Quercus", "Eucalyptus"])),
        "deciduous_vs_evergreen": (np.ones(len(df), bool),
                                   lambda g: np.isin(g, list(NATIVE_GENERA) + list(CONIFER_GENERA)).astype(int),
                                   np.array(["deciduous", "evergreen"])),
    }
    for name, (sel, ymap, labs) in specs.items():
        sub = df[sel].reset_index(drop=True)
        ys = ymap(gen[sel])
        Xs, XYs = X[sel], XY[sel]
        maj = float(pd.Series(ys).value_counts(normalize=True).max())
        out["contrasts"][name] = {"n": int(sel.sum()), "majority_oa": maj,
                                  "counts": {str(l): int((ys == i).sum()) for i, l in enumerate(labs)}, "cv": {}}
        log(f"{name}: {sel.sum()} crowns, counts {out['contrasts'][name]['counts']}, majority {maj:.3f}")
        fig_spectra(sub, ys, labs, f"Seasonal NDVI \u2014 {name.replace('_', ' ')}",
                    f"step7: {int(sel.sum()):,} crowns",
                    os.path.join(FIG_DIR, f"step7_spectra_{name}.png"))
        for scheme in SCHEMES:
            for fs, Xf in (("planetscope", Xs), ("xy_only", XYs)):
                P, sc = run_cv_oof(Xf, ys, sub, scheme, 2, a.k, a.iters)
                r = score(ys, P, sc, 2)
                out["contrasts"][name]["cv"][f"{scheme}|{fs}"] = r
                if not r:
                    continue
                log(f"== step7 {name:24s} {scheme:9s} {fs:12s} OA {r['oa']:.3f} BA {r['balanced_acc']:.3f}")
                if fs == "planetscope":
                    save_oof(f"step7_{name}_{scheme}", sub["lab"].values, ys, P, labs, sc)
                    fig_confusion("step7", ys, P, sc, labs,
                                  f"{name.replace('_', ' ')} \u2014 dedicated binary \u2014 {scheme}",
                                  f"step7: {int(sc.sum()):,} crowns, trained directly on this contrast\n"
                                  f"OA {r['oa']:.3f}   balanced accuracy {r['balanced_acc']:.3f}   "
                                  f"(majority {maj:.3f})",
                                  os.path.join(FIG_DIR, f"step7_cm_{name}_{scheme}.png"))
            save(a.out + ".partial.json", out)
    save(a.out, out)
    return out


STEPS = {"step1": step1, "step2": step2, "step3": step3, "step4": step4, "step5": step5,
         "step6": step6, "step7": step7}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=sorted(STEPS))
    p.add_argument("--orders", required=True)
    p.add_argument("--years", default="2023")
    p.add_argument("--cv", default="block1km,lodo")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--iters", type=int, default=150)
    p.add_argument("--min_obs", type=int, default=3)
    p.add_argument("--min_n", type=int, default=300)
    p.add_argument("--n_configs", type=int, default=20)
    p.add_argument("--search_n", type=int, default=30000)
    p.add_argument("--features", choices=("composites", "all", "pheno_only"), default="composites")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    STEPS[a.step](a)


if __name__ == "__main__":
    main()
