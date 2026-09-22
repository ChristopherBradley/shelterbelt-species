"""Confusion matrices at every taxonomic level, from the saved p4 out-of-fold probabilities.

Run:  python -m treespec.confusion [block1km,lodo,random]

p4 stores, per CV scheme, the out-of-fold 43-class species probability for every crown
(scratch/features/p4_oof_<scheme>.npz). Aggregating those columns gives genus, leaf habit and
native/exotic predictions for free, so every level below comes from ONE model and ONE set of
folds - no retraining, and the levels are directly comparable because they share the folds.

Caveat carried into every caption: the coarse levels here are the 43-class model's probabilities
summed into coarser bins. A model trained directly at that level does better (p4 genus macro-F1
0.397 direct vs 0.258 aggregated under block1km), so these matrices are a LOWER bound on what a
genus- or native/exotic-level product would deliver. Direct-model matrices need `pilots p8`.

Outputs: output/confusion/cm_<level>_<scheme>.csv  (counts, true rows x predicted cols)
         output/confusion/cm_<level>_<scheme>.png  (row-normalised recall)
         output/confusion/top_confusions.csv       (ranked off-diagonal mass, all levels/schemes)
         output/confusion/SUMMARY.md
"""
import os
import sys

import numpy as np
import pandas as pd

from treespec import paths
from treespec.pilots import NATIVE_GENERA, CONIFER_GENERA

OUT_DIR = "output/confusion"
SCHEMES = ["block1km", "lodo", "random"]
LEVELS = ["species", "genus", "leaf_habit", "native_exotic"]

# viz.py palette: sequential is ONE hue light->dark (never a rainbow); ink tokens carry the text.
C1 = "#2a78d6"
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8a85"
GRID = "#e4e4e0"

SCHEME_NOTE = {
    "block1km": "1 km blocked CV \u2014 train blocks still adjacent to test",
    "lodo": "leave-one-district-out \u2014 honest spatial transfer",
    "random": "random CV \u2014 inflated by planting-location leakage",
}


def log(*a):
    print(*a, flush=True)


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 160, "savefig.dpi": 160, "figure.facecolor": "white", "axes.facecolor": "white",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10.5,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.grid": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.25,
    })
    return plt


def _ramp():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("seq", ["#ffffff", "#d7e4f7", "#9dc0ec", C1, "#14407a"])


def short(sp):
    """Eucalyptus_mannifera -> E. mannifera; keeps the genus block readable at 43 ticks."""
    g, _, s = sp.partition("_")
    return f"{g[0]}. {s}" if s else g


def levels_from_species(species):
    """Map the 43 species columns onto each coarser level: {level: (col_index, labels)}."""
    genus = np.array([s.split("_")[0] for s in species])
    out = {"species": (np.arange(len(species)), np.array([short(s) for s in species]))}

    g_lab, g_idx = np.unique(genus, return_inverse=True)
    out["genus"] = (g_idx, g_lab)

    hab_lab = np.array(["evergreen native", "conifer", "deciduous exotic"])
    hab = np.where(np.isin(genus, list(NATIVE_GENERA)), 0,
                   np.where(np.isin(genus, list(CONIFER_GENERA)), 1, 2))
    out["leaf_habit"] = (hab, hab_lab)

    nat = np.isin(genus, list(NATIVE_GENERA)).astype(int)
    out["native_exotic"] = (nat, np.array(["exotic", "native"]))
    return out


def aggregate(P, col_index, n_out):
    """Sum species probability columns into the coarser level's columns."""
    A = np.zeros((len(P), n_out), np.float32)
    np.add.at(A.T, col_index, P.T)
    return A


def species_order(species):
    """Order species by genus then epithet so the matrix shows within-genus blocks on the diagonal."""
    return np.array(sorted(range(len(species)), key=lambda j: (species[j].split("_")[0], species[j])))


def plot_cm(cm, labels, title, subtitle, path, group_of=None, col_labels=None):
    """Row-normalised (recall) heatmap. Cells annotated only when the matrix is small enough to read.

    col_labels lets the matrix be non-square, which the unrestricted two-group contrast needs: its
    columns carry an extra "other genus" bucket that is not one of the row classes.
    """
    plt = _style()
    n = len(labels)
    nc = cm.shape[1]
    cols = list(col_labels) if col_labels is not None else list(labels)
    rows = cm.sum(1, keepdims=True)
    R = np.divide(cm, rows, out=np.zeros_like(cm, float), where=rows > 0)

    side = max(3.6, min(13.0, 0.30 * n + 2.6))
    fig, ax = plt.subplots(figsize=(0.30 * nc + 4.2 if nc <= 6 else side + 1.6, side + 0.9))
    im = ax.imshow(R, cmap=_ramp(), vmin=0, vmax=1, interpolation="nearest")

    ax.set_xticks(range(nc)); ax.set_yticks(range(n))
    ax.set_xticklabels(cols, rotation=0 if nc <= 4 else 90, fontsize=8.5 if nc <= 20 else 6.5)
    ax.set_yticklabels([f"{l}  ({int(r)})" for l, r in zip(labels, rows.ravel())],
                       fontsize=8.5 if n <= 20 else 6.5)
    ax.set_xlabel("predicted", labelpad=8); ax.set_ylabel("true  (n crowns)", labelpad=8)

    # separators between genus blocks in the species matrix
    if group_of is not None:
        for b in np.nonzero(np.diff(group_of))[0]:
            ax.axhline(b + 0.5, color=INK3, lw=0.5, alpha=0.55)
            ax.axvline(b + 0.5, color=INK3, lw=0.5, alpha=0.55)

    if n <= 18:
        for i in range(n):
            for j in range(nc):
                if R[i, j] >= 0.005:
                    ax.text(j, i, f"{R[i, j]*100:.0f}", ha="center", va="center",
                            fontsize=7.5 if n <= 12 else 6.5,
                            color="#ffffff" if R[i, j] > 0.55 else INK2)

    # header: offset in POINTS, so the spacing is independent of how tall the matrix is
    n_sub = subtitle.count("\n") + 1
    ax.set_title(title, loc="left", pad=10 + 11.5 * n_sub, color=INK)
    ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction", xytext=(0, 8),
                textcoords="offset points", va="bottom", ha="left", fontsize=8.5, color=INK2)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.04)
    cb.set_label("share of the true class's crowns", fontsize=8.5, color=INK2)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8, color=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Targeted two-group contrasts. Two different questions get asked with the phrase "oak vs eucalypt"
# and they have different answers:
#   UNRESTRICTED - among true oak/eucalypt crowns, what does the full 43-class model actually say?
#     It may answer with a third genus, so the matrix has an "other genus" column. This is the
#     number that applies when the model is run over a city it has not been told anything about.
#   FORCED CHOICE - restrict the probabilities to the two groups and renormalise, i.e. "told it is
#     one of these two, how often is it right?". This is the quantity a two-class signature plot
#     (the Burley slide) speaks to, and it is always the flattering one.
# Neither is a model TRAINED on the two groups; that is p8 and it scores higher again.
# ---------------------------------------------------------------------------------------------
CONTRASTS = {
    "oak_vs_eucalypt": {
        "groups": [("Quercus", lambda g, s: g == "Quercus"), ("Eucalyptus", lambda g, s: g == "Eucalyptus")],
        "note": "Quercus (9,699 crowns) vs Eucalyptus (55,469); the remaining 41 genera are excluded from the rows",
    },
    "deciduous_vs_evergreen": {
        "groups": [("deciduous", lambda g, s: g not in NATIVE_GENERA and g not in CONIFER_GENERA),
                   ("evergreen", lambda g, s: g in NATIVE_GENERA or g in CONIFER_GENERA)],
        "note": "evergreen folds the conifers in with the evergreen natives; every crown is in one group, so this is a collapse, not a restriction",
    },
}


def contrast_matrices(P, y, species, scheme, summary, confusions):
    """Two-group matrices, unrestricted and forced-choice, from the same out-of-fold probabilities."""
    genus = np.array([sp.split("_")[0] for sp in species])
    for name, spec in CONTRASTS.items():
        (n1, f1_), (n2, f2_) = spec["groups"]
        m1 = np.array([f1_(g, sp) for g, sp in zip(genus, species)])
        m2 = np.array([f2_(g, sp) for g, sp in zip(genus, species)])
        grp = np.where(m1, 0, np.where(m2, 1, -1))          # species column -> group
        rows = grp[y] >= 0                                   # crowns belonging to either group
        yt = grp[y][rows]
        labels = np.array([n1, n2])

        # --- unrestricted: the full 43-class argmax, which may land on a third group
        pred_full = grp[P[rows].argmax(1)]
        cm3 = np.zeros((2, 3), np.int64)
        np.add.at(cm3, (yt, np.where(pred_full < 0, 2, pred_full)), 1)
        pd.DataFrame(cm3, index=labels, columns=[n1, n2, "other genus"]).to_csv(
            os.path.join(OUT_DIR, f"cm_{name}_unrestricted_{scheme}.csv"))
        oa3 = float(np.trace(cm3[:, :2]) / cm3.sum())
        rec3 = np.divide(np.diag(cm3[:, :2]), cm3.sum(1), out=np.zeros(2), where=cm3.sum(1) > 0)
        plot_cm(cm3, labels,
                f"{name.replace('_', ' ')} \u2014 unrestricted \u2014 {scheme}",
                f"true class on the rows; the model may still answer with a third genus\n"
                f"{cm3.sum():,} crowns   correct {oa3:.3f}   recall {n1} {rec3[0]:.3f} / {n2} {rec3[1]:.3f}\n"
                f"{SCHEME_NOTE[scheme]}",
                os.path.join(OUT_DIR, f"cm_{name}_unrestricted_{scheme}.png"),
                col_labels=[n1, n2, "other genus"])

        # --- forced choice: restrict the probability mass to the two groups
        A = np.stack([P[rows][:, m1].sum(1), P[rows][:, m2].sum(1)], 1)
        yp = A.argmax(1)
        cm2 = np.zeros((2, 2), np.int64)
        np.add.at(cm2, (yt, yp), 1)
        pd.DataFrame(cm2, index=labels, columns=labels).to_csv(
            os.path.join(OUT_DIR, f"cm_{name}_forced_{scheme}.csv"))
        rec = np.divide(np.diag(cm2), cm2.sum(1), out=np.zeros(2), where=cm2.sum(1) > 0)
        oa2, ba2 = float(np.trace(cm2) / cm2.sum()), float(rec.mean())
        summary.append({"scheme": scheme, "level": f"{name} (forced choice)", "n_classes": 2,
                        "overall_accuracy": round(oa2, 3), "balanced_accuracy": round(ba2, 3),
                        "macro_f1": None})
        summary.append({"scheme": scheme, "level": f"{name} (unrestricted)", "n_classes": 2,
                        "overall_accuracy": round(oa3, 3), "balanced_accuracy": round(float(rec3.mean()), 3),
                        "macro_f1": None})
        plot_cm(cm2, labels,
                f"{name.replace('_', ' ')} \u2014 forced choice \u2014 {scheme}",
                f"probabilities restricted to the two groups and renormalised\n"
                f"{cm2.sum():,} crowns   accuracy {oa2:.3f}   balanced accuracy {ba2:.3f}\n"
                f"{SCHEME_NOTE[scheme]}",
                os.path.join(OUT_DIR, f"cm_{name}_forced_{scheme}.png"))
        log(f"  {name:24s} forced OA {oa2:.3f} BA {ba2:.3f} | unrestricted correct {oa3:.3f} "
            f"(recall {rec3[0]:.3f}/{rec3[1]:.3f})")


def main(schemes):
    os.makedirs(OUT_DIR, exist_ok=True)
    confusions, summary = [], []

    for scheme in schemes:
        f = os.path.join(paths.FEATURES_DIR, f"p4_oof_{scheme}.npz")
        if not os.path.exists(f):
            log(f"SKIP {scheme}: {f} missing"); continue
        d = np.load(f, allow_pickle=True)
        P, y, species = d["P"], d["y"], d["species"].astype(str)
        covered = P.sum(1) > 0
        P, y = P[covered], y[covered]
        log(f"{scheme}: {len(y)} crowns, {len(species)} species")

        contrast_matrices(P, y, species, scheme, summary, confusions)
        maps = levels_from_species(species)
        for level in LEVELS:
            col_index, labels = maps[level]
            n_out = len(labels)
            A = aggregate(P, col_index, n_out)
            yt, yp = col_index[y], A.argmax(1)

            cm = np.zeros((n_out, n_out), np.int64)
            np.add.at(cm, (yt, yp), 1)

            # order species by genus; coarse levels keep their natural order
            if level == "species":
                o = species_order(species)
                cm, labels_o = cm[np.ix_(o, o)], labels[o]
                group_of = np.unique([species[j].split("_")[0] for j in o], return_inverse=True)[1]
            else:
                labels_o, group_of = labels, None

            pd.DataFrame(cm, index=labels_o, columns=labels_o).to_csv(
                os.path.join(OUT_DIR, f"cm_{level}_{scheme}.csv"))

            rec = np.divide(np.diag(cm), cm.sum(1), out=np.zeros(n_out), where=cm.sum(1) > 0)
            prec = np.divide(np.diag(cm), cm.sum(0), out=np.zeros(n_out), where=cm.sum(0) > 0)
            oa = float(np.trace(cm) / cm.sum())
            ba = float(np.mean(rec[cm.sum(1) > 0]))
            f1 = float(np.mean(np.divide(2 * prec * rec, prec + rec,
                                         out=np.zeros(n_out), where=(prec + rec) > 0)))
            summary.append({"scheme": scheme, "level": level, "n_classes": n_out,
                            "overall_accuracy": round(oa, 3), "balanced_accuracy": round(ba, 3),
                            "macro_f1": round(f1, 3)})
            log(f"  {level:14s} {n_out:3d} classes  OA {oa:.3f}  BA {ba:.3f}  macroF1 {f1:.3f}")

            plot_cm(cm, labels_o,
                    f"{level.replace('_', ' ')} confusion \u2014 {scheme}",
                    f"co-registered PlanetScope, 2023, four ACT districts, {len(y):,} crowns\n"
                    f"OA {oa:.3f}   balanced accuracy {ba:.3f}   macro-F1 {f1:.3f}\n"
                    f"{SCHEME_NOTE[scheme]}",
                    os.path.join(OUT_DIR, f"cm_{level}_{scheme}.png"), group_of)

            # every off-diagonal cell carrying >= 30 crowns; ranked by SHARE of the true class,
            # because ranking by raw count just re-discovers that E. mannifera is a third of the data
            off = cm.copy(); np.fill_diagonal(off, 0)
            for i, j in zip(*np.nonzero(off >= 30)):
                confusions.append({"scheme": scheme, "level": level, "true": labels_o[i],
                                   "predicted": labels_o[j], "n": int(off[i, j]),
                                   "n_true_class": int(cm[i].sum()),
                                   "share_of_true_class": round(off[i, j] / cm[i].sum(), 3)})

    if not summary:
        log("nothing produced - no p4 OOF files found"); return
    conf_df = (pd.DataFrame(confusions)
               .sort_values(["scheme", "level", "share_of_true_class"], ascending=[True, True, False]))
    conf_df.to_csv(os.path.join(OUT_DIR, "top_confusions.csv"), index=False)
    confusions = conf_df
    sm = pd.DataFrame(summary)
    sm.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
    write_summary_md(sm, conf_df)
    log(f"\nwrote {OUT_DIR}/")


def write_summary_md(sm, conf):
    lines = [
        "# Confusion matrices by taxonomic level",
        "",
        "Source: out-of-fold probabilities of the p4 43-species model on the co-registered (ts2)",
        "PlanetScope series, 2023, four ACT districts (96,853 crowns). Coarser levels are the",
        "species probabilities summed into coarser bins, so all levels share one model and one set",
        "of folds. A model trained directly at the coarse level scores higher (p4: genus macro-F1",
        "0.397 direct vs 0.258 aggregated, block1km), so the coarse matrices here are a LOWER bound.",
        "",
        "| scheme | level | classes | OA | balanced acc | macro-F1 |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in sm.iterrows():
        f1 = "\u2014" if pd.isna(r.macro_f1) else r.macro_f1   # the two-group contrasts report OA/BA only
        lines.append(f"| {r.scheme} | {r.level} | {r.n_classes} | {r.overall_accuracy} | "
                     f"{r.balanced_accuracy} | {f1} |")
    lines += [
        "",
        "Two-group contrasts come in two flavours. **Forced choice** restricts the probabilities to the",
        "two groups, i.e. the model is told the crown is one of them; this is what a two-class signature",
        "plot speaks to and it always flatters. **Unrestricted** lets the full 43-class model answer, so a",
        "true oak predicted as *Fraxinus* counts as wrong. Neither is a model TRAINED on the contrast.",
        "",
        "Caveat on deciduous vs evergreen: the project's habit mapping calls every *Quercus* deciduous,",
        "but Q. canariensis and Q. lusitanica are semi-evergreen here - and that pair is also the single",
        "largest species confusion (0.56), so some of the deciduous-side error is a label-definition",
        "artefact rather than a model failure.",
    ]
    lines += _direct_model_block()
    for lvl in ["species", "genus"]:
        sel = conf[(conf.scheme == "block1km") & (conf.level == lvl)].head(15)
        lines += ["", f"## Where {lvl} labels go wrong (block1km, ranked by share of the true class)", "",
                  "| true | predicted | n | n in true class | share |", "|---|---|---|---|---|"]
        for _, r in sel.iterrows():
            lines.append(f"| {r.true} | {r.predicted} | {r.n} | {r.n_true_class} | {r.share_of_true_class} |")
    with open(os.path.join(OUT_DIR, "SUMMARY.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def _direct_model_block():
    """Context the matrices above cannot carry on their own.

    The matrices are aggregated from one 43-class model. p6 trained a model DIRECTLY at each level
    and also trained an xy-only control at each level; both belong beside any deliverability claim -
    the first because aggregation costs real accuracy, the second because a coordinates-only model
    scoring near the imagery model means the imagery is not what is doing the work.
    """
    f = os.path.join("output/experiment/pilots", "p6_v2_2023.json")
    if not os.path.exists(f):
        return []
    import json
    t = json.load(open(f))["targets"]
    lines = ["", "## Aggregated vs directly-trained, and the coordinates-only control (p6, block1km)", "",
             "Balanced accuracy. `xy only` trains on crown coordinates and nothing else: it is the",
             "shortcut control, not a model anyone would ship. Where it sits close to `PlanetScope`,",
             "the imagery is not carrying the result.", "",
             "| level | aggregated (these matrices) | direct model | xy only | majority class |",
             "|---|---|---|---|---|"]
    agg = {"species": 0.209, "genus": 0.278, "leaf_habit": 0.630, "native_exotic": 0.730}
    for lvl in ["native_exotic", "leaf_habit", "genus", "species"]:
        if lvl not in t:
            continue
        cv = t[lvl]["cv"]
        ps = cv.get("block1km|planetscope"); xy = cv.get("block1km|xy_only")
        fmt = lambda m: f"{m['balanced_acc']:.3f}" if isinstance(m, dict) else "-"
        lines.append(f"| {lvl} | {agg.get(lvl, float('nan')):.3f} | {fmt(ps)} | {fmt(xy)} | "
                     f"OA {t[lvl]['majority_class_oa']:.3f} |")
    return lines


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else SCHEMES)
