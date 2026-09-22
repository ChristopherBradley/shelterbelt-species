"""Schematic phylogeny of the Canberra study oaks, coloured by phenological control class.

NOT an inferred tree. The topology is drawn from published oak phylogenetics — Hipp et al.
2020 (New Phytologist 226: 1198-1212, RAD-seq, ~250 species) and Denk & Grimm 2010 — and is
a CLADOGRAM: branch lengths carry no information and no divergence time is implied. Only the
nesting of subgenera, sections and the Old-World/New-World split within section Quercus is
asserted, all of which are well supported in those sources.

Tips are the 20 Quercus taxa present in the ACT crown layer, including the low-replication
ones, because the point of the figure is to show where the sampling is thin relative to the
phylogeny. Marker area scales with crown count; the ring marks whether the species survived
the WODN imagery gap with a usable phenology fit.

Colour = phenological control class, a LITERATURE PRIOR from provenance climate (Way &
Montgomery 2015), not a measurement from this project.

Usage: python -m treespec.oak_phylogeny_fig
"""
import os
import numpy as np
import pandas as pd

OUT = "output/figures/fig11_oak_phylogeny_control.png"
SUMMARY = "/scratch/xe2/jb5097/tree-species-full-nora/growth/species_pheno_summary.csv"

# (subgenus, section, clade-within-section, species)  — topology per Hipp et al. 2020
TAXA = [
    ("Cerris",  "sect. Ilex",    "",              "Quercus_ilex"),
    ("Cerris",  "sect. Cerris",  "",              "Quercus_suber"),
    ("Cerris",  "sect. Cerris",  "",              "Quercus_cerris"),
    ("Cerris",  "sect. Cerris",  "",              "Quercus_acutissima"),
    ("Quercus", "sect. Lobatae", "",              "Quercus_phellos"),
    ("Quercus", "sect. Lobatae", "",              "Quercus_palustris"),
    ("Quercus", "sect. Lobatae", "",              "Quercus_coccinea"),
    ("Quercus", "sect. Lobatae", "",              "Quercus_rubra"),
    ("Quercus", "sect. Lobatae", "",              "Quercus_borealis"),
    ("Quercus", "sect. Quercus", "Old World",     "Quercus_robur"),
    ("Quercus", "sect. Quercus", "Old World",     "Quercus_canariensis"),
    ("Quercus", "sect. Quercus", "Old World",     "Quercus_lusitanica"),
    ("Quercus", "sect. Quercus", "New World",     "Quercus_montana"),
    ("Quercus", "sect. Quercus", "New World",     "Quercus_bicolor"),
    ("Quercus", "sect. Quercus", "New World",     "Quercus_macrocarpa"),
    ("Quercus", "sect. Quercus", "New World",     "Quercus_gambelii"),
    ("Quercus", "sect. Quercus", "New World",     "Quercus_lobata"),
    ("Quercus", "sect. Quercus", "New World",     "Quercus_douglasii"),
    ("Quercus", "sect. Quercus", "New World",     "Quercus_engelmannii"),
]
CONTROL_COLOR = {
    "photoperiod":                "#1f4fd8",
    "photoperiod-leaning":        "#5b9bd5",
    "temperature":                "#eb6834",
    "temperature (drought-cued)": "#a83a10",
    "evergreen":                  "#1baf7a",
    "semi-evergreen":             "#7fb069",
    "unknown":                    "#9a9a95",
}
INK, INK2, INK3, GRID = "#0b0b0b", "#52514e", "#8a8a85", "#d8d8d4"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    s = pd.read_csv(SUMMARY, index_col=0) if os.path.exists(SUMMARY) else pd.DataFrame()
    df = pd.DataFrame(TAXA, columns=["subgenus", "section", "clade", "sp"])
    for c in ("n", "usable", "ctl", "eos", "los", "ret"):
        df[c] = df.sp.map(s[c]) if len(s) and c in s else np.nan
    df["ctl"] = df.ctl.fillna("unknown")
    df["n"] = df.n.fillna(0)

    # ---- layout: tips evenly spaced, internal nodes at the mean of their children
    df = df.iloc[::-1].reset_index(drop=True)          # first taxon at the top
    df["ypos"] = np.arange(len(df), dtype=float)
    X_TIP, X_CLADE, X_SECT, X_SUBG, X_ROOT = 4.0, 3.1, 2.2, 1.2, 0.3

    fig, ax = plt.subplots(figsize=(11.5, 8.6))
    ax.set_xlim(0, 9.4)
    ax.set_ylim(-3.2, len(df) + 0.6)
    ax.axis("off")

    def hline(x0, x1, y, **kw):
        ax.plot([x0, x1], [y, y], solid_capstyle="butt", **kw)

    def vline(x, y0, y1, **kw):
        ax.plot([x, x], [y0, y1], solid_capstyle="butt", **kw)

    lw = dict(color=INK2, lw=1.5, zorder=1)
    sect_y = {}
    for (sub, sect, clade), g in df.groupby(["subgenus", "section", "clade"], sort=False):
        xs = X_CLADE if clade else X_SECT
        for _, r in g.iterrows():
            hline(xs, X_TIP, r.ypos, **lw)
        if len(g) > 1:
            vline(xs, g.ypos.min(), g.ypos.max(), **lw)
        ymid = g.ypos.mean()
        if clade:
            hline(X_SECT, xs, ymid, **lw)
            ax.text(xs - 0.06, ymid + 0.34, clade, fontsize=7.5, color=INK3, ha="right", style="italic")
        sect_y.setdefault((sub, sect), []).append(ymid)

    subg_y = {}
    for (sub, sect), ys in sect_y.items():
        ymid = float(np.mean(ys))
        if len(ys) > 1:
            vline(X_SECT, min(ys), max(ys), **lw)
        hline(X_SUBG, X_SECT, ymid, **lw)
        ax.text(X_SECT - 0.06, ymid + 0.36, sect, fontsize=8.5, color=INK2, ha="right")
        subg_y.setdefault(sub, []).append(ymid)

    root = []
    for sub, ys in subg_y.items():
        ymid = float(np.mean(ys))
        if len(ys) > 1:
            vline(X_SUBG, min(ys), max(ys), **lw)
        hline(X_ROOT, X_SUBG, ymid, **lw)
        ax.text(X_SUBG - 0.06, ymid + 0.42, f"subg. {sub}", fontsize=9.5, color=INK, ha="right", weight="semibold")
        root.append(ymid)
    vline(X_ROOT, min(root), max(root), **lw)
    ax.text(X_ROOT - 0.08, np.mean(root), "Quercus", fontsize=10.5, color=INK, ha="right",
            va="center", weight="semibold", style="italic")

    # ---- tips
    for _, r in df.iterrows():
        col = CONTROL_COLOR.get(r.ctl, CONTROL_COLOR["unknown"])
        n = max(r.n, 1)
        size = 28 + 150 * np.log10(n) / np.log10(4009)
        thin = r.n < 50
        ax.scatter([X_TIP], [r.ypos], s=size, color=col, zorder=3,
                   edgecolor=("white" if not thin else col), linewidth=1.2,
                   alpha=(1.0 if not thin else 0.45))
        name = r.sp.replace("Quercus_", "Q. ")
        ax.text(X_TIP + 0.22, r.ypos, name, fontsize=9.5, va="center",
                color=(INK if not thin else INK3), style="italic",
                weight=("semibold" if r.n >= 300 else "normal"))
        ax.text(6.45, r.ypos, f"{int(r.n):,}" if r.n else "—", fontsize=8.5, va="center",
                ha="right", color=(INK2 if not thin else INK3))
        ret = "" if pd.isna(r.ret) else f"{r.ret:.0%}"
        ax.text(7.25, r.ypos, ret, fontsize=8.5, va="center", ha="right",
                color=("#a83a10" if (pd.notna(r.ret) and r.ret < 0.5) else INK2))
        eos = "" if pd.isna(r.eos) else (pd.Timestamp("2022-07-01") + pd.Timedelta(days=float(r.eos))).strftime("%d %b")
        if r.ctl in ("evergreen", "semi-evergreen"):
            eos = "n/a"
        ax.text(8.9, r.ypos, eos, fontsize=8.5, va="center", ha="right",
                color=(INK3 if eos == "n/a" else INK2))

    for x, lab in ((6.45, "crowns"), (7.25, "usable"), (8.9, "leaf-off (measured)")):
        ax.text(x, len(df) - 0.35, lab, fontsize=8, ha="right", color=INK2, weight="semibold")

    handles = [Line2D([], [], marker="o", ls="", color=c, markersize=8, label=k)
               for k, c in CONTROL_COLOR.items() if k in set(df.ctl)]
    handles += [Line2D([], [], marker="o", ls="", color=INK3, markersize=6, alpha=0.45,
                       label="< 50 crowns (faded)")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.055), frameon=False,
              fontsize=8.5, ncol=4, title="phenological control (literature prior)",
              title_fontsize=8.5, borderaxespad=0.0)

    fig.suptitle("The Canberra study oaks on the oak phylogeny", x=0.02, ha="left",
                 fontsize=13.5, weight="semibold", y=0.985)
    fig.text(0.02, 0.945,
             "Schematic cladogram after Hipp et al. 2020 (New Phytologist 226: 1198–1212) and Denk & Grimm 2010. "
             "Branch lengths carry no information; only the nesting is asserted.",
             fontsize=8.5, color=INK2, ha="left")
    fig.text(0.02, 0.922,
             "Colour is a literature prior from provenance climate, not a measurement. "
             "'usable' is the share of crowns with a phenology fit surviving the WODN imagery gap — "
             "red where under half survived.",
             fontsize=8.5, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.905))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=180, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
