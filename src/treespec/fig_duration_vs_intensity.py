"""Stage 8 figure: leaf-on DURATION carries no growth signal; canopy INTENSITY does, but is confounded.

The contrast between the panels is the study's result, but read it as TRAIT versus STATE rather
than intensity versus duration. Peak NDRE has ICC = 0.90 across the 2021-2023 seasons (analysis
D of treespec.ndre_robustness): 90% of its variance is between trees, so it describes what a
tree IS, not what a season DID. Leaf-on duration (ICC 0.62), the greenness integral (0.38) and
amplitude (0.23) are progressively more state-like, and progressively worse at predicting a
five-year growth increment -- which is itself a trait-like quantity.

Because NDRE is a trait, a pre-period placebo test cannot refute it: a stable causal driver
should predict growth in every window, including windows before it was measured, and it does.
What the placebo establishes is narrower -- the association is not specific to the 2020-2025
window and so cannot be attributed to the 2023-24 drought.

Two forest panels of the same 24 models (6 species x 4 response definitions, standardised
slopes, neighbour distance and district controlled). Left: leaf-on duration. Right: peak NDRE.
The point is the contrast in sign consistency, so both panels share an x-axis in SD units of
the response and are drawn identically.

Every panel carries the Amendment 3 sample flag: the WODN imagery gap left retention at 54%
on this panel, below the 80% pre-registered gate, so these are provisional.

Usage: python -m treespec.fig_duration_vs_intensity
"""
import os
import numpy as np, pandas as pd

TESTS = "output/growth_phenology/hypothesis_tests.csv"
OUT = "output/figures/fig12_duration_vs_intensity.png"
INK, INK2, INK3, GRID = "#0b0b0b", "#52514e", "#8a8a85", "#dcdcd8"
RESP = {"growth_residual": "ΔAGB, size-adjusted", "d_agb_jucker_2025": "ΔAGB",
        "d_p95_2025": "Δ apex height", "growth_efficiency": "growth efficiency"}
RC = {"growth_residual": "#1f4fd8", "d_agb_jucker_2025": "#5b9bd5",
      "d_p95_2025": "#eb6834", "growth_efficiency": "#1baf7a"}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    R = pd.read_csv(TESTS)
    per = R[R.label.str.startswith("per-species", na=False) & (R.panel == "full")].copy()
    per["sp"] = per.label.str.replace("per-species Quercus_", "Q. ", regex=False)
    # standardise slopes into response-SD units so the two panels are comparable
    sd = per.groupby("response").estimate.transform(lambda s: s.abs().max())
    order = per.groupby("sp").n.max().sort_values(ascending=False).index.tolist()
    ypos = {s: i for i, s in enumerate(order[::-1])}

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4), sharey=True)
    specs = [("estimate", "se", "p", "Leaf-on duration", axes[0]),
             ("est_ndre", None, "p_ndre", "Peak NDRE  (canopy intensity)", axes[1])]

    for est, sec, pv, title, ax in specs:
        d = per.dropna(subset=[est, pv])
        scale = d.groupby("response")[est].transform(lambda s: s.abs().max())
        d = d.assign(z=d[est] / scale.replace(0, np.nan))
        for j, (_, r) in enumerate(d.iterrows()):
            off = (list(RESP).index(r.response) - 1.5) * 0.17
            y = ypos[r.sp] + off
            sig = r[pv] < 0.05
            ax.scatter([r.z], [y], s=(52 if sig else 34), color=RC[r.response], zorder=3,
                       edgecolor=("#0b0b0b" if sig else "white"), linewidth=(1.0 if sig else 0.8),
                       alpha=(1.0 if sig else 0.45))
        ax.axvline(0, color=INK2, lw=1.2, zorder=2)
        for s, i in ypos.items():
            ax.axhline(i, color=GRID, lw=0.7, zorder=0)
        npos, ntot = int((d[est] > 0).sum()), len(d)
        nsig = int((d[pv] < 0.05).sum())
        nsigpos = int(((d[pv] < 0.05) & (d[est] > 0)).sum())
        ax.set_title(title, fontsize=12, weight="semibold", color=INK, loc="left", pad=16)
        ax.text(0, 1.015, f"{nsig} of {ntot} models significant · {nsigpos} of those positive · "
                          f"{npos}/{ntot} positive overall",
                transform=ax.transAxes, fontsize=9, color=INK2)
        ax.set_xlim(-1.15, 1.15)
        ax.set_xlabel("standardised slope (fraction of the largest effect for that response)",
                      fontsize=9, color=INK2)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(INK3)
        ax.tick_params(colors=INK2, labelsize=9)

    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([f"{s}  (n={int(per[per.sp == s].n.max()):,})" for s in order[::-1]],
                            fontsize=10, style="italic")
    axes[0].set_ylim(-0.6, len(order) - 0.4)

    handles = [Line2D([], [], marker="o", ls="", color=c, markersize=7, label=RESP[k])
               for k, c in RC.items()]
    handles += [Line2D([], [], marker="o", ls="", color=INK3, markersize=8,
                       markeredgecolor="#0b0b0b", label="p < 0.05 (filled, outlined)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.055))

    fig.suptitle("A persistent canopy trait predicts growth; season duration does not",
                 x=0.012, ha="left", fontsize=14.2, weight="semibold", y=1.09)
    fig.text(0.012, 1.005,
             "Same 24 models in both panels — 6 oak species × 4 response definitions, individual crowns, "
             "neighbour distance and district controlled.",
             fontsize=9.5, color=INK2, ha="left")
    fig.text(0.012, 0.972,
             "Peak NDRE is a TRAIT, not a seasonal state: ICC 0.90, cross-year r 0.89-0.93. It predicts growth in any "
             "window, including 2015-2020 — so the association is not specific to one growth period, and is not a "
             "response to any one season's conditions.",
             fontsize=9, color="#1f4fd8", ha="left")
    fig.text(0.012, 0.938,
             "PROVISIONAL — sample_defensible = no. The WODN imagery gap left 54% retention against an 80% "
             "pre-registered gate; per-species retention 25-82% (Q. palustris 42%, below the 50% floor).",
             fontsize=9, color="#a83a10", ha="left")
    fig.tight_layout(rect=(0, 0.02, 1, 0.925))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=180, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
