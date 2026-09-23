"""Growth by species across the WHOLE crown layer, not just the oaks, 2020 -> 2025.

SCOPE. `fig_growth_by_species` covers the 11k oaks of prompt4. This covers all 92,761
crowns in `all_crowns_lidar_features.parquet`, keeps every species with more than
MIN_N crowns surviving QA, and colours each by leaf habit so the deciduous /
evergreen / conifer contrast is readable without knowing the flora.

WHICH EPOCH PAIR. The primary figure is the 2020 -> 2025 pair only. The 2015
acquisition does in fact cover 97.7% of crowns, so the three-epoch fitted rate is
also produced (`..._rate.png`), but the pair is what the two flights directly
support and it is what the main figure shows.

THE FLIGHT-PHENOLOGY PROBLEM, and how far it actually reaches. The two flights sit
in different seasons:

    2020   autumn,       13 Apr - 6 May    deciduous crowns senescing or bare
    2025   late summer,  17-21 Feb         deciduous crowns in full leaf

So any measure that responds to leaf presence will read as deciduous "growth" that
is really leaf flush. `fig_growth_flight_bias.py`'s diagnostic shows where that
lands: median canopy COVER rises 0.074 for deciduous against 0.037 for evergreen,
twice as much -- cover is badly exposed. Apex height is not: the median 2020->2025
p95 gain is 0.542 m for deciduous against 0.561 m for evergreen, i.e. deciduous is
if anything slightly LOWER, which is the opposite of what a leaf-flush artefact
would produce. Both responses drawn here are functions of p95 alone (the Jucker
allometry takes p95 and a crown diameter that is fixed across epochs), so neither
inherits the cover bias. That is a reason to read these panels, not a reason to
treat them as clean: a bare autumn crown still returns its apex off wood rather
than foliage, and that residual is not bounded by anything measured here.

Usage: python -m treespec.fig_growth_all_species
"""
import os
import numpy as np, pandas as pd

ALL = "/scratch/xe2/jb5097/tree-species-full-nora/growth/intermediate/all_crowns_lidar_features.parquet"
FIGDIR = "output/figures"
REPORT = "output/growth_phenology/GROWTH_ALL_SPECIES.md"

MIN_N = 1000          # species kept, counted AFTER the QA drop
INK, INK2, INK3, GRID = "#0b0b0b", "#52514e", "#8a8a85", "#dcdcd8"

# Validated as a categorical set (dataviz validate_palette.py, light surface): lightness band,
# chroma floor, CVD separation (worst adjacent dE 11.7 protan / 11.0 tritan), normal-vision floor
# and contrast all PASS. `unknown` is deliberately neutral -- it encodes absence of information --
# so habit is ALSO spelled out beside every species name and identity never rests on colour.
HABIT_COLOR = {"deciduous": "#bf6516", "evergreen": "#0d8a7a",
               "conifer": "#5b4bc4", "unknown": "#8a8a85", "semi": "#a8571f"}
HABIT_FILL = {"deciduous": "#f2dcc4", "evergreen": "#c8e6e0", "conifer": "#d8d4f2",
              "unknown": "#e2e2df", "semi": "#f0d5bf"}
HABIT_ORDER = ["deciduous", "evergreen", "conifer", "unknown", "semi"]

CONIFER_GENERA = {"Pinus", "Cedrus", "Cupressus", "Juniperus", "Picea", "Callitris",
                  "Calocedrus", "Chamaecyparis", "Platycladus", "Sequoiadendron", "Taxodium"}
UNRESOLVED = ("_sp.", "Unknown")      # genus-only or no label: drawn, but marked


def habit_of(row):
    """Leaf habit as four readable classes. The register carries deciduous/evergreen/semi;
    conifer is a gymnosperm cut across `evergreen` and is taken from the genus."""
    if row.genus in CONIFER_GENERA:
        return "conifer"
    h = row.leaf_habit
    return h if h in HABIT_COLOR else "unknown"


def load():
    d = pd.read_parquet(ALL)
    d["qa_flag"] = (d.density_flag_2015 | d.density_flag_2020 | d.density_flag_2025
                    | d.tile_density_flag_2015 | d.hard_surface_flag_2025)
    d["habit"] = d.apply(habit_of, axis=1)
    return d


def panel_sample(d):
    keep = d[~d.qa_flag].copy()
    n = keep.sp_list.value_counts()
    drawn = keep[keep.sp_list.isin(n[n > MIN_N].index)].copy()
    drawn["sp"] = drawn.sp_list.str.replace("_", " ", regex=False)
    drawn["unresolved"] = drawn.sp_list.str.contains("|".join(UNRESOLVED), regex=True)
    return drawn, n


def stats_table(drawn, col):
    g = drawn.dropna(subset=[col]).groupby("sp")
    t = pd.DataFrame({
        "n": g.size(), "median": g[col].median(), "mean": g[col].mean(),
        "q25": g[col].quantile(.25), "q75": g[col].quantile(.75),
        "p05": g[col].quantile(.05), "p95": g[col].quantile(.95),
        "frac_positive": g[col].apply(lambda s: (s > 0).mean()),
        "habit": g.habit.agg(lambda s: s.mode().iat[0]),
        "unresolved": g.unresolved.max(),
    })
    t["iqr"] = t.q75 - t.q25
    return t.sort_values("median", ascending=False)


def draw_panel(ax, drawn, t, col, title, xlabel, show_labels=True):
    order = list(t.index)[::-1]
    for i, sp in enumerate(order):
        v = drawn.loc[drawn.sp == sp, col].dropna().values
        h = t.loc[sp, "habit"]
        edge, fill = HABIT_COLOR[h], HABIT_FILL[h]
        ax.boxplot([v], positions=[i], vert=False, widths=0.62,
                   whis=(5, 95), showfliers=False, patch_artist=True,
                   medianprops=dict(color=INK, lw=2.0),
                   boxprops=dict(facecolor=fill, edgecolor=edge, lw=1.2),
                   whiskerprops=dict(color=edge, lw=1.2), capprops=dict(color=edge, lw=1.2))
        ax.plot(t.loc[sp, "mean"], i, marker="D", ms=4.8, mfc="white", mec=INK, mew=1.2, zorder=5)

    ax.axvline(0, color=INK3, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(range(len(order)))
    if show_labels:
        labs = [f"{sp}{' °' if t.loc[sp,'unresolved'] else ''}" for sp in order]
        ax.set_yticklabels(labs, fontsize=10, style="italic")
        for tick, sp in zip(ax.get_yticklabels(), order):
            tick.set_color(HABIT_COLOR[t.loc[sp, "habit"]])
    else:
        ax.set_yticklabels([])
    ax.set_xlabel(xlabel, fontsize=10.5, color=INK2)
    ax.set_title(title, fontsize=12, color=INK, pad=10, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.7); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=INK2, labelsize=9.5, length=3)
    ax.tick_params(axis="y", length=0)

    # habit spelled out + n, so neither identity nor sample size depends on colour
    xr = ax.get_xlim()
    ax.set_xlim(xr[0], xr[1] + 0.30 * (xr[1] - xr[0]))
    for i, sp in enumerate(order):
        r = t.loc[sp]
        ax.text(ax.get_xlim()[1], i, f"{r.habit}   n={int(r.n):,}", va="center", ha="right",
                fontsize=8.6, color=HABIT_COLOR[r.habit])


FIGS = {
    "delta": dict(
        fname="fig14_growth_all_species_2020_2025.png",
        cols=[("d_p95_2025", "A   Δ apex height, 2020 → 2025", "Δ p95 height over 4.8 yr  (m)", "%.3f", "m"),
              ("d_agb_jucker_2025", "B   Δ biomass, 2020 → 2025", "Δ AGB over 4.8 yr  (kg)", "%.1f", "kg")],
        sub="The pair the two flights directly support: one difference, no model."),
    "rate": dict(
        fname="fig14_growth_all_species_rate.png",
        cols=[("growth_p95_slope", "A   Fitted rate, 2015 · 2020 · 2025", "apex-height rate  (m yr⁻¹)", "%.4f", "m/yr"),
              ("growth_agb_jucker_slope", "B   Fitted rate, 2015 · 2020 · 2025", "AGB rate  (kg yr⁻¹)", "%.2f", "kg/yr")],
        sub="Three-epoch least-squares rate; 2015 covers 97.7% of crowns, so this is available after all."),
}


def flight_bias_panel(ax, d):
    """Where the autumn-2020 / summer-2025 mismatch actually lands.

    Cover, crown volume, apex height and biomass have completely different units, so they are
    NOT put on a shared axis. Each is expressed as the deciduous median divided by the evergreen
    median of the same quantity: a common, unit-free scale on which 1.0 means the two habits
    changed alike and >1 means deciduous gained more than evergreen over the same interval.
    If the season mismatch were driving the result, every bar would sit well above 1.0.
    """
    sub = d[~d.qa_flag & d.habit.isin(["deciduous", "evergreen"])]
    g = sub.groupby("habit")
    MEAS = [("canopy cover", "d_cover_2025", "leaf presence — fully exposed"),
            ("crown volume", "d_crown_volume_2025", "leaf presence — exposed"),
            ("apex height (p95)", "d_p95_2025", "wood — what panels A/B use"),
            ("biomass (Jucker)", "d_agb_jucker_2025", "a function of p95 alone")]
    rows = []
    for name, col, note in MEAS:
        de, ev = g.get_group("deciduous")[col].median(), g.get_group("evergreen")[col].median()
        rows.append((name, de / ev if ev else np.nan, de, ev, note))

    y = np.arange(len(rows))[::-1]
    xmax = max(r[1] for r in rows) * 1.95
    ax.set_xlim(0, xmax)
    pad, pad2 = 0.018 * xmax, 0.135 * xmax     # offsets in data units, so they scale with the axis
    for (name, ratio, de, ev, note), yi in zip(rows, y):
        exposed = ratio > 1.25
        c = HABIT_COLOR["deciduous"] if exposed else HABIT_COLOR["evergreen"]
        f = HABIT_FILL["deciduous"] if exposed else HABIT_FILL["evergreen"]
        ax.barh(yi, ratio, height=0.52, color=f, edgecolor=c, lw=1.3, zorder=3)
        ax.text(ratio + pad, yi, f"{ratio:.2f}×", va="center", ha="left",
                fontsize=10, color=c, fontweight="bold")
        ax.text(ratio + pad2, yi, note, va="center", ha="left", fontsize=8.6, color=INK3)

    ax.axvline(1.0, color=INK, lw=1.3, zorder=4)
    ax.text(1.0 + pad, len(rows) - 0.42, "habits changed alike", fontsize=8.8, color=INK2, ha="left")
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=10.5, color=INK)
    ax.set_xlabel("deciduous median change ÷ evergreen median change, 2020 → 2025",
                  fontsize=9.8, color=INK2)
    ax.grid(axis="x", color=GRID, lw=0.7); ax.set_axisbelow(True)
    for sp_ in ("top", "right", "left"):
        ax.spines[sp_].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=INK2, labelsize=9.5, length=3); ax.tick_params(axis="y", length=0)


def write_report(d, drawn, n_all, tables):
    L = ["# Growth by species — all crowns, 2020 → 2025\n",
         "Generated by `python -m treespec.fig_growth_all_species`. "
         "Figures: `output/figures/fig14_growth_all_species_2020_2025.png` (the pair), "
         "`…_rate.png` (three-epoch fit), `…_flightbias.png` (the diagnostic).\n",
         "## Sample\n", "| | crowns |", "|---|---|",
         f"| all crowns in the layer | {len(d):,} |",
         f"| − LiDAR quality flags | −{int(d.qa_flag.sum()):,} |",
         f"| − species with n ≤ {MIN_N:,} after QA | −{int((~d.qa_flag).sum() - len(drawn)):,} |",
         f"| **drawn** | **{len(drawn):,}** across {drawn.sp.nunique()} species |\n",
         f"Species threshold is applied **after** the QA drop, so it reflects the sample actually "
         f"used. Two labels are not resolved to species and are marked ° wherever they appear — "
         f"*Eucalyptus sp.* and *Unknown sp.* — because their boxes are mixtures, not taxa.\n",
         "## Epoch coverage — no structural gap\n", "| epoch | crowns with p95 | |", "|---|---:|---|"]
    for e in (2015, 2020, 2025):
        c = d[f"p95_{e}"].notna()
        L.append(f"| {e} | {c.sum():,} | {c.mean():.1%} |")
    L.append(f"| 2020 **and** 2025 (the pair) | {(d.p95_2020.notna()&d.p95_2025.notna()).sum():,} | "
             f"{(d.p95_2020.notna()&d.p95_2025.notna()).mean():.1%} |")
    L.append(f"| all three | {int((d.n_epochs_valid_p95==3).sum()):,} | "
             f"{(d.n_epochs_valid_p95==3).mean():.1%} |\n")
    L.append("2015 height **is** extracted for 97.7% of crowns, so the three-epoch fitted rate is "
             "available for the whole layer, not only for the oaks.\n")

    L.append("## The flight-season question\n")
    L.append("| flight | window | deciduous crowns |\n|---|---|---|")
    L.append(f"| 2020 | {d.season_2020.mode().iat[0]} | senescing or bare |")
    L.append(f"| 2025 | {d.season_2025.mode().iat[0]} | full leaf |\n")
    sub = d[~d.qa_flag & d.habit.isin(["deciduous", "evergreen", "conifer"])]
    g = sub.groupby("habit")
    L.append("| habit | n | median Δ cover | median Δ p95 (m) |\n|---|---:|---:|---:|")
    for h in ["deciduous", "evergreen", "conifer"]:
        if h in g.groups:
            s = g.get_group(h)
            L.append(f"| {h} | {len(s):,} | {s.d_cover_2025.median():+.4f} | {s.d_p95_2025.median():+.3f} |")
    L.append("\n**Read this before the rankings.** Canopy cover behaves exactly as the season "
             "mismatch predicts — deciduous crowns gain about twice the cover evergreen ones do, "
             "which is leaf flush, not growth. Apex height does not: the deciduous median gain is "
             "slightly *smaller* than the evergreen one, the opposite of the artefact's direction. "
             "Both responses plotted here are functions of p95 alone — the Jucker allometry takes "
             "p95 and a crown diameter fixed across epochs — so neither carries the cover bias. "
             "A residual remains that this cannot bound: an autumn crown returns its apex off wood "
             "rather than foliage. Treat the deciduous/evergreen *contrast* as indicative, and the "
             "within-habit rankings as the firmer part.\n")

    for key, (ts, F) in tables.items():
        L.append(f"\n## {F['sub']}\n")
        for (col, title, _, fmt, unit), t in zip(F["cols"], ts):
            L.append(f"### {title.split('   ')[1]} — `{col}` ({unit})\n")
            L.append("| rank | species | habit | n | median | mean | IQR | 5–95% | % growing |")
            L.append("|---:|---|---|---:|---:|---:|---:|---|---:|")
            for i, (sp, r) in enumerate(t.iterrows(), 1):
                mark = " °" if r.unresolved else ""
                L.append(f"| {i} | *{sp}*{mark} | {r.habit} | {int(r.n):,} | {fmt % r['median']} | "
                         f"{fmt % r['mean']} | {fmt % r.iqr} | {fmt % r.p05} – {fmt % r.p95} | "
                         f"{100*r.frac_positive:.0f}% |")
            L.append("")
    open(REPORT, "w").write("\n".join(L))
    print("wrote", REPORT)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    os.makedirs(FIGDIR, exist_ok=True)
    d = load()
    drawn, n_all = panel_sample(d)
    print(f"{len(d):,} crowns -> {len(drawn):,} drawn, {drawn.sp.nunique()} species over n={MIN_N}")

    tables = {}
    for key, F in FIGS.items():
        ts = [stats_table(drawn, c[0]) for c in F["cols"]]
        tables[key] = (ts, F)
        nsp = drawn.sp.nunique()
        fig, axes = plt.subplots(1, 2, figsize=(15.2, 1.05 + 0.44 * nsp))
        for ax, (col, title, xlabel, _, _), t, first in zip(axes, F["cols"], ts, [True, False]):
            draw_panel(ax, drawn, t, col, title, xlabel, show_labels=True)

        habits = [h for h in HABIT_ORDER if h in set(drawn.habit)]
        handles = [Patch(facecolor=HABIT_FILL[h], edgecolor=HABIT_COLOR[h], label=h) for h in habits]
        handles += [Line2D([], [], color=INK, lw=2.0, label="median (rank order)"),
                    Line2D([], [], marker="D", ls="none", mfc="white", mec=INK, mew=1.2, ms=5.2, label="mean"),
                    Line2D([], [], ls="none", label="°  label not resolved to species")]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
                   fontsize=9.5, labelcolor=INK2, bbox_to_anchor=(0.5, -0.004))
        fig.suptitle("Growth by species, all crowns — individual trees, ranked by median",
                     fontsize=14, color=INK, x=0.045, ha="left", y=0.995)
        fig.text(0.045, 0.962,
                 f"{F['sub']}  Each panel ranked independently by its own median. Box = IQR, whiskers "
                 f"= 5th–95th percentile, outliers not drawn.  {len(drawn):,} crowns, {nsp} species "
                 f"with n > {MIN_N:,} after QA.",
                 fontsize=9.5, color=INK2, ha="left")
        fig.text(0.045, 0.938,
                 "2020 flight is autumn, 2025 late summer — deciduous crowns were part-bare in 2020. "
                 "Canopy cover is badly exposed to that; apex height, which is what both panels use, is not "
                 "(see the diagnostic figure).",
                 fontsize=9.2, color=HABIT_COLOR["deciduous"], ha="left")
        fig.tight_layout(rect=[0, 0.035, 1, 0.925])
        out = os.path.join(FIGDIR, F["fname"])
        fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("wrote", out)

    fig, ax = plt.subplots(figsize=(9.6, 3.6))
    flight_bias_panel(ax, d)
    fig.suptitle("The autumn-2020 / summer-2025 mismatch reaches cover, not apex height",
                 fontsize=13, color=INK, x=0.015, ha="left", y=1.02)
    fig.text(0.015, 0.945, "2020 was flown 13 Apr–6 May (deciduous senescing or bare); 2025 on 17–21 Feb (full leaf). Each quantity is shown as the\ndeciduous median change over the evergreen one, so the four units are comparable.", fontsize=9.3, color=INK2, ha="left", va="top")
    fig.tight_layout(rect=[0, 0, 1, 0.83])
    out = os.path.join(FIGDIR, "fig14_growth_all_species_flightbias.png")
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out)

    write_report(d, drawn, n_all, tables)
    return d, drawn, tables


if __name__ == "__main__":
    main()
