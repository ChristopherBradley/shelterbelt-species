"""Per-crown growth by oak species, ranked, under two independent growth estimators.

WHY TWO PANELS. "Growth" here has two defensible readings and they are not the same
measurement, so they get a panel each rather than being averaged into one number:

  A  Delta apex height over the LAST epoch pair, 2020 -> 2025 (p95 return height,
     metres over the 4.8-year interval 2020.3 -> 2025.1).  One difference, two epochs,
     no model: whatever happened between 2020 and 2025, including the 2023-24 drought.

  B  Rate fitted across ALL THREE epochs, 2015.7 / 2020.3 / 2025.1 (ordinary least
     squares on p95 against epoch time, metres per year).  Uses the 2015 acquisition
     as well, so it averages over the wet and dry halves of the record and is far less
     sensitive to a single bad epoch -- median fit R2 = 0.93.

They agree on the broad ordering (Spearman on the per-crown values ~0.78) but not
exactly, and where a species moves between the panels that is a result, not noise:
it means the 2020-2025 window differs from that species' decade-long trajectory.

REPLICATION UNIT. Every box is built from individual crowns. Nothing is pre-averaged
to a species mean; the box IS the within-species distribution, which is the quantity
worth looking at, and it is generally wider than the spread between species medians.

SAMPLE, and what is excluded, and why.
  - All crowns carry an arborist-register label that agrees with the crown layer
    (`agree` is true for the whole oak panel), so gross label errors are already out.
  - Crowns flagged for LiDAR quality are dropped: anomalous return density in any
    epoch, anomalous pre-thin density in the 2015 tile, or a hard-surface return in
    2025.  These flags carry 55% of the |dh| > 3 m crowns against a 20% base rate --
    they are measurement failures, not growth.  Dropping them cuts the SD of the
    2020-2025 delta from 1.15 m to 0.85 m and moves the median by 13 mm.
  - `Quercus_sp.` is excluded: it is an unresolved label, not a taxon.
  - Species with fewer than MIN_N crowns are excluded entirely and named in the
    report; species below FLAG_N are drawn but carry an explicit low-n mark on the
    row itself, because a median over 30-odd crowns should not be read as a species
    trait and the reader should be told so at the point of reading, not in a caption.

Usage: python -m treespec.fig_growth_by_species
"""
import os
import numpy as np, pandas as pd

LID = "output/growth_phenology/oak_lidar_features.csv"
FIGDIR = "output/figures"
REPORT = "output/growth_phenology/GROWTH_BY_SPECIES.md"

MIN_N = 30      # below this a species is not drawn at all
FLAG_N = 100    # below this a species is drawn but marked as not defensible on its own

# epoch times from lidar_growth3.EPOCH_T
T2015, T2020, T2025 = 2015.7, 2020.3, 2025.1
DT_LAST = T2025 - T2020      # 4.8 yr
DT_FULL = T2025 - T2015      # 9.4 yr

INK, INK2, INK3, GRID = "#0b0b0b", "#52514e", "#8a8a85", "#dcdcd8"
FILL_OK, EDGE_OK = "#bcd2f0", "#1f4fd8"     # defensible n
FILL_LOW, EDGE_LOW = "#efe0cf", "#c1741f"   # n below FLAG_N


def load():
    d = pd.read_csv(LID)
    d["qa_flag"] = (d.density_flag_2015 | d.density_flag_2020 | d.density_flag_2025
                    | d.tile_density_flag_2015 | d.hard_surface_flag_2025)
    return d


def panel_sample(d):
    """The drawn sample, plus the bookkeeping needed to report what was removed."""
    keep = d[~d.qa_flag & (d.sp_list != "Quercus_sp.")].copy()
    keep["sp"] = keep.sp_list.str.replace("Quercus_", "Q. ", regex=False)
    n = keep.sp.value_counts()
    drawn = keep[keep.sp.isin(n[n >= MIN_N].index)].copy()
    return drawn, n


def stats_table(drawn, col, scale=1.0):
    """Per-species summary on one response, ranked by median, highest first."""
    g = drawn.dropna(subset=[col]).groupby("sp")[col]
    t = pd.DataFrame({
        "n": g.size(), "median": g.median() * scale, "mean": g.mean() * scale,
        "q25": g.quantile(.25) * scale, "q75": g.quantile(.75) * scale,
        "p05": g.quantile(.05) * scale, "p95": g.quantile(.95) * scale,
        "frac_positive": g.apply(lambda s: (s > 0).mean()),
    })
    t["iqr"] = t.q75 - t.q25
    t["low_n"] = t.n < FLAG_N
    return t.sort_values("median", ascending=False)


def draw_panel(ax, drawn, t, col, scale, title, xlabel):
    ax.set_facecolor("white")
    order = list(t.index)[::-1]                      # matplotlib y ascends: reverse
    for i, sp in enumerate(order):
        v = drawn.loc[drawn.sp == sp, col].dropna().values * scale
        r = t.loc[sp]
        fill, edge = (FILL_LOW, EDGE_LOW) if r.low_n else (FILL_OK, EDGE_OK)
        bp = ax.boxplot([v], positions=[i], vert=False, widths=0.62,
                        whis=(5, 95), showfliers=False, patch_artist=True,
                        medianprops=dict(color=INK, lw=2.0),
                        boxprops=dict(facecolor=fill, edgecolor=edge, lw=1.1),
                        whiskerprops=dict(color=edge, lw=1.1),
                        capprops=dict(color=edge, lw=1.1))
        ax.plot(r["mean"], i, marker="D", ms=5.0, mfc="white", mec=INK, mew=1.3, zorder=5)

    ax.axvline(0, color=INK3, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{s}" + ("  ▲" if t.loc[s, "low_n"] else "") for s in order],
                       fontsize=10.5, style="italic")
    for tick, sp in zip(ax.get_yticklabels(), order):
        tick.set_color(EDGE_LOW if t.loc[sp, "low_n"] else INK)
    ax.set_xlabel(xlabel, fontsize=10.5, color=INK2)
    ax.set_title(title, fontsize=12, color=INK, pad=10, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=INK2, labelsize=9.5, length=3)
    ax.tick_params(axis="y", length=0)

    # n on the right edge of each row, so sample size is never out of sight of the box
    xr = ax.get_xlim()
    ax.set_xlim(xr[0], xr[1] + 0.17 * (xr[1] - xr[0]))
    for i, sp in enumerate(order):
        r = t.loc[sp]
        ax.text(ax.get_xlim()[1], i, f"n={int(r.n):,}", va="center", ha="right",
                fontsize=8.8, color=EDGE_LOW if r.low_n else INK3)


RESPONSES = {
    "height": dict(
        fname="fig13_growth_by_species_height.png",
        a=("d_p95_2025", "A   Δ apex height, 2020 → 2025", "Δ p95 height over 4.8 yr  (m)"),
        b=("growth_p95_slope", "B   Fitted rate, 2015 · 2020 · 2025", "apex-height rate  (m yr⁻¹)"),
        what="apex height (p95 return height)", unit_a="m / 4.8 yr", unit_b="m yr⁻¹", fmt="%.3f"),
    "agb": dict(
        fname="fig13_growth_by_species_agb.png",
        a=("d_agb_jucker_2025", "A   Δ biomass, 2020 → 2025", "Δ AGB over 4.8 yr  (kg)"),
        b=("growth_agb_jucker_slope", "B   Fitted rate, 2015 · 2020 · 2025", "AGB rate  (kg yr⁻¹)"),
        what="above-ground biomass (Jucker allometry from height and crown diameter)",
        unit_a="kg / 4.8 yr", unit_b="kg yr⁻¹", fmt="%.1f"),
}


def write_report(d, drawn, n_all, tables):
    """The ranked numbers behind the figures, plus the checks a reader should demand."""
    from scipy.stats import spearmanr
    L = []
    L.append("# Oak growth by species — ranked, per-crown\n")
    L.append(f"Generated by `python -m treespec.fig_growth_by_species`. "
             f"Figures: `output/figures/fig13_growth_by_species_height.png`, "
             f"`…_agb.png`.\n")
    L.append("## Sample\n")
    L.append(f"| | crowns |\n|---|---|")
    L.append(f"| oak panel, all label-agreeing crowns | {len(d):,} |")
    L.append(f"| − LiDAR quality flags (density any epoch, 2015 tile density, 2025 hard surface) "
             f"| −{int(d.qa_flag.sum()):,} |")
    L.append(f"| − `Quercus_sp.` (unresolved label, not a taxon) "
             f"| −{int((~d.qa_flag & (d.sp_list=='Quercus_sp.')).sum()):,} |")
    dropped = n_all[n_all < MIN_N]
    L.append(f"| − species with n < {MIN_N} | −{int(dropped.sum()):,} |")
    L.append(f"| **drawn** | **{len(drawn):,}** across {drawn.sp.nunique()} species |\n")
    L.append(f"Species dropped for n < {MIN_N}: " +
             ", ".join(f"*{k}* ({v})" for k, v in dropped.items()) + ".\n")
    L.append(f"Species drawn but flagged n < {FLAG_N} — **their medians are not defensible on their "
             f"own** and are marked ▲ in every figure row and every table row below: " +
             ", ".join(f"*{k}* ({v})" for k, v in n_all[(n_all >= MIN_N) & (n_all < FLAG_N)].items()) + ".\n")

    for key, (ta, tb, R) in tables.items():
        f = R["fmt"]
        L.append(f"\n## {R['what']}\n")
        for t, (col, title, _), unit in ((ta, R["a"], R["unit_a"]), (tb, R["b"], R["unit_b"])):
            L.append(f"### {title.split('   ')[1]}  — `{col}` ({unit})\n")
            L.append("| rank | species | n | median | mean | IQR | 5–95% | % growing |")
            L.append("|---:|---|---:|---:|---:|---:|---|---:|")
            for i, (sp, r) in enumerate(t.iterrows(), 1):
                mark = " ▲" if r.low_n else ""
                L.append(f"| {i} | *{sp}*{mark} | {int(r.n):,} | {f % r['median']} | {f % r['mean']} | "
                         f"{f % r.iqr} | {f % r.p05} – {f % r.p95} | {100*r.frac_positive:.0f}% |")
            L.append("")
        common = ta.index.intersection(tb.index)
        rho = spearmanr(ta.loc[common, "median"], tb.loc[common, "median"]).statistic
        ra = {s: i for i, s in enumerate(ta.index, 1)}
        rb = {s: i for i, s in enumerate(tb.index, 1)}
        moved = sorted(((abs(ra[s] - rb[s]), s, ra[s], rb[s]) for s in common), reverse=True)[:3]
        L.append(f"**Do the two estimators agree?** Spearman on the species medians "
                 f"ρ = {rho:.2f} ({len(common)} species). Largest rank moves between panel A and "
                 f"panel B: " + "; ".join(f"*{s}* {a}→{b}" for _, s, a, b in moved if _) + ". A species "
                 f"that moves is one whose 2020–2025 window differs from its decade-long "
                 f"trajectory — it is a finding, not a discrepancy.\n")

        # label-noise / measurement sensitivity: does the ranking survive the strict panel?
        core = drawn[drawn.core_panel.astype(bool)]
        cn = core.sp.value_counts()
        cs = core[core.sp.isin(cn[cn >= MIN_N].index)].groupby("sp")[R["b"][0]].median().sort_values(ascending=False)
        sh = [s for s in cs.index if s in rb]
        if len(sh) >= 4:
            rho2 = spearmanr([rb[s] for s in sh], range(len(sh))).statistic
            L.append(f"**Label-noise / strict-panel check.** Re-ranking the fitted rate on the "
                     f"`core_panel` only (single-stem, ≥150 m², ≥36 m from the nearest same-species "
                     f"neighbour — the subset least exposed to label error and crown-mixing; "
                     f"n = {len(core):,}, {len(sh)} species clear n ≥ {MIN_N}) gives ρ = {rho2:.2f} "
                     f"against the full ranking. Species clearing n ≥ {MIN_N} in that panel: " +
                     ", ".join(f"*{s}* ({int(cn[s])})" for s in sh) + ".\n")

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

    tables = {}
    for key, R in RESPONSES.items():
        a_col, a_t, a_x = R["a"]
        b_col, b_t, b_x = R["b"]
        ta, tb = stats_table(drawn, a_col), stats_table(drawn, b_col)
        tables[key] = (ta, tb, R)

        fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.4))
        draw_panel(axes[0], drawn, ta, a_col, 1.0, a_t, a_x)
        draw_panel(axes[1], drawn, tb, b_col, 1.0, b_t, b_x)

        handles = [Patch(facecolor=FILL_OK, edgecolor=EDGE_OK, label=f"n ≥ {FLAG_N}"),
                   Patch(facecolor=FILL_LOW, edgecolor=EDGE_LOW,
                         label=f"▲  n < {FLAG_N} — median not defensible alone"),
                   Line2D([], [], color=INK, lw=2.0, label="median (rank order)"),
                   Line2D([], [], marker="D", ls="none", mfc="white", mec=INK, mew=1.3, ms=5.5, label="mean")]
        fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
                   fontsize=9.5, labelcolor=INK2, bbox_to_anchor=(0.5, -0.005))
        fig.suptitle(f"Oak growth by species — individual crowns, ranked by median  ·  {R['what']}",
                     fontsize=13.5, color=INK, x=0.055, ha="left", y=0.985)
        fig.text(0.055, 0.935,
                 f"Each panel ranked independently by its own median. Box = IQR, whiskers = 5th–95th "
                 f"percentile, outliers not drawn.  {len(drawn):,} crowns, {drawn.sp.nunique()} species.",
                 fontsize=9.5, color=INK2, ha="left")
        fig.tight_layout(rect=[0, 0.045, 1, 0.925])
        out = os.path.join(FIGDIR, R["fname"])
        fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("wrote", out)

    write_report(d, drawn, n_all, tables)
    return d, drawn, n_all, tables


if __name__ == "__main__":
    main()
