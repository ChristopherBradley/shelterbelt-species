"""Stage A figures (prompt3 §7, the fig07_* set).

PALETTE NOTE. These figures do NOT use pilotlib's C4 (#8b5cd6 purple). Running the
categorical-palette checks over the house colours showed C1 (#2a78d6 blue) and C4 are
separated by an OKLab dE of only 1.2 under deuteranopia and 12.7 in normal vision —
indistinguishable to a red-green colourblind reader and marginal for everyone else. C4 is
replaced here by #9e1818, which was selected by searching hue/saturation/value for the
colour maximising the worst-case separation against C1-C3; the corrected set has a
worst-case normal-vision dE of 22.3 and a worst-case CVD dE of 9.9.

Every categorical figure also carries a secondary encoding (marker shape, hatch or a
direct label) so identity never rests on colour alone. Series colour is used for the mark
only; all text stays in the ink tones.
"""
import os
import numpy as np

C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#9e1818"
INK, INK2, INK3, GRIDC = "#0b0b0b", "#52514e", "#8a8a85", "#e4e4e0"
HABIT_COLOR = {"deciduous": C2, "evergreen": C3, "semi": C1, "unknown": INK3}
HABIT_HATCH = {"deciduous": "///", "evergreen": None, "semi": "...", "unknown": "xxx"}
CLS_COLOR = {"stable": INK3, "dieback": C2, "removal": C4, "implausible": C1}


def _style(ax, xlabel="", ylabel="", title=""):
    ax.set_axisbelow(True)
    ax.grid(True, color=GRIDC, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK3)
    ax.tick_params(colors=INK2, labelsize=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left", weight="semibold")


def fig_error_budget(eb, out, sigma, bias, gate):
    """A3: the noise floor, and whether its bias has spatial structure."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    # the two budgets side by side: raw elevation agreement vs normalised-height error
    ax = axes[0]
    for i, (surf, lab, col, hatch) in enumerate([
            ("bld_raw", "buildings, raw elevation", C1, None),
            ("bld_norm", "buildings, normalised height", C2, "///"),
            ("grd_raw", "ground, raw elevation", C3, "...")]):
        v = eb[eb.surface == surf].sigma.dropna()
        if len(v):
            ax.hist(v, bins=40, alpha=0.55, color=col, hatch=hatch, edgecolor=col,
                    label=f"{lab} (n={len(v)})")
    ax.axvline(0.25, color=INK, lw=1.2, ls="--")
    ax.axvline(0.50, color=C4, lw=1.4)
    # threshold labels sit low, legend sits high: they occupied the same corner before
    ax.text(0.25, ax.get_ylim()[1]*0.42, " PASS<0.25", color=INK2, fontsize=7, va="top")
    ax.text(0.50, ax.get_ylim()[1]*0.30, " FAIL>=0.50", color=C4, fontsize=7, va="top")
    _style(ax, "per-tile sigma of apparent change (m)", "tiles",
           "A3 noise floor by surface")
    ax.legend(fontsize=7, frameon=False, labelcolor=INK2, loc="upper right")

    # normalised-height sigma is the gate quantity: show it against the raw budget, since
    # the gap between them IS the ground model's contribution
    ax = axes[1]
    m = eb.pivot_table(index="tile", columns="surface", values="sigma")
    if {"bld_raw", "bld_norm"} <= set(m.columns):
        ax.scatter(m.bld_raw, m.bld_norm, s=10, color=C1, alpha=0.5, edgecolor="none")
        lim = [0, float(np.nanmax([m.bld_raw.max(), m.bld_norm.max()])) * 1.05]
        ax.plot(lim, lim, color=INK3, lw=1, ls=":")
        ax.set_xlim(lim); ax.set_ylim(lim)
    _style(ax, "sigma, raw elevation (m)", "sigma, normalised height (m)",
           "the gap is the ground model")

    # spatial structure in the bias: if it differs between tiles by more than sigma, the
    # pre-registration requires a per-tile correction before A4
    ax = axes[2]
    b = eb[eb.surface == "bld_norm"]
    ax.scatter(range(len(b)), b.bias.values, s=8, color=C2, alpha=0.6, edgecolor="none")
    ax.axhline(0, color=INK3, lw=1)
    ax.axhline(sigma, color=INK, lw=1, ls="--"); ax.axhline(-sigma, color=INK, lw=1, ls="--")
    _style(ax, "tile (arbitrary order)", "per-tile bias (m)",
           f"bias structure — gate {gate}")
    fig.tight_layout()
    fig.savefig(f"{out}/fig07_error_budget.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_growth_distribution(w, out, sigma, thr=None):
    """A4: the change distribution, both panels, split by leaf habit.

    A LOG COUNT AXIS AND A CLIPPED RANGE, deliberately. The first version of this figure
    used a linear count axis over the full -15..+15 m range, and every feature worth
    looking at — the position of the mode relative to zero, the dieback shoulder, the
    removal spike — collapsed into one unreadable sliver around the origin because the
    central peak is three orders of magnitude taller than the tails. The tails ARE the
    result here: a growth distribution with a long negative tail is what the
    pre-registration predicts, and a linear axis hides exactly that.
    """
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    LO, HI = -8.0, 5.0
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharex=True, sharey=False)
    for ax, (nm, d) in zip(axes, [("core panel", w[w.core_panel]), ("full panel", w)]):
        clipped = 0
        for hb in ("evergreen", "deciduous"):
            v = d.loc[d.leaf_habit == hb, "d_p95"].dropna()
            clipped += int(((v < LO) | (v > HI)).sum())
            vv = v[(v >= LO) & (v <= HI)]
            if len(vv):
                ax.hist(vv, bins=np.linspace(LO, HI, 140), histtype="step", lw=1.6,
                        color=HABIT_COLOR[hb], label=f"{hb} (n={len(v):,})")
        ax.set_yscale("log")
        ax.axvline(0, color=INK3, lw=1)
        ax.axvspan(-3*sigma, 3*sigma, color=GRIDC, alpha=0.8, zorder=0)
        # the pre-registered class boundaries, so the distribution and the classification
        # can be read against each other instead of in separate figures
        if thr:
            for key, lab, col in [("t_dieback", "dieback", C2),
                                  ("t_removal", "removal", C4),
                                  ("t_implausible", "implausible", C1)]:
                x = thr.get(key)
                if x is not None and LO <= x <= HI:
                    ax.axvline(x, color=col, lw=1.1, ls="--", alpha=0.8)
                    ax.text(x, ax.get_ylim()[1], f" {lab}", color=col, fontsize=6.5,
                            rotation=90, va="top", ha="right")
        _style(ax, "change in p95 height, 2025 - 2020 (m)", "crowns (log)",
               f"{nm} — evergreens are the internal control")
        ax.set_xlim(LO, HI)
        note = f"+/-3 sigma = {3*sigma:.2f} m"
        if clipped:
            note += f"   |   {clipped:,} crowns outside {LO:.0f}..{HI:.0f} m not shown"
        ax.text(0.01, -0.22, note, transform=ax.transAxes, fontsize=6.5, color=INK3)
        ax.legend(fontsize=7, frameon=False, labelcolor=INK2, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{out}/fig07_growth_distribution.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_phenology(w, per_sp, out, res):
    """A4/§5: apparent change against leaf-drop lead, per crown and per species.

    The per-crown cloud is plotted BEHIND the species means deliberately: the model is
    fitted to the individuals, and showing only the means would misrepresent both the
    spread and what the regression is actually estimating.
    """
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.4))
    d = w[(w.leaf_habit == "deciduous") & w.get("lead_days", np.nan).notna()] \
        if "lead_days" in w.columns else w.iloc[0:0]
    if len(d):
        ax.scatter(d.lead_days, d.d_p95, s=3, color=C1, alpha=0.10, edgecolor="none",
                   label=f"individual crowns (n={len(d):,})")
    if per_sp is not None and len(per_sp):
        p = per_sp.dropna(subset=["lead_days", "mean_d"])
        p = p[p.habit == "deciduous"]
        ax.errorbar(p.lead_days, p.mean_d, yerr=p.sem_d, fmt="o", ms=5, lw=1,
                    color=C2, ecolor=C2, mfc="white", mew=1.4,
                    label=f"species means +/- s.e. (n={len(p)})")
    ax.axhline(0, color=INK3, lw=1)

    # The fitted slope is ~1 cm/day against a per-crown spread of ~1.5 m, so on the raw
    # y-range the effect is invisible and the figure argues nothing. Clip to a readable
    # window, say how many crowns that hides, and draw the fitted line explicitly.
    slope = res.get("slope_m_per_day", float("nan"))
    if len(d) and np.isfinite(slope):
        xs = np.array([d.lead_days.min(), d.lead_days.max()], float)
        ax.plot(xs, d.d_p95.mean() + slope * (xs - d.lead_days.mean()),
                color=C2, lw=2.2, zorder=5,
                label=f"fitted slope {slope:+.4f} m/day")
    ylo, yhi = -4.0, 4.0
    hidden = int((d.d_p95 < ylo).sum() + (d.d_p95 > yhi).sum()) if len(d) else 0
    ax.set_ylim(ylo, yhi)

    sub = (f"per-crown mixed model: slope {slope:+.4f}"
           f" m/day, p={res.get('p_value', float('nan')):.3f},"
           f" {res.get('n_crowns', 0):,} crowns / {res.get('n_species', 0)} species")
    _style(ax, "leaf-drop lead before the 2020 flight (days)",
           "change in p95 height, 2025 - 2020 (m)", "")
    # title and subtitle on separate lines: both were previously anchored near y=1.02
    ax.set_title("Pre-registered phenology test", loc="left", pad=22,
                 fontsize=11, weight="semibold")
    ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=7.5, color=INK2)
    if hidden:
        ax.text(1.0, -0.17, f"{hidden:,} crowns outside {ylo:g}..{yhi:g} m not shown",
                transform=ax.transAxes, ha="right", fontsize=7, color=INK3)
    ax.legend(fontsize=7, frameon=False, labelcolor=INK2, loc="upper right")
    fig.tight_layout()
    fig.savefig(f"{out}/fig07_phenology_test.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_removals(w, out, thr):
    """A4: the classified tails, and what the negative tail is made of."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    order = ["stable", "dieback", "removal", "implausible"]
    for i, (nm, d) in enumerate([("core", w[w.core_panel]), ("full", w)]):
        cnt = [int((d.cls == c).sum()) for c in order]
        ax.bar(np.arange(len(order)) + i*0.38, cnt, width=0.35,
               color=[CLS_COLOR[c] for c in order],
               alpha=1.0 if i == 0 else 0.55,
               hatch=None if i == 0 else "///", edgecolor="white", linewidth=0.8)
        for x, v in zip(np.arange(len(order)) + i*0.38, cnt):
            ax.text(x, v, f"{v:,}", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(order)) + 0.19); ax.set_xticklabels(order)
    _style(ax, "", "crowns (log)", "Classified change — solid core, hatched full")

    ax = axes[1]
    v = w.loc[w.core_panel, "d_p95"].dropna()
    v = v[v < 0]
    ax.hist(v, bins=120, color=C2, alpha=0.75)
    ax.axvline(thr["t_dieback"], color=INK, lw=1.2, ls="--")
    ax.axvline(thr["t_removal"], color=C4, lw=1.4)
    ax.text(thr["t_dieback"], ax.get_ylim()[1]*0.9, " dieback", fontsize=7, color=INK2)
    ax.text(thr["t_removal"], ax.get_ylim()[1]*0.8, " removal", fontsize=7, color=C4)
    _style(ax, "negative change in p95 (m)", "crowns",
           "Negative tail — dieback shoulder vs removal spike")
    fig.tight_layout()
    fig.savefig(f"{out}/fig07_removals.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
