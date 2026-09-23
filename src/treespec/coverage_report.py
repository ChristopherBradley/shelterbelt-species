"""PlanetScope and LiDAR coverage for the ACT tree-species project — statistics, gaps, figure.

WHY THIS EXISTS. Every coverage shortfall in this project so far has been a procurement fact,
not a property of the trees: which imagery orders were purchased, which months they span, which
LiDAR tiles were staged. A shortfall of that kind invites a scientific conclusion to be drawn
from an acquisition artefact, so coverage has to be stated up front rather than discovered when
a model comes back with a tenth of the expected rows.

The distinction this module draws is between a STRUCTURAL HOLE and ordinary sparseness. A hole
is a contiguous stretch where an order simply stops, or a season whose green-up or senescence
limb is entirely absent. Sparseness -- a month with fewer clear scenes than its neighbours --
is the normal condition of an optical archive and is not actionable. Only holes are reported as
gaps, because only a hole corresponds to an order someone could place.

WHAT A SEASON NEEDS. A double-logistic fit needs BOTH LIMBS sampled, so a gap in the middle of
a season is as destructive as no data at all. Season year runs 1 Jul -> 30 Jun and is labelled
by the calendar year of its January. A season counts as fittable for a crown when it has
>= MIN_OBS clear scenes AND >= MIN_LIMB in each TRANSITION window (see GREENUP / SENESCE).

Counts are pooled across orders at the crown level first: orders are purchase units, not
observation units, and consecutive orders routinely split a season between them.

RE-RUN THIS WHENEVER NEW IMAGERY LANDS. It reads whatever ts2_*.npz files are present and
recomputes everything, so the figure and the tables update with no edits.

Outputs
    output/growth_phenology/coverage_by_month.csv     scenes per month per order region
    output/growth_phenology/coverage_by_season.csv    usable-crown share per season per region
    output/growth_phenology/coverage_gaps.csv         contiguous holes >= MIN_GAP months
    output/growth_phenology/COVERAGE_REPORT.md        the summary, written for a reader
    output/figures/fig13_coverage.png                 the figure

Usage: python -m treespec.coverage_report [--feat DIR] [--out DIR] [--min-obs 25]
"""
import argparse
import glob
import os
import re
import numpy as np
import pandas as pd

from treespec import paths as _paths
# Hardcoding this bypassed the paths module, which honours TREESPEC_SCRATCH. That matters
# because the default scratch belongs to another user and is not writable by everyone who
# needs to run extraction, so a redirected run would have read the wrong features dir.
FEAT = _paths.FEATURES_DIR
OUT = "output/growth_phenology"
FIG = "output/figures/fig13_coverage.png"
MIN_OBS = 25            # clear scenes needed in a season, per the pre-registration
MIN_LIMB = 5            # clear scenes needed in EACH limb for the fit to be identifiable
MIN_GAP = 2             # contiguous months of zero scenes before it counts as a hole
# The limbs are defined around where the TRANSITIONS actually sit for these oaks, not around
# the whole half-season. Median green-up is DOS 98 (7 Oct) and median leaf-off DOS 319 (16 May),
# so a season sampled only in, say, February has not observed senescence at all even though
# February is nominally on the descending limb. Requiring cover near the transition is what
# makes "fittable" mean fittable.
GREENUP = (9, 10, 11)              # around 7 Oct
SENESCE = (4, 5, 6)                # around 16 May
LIDAR_EPOCHS = (2015, 2020, 2025)
INK, INK2, INK3, GRID = "#0b0b0b", "#52514e", "#8a8a85", "#dcdcd8"


def season_of(ts):
    """Season year: 1 Jul -> 30 Jun, labelled by the calendar year of its January."""
    return ts.year + (ts.month >= 7)


def load_orders(feat=FEAT):
    """One record per order, with its dates and the per-crown clear-scene matrix."""
    out = []
    for f in sorted(glob.glob(f"{feat}/ts2_*.npz")):
        name = os.path.basename(f)[4:-4]
        z = np.load(f, allow_pickle=True)
        d = pd.to_datetime(pd.Series(z["dates"]).astype(str), format="%Y%m%d", errors="coerce")
        ok = d.notna().values
        out.append(dict(order=name, region=name.split("_")[0], dates=d[ok].reset_index(drop=True),
                        lab=z["lab"], n_clear=z["n_clear"][:, ok]))
    if not out:
        raise SystemExit(f"no ts2_*.npz under {feat}")
    return out


def by_month(orders):
    """Scenes per calendar month per region, over the full span of the archive."""
    alld = pd.concat([o["dates"] for o in orders])
    months = pd.period_range(alld.min().to_period("M"), alld.max().to_period("M"), freq="M")
    M = pd.DataFrame(index=[str(m) for m in months])
    for r in sorted({o["region"] for o in orders}):
        s = pd.concat([o["dates"] for o in orders if o["region"] == r]).dt.to_period("M").value_counts()
        M[r] = [int(s.get(m, 0)) for m in months]
    M.index.name = "month"
    return M


def gaps(M, min_gap=MIN_GAP):
    """Contiguous runs of zero-scene months. A hole, not thinness -- see the module docstring."""
    rows, idx = [], M.index.tolist()
    for r in M.columns:
        run = []
        for i, x in enumerate(M[r].values):
            if x == 0:
                run.append(i)
                continue
            if len(run) >= min_gap:
                rows.append(dict(region=r, start=idx[run[0]], end=idx[run[-1]],
                                 months=len(run), open_ended=False))
            run = []
        if len(run) >= min_gap:
            rows.append(dict(region=r, start=idx[run[0]], end=idx[run[-1]],
                             months=len(run), open_ended=True))
    g = pd.DataFrame(rows)
    if len(g):
        g["kind"] = np.where(g.open_ended, "record ends (no imagery since)", "mid-record hole")
        g = g.sort_values(["open_ended", "months"], ascending=[True, False])
    return g


def by_season(orders, min_obs=MIN_OBS, min_limb=MIN_LIMB):
    """Share of crowns with a FITTABLE season: enough scenes, and BOTH transitions observed.

    Counts are pooled ACROSS ORDERS at the crown level before the test is applied. Orders are
    purchase units, not observation units, and consecutive orders routinely split a season
    between them -- testing each order separately reports a season as unfittable in both when
    their union covers it perfectly well.
    """
    labs = sorted(set().union(*[set(o["lab"].tolist()) for o in orders]))
    pos = {l: i for i, l in enumerate(labs)}
    seasons = sorted({season_of(t) for o in orders for t in o["dates"]})
    spos = {v: i for i, v in enumerate(seasons)}
    n, k = len(labs), len(seasons)
    tot, up, dn = (np.zeros((n, k), np.int32) for _ in range(3))
    inreg = {}
    for o in orders:
        idx = np.array([pos[l] for l in o["lab"].tolist()])
        inreg.setdefault(o["region"], set()).update(o["lab"].tolist())
        mon = o["dates"].dt.month.values
        sea = np.array([season_of(t) for t in o["dates"]])
        clear = o["n_clear"] > 0
        for sv in np.unique(sea):
            j, m = spos[int(sv)], sea == sv
            tot[idx, j] += clear[:, m].sum(1).astype(np.int32)
            up[idx, j] += clear[:, m & np.isin(mon, GREENUP)].sum(1).astype(np.int32)
            dn[idx, j] += clear[:, m & np.isin(mon, SENESCE)].sum(1).astype(np.int32)
    ok_up, ok_dn = up >= min_limb, dn >= min_limb
    fit = (tot >= min_obs) & ok_up & ok_dn

    # scene counts are a property of the region, not the crown
    sc = {}
    for o in orders:
        mon = o["dates"].dt.month.values
        sea = np.array([season_of(t) for t in o["dates"]])
        for sv in np.unique(sea):
            m = sea == sv
            d = sc.setdefault((o["region"], int(sv)), dict(n_scenes=0, up=0, dn=0))
            d["n_scenes"] += int(m.sum())
            d["up"] += int((m & np.isin(mon, GREENUP)).sum())
            d["dn"] += int((m & np.isin(mon, SENESCE)).sum())

    rows = []
    for r, members in sorted(inreg.items()):
        sel = np.array([pos[l] for l in sorted(members)])
        for sv, j in spos.items():
            d = sc.get((r, sv), dict(n_scenes=0, up=0, dn=0))
            rows.append(dict(region=r, season=sv, n_crowns=len(sel),
                             n_scenes=d["n_scenes"], scenes_greenup=d["up"],
                             scenes_senescence=d["dn"],
                             median_clear_per_crown=float(np.median(tot[sel, j])),
                             share_ge_min_obs=float((tot[sel, j] >= min_obs).mean()),
                             share_greenup_ok=float(ok_up[sel, j].mean()),
                             share_senescence_ok=float(ok_dn[sel, j].mean()),
                             share_fittable=float(fit[sel, j].mean())))
    reg = pd.DataFrame(rows)
    allrows = [dict(region="ALL", season=sv, n_crowns=n,
                    n_scenes=int(sum(v["n_scenes"] for (rr, ss), v in sc.items() if ss == sv)),
                    scenes_greenup=np.nan, scenes_senescence=np.nan,
                    median_clear_per_crown=float(np.median(tot[:, j])),
                    share_ge_min_obs=float((tot[:, j] >= min_obs).mean()),
                    share_greenup_ok=float(ok_up[:, j].mean()),
                    share_senescence_ok=float(ok_dn[:, j].mean()),
                    share_fittable=float(fit[:, j].mean()))
               for sv, j in spos.items()]
    S = pd.concat([reg, pd.DataFrame(allrows)], ignore_index=True)
    return S, reg


def realised(out=OUT):
    """What the pipeline actually achieved, if it has run: fits per season, retention per species."""
    p = f"{out}/oak_phenology_features.csv"
    if not os.path.exists(p):
        return None, None
    ph = pd.read_csv(p, low_memory=False)
    conv = ph.fit_converged.fillna(False).astype(bool)
    per_season = (ph.assign(ok=conv).groupby("season_year")
                    .agg(crowns=("lab", "nunique"), fits=("ok", "sum")).reset_index())
    per_season["share"] = per_season.fits / per_season.crowns
    g = f"{out}/oaks.gpkg"
    sp = None
    if os.path.exists(g):
        try:
            import geopandas as gpd
            t = gpd.read_file(g, layer="oaks", ignore_geometry=True)[["lab", "sp_list"]]
            a = ph[ph.season_year.isin((2021, 2022, 2023)) & conv]
            used = set(a.lab.unique())
            sp = (t.assign(used=t.lab.isin(used)).groupby("sp_list")
                    .agg(crowns=("lab", "size"), with_fit=("used", "sum")).reset_index())
            sp["retention"] = sp.with_fit / sp.crowns
            sp = sp[sp.crowns >= 25].sort_values("retention")
        except Exception:
            sp = None
    return per_season, sp


def lidar_coverage(out=OUT):
    """Per-epoch LiDAR completeness from the delivered feature table, if present."""
    p = f"{out}/oak_lidar_features.csv"
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p, low_memory=False)
    rows = []
    for e in LIDAR_EPOCHS:
        c = f"p95_{e}"
        if c in d:
            rows.append(dict(epoch=e, crowns=len(d), with_height=int(d[c].notna().sum()),
                             share=float(d[c].notna().mean())))
    return pd.DataFrame(rows) if rows else None


# ----------------------------------------------------------------------------- figure
def figure(M, G, reg, per_season, sp, path=FIG):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    regions = list(M.columns)
    fig = plt.figure(figsize=(14.5, 10.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.30, 1.0, 1.25], hspace=0.68, wspace=0.22,
                          left=0.075, right=0.985, top=0.855, bottom=0.055)

    # -- A: the archive as a timeline, holes drawn as bars
    ax = fig.add_subplot(gs[0, :])
    months = pd.PeriodIndex(M.index, freq="M").to_timestamp()
    vmax = max(M.values.max(), 1)
    for i, r in enumerate(regions):
        y = len(regions) - 1 - i
        v = M[r].values
        ax.barh([y] * len(v), width=31, left=months, height=0.62,
                color=[(GRID if x == 0 else plt.cm.viridis(0.18 + 0.72 * x / vmax)) for x in v],
                edgecolor="none")
    for _, g in G.iterrows():
        y = len(regions) - 1 - regions.index(g.region)
        x0 = pd.Period(g.start, freq="M").to_timestamp()
        x1 = pd.Period(g.end, freq="M").to_timestamp() + pd.Timedelta(days=31)
        ax.plot([x0, x1], [y - 0.36, y - 0.36], color="#a83a10", lw=2.6, solid_capstyle="butt")
        ax.text(x0 + (x1 - x0) / 2, y - 0.40, f"{g.months} mo", fontsize=8, color="#a83a10",
                ha="center", va="top", weight="semibold")
    ax.set_yticks(range(len(regions)))
    ax.set_yticklabels(regions[::-1], fontsize=10)
    ax.set_ylim(-0.85, len(regions) - 0.25)
    ax.set_title("Scenes per month, by imagery order region", fontsize=11.5, loc="left",
                 color=INK, weight="semibold", pad=26)
    ax.text(0, 1.045, "Grey = no imagery at all that month. Red bars mark contiguous holes; "
                      "thin months are not marked, only structural gaps.",
            transform=ax.transAxes, fontsize=8.8, color=INK2)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=9)

    # -- B: fittable share per season per region
    ax = fig.add_subplot(gs[1, 0])
    seasons = sorted(reg.season.unique())
    w = 0.8 / max(len(regions), 1)
    for i, r in enumerate(regions):
        sub = reg[reg.region == r].set_index("season").reindex(seasons)
        ax.bar([s + (i - len(regions) / 2 + 0.5) * w for s in seasons],
               sub.share_fittable.fillna(0).values, width=w, label=r,
               color=plt.cm.tab10(i), edgecolor="none")
    ax.axhline(0.80, color="#a83a10", lw=1.2, ls="--")
    ax.text(seasons[0] - 0.45, 0.815, "0.80 pre-registered gate", fontsize=8, color="#a83a10")
    ax.set_xticks(seasons)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("share of crowns", fontsize=9, color=INK2)
    ax.set_title("Crowns with a FITTABLE season (≥ 25 scenes, and both transitions observed)",
                 fontsize=10.5, loc="left", color=INK, weight="semibold", pad=6)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="lower left", bbox_to_anchor=(0, -0.42))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=9)

    # -- C: what the pipeline actually achieved
    ax = fig.add_subplot(gs[1, 1])
    if per_season is not None and len(per_season):
        ax.bar(per_season.season_year, per_season.share, color="#1f4fd8", width=0.62)
        for _, r in per_season.iterrows():
            ax.text(r.season_year, r.share + 0.03, f"{r.share:.0%}", ha="center",
                    fontsize=8.5, color=INK2)
        ax.set_xticks(per_season.season_year.tolist())
        ax.set_ylim(0, 1.12)
        ax.set_title("Realised: oaks with a converged phenology fit", fontsize=10.5,
                     loc="left", color=INK, weight="semibold", pad=6)
        ax.set_ylabel("share of oaks", fontsize=9, color=INK2)
    else:
        ax.text(0.5, 0.5, "pipeline not yet run", ha="center", va="center", color=INK3,
                transform=ax.transAxes)
        ax.set_axis_off()
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=9)

    # -- D: per-species retention, the consequence that matters for inference
    ax = fig.add_subplot(gs[2, :])
    if sp is not None and len(sp):
        names = [s.replace("Quercus_", "Q. ") for s in sp.sp_list]
        col = ["#a83a10" if r < 0.5 else "#eb9a34" if r < 0.8 else "#1baf7a" for r in sp.retention]
        ax.barh(range(len(sp)), sp.retention.values, color=col, height=0.72)
        ax.set_ylim(-0.7, len(sp) - 0.3)
        ax.set_yticks(range(len(sp)))
        ax.set_yticklabels(names, fontsize=8.6, style="italic")
        for i, (_, r) in enumerate(sp.iterrows()):
            ax.text(r.retention + 0.012, i, f"{r.retention:.0%}  (n={int(r.crowns):,})",
                    va="center", fontsize=8.0, color=INK2)
        ax.axvline(0.80, color=INK3, lw=1.0, ls="--")
        ax.axvline(0.50, color="#a83a10", lw=1.0, ls="--")
        ax.set_xlim(0, 1.24)
        ax.set_title("Retention by species — the loss is non-random, which is why it biases "
                     "between-species tests", fontsize=10.5, loc="left", color=INK,
                     weight="semibold", pad=6)
        ax.set_xlabel("share of crowns with a usable fit in 2021–2023", fontsize=9, color=INK2)
    else:
        ax.text(0.5, 0.5, "pipeline not yet run", ha="center", va="center", color=INK3,
                transform=ax.transAxes)
        ax.set_axis_off()
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=9)

    open_ended = G[G.open_ended] if len(G) else G
    n_stale = len(open_ended)
    fig.suptitle("Imagery and LiDAR coverage behind the current analysis", x=0.012, ha="left",
                 fontsize=15, weight="semibold", y=0.975)
    fig.text(0.012, 0.935,
             f"{len(M)} months of archive across {len(regions)} order regions. "
             f"{len(G)} structural holes, of which {n_stale} are open-ended (the record simply stops).",
             fontsize=9.5, color=INK2, ha="left")
    fig.text(0.012, 0.905,
             "Regenerate with `python -m treespec.coverage_report` after any new imagery lands — "
             "it reads whatever orders are on disk.",
             fontsize=9, color=INK3, ha="left", style="italic")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    print(f"wrote {path}")


# ----------------------------------------------------------------------------- report
def write_report(M, G, S, reg, per_season, sp, lid, out=OUT):
    L = []
    A = L.append
    A("# Coverage report — imagery and LiDAR behind the current analysis\n")
    A(f"*Generated by `python -m treespec.coverage_report` from {len(M)} months of archive "
      f"across {len(M.columns)} order regions. Re-run after any new imagery lands.*\n")

    A("## 1. Headline\n")
    oe = G[G.open_ended] if len(G) else G
    mid = G[~G.open_ended] if len(G) else G
    A(f"- **{len(G)} structural holes** (contiguous runs of ≥ {MIN_GAP} months with no imagery).")
    A(f"- **{len(mid)} mid-record**, which destroy the seasons they fall in.")
    A(f"- **{len(oe)} open-ended** — the record simply stops and has not resumed.")
    A("- Thin-but-present months are **not** counted; only holes, because only a hole "
      "corresponds to an order that could be placed.\n")

    A("## 2. Structural holes\n")
    if len(G):
        A("| Region | From | To | Months | Kind |")
        A("|---|---|---|---|---|")
        for _, g in G.iterrows():
            A(f"| {g.region} | {g.start} | {g.end} | **{g.months}** | {g.kind} |")
    else:
        A("None.")
    A("")

    A("## 3. Fittable seasons\n")
    A(f"A season counts as fittable for a crown when it has ≥ {MIN_OBS} clear scenes **and** "
      f"≥ {MIN_LIMB} in **each transition window** — Sep–Nov around the median green-up "
      "(7 Oct) and Apr–Jun around the median leaf-off (16 May). A double-logistic fit needs "
      "both limbs, so a hole mid-season is as destructive as no data, and a season sampled "
      "only in February has not observed senescence however many scenes it has.\n")
    A("| Region | Season | Scenes | Sep–Nov | Apr–Jun | Green-up seen | Leaf-off seen | Fittable |")
    A("|---|---|---|---|---|---|---|---|")
    for _, r in reg.sort_values(["region", "season"]).iterrows():
        flag = " ⚠️" if r.share_fittable < 0.5 else ""
        A(f"| {r.region} | {int(r.season)} | {int(r.n_scenes)} | {int(r.scenes_greenup)} | "
          f"{int(r.scenes_senescence)} | {r.share_greenup_ok:.0%} | {r.share_senescence_ok:.0%} | "
          f"**{r.share_fittable:.0%}**{flag} |")
    A("")

    if per_season is not None and len(per_season):
        A("## 4. Realised — what the pipeline actually fitted\n")
        A("| Season | Oaks | Converged fits | Share |")
        A("|---|---|---|---|")
        for _, r in per_season.iterrows():
            A(f"| {int(r.season_year)} | {int(r.crowns):,} | {int(r.fits):,} | {r.share:.0%} |")
        A("")

    if sp is not None and len(sp):
        A("## 5. Retention by species\n")
        A("The loss is **non-random**, which is what biases between-species comparisons "
          "rather than merely shrinking them.\n")
        A("| Species | Crowns | With a usable fit | Retention |")
        A("|---|---|---|---|")
        for _, r in sp.iterrows():
            nm = r.sp_list.replace("Quercus_", "*Q. ") + "*" if r.sp_list.startswith("Quercus_") else r.sp_list
            A(f"| {nm} | {int(r.crowns):,} | {int(r.with_fit):,} | **{r.retention:.0%}** |")
        A("")

    if lid is not None and len(lid):
        A("## 6. LiDAR\n")
        A("| Epoch | Crowns | With a height | Share |")
        A("|---|---|---|---|")
        for _, r in lid.iterrows():
            A(f"| {int(r.epoch)} | {int(r.crowns):,} | {int(r.with_height):,} | {r.share:.1%} |")
        A("\nLiDAR completeness is independent of the imagery gaps — a hole in one is not a "
          "hole in the other, and conflating them sends the investigation the wrong way.\n")

    A("## 7. Figure\n")
    A("`output/figures/fig13_coverage.png`\n")
    p = f"{out}/COVERAGE_REPORT.md"
    open(p, "w").write("\n".join(L))
    print(f"wrote {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default=FEAT)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--min-obs", type=int, default=MIN_OBS)
    a = ap.parse_args()

    orders = load_orders(a.feat)
    print(f"{len(orders)} orders, "
          f"{len({r for o in orders for r in [o['region']]})} regions, "
          f"{len(set().union(*[set(o['lab'].tolist()) for o in orders])):,} distinct crowns")
    M = by_month(orders)
    G = gaps(M)
    S, reg = by_season(orders, min_obs=a.min_obs)
    per_season, sp = realised(a.out)
    lid = lidar_coverage(a.out)

    os.makedirs(a.out, exist_ok=True)
    M.to_csv(f"{a.out}/coverage_by_month.csv")
    G.to_csv(f"{a.out}/coverage_gaps.csv", index=False)
    S.to_csv(f"{a.out}/coverage_by_season.csv", index=False)
    print(f"\n{len(G)} structural holes (>= {MIN_GAP} contiguous months with no imagery):")
    for _, g in G.iterrows():
        print(f"  {g.region:6s} {g.start} .. {g.end}  {g.months:3d} months   {g.kind}")
    figure(M, G, reg, per_season, sp)
    write_report(M, G, S, reg, per_season, sp, lid, out=a.out)


if __name__ == "__main__":
    main()
