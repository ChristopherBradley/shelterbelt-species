"""PlanetScope coverage figures: scenes per month by order region, and a map of the regions.

WHY NOT coverage_report. That module counts scenes from the extracted ts2_*.npz features, so
it cannot show an order until the reprocessing chain has run on it. This one counts scenes
straight from the delivered orders on disk (one scene = one *_SR_8b_clip.tif), so a new
order shows up as soon as it has downloaded. Scenes are de-duplicated per region, because
consecutive orders share their boundary dates.

WHICH ORDERS. Only paths.CANBERRA_ORDERS, the orders the pipeline actually uses. WODN/7489612d
is left out as it is there. Note that 7489612d (delivered 2024-07) holds 491 of the 492 SR
scenes of the backfill order a74286e6, pixel-identical and on the same footprint, so the
exclusion in paths.py looks mistaken rather than the data being absent.

THE BACKFILL. WODN/a74286e6 (Mar 2021 -> Dec 2022) filled the WODN hole. Months where it
added scenes are outlined in the heatmap so the fill is visible, and the holes that REMAIN
are marked with the same rule as coverage_report.gaps (>= 2 contiguous months with no scenes).

FOOTPRINTS. Each order is clipped to its region's AOI, so the footprint drawn on the map is
the bounds of that region's clipped scenes, not the full Planet scene footprint.

Outputs
    output/figures/planet_scenes_per_month.png
    output/figures/planet_order_regions_map.png

Usage:
    python -m treespec.plot_planet_coverage
"""
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
from matplotlib.patches import Rectangle

from treespec import paths
from treespec.coverage_report import gaps

FIG_HEAT = "output/figures/planet_scenes_per_month.png"
FIG_MAP = "output/figures/planet_order_regions_map.png"
BACKFILL = ("WODN", "a74286e6")
ACT_OUTLINE = "/g/data/xe2/cb8590/Outlines/STE_2021_AUST_GDA2020.shp"
REGION_NAMES = {"ARBO": "Arboretum / Inner South-West", "BELC": "Belconnen",
                "MJRA": "Majura / Inner North", "WODN": "Woden / Weston Creek / Tuggeranong"}

INK, INK2, INK3, GRID = "#0b0b0b", "#52514e", "#8a8a85", "#e4e3df"
FLAG, FILL = "#a83a10", "#d9480f"
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
# categorical order, fixed (dataviz reference palette)
REGION_COL = {"ARBO": "#2a78d6", "BELC": "#e8871e", "MJRA": "#1baf7a", "WODN": "#b34fb5"}

SCENE = re.compile(r"^(\d{8})_(\d{6}(?:_\d+)?_\w{4})_3B_AnalyticMS_SR_8b_clip\.tif$")


def order_dir(region, prefix):
    hits = glob.glob(f"{paths.PLANET_FARMS}/{region}/{prefix}*/PSScene")
    if len(hits) != 1:
        raise SystemExit(f"expected one order dir for {region}/{prefix}, found {hits}")
    return hits[0]


def scenes():
    """One row per (region, order, scene) from the delivered SR rasters."""
    rows = []
    for region, prefix in paths.CANBERRA_ORDERS:
        d = order_dir(region, prefix)
        for f in os.listdir(d):
            m = SCENE.match(f)
            if m:
                rows.append(dict(region=region, order=prefix, scene=f"{m[1]}_{m[2]}",
                                 date=pd.Timestamp(m[1]), path=os.path.join(d, f)))
    return pd.DataFrame(rows)


def by_month(S):
    """Unique scenes per month per region, over the full span of the archive."""
    u = S.drop_duplicates(["region", "scene"])
    months = pd.period_range(u.date.min().to_period("M"), u.date.max().to_period("M"), freq="M")
    M = (u.assign(month=u.date.dt.to_period("M")).groupby(["month", "region"]).size()
          .unstack(fill_value=0).reindex(months, fill_value=0))
    M.index = M.index.astype(str)
    M.index.name = "month"
    return M[sorted(M.columns)]


def heatmap(S, path=FIG_HEAT):
    M = by_month(S)
    regions = list(M.columns)
    G = gaps(M)

    # months where the backfill contributed a scene no other order had
    other = set(S[(S.region == BACKFILL[0]) & (S.order != BACKFILL[1])].scene)
    bf = S[(S.region == BACKFILL[0]) & (S.order == BACKFILL[1]) & ~S.scene.isin(other)]
    bf_months = bf.date.dt.to_period("M").astype(str).value_counts()

    bounds = [1, 5, 10, 15, 20, 30, 40, max(50, int(M.values.max()) + 1)]
    cmap = LinearSegmentedColormap.from_list("b", BLUES, N=len(bounds) - 1)
    norm = BoundaryNorm(bounds, cmap.N)

    fig = plt.figure(figsize=(14.5, 4.2))
    ax = fig.add_axes([0.075, 0.13, 0.80, 0.66])
    cax = fig.add_axes([0.895, 0.13, 0.013, 0.66])
    months = pd.PeriodIndex(M.index, freq="M").to_timestamp()
    for i, r in enumerate(regions):
        y = len(regions) - 1 - i
        v = M[r].values
        ax.barh([y] * len(v), width=[pd.Period(m, "M").days_in_month for m in M.index], left=months,
                height=0.66, color=[GRID if x == 0 else cmap(norm(x)) for x in v],
                edgecolor="white", linewidth=0.6)
        if r == BACKFILL[0]:
            for m in bf_months.index:
                x0 = pd.Period(m, "M").to_timestamp()
                ax.add_patch(Rectangle((x0, y - 0.33), pd.Timedelta(days=pd.Period(m, "M").days_in_month),
                                       0.66, facecolor="none", edgecolor=FILL, lw=1.3, zorder=3))
            x0 = pd.Period(bf_months.index.min(), "M").to_timestamp()
            x1 = pd.Period(bf_months.index.max(), "M").to_timestamp() + pd.Timedelta(days=31)
            ax.text(x0 + (x1 - x0) / 2, y + 0.42,
                    f"filled by backfill order {BACKFILL[1]}: {len(bf):,} scenes, "
                    f"{x0:%b %Y} – {pd.Period(bf_months.index.max(), 'M').to_timestamp():%b %Y}",
                    ha="center", va="bottom", fontsize=8.5, color=FILL, weight="semibold")
    for _, g in G.iterrows():
        y = len(regions) - 1 - regions.index(g.region)
        x0 = pd.Period(g.start, freq="M").to_timestamp()
        x1 = pd.Period(g.end, freq="M").to_timestamp() + pd.Timedelta(days=31)
        ax.plot([x0, x1], [y - 0.40, y - 0.40], color=FLAG, lw=2.4, solid_capstyle="butt")
        ax.text(x0 + (x1 - x0) / 2, y - 0.45, f"{g.months} mo" + (" (record ends)" if g.open_ended else ""),
                fontsize=8, color=FLAG, ha="center", va="top", weight="semibold")

    ax.set_yticks(range(len(regions)))
    ax.set_yticklabels([f"{r}  ({S[S.region == r].scene.nunique():,})" for r in regions[::-1]], fontsize=10)
    ax.set_ylim(-0.95, len(regions) - 0.35)
    ax.set_xlim(months.min() - pd.Timedelta(days=10), months.max() + pd.Timedelta(days=41))
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, left=False)

    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="neither")
    cb.set_label("scenes per month", color=INK2, fontsize=9)
    cb.ax.tick_params(labelsize=8, colors=INK2)
    cb.outline.set_visible(False)

    fig.text(0.012, 0.935, "PlanetScope scenes per month, by order region", fontsize=14,
             weight="semibold", color=INK)
    fig.text(0.012, 0.87,
             f"8-band SR scenes delivered, {M.index[0]} to {M.index[-1]}, de-duplicated across orders "
             f"(total per region in brackets). Grey = no scenes that month. "
             f"Red bars = holes of ≥ 2 months that remain.", fontsize=9.2, color=INK2)
    fig.text(0.012, 0.015, "Counts are all delivered scenes, before any cloud filtering; clear "
             "observations per crown are fewer.", fontsize=8.5, color=INK3, style="italic")
    fig.savefig(path, dpi=170, facecolor="white")
    print(f"wrote {path}")
    return M, G


def footprints(S):
    """Per region: bounds of its clipped scenes in ACT_CRS (sampled; every order is clipped to one AOI)."""
    import rasterio
    from rasterio.warp import transform_bounds
    out = {}
    for r, d in S.groupby("region"):
        b = []
        for p in d.path.iloc[:: max(1, len(d) // 20)]:
            with rasterio.open(p) as s:
                b.append(transform_bounds(s.crs, paths.ACT_CRS, *s.bounds))
        b = np.array(b)
        out[r] = (b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max())
    return out


def region_map(S, path=FIG_MAP):
    import geopandas as gpd
    act = gpd.read_file(ACT_OUTLINE).query("STE_NAME21 == 'Australian Capital Territory'").to_crs(paths.ACT_CRS)
    fp = footprints(S)
    try:
        trees = gpd.read_file(paths.SINGLES_2020, columns=[]).to_crs(paths.ACT_CRS)
        tx, ty = trees.geometry.centroid.x.values, trees.geometry.centroid.y.values
    except Exception as e:      # context layer only: the map still stands without it
        print(f"tree layer not drawn: {e}")
        tx = ty = None

    b = np.array(list(fp.values()))
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    fig, ax = plt.subplots(figsize=(11, 10))
    act.plot(ax=ax, facecolor="#f4f3f0", edgecolor=INK3, lw=0.9)
    if tx is not None:
        ax.scatter(tx, ty, s=0.25, color="#8f8e89", lw=0, rasterized=True, zorder=2)
    for r, (a0, b0, a1, b1) in sorted(fp.items()):
        c = REGION_COL[r]
        ax.add_patch(Rectangle((a0, b0), a1 - a0, b1 - b0, facecolor=c, alpha=0.10, edgecolor="none", zorder=3))
        ax.add_patch(Rectangle((a0, b0), a1 - a0, b1 - b0, facecolor="none", edgecolor=c, lw=2.2, zorder=4))

    # labels sit OUTSIDE the map extent of the boxes, joined by a leader to a box corner,
    # because the footprints overlap and a label inside one covers its neighbour
    place = {"BELC": ((x0 - 11500, y1 - 1500), "tl"), "MJRA": ((x1 + 2500, y1 - 1500), "tr"),
             "ARBO": ((x1 + 2500, 6101500), "r"), "WODN": ((x0 - 11500, y0 + 9000), "bl")}
    for r, (xy, _) in place.items():
        a0, b0, a1, b1 = fp[r]
        anchor = {"tl": (a0, b1), "tr": (a1, b1), "r": (a1, (b0 + b1) / 2), "bl": (a0, b0)}[place[r][1]]
        d = S[S.region == r]
        ax.annotate(f"{r} — {REGION_NAMES[r]}\n{d.scene.nunique():,} scenes in {d.order.nunique()} orders\n"
                    f"{d.date.min():%b %Y} – {d.date.max():%b %Y}\n{(a1 - a0) / 1000:.0f} × {(b1 - b0) / 1000:.0f} km",
                    anchor, xy, fontsize=8.6, color=INK, va="top", ha="left", zorder=6,
                    bbox=dict(boxstyle="square,pad=0.35", facecolor="white", edgecolor=REGION_COL[r], lw=1.2),
                    arrowprops=dict(arrowstyle="-", color=REGION_COL[r], lw=1.0, shrinkA=0, shrinkB=0))

    ax.set_xlim(x0 - 12000, x1 + 13500)
    ax.set_ylim(y0 - 3000, y1 + 1500)
    ax.set_aspect("equal")
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.set_xlabel("Easting (m, GDA2020 / MGA 55)", color=INK2, fontsize=9)
    ax.set_ylabel("Northing (m)", color=INK2, fontsize=9)

    # 5 km scale bar, bottom left
    sx, sy = ax.get_xlim()[0] + 1500, ax.get_ylim()[0] + 1200
    ax.plot([sx, sx + 5000], [sy, sy], color=INK, lw=3, solid_capstyle="butt")
    ax.text(sx + 2500, sy + 400, "5 km", ha="center", fontsize=8.5, color=INK)

    # whole-ACT locator, bottom right
    ins = ax.inset_axes([0.73, 0.02, 0.26, 0.36])
    act.plot(ax=ins, facecolor="#f4f3f0", edgecolor=INK3, lw=0.6)
    for r, (a0, b0, a1, b1) in fp.items():
        ins.add_patch(Rectangle((a0, b0), a1 - a0, b1 - b0, facecolor="none", edgecolor=REGION_COL[r], lw=1))
    ins.set_xticks([]); ins.set_yticks([]); ins.set_aspect("equal")
    for s in ins.spines.values():
        s.set_color(GRID)
    ins.set_title("ACT", fontsize=8, color=INK2, pad=2)

    ax.set_title("PlanetScope order regions", loc="left", fontsize=14, weight="semibold", color=INK, pad=24)
    ax.text(0, 1.012, "Rectangles = extent of each region's clipped scenes (they overlap). Grey dots = mapped "
            "urban trees, ACT register 2020.", transform=ax.transAxes, fontsize=8.8, color=INK2)
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    print(f"wrote {path}")


def main():
    S = scenes()
    M, G = heatmap(S)
    print(M.sum().to_string())
    print(G.to_string() if len(G) else "no remaining holes")
    region_map(S)


if __name__ == "__main__":
    main()
