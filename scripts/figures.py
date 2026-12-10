"""Figures for the ACT lidar vs 2025 canopy report comparison.

Usage: python figures.py <data dir with comparison.csv, summary.csv, act_divisions.gpkg> <chm dir> <fig dir>
"""
import sys
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds

D, CHM, F = sys.argv[1:4]
cmp_ = pd.read_csv(f"{D}/comparison.csv")
S = pd.read_csv(f"{D}/summary.csv")
PAIRS = list(S.pairing)
COL = {"1 m / 1 m": "#257de0", "0.5 m / 0.5 m": "#00b894", "1 m / 0.5 m (report)": "#f47230",
       "0.5 m / 1 m": "#6a4ce2"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})


def label(p):
    return p.replace(" (report)", "")


# ---- 1. urban-footprint canopy, 2020 -> 2025, by resolution ----
fig, ax = plt.subplots(figsize=(6.6, 4.6))
r11 = S[S.pairing == "1 m / 1 m"].iloc[0]; r55 = S[S.pairing == "0.5 m / 0.5 m"].iloc[0]; rep = S.iloc[0]
lines = [("Lidar, 1 m pixels both years", r11.overall2020, r11.overall2025, "#257de0", "-"),
         ("Lidar, 0.5 m pixels both years", r55.overall2020, r55.overall2025, "#00b894", "-"),
         ("Lidar, 1 m (2020) to 0.5 m (2025)", r11.overall2020, r55.overall2025, "#f47230", (0, (4, 3))),
         ("Report", rep.rep_overall2020_areaweighted, rep.rep_overall2025_areaweighted, "#191919", (0, (1, 2)))]
for name, a, b, c, ls in lines:
    ax.plot([0, 1], [a, b], color=c, lw=2.2, ls=ls, zorder=3)
    ax.plot([0, 1], [a, b], "o", color=c, ms=7, mec="white", mew=1.5, zorder=4)
# label positions set by hand: the 0.5 m line and the 1 m -> 0.5 m line end at the same value
ypos = {lines[0][0]: lines[0][2], lines[3][0]: lines[3][2] + 0.35, lines[2][0]: lines[2][2] - 0.05,
        lines[1][0]: lines[1][2] - 0.55}
for name, a, b, c, ls in lines:
    y = ypos[name]
    ax.plot([1.06, 1.16], [y, y], color=c, lw=2.2, ls=ls, clip_on=False)
    ax.text(1.19, y, f"{name}  {b - a:+.1f} %", va="center", color=INK, fontsize=9)
ax.set_xticks([0, 1], ["2020", "2025"]); ax.set_xlim(-0.12, 2.45)
ax.set_ylabel("Tree cover above 3 m, % of urban footprint")
ax.grid(axis="y", color=GRID); ax.spines["bottom"].set_visible(False); ax.tick_params(axis="x", length=0)
fig.tight_layout(); fig.savefig(f"{F}/fig1_overall.png", dpi=200); plt.close(fig)

# ---- 2. suburb change: lidar vs report, one panel per pairing ----
fig, axs = plt.subplots(1, 4, figsize=(13, 3.9), sharex=True, sharey=True)
lim = (-10, 6)
for ax, p in zip(axs, PAIRS):
    d = cmp_[cmp_.pairing == p]; s = S[S.pairing == p].iloc[0]
    ax.axhline(0, color=GRID, lw=1); ax.axvline(0, color=GRID, lw=1)
    ax.plot(lim, lim, color=INK2, lw=1, ls=":")
    ax.scatter(d.rep_change, d.lid_change, s=16, color=COL[p], edgecolor="white", lw=0.4, zorder=3)
    ax.set_title(f"2020 {p.split(' / ')[0]}, 2025 {label(p.split(' / ')[1])}", fontsize=10, color=INK)
    ax.text(0.03, 0.97, f"mean offset {s.change_bias:+.2f} %\nr = {s.change_r:.2f}", transform=ax.transAxes,
            va="top", fontsize=9, color=INK)
    ax.set_xlim(lim); ax.set_ylim(-10, 12); ax.set_xlabel("Report change 2020→2025 (%)")
axs[0].set_ylabel("Lidar change 2020→2025 (%)")
fig.tight_layout(); fig.savefig(f"{F}/fig2_change_scatter.png", dpi=200); plt.close(fig)

# ---- 3. suburb levels: lidar vs report by year and resolution ----
fig, axs = plt.subplots(1, 4, figsize=(13, 4.2))
combos = [(2020, 1.0, "1 m / 1 m"), (2020, 0.5, "0.5 m / 0.5 m"), (2025, 1.0, "1 m / 1 m"),
          (2025, 0.5, "0.5 m / 0.5 m")]
for ax, (yr, res, p) in zip(axs, combos):
    d = cmp_[cmp_.pairing == p]
    x, y = d[f"rep{yr}"], d[f"lid{yr}"]
    used = (yr == 2020 and res == 1.0) or (yr == 2025 and res == 0.5)
    ax.plot([0, 50], [0, 50], color=INK2, lw=1, ls=":")
    ax.scatter(x, y, s=16, color="#f47230" if used else "#9c9c9c", edgecolor="white", lw=0.4, zorder=3)
    ax.set_title(f"{yr} at {res:g} m" + ("  (report's choice)" if used else ""), fontsize=10, color=INK)
    ax.text(0.03, 0.97, f"mean offset {(y - x).mean():+.2f} %\nRMSE {np.sqrt(((y - x) ** 2).mean()):.2f} %",
            transform=ax.transAxes, va="top", fontsize=9, color=INK)
    ax.set_xlim(0, 50); ax.set_ylim(0, 55)
    ax.set_xlabel(f"Report tree cover {yr} (%)")
    ax.set_ylabel(f"Lidar tree cover {yr}, {res:g} m cells (%)")
fig.tight_layout(); fig.savefig(f"{F}/fig3_levels.png", dpi=200); plt.close(fig)

# ---- 4. suburbs declining, by pairing ----
fig, ax = plt.subplots(figsize=(6.4, 3.2))
names = ["Report"] + PAIRS
vals = [S.iloc[0].rep_n_declined] + list(S.n_declined)
cols = ["#191919"] + [COL[p] for p in PAIRS]
yy = np.arange(len(names))[::-1]
ax.barh(yy, vals, color=cols, height=0.62)
for y, v in zip(yy, vals):
    ax.text(v + 1.5, y, f"{v}", va="center", color=INK, fontsize=9)
ax.set_yticks(yy, ["Report"] + [f"Lidar {label(p)}" for p in PAIRS])
ax.set_xlim(0, 121); ax.set_xlabel("Suburbs where cover fell 2020→2025 (of 121)")
ax.axvline(60.5, color=GRID, lw=1)
fig.tight_layout(); fig.savefig(f"{F}/fig4_n_declined.png", dpi=200); plt.close(fig)

# ---- 5. maps of suburb change ----
div = gpd.read_file(f"{D}/act_divisions.gpkg")
div["key"] = div.DIVISION_NAME.str.upper()
maps = [("Report", None)] + [(p, p) for p in ["1 m / 0.5 m (report)", "1 m / 1 m", "0.5 m / 0.5 m"]]
fig, axs = plt.subplots(1, 4, figsize=(13, 5.2))
norm = matplotlib.colors.TwoSlopeNorm(vmin=-6, vcenter=0, vmax=6)
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#b2182b", "#ef8a62", "#f2f2f2", "#67a9cf", "#2166ac"])
for ax, (t, p) in zip(axs, maps):
    d = cmp_[cmp_.pairing == (p or PAIRS[0])].copy()
    d["key"] = d.suburb.str.upper()
    g = div.merge(d, on="key")
    g.plot(column="rep_change" if p is None else "lid_change", ax=ax, cmap=cmap, norm=norm, edgecolor="white", lw=0.3)
    ax.set_title("Report" if p is None else f"Lidar 2020 {p.split(' / ')[0]}, 2025 {label(p.split(' / ')[1])}",
                 fontsize=10, color=INK)
    ax.set_axis_off()
    ax.title.set_position((0.5, 1.0)); ax.set_anchor("N")
cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs, orientation="horizontal",
                  fraction=0.04, pad=0.02, aspect=50)
cb.set_label("Change in tree cover 2020→2025 (%)")
fig.savefig(f"{F}/fig5_change_maps.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---- 6. what resolution does to one patch of canopy ----
x0, y0, w = 692450, 6084450, 120  # a 120 m square in the smoke-test tile
fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
for ax, (yr, r) in zip(axs, [(2020, "r050"), (2020, "r100"), (2025, "r050"), (2025, "r100")]):
    with rasterio.open(f"{CHM}/{yr}/{r}/692000_6084000.tif") as src:
        a = src.read(1, window=from_bounds(x0, y0, x0 + w, y0 + w, src.transform))
    can = (a >= 300) & (a != 65535)
    ax.imshow(np.where(can, 1, 0), cmap=matplotlib.colors.ListedColormap(["#f2f2f2", "#008a17"]),
              extent=(0, w, 0, w), interpolation="nearest")
    ax.set_title(f"{yr}, {'0.5' if r == 'r050' else '1'} m pixels: {100 * can.mean():.1f} %", fontsize=10, color=INK)
    ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout(); fig.savefig(f"{F}/fig6_pixel_example.png", dpi=200); plt.close(fig)
print("Saved figures to", F)
