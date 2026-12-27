"""Figures of the doc written for the ACT Government (canopy cover and tree crowns, 2020 and 2025).

  cover      canopy cover of the 121 suburbs in 2020 and 2025 with one cell size in both years, and the change per suburb (1 m cells)
  crowns     tree crowns of both surveys on ACTmapi photos, at two places on public open space
  districts  crowns gone and new, and average growth of the matched trees, per district (121 suburbs)
  cellsize   one 60 m square of the 2025 lidar gridded at 1 m and at 0.5 m
  dots       canopy cover per suburb from the lidar at 1 m and 0.5 m against the ACT Government's report, 2020 and 2025

How the places are chosen (then looked at by eye):
  crowns     120 m squares, counting crowns of >= 20 m2 whose centre is on ACTmapi "Urban Open Space Asset" land:
             the square with the most new crowns, and the square with the most of both layers (largest smaller count)
  cellsize   the 60 m square in a suburb whose 2025 cover at 1 m and at 0.5 m is closest to the average of the 121 suburbs

Cover per suburb comes from replicate_divisions.csv and artifact_footprint.csv (shelterbelts3 actgov_replicate_compare.py):
class-5 returns, canopy >= 3 m, 1 m cells = c5_f0, 0.5 m cells with gaps up to 8 m2 filled = c5_f32.

Usage: python actgov_doc_figures.py OUTDIR [cover crowns districts cellsize dots]
"""
import glob, os, sqlite3, sys
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import shapely
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
sys.path.insert(0, os.path.expanduser("~/Projects/tree-mortality/src"))
import config, imagery as I
config.ACT_FULL["2025-03"] = ("2025_03_urban_75mm", "tile")      # one month after the 2025 lidar, suburbs only

S = "/scratch/xe2/cb8590"
REP = f"{S}/tree_change_objects_20261207/actgov_method/replicate"
GPKG = f"{S}/act_tree_crowns_share/act_urban_tree_crowns_2020_2025.gpkg"
OPEN = f"{S}/act_lidar/act_urban_open_space.gpkg"      # ACTmapi feature service ACTGOV_Urban_Open_Space_Asset, 27 Dec 2026
GREEN, VIOLET, GONE, NEW, GREY, TXT2, INK = "#008a17", "#6a4ce2", "#f47230", "#257de0", "#9a9a9a", "#666666", "#191919"
PH_GONE, PH_NEW = "#ff5a36", "#19c7e6"                 # on photos, the colours of the shared layers and the app
V1, V05 = "c5_f0_{}_1m", "c5_f32_{}_05m"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.axisbelow": True})


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig); print("Saved:", f"{OUT}/{name}.png")


def suburbs():
    return pd.read_csv(f"{REP}/replicate_divisions.csv")


def cover():
    A = pd.read_csv(f"{REP}/artifact_footprint.csv").set_index("what").est
    fig, (a, m) = plt.subplots(1, 2, figsize=(10.5, 5.2), gridspec_kw=dict(width_ratios=[1, 1.05], wspace=0.12))
    for y0, y1, c, l in ((A.level2020_1m, A.level2025_1m, GREEN, "1 m cells\nin both years"),
                         (A.level2020_05m, A.level2025_05m, VIOLET, "0.5 m cells\nin both years")):
        a.plot([2020, 2025], [y0, y1], color=c, lw=2.5, marker="o", ms=9, mec="white", mew=1.5, clip_on=False)
        a.text(2019.75, y0, f"{y0:.1f} %", ha="right", va="center", color=INK, fontsize=12)
        a.text(2025.25, y1, f"{y1:.1f} %", ha="left", va="center", color=INK, fontsize=12, fontweight="bold")
        a.text(2022.5, (y0 + y1) / 2 + 0.45, l, ha="center", va="bottom", color=INK, fontsize=10.5)
    a.set_xlim(2018.7, 2026.3); a.set_ylim(18, 26.5); a.set_xticks([2020, 2025]); a.set_yticks([])
    a.spines["left"].set_visible(False); a.tick_params(axis="x", length=0, labelsize=12)
    a.set_title("Canopy cover across the 121 suburbs", loc="left", fontsize=12, color=INK, pad=3)
    D = suburbs(); D["chg"] = D[V1.format(2025)] - D[V1.format(2020)]
    g = gpd.read_file(f"{S}/act_lidar/act_divisions.gpkg").to_crs(7855); g["division"] = g.DIVISION_NAME.str.upper()
    g = g.merge(D[["division", "chg"]], on="division", validate="1:1"); assert len(g) == 121
    cmap = LinearSegmentedColormap.from_list("d", ["#b2460f", GONE, "#f6c1a4", "#efefef", "#a9c9f1", NEW, "#0b4a96"]); norm = TwoSlopeNorm(0, -6, 6)
    g.plot(column="chg", ax=m, cmap=cmap, norm=norm, edgecolor="white", lw=0.4); m.set_axis_off(); m.set_anchor("N")
    m.text(-0.05, 1.0, "Change per suburb, 2020 to 2025 (1 m cells)", transform=m.transAxes, fontsize=12, color=INK, va="bottom")
    x = m.inset_axes([-0.05, 0.04, 0.05, 0.36]); cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=x)
    cb.set_ticks([-6, -3, 0, 3, 6]); cb.set_ticklabels(["-6 %", "-3 %", "0", "+3 %", "+6 %"]); cb.outline.set_visible(False); x.tick_params(length=0)
    save(fig, "cover"); print("suburbs up", int((D.chg > 0.05).sum()), "down", int((D.chg < -0.05).sum()), "flat", int((D.chg.abs() <= 0.05).sum()))


def crown_places():
    """The two 120 m squares of the rule in the module docstring: {label: (x0, y0)}."""
    W, land = 120, gpd.read_file(OPEN)[["ASSET_NAME", "geometry"]]
    n, name = {}, []
    for l in ("removed_2020_2025", "new_2020_2025"):
        d = pyogrio.read_dataframe(GPKG, layer=l, where="area_m2 >= 20")
        p = gpd.GeoDataFrame(d[["suburb"]], geometry=d.geometry.centroid, crs=7855); p = gpd.sjoin(p, land, predicate="within"); p = p[~p.index.duplicated()]
        p["c"] = [f"{int(x // W)}_{int(y // W)}" for x, y in zip(p.geometry.x, p.geometry.y)]; n[l] = p.groupby("c").size(); name.append(p)
    t = pd.DataFrame(n).fillna(0).astype(int); t["both"] = t.min(axis=1); t["all"] = t.iloc[:, 0] + t.iloc[:, 1]
    q = pd.concat(name).groupby("c").agg(suburb=("suburb", lambda s: s.mode().iloc[0]), place=("ASSET_NAME", lambda s: s.mode().iloc[0]))
    out = []
    for by in (["new_2020_2025", "all"], ["both", "all"]):
        r = t.sort_values(by, ascending=False).head(3).join(q); print(r.to_string()); k = r.index[0]
        out.append((q.suburb[k], *[int(v) * W for v in k.split("_")], W))
    return out


def crowns():
    P = crown_places()
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 11), gridspec_kw=dict(wspace=0.03, hspace=0.10))
    for i, (sub, x, y, w) in enumerate(P):
        b = (x, y, x + w, y + w)
        for j, (cap, yr, l, c, t) in enumerate((("2020-04", 2020, "removed_2020_2025", PH_GONE, "April 2020"), ("2025-03", 2025, "new_2020_2025", PH_NEW, "March 2025"))):
            a = ax[i, j]; a.imshow(I.act_window(cap, *b, 0.1), extent=(b[0], b[2], b[1], b[3]))
            al = pyogrio.read_dataframe(GPKG, layer=f"crowns_{yr}", bbox=b); al = al[al.status == "matched"]
            ch = pyogrio.read_dataframe(GPKG, layer=l, bbox=b); print(sub, yr, "matched", len(al), l, len(ch))
            for d, col, lw in ((al, "white", 1.0), (ch, c, 2.4)):
                for g in shapely.get_parts(d.geometry.values):
                    a.plot(*g.exterior.xy, color=col, lw=lw)
            a.set_xlim(b[0], b[2]); a.set_ylim(b[1], b[3]); a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values(): s.set_visible(False)
            a.set_title(f"{sub}, {t}", loc="left", fontsize=12, color=INK)
            if j == 0:
                a.plot([b[0] + 6, b[0] + 26], [b[1] + 6] * 2, color="white", lw=4, solid_capstyle="butt"); a.text(b[0] + 16, b[1] + 8, "20 m", color="white", ha="center", va="bottom", fontsize=11, fontweight="bold")
    h = [Line2D([], [], color="#bbbbbb", lw=2.5), Line2D([], [], color=PH_GONE, lw=2.5), Line2D([], [], color=PH_NEW, lw=2.5)]
    fig.legend(h, ["tree in both surveys (white on the photos)", "gone by 2025", "new in 2025"], loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=3, fontsize=12, handlelength=1.6)
    save(fig, "crowns")


def districts():
    con = sqlite3.connect(f"file:{GPKG}?mode=ro", uri=True)
    d = pd.read_sql("SELECT district, sum(status='matched') matched, sum(status='removed') gone, avg(height_change_m) growth FROM crowns_2020 GROUP BY 1", con).set_index("district")
    d["new"] = pd.read_sql("SELECT district, count(*) n FROM new_2020_2025 GROUP BY 1", con).set_index("district").n
    d = d.sort_values("matched"); print(d.round(2)); print(d.drop(columns="growth").sum())
    print("growth of all matched trees", pd.read_sql("SELECT avg(height_change_m) m FROM crowns_2020 WHERE status='matched'", con).m[0])
    y = np.arange(len(d))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 5.0), sharey=True, gridspec_kw=dict(width_ratios=[1.7, 1], wspace=0.04))
    a.barh(y, -d.gone, 0.68, color=GONE); a.barh(y, d.new, 0.68, color=NEW); a.axvline(0, color="white", lw=2)
    for k, r in enumerate(d.itertuples()):
        a.text(-r.gone - 150, k, f"{r.gone:,}", ha="right", va="center", fontsize=9.5, color=INK); a.text(r.new + 150, k, f"{r.new:,}", ha="left", va="center", fontsize=9.5, color=INK)
        b.text(r.growth + 0.03, k, f"{r.growth:.1f} m", va="center", fontsize=9.5, color=INK)
    a.set_yticks(y, d.index); a.set_xlim(-13500, 11500); a.set_xticks([]); a.tick_params(axis="y", length=0, labelcolor=INK)
    a.text(-300, len(d) - 0.35, "Gone by 2025", ha="right", fontsize=12, color=INK); a.text(300, len(d) - 0.35, "New in 2025", ha="left", fontsize=12, color=INK)
    b.barh(y, d.growth, 0.68, color=GREEN); b.set_xlim(0, 2.1); b.set_xticks([]); b.text(0, len(d) - 0.35, "Average growth, matched trees", fontsize=12, color=INK); b.tick_params(axis="y", length=0)
    a.set_ylim(-0.6, len(d) + 0.2)
    for q in (a, b):
        for s in q.spines.values(): s.set_visible(False)
    save(fig, "districts")


def cellsize():
    W, C = 60, f"{S}/act_lidar/chm/2025"
    A = pd.read_csv(f"{S}/act_lidar/summary.csv").set_index("pairing").overall2025; want = (A["1 m / 1 m"], A["0.5 m / 0.5 m"]); print("average cover", want)
    div, best = gpd.read_file(f"{S}/act_lidar/act_divisions.gpkg").to_crs(7855), []

    def can(r, x0, y0, x, y, w=W):
        with rasterio.open(f"{C}/{r}/{x0}_{y0}.tif") as src:
            a = src.read(1, window=from_bounds(x, y, x + w, y + w, src.transform)); return (a >= 300) & (a != 65535)
    k = 1000 // W; bl = lambda v: 100 * v[:k * W, :k * W].reshape(k, W, k, W).mean(axis=(1, 3))
    for f in sorted(glob.glob(f"{C}/r100/*.tif")):
        x0, y0 = map(int, os.path.basename(f)[:-4].split("_")); d = bl(can("r100", x0, y0, x0, y0, 1000)) - want[0]
        ins = rasterize(div.cx[x0:x0 + 1000, y0:y0 + 1000].geometry, out_shape=(1000, 1000), transform=from_origin(x0, y0 + 1000, 1, 1), fill=0)
        for i, j in np.argwhere((np.abs(d) < 0.1) & (bl(ins > 0) == 100)):
            x, y = x0 + int(j) * W, y0 + 1000 - (int(i) + 1) * W
            best.append((float(np.hypot(d[i, j], 100 * can("r050", x0, y0, x, y).mean() - want[1])), x, y, x0, y0))
    best.sort(); print(best[:5])
    _, x, y, x0, y0 = best[RANK]
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.9), gridspec_kw=dict(wspace=0.05))
    ax[0].imshow(I.act_window("2025-03", x, y, x + W, y + W, 0.1)); ax[0].set_title("Aerial photo, March 2025", loc="left", fontsize=12, color=INK)
    for a, r, l, c in ((ax[1], "r100", "1 m cells", GREEN), (ax[2], "r050", "0.5 m cells", VIOLET)):
        v = can(r, x0, y0, x, y)
        a.imshow(v, cmap=ListedColormap(["#efefef", c]), interpolation="nearest", vmin=0, vmax=1); a.set_title(f"{l}: {100 * v.mean():.0f} % canopy", loc="left", fontsize=12, color=INK)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_visible(False)
    save(fig, "cellsize"); print("place", x, y, div[div.contains(shapely.Point(x + 30, y + 30))].DIVISION_NAME.tolist())


def dots():
    D = suburbs(); fig, ax = plt.subplots(1, 2, figsize=(10.5, 5.3), gridspec_kw=dict(wspace=0.2))
    for a, yr, rep, m in ((ax[0], 2020, "R20", "1 m cells"), (ax[1], 2025, "P25", "0.5 m cells")):
        for v, c, l in ((V1, GREEN, "1 m cells"), (V05, VIOLET, "0.5 m cells")):
            a.scatter(D[rep], D[v.format(yr)], s=30, color=c, edgecolor="white", linewidth=0.7, zorder=3, label=l)
            e = D[v.format(yr)] - D[rep]; print(yr, l, "n", int(e.notna().sum()), "mean", round(e.mean(), 2), "rmse", round((e ** 2).mean() ** 0.5, 2))
        a.plot([0, 50], [0, 50], color=GREY, lw=1.2, zorder=1, label="same as your report")
        a.set_xlim(0, 50); a.set_ylim(0, 50); a.set_aspect("equal"); a.set_xticks(range(0, 51, 10)); a.set_yticks(range(0, 51, 10)); a.grid(color="#eeeeee", lw=0.8)
        a.set_title(f"{yr}: {m} match your report", loc="left", fontsize=13, color=INK)
        a.set_xlabel(f"Canopy cover in your report, {yr} (%)"); a.set_ylabel("Canopy cover from the lidar (%)")
        a.legend(loc="upper left", title="Each dot is one suburb", alignment="left", handletextpad=0.5, borderaxespad=0.2, labelspacing=0.3, handlelength=1.2)
    save(fig, "dots")


if __name__ == "__main__":
    OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); RANK = int(os.environ.get("RANK", 0))
    for k in sys.argv[2:] or ("cover", "crowns", "districts", "cellsize", "dots"):
        globals()[k]()
