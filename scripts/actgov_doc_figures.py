"""Figures of the doc written for the ACT Government (canopy cover and tree crowns, 2020 and 2025).

  cover      canopy cover of the 121 suburbs in 2020 and 2025 with one cell size in both years, and the change per suburb (1 m cells)
  crowns     tree crowns of both surveys on ACTmapi photos, at two places on public open space
  districts  crowns gone and new, and average growth of the matched trees, per district (121 suburbs)
  cellsize   one 60 m square of the 2025 lidar gridded at 1 m and at 0.5 m
  tree       one tree at both cell sizes
  mature     our 2020 crowns against the ACT Government's mature trees of 2020, and those trees in 2025
  labels     one place with crowns gone, new, and native or exotic
  origin     exotic share of the canopy per suburb, and how often native or exotic is right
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
from scipy import ndimage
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
    for y0, y1, c, l, lab, ha, va in ((A.level2020_1m, A.level2025_1m, GREEN, "1 m cells\nin both years", (2022.5, (A.level2020_1m + A.level2025_1m) / 2 + 0.45), "center", "bottom"),
                                      (A.level2020_05m, A.level2025_05m, VIOLET, "0.5 m cells\nin both years", (2023.1, 20.55), "left", "top")):
        a.plot([2020, 2025], [y0, y1], color=c, lw=2.5, marker="o", ms=9, mec="white", mew=1.5, clip_on=False)
        a.text(2019.75, y0, f"{y0:.1f} %", ha="right", va="center", color=INK, fontsize=12)
        a.text(2025.25, y1, f"{y1:.1f} %", ha="left", va="center", color=INK, fontsize=12, fontweight="bold")
        a.text(*lab, l, ha=ha, va=va, color=INK, fontsize=10.5)
    # the report's pairing: 1 m cells in 2020, 0.5 m cells in 2025
    a.plot([2020, 2025], [A.level2020_1m, A.level2025_05m], color=GONE, lw=2.5, ls=(0, (4, 2)), zorder=1.5)
    a.text(2020.15, A.level2020_1m - 1.02, "1 m, then 0.5 m cells\n(as in the report)", ha="left", va="top", color=INK, fontsize=10.5)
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


def tree():
    """One tree at both cell sizes: a crown of 100-160 m2 standing alone on public open space (no other canopy within 3 m of its box), whose loss of
    cover from 1 m to 0.5 m cells is within 1 % of the average of the 121 suburbs; of those, the one with the most gaps inside the 0.5 m crown."""
    D = suburbs(); want = (D[V05.format(2025).replace("f32", "f0")] * D.km2).sum() / (D[V1.format(2025)] * D.km2).sum(); print("0.5 m / 1 m cover on average", round(want, 3))
    land = gpd.read_file(OPEN)[["geometry"]]; d = pyogrio.read_dataframe(GPKG, layer="crowns_2025", where="status='matched' AND area_m2 BETWEEN 100 AND 160 AND height_m BETWEEN 9 AND 20")
    p = gpd.GeoDataFrame(d[["tree_id"]], geometry=d.geometry.centroid, crs=7855); d = d[p.index.isin(gpd.sjoin(p, land, predicate="within").index)]
    b = d.geometry.bounds; d = d[(np.maximum(b.maxx - b.minx, b.maxy - b.miny) <= 15).values].sample(6000, random_state=1); W, out = 22, []

    def grid(x, y, r):
        n = int(W / r); a = np.zeros((n, n), bool)
        for x0 in {x // 1000 * 1000, (x + W - 1) // 1000 * 1000}:
            for y0 in {y // 1000 * 1000, (y + W - 1) // 1000 * 1000}:
                f = f"{S}/act_lidar/chm/2025/{'r100' if r == 1 else 'r050'}/{int(x0)}_{int(y0)}.tif"
                if os.path.exists(f):
                    with rasterio.open(f) as src:
                        v = src.read(1, window=from_bounds(x, y, x + W, y + W, src.transform), boundless=True, fill_value=0); a |= (v >= 300) & (v != 65535)
        return a
    for g, t, s in zip(d.geometry, d.tree_id, d.suburb):
        cx, cy = g.centroid.x, g.centroid.y; x, y = round(cx) - W // 2, round(cy) - W // 2; m = grid(x, y, 1)
        lab, k = ndimage.label(m, np.ones((3, 3))); mine = lab[W // 2 - 2:W // 2 + 2, W // 2 - 2:W // 2 + 2].max()
        if k != 1 or mine == 0 or m[[0, 1, -2, -1]].any() or m[:, [0, 1, -2, -1]].any():
            continue
        h = grid(x, y, .5); gap = (ndimage.binary_fill_holes(h) & ~h).sum() * .25
        if abs(h.sum() * .25 / m.sum() - want) <= .01:
            out.append((-gap, x, y, t, s, int(m.sum()), h.sum() * .25))
    out.sort(); print(len(out), "trees stand alone", out[:6]); _, x, y, t, sub, a1, a05 = out[RANK]
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.9), gridspec_kw=dict(wspace=0.05)); ax[0].imshow(I.act_window("2025-03", x, y, x + W, y + W, .075)); ax[0].set_title(f"{sub}, March 2025", loc="left", fontsize=12, color=INK)
    for a, r, l, c, v in ((ax[1], 1, "1 m cells", GREEN, a1), (ax[2], .5, "0.5 m cells", VIOLET, a05)):
        a.imshow(grid(x, y, r), cmap=ListedColormap(["#efefef", c]), interpolation="nearest", vmin=0, vmax=1, extent=(0, W, 0, W)); a.set_title(f"{l}: {v:.0f} m² of canopy", loc="left", fontsize=12, color=INK)
        a.set_xticks(np.arange(0, W + .1, r), minor=True); a.set_yticks(np.arange(0, W + .1, r), minor=True); a.grid(which="minor", color="white", lw=.5 if r == 1 else .25); a.tick_params(which="both", length=0)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
        for q in a.spines.values(): q.set_visible(False)
    save(fig, "tree")


def mature():
    """Our 2020 crowns against the ACT Government's mature trees of 2020 in the 121 suburbs (crown_checks.py fate): an example, how the crowns pair, and
    what happened to the mature trees by 2025. Example: the 90 m square on public open space with 10 or more mature crowns, covering at most a quarter of it,
    whose share of one-to-one pairs is closest to the share in all suburbs. Two are
    equally close (Macgregor and Duffy); the second one is used because its trees stand apart."""
    g = pd.read_parquet(f"{S}/act_lidar/crown_checks/urban.parquet"); n = len(g); l = pd.read_parquet(f"{S}/act_lidar/crown_species/labels.parquet", columns=["layer", "tree_id", "origin"])
    g["origin"] = l[l.layer == 2020].set_index("tree_id").origin.reindex(g.tree_id).values; W = 90; land = gpd.read_file(OPEN)[["geometry"]]
    g["one"] = g.match == "one to one"; g["c"] = [f"{int(x // W)}_{int(y // W)}" for x, y in zip(g.x, g.y)]; k = g.groupby("c").agg(n=("one", "size"), one=("one", "mean"), sub=("suburb", "first"), m2=("area_gov", "sum"))
    q = k[(k.n >= 10) & (k.m2 <= W * W / 4)].copy(); b = np.array([[int(v) * W for v in c.split("_")] for c in q.index]); q["x"], q["y"] = b[:, 0], b[:, 1]
    inside = gpd.sjoin(gpd.GeoDataFrame(q[["n"]], geometry=[shapely.box(x, y, x + W, y + W) for x, y in b], crs=7855), land, predicate="within").index; q = q[q.index.isin(inside)]
    q["d"] = (q.one - g.one.mean()).abs(); q = q.sort_values(["d", "n"], ascending=[True, False]); print(q.head(6)); r = q.iloc[RANK or 1]; bb = (r.x, r.y, r.x + W, r.y + W)
    fig = plt.figure(figsize=(10.5, 5.2)); gs = fig.add_gridspec(2, 2, width_ratios=[1, 0.92], height_ratios=[1, 1.25], wspace=0.06, hspace=0.5); a = fig.add_subplot(gs[:, 0])
    a.imshow(I.act_window("2020-04", *bb, 0.1), extent=(bb[0], bb[2], bb[1], bb[3]))
    M = pyogrio.read_dataframe("/g/data/xe2/John/Data/ACTtrees/ACTGOV_Mature_Trees_2020_sppID.gpkg", bbox=bb); O = pyogrio.read_dataframe(GPKG, layer="crowns_2020", bbox=bb, where="height_m > 8")
    for d, c, lw in ((M, "#ffd400", 2.6), (O, "white", 1.4)):
        for p in shapely.get_parts(d.geometry.values):
            a.plot(*p.exterior.xy, color=c, lw=lw)
    a.set_xlim(bb[0], bb[2]); a.set_ylim(bb[1], bb[3]); a.set_xticks([]); a.set_yticks([]); a.set_title(f"Mature trees in {r['sub']}, April 2020", loc="left", fontsize=12, color=INK); a.set_anchor("NW")
    a.plot([bb[2] - 25, bb[2] - 5], [bb[1] + 4] * 2, color="white", lw=4, solid_capstyle="butt"); a.text(bb[2] - 15, bb[1] + 5.5, "20 m", color="white", ha="center", va="bottom", fontsize=11, fontweight="bold")
    a.legend([Line2D([], [], color="#ffd400", lw=3), Line2D([], [], color="#bbbbbb", lw=2)], ["ACT Government crown", "our crown (white)"], loc="upper left", bbox_to_anchor=(-0.03, -0.01), ncol=2, fontsize=10, handlelength=1.2, columnspacing=1, handletextpad=.5)
    b = fig.add_subplot(gs[0, 1]); v = g.match.value_counts() / n * 100; R = [("one of ours, similar outline", v["one to one"]), ("two or more of ours", v["two or more of our trees"]), ("one of ours, different outline", v["one of our trees, different outline"]), ("part of ours, or none", v.get("part of our trees", 0) + v.get("none", 0))]
    for i, (l, p) in enumerate(R):
        b.barh(-i, p, .66, color=GREEN if i == 0 else GREY); b.text(p + 1.5 if i else 1.5, -i, f"{p:.0f} %  {l}", va="center", fontsize=10.5, color=INK if i else "white")
    b.set_yticks([]); b.set_xlim(0, 100); b.set_xticks([]); b.spines["bottom"].set_visible(False); b.set_title(f"What the {n:,} mature crowns match", loc="left", fontsize=12, color=INK, x=-0.01)
    c = fig.add_subplot(gs[1, 1]); s = g[g.fate == "standing"]; bins = np.arange(-3, 4.01, .25); m = (bins[:-1] >= -1) & (bins[1:] <= 1); h = np.histogram(s.dtop, bins)[0] / n * 100
    c.bar(bins[:-1], h, .25, align="edge", color=[GREY if k else GREEN if x >= 1 else GONE for x, k in zip(bins[:-1], m)], edgecolor="white", lw=.6); med = s.dtop.median(); c.axvline(med, color=INK, lw=1.2, ls=(0, (3, 2))); c.text(med + .1, h.max() * 1.1, f"median +{med:.1f} m", fontsize=10.5, color=INK, va="center")
    c.set_ylim(0, h.max() * 1.18); c.set_yticks([]); c.spines["left"].set_visible(False); c.set_xticks(range(-3, 5), [f"{x:+d}" if x else "0" for x in range(-3, 5)]); c.set_xlabel("Change in height of the standing trees, 2020 to 2025 (m)")
    gone = (g.fate == "gone").mean() * 100; o = g.groupby("origin").fate.apply(lambda v: (v == "gone").mean() * 100); print(o)
    c.set_title(f"By 2025, {gone:.1f} % of them were gone:\n{o.exotic:.1f} % of the exotic and {o.native:.1f} % of the native trees", loc="left", fontsize=12, color=INK, x=-0.01)
    c.text(3.9, h.max() * .62, "Grey: under 1 m,\ntoo small to trust\nfor a single tree", fontsize=10, color=TXT2, ha="right", va="center"); save(fig, "mature"); print("gone", int((g.fate == "gone").sum()), gone, "grew over 1 m %.3f, lost over 1 m %.3f" % ((s.dtop > 1).mean(), (s.dtop < -1).mean()))


def label_place():
    """The place of labels(). Needs about 2 GB, so it runs in a job (compute nodes can't fetch the photos). Of the squares with at least
    3 crowns gone, 3 new and 40 crowns labelled, all of 20 m2 or more, where native and exotic are both a third or more: the one with the most gone and new."""
    W, land = 120, gpd.read_file(OPEN)[["geometry"]]; n = {}
    for l, w in (("removed_2020_2025", ""), ("new_2020_2025", ""), ("crowns_2025", "")):
        d = pyogrio.read_dataframe(GPKG, layer=l, columns=["origin", "suburb"], where="area_m2 >= 20"); c = d.geometry.centroid; p = gpd.GeoDataFrame(d[["origin", "suburb"]], geometry=c, crs=7855); p["c"] = [f"{int(x // W)}_{int(y // W)}" for x, y in zip(c.x, c.y)]
        if l == "crowns_2025":
            n["native"], n["exotic"], n["all"] = [p[m].groupby("c").size() for m in (p.origin == "native", p.origin == "exotic", p.origin != "x")]; sub = p.groupby("c").suburb.first()
        else:
            p = gpd.sjoin(p, land, predicate="within"); n[l[:3]] = p[~p.index.duplicated()].groupby("c").size()
    t = pd.DataFrame(n).fillna(0).astype(int); t = t[(t.rem >= 3) & (t.new >= 3) & (t.native + t.exotic >= 40) & (np.minimum(t.native, t.exotic) / (t.native + t.exotic) >= 1 / 3)]; t["k"] = t[["rem", "new"]].min(axis=1); t["s"] = t.rem + t.new
    t = t.sort_values(["k", "s"], ascending=False).join(sub); print(t.head(8)); return t.suburb.iloc[RANK], t.index[RANK]


def labels():
    """One 120 m square on public open space with crowns gone and new, and the 2025 crowns as native or exotic. Place from label_place()."""
    W, (sub, k) = 120, ("Flynn", "5713_50844"); x, y = [int(v) * W for v in k.split("_")]; b = (x, y, x + W, y + W)
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.9), gridspec_kw=dict(wspace=.03)); P = lambda l, w="1=1": pyogrio.read_dataframe(GPKG, layer=l, bbox=b, where=w); a5 = P("crowns_2025", "area_m2 >= 20")
    sets = ((0, "2020-04", "April 2020", ((P("crowns_2020", "status='matched'"), "white", .8), (P("removed_2020_2025"), PH_GONE, 2.2))), (1, "2025-03", "March 2025", ((P("crowns_2025", "status='matched'"), "white", .8), (P("new_2020_2025"), PH_NEW, 2.2))),
            (2, "2025-03", "Native or exotic, 2025", tuple((a5[a5.origin == o], c, 1.6) for o, c in (("unclear", "#d0d0d0"), ("native", "#7CFC3A"), ("exotic", "#ff4fd8")))))
    for i, cap, ttl, layers in sets:
        a = ax[i]; a.imshow(I.act_window(cap, *b, .1), extent=(b[0], b[2], b[1], b[3]))
        for d, c, lw in layers:
            for g in shapely.get_parts(d.geometry.values): a.plot(*g.exterior.xy, color=c, lw=lw)
        a.set_xlim(b[0], b[2]); a.set_ylim(b[1], b[3]); a.set_xticks([]); a.set_yticks([]); a.set_title(ttl if i else f"{sub}, {ttl}", loc="left", fontsize=12, color=INK)
        for s in a.spines.values(): s.set_visible(False)
    ax[1].plot([b[2] - 36, b[2] - 6], [b[3] - 14] * 2, color="white", lw=4, solid_capstyle="butt"); ax[1].text(b[2] - 21, b[3] - 12.5, "30 m", color="white", ha="center", va="bottom", fontsize=11, fontweight="bold")
    H = [Line2D([], [], color=c, lw=3) for c in ("#bbbbbb", PH_GONE, PH_NEW, "#5fce22", "#ff4fd8")]; fig.legend(H, ["in both surveys, or origin unclear", "gone by 2025", "new in 2025", "native", "exotic"], loc="upper center", bbox_to_anchor=(.5, .13), ncol=5, fontsize=11, handlelength=1.2, columnspacing=1.4); save(fig, "labels")


def origin():
    """Share of exotic crowns per suburb in 2025 (crowns of 20 m2 or more with a clear label, by crown area), and how often the label from the images is right."""
    d = pyogrio.read_dataframe(GPKG, layer="crowns_2025", columns=["suburb", "origin", "area_m2"], where="area_m2 >= 20 AND origin IN ('native', 'exotic')", read_geometry=False)
    d["ex"] = d.area_m2 * (d.origin == "exotic"); s = d.groupby("suburb").agg(a=("area_m2", "sum"), e=("ex", "sum"), n=("ex", "size")); s["p"] = s.e / s.a * 100; print(s.sort_values("p").iloc[[0, 1, 2, 3, -4, -3, -2, -1]]); print("all suburbs: exotic share of canopy %.3f, of crowns %.3f" % (d.ex.sum() / d.area_m2.sum(), (d.origin == "exotic").mean()))
    g = gpd.read_file(f"{S}/act_lidar/act_divisions.gpkg").to_crs(7855); g["k"] = g.DIVISION_NAME.str.upper(); s["k"] = s.index.str.upper(); g = g.merge(s, on="k", how="left"); print("suburbs without a value", g.p.isna().sum())
    fig, (m, a) = plt.subplots(1, 2, figsize=(10.5, 5.2), gridspec_kw=dict(width_ratios=[.72, 1], wspace=.06)); cm = LinearSegmentedColormap.from_list("e", ["#eeeafc", "#a593ee", VIOLET, "#2c1a7a"]); hi = np.ceil(g.p.max() / 10) * 10
    g.plot(column="p", ax=m, cmap=cm, vmin=0, vmax=hi, edgecolor="white", lw=.4); m.set_axis_off(); m.set_anchor("NW"); m.text(-.02, 1.0, "Exotic share of the tree canopy, 2025", transform=m.transAxes, fontsize=12, color=INK, va="bottom")
    x = m.inset_axes([-.02, .04, .06, .36]); cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=plt.Normalize(0, hi), cmap=cm), cax=x); tk = np.arange(0, hi + 1, 20); cb.set_ticks(tk); cb.set_ticklabels([f"{int(v)} %" for v in tk]); cb.outline.set_visible(False); x.tick_params(length=0)
    R = list(pd.read_csv(f"{S}/act_lidar/crown_species/check/bars.csv").itertuples(index=False)); y = 0; a.set_title("Native or exotic from the images: how often right", loc="left", fontsize=12, color=INK)
    for h, l, p, lo, hi_ in R:
        if isinstance(h, str) and h:
            y -= .35; a.text(0, y + .05, h, fontsize=10.5, color=TXT2, va="center"); y -= .75
        a.barh(y, p, .66, color=GREEN); a.text(1.5, y, f"{p:.0f} %  {l}", va="center", fontsize=10.5, color="white"); y -= .85
        if np.isfinite(lo): a.plot([lo, hi_], [y + .85] * 2, color=INK, lw=1.4)
    a.set_xlim(0, 100); a.set_ylim(y + .3, .1); a.set_xticks([]); a.set_yticks([]); a.spines["bottom"].set_visible(False); a.spines["left"].set_visible(False); save(fig, "origin")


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
