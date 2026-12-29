"""Figures of the doc written for the ACT Government (canopy cover and tree crowns, 2020 and 2025).

  cover      canopy cover of the 121 suburbs in 2020 and 2025 with one cell size in both years, and the change per suburb (1 m cells)
  crowns     tree crowns of both surveys on ACTmapi photos, at two places on public open space
  districts  what changed canopy cover per district (crowns gone, new, wider crowns), and growth of the matched trees next to building roofs
  cellsize   one 60 m square of the 2025 lidar gridded at 1 m and at 0.5 m
  tree       one tree at both cell sizes
  mature     the ACT Government's mature trees of 2020 matched with ours, and those trees in 2025
  origin     exotic share of the canopy per suburb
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
ONLY = "#2f8fff"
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
    """What changed the canopy cover of each district's suburbs (crown_checks.py budget), and how much the trees of both surveys grew, next to building roofs."""
    B = pd.read_csv(f"{S}/act_lidar/crown_checks/budget.csv").fillna({"kind": ""}); t = pd.read_csv(f"{S}/act_tree_crowns_share/suburb_canopy_cover_2020_2025.csv"); B["district"] = B.suburb.str.upper().map(dict(zip(t.suburb.str.upper(), t.district))); assert B.district.notna().all()
    p = B.pivot_table(index="district", columns=["what", "kind"], values="cells", aggfunc="sum", fill_value=0); a0 = p[("area", "")]; f = lambda w, k: 100 * p[(w, k)] / a0; d = pd.DataFrame(dict(gone=-f("lost", "crowns gone"), new=f("gained", "new crowns"), wide=f("gained", "crowns in both surveys") - f("lost", "crowns in both surveys"), net=f("canopy2025", "") - f("canopy2020", ""), area=a0))
    d["rest"] = d.net - d.gone - d.new - d.wide; con = sqlite3.connect(f"file:{GPKG}?mode=ro", uri=True); h = pd.read_sql("SELECT district, height_change_m h FROM crowns_2020 WHERE status = 'matched'", con); d["growth"] = h.groupby("district").h.median(); print("median, mean growth of all matched trees", h.h.median(), h.h.mean(), len(h))
    r = pd.read_csv(f"{S}/act_lidar/crown_checks/roofs_all.csv"); d = d.sort_values("area"); print(d.round(2).to_string()); y = np.arange(len(d)) + 1.3
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 5.6), sharey=True, gridspec_kw=dict(width_ratios=[1.7, 1], wspace=0.06)); a.axvline(0, color="#bbbbbb", lw=1)
    for sgn in (-1, 1):
        left = np.zeros(len(d))
        for k, c in (("gone", GONE), ("wide", GREEN), ("new", NEW), ("rest", GREY)):
            v = np.where(np.sign(d[k]) == sgn, d[k], 0); a.barh(y, v, .68, left=left, color=c, edgecolor="white", lw=.5); left += v
    a.plot(d.net, y, "o", ms=8, color=INK, mec="white", mew=1.2, zorder=4); hi = (d[["wide", "new", "rest"]].clip(lower=0).sum(axis=1)).values
    for k, (n, u) in enumerate(zip(d.net, hi)): a.text(max(u, 0) + .15, y[k], f"{n:+.1f} %", va="center", fontsize=9.5, color=INK)
    a.text(.15, 0, "+0 %", va="center", fontsize=9.5, color=INK)
    a.set_yticks([0, *y], ["Building roofs", *d.index]); a.set_xticks([]); a.tick_params(axis="y", length=0, labelcolor=INK); a.set_xlim(-2.6 if d.gone.min() > -2.5 else d.gone.min() * 1.06, hi.max() * 1.2)
    a.set_title("Change in canopy cover", loc="left", fontsize=11.5, color=INK, x=-.0); b.set_title("Change in height (median)", loc="left", fontsize=11.5, color=INK)
    b.barh(y, d.growth, .68, color=GREEN); b.barh(0, r.d.median(), .68, color="#555555"); b.set_xlim(0, 2.1); b.set_xticks([]); b.tick_params(axis="y", length=0); b.axvline(0, color="#bbbbbb", lw=1)
    for k, v in enumerate(d.growth): b.text(v + .03, y[k], f"{v:.1f} m", va="center", fontsize=9.5, color=INK)
    b.text(.04, 0, f"{r.d.median():.2f} m ({len(r):,} roofs)", va="center", fontsize=9.5, color=INK); a.set_ylim(-.6, y[-1] + .6)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (GONE, GREEN, NEW, GREY)] + [Line2D([], [], marker="o", ls="", color=INK, ms=7)], ["crowns gone", "wider crowns of standing trees", "new crowns", "small or unclear crowns", "sum"], loc="upper center", bbox_to_anchor=(.5, .1), ncol=5, fontsize=10, handlelength=1, handletextpad=.5, columnspacing=1.4)
    for q in (a, b):
        for v in q.spines.values(): v.set_visible(False)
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
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.9), gridspec_kw=dict(wspace=0.05)); ax[0].imshow(I.act_window("2025-03", x, y, x + W, y + W, .075)); ax[0].set_title(f"Example tree in {sub}", loc="left", fontsize=12, color=INK); fig.canvas.draw(); fig.text(ax[0].get_position().x0, ax[0].get_position().y0 - .03, "Example canopy height model at different resolutions", fontsize=11, color=TXT2, va="top")
    for a, r, l, c, v in ((ax[1], 1, "1 m cells", GREEN, a1), (ax[2], .5, "0.5 m cells", VIOLET, a05)):
        a.imshow(grid(x, y, r), cmap=ListedColormap(["#efefef", c]), interpolation="nearest", vmin=0, vmax=1, extent=(0, W, 0, W)); a.set_title(f"{l}: {v:.0f} m² of canopy", loc="left", fontsize=12, color=INK)
        a.set_xticks(np.arange(0, W + .1, r), minor=True); a.set_yticks(np.arange(0, W + .1, r), minor=True); a.grid(which="minor", color="white", lw=.5 if r == 1 else .25); a.tick_params(which="both", length=0)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
        for q in a.spines.values(): q.set_visible(False)
    save(fig, "tree")


def mature():
    """The ACT Government's mature trees of 2020 matched one to one with ours in the 121 suburbs (crown_match.py), and those trees in 2025
    (crown_checks.py fate). LIM = size limit that gives as many of our trees as theirs. Example, picked with crown_checks.py overlap: of the 90 m squares on public open space with 8 or more mature crowns covering at most a third of it, the ones with a tree
    only in ours, one or more drawn differently and four or more in both; sorted by trees only in ours and by how close the
    share of same trees is to all suburbs. The fourth of the list is drawn, where the trees stand apart on grass."""
    C = f"{S}/act_lidar/crown_checks"; g = pd.read_parquet(f"{C}/urban.parquet"); o = pd.read_parquet(f"{C}/ours_overlap.parquet"); xy = pd.read_parquet(f"{S}/act_lidar/crown_species/crowns.parquet", columns=["layer", "tree_id", "x", "y"]); xy = xy[xy.layer == 2020].drop_duplicates("tree_id").set_index("tree_id"); o["x"], o["y"] = xy.x.reindex(o.tree_id).values, xy.y.reindex(o.tree_id).values; del xy
    l = pd.read_parquet(f"{S}/act_lidar/crown_species/labels.parquet", columns=["layer", "tree_id", "origin"]); n = len(g); g["origin"] = l[l.layer == 2020].set_index("tree_id").origin.reindex(g.tree_id).values; del l
    W = 90; land = gpd.read_file(OPEN)[["geometry"]]; key = lambda d: [f"{int(x // W)}_{int(y // W)}" for x, y in zip(d.x, d.y)]; g["c"], o["c"] = key(g), key(o.fillna({"x": 0, "y": 0}))
    q = g.groupby("c").agg(n=("both", "size"), same=("both", lambda v: (v == "same tree").sum()), diff=("both", lambda v: (v == "drawn differently").sum()), m2=("area_gov", "sum"), sub=("suburb", "first")).join(o[o.both == "only in one"].groupby("c").size().rename("ours")).fillna({"ours": 0})
    q = q[(q.n >= 8) & (q.m2 <= W * W / 3) & (q.ours >= 1) & (q["diff"] >= 1) & (q.same >= 4)].copy(); b = np.array([[int(v) * W for v in c.split("_")] for c in q.index]); q["x"], q["y"] = b[:, 0], b[:, 1]
    q = q[q.index.isin(gpd.sjoin(gpd.GeoDataFrame(q[["n"]], geometry=[shapely.box(x + 5, y + 5, x + W - 5, y + W - 5) for x, y in b], crs=7855), land, predicate="within").index)]; q["d"] = (q.same / q.n - (g.both == "same tree").mean()).abs(); q = q.sort_values(["ours", "d"], ascending=[False, True]); print(len(q), "places"); print(q.head(12).to_string()); r = q.iloc[RANK or 3]; bb = (r.x, r.y, r.x + W, r.y + W)
    fig = plt.figure(figsize=(10.5, 5.4)); gs = fig.add_gridspec(2, 2, width_ratios=[1, 0.92], height_ratios=[1.3, 1], wspace=0.16, hspace=0.62); a = fig.add_subplot(gs[:, 0]); a.imshow(I.act_window("2020-04", *bb, 0.1), extent=(bb[0], bb[2], bb[1], bb[3]))
    M = pyogrio.read_dataframe("/g/data/xe2/John/Data/ACTtrees/ACTGOV_Mature_Trees_2020_sppID.gpkg", bbox=bb); O = pyogrio.read_dataframe(GPKG, layer="crowns_2020", bbox=bb, where="height_m > 8"); LIM = 76; u = pd.read_parquet(f"{C}/match_ours.parquet", columns=["tree_id", "crownID"], filters=[("tree_id", "in", O.tree_id.tolist())]).set_index("tree_id").crownID.reindex(O.tree_id).notna().values; big = O.area_m2.values >= LIM
    for d, c, lw in ((O[u & ~big], "white", 1.1), (M, "#ffd400", 2.6), (O[u & big], "white", 2), (O[~u & big], ONLY, 2.6)):
        for p in shapely.get_parts(d.geometry.values): a.plot(*p.exterior.xy, color=c, lw=lw)
    a.set_xlim(bb[0], bb[2]); a.set_ylim(bb[1], bb[3]); a.set_xticks([]); a.set_yticks([]); a.set_title(f"Example location in {r['sub']}, April 2020", loc="left", fontsize=12, color=INK); a.set_anchor("NW"); [v.set_visible(False) for v in a.spines.values()]
    a.plot([bb[0] + 4, bb[0] + 24], [bb[3] - 4] * 2, color="white", lw=4, solid_capstyle="butt"); a.text(bb[0] + 14, bb[3] - 5.5, "20 m", color="white", ha="center", va="top", fontsize=11, fontweight="bold")
    a.legend([Line2D([], [], color=c, lw=t) for c, t in (("#ffd400", 3), ("#bbbbbb", 3), (ONLY, 3), ("#bbbbbb", 1.2))], ["ACT Government", "ours (white)", "only in ours", f"ours, under {LIM} m²"], loc="upper left", bbox_to_anchor=(-0.03, -0.01), ncol=2, fontsize=10, handlelength=1.2, columnspacing=1, handletextpad=.5)
    b = fig.add_subplot(gs[0, 1]); b.set_title("Mature trees of 2020 in the 121 suburbs", loc="left", fontsize=12, color=INK, x=-0.01); t = pd.read_csv(f"{C}/match_counts.csv").set_index("limit"); f = pd.read_parquet(f"{C}/match_theirs.parquet", columns=["tree_id"]).tree_id.notna().sum(); assert len(g) == t.both[LIM] + t.only_theirs[LIM]
    for y, both, ours, lab in ((0, f, 0, "All our trees"), (-1.6, t.both[LIM], t.only_ours[LIM], f"Ours of {LIM} m² or more: as many trees as theirs"), (-3.2, t.both[100], t.only_ours[100], "Ours of 100 m² or more: their size limit")):
        x = 0; b.text(0, y + .42, lab, fontsize=10.5, color=INK, va="bottom")
        for v, c1 in ((n - both, "#c98f00"), (both, GREEN), (ours, ONLY)):
            b.barh(y, v, .72, left=x, color=c1, edgecolor="white", lw=.8)
            if v > 30000: b.text(x + v / 2, y, f"{v:,}" + (f" ({100 * v / n:.0f} % of theirs)" if c1 == GREEN else ""), ha="center", va="center", fontsize=9.4 if v > 60000 else 8.2, color="white")
            elif v: b.text(x + v + 3000 if c1 == ONLY else -3000, y, f"{v:,}", ha="left" if c1 == ONLY else "right", va="center", fontsize=9.4, color=INK)
            x += v
    b.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#c98f00", GREEN, ONLY)], ["only in theirs", "in both", "only in ours"], loc="upper left", bbox_to_anchor=(-.03, .05), ncol=3, fontsize=9.8, handlelength=1, handletextpad=.5, columnspacing=1.4)
    b.set_xlim(0, n * 1.17); b.set_ylim(-3.7, 1.0); b.set_xticks([]); b.set_yticks([]); [v.set_visible(False) for v in b.spines.values()]
    c = fig.add_subplot(gs[1, 1]); s = g[g.fate == "standing"]; bins = np.arange(-3, 4.01, .25); m = (bins[:-1] >= -1) & (bins[1:] <= 1); h = np.histogram(s.dtop, bins)[0] / n * 100
    c.bar(bins[:-1], h, .25, align="edge", color=[GREY if k else GREEN if x >= 1 else GONE for x, k in zip(bins[:-1], m)], edgecolor="white", lw=.6); med = s.dtop.median(); c.axvline(med, color=INK, lw=1.2, ls=(0, (3, 2))); c.text(med + .1, h.max() * 1.1, f"median +{med:.1f} m", fontsize=10.5, color=INK, va="center")
    c.set_ylim(0, h.max() * 1.18); c.set_yticks([]); c.spines["left"].set_visible(False); c.set_xticks(range(-3, 5), [f"{x:+d}" if x else "0" for x in range(-3, 5)]); c.set_xlabel("Change in height of the standing trees (m)")
    gone = (g.fate == "gone").mean() * 100; oo = g.groupby("origin").fate.apply(lambda v: (v == "gone").mean() * 100); c.set_title(f"By 2025, {gone:.1f} % of theirs were gone:\n{oo.exotic:.1f} % of the exotic and {oo.native:.1f} % of the native trees", loc="left", fontsize=12, color=INK, x=-0.01)
    c.text(3.9, h.max() * .62, "Grey: under 1 m,\ntoo small to trust\nfor a single tree", fontsize=10, color=TXT2, ha="right", va="center"); save(fig, "mature")


def origin():
    """Share of exotic crowns per suburb in 2025 (crowns of 20 m2 or more with a clear label, by crown area)."""
    d = pyogrio.read_dataframe(GPKG, layer="crowns_2025", columns=["suburb", "origin", "area_m2"], where="area_m2 >= 20 AND origin IN ('native', 'exotic')", read_geometry=False)
    d["ex"] = d.area_m2 * (d.origin == "exotic"); s = d.groupby("suburb").agg(a=("area_m2", "sum"), e=("ex", "sum"), n=("ex", "size")); s["p"] = s.e / s.a * 100; print(s.sort_values("p").iloc[[0, 1, 2, 3, -4, -3, -2, -1]]); print("all suburbs: exotic share of canopy %.3f, of crowns %.3f" % (d.ex.sum() / d.area_m2.sum(), (d.origin == "exotic").mean()))
    g = gpd.read_file(f"{S}/act_lidar/act_divisions.gpkg").to_crs(7855); g["k"] = g.DIVISION_NAME.str.upper(); s["k"] = s.index.str.upper(); g = g.merge(s, on="k", how="left"); print("suburbs without a value", g.p.isna().sum())
    fig, (m, a) = plt.subplots(1, 2, figsize=(10.5, 5.2), gridspec_kw=dict(width_ratios=[.72, 1], wspace=.12)); cm = LinearSegmentedColormap.from_list("e", ["#eeeafc", "#a593ee", VIOLET, "#2c1a7a"]); hi = np.ceil(g.p.max() / 10) * 10
    g.plot(column="p", ax=m, cmap=cm, vmin=0, vmax=hi, edgecolor="white", lw=.4); m.set_axis_off(); m.set_anchor("NW"); m.text(-.1, 1.02, "Exotic share of the tree canopy, 2025", transform=m.transAxes, fontsize=12, color=INK, va="bottom")
    x = m.inset_axes([-.1, .04, .05, .36]); cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=plt.Normalize(0, hi), cmap=cm), cax=x); tk = np.arange(0, hi + 1, 20); cb.set_ticks(tk); cb.set_ticklabels([f"{int(v)} %" for v in tk]); cb.outline.set_visible(False); x.tick_params(length=0)
    t = pd.read_csv(f"{S}/act_tree_crowns_share/suburb_canopy_cover_2020_2025.csv"); d["district"] = d.suburb.str.upper().map(dict(zip(t.suburb.str.upper(), t.district))); q = d.groupby("district").agg(a=("area_m2", "sum"), e=("ex", "sum")); q = (q.e / q.a * 100).sort_values(); y = np.arange(len(q)); print(q.round(1).to_dict())
    a.barh(y, q, .7, color=[cm(v / hi) for v in q]); a.set_title("By district", loc="left", fontsize=12, color=INK); a.set_yticks(y, q.index); a.tick_params(axis="y", length=0, labelcolor=INK); a.set_xticks([]); a.set_xlim(0, q.max() * 1.15); [v.set_visible(False) for v in a.spines.values()]
    for k, v in enumerate(q): a.text(v + .6, k, f"{v:.0f} %", va="center", fontsize=10, color=INK)
    save(fig, "origin")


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
