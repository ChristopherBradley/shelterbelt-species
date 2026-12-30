"""Figures of the email to the ACT Government (28 Dec 2026). The other figures of the email and of the doc are in actgov_doc_figures.py.

  fate      mature trees at two places on four dates: trees that were removed (Flynn), and trees that died and still stand (Fyshwick)
  native    one place in autumn where the leaf colour separates native and exotic trees (Harrison), and how often the label is right
  gainloss  what changed the canopy cover of the 121 suburbs from 2020 to 2025, and how often gone and new crowns are right on photos

fate: only trees of ACTGOV_Mature_Trees_2020 with their best matching crown of ours (crown_checks.py urban.parquet). Removed = canopy of 2 m or more on
25 % or less of the ACT Government's outline in the 2025 lidar. Died = confirmed deaths of the tree-mortality project that match a mature tree, dated from
the photos. Flynn: the square of the old version of this figure (most crowns gone and new on public open space). Fyshwick: of the places outside pine
plantations with the most mature trees that died after 2020 and still stand, the one where all of them are in full view.
native: the 80 m squares with the most register-named autumn trees and eucalypts together were looked at by eye; the frame leaves out one oak on the left
that has the label native.
Usage: python actgov_email_figures.py OUTDIR fate|native|gainloss
"""
import os, sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyogrio
import shapely
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
import actgov_doc_figures as A
from actgov_doc_figures import GPKG, GREEN, GREY, GONE, NEW, INK, TXT2, PH_GONE, PH_NEW, S, I, config

for k in ("2021_04_urban_100mm", "2021_02_full_75mm", "2022_12_urban_75mm", "2023_05_urban_75mm"):
    config.ACT_FULL[k] = (k, "img")
MATURE = "/g/data/xe2/John/Data/ACTtrees/ACTGOV_Mature_Trees_2020_sppID.gpkg"; YEL, DEAD, OURS = "#ffd400", "#ff4fd8", "#3fe05a"
CASE = [pe.Stroke(linewidth=4.4, foreground="#111111"), pe.Normal()]      # dark edge of the ACT Government's crowns
HALO = [pe.withStroke(linewidth=3, foreground="#222222")]


def draw(a, geoms, c, lw, **k):
    for g in shapely.get_parts(np.asarray(geoms)): a.plot(*g.exterior.xy, color=c, lw=lw, **k)


def frame(a, b, title=None):
    a.set_xlim(b[0], b[2]); a.set_ylim(b[1], b[3]); a.set_xticks([]); a.set_yticks([])
    if title: a.set_title(title, loc="left", fontsize=11, color=INK, pad=4)
    for s in a.spines.values(): s.set_visible(False)


def bar(a, b, m):
    x = b[2] - m - .04 * (b[2] - b[0]); y = b[1] + .05 * (b[3] - b[1]); a.plot([x, x + m], [y] * 2, color="white", lw=3.5, solid_capstyle="butt", zorder=5, path_effects=[pe.Stroke(linewidth=5.5, foreground="#222222"), pe.Normal()]); a.text(x + m / 2, y + .025 * (b[3] - b[1]), f"{m} m", color="white", ha="center", va="bottom", fontsize=10, fontweight="bold", zorder=6, path_effects=HALO)


def fate():
    u = pd.read_parquet(f"{S}/act_lidar/crown_checks/urban.parquet"); dead = pd.read_csv(f"{S}/tree_mortality/dead_trees_act_monaro.csv", low_memory=False, usecols=["region", "class", "x", "y", "first_dead", "last_dead"]); dead = dead[(dead.region == "act") & (dead["class"] == "confirmed")]
    P = (("Flynn", (685613, 6101300, 685703, 6101390), "removed between April and December 2021", (("2020-04", "April 2020"), ("2021_02_full_75mm", "February 2021"), ("2021-12", "December 2021"), ("2025-03", "March 2025")), 20),
         ("Fyshwick", (696459, 6090151, 696515, 6090207), "died by November 2024 and were still standing in 2025", (("2020-04", "April 2020"), ("2021-12", "December 2021"), ("2024-11", "November 2024"), ("2025-03", "March 2025")), 20))
    fig, ax = plt.subplots(2, 4, figsize=(10.5, 6.1), gridspec_kw=dict(wspace=.03, hspace=.27))
    for i, (sub, b, what, caps, m) in enumerate(P):
        g = u[u.x.between(b[0] - 12, b[2] + 12) & u.y.between(b[1] - 12, b[3] + 12)].copy(); M = pyogrio.read_dataframe(MATURE, bbox=b, columns=["crownID"]).drop_duplicates("crownID").set_index("crownID").geometry; O = pyogrio.read_dataframe(GPKG, layer="crowns_2020", bbox=b).set_index("tree_id").geometry
        g = g[g.crownID.isin(M.index) & g.tree_id.isin(O.index)]; q = dead[dead.x.between(b[0], b[2]) & dead.y.between(b[1], b[3])]
        g = g[g.x.between(b[0], b[2]) & g.y.between(b[1] - 3, b[3] - 4)] if i else g; g = g[(g.fate != "gone") | (g.x.between(b[0], b[2]) & g.y.between(b[1], b[3]))].copy(); g["died"] = [bool((np.hypot(q.x - x, q.y - y) < 5).any()) for x, y in zip(g.x, g.y)] if i else False; g["col"] = np.select([g.fate == "gone", g.died], [PH_GONE, DEAD], OURS); print(sub, g.fate.value_counts().to_dict(), "died", int(g.died.sum()), "matches", g.match.value_counts().to_dict())
        for j, (cap, t) in enumerate(caps):
            a = ax[i, j]; a.imshow(I.act_window(cap, *b, (b[2] - b[0]) / 760), extent=(b[0], b[2], b[1], b[3]))
            for c in (OURS, PH_GONE, DEAD): draw(a, O.reindex(g[g.col == c].tree_id).values, c, 1.8 if c == OURS else 2.2)
            if j == 0: draw(a, M.reindex(g.crownID).values, YEL, 2.4, path_effects=CASE)
            frame(a, b, t)
        bar(ax[i, 3], b, m); n = int((g.fate == "gone").sum()) if i == 0 else int(g.died.sum()); p = ax[i, 0].get_position()
        fig.text(p.x0, p.y1 + .042, f"Example location in {sub}", fontsize=13, color=INK, va="bottom"); fig.text(p.x0 + .262, p.y1 + .043, f"{n} mature trees {what}", fontsize=11, color=TXT2, va="bottom")
    fig.legend([Line2D([], [], color=YEL, lw=2.4, path_effects=CASE)] + [Line2D([], [], color=c, lw=3) for c in (OURS, PH_GONE, DEAD)], ["ACT Government mature tree", "our crown, standing", "our crown, removed", "our crown, died and still standing"], loc="upper center", bbox_to_anchor=(.51, .105), ncol=4, fontsize=9.4, handlelength=1, columnspacing=1, handletextpad=.5)
    A.save(fig, "fate")


def native():
    b = (696330, 6102400, 696410, 6102480); fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.75), gridspec_kw=dict(wspace=.05, width_ratios=[1, 1, .95])); d = pyogrio.read_dataframe(GPKG, layer="crowns_2020", bbox=b, where="area_m2 >= 20"); im = I.act_window("2020-04", *b, .1)
    print(d.origin.value_counts().to_dict(), d.register_name.value_counts().to_dict())
    for a, t in zip(ax, ("Example location in Harrison", "Native or exotic label")):
        a.imshow(im, extent=(b[0], b[2], b[1], b[3])); frame(a, b, t)
    for o, c in (("unclear", "#d0d0d0"), ("native", "#7CFC3A"), ("exotic", "#ff4fd8")): draw(ax[1], d[d.origin == o].geometry.values, c, 1.8)
    bar(ax[0], b, 20); ax[0].text(0, -.035, "April 2020", transform=ax[0].transAxes, fontsize=10.5, color=TXT2, va="top"); ax[1].legend([Line2D([], [], color=c, lw=3) for c in ("#5fce22", "#ff4fd8", "#bbbbbb")], ["native", "exotic", "unclear"], loc="upper left", bbox_to_anchor=(-.03, -.01), ncol=3, fontsize=10.5, handlelength=1.2, columnspacing=1.3, handletextpad=.5)
    a = ax[2]; R = pd.read_csv(f"{S}/act_lidar/crown_species/check/bars_shared.csv"); y = 0; fig.canvas.draw(); q, p = ax[1].get_position(), a.get_position(); a.set_position([p.x0 + .02, q.y0, p.width - .02, q.height])
    a.set_title(f"{int(R.iloc[0, 1:].sum())} random crowns judged on photos", loc="left", fontsize=11, color=INK, pad=4)
    for r in R.itertuples():
        n = r.right + r.label_unclear + r.wrong; x = 0; a.text(0, y + .36, f"{r.label} ({n})", fontsize=10, color=INK, va="bottom")
        for v, c in ((r.right, GREEN), (r.label_unclear, "#c9c9c9"), (r.wrong, "#555555")): a.barh(y, 100 * v / n, .6, left=x, color=c, edgecolor="white", lw=.8); x += 100 * v / n
        a.text(2, y, f"{100 * r.right / n:.0f} % right", va="center", fontsize=10.5, color="white"); y -= 1.22
    a.set_xlim(0, 100); a.set_ylim(y + .75, .85); a.set_xticks([]); a.set_yticks([]); [v.set_visible(False) for v in a.spines.values()]
    a.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (GREEN, "#c9c9c9", "#555555")], ["right", "labelled unclear", "wrong"], loc="upper left", bbox_to_anchor=(-.03, -.01), ncol=3, fontsize=10.5, handlelength=1, columnspacing=1, handletextpad=.4)
    A.save(fig, "native")


def gainloss():
    B = pd.read_csv(f"{S}/act_lidar/crown_checks/budget.csv"); t = B.fillna({"kind": ""}).groupby(["what", "kind"]).cells.sum(); area = t["area"].iloc[0]; P = lambda w, k: 100 * t.get((w, k), 0) / area; net = lambda k: P("gained", k) - P("lost", k)
    c0, c1 = P("canopy2020", ""), P("canopy2025", ""); gone, new, wide = -P("lost", "crowns gone"), P("gained", "new crowns"), net("crowns in both surveys"); rest = c1 - c0 - gone - new - wide; print(f"{c0:.2f} {gone:.2f} {new:.2f} {wide:.2f} {rest:.2f} {c1:.2f}")
    N = {l: pyogrio.read_info(GPKG, layer=l)["features"] for l in ("removed_2020_2025", "new_2020_2025")}; E = pd.read_csv(f"{S}/act_lidar/crown_checks/photo_check.csv").set_index("layer")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.3), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=.10)); a.axvline(0, color="#bbbbbb", lw=1); y = 0
    for lab, v, col in ((f"{N['removed_2020_2025']:,} crowns gone", gone, GONE), (f"{N['new_2020_2025']:,} new crowns", new, NEW), ("wider crowns of standing trees", wide, GREEN), ("small or unclear crowns", rest, GREY)):
        a.barh(y, v, .62, color=col); a.text(max(v, 0) + .05, y, f"{v:+.1f} %", va="center", fontsize=11, color=INK); a.text(-1.02, y, lab, ha="right", va="center", fontsize=10.5, color=INK); y -= 1
    a.set_ylim(y + .4, .5); a.set_xlim(-1, 3.1); a.set_xticks([]); a.set_yticks([]); [v.set_visible(False) for v in a.spines.values()]
    fig.text(a.get_position().x0 - .17, .95, f"Canopy cover of the 121 suburbs rose from {c0:.1f} % to {c1:.1f} %", fontsize=11.5, color=INK, va="bottom")
    fig.text(b.get_position().x0, .95, "Random crowns checked on aerial photos", fontsize=11.5, color=INK, va="bottom"); y = 0
    for l, lab, col in (("removed_2020_2025", "gone", GONE), ("new_2020_2025", "new", NEW)):
        r = E.loc[l]; x = 0
        for k, n, c in ((f"clearly {lab}", r.clear, col), ("unclear", r.unclear, "#c9c9c9"), ("wrong", r.wrong, "#555555")):
            w = 100 * n / r.n; b.barh(y, w, .5, left=x, color=c, edgecolor="white", lw=1)
            if n: b.text(x + w / 2 if k[0] != "c" else 2, y, f"{w:.0f} % {k}" if k[0] == "c" else f"{w:.0f} %", va="center", ha="left" if k[0] == "c" else "center", fontsize=10.5 if k[0] == "c" else 9.5 if w > 10 else 7.8, color="white" if k != "unclear" else INK)
            x += w
        b.text(0, y + .36, f"Crowns {'gone' if lab == 'gone' else 'new'} ({int(r.n)} checked)", fontsize=10.5, color=INK, va="bottom"); y -= 1.15
    b.set_xlim(0, 100); b.set_ylim(y + .45, .9); b.set_xticks([]); b.set_yticks([]); [s.set_visible(False) for s in b.spines.values()]
    b.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#c9c9c9", "#555555")], ["unclear", "wrong"], loc="lower left", bbox_to_anchor=(-.03, -.12), ncol=2, fontsize=10, handlelength=1, handletextpad=.5)
    A.save(fig, "gainloss")


if __name__ == "__main__":
    A.OUT = sys.argv[1]; os.makedirs(A.OUT, exist_ok=True)
    for k in sys.argv[2:]: globals()[k]()
