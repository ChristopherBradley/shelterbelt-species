"""Where to photograph trees with a 360 camera so the names and the native or exotic labels can be checked against what is on the ground.

Trees: crowns of 2025 of at least 20 m2 whose centre is within 15 m of an ACT Government road centreline (highways and arterials left out), so that a camera on the
street can see them. Points per tree:
  3  the register name does not fit the images (leaf habit), or the image model is sure (90 %) of the other origin
  3  an exotic evergreen, by register name or by prediction (pines, cedars, cypresses): the weakest group of the image model
  2  the image model is unsure of native or exotic (20 - 80 %)
  1  any other tree with a register name
Places: 500 m squares, ranked one after the other. A square's score is the sum over its groups (species or predicted species, times reason) of points x
sqrt(trees), and groups already covered by higher squares count for less (points x (sqrt(all) - sqrt(before))), so the list covers many species.
15 squares are chosen this way and 5 more at random among the squares with 40 or more such trees, so the result also says something about the average street.

Writes check_trees_360.gpkg (squares, streets, trees), check_trees_360.kml (for a phone) and visits.png (the map of the doc).
Usage: python crown_visits.py OUTDIR
"""
import os, sys
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyogrio
S = "/scratch/xe2/cb8590"; SP = f"{S}/act_lidar/crown_species"; GPKG = f"{S}/act_tree_crowns_share/act_urban_tree_crowns_2020_2025.gpkg"
W, NTOP, NRAND = 500, 15, 5
EVEX = ("Pinus", "Cedrus", "Cupressus", "Quercus ilex", "Quercus suber", "Sequoia", "Picea", "Abies", "Chamaecyparis", "Cupressocyparis", "X_Cupocyparis", "Calocedrus", "Platycladus", "Photinia", "Olea", "Ligustrum")
REASON = {1: "register name does not fit the images", 2: "exotic evergreen", 3: "native or exotic unclear", 4: "named, looks right"}
INK, TXT2, GREEN, VIOLET, ORANGE, BLUE = "#191919", "#666666", "#008a17", "#6a4ce2", "#f47230", "#257de0"


def trees():
    c = pd.read_parquet(f"{SP}/crowns.parquet", columns=["layer", "tree_id", "x", "y", "area_m2", "height_m", "suburb", "strict", "reg_id", "reg_name", "reg_origin", "reg_place"]); c = c[(c.layer == 2025) & (c.area_m2 >= 20)]
    c = c.merge(pd.read_parquet(f"{SP}/pred_2025.parquet"), on="tree_id").merge(pd.read_parquet(f"{SP}/cv_2025.parquet", columns=["tree_id", "leaf_ok"]), on="tree_id", how="left"); c = c[c.p_exotic.notna()]
    r = gpd.read_file(f"{S}/act_lidar/act_roads.gpkg"); r = r[~r.HIERARCHY.isin(["HIGHWAYS", "URBAN ARTERIAL", "RURAL ARTERIAL", "URBAN EXCLUSIVE USE"])]
    g = gpd.GeoDataFrame(c, geometry=gpd.points_from_xy(c.x, c.y), crs=7855); n = gpd.sjoin_nearest(g, r[["ROAD_NAME", "geometry"]].reset_index(names="road"), max_distance=15, distance_col="road_m"); n = n[~n.index.duplicated()].drop(columns="index_right")
    named = n.strict & n.reg_name.notna() & ~n.reg_name.astype("string").str.startswith("Unknown").fillna(False); ex = n.p_exotic > .5; rex = n.reg_origin == "EXOTIC"
    wrong = named & ((n.leaf_ok == 0) | (rex & (n.p_exotic < .1)) | (~rex & (n.p_exotic > .9))); ev = n.reg_name.astype("string").where(named, n.species_pred.astype("string")).str.startswith(EVEX).fillna(False).astype(bool)
    n["reason"] = np.select([wrong, ev, n.p_exotic.between(.2, .8), named], [1, 2, 3, 4], 0); n["points"] = n.reason.map({1: 3, 2: 3, 3: 2, 4: 1, 0: 0}); n["group"] = n.reg_name.astype("string").where(named, n.species_pred.astype("string")).str.split().str[:2].str.join(" ").fillna("") + "_" + n.reason.astype(str)
    n["named"] = named; n["sq"] = [f"{int(x // W)}_{int(y // W)}" for x, y in zip(n.x, n.y)]; return n, r


def choose(n):
    m = n[n.points > 0]; T = m.groupby(["sq", "group"]).agg(k=("points", "size"), p=("points", "first")).reset_index(); cover, left, out = {}, set(T.sq), []
    by = {s: d for s, d in T.groupby("sq")}
    for _ in range(NTOP):
        sc = {s: float((d.p * (np.sqrt(d.k + d.group.map(cover).fillna(0)) - np.sqrt(d.group.map(cover).fillna(0)))).sum()) for s, d in by.items() if s in left}
        s = max(sc, key=sc.get); out.append((s, sc[s], "most useful")); left.discard(s); left -= {f"{int(s.split('_')[0]) + i}_{int(s.split('_')[1]) + j}" for i in (-1, 0, 1) for j in (-1, 0, 1)}
        for a, k in zip(by[s].group, by[s].k):
            cover[a] = cover.get(a, 0) + k
    c = m.groupby("sq").size(); pool = sorted(set(c.index[c >= 40]) - {o[0] for o in out}); out += [(s, np.nan, "random") for s in np.random.default_rng(20261228).choice(pool, NRAND, replace=False)]
    return pd.DataFrame(out, columns=["sq", "score", "kind"]).assign(rank=lambda d: np.arange(1, len(d) + 1))


def main(out):
    from shapely.geometry import box
    os.makedirs(out, exist_ok=True); n, r = trees(); print(len(n), "crowns within 15 m of a street;", n.reason.map(REASON).value_counts().to_dict()); q = choose(n)
    q["geometry"] = [box(*(int(v) * W for v in s.split("_")), *(int(v) * W + W for v in s.split("_"))) for s in q.sq]; q = gpd.GeoDataFrame(q, crs=7855); t = n[(n.points > 0) & n.sq.isin(q.sq)].merge(q[["sq", "rank", "kind"]], on="sq")
    st = gpd.overlay(r[["ROAD_NAME", "geometry"]].reset_index(names="road"), q[["rank", "geometry"]], how="intersection", keep_geom_type=True); k = t.groupby(["rank", "road"]).agg(trees=("points", "size"), points=("points", "sum")).reset_index(); st = st.merge(k, on=["rank", "road"]); st["length_m"] = st.length.round()
    st["street_order"] = st.groupby("rank").points.rank(ascending=False, method="first").astype(int); a = t.groupby("rank").agg(suburb=("suburb", lambda v: v.mode().iloc[0]), trees=("points", "size"), **{f"r{i}": ("reason", lambda v, i=i: int((v == i).sum())) for i in REASON})
    q = q.merge(a, on="rank").merge(st.groupby("rank").length_m.sum().div(1000).round(1).rename("streets_km"), on="rank"); ll = q.geometry.centroid.to_crs(4326); q["maps_link"] = [f"https://www.google.com/maps/search/?api=1&query={p.y:.5f},{p.x:.5f}" for p in ll]
    t["reason"] = t.reason.map(REASON); t["p_exotic"] = t.p_exotic.round(2); t["species_prob"] = t.species_prob.round(2); t = t.sort_values(["rank", "points", "area_m2"], ascending=[True, False, False]); t["order"] = np.arange(1, len(t) + 1)
    keep = ["order", "rank", "tree_id", "reason", "reg_name", "reg_origin", "reg_id", "p_exotic", "species_pred", "species_prob", "height_m", "area_m2", "ROAD_NAME", "suburb", "geometry"]; f = f"{out}/check_trees_360.gpkg"
    if os.path.exists(f): os.remove(f)
    q.rename(columns={f"r{i}": f"n_{i}" for i in REASON}).drop(columns="sq").to_file(f, layer="squares"); st.drop(columns="road").to_file(f, layer="streets"); t[keep].to_file(f, layer="trees")
    k = gpd.GeoDataFrame(dict(Name=[f"{a}. {s} ({b} trees, {c} km)" for a, s, b, c in zip(q["rank"], q.suburb, q.trees, q.streets_km)], Description=[f"{x}" for x in q.kind]), geometry=q.boundary, crs=7855)
    s2 = gpd.GeoDataFrame(dict(Name=[f"{a}.{b} {c}" for a, b, c in zip(st["rank"], st.street_order, st.ROAD_NAME)], Description=[f"{c} trees to check" for c in st.trees]), geometry=st.geometry, crs=7855)
    t2 = gpd.GeoDataFrame(dict(Name=t.reg_name.astype("string").fillna("no name in register").astype(str).values, Description=(t.reason + "; image model: " + t.species_pred.astype(str)).values), geometry=t.geometry.values, crs=7855)
    f = f"{out}/check_trees_360.kml"; gpd.GeoDataFrame(pd.concat([k, s2, t2[(t.points >= 2).values]], ignore_index=True), crs=7855).to_crs(4326).to_file(f, driver="KML", engine="pyogrio")
    print(q.drop(columns=["geometry", "maps_link", "sq"]).to_string()); print("trees", len(t), "species", t.reg_name.nunique(), "km", q.streets_km.sum()); figure(q, st, t, r, f"{out}/visits.png")


def figure(q, st, t, r, path):
    d = gpd.read_file(f"{S}/act_lidar/act_divisions.gpkg").to_crs(7855); fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 6.4), gridspec_kw=dict(width_ratios=[.72, 1], wspace=.02)); d.plot(ax=a, color="#ececec", edgecolor="white", lw=.5)
    for x in q.itertuples():
        c = VIOLET if x.kind == "most useful" else TXT2; p = x.geometry.centroid; a.plot(p.x, p.y, "o", ms=11.5, color=c, mec="white", mew=.8); a.text(p.x, p.y, str(x.rank), color="white", ha="center", va="center_baseline", fontsize=7.5, fontweight="bold")
    P = np.array([[v.x, v.y] for v in q.geometry.centroid]); a.set_xlim(P[:, 0].min() - 3500, P[:, 0].max() + 3000); a.set_ylim(P[:, 1].min() - 5500, P[:, 1].max() + 4500); a.set_axis_off(); a.set_anchor("NW"); a.set_title("20 places, most useful first", loc="left", fontsize=12, color=INK); h = [plt.Line2D([], [], marker="o", ls="", ms=10, color=VIOLET), plt.Line2D([], [], marker="o", ls="", ms=10, color=TXT2)]; a.legend(h, ["most useful (1 - 15)", "random (16 - 20)"], loc="upper left", fontsize=10.5, frameon=False, handletextpad=.3, bbox_to_anchor=(-.04, 0))
    x = q.iloc[0]; e = x.geometry.bounds; sys.path.insert(0, os.path.expanduser("~/Projects/tree-mortality/src")); import imagery as I
    b.imshow(I.act_window("2024-11", *e, .5), extent=(e[0], e[2], e[1], e[3]), alpha=.75); st[st["rank"] == 1].plot(ax=b, color="white", lw=2.2)
    m = t[t["rank"] == 1]; h, l = [], []
    for i, c in ((1, ORANGE), (2, BLUE), (3, "#ffd400"), (4, GREEN)):
        k = m[m.reason == REASON[i]]
        if len(k):
            b.plot(k.geometry.x, k.geometry.y, "o", ms=6, color=c, mec="white", mew=.7); h.append(plt.Line2D([], [], marker="o", ls="", ms=8, color=c)); l.append(f"{REASON[i]} ({len(k)})")
    b.set_xlim(e[0], e[2]); b.set_ylim(e[1], e[3]); b.set_xticks([]); b.set_yticks([]); b.set_anchor("NW"); b.set_title(f"Place 1, {x.suburb}: {x.trees} trees along {x.streets_km} km of streets", loc="left", fontsize=12, color=INK); b.legend(h, l, loc="upper left", bbox_to_anchor=(-.02, 0), ncol=1, fontsize=10.5, frameon=False, handletextpad=.3)
    for s in b.spines.values(): s.set_visible(False)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white"); print("Saved:", path)


if __name__ == "__main__":
    main(sys.argv[1])
