"""Quality checks of the shared ACT tree crowns (crown_share.py) before they go to the ACT Government.

  mature  against ACTGOV_Mature_Trees_2020 (ACT Government: crowns over 100 m2 and over 8 m tall, watershed on a 1 m height model of the
          same April 2020 lidar). Per 1 km tile, both layers on one 0.5 m grid:
            theirs.parquet  one row per ACT Government crown: overlap with the best of our 2020 crowns, whether the two are each other's
                            best match, how many of our trees of 8 m or more it contains, and canopy inside the ACT Government's
                            own outline in 2020 and 2025 (share of cells with canopy of 2 m or more, highest cell)
            ours.parquet    one row per crown of ours that fits their size rule (>= 100 m2, > 8 m in 2020), with its best match
            rim.csv         how much of our crown area is on cells without a vegetation return of 2 m or more (outline width check)
  pairs   every overlapping pair of their crowns and ours of any size, for matching tree by tree (crown_match.py)
  budget  where the change in canopy cover of the 121 suburbs comes from. Canopy cells (class 5 returns of 3 m or more, 1 m cells, the grids behind
          the 1 m cover of the suburb table) lost and gained from 2020 to 2025, each given to the crown it is in or, within 2 m, the nearest one:
          crowns gone, new crowns, crowns in both surveys, and the rest (budget.csv, one row per tile, district and kind)
  roofs   building roofs should have the same height in 2020 and 2025: median height difference per building of >= 60 m2 in the 121 suburbs, on
          --n random tiles of them (all 513 for roofs_all.csv), class 6 returns above the ground returns of the same survey, 0.5 m cells
Usage: python crown_checks.py mature|fate|overlap|pairs|budget|roofs [--workers 28] [--limit N] [--tag _new]
"""
import argparse, glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import pyogrio
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from scipy import ndimage

S = "/scratch/xe2/cb8590"
OUT = f"{S}/act_lidar/crown_checks"
SHARE = f"{S}/act_tree_crowns_share/act_tree_crowns_2020_2025.gpkg"
MATURE = "/g/data/xe2/John/Data/ACTtrees/ACTGOV_Mature_Trees_2020_sppID.gpkg"
LIDAR = "/g/data/xe2/datasets/lidar"
RES, BUF = 0.5, 40


def chm(year, b):
    with rasterio.open(f"{S}/crown_tracking/chm/{year}.vrt") as r:
        n = (int(round((b[3] - b[1]) / RES)), int(round((b[2] - b[0]) / RES)))
        return r.read(1, window=from_bounds(*b, transform=r.transform), boundless=True, fill_value=-9999, out_shape=n)


def burn(geoms, b):
    n = (int(round((b[3] - b[1]) / RES)), int(round((b[2] - b[0]) / RES)))
    if not len(geoms):
        return np.zeros(n, "int32")
    return rasterize(zip(geoms, range(1, len(geoms) + 1)), out_shape=n, transform=from_origin(b[0], b[3], RES, RES), fill=0, dtype="int32")


def top_of(lab, h, n):
    t = np.zeros(n + 1, np.float32); np.maximum.at(t, lab.ravel(), np.maximum(h, 0).ravel()); return t[1:]


def layers(f):
    """Both crown layers of a 1 km tile on one grid, in the frame of the crowns, with the overlap of every pair."""
    e, n = map(int, os.path.basename(f).replace("_trees.gpkg", "").split("_"))
    b = (e - BUF, n - BUF, e + 1000 + BUF, n + 1000 + BUF)
    G = pyogrio.read_dataframe(MATURE, bbox=b, columns=["crownID", "max_height", "district"])
    O = pyogrio.read_dataframe(SHARE, layer="crowns_2020", bbox=b)
    if not len(G) and not len(O):
        return None
    sh = pd.read_csv(f.replace("_trees.gpkg", "_shifts.csv")).set_index("survey")
    s0, s1 = sh.loc[2020, ["dx", "dy"]].values, sh.loc[2025, ["dx", "dy"]].values
    # the crowns are drawn in the frame of the 2025 survey; the ACT Government outlines are in the frame of the 2020 survey
    h20 = chm(2020, (b[0] + s0[0], b[1] + s0[1], b[2] + s0[0], b[3] + s0[1])); h25 = chm(2025, (b[0] + s1[0], b[1] + s1[1], b[2] + s1[0], b[3] + s1[1]))
    G["geometry"] = G.geometry.translate(-s0[0], -s0[1])
    lg, lo = burn(G.geometry.values, b), burn(O.geometry.values, b); ng, no = len(G), len(O); a = RES * RES
    Ag, Ao = np.bincount(lg.ravel(), minlength=ng + 1), np.bincount(lo.ravel(), minlength=no + 1)
    k = lg.ravel().astype(np.int64) * (no + 1) + lo.ravel(); k = k[(lg.ravel() > 0) & (lo.ravel() > 0)]
    u, c = np.unique(k, return_counts=True); gi, oi = u // (no + 1), u % (no + 1)
    P = pd.DataFrame(dict(g=gi, o=oi, inter=c)); P["iou"] = P.inter / (Ag[P.g] + Ao[P.o] - P.inter)
    return e, n, b, G, O, h20, h25, lg, lo, Ag, Ao, P


def tile(f):
    v = layers(f)
    if v is None:
        return None
    e, n, b, G, O, h20, h25, lg, lo, Ag, Ao, P = v; ng, no, a = len(G), len(O), RES * RES
    bg, bo = P.sort_values("iou").groupby("g").tail(1).set_index("g"), P.sort_values("iou").groupby("o").tail(1).set_index("o")
    ok20, ok25 = h20 > -5000, h25 > -5000
    cxg, cyg = G.geometry.centroid.x.values, G.geometry.centroid.y.values
    g = pd.DataFrame(dict(crownID=G.crownID.values, district=G.district.values, x=cxg, y=cyg, h_gov=G.max_height.values, area_gov=Ag[1:] * a))
    i = np.arange(1, ng + 1); g["iou"] = bg.iou.reindex(i).fillna(0).values; j = bg.o.reindex(i).fillna(0).astype(int).values
    g["mutual"] = (j > 0) & (bo.g.reindex(j).fillna(-1).values == i)
    for c0, col in (("tree_id", "tree_id"), ("h_our", "height_m"), ("area_our", "area_m2"), ("status", "status"), ("dh_our", "height_change_m"), ("suburb", "suburb")):
        v = O[col].values.astype(object) if O[col].dtype == object else O[col].values
        g[c0] = np.where(j > 0, v[np.maximum(j - 1, 0)], None if v.dtype == object else np.nan) if no else np.nan
    big = np.r_[False, (O.height_m.values >= 8)] if no else np.array([False])
    g["in_ours"] = np.bincount(lg.ravel(), weights=(lo > 0).ravel(), minlength=ng + 1)[1:] / np.maximum(Ag[1:], 1)      # share of it covered by any crown of ours
    # our trees of 8 m or more with at least half of their crown inside the ACT Government crown
    q = P[big[P.o]]; q = q[q.inter >= .5 * Ao[q.o]]; g["n_our_trees"] = np.bincount(q.g, minlength=ng + 1)[1:]
    for y, h, ok in ((2020, h20, ok20), (2025, h25, ok25)):
        nn = np.bincount(lg.ravel(), weights=ok.ravel(), minlength=ng + 1)[1:]
        g[f"canopy{y}"] = np.bincount(lg.ravel(), weights=(h >= 2).ravel(), minlength=ng + 1)[1:] / np.maximum(nn, 1)
        g[f"seen{y}"] = nn / np.maximum(Ag[1:], 1); g[f"top{y}"] = top_of(lg, h, ng)
    core = (g.x >= e) & (g.x < e + 1000) & (g.y >= n) & (g.y < n + 1000); g = g[core]
    o = pd.DataFrame(dict(tree_id=O.tree_id.values, suburb=O.suburb.values, district=O.district.values, h=O.height_m.values, area=O.area_m2.values, status=O.status.values))
    i = np.arange(1, no + 1); o["iou"] = bo.iou.reindex(i).fillna(0).values; j = bo.g.reindex(i).fillna(0).astype(int).values
    o["mutual"] = (j > 0) & (bg.o.reindex(j).fillna(-1).values == i); o["in_gov"] = np.bincount(lo.ravel(), weights=(lg > 0).ravel(), minlength=no + 1)[1:] / np.maximum(Ao[1:], 1)
    mine = O.tree_id.str.startswith(f"{e}_{n}_").values if no else np.zeros(0, bool)
    ours = o[mine & (o.h > 8).values & (o.area >= 100).values]
    # outline width: crown cells of our 2020 layer with no vegetation of 2 m or more in the unsmoothed height model
    lm = np.where(np.r_[False, mine][lo], lo, 0) > 0; bare = lm & (h20 < 2) & ok20
    tallo = np.r_[False, (O.height_m.values >= 8)][lo] if no else lm
    r = dict(tile=f"{e}_{n}", urban=float(O.suburb.notna().mean()) if no else 0, crown_m2=lm.sum() * a, bare_m2=bare.sum() * a, tall_m2=(lm & tallo).sum() * a, tall_bare_m2=(bare & tallo).sum() * a,
             canopy_out_m2=((h20 >= 3) & (lo == 0))[int(BUF / RES):-int(BUF / RES), int(BUF / RES):-int(BUF / RES)].sum() * a,
             canopy_m2=(h20 >= 3)[int(BUF / RES):-int(BUF / RES), int(BUF / RES):-int(BUF / RES)].sum() * a)
    return g, ours, r


def mature(a):
    files = sorted(glob.glob(f"{S}/crown_tracking/trees/*_trees.gpkg"))
    if a.limit:
        files = [f"{S}/crown_tracking/trees/{t}_trees.gpkg" for t in ("693000_6096000", "690000_6086000", "692000_6100000")][:a.limit]
    G, O, R = [], [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(tile, files, chunksize=4)):
            if r is not None:
                G.append(r[0]); O.append(r[1]); R.append(r[2])
            if i % 300 == 0:
                print(i, "of", len(files), flush=True)
    tag = "_test" if a.limit else a.tag
    G, O, R = pd.concat(G, ignore_index=True), pd.concat(O, ignore_index=True), pd.DataFrame(R)
    for c in ("tree_id", "status", "suburb", "district"):
        G[c] = G[c].astype("string")
    for c in ("status", "suburb", "district"):
        O[c] = O[c].astype("string")
    G.to_parquet(f"{OUT}/theirs{tag}.parquet"); O.to_parquet(f"{OUT}/ours{tag}.parquet"); R.to_csv(f"{OUT}/rim{tag}.csv", index=False)
    print("theirs", len(G), "duplicated ids", int(G.crownID.duplicated().sum()), "ours", len(O)); summary(G, O, R)


def pairs_tile(f):
    v = layers(f)
    if v is None:
        return None
    e, n, b, G, O, _, _, lg, lo, Ag, Ao, P = v; no, a = len(O), RES * RES; x, y = G.geometry.centroid.x.values, G.geometry.centroid.y.values; core = np.r_[False, (x >= e) & (x < e + 1000) & (y >= n) & (y < n + 1000)]
    P = P[core[P.g]]; p = pd.DataFrame(dict(crownID=G.crownID.values[P.g - 1], tree_id=O.tree_id.values[P.o - 1], inter=P.inter.values * a, gov=Ag[P.g] * a, our=Ao[P.o] * a)) if len(P) else None
    c = O.geometry.centroid; o = pd.DataFrame(dict(tree_id=O.tree_id.values, suburb=O.suburb.values, h=O.height_m.values, area=O.area_m2.values, x=c.x.values, y=c.y.values, in_gov=np.bincount(lo.ravel(), weights=(lg > 0).ravel(), minlength=no + 1)[1:] / np.maximum(Ao[1:], 1)))
    return p, o[O.tree_id.str.startswith(f"{e}_{n}_").values & o.suburb.notna().values]


def pairs(a):
    """Every overlapping pair of an ACT Government mature crown and one of our 2020 crowns of any size, in the tiles of the 121 suburbs."""
    T = pd.read_csv(f"{S}/tree_change_objects_20261207/actgov_method/replicate/tiles.csv"); F = [f for f in (f"{S}/crown_tracking/trees/{x}_{y}_trees.gpkg" for x, y in zip(T.x, T.y)) if os.path.exists(f)]; print(len(T), "tiles,", len(F), "with crowns", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        R = [r for r in ex.map(pairs_tile, F[:a.limit]) if r is not None]
    p, o = pd.concat([r[0] for r in R if r[0] is not None], ignore_index=True), pd.concat([r[1] for r in R], ignore_index=True); o["suburb"] = o.suburb.astype("string"); print(len(p), "pairs", p.duplicated(["crownID", "tree_id"]).sum(), "twice;", len(o), "crowns of ours")
    t = "_test" if a.limit else ""; p.to_parquet(f"{OUT}/pairs{t}.parquet"); o.to_parquet(f"{OUT}/ours_all{t}.parquet")


def summary(G, O, R):
    for lab, g, o, r in (("ACT", G, O, R), ("suburbs", G[G.suburb.notna()], O[O.suburb.notna()], R[R.urban > .5])):
        g = g[(g.seen2020 > .95) & (g.seen2025 > .95)]; m = g[g.mutual & (g.iou >= .5)]
        print(f"\n== {lab}: ACT Government crowns {len(g)}, median {g.area_gov.median():.0f} m2")
        print("  mutual best match, IoU >= 0.5: %.3f; IoU >= 0.3: %.3f; median IoU of all %.2f" % ((g.mutual & (g.iou >= .5)).mean(), (g.mutual & (g.iou >= .3)).mean(), g.iou.median()))
        print("  our trees >= 8 m inside each: 0 %.3f, 1 %.3f, 2 %.3f, 3+ %.3f" % tuple((g.n_our_trees == k).mean() if k < 3 else (g.n_our_trees >= 3).mean() for k in range(4)))
        print("  ours of their size: %d; with IoU >= 0.5 %.3f; at least half inside one of theirs %.3f" % (len(o), (o.mutual & (o.iou >= .5)).mean(), (o.in_gov >= .5).mean()))
        print("  height 2020 ours - theirs (matched): median %.2f, 5-95 %% %s" % ((m.h_our - m.h_gov).median(), np.percentile((m.h_our - m.h_gov).dropna(), [5, 95]).round(2)))
        print("  canopy left in 2025 inside their outline: <= 25 %% %.4f, 25-50 %% %.4f, 50-75 %% %.4f" % ((g.canopy2025 <= .25).mean(), g.canopy2025.between(.25, .5, inclusive="right").mean(), g.canopy2025.between(.5, .75, inclusive="right").mean()))
        d = g[g.canopy2025 > .75]; dd = d.top2025 - d.top2020
        print("  height change in their outline (still > 75 %% canopy): median %.2f, 5-95 %% %s; grew > 1 m %.3f, lost > 1 m %.3f" % (dd.median(), np.percentile(dd, [5, 95]).round(2), (dd > 1).mean(), (dd < -1).mean()))
        x = m[m.dh_our.notna() & (m.canopy2025 > .75)]; e = x.dh_our - (x.top2025 - x.top2020); print("  same trees, our corrected change - theirs: median %.2f sd %.2f; r %.3f n %d" % (e.median(), e.std(), np.corrcoef(x.dh_our, x.top2025 - x.top2020)[0, 1], len(x)))
        print("  outline: %.1f %% of our crown area has no canopy >= 2 m (trees >= 8 m: %.1f %%); canopy >= 3 m outside any crown %.1f %%" % (100 * r.bare_m2.sum() / r.crown_m2.sum(), 100 * r.tall_bare_m2.sum() / r.tall_m2.sum(), 100 * r.canopy_out_m2.sum() / r.canopy_m2.sum()))


def urban(a=None):
    """The comparison for the 121 suburbs with the suburb taken from the map, so ACT Government crowns that touch none of ours count too."""
    import geopandas as gpd
    g = pd.read_parquet(f"{OUT}/theirs.parquet"); d = gpd.read_file(f"{S}/act_lidar/act_divisions.gpkg").to_crs(7855)[["DIVISION_NAME", "geometry"]]
    j = gpd.sjoin(gpd.GeoDataFrame(g[["crownID"]], geometry=gpd.points_from_xy(g.x, g.y), crs=7855), d, predicate="within"); g["suburb"] = j[~j.index.duplicated()].DIVISION_NAME.reindex(g.index).str.title()
    g = g[g.suburb.notna() & (g.seen2020 > .95) & (g.seen2025 > .95)].copy(); ok = g.mutual & (g.iou >= .5)
    g["match"] = np.select([ok, g.n_our_trees >= 2, (g.iou > 0) & (g.n_our_trees == 1), g.iou > 0], ["one to one", "two or more of our trees", "one of our trees, different outline", "part of our trees"], "none")
    g["fate"] = np.select([g.canopy2025 <= .25, g.canopy2025 <= .5], ["gone", "mostly gone"], "standing"); g["dtop"] = g.top2025 - g.top2020
    return g


def fate(a):
    g = urban().drop_duplicates("crownID"); g.to_parquet(f"{OUT}/urban.parquet"); n = len(g); print(n, "ACT Government mature crowns in the suburbs"); print((g.match.value_counts() / n).round(4).to_string()); print((g.fate.value_counts()).to_string(), (g.fate == "gone").mean().round(4))
    m = g[g.match == "one to one"]; print("our label for the matched trees:", m.status.value_counts().to_dict()); print(pd.crosstab(m.fate, m.status))
    s = g[g.fate == "standing"]; print("height change of the standing ones: median %.2f mean %.2f" % (s.dtop.median(), s.dtop.mean())); b = pd.cut(s.top2020, [8, 10, 12, 15, 18, 22, 27, 50]); print(s.groupby(b).dtop.describe(percentiles=[.05, .5, .95]).round(2).to_string())
    x = m[(m.fate == "standing") & m.dh_our.notna()]; print("our corrected change: median %.2f; difference between the two estimates sd %.2f; > 1 m apart %.3f" % (x.dh_our.median(), (x.dh_our - x.dtop).std(), ((x.dh_our - x.dtop).abs() > 1).mean()))
    print("grew by more than 1 m: %.3f, lost more than 1 m: %.3f" % ((x.dh_our > 1).mean(), (x.dh_our < -1).mean())); k = g.groupby("suburb").agg(n=("fate", "size"), gone=("fate", lambda v: (v == "gone").sum())); k["pct"] = 100 * k.gone / k.n
    print(k.sort_values("gone", ascending=False).head(12).round(1).to_string()); print(k[k.n >= 300].sort_values("pct", ascending=False).head(12).round(1).to_string()); k.round(2).to_csv(f"{OUT}/mature_by_suburb.csv"); print("crowns after Denman Prospect is left out: gone %.4f" % (g[g.suburb != "Denman Prospect"].fate == "gone").mean())


def overlap(a):
    """How many mature trees of 2020 are in both datasets, in the 121 suburbs: the ACT Government's crowns, and ours of the same size (100 m2 or more, over 8 m).
    Same tree = each other's best match with IoU >= 0.5. Only in one = the other dataset's crowns cover less than 10 % of it."""
    c = pd.read_parquet(f"{OUT}/theirs{a.tag}.parquet", columns=["crownID", "in_ours"]).drop_duplicates("crownID").set_index("crownID").in_ours
    g = pd.read_parquet(f"{OUT}/urban.parquet"); g["in_ours"] = c.reindex(g.crownID).values; o = pd.read_parquet(f"{OUT}/ours.parquet"); o = o[o.suburb.notna()].copy()
    g["both"] = np.select([g.match == "one to one", g.in_ours < .1], ["same tree", "only in one"], "drawn differently"); o["both"] = np.select([o.mutual & (o.iou >= .5), o.in_gov < .1], ["same tree", "only in one"], "drawn differently")
    for l, d in (("ACT Government", g), ("ours of that size", o)):
        print(l, len(d), d.both.value_counts().to_dict(), (d.both.value_counts(normalize=True) * 100).round(2).to_dict())
    m = g[g.both == "same tree"]; print("same tree, ours under the size limit", int(((m.area_our < 100) | (m.h_our <= 8)).sum()), "area ours / theirs", (m.area_our / m.area_gov).median().round(2), "; ours only: under 130 m2", (o[o.both == "only in one"].area < 130).mean().round(2))
    g.to_parquet(f"{OUT}/urban.parquet"); o[["tree_id", "suburb", "h", "area", "in_gov", "both"]].to_parquet(f"{OUT}/ours_overlap.parquet"); pd.concat([d.both.value_counts().rename(l) for l, d in (("theirs", g), ("ours", o))], axis=1).to_csv(f"{OUT}/overlap.csv")


def budget_tile(t):
    import geopandas as gpd
    x, y = t; C = {yr: np.load(f"{REPL}/tiles/{yr}/{x}_{y}.npz")["h5_r1"] >= 3 for yr in (2020, 2025)}; b = (x, y, x + 1000, y + 1000); n = 1000; T = from_origin(x, y + 1000, 1, 1)
    d = DIV.cx[x:x + 1000, y:y + 1000]
    inside = rasterize(zip(d.geometry, d.k), out_shape=(n, n), transform=T, fill=0, dtype="int32") if len(d) else np.zeros((n, n), "int32")
    if not inside.any():
        return None
    f = f"{S}/crown_tracking/trees/{x}_{y}_shifts.csv"; sh = pd.read_csv(f).set_index("survey") if os.path.exists(f) else None; R = []
    for yr, cells, what in ((2020, C[2020] & ~C[2025] & (inside > 0), "lost"), (2025, ~C[2020] & C[2025] & (inside > 0), "gained")):
        o = pyogrio.read_dataframe(URBAN, layer=f"crowns_{yr}", bbox=(x - 5, y - 5, x + 1005, y + 1005), columns=["status", "area_m2"]); dx, dy = sh.loc[yr, ["dx", "dy"]].values if sh is not None else (0, 0)
        k = np.where((o.status == "new") & (o.area_m2 < 20), 5, o.status.map(KIND).fillna(4)).astype(int)       # new crowns under 20 m2 are not in the shared layer
        lab = rasterize(zip(o.geometry.translate(dx, dy).values, k), out_shape=(n, n), transform=T, fill=0, dtype="int32") if len(o) else np.zeros((n, n), "int32")
        if lab.any():
            dist, idx = ndimage.distance_transform_edt(lab == 0, return_indices=True); lab = np.where(dist <= 2, lab[tuple(idx)], 0)
        q = np.bincount(inside[cells] * 10 + lab[cells], minlength=1220); i = np.flatnonzero(q); R.append(pd.DataFrame(dict(k=i // 10, kind=i % 10, cells=q[i], what=what)))
    a = np.bincount(inside.ravel(), minlength=122); c0, c1 = (np.bincount(inside[C[yr]], minlength=122) for yr in (2020, 2025)); i = np.flatnonzero(a[1:]) + 1
    R += [pd.DataFrame(dict(k=i, kind=-1, cells=v[i], what=w)) for v, w in ((a, "area"), (c0, "canopy2020"), (c1, "canopy2025"))]
    return pd.concat(R).assign(tile=f"{x}_{y}")


def budget(a):
    import geopandas as gpd
    global DIV, REPL, URBAN, KIND
    REPL = f"{S}/tree_change_objects_20261207/actgov_method/replicate"; URBAN = f"{S}/act_tree_crowns_share/act_urban_tree_crowns_2020_2025.gpkg"
    KIND = dict(removed=1, new=2, matched=3, unclear=4); NAME = {-1: "", 0: "no crown", 1: "crowns gone", 2: "new crowns", 3: "crowns in both surveys", 4: "unclear crowns", 5: "new crowns under 20 m2"}
    DIV = gpd.read_file(f"{S}/act_lidar/act_divisions.gpkg").to_crs(7855); DIV["k"] = np.arange(1, len(DIV) + 1); T = pd.read_csv(f"{REPL}/tiles.csv")[["x", "y"]]
    with ProcessPoolExecutor(a.workers) as ex:
        r = pd.concat([v for v in ex.map(budget_tile, T.head(a.limit).itertuples(index=False, name=None) if a.limit else T.itertuples(index=False, name=None)) if v is not None])
    r["kind"] = r.kind.map(NAME); r["suburb"] = r.k.map(DIV.set_index("k").DIVISION_NAME.str.title()); r = r.groupby(["suburb", "what", "kind"], as_index=False).cells.sum(); r.to_csv(f"{OUT}/budget{'_test' if a.limit else ''}.csv", index=False)
    t = r.groupby(["what", "kind"]).cells.sum(); A = t["area"].iloc[0]; print((t / A * 100).round(3).to_string()); print("ha", (t / 1e4).round(1).to_string())
    print("net %.3f, from the cells %.3f" % ((t["canopy2025"].iloc[0] - t["canopy2020"].iloc[0]) / A * 100, (t["gained"].sum() - t["lost"].sum()) / A * 100))


def laz_index():
    """{year: {file name: path}} of the ACT laz files."""
    return {y: {os.path.basename(f): f for f in glob.glob(f"{LIDAR}/ACT_LiDAR_{y}/**/*.laz", recursive=True)} for y in (2020, 2025)}


def roof_tile(t):
    import pdal
    H = {}
    for yr, f in ((2020, t["f2020"]), (2025, t["f2025"])):
        f = LAZ[yr][os.path.basename(f)]
        p = pdal.Pipeline(json.dumps({"pipeline": [{"type": "readers.las", "filename": f}, {"type": "filters.range", "limits": "Classification[2:2],Classification[6:6]"},
                                                   {"type": "filters.hag_nn"}, {"type": "filters.range", "limits": "Classification[6:6],HeightAboveGround[2:60]"}]}))
        p.execute(); H[yr] = p.arrays[0]
    x0, y0 = np.floor(np.median(H[2020]["X"]) / 1000) * 1000, np.floor(np.median(H[2020]["Y"]) / 1000) * 1000; n = 2000; A = {}
    for yr, q in H.items():
        c, r = ((q["X"] - x0) / RES).astype(int), ((q["Y"] - y0) / RES).astype(int); ok = (c >= 0) & (c < n) & (r >= 0) & (r < n)
        g = np.full(n * n, -np.inf, np.float32); np.maximum.at(g, r[ok] * n + c[ok], q["HeightAboveGround"][ok].astype(np.float32)); A[yr] = g.reshape(n, n)
    both = np.isfinite(A[2020]) & np.isfinite(A[2025]); core = ndimage.binary_erosion(ndimage.binary_closing(both), np.ones((5, 5))) & both
    lab, k = ndimage.label(ndimage.binary_closing(both)); d = np.where(core, A[2025] - A[2020], np.nan)
    idx = np.arange(1, k + 1); size = np.bincount(lab.ravel(), minlength=k + 1)[1:] * RES * RES
    s = pd.DataFrame(dict(lab=lab[core], d=d[core], top20=A[2020][core], top25=A[2025][core])).groupby("lab").agg(d=("d", "median"), top20=("top20", "max"), top25=("top25", "max"), n=("d", "size"))
    s["area"] = size[s.index.values - 1]; cy, cx = np.array(ndimage.center_of_mass(lab > 0, lab, s.index.values)).reshape(-1, 2).T; s["x"], s["y"] = x0 + cx * RES, y0 + cy * RES; s["tile"] = f"{x0:.0f}_{y0:.0f}"
    return s[(s.area >= 60) & (s.n >= 60)]


def roofs(a):
    T = pd.read_csv(f"{S}/tree_change_objects_20261207/actgov_method/replicate/tiles.csv")
    T = T.sample(frac=1, random_state=4).head(a.n)
    global LAZ
    LAZ = laz_index()
    with ProcessPoolExecutor(a.workers) as ex:
        r = pd.concat(list(ex.map(roof_tile, T.to_dict("records"))))
    import geopandas as gpd
    d = gpd.read_file(f"{S}/act_lidar/act_divisions.gpkg").to_crs(7855)[["geometry"]]; r = r.reset_index(drop=True); j = gpd.sjoin(gpd.GeoDataFrame(r[["d"]], geometry=gpd.points_from_xy(r.x, r.y), crs=7855), d, predicate="within"); r["suburb"] = r.index.isin(j.index); print(len(r), "buildings,", int(r.suburb.sum()), "in the 121 suburbs"); r = r[r.suburb]
    r.to_csv(f"{OUT}/roofs{a.tag}.csv", index=False); ok = r[r.d.abs() < 3]
    print("buildings", len(r), "in", r.tile.nunique(), "tiles; changed by 3 m or more", len(r) - len(ok))
    print("median of building medians %.3f, 5-95 %% %s; per tile %s" % (ok.d.median(), np.percentile(ok.d, [5, 95]).round(3), ok.groupby("tile").d.median().round(3).to_dict()))
    t = ok.top25 - ok.top20; print("highest cell per building: median %.3f, 5-95 %% %s, sd %.2f" % (t.median(), np.percentile(t, [5, 95]).round(2), t[t.abs() < 3].std()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("part"); ap.add_argument("--workers", type=int, default=1); ap.add_argument("--limit", type=int); ap.add_argument("--n", type=int, default=16); ap.add_argument("--tag", default=""); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); globals()[a.part](a)
