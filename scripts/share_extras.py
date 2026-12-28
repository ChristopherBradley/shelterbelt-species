"""What goes into the shared folder beside the crowns of crown_share.py.

  suburbs  suburb_canopy_cover_2020_2025.csv: canopy cover of the 121 suburbs as in the ACT Government's 2025 report, from the lidar with the
           report's pairing (1 m cells in 2020, 0.5 m in 2025), and with the same cell size in both years
  species  native or exotic, genus and species added to the crowns of the suburbs GeoPackage (crown_species.py), from the register or from images
  newsize  new crowns under 20 m2 taken out of the new layer of both GeoPackages (they become unclear in crowns_2025), 28 Dec 2026: 8 of 10 new
           crowns of 20 m2 or more were clearly new trees against 16 of 30 smaller ones
           (then 40 of 60 in a new sample of the smaller layer). crown_share.py now has the same limit. OUTDIR = the shared folder
  mature   act_mature_trees_2020_checked_in_2025.gpkg: the ACT Government's mature trees of 2020 in the 121 suburbs, with their state in 2025
Usage: python share_extras.py suburbs|species|newsize|mature OUTDIR
"""
import os, sys
import numpy as np
import pandas as pd
S = "/scratch/xe2/cb8590"; REP = f"{S}/tree_change_objects_20261207/actgov_method/replicate"; SP = f"{S}/act_lidar/crown_species"; CHK = f"{S}/act_lidar/crown_checks"
SRC = f"{S}/act_lidar/crown_share_work"; URBAN = "act_urban_tree_crowns_2020_2025.gpkg"
MATURE = "/g/data/xe2/John/Data/ACTtrees/ACTGOV_Mature_Trees_2020_sppID.gpkg"


def suburbs(out):
    d = pd.read_csv(f"{REP}/replicate_divisions.csv"); t = lambda v: v.str.title().str.replace("'S", "'s")
    o = pd.DataFrame(dict(suburb=t(d.division), district=t(d.district), area_km2=d.km2.round(3), report_2020_pct=d.R20, report_2025_pct=d.P25, report_change_pct=(d.P25 - d.R20),
                          lidar_1m_2020_pct=d.c5_f0_2020_1m, lidar_05m_2025_pct=d.c5_f32_2025_05m, change_1m_then_05m_pct=d.c5_f32_2025_05m - d.c5_f0_2020_1m,
                          lidar_1m_2025_pct=d.c5_f0_2025_1m, change_1m_both_years_pct=d.c5_f0_2025_1m - d.c5_f0_2020_1m,
                          lidar_05m_2020_pct=d.c5_f32_2020_05m, change_05m_both_years_pct=d.c5_f32_2025_05m - d.c5_f32_2020_05m)).round(3).sort_values("suburb")
    w = o.area_km2 / o.area_km2.sum(); a = {c: round(float((o[c] * w).sum()), 2) for c in o.columns[3:]}; print(len(o), "suburbs, area weighted:", a); o.round(2).to_csv(f"{out}/suburb_canopy_cover_2020_2025.csv", index=False)
    print("rows without a report figure", o[["report_2020_pct", "report_2025_pct"]].isna().sum().to_dict()); print(o.head(4).to_string())


def labels():
    """One row per crown and layer: register name, native or exotic, and the image model's species guess. A tree found in both years has one label, from the 2025
    images; crowns of one year have the label of their own year. Register names count when exactly one register tree is at the crown and its leaf habit fits the images."""
    c = pd.read_parquet(f"{SP}/crowns.parquet", columns=["layer", "tree_id", "status", "area_m2", "height_m", "strict", "reg_name", "reg_origin"])
    p = pd.concat([pd.read_parquet(f"{SP}/pred_{y}.parquet").assign(layer=y) for y in (2025, 2020)]); v = pd.concat([pd.read_parquet(f"{SP}/cv_{y}.parquet", columns=["tree_id", "leaf_ok"]).assign(layer=y) for y in (2025, 2020)])
    c = c.merge(p, on=["layer", "tree_id"], how="left").merge(v, on=["layer", "tree_id"], how="left"); n25 = c[(c.layer == 2025) & (c.status == "matched")].set_index("tree_id")
    m = (c.layer == 2020) & (c.status == "matched") & c.tree_id.isin(n25.index); t = c.tree_id[m]
    for k in ("strict", "reg_name", "reg_origin", "p_exotic", "species_pred", "species_prob", "leaf_ok"):
        c.loc[m, k] = n25[k].reindex(t).values
    nm = c.reg_name.astype("string"); named = c.strict.astype(bool) & nm.notna() & ~nm.str.startswith("Unknown").fillna(True); known = named & c.reg_origin.isin(["NATIVE", "EXOTIC"]); fits = known & (c.leaf_ok != 0)
    img = pd.Series(np.select([c.p_exotic >= .8, c.p_exotic <= .2, c.p_exotic.notna()], ["exotic", "native", "unclear"], "unclear"), index=c.index)
    c["register_name"] = nm.where(named); c["origin"] = np.where(fits, c.reg_origin.astype("string").str.lower().fillna(""), img); c["origin_from"] = np.select([fits, known], ["register", "images, register name does not fit"], "images")
    c["species_guess"] = c.species_pred.astype("string"); c["p_exotic"], c["species_prob"] = c.p_exotic.astype(float).round(2), c.species_prob.astype(float).round(2)
    return c[["layer", "tree_id", "status", "area_m2", "height_m", "register_name", "origin", "origin_from", "p_exotic", "species_guess", "species_prob"]]


def _never(g):
    raise RuntimeError("a spatial index trigger ran, although no outline changes")


def species(out):
    import shutil, sqlite3
    c = labels(); c.to_parquet(f"{SP}/labels.parquet"); big = c[c.area_m2 >= 20]
    for y, d in big.groupby("layer"):
        print(y, len(d), "crowns of 20 m2 or more", d.origin.value_counts(normalize=True).round(3).to_dict(), d.origin_from.value_counts().to_dict(), "named", d.register_name.notna().sum())
    f = f"{out}/{URBAN}"; tmp = f"{SP}/{URBAN}"; shutil.copyfile(f, tmp); con = sqlite3.connect(tmp); [con.create_function(k, 1, _never) for k in ("ST_IsEmpty", "ST_MinX", "ST_MaxX", "ST_MinY", "ST_MaxY")]; con.execute("PRAGMA temp_store_directory='%s'" % SP)
    new = dict(register_name="TEXT", origin="TEXT", origin_from="TEXT", p_exotic="REAL", species_guess="TEXT", species_prob="REAL")
    for l, y in (("crowns_2020", 2020), ("crowns_2025", 2025), ("removed_2020_2025", 2020), ("new_2020_2025", 2025)):
        d = c[c.layer == y].drop_duplicates("tree_id"); con.execute("DROP TABLE IF EXISTS temp.lab"); con.execute("CREATE TEMP TABLE lab (tree_id TEXT PRIMARY KEY, " + ", ".join(f"{k} {v}" for k, v in new.items()) + ")")
        con.executemany("INSERT INTO lab VALUES (?,?,?,?,?,?,?)", d[["tree_id", *new]].astype(object).where(d[["tree_id", *new]].notna(), None).itertuples(index=False, name=None)); have = [r[1] for r in con.execute(f"PRAGMA table_info({l})")]
        for k, v in new.items():
            if k not in have: con.execute(f"ALTER TABLE {l} ADD COLUMN {k} {v}")
        n = con.execute(f"UPDATE {l} SET " + ", ".join(f"{k}=lab.{k}" for k in new) + f" FROM temp.lab AS lab WHERE lab.tree_id={l}.tree_id").rowcount; print(l, "labelled", n, "of", con.execute(f"SELECT count(*) FROM {l}").fetchone()[0], flush=True); con.commit()
    con.execute("DROP TABLE temp.lab"); con.close(); import pyogrio
    for l in ("crowns_2020", "crowns_2025", "removed_2020_2025", "new_2020_2025"):
        i, j = pyogrio.read_info(f, layer=l), pyogrio.read_info(tmp, layer=l); assert i["features"] == j["features"], l; assert np.allclose(i["total_bounds"], j["total_bounds"]); print(l, j["features"], list(j["fields"]))
    shutil.move(tmp, f)


def newsize(out):
    import shutil, sqlite3, time, pyogrio
    work = f"{S}/act_lidar/crown_share_work/newsize"; os.makedirs(work, exist_ok=True)
    for name in os.environ.get("FILES", f"{URBAN} act_tree_crowns_2020_2025.gpkg").split():
        f, tmp, t0 = f"{out}/{name}", f"{work}/{name}", time.time(); shutil.copyfile(f, tmp); print(name, "copied", round(time.time() - t0), "s", flush=True)
        con = sqlite3.connect(tmp); [con.create_function(k, 1, _never) for k in ("ST_IsEmpty", "ST_MinX", "ST_MaxX", "ST_MinY", "ST_MaxY")]; con.execute("PRAGMA temp_store_directory='%s'" % work); con.execute("PRAGMA cache_size=-4000000")
        q = lambda t: con.execute(t).fetchone(); s0 = dict(con.execute("SELECT status, count(*) FROM crowns_2025 GROUP BY 1")); n0, small = q("SELECT count(*), sum(area_m2 < 20) FROM new_2020_2025")
        k = con.execute("DELETE FROM new_2020_2025 WHERE area_m2 < 20").rowcount; u = con.execute("UPDATE crowns_2025 SET status = 'unclear' WHERE status = 'new' AND area_m2 < 20").rowcount
        con.execute("UPDATE gpkg_contents SET (min_x, max_x, min_y, max_y) = (SELECT min(minx), max(maxx), min(miny), max(maxy) FROM rtree_new_2020_2025_geom) WHERE table_name = 'new_2020_2025'"); con.commit()
        s1 = dict(con.execute("SELECT status, count(*) FROM crowns_2025 GROUP BY 1")); n1, lo = q("SELECT count(*), min(area_m2) FROM new_2020_2025"); rt = q("SELECT count(*) FROM rtree_new_2020_2025_geom")[0]; fc = q("SELECT feature_count FROM gpkg_ogr_contents WHERE table_name = 'new_2020_2025'")[0]
        lost = q("SELECT count(*) FROM new_2020_2025 n LEFT JOIN (SELECT tree_id FROM crowns_2025 WHERE status = 'new') c ON c.tree_id = n.tree_id WHERE c.tree_id IS NULL")[0]; con.close()
        print(name, dict(new_before=n0, under_20=small, deleted=k, relabelled=u, new_after=n1, smallest=lo, rtree=rt, feature_count=fc, new_without_crown=lost), s0, s1, round(time.time() - t0), "s", flush=True)
        assert k == small == u and n1 == n0 - k == rt == fc == s1["new"] and lo >= 20 and lost == 0 and s1["unclear"] == s0["unclear"] + k and s1["matched"] == s0["matched"]
        for l in ("crowns_2020", "crowns_2025", "removed_2020_2025", "new_2020_2025"):
            i, j = pyogrio.read_info(f, layer=l), pyogrio.read_info(tmp, layer=l); print(l, i["features"], "->", j["features"], np.round(j["total_bounds"], 1), list(j["fields"])); assert list(i["fields"]) == list(j["fields"])
            if l[:3] != "new": assert i["features"] == j["features"] and np.allclose(i["total_bounds"], j["total_bounds"])
        x = pyogrio.read_dataframe(tmp, layer="new_2020_2025", bbox=(690000, 6086000, 692000, 6088000)); y = pyogrio.read_dataframe(f, layer="new_2020_2025", bbox=(690000, 6086000, 692000, 6088000)); y = y[y.area_m2 >= 20]
        print("window through the spatial index", len(x), len(y)); assert set(x.tree_id) == set(y.tree_id) and x.geometry.is_valid.mean() == y.geometry.is_valid.mean()
        os.replace(tmp, f); print(name, "replaced", os.path.getsize(f), flush=True)


def mature(out):
    """The ACT Government's crowns with their id, what happened to them by 2025, and the label of the crown of ours that fits best."""
    import pyogrio
    g = pd.read_parquet(f"{CHK}/urban.parquet"); lab = pd.read_parquet(f"{SP}/labels.parquet"); lab = lab[lab.layer == 2020].drop_duplicates("tree_id").set_index("tree_id")
    for k in ("register_name", "origin", "p_exotic", "species_guess", "species_prob"): g[k] = lab[k].reindex(g.tree_id).values
    print(g.crownID.is_unique, len(g)); r = pd.crosstab(g.origin.fillna("none"), g.fate); print(r, (r.div(r.sum(axis=1), axis=0) * 100).round(2)); b = g[g.origin.isin(["native", "exotic"])]
    print(pd.crosstab([pd.cut(b.h_gov, [8, 12, 16, 20, 60]), b.origin], b.fate, normalize="index").round(4)); nd = b[b.suburb.str.lower() != "denman prospect"]; print("without Denman Prospect", pd.crosstab(nd.origin, nd.fate, normalize="index").round(4)); print("growth of standing", b[b.fate == "standing"].groupby("origin").dtop.describe().round(2))
    m = pyogrio.read_dataframe(MATURE, columns=["crownID"]); m = m[m.crownID.isin(g.crownID)]; d = m.merge(g.drop_duplicates("crownID")[["crownID", "suburb", "district", "fate", "canopy2020", "canopy2025", "top2020", "top2025", "tree_id", "match", "register_name", "origin", "p_exotic", "species_guess", "species_prob"]], on="crownID")
    for a in ("top2020", "top2025"): d[a] = d[a].round(2)
    d["height_change_m"] = (d.top2025 - d.top2020).where(d.fate == "standing").round(2); d["canopy_2025_pct"] = (d.canopy2025 * (100 if d.canopy2025.max() <= 1.01 else 1)).round(0)
    d = d.rename(columns=dict(crownID="mature_crownID", fate="state_2025", top2020="height_2020_m", top2025="height_2025_m", tree_id="our_tree_id", match="our_match")).drop(columns=["canopy2020", "canopy2025"])
    d = d[["mature_crownID", "state_2025", "canopy_2025_pct", "height_2020_m", "height_2025_m", "height_change_m", "origin", "p_exotic", "register_name", "species_guess", "species_prob", "our_tree_id", "our_match", "suburb", "district", "geometry"]]; f = f"{out}/act_mature_trees_2020_checked_in_2025.gpkg"
    if os.path.exists(f): os.remove(f)
    pyogrio.write_dataframe(d.to_crs(7855), f, layer="mature_trees_2020"); print(len(d), "written", os.path.getsize(f) // 10**6, "MB")
    c = pd.read_parquet(f"{SP}/crowns.parquet", columns=["layer", "tree_id", "status", "area_m2", "height_m"]); z = lambda y: c[(c.layer == y) & (c.area_m2 >= 100) & (c.height_m > 8)]; a, b = z(2020), z(2025); print("our crowns of that size", len(a), len(b), "both", b.tree_id.isin(a.tree_id).sum(), "reached it since 2020", (~b.tree_id.isin(a.tree_id)).sum())


if __name__ == "__main__":
    globals()[sys.argv[1]](sys.argv[2])
