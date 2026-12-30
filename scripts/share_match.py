"""Add the one to one match with our crowns (crown_match.py) to a copy of the shared mature trees GeoPackage.

New columns: found_in_ours, found_tree_id, found_area_m2, found_height_m. The other columns, the outlines and the spatial index stay as they are.
Usage: python share_match.py IN.gpkg OUT.gpkg
"""
import shutil, sqlite3, sys
import pandas as pd
SRC, OUT = sys.argv[1:3]; T = "mature_trees_2020"
NEW = (("found_in_ours", "TEXT"), ("found_tree_id", "TEXT"), ("found_area_m2", "REAL"), ("found_height_m", "REAL"))


def never(*a): raise RuntimeError("an outline or an id would change")


g = pd.read_parquet("/scratch/xe2/cb8590/act_lidar/crown_checks/match_theirs.parquet", columns=["crownID", "found", "tree_id", "area_our", "h_our"])
v = lambda x, d=1: None if pd.isna(x) else round(float(x), d)
rows = [(f, None if pd.isna(t) else str(t), v(a), v(h), int(i)) for i, f, t, a, h in g.itertuples(index=False)]
shutil.copyfile(SRC, OUT); c = sqlite3.connect(OUT)
for n, k in (("ST_IsEmpty", 1), ("ST_MinX", 1), ("ST_MaxX", 1), ("ST_MinY", 1), ("ST_MaxY", 1)): c.create_function(n, k, never)      # named in the index triggers
have = {r[1] for r in c.execute(f"pragma table_info({T})")}
for n, t in NEW:
    if n not in have: c.execute(f"alter table {T} add column {n} {t}")
c.execute(f"create temp table m (f, t, a, h, i integer primary key)"); c.executemany("insert into m values (?, ?, ?, ?, ?)", rows)
c.execute(f"update {T} set (found_in_ours, found_tree_id, found_area_m2, found_height_m) = (select f, t, a, h from m where i = mature_crownID)")
c.execute("update gpkg_contents set last_change = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"); c.commit()
print(c.execute(f"select found_in_ours, count(*), count(found_tree_id) from {T} group by 1 order by 2 desc").fetchall(), c.execute("pragma integrity_check").fetchone())
