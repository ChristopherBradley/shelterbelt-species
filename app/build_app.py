"""One self-contained HTML page of the removed and new tree crowns in the 121 ACT suburbs over ACTmapi aerial photos.

Leaflet (1.9.4, BSD-2) and the crowns are written into the page, so it opens with a double click; only the photos need internet.
The page holds products of the 2025 ACT lidar, which is not public: share the file, never host it.

Usage: python build_app.py urban.gpkg leaflet_dir out.html
"""
import base64, json, os, sys
import geopandas as gpd
import numpy as np
import pyogrio
import shapely

gpkg, leaf, out = sys.argv[1:4]
here = os.path.dirname(os.path.abspath(__file__))
X0, Y0 = 657000, 6022000
div = gpd.read_file("/scratch/xe2/cb8590/act_lidar/act_divisions.gpkg").to_crs(7855)
div["name"] = div.DIVISION_NAME.str.title().str.replace("'S ", "'s ")
sub = {n: i for i, n in enumerate(div.name)}
tiles = {}


def varint(buf, v):
    while v > 127:
        buf.append(v & 127 | 128); v >>= 7
    buf.append(v)


def encode(d, pct):
    b, px, py = bytearray(), 0, 0
    d = d.assign(q=(d.centroid.x // 500) * 1e6 + d.centroid.y // 500).sort_values("q")
    for r in d.itertuples():
        e, n, t = r.tree_id.split("_")
        k = tiles.setdefault(f"{e}_{n}", len(tiles))
        rings = [np.round((shapely.get_coordinates(p.exterior)[:-1] - (X0, Y0)) * 2).astype(int) for p in shapely.get_parts(r.geometry)]
        for v in (round(r.height_m * 10), round(r.area_m2 * 10), sub[r.suburb], int(getattr(r, pct)), k, int(t), len(rings)):
            varint(b, int(v))
        for q in rings:
            varint(b, len(q))
            for x, y in q.tolist():
                for v in (x - px, y - py):
                    varint(b, 2 * v if v >= 0 else -2 * v - 1)
                px, py = x, y
    return base64.b64encode(bytes(b)).decode()


R = pyogrio.read_dataframe(gpkg, layer="removed_2020_2025"); N = pyogrio.read_dataframe(gpkg, layer="new_2020_2025")
cnt = {k: {} for k in ("matched", "unclear")}
for y in (2020, 2025):
    c = pyogrio.read_dataframe(gpkg, sql=f"SELECT suburb, status, count(*) AS n FROM crowns_{y} GROUP BY suburb, status", read_geometry=False)
    for r in c.itertuples():
        if r.status == "unclear" or (r.status == "matched" and y == 2020):
            cnt[r.status][r.suburb] = cnt[r.status].get(r.suburb, 0) + r.n
subs = []
for r in div.itertuples():
    g = r.geometry.simplify(3)
    subs.append(dict(name=r.name, box=[round(v) for v in r.geometry.bounds],
                     rings=[np.round(shapely.get_coordinates(p.exterior)).astype(int).ravel().tolist() for p in shapely.get_parts(g)],
                     n=[int(cnt["matched"].get(r.name, 0)), int((R.suburb == r.name).sum()), int((N.suburb == r.name).sum()), int(cnt["unclear"].get(r.name, 0))]))
data = dict(x0=X0, y0=Y0, removed=encode(R, "canopy_2025_pct"), new=encode(N, "canopy_2020_pct"), suburbs=subs,
            total=np.sum([s["n"] for s in subs], axis=0).tolist(), box=[round(v) for v in div.total_bounds])
data["tiles"] = list(tiles)
h = open(f"{here}/template.html").read()
for k, v in (("/*LEAFLET_CSS*/", open(f"{leaf}/leaflet.css").read()), ("/*LEAFLET_JS*/", open(f"{leaf}/leaflet.js").read().replace("//# sourceMappingURL=leaflet.js.map", "")),
             ("/*DATA*/null", json.dumps(data, separators=(",", ":")))):
    h = h.replace(k, v, 1)
open(out, "w").write(h)
print("Saved:", out, f"{os.path.getsize(out) / 1e6:.1f} MB", len(R), "removed", len(N), "new; both, removed, new, unclear:", data["total"])
