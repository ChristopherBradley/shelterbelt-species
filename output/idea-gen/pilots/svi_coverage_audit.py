#!/usr/bin/env python3
"""Reduced Idea 12: open street-level imagery (KartaView) coverage of woody patches in the pilot boxes (lower bound; no Mapillary token).
Queries KartaView nearby-photos on a grid (radius 2000 m), dedups photos, computes distance from every patch footprint to the
nearest photo, and reports cumulative coverage at 25/50/100/200 m by box and category_name."""
import sys, os, time, json, requests, numpy as np, pandas as pd, geopandas as gpd, pyproj
from shapely.geometry import Point
from scipy.spatial import cKDTree
t0=time.time(); log=lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
labels, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
g = gpd.read_parquet(labels)
BOXES = {"A": (1470060, 1490070, -3938620, -3918610), "B": (1536280, 1567810, -3940870, -3911430)}
to4326 = pyproj.Transformer.from_crs(3577, 4326, always_xy=True)
photos = {}
for b, (x0, x1, y0, y1) in BOXES.items():
    xs = np.arange(x0 + 1500, x1, 3000); ys = np.arange(y0 + 1500, y1, 3000); n0 = len(photos)
    for x in xs:
        for y in ys:
            lon, lat = to4326.transform(x, y)
            for page in range(1, 6):
                try:
                    r = requests.post("https://api.openstreetcam.org/1.0/list/nearby-photos/", data={"lat": lat, "lng": lon, "radius": 2000, "page": page, "ipp": 1000}, timeout=60)
                    items = r.json().get("currentPageItems", [])
                except Exception as e:
                    items = []
                for it in items:
                    photos[it["id"]] = (float(it["lng"]), float(it["lat"]), it.get("date_added") or it.get("shot_date"), it.get("sequence_id"))
                if len(items) < 1000: break
    log(f"box {b}: grid {len(xs)}x{len(ys)} → {len(photos)-n0} new photos (total {len(photos)})")
ph = pd.DataFrame([dict(id=k, lon=v[0], lat=v[1], date=v[2], seq=v[3]) for k, v in photos.items()])
ph.to_csv(os.path.join(out, "kartaview_photos_pilot_boxes.csv"), index=False)
if len(ph) == 0:
    json.dump({"n_photos": 0}, open(os.path.join(out, "svi_coverage.json"), "w")); log("no photos"); sys.exit(0)
pg = gpd.GeoDataFrame(ph, geometry=gpd.points_from_xy(ph.lon, ph.lat), crs=4326).to_crs(3577)
tree = cKDTree(np.c_[pg.geometry.x, pg.geometry.y])
d, _ = tree.query(np.c_[g.cxm, g.cym], k=1)
# footprint-edge distance ≈ centroid distance − half width (never below 0)
g["svi_dist_m"] = np.clip(d - g.width_px * 5, 0, None)
res = {"n_photos": int(len(ph)), "n_sequences": int(ph.seq.nunique()), "n_patches": int(len(g)), "by_box": {}, "by_category": {}}
for r in [25, 50, 100, 200]:
    res[f"frac_within_{r}m"] = float((g.svi_dist_m <= r).mean())
for b, s in g.groupby("box"): res["by_box"][b] = {f"within_{r}m": float((s.svi_dist_m <= r).mean()) for r in [25, 50, 100, 200]} | {"n": int(len(s))}
for c, s in g.groupby("category_name"): res["by_category"][c] = {f"within_{r}m": float((s.svi_dist_m <= r).mean()) for r in [25, 50, 100, 200]} | {"n": int(len(s))}
roads = g[g.category_name == "Trees next to Roads"]
res["viability"] = {"all_within_50m": float((g.svi_dist_m <= 50).mean()), "roads_within_50m": float((roads.svi_dist_m <= 50).mean()) if len(roads) else None,
                    "viable_preregistered": bool((g.svi_dist_m <= 50).mean() >= 0.05 or (len(roads) and (roads.svi_dist_m <= 50).mean() >= 0.25))}
json.dump(res, open(os.path.join(out, "svi_coverage.json"), "w"), indent=2)
g[["pid", "box", "category_name", "width_px", "svi_dist_m"]].to_csv(os.path.join(out, "svi_distance_per_patch.csv"), index=False)
log(json.dumps({k: v for k, v in res.items() if k not in ("by_category",)}, indent=1)); log("by_category:", {k: round(v["within_50m"], 3) for k, v in res["by_category"].items()})
