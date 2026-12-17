#!/usr/bin/env python3
"""Shared label engine (pilot): assign provisional species-group labels with provenance to shelterbelt patches
in one tile, from open sources. Writes a GeoParquet (EPSG:3577) with one row per patch in the pilot boxes.

Sources:
  ABARES Australia's plantations 2020-21 (Softwood -> pine; Hardwood -> euc_plantation)   [provenance ABARES]
  NSW SVTM Extant PCT feature layer (REST query per box)                                  [provenance SVTM]
  ALA occurrence records for Pinus / Eucalyptus / Acacia (WKT filter per box)              [provenance ALA]
Label rules are deliberately conservative; everything else is 'unlabelled'.
"""
import os, sys, json, time, re, urllib.parse
import numpy as np, pandas as pd, geopandas as gpd, requests
from shapely.geometry import box as sbox, shape, Point

TILE = sys.argv[1] if len(sys.argv) > 1 else "lat_34_lon_148"
YEAR = "2025"
OUT = "/g/data/xe2/cb8590/shelterbelt_species/data/labels"
BOXES3577 = {"A": (1470060, 1490070, -3938620, -3918610), "B": (1536280, 1567810, -3940870, -3911430)}
IDX = f"/g/data/xe2/cb8590/shelterbelt_outputs/barra_trees_s4_ag_noxy_df_4326_{YEAR}/indices"
ABARES = "/g/data/xe2/cb8590/shelterbelt_species/data/raw/abares_plantations/Australia's plantations 2020_21/Plantations_2020_21.shp"
SVTM = "https://mapprod3.environment.nsw.gov.au/arcgis/rest/services/VIS/SVTM_NSW_Extant_PCT/MapServer/3/query"
ALA = "https://biocache-ws.ala.org.au/ws/occurrences/search"
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)

# ---- patches (centrelines carry all attributes) ----
g = gpd.read_file(f"{IDX}/{TILE}_centrelines.gpkg").to_crs(3577)
g["tile"] = g["tile"].astype(str)
g["pid"] = TILE + ":" + g["tile"] + ":" + g["label"].astype(int).astype(str)
g["cxm"] = g.geometry.centroid.x; g["cym"] = g.geometry.centroid.y
sel = np.zeros(len(g), bool); g["box"] = ""
for b, (x0, x1, y0, y1) in BOXES3577.items():
    m = (g.cxm >= x0) & (g.cxm < x1) & (g.cym >= y0) & (g.cym < y1); sel |= m; g.loc[m, "box"] = b
g = g[sel].copy().reset_index(drop=True)
log(f"patches in boxes: {len(g)}  by box: {g.box.value_counts().to_dict()}")
# patch footprint proxy: buffer the centreline by half the skeleton width (metres = px*10) — the raster patch is not stored as vector
g["halfw_m"] = (g["skeleton_width"].clip(lower=1) * 10 / 2).astype(float)
g["foot"] = g.geometry.buffer(g["halfw_m"], cap_style=2)

# ---- ABARES plantations ----
ab = gpd.read_file(ABARES).to_crs(3577)
ab = ab[ab.intersects(sbox(*[min(v[0] for v in BOXES3577.values()), min(v[2] for v in BOXES3577.values()),
                             max(v[1] for v in BOXES3577.values()), max(v[3] for v in BOXES3577.values())]))]
soft = ab[ab.PLANT_TYPE == "Softwood"].unary_union
hard = ab[ab.PLANT_TYPE == "Hardwood"].unary_union
foot = gpd.GeoSeries(g["foot"], crs=3577)
def frac_in(geoms, poly):
    if poly is None or poly.is_empty: return np.zeros(len(geoms))
    inter = geoms.intersection(poly).area; return (inter / geoms.area.replace(0, np.nan)).fillna(0).values
g["abares_soft_frac"] = frac_in(foot, soft)
g["abares_hard_frac"] = frac_in(foot, hard)
g["dist_soft_m"] = foot.distance(soft) if soft is not None and not soft.is_empty else np.inf
# interior vs edge: distance of centroid from softwood polygon boundary (negative = inside)
if soft is not None and not soft.is_empty:
    inside = gpd.GeoSeries([Point(x, y) for x, y in zip(g.cxm, g.cym)], crs=3577).within(soft).values
    dist_b = gpd.GeoSeries([Point(x, y) for x, y in zip(g.cxm, g.cym)], crs=3577).distance(soft.boundary).values
    g["soft_depth_m"] = np.where(inside, dist_b, -dist_b)  # +ve inside, -ve outside
else:
    g["soft_depth_m"] = -np.inf
log(f"ABARES: soft_frac>=0.7: {(g.abares_soft_frac>=0.7).sum()}, 0.1-0.7: {((g.abares_soft_frac>=0.1)&(g.abares_soft_frac<0.7)).sum()}, adjacent(<50m, frac<0.1): {((g.dist_soft_m<50)&(g.abares_soft_frac<0.1)).sum()}, hard_frac>=0.5: {(g.abares_hard_frac>=0.5).sum()}")

# ---- SVTM PCT polygons per box (paginated REST query, EPSG:3577 in -> geojson 4326 out) ----
svtm_frames = []
for b, (x0, x1, y0, y1) in BOXES3577.items():
    n = 0
    xs = np.linspace(x0, x1, 4); ys = np.linspace(y0, y1, 4)
    for i in range(3):
        for k in range(3):
            env = gpd.GeoSeries([sbox(xs[i], ys[k], xs[i+1], ys[k+1])], crs=3577).to_crs(4326).total_bounds
            off = 0
            while True:
                p = {"where": "1=1", "geometry": json.dumps({"xmin": env[0], "ymin": env[1], "xmax": env[2], "ymax": env[3], "spatialReference": {"wkid": 4326}}),
                     "geometryType": "esriGeometryEnvelope", "inSR": 4326, "spatialRel": "esriSpatialRelIntersects",
                     "outFields": "PCTID,PCTName,vegClass,vegForm", "returnGeometry": "true", "outSR": 4326,
                     "resultOffset": off, "resultRecordCount": 1000, "f": "geojson"}
                fc = None
                for attempt in range(3):
                    try:
                        r = requests.get(SVTM, params=p, timeout=120); r.raise_for_status(); fc = r.json(); break
                    except Exception as e:
                        time.sleep(3)
                if fc is None:
                    log(f"SVTM box {b} sub {i}{k} offset {off} failed after retries"); break
                feats = fc.get("features", [])
                if not feats: break
                svtm_frames.append(gpd.GeoDataFrame.from_features(feats, crs=4326).assign(box=b)); n += len(feats); off += len(feats)
                if not fc.get("properties", {}).get("exceededTransferLimit", False) and len(feats) < 1000: break
    log(f"SVTM box {b}: {n} polygons (with duplicates across sub-envelopes)")
if svtm_frames:
    sv = pd.concat(svtm_frames, ignore_index=True); sv = gpd.GeoDataFrame(sv, geometry="geometry", crs=4326).to_crs(3577)
    sv = sv[sv.PCTID.fillna(0).astype(int) > 0]; sv["_wkb"] = sv.geometry.to_wkb(); sv = sv.drop_duplicates(["PCTID", "_wkb"]).drop(columns="_wkb")
    sv.to_parquet(f"{OUT}/svtm_pilot_boxes.parquet")
    nm = sv.PCTName.fillna("").str.lower()
    sv["svtm_group"] = np.select([
        nm.str.contains(r"acacia|wattle|blackwood"), 
        nm.str.contains(r"eucalypt|gum|box|stringybark|peppermint|ironbark|ash|bloodwood|mallee|woodland|forest|apple"),
        nm.str.contains(r"casuarina|she-oak|sheoak|callitris|cypress|pine|rainforest|grassland|wetland|swamp|heath|shrubland|rock|riparian|sedge")],
        ["acacia_named", "eucalypt_community", "other_community"], default="unknown_community")
    log("SVTM groups:", sv.svtm_group.value_counts().to_dict())
    # dominant PCT under each patch footprint (largest intersection area)
    j = gpd.overlay(gpd.GeoDataFrame({"pid": g.pid}, geometry=foot.values, crs=3577), sv[["PCTID", "PCTName", "svtm_group", "geometry"]], how="intersection", keep_geom_type=False)
    j["a"] = j.area; j = j.sort_values("a", ascending=False).drop_duplicates("pid")
    g = g.merge(j[["pid", "PCTID", "PCTName", "svtm_group"]], on="pid", how="left")
    log("patches with SVTM PCT:", g.PCTID.notna().sum(), g.svtm_group.value_counts().to_dict())
else:
    g["PCTID"] = np.nan; g["PCTName"] = None; g["svtm_group"] = None

# ---- ALA occurrences per box ----
recs = []
for b, (x0, x1, y0, y1) in BOXES3577.items():
    env = gpd.GeoSeries([sbox(x0, y0, x1, y1)], crs=3577).to_crs(4326).total_bounds
    wkt = f"POLYGON(({env[0]} {env[1]},{env[2]} {env[1]},{env[2]} {env[3]},{env[0]} {env[3]},{env[0]} {env[1]}))"
    for taxon in ["Pinus", "Eucalyptus", "Acacia"]:
        occ_all, start = [], 0
        while True:
            try:
                r = requests.get(ALA, params={"q": f'genus:"{taxon}"', "wkt": wkt, "fq": "year:[2005 TO 2026]", "pageSize": 1000, "startIndex": start}, timeout=120)
                if r.status_code != 200: log(f"ALA {taxon} box {b} HTTP {r.status_code}: {r.text[:150]}"); break
                js = r.json(); occ = js.get("occurrences", []); occ_all += occ; start += len(occ)
                if len(occ) < 1000 or start >= js.get("totalRecords", 0): break
            except Exception as e:
                log(f"ALA {taxon} box {b} failed: {e}"); break
        for o in occ_all:
            if o.get("decimalLatitude") is None: continue
            recs.append({"genus": taxon, "box": b, "lat": o["decimalLatitude"], "lon": o["decimalLongitude"], "sci": o.get("scientificName"),
                         "year": o.get("year"), "unc_m": o.get("coordinateUncertaintyInMeters")})
        log(f"ALA {taxon} box {b}: {len(occ_all)}")
ala = pd.DataFrame(recs)
if len(ala):
    ala = gpd.GeoDataFrame(ala, geometry=gpd.points_from_xy(ala.lon, ala.lat), crs=4326).to_crs(3577)
    ala = ala[(ala.unc_m.fillna(0) <= 100)]
    ala.to_parquet(f"{OUT}/ala_pilot_boxes.parquet")
    for taxon in ["Pinus", "Eucalyptus", "Acacia"]:
        pts = ala[ala.genus == taxon]
        if len(pts) == 0: g[f"ala_{taxon.lower()}_n30"] = 0; continue
        jj = gpd.sjoin(gpd.GeoDataFrame({"pid": g.pid}, geometry=foot.buffer(30).values, crs=3577), pts[["geometry"]], how="inner", predicate="intersects")
        cnt = jj.groupby("pid").size(); g[f"ala_{taxon.lower()}_n30"] = g.pid.map(cnt).fillna(0).astype(int)
    log("ALA hits per genus (patches with >=1 within 30 m):", {t: int((g[f'ala_{t}_n30']>0).sum()) for t in ['pinus','eucalyptus','acacia']})
else:
    for t in ['pinus','eucalyptus','acacia']: g[f"ala_{t}_n30"] = 0

# ---- label rules (provisional, conservative) ----
lab = np.full(len(g), "unlabelled", dtype=object); prov = np.full(len(g), "", dtype=object); conf = np.zeros(len(g))
def setl(m, l, p, c):
    m = m & (lab == "unlabelled"); lab[m] = l; prov[m] = p; conf[m] = c
setl((g.abares_soft_frac >= 0.7).values, "pine", "ABARES_soft_interior", 0.95)
setl(((g.abares_soft_frac >= 0.1) & (g.abares_soft_frac < 0.7)).values, "pine", "ABARES_soft_edge", 0.75)
setl((g.abares_hard_frac >= 0.5).values, "eucalypt", "ABARES_hard_plantation", 0.8)
far = (g.dist_soft_m > 200).values
setl((g.svtm_group.eq("acacia_named")).values & far, "mixed", "SVTM_acacia_PCT", 0.5)
setl((g.svtm_group.eq("eucalypt_community")).values & far & (g.ala_pinus_n30 == 0).values, "eucalypt", "SVTM_eucalypt_PCT", 0.6)
setl((g.svtm_group.eq("other_community")).values & far, "other", "SVTM_other_PCT", 0.5)
setl(((g.ala_pinus_n30 >= 2) & (g.ala_eucalyptus_n30 == 0)).values, "pine", "ALA_pinus", 0.5)
setl(((g.ala_acacia_n30 >= 2) & (g.ala_eucalyptus_n30 >= 1)).values, "mixed", "ALA_acacia+euc", 0.45)
setl(((g.ala_eucalyptus_n30 >= 3) & (g.ala_pinus_n30 == 0) & (g.ala_acacia_n30 == 0)).values, "eucalypt", "ALA_eucalyptus", 0.45)
g["label_cls"] = lab; g["provenance"] = prov; g["label_conf"] = conf
g["adjacent_pine_candidate"] = ((g.dist_soft_m < 50) & (g.abares_soft_frac < 0.1)).values
g["width_px"] = g["skeleton_width"].astype(float)
g["width_bin"] = pd.cut(g.width_px, [0, 2, 3, 5, 10, 1e9], labels=["<=2px", "2-3px", "3-5px", "5-10px", ">10px"]).astype(str)
log("LABELS:", g.label_cls.value_counts().to_dict()); log("PROVENANCE:", g.provenance.value_counts().to_dict())
log("labels by box:", pd.crosstab(g.box, g.label_cls).to_dict())
log("labels by width bin:", pd.crosstab(g.width_bin, g.label_cls).to_dict())
keep = ["pid", "tile", "label", "box", "category_id", "category_name", "area", "perimeter", "ellipse_length", "ellipse_width", "orientation_degrees",
        "skeleton_width", "skeleton_length", "width_px", "width_bin", "cxm", "cym", "abares_soft_frac", "abares_hard_frac", "dist_soft_m", "soft_depth_m",
        "PCTID", "PCTName", "svtm_group", "ala_pinus_n30", "ala_eucalyptus_n30", "ala_acacia_n30", "label_cls", "provenance", "label_conf", "adjacent_pine_candidate"]
out = gpd.GeoDataFrame(g[keep], geometry=foot.values, crs=3577)
out.to_parquet(f"{OUT}/labels_{TILE}_pilot.parquet"); out.drop(columns="geometry").to_csv(f"{OUT}/labels_{TILE}_pilot.csv", index=False)
log("wrote", f"{OUT}/labels_{TILE}_pilot.parquet", len(out))
