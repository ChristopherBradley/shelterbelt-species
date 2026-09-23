"""prompt5 Stages 1, 3b and 3 (merge) — build the per-crown database from the per-tile outputs.

Merges $P5_WORK/tiles/crowns_<tile>.parquet (from p5_canopy) for the tiles named, attaches:
  geometry + register label (sppID layer; single-species polygons only), register sub_type,
  vegetation-map context at the centroid (ACT Vegetation Map 2023), PlanetScope order-region
  membership (FOOTPRINTS only - no PlanetScope value is read), 1 km block, polygon isolation,
and derives: split-half noise per metric and tile, z-scores, the relative foliage ratio R, the
loss and gain composites, segmentation QA, presence in 2025, and the candidate flags of
PROTOCOL_EUC_SAMPLE.md sections 6-7 (as amended). Writes output/euc_sample/euc_canopy.gpkg (all
crowns, layer `crowns`), a Parquet mirror, and a per-tile noise table.

The genus model (p5_genus) and species prediction write their own columns later; `candidate`
here is the LiDAR/context part only, `candidate_final` is set after genus.

Usage: python -m treespec.p5_db --tiles-file tier1_tiles.csv [--expect-all]
"""
import argparse, glob, os, time
import numpy as np, pandas as pd

WORK = os.environ.get("P5_WORK", "/scratch/xe2/jb5097/tree-species-full-nora/euc_sample")
OUT = "output/euc_sample"
CROWNS = "/g/data/xe2/John/Data/ACTtrees/ACTGOV_Mature_Trees_2020_sppID.gpkg"
CROWNS_DIR = "/scratch/xe2/cb8590/tree-species-full-nora/crowns"
VEGMAP = "data/external/act_vegmap_2023/ACTGOV_Vegetation_Map_2023.gpkg"
GRASSY = {"Woodland", "Grassland", "Other derived"}
OPEN_TYPES = {"OPEN SPACE TREE", "RESERVE TREE"}
# change metrics whose split halves exist, and the sign that makes "loss" negative
NOISE = {"laie": +1, "cover": +1, "upper_share": +1, "hl_ratio": +1, "vox_loss": -1, "vox_upper_loss": -1, "vox_gain": +1}


def rmad(v):
    v = v[np.isfinite(v)]
    return 1.4826 * np.median(np.abs(v - np.median(v))) if v.size else np.nan


def ps_footprints():
    """Order-region footprints: the extent of each order's clipped scene grid (the allcrown raster
    shares that grid). Approximate as bounding boxes; METHODS records this."""
    import rasterio, geopandas as gpd
    from shapely.geometry import box
    rows = []
    for d in ("/scratch/xe2/jb5097/tree-species-full-nora/crowns", "/scratch/xe2/cb8590/tree-species-full-nora/crowns"):
        for f in glob.glob(f"{d}/allcrowns_*.tif"):
            site, order = os.path.basename(f)[10:-4].split("_", 1)
            with rasterio.open(f) as r:
                g = gpd.GeoSeries([box(*r.bounds)], crs=r.crs).to_crs(7855).iloc[0]
            rows.append(dict(site=site, order=order, geometry=g))
    fp = gpd.GeoDataFrame(rows, crs=7855).drop_duplicates(["site", "order"])
    return fp.dissolve(by="site").reset_index()[["site", "geometry"]]


def main_seg(a):
    """Amendments 2-3: crowns re-segmented from the vegetation CHMs (tiles_seg/, segs/)."""
    import geopandas as gpd
    tiles = pd.read_csv(a.tiles_file).tile.tolist()
    have = [t for t in tiles if os.path.exists(f"{WORK}/tiles_seg/crowns_{t}.parquet") and os.path.exists(f"{WORK}/segs/segs_{t}.gpkg")]
    missing = sorted(set(tiles) - set(have))
    if missing and a.expect_all:
        raise SystemExit(f"ABORT: {len(missing)} tiles missing: {missing[:10]}...")
    print(f"merging {len(have)} of {len(tiles)} tiles; missing {len(missing)}")
    m = pd.concat([pd.read_parquet(f"{WORK}/tiles_seg/crowns_{t}.parquet") for t in have], ignore_index=True)
    g = pd.concat([gpd.read_file(f"{WORK}/segs/segs_{t}.gpkg") for t in have], ignore_index=True)
    g = g.drop(columns=[c for c in ("tile",) if c in g])
    d = gpd.GeoDataFrame(m.merge(g, on="crownID", how="left"), geometry="geometry", crs=7855)
    d["species_register"] = np.where(d.n_sp.eq(1) & (d.label_overlap_frac >= 0.3), d.sp_list, None)
    d["genus_register"] = d.species_register.astype(str).str.split("_").str[0].where(d.species_register.notna())
    attrs = pd.read_csv(f"{CROWNS_DIR}/singles_2020_attrs.csv", usecols=["crownID", "lab"]).rename(columns={"crownID": "crownID_2020"})
    reg = pd.read_csv(f"{CROWNS_DIR}/singles_2020_register.csv", usecols=["lab", "sub_type"])
    d = d.merge(attrs.merge(reg, on="lab", how="left")[["crownID_2020", "sub_type"]].drop_duplicates("crownID_2020"), on="crownID_2020", how="left")
    cen = d.geometry.centroid
    d["cx"], d["cy"] = cen.x, cen.y
    veg = gpd.read_file(VEGMAP)[["grassyStructure", "vegCommunity", "tecACT", "treesp1", "treesp2", "treesp3",
                                  "class", "formation", "structure", "canopyCover", "geometry"]]
    j = gpd.sjoin(gpd.GeoDataFrame({"crownID": d.crownID}, geometry=cen, crs=7855), veg, how="left",
                  predicate="within").drop_duplicates("crownID").drop(columns=["index_right", "geometry"])
    j = j.rename(columns={"class": "veg_class", "canopyCover": "veg_canopyCover", "structure": "veg_structure", "formation": "veg_formation"})
    d = d.merge(j, on="crownID", how="left")
    fp = ps_footprints()
    for _, r in fp.iterrows():
        d[f"ps_{r.site}"] = cen.within(r.geometry).values
    d["ps_any"] = d[[f"ps_{s}" for s in fp.site]].any(axis=1)
    d["block_1km"] = d.tile
    ok = d.p95_2020.ge(8) & d.n_canopy_2020.ge(200)
    noise_rows = []
    for mname, sign in NOISE.items():
        dcol = mname if mname.startswith("vox") else f"d_{mname}"
        a_, b_ = (f"{dcol}_h0", f"{dcol}_h1")
        if a_ not in d:
            continue
        sig = (d[a_] - d[b_]).where(ok).groupby(d.tile).transform(lambda v: rmad(v.values) / 2.0)
        med = d[dcol].where(ok).groupby(d.tile).transform("median")
        d[f"sigma_{mname}"] = sig
        d[f"z_{mname}"] = sign * (d[dcol] - med) / sig
        for t, s_ in sig.groupby(d.tile).first().items():
            noise_rows.append(dict(tile=t, metric=mname, sigma=s_, n=int(ok[d.tile == t].sum())))
    d["rel_laie_ratio"] = d.r_laie / d.r_laie.where(ok).groupby(d.tile).transform("median")
    # ---- Amendment 4: view geometry. Correlate each loss z with the change in mean |scan angle|
    # among provisional candidates; residualise within tile where |rho| >= 0.10.
    import json
    from scipy.stats import spearmanr
    d["d_scan"] = d.scan_2025 - d.scan_2020
    prov = d.large & d.alone & d.ps_any & d.edge_trunc.eq(False)
    scan_log = {}
    for z in ("z_laie", "z_upper_share", "z_vox_loss"):
        m = prov & d[z].notna() & d.d_scan.notna()
        rho = float(spearmanr(d.loc[m, z], d.loc[m, "d_scan"]).statistic) if m.sum() > 30 else float("nan")
        d[f"{z}_raw"] = d[z]
        applied = bool(np.isfinite(rho) and abs(rho) >= 0.10)
        if applied:
            def resid(g):
                gg = g.dropna(subset=[z, "d_scan"])
                if len(gg) < 10 or gg.d_scan.std() == 0:
                    return g[z]
                b = np.polyfit(gg.d_scan, gg[z], 1)
                return g[z] - (b[0] * g.d_scan + b[1]) + gg[z].median()
            d[z] = d.groupby("tile", group_keys=False)[[z, "d_scan"]].apply(resid)
        scan_log[z] = dict(rho_vs_dscan=rho, residualised=applied, n=int(m.sum()))
    json.dump(scan_log, open(f"{OUT}/scan_angle_check.json", "w"), indent=1)
    print("scan-angle check (Amendment 4):", scan_log)
    d["loss_composite"] = d[["z_laie", "z_upper_share", "z_vox_loss"]].mean(axis=1)
    d["n_loss_families_2sd"] = (d[["z_laie", "z_upper_share", "z_vox_loss"]] <= -2).sum(axis=1)
    zg = lambda c: (d[c] - d[c].where(ok).groupby(d.tile).transform("median")) / d[c].where(ok).groupby(d.tile).transform(lambda v: rmad(v.values))
    d["gain_composite"] = pd.concat([d["z_vox_gain"], zg("d_chm_area"), zg("d_p95")], axis=1).mean(axis=1)
    d["present_2025"] = d.rpp_2025.ge(1.2) & d.p95_2025.ge(3) & d.n_canopy_2025.ge(100)
    d["excluded"] = d.edge_trunc | d.bld_dist_2025.lt(5) | d.hard_surface_2025 | d.n_canopy_2020.lt(300) | d.merged | d.multi_tree_suspect
    euc_comm = d.treesp1.astype(str).str.startswith("Eucalyptus")
    nonEuc_label = d.genus_register.notna() & d.genus_register.ne("Eucalyptus")
    d["pool"] = np.where(d.genus_register.eq("Eucalyptus") & d.sub_type.isin(OPEN_TYPES), "U",
                np.where(euc_comm & ~nonEuc_label, "W",
                np.where(d.genus_register.isna() & d.sub_type.isna(), "P", "")))
    d["genus_basis"] = np.where(d.pool.eq("U"), "register", np.where(d.pool.eq("W"), "community prior (treesp1 Eucalyptus)",
                       np.where(d.pool.eq("P"), "UNVERIFIED (chip check)", "")))
    d["candidate"] = d.pool.ne("") & d.large & d.alone & ~d.excluded & d.ps_any
    d["candidate_final"] = d.candidate
    d["species_prior"] = d[["treesp1", "treesp2", "treesp3"]].astype(str).agg(
        lambda r: "; ".join(v for v in r if v and v not in ("None", "nan")), axis=1)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(noise_rows).to_csv(f"{OUT}/noise_by_tile.csv", index=False)
    if os.path.exists(f"{OUT}/euc_canopy.gpkg"):
        # keep the superseded polygon-layer pass once; never overwrite that archive on a re-run
        arch = f"{OUT}/euc_canopy_polygonlayer_tier1.gpkg"
        dest = arch if not os.path.exists(arch) else f"{OUT}/euc_canopy_before_{time.strftime('%Y%m%d_%H%M')}.gpkg"
        os.replace(f"{OUT}/euc_canopy.gpkg", dest)
    d.to_parquet(f"{OUT}/euc_canopy.parquet", index=False)
    d.to_file(f"{OUT}/euc_canopy.gpkg", layer="crowns", driver="GPKG")
    att = [("re-segmented crowns (>= 8 m) on processed tiles", len(d)), ("in a PlanetScope footprint", int(d.ps_any.sum())),
           ("large (>= 12 m, >= 100 m2)", int(d.large.sum())), ("+ stand-alone (3 m clear)", int((d.large & d.alone).sum())),
           ("+ not excluded", int((d.large & d.alone & ~d.excluded).sum())), ("+ pool U/W/P", int((d.large & d.alone & ~d.excluded & d.pool.ne('')).sum())),
           ("= candidate", int(d.candidate.sum()))]
    pd.DataFrame(att, columns=["step", "n"]).to_csv(f"{OUT}/candidate_attrition.csv", index=False)
    for s_, n_ in att:
        print(f"{s_:48s} {n_:,}")
    print("candidates by pool:", d[d.candidate].pool.value_counts().to_dict())


def main():
    import geopandas as gpd
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles-file", default=f"{WORK}/tier1_tiles.csv")
    ap.add_argument("--expect-all", action="store_true")
    ap.add_argument("--seg", action="store_true")
    a = ap.parse_args()
    if a.seg:
        return main_seg(a)
    tiles = pd.read_csv(a.tiles_file).tile.tolist()
    have = [t for t in tiles if os.path.exists(f"{WORK}/tiles/crowns_{t}.parquet")]
    missing = sorted(set(tiles) - set(have))
    if missing and a.expect_all:
        raise SystemExit(f"ABORT: {len(missing)} tiles missing: {missing}")
    print(f"merging {len(have)} of {len(tiles)} tiles; missing {missing}")
    d = pd.concat([pd.read_parquet(f"{WORK}/tiles/crowns_{t}.parquet") for t in have], ignore_index=True)

    # ---- geometry + register label from the sppID layer
    g = []
    for t in have:
        e, n = (int(v) for v in t.split("_"))
        c = gpd.read_file(CROWNS, bbox=(e - 20, n - 20, e + 1020, n + 1020))
        g.append(c[c.crownID.isin(d.crownID[d.tile == t])])
    g = pd.concat(g, ignore_index=True).drop_duplicates("crownID")
    d = gpd.GeoDataFrame(d.merge(g[["crownID", "sp_list", "n_sp", "n_stem", "district", "geometry"]], on="crownID", how="left"),
                         geometry="geometry", crs=7855)
    d["species_register"] = np.where(d.n_sp.eq(1), d.sp_list, None)
    d["genus_register"] = d.species_register.astype(str).str.split("_").str[0].where(d.species_register.notna())
    attrs = pd.read_csv(f"{CROWNS_DIR}/singles_2020_attrs.csv", usecols=["crownID", "lab"])
    reg = pd.read_csv(f"{CROWNS_DIR}/singles_2020_register.csv", usecols=["lab", "sub_type"])
    d = d.merge(attrs.merge(reg, on="lab", how="left")[["crownID", "sub_type"]].drop_duplicates("crownID"), on="crownID", how="left")

    # ---- context: vegetation map at the centroid, PlanetScope footprints, 1 km block
    cen = d.geometry.centroid
    d["cx"], d["cy"] = cen.x, cen.y
    veg = gpd.read_file(VEGMAP)[["grassyStructure", "vegCommunity", "tecACT", "treesp1", "treesp2", "treesp3",
                                  "class", "formation", "structure", "canopyCover", "geometry"]]
    j = gpd.sjoin(gpd.GeoDataFrame({"crownID": d.crownID}, geometry=cen, crs=7855), veg, how="left",
                  predicate="within").drop_duplicates("crownID").drop(columns=["index_right", "geometry"])
    j = j.rename(columns={"class": "veg_class", "canopyCover": "veg_canopyCover", "structure": "veg_structure",
                          "formation": "veg_formation"})
    d = d.merge(j, on="crownID", how="left")
    fp = ps_footprints()
    for _, r in fp.iterrows():
        d[f"ps_{r.site}"] = cen.within(r.geometry).values
    d["ps_any"] = d[[f"ps_{s}" for s in fp.site]].any(axis=1)
    d["block_1km"] = d.tile

    # ---- isolation from polygons: any other polygon within 4 m (edge to edge)
    buf = gpd.GeoDataFrame({"crownID": d.crownID}, geometry=d.geometry.buffer(4.0), crs=7855)
    hits = gpd.sjoin(buf, d[["crownID", "geometry"]], how="left", predicate="intersects")
    d = d.merge(hits[hits.crownID_left != hits.crownID_right].groupby("crownID_left").size()
                .rename("n_nbr_4m").reset_index().rename(columns={"crownID_left": "crownID"}), on="crownID", how="left")
    d["n_nbr_4m"] = d.n_nbr_4m.fillna(0).astype(int)

    # ---- noise (split halves), z-scores, relative ratio, composites
    ok = d.p95_2020.ge(8) & d.n_canopy_2020.ge(200)
    noise_rows = []
    for m, sign in NOISE.items():
        dcol = m if m.startswith("vox") else f"d_{m}"
        a_, b_ = (f"{dcol}_h0", f"{dcol}_h1")
        if a_ not in d:
            continue
        diff = d[a_] - d[b_]
        sig = diff.where(ok).groupby(d.tile).transform(lambda v: rmad(v.values) / 2.0)   # sigma(full) = sd(A-B)/2
        med = d[dcol].where(ok).groupby(d.tile).transform("median")
        d[f"sigma_{m}"] = sig
        d[f"z_{m}"] = sign * (d[dcol] - med) / sig
        for t, s in sig.groupby(d.tile).first().items():
            noise_rows.append(dict(tile=t, metric=m, sigma=s, n=int(ok[d.tile == t].sum())))
    d["rel_laie_ratio"] = d.r_laie / d.r_laie.where(ok).groupby(d.tile).transform("median")
    d["loss_composite"] = d[["z_laie", "z_upper_share", "z_vox_loss"]].mean(axis=1)
    d["n_loss_families_2sd"] = (d[["z_laie", "z_upper_share", "z_vox_loss"]] <= -2).sum(axis=1)
    zg = lambda c: (d[c] - d[c].where(ok).groupby(d.tile).transform("median")) / d[c].where(ok).groupby(d.tile).transform(lambda v: rmad(v.values))
    d["gain_composite"] = pd.concat([d["z_vox_gain"], zg("d_chm_area"), zg("d_p95")], axis=1).mean(axis=1)

    # ---- segmentation QA (Amendment 1): IoU < 0.6 in either epoch, or apex component shared
    shared = {}
    for ep in (2020, 2025):
        key = d.tile + "_" + d[f"seg_cc_{ep}"].astype(str)
        cnt = key.where(d[f"seg_cc_{ep}"] > 0).map(key.where(d[f"seg_cc_{ep}"] > 0).value_counts())
        shared[ep] = cnt.fillna(0).gt(1)
    d["seg_shared"] = shared[2020] | shared[2025]
    d["seg_fail"] = d.seg_iou_2020.lt(0.6) | d.seg_iou_2025.lt(0.6) | d.seg_shared

    # ---- presence, candidate flags (LiDAR/context part)
    d["present_2025"] = d.rpp_2025.ge(1.2) & d.p95_2025.ge(3) & d.n_canopy_2025.ge(100)
    d["large"] = d.p95_2020.ge(12) & d.area_m2.ge(150)
    d["large_pref"] = d.p95_2020.ge(15) & d.area_m2.ge(250)
    d["alone"] = d.ring_canopy_frac_2020.le(0.10) & d.ring_canopy_frac_2025.le(0.10) & d.n_nbr_4m.eq(0)
    d["excluded"] = d.edge_trunc | d.bld_dist_2025.lt(5) | d.hard_surface_2025 | d.n_canopy_2020.lt(500)
    d["pool"] = np.where(d.grassyStructure.isin(GRASSY) & d.species_register.isna(), "W",
                np.where(d.genus_register.eq("Eucalyptus") & d.sub_type.isin(OPEN_TYPES), "U",
                np.where(d.grassyStructure.isin(GRASSY) & d.genus_register.eq("Eucalyptus"), "W", "")))
    d["candidate"] = d.pool.ne("") & d.large & d.alone & ~d.excluded & ~d.seg_fail & d.ps_any
    d["species_prior"] = d[["treesp1", "treesp2", "treesp3"]].astype(str).agg(
        lambda r: "; ".join(v for v in r if v and v not in ("None", "nan")), axis=1)

    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(noise_rows).to_csv(f"{OUT}/noise_by_tile.csv", index=False)
    d.to_parquet(f"{OUT}/euc_canopy.parquet", index=False)
    d.to_file(f"{OUT}/euc_canopy.gpkg", layer="crowns", driver="GPKG")
    att = [("crowns on processed tiles", len(d)), ("in a PlanetScope footprint", int(d.ps_any.sum())),
           ("pool W or U", int(d.pool.ne("").sum())), ("+ large", int((d.pool.ne("") & d.large).sum())),
           ("+ alone", int((d.pool.ne("") & d.large & d.alone).sum())),
           ("+ not excluded", int((d.pool.ne("") & d.large & d.alone & ~d.excluded).sum())),
           ("+ segmentation ok", int((d.pool.ne("") & d.large & d.alone & ~d.excluded & ~d.seg_fail).sum())),
           ("= candidate (in footprint)", int(d.candidate.sum()))]
    pd.DataFrame(att, columns=["step", "n"]).to_csv(f"{OUT}/candidate_attrition.csv", index=False)
    for s_, n_ in att:
        print(f"{s_:32s} {n_:,}")
    print("segmentation fail share among large+alone pool crowns:",
          round(float(d.seg_fail[d.pool.ne('') & d.large & d.alone].mean()), 3))


if __name__ == "__main__":
    main()
