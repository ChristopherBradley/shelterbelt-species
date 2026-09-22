"""Prompt 4 Stage 1 — the tree table: output/growth_phenology/oaks.gpkg (+ evergreen intermediate).

One row per Quercus crown, keyed on `lab`, with the register label, literature priors
(section, provenance, phenology control, native latitude), the Stage A QC fields, the watering
coil from the ACT tree-asset layer, and the core-panel flag. The literature columns are PRIORS,
not measurements, and are labelled as such in the engineering log.

Also writes growth/intermediate/evergreen_controls.gpkg — every evergreen crown on an
oak-bearing 2 km cell — which three internal steps need (2015 leaf-state reference, the
expected-growth null model across genera, the flight-season artefact check). It is not a
deliverable and stays on scratch.

Usage: python -m treespec.growth_trees
"""
import os, json
import numpy as np, pandas as pd, geopandas as gpd

from treespec import paths

OUT = "output/growth_phenology"
WORK = os.environ.get("TREESPEC_GROWTH_WORK", "/scratch/xe2/jb5097/tree-species-full-nora/growth")
ASSETS = "/g/data/xe2/John/Data/ACTtrees/ACTGOV_Tree_Assets_0.csv"
CRS = "EPSG:7855"

# ---------------------------------------------------------------- literature priors (flagged as such)
SECTION = {"palustris": "Lobatae", "borealis": "Lobatae", "rubra": "Lobatae", "coccinea": "Lobatae",
           "phellos": "Lobatae", "macrocarpa": "Quercus", "bicolor": "Quercus", "robur": "Quercus",
           "lobata": "Quercus", "canariensis": "Quercus", "lusitanica": "Quercus", "montana": "Quercus",
           "douglasii": "Quercus", "gambelii": "Quercus", "engelmannii": "Quercus",
           "cerris": "Cerris", "acutissima": "Cerris", "suber": "Cerris", "ilex": "Ilex"}
PROVENANCE = {"palustris": "continental N America", "borealis": "continental N America",
              "rubra": "continental N America", "coccinea": "continental N America",
              "phellos": "continental N America", "macrocarpa": "continental N America",
              "bicolor": "continental N America", "montana": "continental N America",
              "gambelii": "continental N America", "lobata": "Mediterranean (California)",
              "douglasii": "Mediterranean (California)", "engelmannii": "Mediterranean (California)",
              "robur": "oceanic Europe", "canariensis": "Mediterranean", "lusitanica": "Mediterranean",
              "cerris": "Mediterranean/Pontic", "suber": "Mediterranean", "ilex": "Mediterranean",
              "acutissima": "E Asia"}
# photoperiod = continental, short season; temperature = mild oceanic/Mediterranean; evergreen = n/a
CONTROL = {"macrocarpa": "photoperiod", "bicolor": "photoperiod", "montana": "photoperiod",
           "gambelii": "photoperiod", "palustris": "photoperiod-leaning", "borealis": "photoperiod-leaning",
           "rubra": "photoperiod-leaning", "coccinea": "photoperiod-leaning", "phellos": "photoperiod-leaning",
           "robur": "temperature", "canariensis": "temperature", "lusitanica": "temperature",
           "cerris": "temperature", "acutissima": "temperature", "lobata": "temperature (drought-cued)",
           "douglasii": "temperature (drought-cued)", "engelmannii": "semi-evergreen",
           "suber": "evergreen", "ilex": "evergreen"}
NATIVE_LAT = {"palustris": (33, 43), "borealis": (35, 48), "rubra": (35, 48), "coccinea": (30, 45),
              "phellos": (30, 41), "macrocarpa": (29, 52), "bicolor": (37, 46), "robur": (36, 63),
              "lobata": (33, 40), "canariensis": (33, 41), "lusitanica": (30, 41), "montana": (33, 44),
              "douglasii": (34, 40), "gambelii": (28, 42), "engelmannii": (31, 35), "cerris": (36, 48),
              "acutissima": (24, 42), "suber": (33, 45), "ilex": (33, 45)}
EVERGREEN_GENERA = {"Eucalyptus", "Corymbia", "Angophora", "Casuarina", "Allocasuarina", "Pinus", "Cedrus",
                    "Cupressus", "Callitris", "Araucaria", "Picea", "Sequoia", "Sequoiadendron",
                    "Juniperus", "Chamaecyparis", "Platycladus", "Calocedrus", "Acacia", "Melaleuca",
                    "Callistemon", "Grevillea", "Hakea", "Brachychiton", "Photinia", "Pittosporum"}


def load_crowns():
    a = pd.read_csv(os.path.join(paths.CROWNS_DIR, "singles_2020_attrs.csv"))
    g = gpd.read_file(os.path.join(paths.CROWNS_DIR, "singles_2020_32755.gpkg")).to_crs(CRS)
    g = g[["crownID", "geometry"]].merge(a, on="crownID", how="inner")
    g = g.dropna(subset=["lab"]); g["lab"] = g.lab.astype(int)
    qa = pd.read_csv(os.path.join(paths.CROWNS_DIR, "singles_2020_labelqa.csv"))
    g = g.merge(qa[["lab", "agree", "tier", "knn_d_med", "knn_purity", "run_n", "native"]], on="lab", how="left")
    return gpd.GeoDataFrame(g, geometry="geometry", crs=CRS)


def watering(goak):
    ta = pd.read_csv(ASSETS, usecols=["ASSET_ID", "WATERING_COIL", "TREE_GRATE", "MAINTAINED_BY", "x", "y"],
                     encoding="utf-8-sig", low_memory=False).dropna(subset=["x", "y"])
    pts = gpd.GeoDataFrame(ta, geometry=gpd.points_from_xy(ta.x, ta.y), crs="EPSG:4326").to_crs(CRS)
    j = gpd.sjoin(pts, goak[["lab", "geometry"]], predicate="within", how="inner")
    per = j.groupby("lab").agg(
        watering_coil=("WATERING_COIL", lambda s: "present" if (s == "WATERING COIL PRESENT").any() else "absent"),
        tree_grate=("TREE_GRATE", lambda s: str(s.mode().iloc[0]) if len(s.dropna()) else "unknown"),
        maintained_by=("MAINTAINED_BY", lambda s: str(s.mode().iloc[0]) if len(s.dropna()) else "unknown"),
        n_assets=("ASSET_ID", "size"))
    return per


def core_panel(df):
    """Stage A rules; the per-epoch return-count and edge criteria are applied in Stage 2."""
    return (df.agree.fillna(False).astype(bool) & (df.n_stem == 1) & (df.area_m2 >= 150) & (df.knn_d_med >= 36))


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(f"{WORK}/intermediate", exist_ok=True)
    g = load_crowns()
    oak = g[g.sp_list.str.startswith("Quercus", na=False)].copy()
    epi = oak.sp_list.str.split("_").str[1]
    oak["genus"] = "Quercus"
    oak["section"] = epi.map(SECTION).fillna("unknown")
    oak["provenance"] = epi.map(PROVENANCE).fillna("unknown")
    oak["phenology_control"] = epi.map(CONTROL).fillna("unknown")
    oak["native_lat_min"] = epi.map({k: v[0] for k, v in NATIVE_LAT.items()})
    oak["native_lat_max"] = epi.map({k: v[1] for k, v in NATIVE_LAT.items()})
    oak["x"], oak["y"] = oak.geometry.centroid.x, oak.geometry.centroid.y
    w = watering(oak)
    oak = oak.merge(w, on="lab", how="left").reset_index(drop=True)
    # the merge re-indexes the frame: recompute anything derived from the old index and work on values
    epi = oak.sp_list.str.split("_").str[1].values
    agree = oak.agree.fillna(False).astype(bool).values
    oak["watering_coil"] = oak.watering_coil.fillna("unmatched")
    oak["core_panel_stage1"] = core_panel(oak).values
    oak["label_confidence"] = np.where(agree & (epi != "lusitanica"), "high",
                                       np.where(epi == "lusitanica", "taxon uncertain (canariensis-type stock?)", "medium"))
    cols = ["lab", "crownID", "sp_list", "genus", "section", "provenance", "phenology_control",
            "native_lat_min", "native_lat_max", "x", "y", "area_m2", "max_height", "n_stem", "district",
            "tier", "agree", "knn_d_med", "knn_purity", "run_n", "watering_coil", "tree_grate",
            "maintained_by", "n_assets", "core_panel_stage1", "label_confidence", "geometry"]
    oak = gpd.GeoDataFrame(oak[cols], geometry="geometry", crs=CRS)
    oak.to_file(f"{OUT}/oaks.gpkg", driver="GPKG", layer="oaks")

    # evergreen controls on oak-bearing 2 km cells (intermediate)
    cells = set(zip((np.floor(oak.x / 2000) * 2000).astype(int), (np.floor(oak.y / 2000) * 2000).astype(int)))
    ev = g[g.sp_list.str.split("_").str[0].isin(EVERGREEN_GENERA)].copy()
    ev["x"], ev["y"] = ev.geometry.centroid.x, ev.geometry.centroid.y
    ck = list(zip((np.floor(ev.x / 2000) * 2000).astype(int), (np.floor(ev.y / 2000) * 2000).astype(int)))
    ev = ev[[c in cells for c in ck]]
    ev["genus"] = ev.sp_list.str.split("_").str[0]
    ev[["lab", "crownID", "sp_list", "genus", "x", "y", "area_m2", "n_stem", "district", "tier", "agree",
        "knn_d_med", "geometry"]].to_file(f"{WORK}/intermediate/evergreen_controls.gpkg", driver="GPKG")

    summary = dict(n_oaks=int(len(oak)), dup_lab=int(oak.lab.duplicated().sum()),
                   n_species=int(oak.sp_list.nunique()), core_stage1=int(oak.core_panel_stage1.sum()),
                   watering=oak.watering_coil.value_counts().to_dict(),
                   join_rate=round(float((oak.watering_coil != "unmatched").mean()), 4),
                   sections=oak.section.value_counts().to_dict(),
                   control=oak.phenology_control.value_counts().to_dict(),
                   n_evergreen_controls=int(len(ev)), n_oak_cells_2km=len(cells))
    json.dump(summary, open(f"{OUT}/stage1_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
