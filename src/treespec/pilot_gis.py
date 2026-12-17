"""Spatial deliverables for the pilot stages: GPKG layers and 1 km raster summaries.

Every stage ships figures and tables; this module ships the same content as geometry, so the results
can be opened in QGIS beside the imagery rather than only read as numbers. It reads stage outputs
that already exist and skips silently for stages that have not run.

Layers written to output/pilot/gis/:

  crowns_qc.gpkg           one point per labelled crown: species, genus, functional type, crown area
                           and height, label-QA tier, clear observations per year
  blocks_1km.gpkg          1 km blocks: crown count, species richness, dominant genus, median
                           observation depth, share of tier-A labels
  crowns_phenotype.gpkg    stage 4 — the persistent individual deviation per crown (NDVI, NIR,
                           brightness), with the number of years it was estimated from
  crowns_structure.gpkg    stage 5 — 2020->2025 height change per crown and the baseline residual
  obs_depth_1km.tif        raster of median clear observations per crown, 1 km cells
  richness_1km.tif         raster of species richness, 1 km cells

Usage: python -m treespec.pilot_gis [--out output/pilot]
"""
import argparse, os
import numpy as np, pandas as pd

from treespec import paths
from treespec.pilotlib import crown_meta, log

CRS = paths.PS_CRS


def _points(df):
    import geopandas as gpd
    return gpd.GeoDataFrame(df.copy(), geometry=gpd.points_from_xy(df["cx"], df["cy"]), crs=CRS)


def _raster(df, value_col, path, res=1000, agg="median"):
    import rasterio
    from rasterio.transform import from_origin
    x0 = np.floor(df["cx"].min() / res) * res; y1 = np.ceil(df["cy"].max() / res) * res
    x1 = np.ceil(df["cx"].max() / res) * res; y0 = np.floor(df["cy"].min() / res) * res
    W = int((x1 - x0) / res); H = int((y1 - y0) / res)
    col = ((df["cx"].values - x0) / res).astype(int).clip(0, W - 1)
    row = ((y1 - df["cy"].values) / res).astype(int).clip(0, H - 1)
    g = pd.DataFrame(dict(row=row, col=col, v=df[value_col].values)).groupby(["row", "col"])["v"]
    g = g.median() if agg == "median" else (g.nunique() if agg == "nunique" else g.size())
    arr = np.full((H, W), np.nan, np.float32)
    for (r, c), v in g.items():
        arr[r, c] = v
    with rasterio.open(path, "w", driver="GTiff", height=H, width=W, count=1, dtype="float32",
                       crs=CRS, transform=from_origin(x0, y1, res, res), nodata=np.nan,
                       compress="deflate") as dst:
        dst.write(arr, 1)
    log(f"wrote {path} ({H}x{W} cells)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="output/pilot")
    p.add_argument("--min_n", type=int, default=100)
    a = p.parse_args()
    gis = f"{a.out}/gis"
    os.makedirs(gis, exist_ok=True)
    meta = crown_meta(min_n=a.min_n)

    # ---- stage 1: QC layers --------------------------------------------------------------------
    master = f"{a.out}/stage1/crown_master.csv"
    if os.path.exists(master):
        m = pd.read_csv(master)
        if "tier" not in m.columns:
            # stage1_qc builds its table from features.load_meta(), which does not carry the label-QA
            # columns; join them here so the QC layer shows label confidence.
            qa = os.path.join(paths.CROWNS_DIR, "singles_2020_labelqa.csv")
            if os.path.exists(qa):
                m = m.merge(pd.read_csv(qa)[["lab", "tier"]], on="lab", how="left")
            m["tier"] = m.get("tier", pd.Series("B", index=m.index)).fillna("B")
        ycols = [c for c in m.columns if c.startswith("n_") and c[2:].isdigit()]
        keep = ["lab", "sp_list", "genus", "district", "area_m2", "max_height", "size_class",
                "n_total", "n_years_ge10", "cx", "cy", "tier"] + ycols
        m = m[[c for c in keep if c in m.columns]]
        _points(m).to_file(f"{gis}/crowns_qc.gpkg", driver="GPKG")
        log(f"wrote {gis}/crowns_qc.gpkg ({len(m)} crowns)")
        m["block_1km"] = (m["cx"] // 1000).astype(int).astype(str) + "_" + (m["cy"] // 1000).astype(int).astype(str)
        b = m.groupby("block_1km").agg(
            n_crowns=("lab", "size"), n_species=("sp_list", "nunique"),
            dominant_genus=("genus", lambda s: s.value_counts().index[0]),
            median_obs=("n_total", "median"), median_area_m2=("area_m2", "median"),
            median_height_m=("max_height", "median"),
            tierA_share=("tier", lambda s: float((s == "A").mean())),
            cx=("cx", "mean"), cy=("cy", "mean")).reset_index()
        import geopandas as gpd
        from shapely.geometry import box
        # block_1km is "<cx//1000>_<cy//1000>", i.e. the block's south-west corner in kilometres
        xs = b["block_1km"].str.split("_").str[0].astype(float) * 1000.0
        ys = b["block_1km"].str.split("_").str[1].astype(float) * 1000.0
        g = gpd.GeoDataFrame(b, geometry=[box(x, y, x + 1000, y + 1000) for x, y in zip(xs, ys)], crs=CRS)
        g.to_file(f"{gis}/blocks_1km.gpkg", driver="GPKG")
        log(f"wrote {gis}/blocks_1km.gpkg ({len(g)} blocks)")
        _raster(m, "n_total", f"{gis}/obs_depth_1km.tif", agg="median")
        _raster(m.assign(sp_code=pd.factorize(m["sp_list"])[0]), "sp_code",
                f"{gis}/richness_1km.tif", agg="nunique")

    # ---- stage 4: phenotype --------------------------------------------------------------------
    dev = f"{a.out}/stage4/crown_deviation.npz"
    if os.path.exists(dev):
        z = np.load(dev, allow_pickle=True)
        sig = [str(s) for s in z["signals"]]
        cm = z["crown_mean"]; ny = z["n_years"]
        d = pd.DataFrame({"lab": z["lab"]})
        for s in ("ndvi", "nir", "brightness", "ndre"):
            if s in sig:
                d[f"phenotype_{s}"] = cm[:, sig.index(s)]
        d["n_years"] = ny[:, 0] if ny.ndim > 1 else ny
        d = d.merge(meta[["lab", "sp_list", "genus", "functional_type", "district", "area_m2",
                          "max_height", "cx", "cy"]], on="lab", how="inner")
        _points(d).to_file(f"{gis}/crowns_phenotype.gpkg", driver="GPKG")
        log(f"wrote {gis}/crowns_phenotype.gpkg ({len(d)} crowns)")

    # ---- stage 5: structural change -------------------------------------------------------------
    sc = f"{a.out}/stage5/structural_change.csv"
    if os.path.exists(sc):
        s = pd.read_csv(sc).merge(meta[["lab", "cx", "cy", "functional_type"]], on="lab", how="inner")
        _points(s).to_file(f"{gis}/crowns_structure.gpkg", driver="GPKG")
        log(f"wrote {gis}/crowns_structure.gpkg ({len(s)} crowns)")

    log("GIS deliverables done")


if __name__ == "__main__":
    main()
