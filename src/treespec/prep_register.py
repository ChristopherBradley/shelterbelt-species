"""Join the ACT tree asset register (points) to the labelled 2020 crowns.

Per crown: number of register points inside, majority GENUS / BOTANICAL_NAME / NATIVE_OR_EXOTIC,
first street LOCATION, SUBURB, ASSET_SUB_TYPE, and agreement flag between crown sp_list and the
register botanical name. Output CSV keyed by crownID/lab. Idempotent.
"""
import os, time
import numpy as np, pandas as pd, geopandas as gpd
from treespec import paths


def norm_name(s):
    if not isinstance(s, str):
        return None
    s = s.replace("subsp. ", "").replace(" x ", " ")
    parts = s.split()
    return "_".join(parts[:2]) if len(parts) >= 2 else s


def main():
    out = os.path.join(paths.CROWNS_DIR, "singles_2020_register.csv")
    if os.path.exists(out):
        print(f"exists: {out}", flush=True); return
    t0 = time.time()
    crowns = gpd.read_file(os.path.join(paths.CROWNS_DIR, "singles_2020_32755.gpkg"))[["lab", "crownID", "sp_list", "geometry"]]
    print(f"crowns {len(crowns)} {time.time()-t0:.0f}s", flush=True)
    reg = gpd.read_file(paths.TREE_ASSETS, columns=["ASSET_ID", "ASSET_SUB_TYPE", "BOTANICAL_NAME", "GENUS", "SPECIES", "NATIVE_OR_EXOTIC", "SUBURB", "LOCATION", "REGISTERED_TREE"])
    print(f"register {len(reg)} crs={reg.crs} {time.time()-t0:.0f}s", flush=True)
    reg = reg.to_crs(paths.PS_CRS)
    j = gpd.sjoin(reg, crowns, how="inner", predicate="within")
    print(f"joined points {len(j)} {time.time()-t0:.0f}s", flush=True)
    j["bot_norm"] = j["BOTANICAL_NAME"].map(norm_name)
    def mode(s):
        s = s.dropna()
        return s.mode().iloc[0] if len(s) else None
    agg = j.groupby("lab").agg(n_reg=("ASSET_ID", "size"), genus=("GENUS", mode), bot_name=("bot_norm", mode),
                               native=("NATIVE_OR_EXOTIC", mode), suburb=("SUBURB", mode), street=("LOCATION", mode),
                               sub_type=("ASSET_SUB_TYPE", mode), n_streets=("LOCATION", "nunique")).reset_index()
    agg = crowns.drop(columns="geometry").merge(agg, on="lab", how="left")
    agg["agree"] = (agg["bot_name"] == agg["sp_list"])
    agg.to_csv(out + ".tmp", index=False); os.replace(out + ".tmp", out)
    print(f"Saved: {out} crowns_with_reg={agg.n_reg.notna().sum()} agree_rate={agg.loc[agg.n_reg.notna(),'agree'].mean():.3f} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
