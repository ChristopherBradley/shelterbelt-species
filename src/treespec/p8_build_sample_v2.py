"""prompt8 — merge the expanded selection (`p8_expand_select.py`) into a sample.csv-compatible
table, and write the chip list + geoms for the NEW rows only (existing 588 trees' chips are
untouched). Mirrors `output/euc_sample/scripts/chip_list.py`'s schema exactly so p5_longchips.py
(fetch/render) works unmodified on the new rows.

Outputs:
  output/euc_sample/sample_v2.csv          full 1,373-row table, same columns as sample.csv plus
                                            near_alone, is_new
  output/euc_sample/sample_chips_v2_new.csv  NEW rows only, in sample_chips.csv's schema
  $P5_WORK/sample_geoms_v2_new.gpkg          NEW rows' polygons, for p5_longchips --geoms

Usage: python -m treespec.p8_build_sample_v2
"""
import os
import numpy as np, pandas as pd, geopandas as gpd

O = "output/euc_sample"
W = os.environ.get("P5_WORK", "/scratch/xe2/jb5097/tree-species-full-nora/euc_sample")
TAG = {"storm limb loss": "LIMB", "removed/built": "RMV", "pruned": "PRN", "fine": "VF", "cannot tell": "CT"}


def sp(r):
    if r.pool == "U":
        return f"{r.species_register} (register)"
    if r.pool == "W":
        return f"{str(r.species_prior).split(';')[0]} community"
    return "genus unverified"


def tag(r):
    t = []
    v = r.visual_rating if isinstance(r.visual_rating, str) else ""
    if r.role == "reserve_unpaired":
        t.append("RES")
    if r.treatment == "healthy" and r.get("excellent", False):
        t.append("EX")
    if r.treatment == "affected" and v in TAG:
        t.append(TAG[v])
    return "_".join(t)


def main():
    s0 = pd.read_csv(f"{O}/sample.csv")
    new = pd.read_csv(f"{O}/sample_v2_full.csv")
    new = new[new.is_new].copy()
    e = pd.read_parquet(f"{O}/euc_canopy.parquet")
    keep = ["crownID", "pool", "species_register", "treesp1", "loss_composite", "rel_laie_ratio",
            "d_p95", "gain_composite", "area_m2", "p95_2020", "cx", "cy", "tile"]
    m = e[keep].rename(columns={"treesp1": "species_prior"})
    new = new.merge(m, on="crownID", how="left", suffixes=("", "_e"))
    new["visual_rating"] = np.nan
    new["visual_note"] = np.nan
    new["visual_flag"] = "not_reviewed"
    # excellent: healthy, gain_composite in the top 20% of NEW healthy-eligible (same rule as prompt5, applied to the new pool)
    hea = new[new.treatment == "healthy"]
    hq = hea.gain_composite.quantile(0.8) if len(hea) else np.inf
    new["excellent"] = (new.treatment == "healthy") & (new.gain_composite >= hq)

    s0["is_new"] = False
    s0["near_alone"] = False
    common = [c for c in new.columns if c in s0.columns or c in ("near_alone", "is_new")]
    full = pd.concat([s0, new], ignore_index=True, sort=False)
    full.to_csv(f"{O}/sample_v2.csv", index=False)

    new["fname_tag"] = new.apply(tag, axis=1)
    new["sheet_tag"] = new.fname_tag
    new["label"] = new.apply(lambda r: f"{sp(r)} · pool {r.pool} · loss_r {r.loss_composite:+.2f} · "
                             f"rel LAIe {r.rel_laie_ratio:.2f} · Δp95 {r.d_p95:+.1f} m · NEW ({'near-alone' if r.near_alone else 'alone'})",
                             axis=1)
    chips = new[["crownID", "tile", "cx", "cy", "treatment", "role", "label", "fname_tag", "sheet_tag"]]
    chips.to_csv(f"{O}/sample_chips_v2_new.csv", index=False)

    g = gpd.read_parquet(f"{O}/euc_canopy.parquet", columns=["crownID", "geometry"])
    g[g.crownID.isin(new.crownID)].to_file(f"{W}/sample_geoms_v2_new.gpkg", driver="GPKG")
    print(f"sample_v2.csv: {len(full)} rows ({int((full.treatment=='affected').sum())} affected, "
          f"{int((full.treatment=='healthy').sum())} healthy)")
    print(f"new chip list: {len(chips)} rows ({(chips.treatment=='affected').sum()} affected, "
          f"{(chips.treatment=='healthy').sum()} healthy); {int(new.excellent.sum())} tagged excellent")


if __name__ == "__main__":
    main()
