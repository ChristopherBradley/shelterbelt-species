"""prompt5 PROTOCOL Amendment 5 — peer-relative (robust) standardisation of the loss metrics.

rz = (z - tile median) / (1.4826 * tile MAD), over all LARGE crowns on the tile, applied to the
Amendment-4-residualised z of LAIe, upper-crown share and voxel loss. loss_composite becomes the
mean of the three rz (the split-half version is kept as loss_composite_sh); gain_composite becomes
the mean of peer-relative voxel gain, CHM-area change and apex change (kept as gain_composite_sh).
Updates output/euc_sample/euc_canopy.{parquet,gpkg} in place.
"""
import numpy as np, pandas as pd, geopandas as gpd

OUT = "output/euc_sample"


def rz(d, col, ref):
    med = d[col].where(ref).groupby(d.tile).transform("median")
    mad = (d[col] - med).abs().where(ref).groupby(d.tile).transform("median") * 1.4826
    return (d[col] - med) / mad.replace(0, np.nan)


def main():
    d = gpd.read_parquet(f"{OUT}/euc_canopy.parquet")
    ref = d.large.fillna(False).astype(bool)
    for c in ("z_laie", "z_upper_share", "z_vox_loss"):
        d["r" + c] = rz(d, c, ref)
    d["loss_composite_sh"] = d.loss_composite
    d["loss_composite"] = d[["rz_laie", "rz_upper_share", "rz_vox_loss"]].mean(axis=1)
    d["n_loss_families_rz15"] = (d[["rz_laie", "rz_upper_share", "rz_vox_loss"]] <= -1.5).sum(axis=1)
    d["gain_composite_sh"] = d.gain_composite
    d["gain_composite"] = pd.concat([rz(d, "z_vox_gain", ref), rz(d, "d_chm_area", ref), rz(d, "d_p95", ref)], axis=1).mean(axis=1)
    d.to_parquet(f"{OUT}/euc_canopy.parquet", index=False)
    d.to_file(f"{OUT}/euc_canopy.gpkg", layer="crowns", driver="GPKG")
    c = d[d.candidate_final]
    print("candidates", len(c), "| loss_composite (peer-relative) quantiles:",
          {k: round(float(v), 2) for k, v in c.loss_composite.quantile([.01, .03, .05, .08, .1, .25, .5]).items()})
    for t in (-1.0, -1.25, -1.5, -2.0):
        aff = (c.loss_composite <= t) & (c.n_loss_families_rz15 >= 2)
        print(f"  T_aff {t}: affected {int(aff.sum())} | by pool {c[aff].pool.value_counts().to_dict()}")
    hea = (c[["rz_laie", "rz_upper_share", "rz_vox_loss"]] >= -0.75).all(axis=1)
    print("  healthy (all rz >= -0.75):", int(hea.sum()), "| by pool", c[hea].pool.value_counts().to_dict())


if __name__ == "__main__":
    main()
