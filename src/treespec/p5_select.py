"""prompt5 Stage 5 — treatments and the spatial design (PROTOCOL sections 8-9).

Thresholds are ARGUMENTS, fixed from the Stage 4 distributions and logged in METHODS with the
plot they were read from; nothing here looks at spectra.

  affected : present in 2025, loss_composite <= --aff-thr, and >= 2 of {z_laie, z_upper_share,
             z_vox_loss} <= -2 (noise SD)
  healthy  : present in 2025, each of those three z >= -1 (within noise or gaining)
  excellent: healthy and gain_composite in the top 20% of healthy (tag _EX)

Spatial design (greedy, deterministic seed):
  blocks = 1 km tiles. Affected trees are taken block by block, at most --cap per block (5% of the
  target), keeping >= 30 m edge-to-edge between any two selected crowns. Each affected tree then
  gets up to 3 healthy trees from the SAME block, nearest in standardised (log area, p95_2020),
  under the same spacing. Blocks without affected trees contribute nothing, so the treatments are
  interspersed by construction. Balance (SMD) is reported.

Usage: python -m treespec.p5_select --aff-thr -3.0 [--target 500] [--cap 25] [--spacing 30]
"""
import argparse, json, os
import numpy as np, pandas as pd

OUT = "output/euc_sample"


def smd(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = np.sqrt((np.nanvar(a) + np.nanvar(b)) / 2)
    return float((np.nanmean(a) - np.nanmean(b)) / s) if s > 0 else 0.0


def main():
    import geopandas as gpd
    from shapely.strtree import STRtree
    ap = argparse.ArgumentParser()
    ap.add_argument("--aff-thr", type=float, required=True)
    ap.add_argument("--target", type=int, default=500)
    ap.add_argument("--cap", type=int, default=25)
    ap.add_argument("--spacing", type=float, default=30.0)
    ap.add_argument("--per-aff", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = gpd.read_parquet(f"{OUT}/euc_canopy.parquet")      # GeoParquet written by p5_db / p5_genus
    g = d[["crownID", "geometry"]]
    c = d[d.candidate_final & d.present_2025].copy()
    three = c[["z_laie", "z_upper_share", "z_vox_loss"]]
    c["is_aff"] = (c.loss_composite <= a.aff_thr) & ((three <= -2).sum(axis=1) >= 2)
    c["is_hea"] = (three >= -1).all(axis=1)
    hq = c.loc[c.is_hea, "gain_composite"].quantile(0.8)
    c["is_ex"] = c.is_hea & (c.gain_composite >= hq)
    rng = np.random.default_rng(a.seed)
    c["la"] = np.log(c.area_m2); zs = lambda v: (v - v.mean()) / v.std()
    c["za"], c["zh"] = zs(c.la), zs(c.p95_2020)
    sel_geoms, rows = [], []

    def far_enough(geom):
        if not sel_geoms:
            return True
        tree = STRtree(sel_geoms)
        near = tree.query(geom.buffer(a.spacing))
        return all(geom.distance(sel_geoms[i]) >= a.spacing for i in near)

    blocks = c.loc[c.is_aff, "block_1km"].value_counts().index.tolist()
    rng.shuffle(blocks)
    n_aff = 0
    for b in blocks:
        if n_aff >= a.target:
            break
        cb = c[c.block_1km == b]
        aff = cb[cb.is_aff].sort_values("loss_composite")            # most affected first within the block
        hea = cb[cb.is_hea].copy()
        took = 0
        for _, r in aff.iterrows():
            if took >= a.cap or n_aff >= a.target:
                break
            if not far_enough(r.geometry):
                continue
            sel_geoms.append(r.geometry); rows.append(dict(crownID=r.crownID, treatment="affected", block=b, pair_of=None))
            took += 1; n_aff += 1
            if len(hea):
                dist = np.hypot(hea.za - r.za, hea.zh - r.zh)
                got = 0
                for i in np.argsort(dist.values):
                    h = hea.iloc[i]
                    if got >= a.per_aff:
                        break
                    if h.crownID in {x["crownID"] for x in rows} or not far_enough(h.geometry):
                        continue
                    sel_geoms.append(h.geometry)
                    rows.append(dict(crownID=h.crownID, treatment="healthy", block=b, pair_of=r.crownID)); got += 1
    s = pd.DataFrame(rows).merge(c.drop(columns="geometry"), on="crownID", how="left")
    s["excellent"] = s.treatment.eq("healthy") & s.is_ex
    counts = s.treatment.value_counts().to_dict()
    bal = {v: smd(s.loc[s.treatment == "affected", v], s.loc[s.treatment == "healthy", v]) for v in ("p95_2020", "area_m2", "cx", "cy")}
    per_block_max = s.groupby(["treatment", "block"]).size().groupby("treatment").max().to_dict()
    design = dict(aff_thr=a.aff_thr, target=a.target, cap=a.cap, spacing_m=a.spacing, per_aff=a.per_aff, seed=a.seed,
                  n_affected_eligible=int(c.is_aff.sum()), n_healthy_eligible=int(c.is_hea.sum()), counts=counts,
                  n_excellent=int(s.excellent.sum()), blocks=int(s.block.nunique()), smd=bal, per_block_max=per_block_max,
                  pool_by_treatment=s.groupby("treatment").pool.value_counts().unstack(fill_value=0).to_dict("index"),
                  region_by_treatment={t: {k: int(v) for k, v in s[s.treatment == t][[x for x in s if x.startswith("ps_") and x != "ps_any"]].sum().items()} for t in ("affected", "healthy")})
    json.dump(design, open(f"{OUT}/sample_design.json", "w"), indent=1, default=str)
    out = gpd.GeoDataFrame(s.merge(g, on="crownID"), geometry="geometry", crs=7855)
    out.to_file(f"{OUT}/sample.gpkg", driver="GPKG")
    out.drop(columns="geometry").to_csv(f"{OUT}/sample.csv", index=False)
    print(json.dumps(design, indent=1, default=str))


if __name__ == "__main__":
    main()
