"""prompt5 Stage 5 — treatments and the spatial design (PROTOCOL sections 8-9, Amendments 5-6).

Thresholds are ARGUMENTS, fixed in the protocol before selection and logged in METHODS; nothing
here looks at spectra. Units are peer-relative robust z (rz: (x - tile median) / 1.4826 MAD).

  QA (all)  : candidate_final, present in 2025, standing (p95_2025 >= 0.5 p95_2020), >= 50 m from
              2025 building returns, elongation <= 2.0 (single-crown shape)      [Amendment 6]
  affected  : loss_composite <= --aff-thr, >= 2 of {rz_laie, rz_upper_share, rz_vox_loss} <= -1.5,
              and relative LAIe ratio <= 0.75 (>= 25% foliage loss against tile peers)
  healthy   : each of those three rz >= -0.75 (within peer noise or gaining)
  excellent : healthy and gain_composite in the top 20% of eligible healthy (tag _EX)
  genus     : pool P crowns inside a mapped community dominated by another genus are excluded
              (Amendment 8); other P crowns are flagged genus_unverified
  visual    : blind chip ratings from every review iteration are attached (visual_rating). Crowns
              rated "segmentation error" are removed from both treatments (a unit error, not a
              condition). Other ratings are FLAGS only, never filters (Amendment 7): treatments stay
              LiDAR-defined so the later spectral test is not pre-selected on optical appearance.

Spatial design (greedy, deterministic seed):
  blocks = 1 km tiles. Affected trees are taken block by block, at most --cap-frac of the eligible
  affected count per block, keeping >= --spacing m edge-to-edge between any two selected crowns.
  Each affected tree gets up to --per-aff healthy trees from the SAME block, nearest in standardised
  (log area, p95_2020) — the PAIRED design (protocol s9.2, 1:1 to 1:3). An affected tree whose block
  has no eligible healthy tree cannot be paired and is kept as a RESERVE (listed, not in the counts).
  If paired healthy trees fall short of --healthy-min, UNPAIRED healthy trees are added from blocks
  without affected trees, round-robin across blocks (spread), same spacing, at most --cap-frac of
  --healthy-min per block. Balance (SMD) is reported for the paired set.

Usage: python -m treespec.p5_select --aff-thr -1.0 [--target 500] [--healthy-min 500]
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
    ap.add_argument("--cap-frac", type=float, default=0.05)
    ap.add_argument("--healthy-min", type=int, default=500)
    ap.add_argument("--spacing", type=float, default=30.0)
    ap.add_argument("--per-aff", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = gpd.read_parquet(f"{OUT}/euc_canopy.parquet")      # GeoParquet written by p5_db / p5_genus
    g = d[["crownID", "geometry"]]
    c = d[d.candidate_final & d.present_2025].copy()
    # Amendment 6 QA: standing, away from buildings, single-crown shape
    c = c[(c.p95_2025 >= 0.5 * c.p95_2020) & (c.bld_dist_2025 >= 50) & (c.elongation <= 2.0)].copy()
    # Amendment 8: pool P inside a mapped community dominated by another genus is out of scope
    g1 = c.treesp1.fillna("").str.split().str[0].fillna("")      # unmapped -> "" (split of "" gives NaN)
    n_genus_out = int(((c.pool == "P") & (g1 != "") & (g1 != "Eucalyptus")).sum())
    c = c[~((c.pool == "P") & (g1 != "") & (g1 != "Eucalyptus"))].copy()
    vis = []
    for it in range(1, 10):
        kf, rf = f"{OUT}/review_iter{it}_KEY.csv", f"{OUT}/review_iter{it}_ratings.csv"
        if os.path.exists(kf) and os.path.exists(rf):
            vis.append(pd.read_csv(kf)[["blind_id", "crownID"]].merge(pd.read_csv(rf), on="blind_id").assign(visual_iter=it))
    vis = pd.concat(vis).drop_duplicates("crownID", keep="last")[["crownID", "visual_iter", "blind_id", "rating", "note"]]\
        .rename(columns={"rating": "visual_rating", "note": "visual_note"}) if vis else pd.DataFrame(columns=["crownID"])
    c = c.merge(vis, on="crownID", how="left")
    n_segerr = int(c.visual_rating.eq("segmentation error").sum())
    c = c[~c.visual_rating.eq("segmentation error")].copy()
    three = c[["rz_laie", "rz_upper_share", "rz_vox_loss"]]           # after the merge: index realigned
    c["is_aff"] = (c.loss_composite <= a.aff_thr) & ((three <= -1.5).sum(axis=1) >= 2) & (c.rel_laie_ratio <= 0.75)
    c["is_hea"] = (three >= -0.75).all(axis=1)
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

    n_aff_elig = int(c.is_aff.sum())
    cap_aff = max(1, int(np.ceil(a.cap_frac * min(a.target, n_aff_elig))))
    cap_hea = max(1, int(np.ceil(a.cap_frac * a.healthy_min)))
    blocks = c.loc[c.is_aff, "block_1km"].value_counts().index.tolist()
    rng.shuffle(blocks)
    n_aff = 0
    taken = set()
    for b in blocks:
        if n_aff >= a.target:
            break
        cb = c[c.block_1km == b]
        aff = cb[cb.is_aff].sort_values("loss_composite")            # most affected first within the block
        hea = cb[cb.is_hea].copy()
        took = 0
        for _, r in aff.iterrows():
            if took >= cap_aff or n_aff >= a.target:
                break
            if not far_enough(r.geometry):
                continue
            if not len(hea):                                           # no healthy peer in the block
                rows.append(dict(crownID=r.crownID, treatment="affected", role="reserve_unpaired", block=b, pair_of=None))
                continue
            sel_geoms.append(r.geometry); taken.add(r.crownID)
            rows.append(dict(crownID=r.crownID, treatment="affected", role="paired", block=b, pair_of=None))
            took += 1; n_aff += 1
            dist = np.hypot(hea.za - r.za, hea.zh - r.zh)
            got = 0
            for i in np.argsort(dist.values):
                h = hea.iloc[i]
                if got >= a.per_aff:
                    break
                if h.crownID in taken or not far_enough(h.geometry):
                    continue
                sel_geoms.append(h.geometry); taken.add(h.crownID)
                rows.append(dict(crownID=h.crownID, treatment="healthy", role="paired", block=b, pair_of=r.crownID)); got += 1
    # unpaired healthy top-up from blocks without affected trees, round-robin (spread)
    n_hea = sum(1 for x in rows if x["treatment"] == "healthy")
    other = c[c.is_hea & ~c.block_1km.isin(blocks) & ~c.crownID.isin(taken)]
    queues = {b: list(g.sample(frac=1, random_state=a.seed).itertuples()) for b, g in other.groupby("block_1km")}
    order = sorted(queues); rng.shuffle(order)
    per_block = {b: 0 for b in order}
    while n_hea < a.healthy_min and any(queues[b] for b in order):
        for b in order:
            if n_hea >= a.healthy_min:
                break
            while queues[b] and per_block[b] < cap_hea:
                h = queues[b].pop(0)
                if far_enough(h.geometry):
                    sel_geoms.append(h.geometry); taken.add(h.crownID)
                    rows.append(dict(crownID=h.crownID, treatment="healthy", role="unpaired", block=b, pair_of=None))
                    per_block[b] += 1; n_hea += 1
                    break
            if per_block[b] >= cap_hea:
                queues[b] = []
    s = pd.DataFrame(rows).merge(c.drop(columns="geometry"), on="crownID", how="left")
    npart = s[s.treatment.eq("healthy") & s.role.eq("paired")].groupby("pair_of").size()
    s["n_partners"] = np.where(s.treatment.eq("affected"), s.crownID.map(npart).fillna(0), np.nan)
    # eligible affected trees that were not selected, and why (block cap, 30 m spacing)
    notsel = c[c.is_aff & ~c.crownID.isin(s.crownID)][["crownID", "block_1km", "loss_composite"]].copy()
    blocks_done = set(s.block)
    notsel["reason"] = np.where(notsel.block_1km.isin(blocks_done), "spacing or block cap", "block not reached (target met)")
    # flags for sensitivity analyses (none is a filter)
    s["dscan_abs"] = (s.scan_2025 - s.scan_2020).abs()
    s["dscan_gt10"] = s.dscan_abs > 10                          # Amendment 4 step 3
    s["grassy_context"] = s.grassyStructure.isin(["Woodland", "Grassland", "Other derived"])
    e_, n_ = s.tile.str.split("_", expand=True).astype(float).T.values
    s["edge_dist_m"] = np.minimum.reduce([s.cx - e_, e_ + 1000 - s.cx, s.cy - n_, n_ + 1000 - s.cy])
    s["near_tile_edge_50m"] = s.edge_dist_m < 50              # building/clearance tests cannot see the next tile
    s["excellent"] = s.treatment.eq("healthy") & s.is_ex
    s["genus_flag"] = s.pool.map({"P": "genus_unverified", "U": "genus_by_register", "W": "genus_by_community_prior"})
    POS = ["thinning/dieback", "dead/stag"]
    s["visual_flag"] = np.select(
        [s.visual_rating.isna(),
         s.visual_rating.isin(["storm limb loss", "pruned", "removed/built"]),
         (s.treatment == "affected") & s.visual_rating.isin(POS),
         (s.treatment == "affected") & ~s.visual_rating.isin(POS),
         (s.treatment == "healthy") & s.visual_rating.eq("fine"),
         (s.treatment == "healthy") & s.visual_rating.isin(POS)],
        ["not_reviewed", "visual_structural", "visual_confirms", "visual_disagrees", "visual_confirms", "visual_chronic_thin"],
        "visual_other")
    main_ = s[s.role != "reserve_unpaired"]
    pa = main_[main_.role == "paired"]
    counts = main_.groupby(["treatment", "role"]).size().to_dict()
    bal = {v: smd(pa.loc[pa.treatment == "affected", v], pa.loc[pa.treatment == "healthy", v]) for v in ("p95_2020", "area_m2", "cx", "cy")}
    bal_all = {v: smd(main_.loc[main_.treatment == "affected", v], main_.loc[main_.treatment == "healthy", v]) for v in ("p95_2020", "area_m2")}
    per_block_max = main_.groupby(["treatment", "block"]).size().groupby("treatment").max().to_dict()
    regions = [x for x in s if x.startswith("ps_") and x != "ps_any"]
    design = dict(aff_thr=a.aff_thr, target=a.target, healthy_min=a.healthy_min, cap_frac=a.cap_frac, cap_affected_per_block=cap_aff,
                  cap_healthy_per_block=cap_hea, spacing_m=a.spacing, per_aff=a.per_aff, seed=a.seed,
                  n_affected_eligible=n_aff_elig, n_healthy_eligible=int(c.is_hea.sum()),
                  n_excellent_eligible=int(c.is_ex.sum()),
                  counts={f"{t}/{r}": int(v) for (t, r), v in counts.items()},
                  n_affected=int((main_.treatment == "affected").sum()), n_healthy=int((main_.treatment == "healthy").sum()),
                  n_reserve_unpaired_affected=int((s.role == "reserve_unpaired").sum()),
                  n_excellent=int(main_.excellent.sum()), n_removed_segmentation_error=n_segerr,
                  n_removed_pool_P_non_eucalypt_community=n_genus_out,
                  visual_flag_by_treatment=main_.groupby("treatment").visual_flag.value_counts().unstack(fill_value=0).to_dict("index"), blocks_affected=int(main_[main_.treatment == "affected"].block.nunique()),
                  blocks_total=int(main_.block.nunique()), smd_paired=bal, smd_all=bal_all, per_block_max=per_block_max,
                  pool_by_treatment=main_.groupby("treatment").pool.value_counts().unstack(fill_value=0).to_dict("index"),
                  region_by_treatment={t: {k: int(v) for k, v in main_[main_.treatment == t][regions].sum().items()} for t in ("affected", "healthy")})
    design.update(n_affected_not_selected=len(notsel), affected_not_selected=notsel.to_dict("records"),
                  affected_by_n_partners={str(int(k)): int(v) for k, v in s.loc[(s.treatment == "affected") & (s.role == "paired"), "n_partners"].value_counts().sort_index().items()},
                  blocks_ratio_healthy_paired_per_affected={k: round(float(v), 2) for k, v in (s[s.role.eq("paired") & s.treatment.eq("healthy")].groupby("block").size()
                      / s[s.role.eq("paired") & s.treatment.eq("affected")].groupby("block").size()).fillna(0).describe()[["min", "50%", "max"]].items()},
                  dscan_gt10_by_treatment=main_.assign(f=(main_.scan_2025 - main_.scan_2020).abs() > 10).groupby("treatment").f.sum().astype(int).to_dict(),
                  grassy_context_by_treatment={f"{t}/{p}": dict(grassy=int(v["sum"]), n=int(v["size"])) for (t, p), v in
                      main_.assign(f=main_.grassyStructure.isin(["Woodland", "Grassland", "Other derived"])).groupby(["treatment", "pool"]).f.agg(["sum", "size"]).iterrows()})
    json.dump(design, open(f"{OUT}/sample_design.json", "w"), indent=1, default=str)
    out = gpd.GeoDataFrame(s.merge(g, on="crownID"), geometry="geometry", crs=7855)
    out.to_file(f"{OUT}/sample.gpkg", driver="GPKG")
    out.drop(columns="geometry").to_csv(f"{OUT}/sample.csv", index=False)
    print(json.dumps(design, indent=1, default=str))


if __name__ == "__main__":
    main()
