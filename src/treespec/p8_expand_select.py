"""prompt8 sample expansion — more affected + healthy candidates from the ALREADY-PROCESSED 247
tiles, without any new LiDAR compute or PlanetScope order.

Two levers, both applied to `euc_canopy.parquet` (80,989 crowns already in the database, not just
the 588 originally selected):

1. **Relax "stand-alone" to "near-stand-alone".** The original candidate pool required `alone`
   (ring_canopy_frac <= 0.10 in both epochs AND zero neighbours within 4 m). That pool is
   EXHAUSTED for affected trees (90 eligible, 88 selected; prompt5 `sample_design.json`). This
   pass instead requires `large & ~merged & ~multi_tree_suspect` (single stem, clean segmentation)
   but drops the isolation requirement, i.e. it allows 1+ neighbouring crowns. Ring contamination
   is handled at extraction time by the FIXED donut (p6_extract/p7_extract exclude all
   neighbouring canopy from the ring, verified working since prompt6), so isolation is no longer
   needed for a clean ring — only for LOCATION of a stand-alone stem. Flagged `near_alone` so it
   can be dropped or down-weighted later.
2. **Take the unpaired-healthy backlog.** 1,301 healthy-eligible crowns existed in the alone pool
   alone; only 500 were selected. The rest are free additions.

Affected/healthy rule: IDENTICAL to prompt5 (`p5_select.py`): loss_composite <= AFF_THR, >= 2 of
{rz_laie, rz_upper_share, rz_vox_loss} <= -1.5, rel_laie_ratio <= 0.75 for affected; all three
rz >= -0.75 for healthy. Genus scope: pool P crowns inside a mapped non-eucalypt community are
still excluded (Amendment 8, unchanged).

Design: for each NEW affected tree, look for a healthy partner in the SAME 1 km block, nearest in
standardised (log area, p95_2020), from either the new near-alone healthy pool or the untouched
alone-healthy backlog — keeping the paired design. Affected trees with no eligible partner in
their block are kept as `role=unpaired`. All new healthy trees not used as a partner are added as
`role=unpaired` too, capped at CAP_UNPAIRED_HEALTHY total (round-robin across blocks, as prompt5).

Outputs: output/euc_sample/sample_v2_new.csv (NEW rows only, same schema as sample.csv treatment/
role/block/pair_of/crownID/near_alone/is_new), output/euc_sample/sample_v2_design.json.

Usage: python -m treespec.p8_expand_select [--aff-thr -1.0] [--cap-unpaired-healthy 400]
"""
import argparse, json, os
import numpy as np, pandas as pd

OUT = "output/euc_sample"
CAP_AFF_PER_BLOCK = 5
SPACING_M = 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aff-thr", type=float, default=-1.0)
    ap.add_argument("--cap-unpaired-healthy", type=int, default=400)
    a = ap.parse_args()

    e = pd.read_parquet(f"{OUT}/euc_canopy.parquet")
    s = pd.read_csv(f"{OUT}/sample.csv")
    already = set(s.crownID)
    exist_xy = e.loc[e.crownID.isin(already), ["crownID", "cx", "cy", "block_1km"]].set_index("crownID")
    # every already-picked crown (existing sample), used for the running spacing check below
    picked_xy = {b: list(zip(g.cx, g.cy)) for b, g in exist_xy.groupby("block_1km")}

    def far_enough(b, x, y):
        for px, py in picked_xy.get(b, []):
            if np.hypot(x - px, y - py) < SPACING_M:
                return False
        return True

    def commit(b, x, y):
        picked_xy.setdefault(b, []).append((x, y))

    qa = e.present_2025 & ~e.hard_surface_2025 & ~e.edge_trunc & ~e.excluded
    scope_out = (e.pool == "P") & e.treesp1.fillna("").str.split().str[0].ne("") & \
                ~e.treesp1.fillna("Eucalyptus").str.startswith("Eucalyptus") & e.genus_register.isna()
    pool_ok = e.pool.ne("") & ~scope_out
    clean = e.large & ~e.merged & ~e.multi_tree_suspect
    c = e[qa & pool_ok & clean & ~e.crownID.isin(already)].copy()
    c["near_alone"] = ~c.alone

    three = c[["rz_laie", "rz_upper_share", "rz_vox_loss"]]
    c["is_aff"] = (c.loss_composite <= a.aff_thr) & ((three <= -1.5).sum(axis=1) >= 2) & (c.rel_laie_ratio <= 0.75)
    c["is_hea"] = (three >= -0.75).all(axis=1)

    aff_pool = c[c.is_aff].copy()
    hea_pool = c[c.is_hea].copy()
    print(f"new pool after QA/scope/clean, excl. existing sample: {len(c)}")
    print(f"  of which near-alone (relaxed isolation): {int(c.near_alone.sum())}")
    print(f"  new affected-eligible: {len(aff_pool)} (alone={int((~aff_pool.near_alone).sum())}, "
          f"near-alone={int(aff_pool.near_alone.sum())})")
    print(f"  new healthy-eligible: {len(hea_pool)} (alone={int((~hea_pool.near_alone).sum())}, "
          f"near-alone={int(hea_pool.near_alone.sum())})")

    def sz(vals, m, s_):
        return (vals - m) / s_

    m_area, sd_area = c.area_m2.apply(np.log).mean(), c.area_m2.apply(np.log).std()
    m_h, sd_h = c.p95_2020.mean(), c.p95_2020.std()

    rows, used_hea = [], set()
    aff_by_block = {}
    n_dropped_spacing = 0
    for _, r in aff_pool.sort_values("loss_composite").iterrows():
        b = r.block_1km
        if not far_enough(b, r.cx, r.cy):
            n_dropped_spacing += 1
            continue
        aff_by_block[b] = aff_by_block.get(b, 0)
        if aff_by_block[b] >= CAP_AFF_PER_BLOCK:
            continue
        cand = hea_pool[(hea_pool.block_1km == b) & (~hea_pool.crownID.isin(used_hea))].copy()
        if len(cand):
            cand["d"] = np.hypot(cand.crownID.map(dict(zip(c.crownID, sz(c.area_m2.apply(np.log), m_area, sd_area)))) -
                                  sz(np.log(r.area_m2), m_area, sd_area),
                                  cand.p95_2020.apply(lambda v: sz(v, m_h, sd_h)) - sz(r.p95_2020, m_h, sd_h))
            ok = cand.apply(lambda rr: far_enough(b, rr.cx, rr.cy), axis=1)
            cand = cand[ok].sort_values("d")
        role, pair_of = "unpaired", None
        if len(cand):
            best = cand.iloc[0]
            used_hea.add(best.crownID)
            commit(b, best.cx, best.cy)
            rows.append(dict(crownID=best.crownID, treatment="healthy", role="paired", block=b,
                             pair_of=r.crownID, near_alone=bool(best.near_alone), is_new=True))
            role = "paired"
        aff_by_block[b] += 1
        commit(b, r.cx, r.cy)
        rows.append(dict(crownID=r.crownID, treatment="affected", role=role, block=b, pair_of=pair_of,
                         near_alone=bool(r.near_alone), is_new=True))

    # unpaired-healthy top-up: alone-pool backlog first (already spectrally clean, no new isolation risk),
    # then near-alone pool, round-robin across blocks, spaced >= SPACING_M from anything already picked
    chosen_ids = {r["crownID"] for r in rows if r["treatment"] == "healthy"}
    remaining_hea = hea_pool[~hea_pool.crownID.isin(chosen_ids)].sort_values(["near_alone", "block_1km"])
    n_top_up_dropped = 0
    picked_rows, per_block_taken = [], {}
    cap_per_block = max(1, a.cap_unpaired_healthy // max(1, remaining_hea.block_1km.nunique()))
    for b, g in remaining_hea.groupby("block_1km"):
        taken = 0
        for _, r in g.iterrows():
            if taken >= cap_per_block or len(picked_rows) >= a.cap_unpaired_healthy:
                break
            if not far_enough(b, r.cx, r.cy):
                n_top_up_dropped += 1
                continue
            commit(b, r.cx, r.cy)
            picked_rows.append(r)
            taken += 1
    for r in picked_rows:
        rows.append(dict(crownID=r.crownID, treatment="healthy", role="unpaired", block=r.block_1km,
                         pair_of=None, near_alone=bool(r.near_alone), is_new=True))
    print(f"dropped for <{SPACING_M} m spacing: {n_dropped_spacing} affected, {n_top_up_dropped} unpaired-healthy candidates")

    new = pd.DataFrame(rows)
    new.to_csv(f"{OUT}/sample_v2_new.csv", index=False)
    design = dict(aff_thr=a.aff_thr, n_pool_after_filters=len(c), n_affected_eligible_new=len(aff_pool),
                  n_healthy_eligible_new=len(hea_pool),
                  n_affected_new=int((new.treatment == "affected").sum()),
                  n_healthy_new=int((new.treatment == "healthy").sum()),
                  n_paired_new=int((new.role == "paired").sum()),
                  n_unpaired_affected_new=int(((new.treatment == "affected") & (new.role == "unpaired")).sum()),
                  n_unpaired_healthy_new=int(((new.treatment == "healthy") & (new.role == "unpaired")).sum()),
                  near_alone_affected_new=int((new.treatment.eq("affected") & new.near_alone).sum()),
                  near_alone_healthy_new=int((new.treatment.eq("healthy") & new.near_alone).sum()))
    json.dump(design, open(f"{OUT}/sample_v2_design.json", "w"), indent=1)
    print(json.dumps(design, indent=1))


if __name__ == "__main__":
    main()
