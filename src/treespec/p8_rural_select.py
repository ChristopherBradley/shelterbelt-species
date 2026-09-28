"""prompt8 — apply the prompt5 affected/healthy rule to the rural (outside-footprint) database
built by `p8_rural_db.py`, giving REAL affected/healthy counts on the top-150 rural tiles by
stand-alone-tree density (instead of the projection in prompt8_preparation.md S1 item 6).

No PlanetScope exists here (`ps_any` is False for every rural crown — outside all 4 order
footprints), so `candidate`/`candidate_final` (which require `ps_any`) are not used. The rule
itself is purely LiDAR (loss_composite, rz_*, rel_laie_ratio), so it applies unchanged. Isolation
is NOT required (same relaxation as p8_expand_select.py, for the same reason: the fixed donut
handles ring contamination at extraction time, not selection time — though extraction here is
moot until imagery is ordered, so this is a LABEL, not a spectral-readiness claim).

Paired design within rural 1 km blocks, same rule as p8_expand_select.py (nearest healthy in the
same block, standardised log-area/p95_2020, 30 m spacing, 5-affected-per-block cap); rural blocks
never overlap the existing sample's blocks (different tiles entirely), so no cross-sample spacing
check is needed.

Output: output/euc_sample_rural/sample_rural.csv, sample_rural_design.json

Usage: python -m treespec.p8_rural_select [--aff-thr -1.0]
"""
import argparse, json
import numpy as np, pandas as pd

OUT = "output/euc_sample_rural"
CAP_AFF_PER_BLOCK = 5
SPACING_M = 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aff-thr", type=float, default=-1.0)
    a = ap.parse_args()

    e = pd.read_parquet(f"{OUT}/euc_canopy.parquet")
    print(f"rural database: {len(e)} re-segmented crowns on {e.tile.nunique()} tiles")

    qa = e.present_2025 & ~e.hard_surface_2025 & ~e.edge_trunc & ~e.excluded
    scope_out = (e.pool == "P") & e.treesp1.fillna("").str.split().str[0].ne("") & \
                ~e.treesp1.fillna("Eucalyptus").str.startswith("Eucalyptus") & e.genus_register.isna()
    pool_ok = e.pool.ne("") & ~scope_out
    clean = e.large & ~e.merged & ~e.multi_tree_suspect
    c = e[qa & pool_ok & clean].copy()
    c["near_alone"] = ~c.alone
    print(f"QA/scope/clean pool: {len(c)} ({int((~c.near_alone).sum())} alone, {int(c.near_alone.sum())} near-alone)")

    three = c[["rz_laie", "rz_upper_share", "rz_vox_loss"]]
    c["is_aff"] = (c.loss_composite <= a.aff_thr) & ((three <= -1.5).sum(axis=1) >= 2) & (c.rel_laie_ratio <= 0.75)
    c["is_hea"] = (three >= -0.75).all(axis=1)
    aff_pool = c[c.is_aff].copy(); hea_pool = c[c.is_hea].copy()
    print(f"REAL rural counts: affected-eligible={len(aff_pool)} ({(len(aff_pool) / max(1, qa.sum())) * 100:.1f}% of QA-pass), "
          f"healthy-eligible={len(hea_pool)}")
    rate_vs_census = len(aff_pool) / len(c) * 100
    print(f"affected rate on this pool: {rate_vs_census:.2f}% (footprint sample rate was 4.1% of "
          f"an analogous QA-eligible pool — compare directly)")

    def sz(vals, m, sd):
        return (vals - m) / sd
    m_area, sd_area = np.log(c.area_m2).mean(), np.log(c.area_m2).std()
    m_h, sd_h = c.p95_2020.mean(), c.p95_2020.std()

    rows, used_hea, picked_xy, aff_by_block = [], set(), {}, {}

    def far_enough(b, x, y):
        return all(np.hypot(x - px, y - py) >= SPACING_M for px, py in picked_xy.get(b, []))

    def commit(b, x, y):
        picked_xy.setdefault(b, []).append((x, y))

    n_dropped = 0
    for _, r in aff_pool.sort_values("loss_composite").iterrows():
        b = r.block_1km
        if not far_enough(b, r.cx, r.cy):
            n_dropped += 1; continue
        aff_by_block[b] = aff_by_block.get(b, 0)
        if aff_by_block[b] >= CAP_AFF_PER_BLOCK:
            continue
        cand = hea_pool[(hea_pool.block_1km == b) & (~hea_pool.crownID.isin(used_hea))].copy()
        if len(cand):
            cand["d"] = np.hypot(sz(np.log(cand.area_m2), m_area, sd_area) - sz(np.log(r.area_m2), m_area, sd_area),
                                  sz(cand.p95_2020, m_h, sd_h) - sz(r.p95_2020, m_h, sd_h))
            ok = cand.apply(lambda rr: far_enough(b, rr.cx, rr.cy), axis=1)
            cand = cand[ok].sort_values("d")
        role, pair_of = "unpaired", None
        if len(cand):
            best = cand.iloc[0]; used_hea.add(best.crownID); commit(b, best.cx, best.cy)
            rows.append(dict(crownID=best.crownID, treatment="healthy", role="paired", block=b,
                             pair_of=r.crownID, near_alone=bool(best.near_alone)))
            role = "paired"
        aff_by_block[b] += 1; commit(b, r.cx, r.cy)
        rows.append(dict(crownID=r.crownID, treatment="affected", role=role, block=b, pair_of=pair_of,
                         near_alone=bool(r.near_alone)))

    # unpaired-healthy top-up, round-robin by block, no cap (rural pool is huge; keep all spaced-ok backlog
    # up to 3x the affected count as a practical ceiling matching prompt5's 500-target ratio)
    chosen_ids = {r["crownID"] for r in rows if r["treatment"] == "healthy"}
    n_aff_sel = sum(1 for r in rows if r["treatment"] == "affected")
    cap_healthy_top_up = max(0, n_aff_sel * 3 - len(chosen_ids))
    remaining = hea_pool[~hea_pool.crownID.isin(chosen_ids)].sort_values(["near_alone", "block_1km"])
    picked_rows, n_top_dropped = [], 0
    cap_per_block = max(1, cap_healthy_top_up // max(1, remaining.block_1km.nunique())) if cap_healthy_top_up else 0
    for b, g in remaining.groupby("block_1km"):
        taken = 0
        for _, r in g.iterrows():
            if taken >= cap_per_block or len(picked_rows) >= cap_healthy_top_up:
                break
            if not far_enough(b, r.cx, r.cy):
                n_top_dropped += 1; continue
            commit(b, r.cx, r.cy); picked_rows.append(r); taken += 1
    for r in picked_rows:
        rows.append(dict(crownID=r.crownID, treatment="healthy", role="unpaired", block=r.block_1km,
                         pair_of=None, near_alone=bool(r.near_alone)))

    sel = pd.DataFrame(rows)
    sel.to_csv(f"{OUT}/sample_rural.csv", index=False)
    design = dict(aff_thr=a.aff_thr, n_pool=len(c), n_affected_eligible=len(aff_pool), n_healthy_eligible=len(hea_pool),
                  affected_rate_pct=round(rate_vs_census, 2), n_affected_selected=int((sel.treatment == "affected").sum()),
                  n_healthy_selected=int((sel.treatment == "healthy").sum()),
                  n_paired=int((sel.role == "paired").sum()),
                  n_unpaired_affected=int(((sel.treatment == "affected") & (sel.role == "unpaired")).sum()),
                  n_dropped_spacing_affected=n_dropped, blocks_used=int(sel.block.nunique()))
    json.dump(design, open(f"{OUT}/sample_rural_design.json", "w"), indent=1)
    print(json.dumps(design, indent=1))


if __name__ == "__main__":
    main()
