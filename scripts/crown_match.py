"""The ACT Government's mature trees of 2020 matched one to one with our 2020 crowns, in the 121 suburbs.  Input: crown_checks.py pairs.

A pair can be the same tree when the two crowns share at least half of the smaller one. The pairs are taken from the best overlap (IoU) down and each crown is
used once, so a crown of theirs that we split in two gets one match and leaves one of ours over. Our crowns can have any size here.
Then the size limit for ours (over 8 m tall) that gives as many trees as theirs, and which trees are in both, only in theirs and only in ours with it.
-> crown_checks/match_theirs.parquet, match_ours.parquet, match_counts.csv
Usage: python crown_match.py [--share .5] [--tag _test]        (a minute, 20 GB)
"""
import argparse
import numpy as np
import pandas as pd
C = "/scratch/xe2/cb8590/act_lidar/crown_checks"


def one_to_one(p, share):
    q = p[p.inter >= share * np.minimum(p.gov, p.our)].sort_values("iou", ascending=False, kind="stable"); g, o = pd.factorize(q.crownID)[0], pd.factorize(q.tree_id)[0]
    ug, uo, keep = np.zeros(g.max() + 1, bool), np.zeros(o.max() + 1, bool), np.zeros(len(q), bool)
    for i, (a, b) in enumerate(zip(g.tolist(), o.tolist())):
        if not ug[a] and not uo[b]:
            ug[a] = uo[b] = keep[i] = True
    return q[keep]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--share", type=float, default=.5); ap.add_argument("--tag", default=""); a = ap.parse_args()
    p = pd.read_parquet(f"{C}/pairs{a.tag}.parquet"); o = pd.read_parquet(f"{C}/ours_all{a.tag}.parquet").set_index("tree_id"); g = pd.read_parquet(f"{C}/urban.parquet", columns=["crownID", "suburb", "x", "y", "h_gov", "area_gov", "in_ours"]).set_index("crownID")
    if a.tag: g = g[g.index.isin(p.crownID)]
    p["iou"] = p.inter / (p.gov + p.our - p.inter); m = one_to_one(p, a.share); print(len(p), "pairs,", len(m), "matches; crowns used twice", int(m.crownID.duplicated().sum() + m.tree_id.duplicated().sum()))
    g["tree_id"] = m.set_index("crownID").tree_id.reindex(g.index).astype("string"); g["area_our"] = o.area.reindex(g.tree_id).values; g["h_our"] = o.h.reindex(g.tree_id).values; o["crownID"] = m.set_index("tree_id").crownID.reindex(o.index)
    big = p[p.inter >= a.share * np.minimum(p.gov, p.our)]; g["found"] = np.select([g.tree_id.notna(), g.in_ours < .1, g.index.isin(big.crownID)], ["own tree in ours", "not in ours", "joined with a neighbour in ours"], "outlined very differently"); n = len(g)
    print(f"\ntheirs, {n}:\n", pd.concat([g.found.value_counts(), (g.found.value_counts() / n * 100).round(2)], axis=1)); f = g[g.tree_id.notna()]; print("matched: ours / theirs area, median", (f.area_our / f.area_gov).median().round(3), "; height ours - theirs, median", (f.h_our - f.h_gov).median().round(2), "; ours 100 m2 or more and over 8 m", int(((f.area_our >= 100) & (f.h_our > 8)).sum()))
    s = np.sort(o.area[o.h > 8].values)[::-1]; A = s[min(n, len(s)) - 1]; print(f"\nas many of ours as of theirs from {A:.2f} m2"); R = []
    for lim in sorted({50, 60, 70, round(A), 80, 90, 100}):
        k = (o.area >= lim) & (o.h > 8); both = int((k & o.crownID.isin(g.index)).sum()); u = o[k & ~o.crownID.isin(g.index)]; t = g[~(g.area_our >= lim) | ~(g.h_our > 8)]
        R.append(dict(limit=lim, ours=int(k.sum()), both=both, only_theirs=n - both, theirs_smaller_in_ours=int(t.tree_id.notna().sum()), theirs_no_match=int(t.tree_id.isna().sum()), only_ours=len(u), ours_part_of_theirs=int((u.in_gov >= .5).sum()), ours_not_in_theirs=int((u.in_gov < .1).sum()), ours_partly=int(u.in_gov.between(.1, .5, inclusive="left").sum()), theirs_found=both / n, ours_found=both / k.sum()))
    R = pd.DataFrame(R); print(R.round(3).T.to_string()); R.to_csv(f"{C}/match_counts{a.tag}.csv", index=False); g.reset_index().to_parquet(f"{C}/match_theirs{a.tag}.parquet"); o.reset_index().to_parquet(f"{C}/match_ours{a.tag}.parquet")
    for sh in (.3, .7): v = one_to_one(p, sh); print(f"with at least {sh:.0%} shared: {v.crownID.isin(g.index).sum()} of theirs matched")
