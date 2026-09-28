"""prompt8 — build a monthly crown/ring/departure table covering the EXPANDED sample (1,373
crowns), by combining prompt6's crown_month.parquet (588 original crowns, full feature set) with
prompt7's per-tile monthly.parquet (already computed for ALL 80,989 crowns on the 247 processed
tiles, since p7_extract's tile-crowns file was built from the whole database, not just the
prompt5 sample — see p7_extract.py). No new PlanetScope extraction needed: every crown in the
expanded sample_v2.csv sits on one of the 247 already-processed tiles, so its monthly departure
series already exists in p7's output.

Kept columns: cid, ym, and the 5 footprints (crown/ring/cent/dep/depv) x 7 indices (ndvi, ndre,
gndvi, cire, nirv, grvi, bright) that both p6 and p7 compute identically (same ring rule, same
QC, same `p6_analyse.idx()` formulas). For the original 588 crowns the p6 version is kept
(canonical); for the new crowns the p7 version is used.

Output: output/euc_dieback_ts/data/crown_month_v2.parquet

Usage: python -m treespec.p8_monthly_merge
"""
import glob
import pandas as pd

P7 = "/scratch/xe2/jb5097/tree-species-full-nora/p7/out"
IDX = ["ndvi", "ndre", "gndvi", "cire", "nirv", "grvi", "bright"]
FOOT = ["crown", "ring", "cent", "dep", "depv"]
COMMON = ["cid", "ym"] + [f"{f}_{i}" for f in FOOT for i in IDX]


def main():
    m6 = pd.read_parquet("output/euc_dieback_ts/data/crown_month.parquet")[COMMON]
    m6["source"] = "p6"
    orig_cids = set(m6.cid)

    new = pd.read_csv("output/euc_sample/sample_v2.csv")
    new_cids = set(new.loc[new.is_new.fillna(False), "crownID"])
    print(f"original (p6) crowns: {len(orig_cids)}; new crowns needing p7 monthly data: {len(new_cids)}")

    fs = sorted(glob.glob(f"{P7}/*/monthly.parquet"))
    parts = []
    for f in fs:
        d = pd.read_parquet(f, columns=COMMON)
        d = d[d.cid.isin(new_cids)]
        if len(d):
            parts.append(d)
    m7 = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COMMON)
    m7["source"] = "p7"
    found = set(m7.cid)
    missing = new_cids - found
    print(f"new crowns with a p7 monthly series: {len(found)}; missing (no series, e.g. outside "
          f"processed tiles or dropped by p6/p7 QC): {len(missing)}")

    out = pd.concat([m6, m7], ignore_index=True)
    out.to_parquet("output/euc_dieback_ts/data/crown_month_v2.parquet", index=False)
    print(f"crown_month_v2.parquet: {len(out)} rows, {out.cid.nunique()} crowns "
          f"({(out.groupby('cid').source.first() == 'p6').sum()} from p6, "
          f"{(out.groupby('cid').source.first() == 'p7').sum()} from p7)")


if __name__ == "__main__":
    main()
