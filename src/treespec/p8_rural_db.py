"""prompt8 — build a SEPARATE crown database for the rural LiDAR-only search (§3.5(b)), reusing
prompt5's `p5_db.main_seg` unmodified but redirecting every output path away from the live
`output/euc_sample/euc_canopy.parquet` (which `main_seg` overwrites UNCONDITIONALLY — no archive
check on the .parquet, unlike the .gpkg — so calling it directly on a rural-only tile list would
destroy the 247-tile / 80,989-crown database the whole prompt6-8 pipeline depends on).

This monkey-patches `p5_db.OUT` to a separate directory before calling `main_seg`, so every
`f"{OUT}/..."` write inside that function lands there instead. Reads (WORK/tiles_seg, WORK/segs,
the register, the vegmap) are unaffected — same shared inputs as the original run.

Output: output/euc_sample_rural/euc_canopy.parquet (+ .gpkg, candidate_attrition.csv, etc.)

Usage: python -m treespec.p8_rural_db --tiles-file output/euc_sample/inputs/rural_top150_tiles.csv
"""
import argparse, os
from treespec import p5_db

RURAL_OUT = "output/euc_sample_rural"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles-file", required=True)
    ap.add_argument("--expect-all", action="store_true")
    a = ap.parse_args()
    os.makedirs(RURAL_OUT, exist_ok=True)
    assert p5_db.OUT == "output/euc_sample", f"unexpected p5_db.OUT={p5_db.OUT!r} — check for upstream changes before patching"
    p5_db.OUT = RURAL_OUT
    print(f"p5_db.OUT redirected: output/euc_sample -> {RURAL_OUT} (the live euc_canopy.parquet is untouched)")
    p5_db.main_seg(a)


if __name__ == "__main__":
    main()
