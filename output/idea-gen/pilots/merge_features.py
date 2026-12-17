#!/usr/bin/env python3
"""Merge per-box, per-source feature parquets (each has all rows, NaN outside its box) into one table per shift."""
import sys, pandas as pd, numpy as np
F = "/g/data/xe2/cb8590/shelterbelt_species/data/features"
for tag in ["0_0", "10_0", "0_10"]:
    parts = []
    base = None
    for box in ["A", "B"]:
        for src in ["s2", "tes", "tesstats"]:
            p = f"{F}/feat_box{box}_{src}_shift{tag}.parquet"
            try: d = pd.read_parquet(p)
            except Exception as e: print("missing", p); continue
            if base is None:
                base = d[[c for c in d.columns if not (c.startswith("s2_") or c.startswith("tes") or c.startswith("lidar_"))]].copy()
            feat = d[[c for c in d.columns if c.startswith("s2_") or c.startswith("tes") or c.startswith("lidar_")]]
            if src == "tesstats": feat = feat[[c for c in feat.columns if c.startswith("tesstat_")]]
            feat = feat[d.box.values == box]  # keep only rows in this box
            parts.append(feat)
    if base is None: continue
    # concatenate features: for each column, take values from whichever part has them (parts are disjoint by box)
    allc = sorted(set(c for p in parts for c in p.columns))
    out = pd.DataFrame(index=base.index, columns=allc, dtype="float32")
    for p in parts:
        out.loc[p.index, p.columns] = p.values.astype("float32")
    merged = pd.concat([base, out], axis=1)
    merged.to_parquet(f"{F}/feat_AB_shift{tag}.parquet"); print("wrote", f"feat_AB_shift{tag}.parquet", merged.shape, "| non-null S2 rows:", int(merged.filter(like="s2_m06_red_median").notna().any(axis=1).sum()), "| non-null Tessera rows:", int(merged.filter(like="tes_e000_mean").notna().any(axis=1).sum()))
