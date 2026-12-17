#!/usr/bin/env python3
"""Subset scaleup_patches.parquet to the generalisation chip frame.
Runs on PBS: the source file has monolithic row groups, so a pushdown filter or batched scan still
blows the login-node memory budget (tried both, ArrowMemoryError at 4 GB and 6 GB).
usage: python subset_outer_patches.py FRAME_CSV OUT_PARQUET
"""
import sys, pandas as pd, geopandas as gpd
fr=pd.read_csv(sys.argv[1]); want=set(fr.pid)
g=gpd.read_parquet('/g/data/xe2/cb8590/shelterbelt_species/data/labels/scaleup_patches.parquet')
print("loaded", len(g), flush=True)
g=g[g.pid.isin(want)].merge(fr[['pid','stratum']], on='pid', how='left')
g.to_parquet(sys.argv[2])
print("wrote", sys.argv[2], len(g), g.stratum.value_counts().to_dict(), flush=True)
