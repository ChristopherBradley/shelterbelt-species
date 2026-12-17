set -x
# edge geometry, added after the first store build
python -u -m treespec.store --geometries edge
# a parallel store built from the ORIGINAL, uncoregistered extraction, for stage 7's v1-vs-v2 test
TREESPEC_TS=ts TREESPEC_STORE=store_v1 python -u -m treespec.store --geometries crown --years 2021,2022,2023,2024
