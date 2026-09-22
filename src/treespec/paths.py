"""Canonical paths for the ACT tree-species project (read-only sources, scratch outputs)."""
import os

ACTTREES = "/g/data/xe2/John/Data/ACTtrees"
PLANET_FARMS = "/g/data/xe2/datasets/Planet/Farms"
SCRATCH = os.environ.get("TREESPEC_SCRATCH", "/scratch/xe2/cb8590/tree-species-full-nora")

SINGLES_2020 = os.path.join(ACTTREES, "ACTGOV_Mature_Trees_2020_sppID_singles.gpkg")
SINGLES_2015 = os.path.join(ACTTREES, "ACT_Urban_Mature_Trees_2015_sppID.gpkg")
TREE_ASSETS = os.path.join(ACTTREES, "ACTGOV_Tree_Assets.gpkg")

CROWNS_DIR = os.path.join(SCRATCH, "crowns")
EXTRACT_DIR = os.path.join(SCRATCH, "ps_extract")
EXTRACT_DIR_V2 = os.path.join(SCRATCH, "ps_extract_v2")   # co-registered + ring statistics
FEATURES_DIR = os.path.join(SCRATCH, "features")
LOG_DIR = os.path.join(SCRATCH, "logs")

# PlanetScope 8-band SR orders covering Canberra urban districts (site, order-id prefix).
# WODN/7489612d, SPRV/*, BNKS/* contain <=16 labelled crowns and are excluded.
# WODN/a74286e6 is the 2021-03 -> 2022-12 backfill ordered 2026-09-22 to close the gap that
# cost three analysis seasons across Woden/Weston Creek/Tuggeranong (46% of oaks).
CANBERRA_ORDERS = [
    ("ARBO", "7578f778"), ("ARBO", "47bcb1be"), ("ARBO", "395f09b7"), ("ARBO", "7b91fc79"),
    ("BELC", "0368f287"), ("BELC", "541e0de2"),
    ("WODN", "270b35fb"), ("WODN", "dbee3e21"), ("WODN", "a74286e6"),
    ("MJRA", "467a37df"), ("MJRA", "77144058"), ("MJRA", "bde194bc"),
]

PS_CRS = "EPSG:32755"   # WGS84 / UTM 55S (PlanetScope clips)
ACT_CRS = "EPSG:7855"   # GDA2020 / MGA 55 (ACT Government layers)


def order_dir(site: str, prefix: str) -> str:
    sd = os.path.join(PLANET_FARMS, site)
    matches = [o for o in os.listdir(sd) if o.startswith(prefix)]
    if len(matches) != 1:
        raise FileNotFoundError(f"order {site}/{prefix}: {matches}")
    return os.path.join(sd, matches[0], "PSScene")
