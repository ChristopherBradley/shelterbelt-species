"""Paths and constants shared by every step of the ACT four-source tree species comparison.

Labels and PlanetScope orders are read only (/g/data). Everything this code writes goes to WORK on /scratch.
"""
import os

WORK = os.environ.get('ASP_WORK', '/scratch/xe2/cb8590/act_species_paper')
ACTTREES = '/g/data/xe2/John/Data/ACTtrees'
SINGLES = f'{ACTTREES}/ACTGOV_Mature_Trees_2020_sppID_singles.gpkg'          # crowns matched to one register species
OLD_CROWNS = '/scratch/xe2/cb8590/tree-species-full-nora/crowns'              # attributes prepared by tree-species-full-nora
CHM = '/scratch/xe2/cb8590/act_lidar/chm'                                     # 1 m lidar canopy height tiles, 2020 and 2025
PLANET = '/g/data/xe2/datasets/Planet/Farms'
S2_ARD = '/g/data/ka08/ga'

# PlanetScope 8-band orders that cover Canberra's labelled crowns in 2024-2025 (site, first 8 characters of the order id)
PS_ORDERS = [('ARBO', '7578f778'), ('ARBO', '395f09b7'), ('ARBO', '7b91fc79'), ('ARBO', '91189518'),
             ('BELC', '541e0de2'), ('BELC', '056bed8a'), ('BELC', '0d555214'),
             ('WODN', '270b35fb'), ('WODN', 'f0b992bb'), ('WODN', 'b92f0f01'), ('WODN', '2bcda115'),
             ('MJRA', '467a37df'), ('MJRA', '6e0134f7'), ('MJRA', 'e775655a')]
PS_SITE_BOX = {'ARBO': (685566, 6089898, 692232, 6096501), 'BELC': (681267, 6095556, 692736, 6107481),
               'WODN': (679572, 6074361, 696114, 6091605), 'MJRA': (691785, 6092811, 700236, 6111159)}
PS_BANDS = ['coastal', 'blue', 'green1', 'green', 'yellow', 'red', 'rededge', 'nir']
S2_BANDS = ['blue', 'green', 'red', 're1', 're2', 're3', 'nir', 'nir2', 'swir1', 'swir2']
S2_FILES = ['band02', 'band03', 'band04', 'band05', 'band06', 'band07', 'band08', 'band08a', 'band11', 'band12']

# One grid for everything satellite, EPSG:32755; the edges are multiples of 30 m, so the 3 m and 10 m lattices nest in it
GX0, GY0, GX1, GY1 = 678990, 6073980, 700800, 6111480
MONTHS = [f'{y}-{m:02d}' for y in (2024, 2025) for m in range(1, 13)]

# ACT Government aerial captures inside the same 24 months (hosted tile caches, 0.0746 m)
ACT_SERVICES = {'2024-02': '2024_02_urban_75mm', '2024-09': '2024_09_urban_75mm', '2024-11': '2024_11_full_75mm',
                '2025-03': '2025_03_urban_75mm', '2025-05': '2025_05_urban_75mm', '2025-08': 'ACT_Aerial_Imagery_202508',
                '2025-12': 'ACT_Aerial_Imagery_202512'}
ACT_DATES = list(ACT_SERVICES)

UA = 'Mozilla/5.0 (research; tree species imagery comparison)'
SEED = 20261222
