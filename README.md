# act_lidar

Reproduces the suburb (ACT Division) tree canopy cover in the ACT Government's 2025 Urban Tree Canopy report
from the 2020 (ELVIS) and 2025 ACT lidar, at 1 m and 0.5 m cells, and tests the four year x pixel-size pairings.

Canopy = cell whose highest class 3/4/5 return is >= 3 m above ground (ground = mean class-2 z per 0.5 m cell,
gaps filled from the nearest ground cell). Suburb % = canopy cells with centre in the Division / Division polygon area.

| step | script | where it ran | output |
|---|---|---|---|
| report values (Table 4 + Figure 4 bars) | scripts/extract_report_values.py | login, base python (fitz) | /scratch/xe2/cb8590/act_lidar/report2025_suburbs.csv |
| tile lists (514 tiles per year) | scripts/make_tile_lists.py | login | /scratch/xe2/cb8590/act_lidar/tiles/ |
| per-tile height rasters, 0.5 m + 1 m | scripts/process_tiles.py, pbs/process_tiles.pbs | 52 x normalbw jobs, 10.9 SU | /scratch/xe2/cb8590/act_lidar/chm/{2020,2025}/{r050,r100}/ |
| suburb stats + comparison | scripts/suburb_stats.py, scripts/compare_report.py, pbs/suburb_stats.pbs | normalbw, 0.3 SU | /scratch/xe2/cb8590/act_lidar/{suburb_stats,comparison,summary}.csv |
| density check | scripts/density_check.py, pbs/density_check.pbs | normalbw | /scratch/xe2/cb8590/act_lidar/tile_density_check.csv |
| figures | scripts/figures.py | login | /scratch/xe2/cb8590/act_lidar/figures/ |
| tree crowns for the ACT Government (2020, 2025, removed, new) | scripts/crown_share.py, pbs/crown_share.pbs, then scripts/crown_share_styles.py | normalbw, 5.6 SU | /scratch/xe2/cb8590/act_tree_crowns_share/*.gpkg |
| check of removed/new crowns against ACTmapi photos | scripts/crown_share_check.py | login | /scratch/xe2/cb8590/act_lidar/crown_share_work/check/ |
| ACT urban tree change app (one HTML file) | app/build_app.py + app/template.html, tested with app/check_app.py and pbs/check_app.pbs | login, copyq | /scratch/xe2/cb8590/act_tree_crowns_share/act_urban_tree_change_app.html |
| figures of the doc for the ACT Government (cover, crowns on photos, districts, cell size, suburb dots) | scripts/actgov_doc_figures.py | login, 1 min | /scratch/xe2/cb8590/act_lidar/actgov_doc_figures/ |
| pictures of the email to the ACT Government (mature trees removed and dead, gain and loss, native or exotic) | scripts/actgov_email_figures.py | login, 1 min | same folder |
| canopy budget, overlap with the ACT Government's mature trees | scripts/crown_checks.py budget, overlap | normal, 0.3 SU | /scratch/xe2/cb8590/act_lidar/crown_checks/ |
| ACT Government's mature trees matched one to one with ours, and the size limit that gives as many trees | scripts/crown_checks.py pairs, then scripts/crown_match.py | normalbw, 1 SU | crown_checks/match_*.parquet, match_counts.csv |
| height of every building roof of the suburbs in 2020 and 2025 | scripts/crown_checks.py roofs --n 513 --tag _all --workers 100 | normalsr, 104 cpus, 33 SU | crown_checks/roofs_all.csv |
| the 240 judged native or exotic photos, one image each | scripts/crown_species_check.py photos | login, 10 s | /scratch/xe2/cb8590/act_lidar/native_exotic_judged_photos/ |

Python env: /g/data/xe2/cb8590/miniconda/envs/shelterbelts (set PROJ_DATA to its share/proj).
Divisions: ACTmapi ACT Division boundaries feature service (121 polygons, EPSG:7855), saved as
/scratch/xe2/cb8590/act_lidar/act_divisions.gpkg.

All data lives on /scratch/xe2/cb8590/act_lidar (nothing on /g/data). The per-tile rasters in chm/ (4.5 GB, 2,056 files)
are subject to the 100-day /scratch expiry and can be recomputed with pbs/process_tiles.pbs for about 11 SU.
Findings doc: https://claude.ai/artifact/J755MFNDvUEckfz8vQe1tB

Result (Dec 2026): 2020 at 1 m and 2025 at 0.5 m each match the report (RMSE 0.16 % and 0.6 %). Overall cover
rises ~1.9 % 2020->2025 at one pixel size in both years; the report's 1 m -> 0.5 m pairing gives a fall of 1.4 %.
2020 was flown 12 Apr - 5 May 2020 (autumn), 2025 on 17-27 Feb 2025.

## Crowns shared with the ACT Government

The crowns come from the December 2026 tracking run (scripts/crown_tracking/, copied here from /scratch/xe2/cb8590/crown_tracking/code
on 27 Dec 2026 because that was the only copy; outputs in /scratch/xe2/cb8590/crown_tracking).
The 2025 ACT lidar is not public, so the GeoPackages and the built app stay out of GitHub and off public hosts.
scripts/crown_share_readme.txt is the README sent with the data. Draft email: https://claude.ai/artifact/8ubdkhJ1nQeWvpJ169aUyp
Doc for the ACT Government: https://claude.ai/artifact/NcxDycCevDGc4H3Xsx1hQj (its internal parts are in the private working notes, https://claude.ai/artifact/Lug3sCmBHi5kQFrpV2MvX5)
